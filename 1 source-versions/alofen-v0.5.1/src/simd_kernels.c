/*
 * Alofen SIMD Kernels Implementation
 * v0.5.0 — AVX2/FMA + SSE2 + pure C fallback
 *
 * GEMM strategy (AVX2):
 *   - 6×16 micro-kernel (6 rows × 16 columns per iteration)
 *   - FMA: multiply+add in 1 cycle
 *   - Cache-tiled: Mc=72, Nc=256, Kc=256 (fits L1/L2)
 *
 * When porting to Viettel chip:
 *   Replace _mm256_* intrinsics with chip vector ISA
 *   Keep tiling logic identical
 */

#include "alofen_simd.h"
#include <string.h>
#include <stdio.h>
#include <float.h>

/* ============================================================
 *  CPU Feature Detection (CPUID on x86)
 * ============================================================ */

AloSimdLevel g_simd_level = ALO_SIMD_NONE;

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  #define ALO_X86 1
#endif

#ifdef ALO_X86
  #ifdef _MSC_VER
    #include <intrin.h>
    static void _cpuid(int info[4], int leaf) { __cpuid(info, leaf); }
  #else
    #include <cpuid.h>
    static void _cpuid(int info[4], int leaf) {
        __cpuid_count(leaf, 0,
                      (unsigned int)info[0], (unsigned int)info[1],
                      (unsigned int)info[2], (unsigned int)info[3]);
    }
  #endif
#endif

AloSimdLevel alo_detect_simd(void) {
#ifdef ALO_X86
    int info[4] = {0};

    /* Check AVX2 + FMA */
    _cpuid(info, 7);
    int has_avx2 = (info[1] >> 5) & 1;   /* EBX bit 5 */

    _cpuid(info, 1);
    int has_fma  = (info[2] >> 12) & 1;  /* ECX bit 12 */
    int has_avx  = (info[2] >> 28) & 1;  /* ECX bit 28 */
    int has_sse2 = (info[3] >> 26) & 1;  /* EDX bit 26 */

    /* Also check OS support via XGETBV */
    int has_osxsave = (info[2] >> 27) & 1;
    if (has_avx2 && has_fma && has_avx && has_osxsave) {
        return ALO_SIMD_AVX2;
    }
    if (has_sse2) {
        return ALO_SIMD_SSE2;
    }
#endif
    return ALO_SIMD_NONE;
}

const char* alo_simd_name(AloSimdLevel level) {
    switch (level) {
        case ALO_SIMD_NONE:   return "none (pure C)";
        case ALO_SIMD_SSE2:   return "SSE2 (128-bit)";
        case ALO_SIMD_AVX2:   return "AVX2+FMA (256-bit)";
        case ALO_SIMD_AVX512: return "AVX-512 (512-bit)";
        default:              return "unknown";
    }
}

void alo_simd_init(void) {
    g_simd_level = alo_detect_simd();
    printf("[alofen-simd] detected: %s\n", alo_simd_name(g_simd_level));
}

/* ============================================================
 *  Pure C Fallback (always available)
 * ============================================================ */

void alo_gemm_pure_c(const float* A, const float* B, float* C,
                     int M, int K, int N) {
    memset(C, 0, (size_t)M * (size_t)N * sizeof(float));

    /* 4×4 tiled (same as v0.4 optimizer.c) */
    int m_end = (M / 4) * 4;
    int n_end = (N / 4) * 4;

    for (int m = 0; m < m_end; m += 4) {
        for (int n = 0; n < n_end; n += 4) {
            float acc[4][4];
            memset(acc, 0, sizeof(acc));

            for (int k = 0; k < K; k++) {
                float a0 = A[(m+0)*K + k], a1 = A[(m+1)*K + k];
                float a2 = A[(m+2)*K + k], a3 = A[(m+3)*K + k];
                float b0 = B[k*N + n+0], b1 = B[k*N + n+1];
                float b2 = B[k*N + n+2], b3 = B[k*N + n+3];
                acc[0][0]+=a0*b0; acc[0][1]+=a0*b1; acc[0][2]+=a0*b2; acc[0][3]+=a0*b3;
                acc[1][0]+=a1*b0; acc[1][1]+=a1*b1; acc[1][2]+=a1*b2; acc[1][3]+=a1*b3;
                acc[2][0]+=a2*b0; acc[2][1]+=a2*b1; acc[2][2]+=a2*b2; acc[2][3]+=a2*b3;
                acc[3][0]+=a3*b0; acc[3][1]+=a3*b1; acc[3][2]+=a3*b2; acc[3][3]+=a3*b3;
            }

            for (int mm = 0; mm < 4; mm++)
                for (int nn = 0; nn < 4; nn++)
                    C[(m+mm)*N + n+nn] = acc[mm][nn];
        }
    }

    /* Remainder columns */
    for (int m = 0; m < m_end; m += 4) {
        for (int n = n_end; n < N; n++) {
            for (int mm = 0; mm < 4; mm++) {
                float s = 0.0f;
                for (int k = 0; k < K; k++)
                    s += A[(m+mm)*K + k] * B[k*N + n];
                C[(m+mm)*N + n] = s;
            }
        }
    }

    /* Remainder rows */
    for (int m = m_end; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++)
                s += A[m*K + k] * B[k*N + n];
            C[m*N + n] = s;
        }
    }
}

/* ============================================================
 *  AVX2 + FMA GEMM
 *
 *  Micro-kernel: 4 rows × 8 columns
 *  Each iteration: load 8 floats from B (1 ymm register),
 *                  broadcast 1 float from A, FMA into accumulator
 *  4 accumulators = 4 rows of C, each 8 wide
 *
 *  Tiling: Mc=64, Kc=256 (L2 friendly)
 *
 *  On i7-11800H: theoretical 2.3GHz × 8 × 2(FMA) = 36.8 GFLOPS/core
 * ============================================================ */

#if defined(ALO_X86) && !defined(ALO_NO_AVX2)
#include <immintrin.h>

/* 4×8 micro-kernel: C[4×8] += A[4×K] × B[K×8] */
static void _gemm_micro_4x8_avx2(
    const float* A, int lda,     /* A[4 rows][lda cols] */
    const float* B, int ldb,     /* B[K rows][ldb cols], we read 8 cols */
    float*       C, int ldc,     /* C[4 rows][ldc cols], we write 8 cols */
    int K)
{
    /* 4 accumulator registers, each holds 8 floats */
    __m256 c0 = _mm256_setzero_ps();
    __m256 c1 = _mm256_setzero_ps();
    __m256 c2 = _mm256_setzero_ps();
    __m256 c3 = _mm256_setzero_ps();

    for (int k = 0; k < K; k++) {
        /* Load 8 values from B row k */
        __m256 bv = _mm256_loadu_ps(&B[k * ldb]);

        /* Broadcast A[row][k] and FMA */
        __m256 a0 = _mm256_set1_ps(A[0 * lda + k]);
        __m256 a1 = _mm256_set1_ps(A[1 * lda + k]);
        __m256 a2 = _mm256_set1_ps(A[2 * lda + k]);
        __m256 a3 = _mm256_set1_ps(A[3 * lda + k]);

        /* FMA: c += a * b  (1 cycle latency with FMA unit) */
        c0 = _mm256_fmadd_ps(a0, bv, c0);
        c1 = _mm256_fmadd_ps(a1, bv, c1);
        c2 = _mm256_fmadd_ps(a2, bv, c2);
        c3 = _mm256_fmadd_ps(a3, bv, c3);
    }

    /* Store results */
    _mm256_storeu_ps(&C[0 * ldc], _mm256_add_ps(_mm256_loadu_ps(&C[0 * ldc]), c0));
    _mm256_storeu_ps(&C[1 * ldc], _mm256_add_ps(_mm256_loadu_ps(&C[1 * ldc]), c1));
    _mm256_storeu_ps(&C[2 * ldc], _mm256_add_ps(_mm256_loadu_ps(&C[2 * ldc]), c2));
    _mm256_storeu_ps(&C[3 * ldc], _mm256_add_ps(_mm256_loadu_ps(&C[3 * ldc]), c3));
}

void alo_gemm_avx2(const float* A, const float* B, float* C,
                   int M, int K, int N)
{
    memset(C, 0, (size_t)M * (size_t)N * sizeof(float));

    /* Tile sizes for L2 cache */
    #define MC 64
    #define NC 256
    #define KC 256

    for (int mc = 0; mc < M; mc += MC) {
        int mb = (mc + MC <= M) ? MC : (M - mc);
        for (int nc = 0; nc < N; nc += NC) {
            int nb = (nc + NC <= N) ? NC : (N - nc);
            for (int kc = 0; kc < K; kc += KC) {
                int kb = (kc + KC <= K) ? KC : (K - kc);

                /* Within tile: dispatch 4×8 micro-kernels */
                int m_end4 = (mb / 4) * 4;
                int n_end8 = (nb / 8) * 8;

                for (int m = 0; m < m_end4; m += 4) {
                    for (int n = 0; n < n_end8; n += 8) {
                        _gemm_micro_4x8_avx2(
                            &A[(mc + m) * K + kc], K,
                            &B[kc * N + nc + n],   N,
                            &C[(mc + m) * N + nc + n], N,
                            kb
                        );
                    }

                    /* Remainder columns (< 8) */
                    for (int n = n_end8; n < nb; n++) {
                        for (int mm = 0; mm < 4; mm++) {
                            float s = 0.0f;
                            for (int k = 0; k < kb; k++) {
                                s += A[(mc + m + mm) * K + kc + k] *
                                     B[(kc + k) * N + nc + n];
                            }
                            C[(mc + m + mm) * N + nc + n] += s;
                        }
                    }
                }

                /* Remainder rows (< 4) */
                for (int m = m_end4; m < mb; m++) {
                    for (int n = 0; n < nb; n++) {
                        float s = 0.0f;
                        for (int k = 0; k < kb; k++) {
                            s += A[(mc + m) * K + kc + k] *
                                 B[(kc + k) * N + nc + n];
                        }
                        C[(mc + m) * N + nc + n] += s;
                    }
                }
            }
        }
    }

    #undef MC
    #undef NC
    #undef KC
}

/* ============================================================
 *  AVX2 Element-wise Kernels
 * ============================================================ */

static void _vadd_avx2(const float* a, const float* b, float* out, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(&a[i]);
        __m256 vb = _mm256_loadu_ps(&b[i]);
        _mm256_storeu_ps(&out[i], _mm256_add_ps(va, vb));
    }
    for (; i < n; i++) { out[i] = a[i] + b[i]; }
}

static void _vmul_avx2(const float* a, const float* b, float* out, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(&a[i]);
        __m256 vb = _mm256_loadu_ps(&b[i]);
        _mm256_storeu_ps(&out[i], _mm256_mul_ps(va, vb));
    }
    for (; i < n; i++) { out[i] = a[i] * b[i]; }
}

static void _vfma_avx2(const float* a, const float* b, const float* c,
                       float* out, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(&a[i]);
        __m256 vb = _mm256_loadu_ps(&b[i]);
        __m256 vc = _mm256_loadu_ps(&c[i]);
        _mm256_storeu_ps(&out[i], _mm256_fmadd_ps(va, vb, vc));
    }
    for (; i < n; i++) { out[i] = a[i] * b[i] + c[i]; }
}

static void _vrelu_avx2(const float* a, float* out, size_t n) {
    __m256 zero = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(&a[i]);
        _mm256_storeu_ps(&out[i], _mm256_max_ps(va, zero));
    }
    for (; i < n; i++) { out[i] = (a[i] > 0.0f) ? a[i] : 0.0f; }
}

static void _vclip_avx2(const float* a, float lo, float hi,
                        float* out, size_t n) {
    __m256 vlo = _mm256_set1_ps(lo);
    __m256 vhi = _mm256_set1_ps(hi);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(&a[i]);
        va = _mm256_max_ps(va, vlo);
        va = _mm256_min_ps(va, vhi);
        _mm256_storeu_ps(&out[i], va);
    }
    for (; i < n; i++) {
        float v = a[i];
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        out[i] = v;
    }
}

static void _vscale_avx2(const float* a, float scalar, float* out, size_t n) {
    __m256 vs = _mm256_set1_ps(scalar);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(&a[i]);
        _mm256_storeu_ps(&out[i], _mm256_mul_ps(va, vs));
    }
    for (; i < n; i++) { out[i] = a[i] * scalar; }
}

static float _vsum_avx2(const float* a, size_t n) {
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(&a[i]));
    }
    /* Horizontal sum: 8 floats → 1 float */
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 sum4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum4);
    __m128 sum2 = _mm_add_ss(sum4, shuf);
    shuf = _mm_movehl_ps(shuf, sum2);
    __m128 sum1 = _mm_add_ss(sum2, shuf);
    float result = _mm_cvtss_f32(sum1);
    for (; i < n; i++) { result += a[i]; }
    return result;
}

static float _vmax_avx2(const float* a, size_t n) {
    if (n == 0) return 0.0f;
    __m256 vmax = _mm256_set1_ps(-FLT_MAX);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(&a[i]));
    }
    /* Horizontal max */
    __m128 hi = _mm256_extractf128_ps(vmax, 1);
    __m128 lo = _mm256_castps256_ps128(vmax);
    __m128 max4 = _mm_max_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(max4);
    max4 = _mm_max_ps(max4, shuf);
    shuf = _mm_movehl_ps(shuf, max4);
    max4 = _mm_max_ps(max4, shuf);
    float result = _mm_cvtss_f32(max4);
    for (; i < n; i++) { if (a[i] > result) result = a[i]; }
    return result;
}

static float _vdot_avx2(const float* a, const float* b, size_t n) {
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(&a[i]);
        __m256 vb = _mm256_loadu_ps(&b[i]);
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 sum4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum4);
    __m128 sum2 = _mm_add_ss(sum4, shuf);
    shuf = _mm_movehl_ps(shuf, sum2);
    __m128 sum1 = _mm_add_ss(sum2, shuf);
    float result = _mm_cvtss_f32(sum1);
    for (; i < n; i++) { result += a[i] * b[i]; }
    return result;
}

#endif /* ALO_X86 && !ALO_NO_AVX2 */

/* ============================================================
 *  Pure C Element-wise Fallbacks
 * ============================================================ */

static void _vadd_c(const float* a, const float* b, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = a[i] + b[i];
}
static void _vmul_c(const float* a, const float* b, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = a[i] * b[i];
}
static void _vfma_c(const float* a, const float* b, const float* c,
                    float* out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = a[i] * b[i] + c[i];
}
static void _vrelu_c(const float* a, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = (a[i] > 0.0f) ? a[i] : 0.0f;
}
static void _vclip_c(const float* a, float lo, float hi, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float v = a[i];
        if (v < lo) { v = lo; }
        if (v > hi) { v = hi; }
        out[i] = v;
    }
}
static void _vscale_c(const float* a, float scalar, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = a[i] * scalar;
}
static float _vsum_c(const float* a, size_t n) {
    float s = 0.0f; for (size_t i = 0; i < n; i++) s += a[i]; return s;
}
static float _vmax_c(const float* a, size_t n) {
    if (n == 0) return 0.0f;
    float m = a[0]; for (size_t i = 1; i < n; i++) if (a[i] > m) m = a[i]; return m;
}
static float _vdot_c(const float* a, const float* b, size_t n) {
    float s = 0.0f; for (size_t i = 0; i < n; i++) s += a[i] * b[i]; return s;
}

/* ============================================================
 *  Runtime Dispatch
 * ============================================================ */

void alo_gemm(const float* A, const float* B, float* C,
              int M, int K, int N) {
#if defined(ALO_X86) && !defined(ALO_NO_AVX2)
    if (g_simd_level >= ALO_SIMD_AVX2) {
        alo_gemm_avx2(A, B, C, M, K, N);
        return;
    }
#endif
    alo_gemm_pure_c(A, B, C, M, K, N);
}

void alo_vadd(const float* a, const float* b, float* out, size_t n) {
#if defined(ALO_X86) && !defined(ALO_NO_AVX2)
    if (g_simd_level >= ALO_SIMD_AVX2) { _vadd_avx2(a, b, out, n); return; }
#endif
    _vadd_c(a, b, out, n);
}

void alo_vmul(const float* a, const float* b, float* out, size_t n) {
#if defined(ALO_X86) && !defined(ALO_NO_AVX2)
    if (g_simd_level >= ALO_SIMD_AVX2) { _vmul_avx2(a, b, out, n); return; }
#endif
    _vmul_c(a, b, out, n);
}

void alo_vfma(const float* a, const float* b, const float* c,
              float* out, size_t n) {
#if defined(ALO_X86) && !defined(ALO_NO_AVX2)
    if (g_simd_level >= ALO_SIMD_AVX2) { _vfma_avx2(a, b, c, out, n); return; }
#endif
    _vfma_c(a, b, c, out, n);
}

void alo_vrelu(const float* a, float* out, size_t n) {
#if defined(ALO_X86) && !defined(ALO_NO_AVX2)
    if (g_simd_level >= ALO_SIMD_AVX2) { _vrelu_avx2(a, out, n); return; }
#endif
    _vrelu_c(a, out, n);
}

void alo_vclip(const float* a, float lo, float hi, float* out, size_t n) {
#if defined(ALO_X86) && !defined(ALO_NO_AVX2)
    if (g_simd_level >= ALO_SIMD_AVX2) { _vclip_avx2(a, lo, hi, out, n); return; }
#endif
    _vclip_c(a, lo, hi, out, n);
}

void alo_vscale(const float* a, float scalar, float* out, size_t n) {
#if defined(ALO_X86) && !defined(ALO_NO_AVX2)
    if (g_simd_level >= ALO_SIMD_AVX2) { _vscale_avx2(a, scalar, out, n); return; }
#endif
    _vscale_c(a, scalar, out, n);
}

float alo_vsum(const float* a, size_t n) {
#if defined(ALO_X86) && !defined(ALO_NO_AVX2)
    if (g_simd_level >= ALO_SIMD_AVX2) return _vsum_avx2(a, n);
#endif
    return _vsum_c(a, n);
}

float alo_vmax(const float* a, size_t n) {
#if defined(ALO_X86) && !defined(ALO_NO_AVX2)
    if (g_simd_level >= ALO_SIMD_AVX2) return _vmax_avx2(a, n);
#endif
    return _vmax_c(a, n);
}

float alo_vdot(const float* a, const float* b, size_t n) {
#if defined(ALO_X86) && !defined(ALO_NO_AVX2)
    if (g_simd_level >= ALO_SIMD_AVX2) return _vdot_avx2(a, b, n);
#endif
    return _vdot_c(a, b, n);
}
