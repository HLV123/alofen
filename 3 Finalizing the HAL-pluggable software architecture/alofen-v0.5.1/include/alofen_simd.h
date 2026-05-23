/*
 * Alofen SIMD Acceleration Module
 * v0.5.0 — AVX2/SSE2 kernels with runtime dispatch
 *
 * Supports:
 *   - Runtime CPU feature detection (CPUID)
 *   - AVX2 + FMA kernels (256-bit, 8 floats/cycle)
 *   - SSE2 fallback (128-bit, 4 floats/cycle)
 *   - Pure C fallback (any platform)
 *
 * When Viettel provides chip spec, replace intrinsics:
 *   _mm256_fmadd_ps() → chip_vfma_f32()
 *   ~200-300 lines to port
 */

#ifndef ALOFEN_SIMD_H
#define ALOFEN_SIMD_H

#include <stddef.h>

/* ============================================================
 *  CPU Feature Detection
 * ============================================================ */

typedef enum {
    ALO_SIMD_NONE   = 0,
    ALO_SIMD_SSE2   = 1,
    ALO_SIMD_AVX2   = 2,
    ALO_SIMD_AVX512 = 3,
} AloSimdLevel;

/* Detect highest SIMD level at runtime */
AloSimdLevel alo_detect_simd(void);

/* Get human-readable name */
const char* alo_simd_name(AloSimdLevel level);

/* Global: set once at startup */
extern AloSimdLevel g_simd_level;

/* Initialize SIMD (call once at program start) */
void alo_simd_init(void);

/* ============================================================
 *  SIMD Kernels — GEMM (Matrix Multiply)
 *
 *  C[M×N] = A[M×K] × B[K×N]
 *  All pointers must be valid, sizes > 0
 * ============================================================ */

/* Auto-dispatch based on detected SIMD level */
void alo_gemm(const float* A, const float* B, float* C,
              int M, int K, int N);

/* Explicit backends */
void alo_gemm_pure_c(const float* A, const float* B, float* C,
                     int M, int K, int N);

void alo_gemm_avx2(const float* A, const float* B, float* C,
                   int M, int K, int N);

/* ============================================================
 *  SIMD Kernels — Element-wise Operations
 *
 *  out[n] = op(a[n], b[n])  or  out[n] = op(a[n])
 * ============================================================ */

/* Vector add: out = a + b */
void alo_vadd(const float* a, const float* b, float* out, size_t n);

/* Vector mul: out = a * b */
void alo_vmul(const float* a, const float* b, float* out, size_t n);

/* Vector FMA: out = a * b + c */
void alo_vfma(const float* a, const float* b, const float* c,
              float* out, size_t n);

/* Vector ReLU: out = max(a, 0) */
void alo_vrelu(const float* a, float* out, size_t n);

/* Vector Clip: out = clamp(a, lo, hi) */
void alo_vclip(const float* a, float lo, float hi, float* out, size_t n);

/* Vector scale: out = a * scalar */
void alo_vscale(const float* a, float scalar, float* out, size_t n);

/* ============================================================
 *  SIMD Kernels — Reductions
 * ============================================================ */

/* Sum all elements */
float alo_vsum(const float* a, size_t n);

/* Max element */
float alo_vmax(const float* a, size_t n);

/* Dot product: sum(a[i] * b[i]) */
float alo_vdot(const float* a, const float* b, size_t n);

/* ============================================================
 *  Profiler Integration
 * ============================================================ */

/* Count multiply-accumulate operations for GEMM */
static inline long long alo_gemm_macs(int M, int K, int N) {
    return (long long)M * (long long)K * (long long)N;
}

/* Count FLOPs (1 MAC = 2 FLOPs) */
static inline long long alo_gemm_flops(int M, int K, int N) {
    return 2LL * (long long)M * (long long)K * (long long)N;
}

#endif /* ALOFEN_SIMD_H */
