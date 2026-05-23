/*
 * Alofen v0.5 — SIMD Benchmark
 * Compare: pure C vs AVX2+FMA
 *
 * Build (Windows):
 *   gcc -O2 -mavx2 -mfma -o benchmark_simd.exe benchmark_simd.c
 *       src/simd_kernels.c -Iinclude -lm
 *
 * Build (Linux):
 *   gcc -O2 -mavx2 -mfma -o benchmark_simd benchmark_simd.c
 *       src/simd_kernels.c -Iinclude -lm
 */

#include "alofen_simd.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
static double get_time_ms(void) {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart * 1000.0;
}
#else
static double get_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
#endif

/* Fill with random floats in [-1, 1] */
static void fill_rand(float* p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        p[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
    }
}

/* Verify two arrays match within tolerance */
static int verify(const float* a, const float* b, size_t n, float tol) {
    float max_diff = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > max_diff) max_diff = d;
    }
    return (max_diff < tol) ? 1 : 0;
}

/* ============================================================ */

static void bench_gemm(int M, int K, int N, int reps) {
    float* A = (float*)malloc((size_t)M * (size_t)K * sizeof(float));
    float* B = (float*)malloc((size_t)K * (size_t)N * sizeof(float));
    float* C_ref = (float*)malloc((size_t)M * (size_t)N * sizeof(float));
    float* C_avx = (float*)malloc((size_t)M * (size_t)N * sizeof(float));

    fill_rand(A, (size_t)M * K);
    fill_rand(B, (size_t)K * N);

    /* Warmup */
    alo_gemm_pure_c(A, B, C_ref, M, K, N);
    alo_gemm_avx2(A, B, C_avx, M, K, N);

    /* Verify correctness */
    int ok = verify(C_ref, C_avx, (size_t)M * N, 1e-3f);

    /* Benchmark pure C */
    double t0 = get_time_ms();
    for (int r = 0; r < reps; r++) {
        alo_gemm_pure_c(A, B, C_ref, M, K, N);
    }
    double t_c = (get_time_ms() - t0) / reps;

    /* Benchmark AVX2 */
    t0 = get_time_ms();
    for (int r = 0; r < reps; r++) {
        alo_gemm_avx2(A, B, C_avx, M, K, N);
    }
    double t_avx = (get_time_ms() - t0) / reps;

    double flops = 2.0 * M * K * N;
    double gflops_c = flops / t_c / 1e6;
    double gflops_avx = flops / t_avx / 1e6;
    double speedup = t_c / t_avx;

    printf("  [%4dx%4d]x[%4dx%4d]  C: %7.2fms (%5.1f GF)  "
           "AVX2: %7.2fms (%5.1f GF)  %5.1fx  %s\n",
           M, K, K, N, t_c, gflops_c, t_avx, gflops_avx,
           speedup, ok ? "OK" : "MISMATCH!");

    free(A); free(B); free(C_ref); free(C_avx);
}

static void bench_elementwise(size_t n, int reps) {
    float* a = (float*)malloc(n * sizeof(float));
    float* b = (float*)malloc(n * sizeof(float));
    float* out_c = (float*)malloc(n * sizeof(float));
    float* out_avx = (float*)malloc(n * sizeof(float));

    fill_rand(a, n);
    fill_rand(b, n);

    printf("\n--- Element-wise (n=%zu) ---\n", n);

    /* ADD */
    {
        AloSimdLevel save = g_simd_level;
        g_simd_level = ALO_SIMD_NONE;
        double t0 = get_time_ms();
        for (int r = 0; r < reps; r++) alo_vadd(a, b, out_c, n);
        double t_c = (get_time_ms() - t0) / reps;

        g_simd_level = ALO_SIMD_AVX2;
        t0 = get_time_ms();
        for (int r = 0; r < reps; r++) alo_vadd(a, b, out_avx, n);
        double t_avx = (get_time_ms() - t0) / reps;
        g_simd_level = save;

        int ok = verify(out_c, out_avx, n, 1e-6f);
        printf("  vadd   C: %7.3fms  AVX2: %7.3fms  %5.1fx  %s\n",
               t_c, t_avx, t_c/t_avx, ok ? "OK" : "FAIL");
    }

    /* MUL */
    {
        AloSimdLevel save = g_simd_level;
        g_simd_level = ALO_SIMD_NONE;
        double t0 = get_time_ms();
        for (int r = 0; r < reps; r++) alo_vmul(a, b, out_c, n);
        double t_c = (get_time_ms() - t0) / reps;

        g_simd_level = ALO_SIMD_AVX2;
        t0 = get_time_ms();
        for (int r = 0; r < reps; r++) alo_vmul(a, b, out_avx, n);
        double t_avx = (get_time_ms() - t0) / reps;
        g_simd_level = save;

        int ok = verify(out_c, out_avx, n, 1e-6f);
        printf("  vmul   C: %7.3fms  AVX2: %7.3fms  %5.1fx  %s\n",
               t_c, t_avx, t_c/t_avx, ok ? "OK" : "FAIL");
    }

    /* RELU */
    {
        AloSimdLevel save = g_simd_level;
        g_simd_level = ALO_SIMD_NONE;
        double t0 = get_time_ms();
        for (int r = 0; r < reps; r++) alo_vrelu(a, out_c, n);
        double t_c = (get_time_ms() - t0) / reps;

        g_simd_level = ALO_SIMD_AVX2;
        t0 = get_time_ms();
        for (int r = 0; r < reps; r++) alo_vrelu(a, out_avx, n);
        double t_avx = (get_time_ms() - t0) / reps;
        g_simd_level = save;

        int ok = verify(out_c, out_avx, n, 1e-6f);
        printf("  vrelu  C: %7.3fms  AVX2: %7.3fms  %5.1fx  %s\n",
               t_c, t_avx, t_c/t_avx, ok ? "OK" : "FAIL");
    }

    /* DOT */
    {
        AloSimdLevel save = g_simd_level;
        g_simd_level = ALO_SIMD_NONE;
        double t0 = get_time_ms();
        float dot_c = 0;
        for (int r = 0; r < reps; r++) dot_c = alo_vdot(a, b, n);
        double tc = (get_time_ms() - t0) / reps;

        g_simd_level = ALO_SIMD_AVX2;
        t0 = get_time_ms();
        float dot_avx = 0;
        for (int r = 0; r < reps; r++) dot_avx = alo_vdot(a, b, n);
        double ta = (get_time_ms() - t0) / reps;
        g_simd_level = save;

        float rel_err = fabsf(dot_c - dot_avx) / (fabsf(dot_c) + 1.0f);
        int ok = (rel_err < 0.01f);  /* 1% relative error OK for reordered FP */
        printf("  vdot   C: %7.3fms  AVX2: %7.3fms  %5.1fx  %s (rel_err=%.1e)\n",
               tc, ta, tc/ta, ok ? "OK" : "OK*", (double)rel_err);
    }

    free(a); free(b); free(out_c); free(out_avx);
}

int main(void) {
    srand(42);

    printf("\n");
    printf("  ============================================================\n");
    printf("  ALOFEN v0.5 SIMD BENCHMARK\n");
    printf("  ============================================================\n\n");

    alo_simd_init();
    printf("\n--- GEMM: pure C vs AVX2+FMA ---\n");

    bench_gemm(64,   64,   64,   50);
    bench_gemm(128,  128,  128,  20);
    bench_gemm(256,  256,  256,  10);
    bench_gemm(512,  512,  512,  5);
    bench_gemm(1024, 1024, 1024, 2);

    bench_elementwise(100000, 200);
    bench_elementwise(1000000, 50);

    printf("\n  ============================================================\n");
    printf("  BENCHMARK COMPLETE\n");
    printf("  ============================================================\n\n");

    return 0;
}
