# Tích hợp Alofen lên chip thật

> Hướng dẫn tham khảo chưa có kiểm chứng
> Alofen v0.5.2 — Software architecture đã sẵn sàng

---

## 1. Tổng quan: Cần làm gì?

**Ngắn gọn:** Viết 1 file C (~200-300 dòng) chứa các hàm vector cho chip, rồi build lại. Toàn bộ engine, ONNX loader, optimizer, encryption, profiler giữ nguyên không đổi.

```
Hiện tại:                          Khi có chip:
simd_kernels.c                     simd_kernels.c (giữ nguyên)
  ├── alo_gemm_pure_c()              ├── alo_gemm_pure_c()
  ├── alo_gemm_avx2()                ├── alo_gemm_avx2()
  └── dispatch: if AVX2 → avx2       ├── alo_gemm_viettel()  ← MỚI
      else → pure_c                  └── dispatch: if chip → viettel
                                         elif AVX2 → avx2
                                         else → pure_c
```

---

## 2. Bước 1 — Thêm chip detection

Mở `src/simd_kernels.c`, thêm level mới:

```c
// Trong alofen_simd.h, thêm:
typedef enum {
    ALO_SIMD_NONE   = 0,
    ALO_SIMD_SSE2   = 1,
    ALO_SIMD_AVX2   = 2,
    ALO_SIMD_AVX512 = 3,
    ALO_SIMD_VIETTEL = 10,   // ← THÊM
} AloSimdLevel;

// Trong simd_kernels.c, sửa alo_detect_simd():
AloSimdLevel alo_detect_simd(void) {
#ifdef ALO_VIETTEL_CHIP
    return ALO_SIMD_VIETTEL;   // Cross-compile cho chip
#elif defined(ALO_X86)
    // ... giữ nguyên code x86 detection ...
#endif
    return ALO_SIMD_NONE;
}
```

Build cho chip: `gcc -DALO_VIETTEL_CHIP -o alofen.elf ...`

---

## 3. Bước 2 — Viết GEMM kernel cho chip

Đây là phần quan trọng nhất. Cần biết từ chip spec:
- **Vector width:** bao nhiêu float xử lý song song? (4? 8? 16?)
- **FMA:** có fused multiply-add không?
- **Load/store instructions:** tên gì?

### Ví dụ: Giả sử chip có vector 4-wide (giống ARM NEON)

```c
// File mới: src/simd_viettel.c (hoặc thêm vào simd_kernels.c)

#ifdef ALO_VIETTEL_CHIP
#include "viettel_vector.h"  // Header từ Viettel cung cấp

void alo_gemm_viettel(const float* A, const float* B, float* C,
                      int M, int K, int N) {
    memset(C, 0, (size_t)M * N * sizeof(float));

    // Tiling giữ nguyên logic từ AVX2, chỉ đổi intrinsics
    for (int m = 0; m < M; m += 4) {
        for (int n = 0; n < N; n += 4) {  // 4-wide vector
            // Accumulators
            vfloat4 c0 = vload_zero();
            vfloat4 c1 = vload_zero();
            vfloat4 c2 = vload_zero();
            vfloat4 c3 = vload_zero();

            for (int k = 0; k < K; k++) {
                vfloat4 bv = vload(&B[k * N + n]);

                // Broadcast + FMA
                c0 = vfma(vbroadcast(A[(m+0)*K + k]), bv, c0);
                c1 = vfma(vbroadcast(A[(m+1)*K + k]), bv, c1);
                c2 = vfma(vbroadcast(A[(m+2)*K + k]), bv, c2);
                c3 = vfma(vbroadcast(A[(m+3)*K + k]), bv, c3);
            }

            // Store
            vstore(&C[(m+0)*N + n], vadd(vload(&C[(m+0)*N + n]), c0));
            vstore(&C[(m+1)*N + n], vadd(vload(&C[(m+1)*N + n]), c1));
            vstore(&C[(m+2)*N + n], vadd(vload(&C[(m+2)*N + n]), c2));
            vstore(&C[(m+3)*N + n], vadd(vload(&C[(m+3)*N + n]), c3));
        }
        // ... remainder handling (giống AVX2 code) ...
    }
}
```

### Bảng đối chiếu intrinsics

| Chức năng | AVX2 (hiện tại) | ARM NEON | RISC-V V | Chip Viettel |
|-----------|-----------------|----------|----------|-------------|
| Load 8 floats | `_mm256_loadu_ps()` | `vld1q_f32()` ×2 | `vle32_v()` | `vload()` ? |
| Store 8 floats | `_mm256_storeu_ps()` | `vst1q_f32()` ×2 | `vse32_v()` | `vstore()` ? |
| Add | `_mm256_add_ps()` | `vaddq_f32()` | `vfadd_vv()` | `vadd()` ? |
| Multiply | `_mm256_mul_ps()` | `vmulq_f32()` | `vfmul_vv()` | `vmul()` ? |
| FMA (a×b+c) | `_mm256_fmadd_ps()` | `vfmaq_f32()` | `vfmacc_vf()` | `vfma()` ? |
| Broadcast | `_mm256_set1_ps()` | `vdupq_n_f32()` | `vfmv_v_f()` | `vbroadcast()` ? |
| Max | `_mm256_max_ps()` | `vmaxq_f32()` | `vfmax_vv()` | `vmax()` ? |
| Zero vector | `_mm256_setzero_ps()` | `vdupq_n_f32(0)` | — | `vzero()` ? |

**Chỉ cần điền cột "Chip Viettel" khi có spec → code viết trong 1-2 ngày.**

---

## 4. Bước 3 — Thêm dispatch

Sửa hàm `alo_gemm()` trong `simd_kernels.c`:

```c
void alo_gemm(const float* A, const float* B, float* C,
              int M, int K, int N) {
#ifdef ALO_VIETTEL_CHIP
    alo_gemm_viettel(A, B, C, M, K, N);
    return;
#endif
#if defined(ALO_X86) && !defined(ALO_NO_AVX2)
    if (g_simd_level >= ALO_SIMD_AVX2) {
        alo_gemm_avx2(A, B, C, M, K, N);
        return;
    }
#endif
    alo_gemm_pure_c(A, B, C, M, K, N);
}
```

Tương tự cho `alo_vadd()`, `alo_vrelu()`, `alo_vdot()`, ...

---

## 5. Bước 4 — Element-wise kernels cho chip

Dễ hơn GEMM, mỗi hàm chỉ ~10 dòng:

```c
void alo_vadd_viettel(const float* a, const float* b, float* out, size_t n) {
    size_t i = 0;
    for (; i + VLEN <= n; i += VLEN) {   // VLEN = vector width của chip
        vfloat va = vload(&a[i]);
        vfloat vb = vload(&b[i]);
        vstore(&out[i], vadd(va, vb));
    }
    for (; i < n; i++) { out[i] = a[i] + b[i]; }  // remainder
}

void alo_vrelu_viettel(const float* a, float* out, size_t n) {
    vfloat zero = vzero();
    size_t i = 0;
    for (; i + VLEN <= n; i += VLEN) {
        vfloat va = vload(&a[i]);
        vstore(&out[i], vmax(va, zero));
    }
    for (; i < n; i++) { out[i] = (a[i] > 0) ? a[i] : 0; }
}
```

---

## 6. Bước 5 — Cross-compile và chạy

### Toolchain

```bash
# Cross-compile cho chip (giả sử RISC-V based)
riscv64-unknown-elf-gcc \
    -DALO_VIETTEL_CHIP \
    -O2 -march=rv64gcv \
    -o alofen.elf \
    src/tensor.c src/conv.c src/onnx.c src/optimizer.c \
    src/crypto.c src/safety.c src/simd_kernels.c \
    src/simd_viettel.c src/profiler.c \
    -Iinclude -lm

# Upload lên chip
viettel-flash alofen.elf

# Hoặc chạy trên emulator
qemu-riscv64 ./alofen.elf
```

### Memory layout trên chip

```
SRAM 256KB Layout (MicroNet-Missile):
┌──────────────────────────────────┐ 0x0000_0000
│  Code + Stack (32 KB)            │
├──────────────────────────────────┤ 0x0000_8000
│  Model weights INT8 (5.9 KB)     │
├──────────────────────────────────┤ 0x0000_9800
│  Input buffer (1 KB)             │
├──────────────────────────────────┤ 0x0000_9C00
│  Activation buffer (8 KB)        │
├──────────────────────────────────┤ 0x0000_BC00
│  Free (209 KB)                   │
└──────────────────────────────────┘ 0x0003_FFFF
```

---

## 7. Bước 6 — Verify trên chip

Chạy lại test suite:

```bash
# 1. Unit tests (57 tests)
./test_basic    # Phải hiện: 57/57 PASS

# 2. MicroNet latency
./demo_micronet # Đo latency thực trên chip

# 3. Profiler
./profile_mobilenet  # (nếu chip đủ RAM cho MobileNetV2)
```

So sánh kết quả với x86:

| Metric | x86 (i7-11800H) | Chip 32nm (dự kiến) | Chip 32nm (thực đo) |
|--------|-----------------|--------------------|--------------------|
| MicroNet latency | 651μs | 42μs | ??? |
| MobileNetV2 | 47ms | ~15ms (với SIMD) | ??? |
| GEMM 64×64 GFLOPS | 76 | ~4 | ??? |

---

## 8. Checklist tổng hợp

```
Khi nhận chip spec từ Viettel:

□ Đọc ISA manual → xác định vector instructions
□ Xác định: vector width, có FMA không, load/store alignment
□ Viết alo_gemm_viettel() (~100 dòng)
□ Viết element-wise kernels (~80 dòng)
□ Thêm dispatch vào alo_gemm() (~10 dòng)
□ Cross-compile với -DALO_VIETTEL_CHIP
□ Chạy 57 unit tests → PASS
□ Benchmark GEMM → so sánh với x86
□ Chạy MicroNet → đo latency thật
□ Profile MobileNetV2 (nếu đủ RAM)
□ Báo cáo kết quả

Thời gian ước tính: 2-5 ngày (nếu có chip spec đầy đủ)
```

---

## 9. Những thứ KHÔNG cần thay đổi

| Thành phần | Lý do |
|------------|-------|
| `alofen.h` | API giữ nguyên |
| `alofen_safety.h` | MISRA-C independent of hardware |
| `tensor.c` | Gọi `alo_gemm()` → tự dispatch |
| `conv.c` | Graph executor independent |
| `onnx.c` | Protobuf parser independent |
| `optimizer.c` | Gọi `alo_gemm()` → tự dispatch |
| `crypto.c` | AES pure C, không cần SIMD |
| `safety.c` | Validation logic independent |
| `profiler.c` | Timer dùng `clock_gettime()` hoặc chip timer |
| `python/alofen/` | ctypes FFI, không thay đổi |
| Tất cả test files | Chạy giống nhau trên mọi platform |
| Tất cả examples | Chạy giống nhau |

**Tổng thay đổi khi port sang chip: ~200-300 dòng C trong 1 file mới.**
**Tổng không thay đổi: ~9,200 dòng (97% codebase).**

---

*Tài liệu nội bộ — Alofen Project, 23/05/2026*
