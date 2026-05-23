# Trước khi làm v0.5 — Phân tích Hardware Readiness

> Tài liệu phân tích hiện trạng và kế hoạch v0.5
> Cập nhật: 23/05/2026

---

## 1. Hiện trạng: Alofen đang ở đâu?

### Những gì ĐÃ CÓ và hoạt động thật

| Thành phần | Trạng thái | Chạy trên đâu |
|------------|-----------|----------------|
| Tensor engine (add, mul, matmul, transpose) | Hoạt động | CPU x86 (pure C) |
| Conv2D (im2col + tiled GEMM) | Hoạt động | CPU x86 (pure C) |
| ONNX loader (protobuf parser tự viết) | Hoạt động | CPU x86 |
| MobileNetV2 inference (3.5M params) | Khớp PyTorch 3.82e-9 | CPU x86 |
| Graph optimizer (Conv+BN/ReLU fusion) | Hoạt động | CPU x86 |
| INT8 quantization | Hoạt động | CPU x86 |
| AES-128-CBC encryption | Hoạt động | CPU x86 |
| MISRA-C safety layer | 0 warnings | CPU x86 |
| EDF/FIFO scheduler | Struct trong C | Không gắn hardware |
| Virtual chip emulator | Struct trong C | Không mô phỏng phần cứng thật |

### Thẳng thắn: những gì CHƯA PHẢI phần cứng thật

- **"ViettelChip-32nm 4 cores"** — chỉ là `struct AloDevice` trong `device.c`, không mô phỏng clock cycle, pipeline, cache, bus
- **Performance 2.4 GFLOPS** — là tốc độ của Intel i7-11800H, không phải chip 32nm
- **EDF scheduler** — chạy task tuần tự trên 1 thread, chưa dispatch song song
- **Memory pool** — `malloc` 1 block lớn rồi chia nhỏ, nhưng vẫn dùng DRAM của laptop, không phải SRAM 256KB của chip thật

**Kết luận:** Software architecture tốt, inference đúng, nhưng chưa chạm phần cứng thật.

---

## 2. Máy phát triển hiện tại

```
CPU     : Intel Core i7-11800H @ 2.30GHz (Tiger Lake-H)
Cores   : 8 cores / 16 threads
SIMD    : SSE4.2, AVX2, AVX-512, FMA
Cache   : L1 48KB/core, L2 1.25MB/core, L3 24MB shared
RAM     : 24GB DDR4-3200 (8GB + 16GB)
OS      : Windows 11 64-bit
GCC     : 15.2.0 (MinGW-w64, hỗ trợ đầy đủ intrinsics)
Python  : 3.10.11
```

### SIMD có sẵn trên máy bạn

| Instruction Set | Độ rộng | Phép tính/cycle | Có trên i7-11800H |
|-----------------|---------|-----------------|-------------------|
| SSE2 | 128-bit | 4 float | Có |
| AVX2 | 256-bit | 8 float | Có |
| AVX-512 | 512-bit | 16 float | Có |
| FMA | — | multiply+add = 1 cycle | Có |

**Lý thuyết peak performance:**
- AVX2 + FMA: 2.3GHz × 8 cores × 8 floats × 2 (FMA) = **294 GFLOPS**
- Hiện tại Alofen đạt: **2.4 GFLOPS** (pure C, single-threaded)
- **Headroom: ~120x** có thể tăng tốc

---

## 3. Kế hoạch v0.5 — Làm gì có giá trị thật

### 3.1 SIMD Acceleration (AVX2 trên x86)

**Tại sao làm:**
- Biết viết SIMD — kỹ năng cần 
- Benchmark trên hardware thật (i7-11800H), không phải số giả
- Khi có chip Viettel, thay AVX2 intrinsics bằng chip intrinsics — logic giữ nguyên

**Cụ thể sẽ làm:**

```c
// Trước (pure C) — hiện tại
for (int i = 0; i < n; i++) {
    c[i] = a[i] + b[i];
}

// Sau (AVX2) — v0.5
#include <immintrin.h>
for (int i = 0; i < n; i += 8) {
    __m256 va = _mm256_load_ps(&a[i]);
    __m256 vb = _mm256_load_ps(&b[i]);
    __m256 vc = _mm256_add_ps(va, vb);
    _mm256_store_ps(&c[i], vc);
}
```

**Các kernel cần SIMD hóa (ưu tiên cao → thấp):**

| Kernel | % thời gian | Độ khó | Speedup dự kiến |
|--------|-------------|--------|-----------------|
| GEMM (matmul core) | ~60% | Trung bình | 8-16x |
| im2col + GEMM (Conv2D) | ~25% | Trung bình | 8-16x |
| Element-wise (add, relu, clip) | ~10% | Dễ | 4-8x |
| Reduction (sum, mean, max) | ~5% | Dễ | 4-8x |

**Kết quả mong đợi:**
- MatMul 512×512: từ 110ms → ~10-15ms (8-10x speedup)
- MobileNetV2: từ 123ms → ~15-20ms (6-8x speedup, ~50-60 inf/sec)
- Con số này là **thật, đo được, reproduce được**

### 3.2 Micro Model cho tên lửa

**Tại sao làm:**
- Tên lửa không cần ImageNet 1000 classes
- Cần model <50KB, inference <1ms, 3-5 classes
- Chứng minh hiểu **model-hardware co-design**

**Thiết kế đề xuất:**

```
MicroNet-Missile (target classifier)
─────────────────────────────────────
Input  : 32×32 grayscale (1 channel)
Conv2D : 1→8, 3×3, stride 2, pad 1    → 16×16×8
ReLU
Conv2D : 8→16, 3×3, stride 2, pad 1   → 8×8×16
ReLU
Conv2D : 16→32, 3×3, stride 2, pad 1  → 4×4×32
ReLU
GlobalAvgPool                          → 1×1×32
Linear : 32→5                          → 5 classes
─────────────────────────────────────
Parameters : ~5,000 (20KB FP32, 5KB INT8)
MACs       : ~150,000
Target     : <100μs trên i7, <500μs trên chip 32nm
Classes    : [mục_tiêu, địa_hình, bầu_trời, nhiễu, không_xác_định]
```

**Memory budget trên chip 32nm giả định:**
```
SRAM total    : 256 KB
Model weights : 5 KB (INT8)
Input buffer  : 1 KB (32×32×1 byte)
Activations   : 8 KB (peak, tái sử dụng buffer)
Code + stack  : 32 KB
─────────────────
Tổng          : ~46 KB / 256 KB (sử dụng 18%)
```

### 3.3 Đếm chính xác mọi thứ

**Tại sao làm:**
- Hỏi "layer nào tốn nhất, cần accelerate cái gì" -->  cần có câu trả lời 
- Đây là cách engineer thật phân tích trước khi thiết kế chip

**Sẽ đo:**
```
Per-layer profiling:
  Layer 0 (Conv2D 3×3)  :  1,234 μs  |  45,000 MACs  |  36.5 MAC/μs
  Layer 1 (ReLU)        :     12 μs  |      0 MACs   |  elem-wise
  Layer 2 (MaxPool 2×2) :     45 μs  |      0 MACs   |  memory-bound
  Layer 3 (Conv2D 3×3)  :  3,456 μs  |  180,000 MACs |  52.1 MAC/μs
  ...
  Total: 5,678 μs | 300,000 MACs | 52.8 MAC/μs

Memory access:
  Total reads  : 1.2 MB
  Total writes : 0.4 MB
  Peak activation : 8 KB (layer 3)

Bottleneck: Layer 3 chiếm 61% thời gian → ưu tiên accelerate
```

---

## 4. Cấu trúc code v0.5

```
include/
  alofen.h              (giữ nguyên)
  alofen_safety.h       (giữ nguyên)
  alofen_simd.h         (MỚI — AVX2/SSE2 kernels)
  alofen_profile.h      (MỚI — profiler API)

src/
  tensor.c              (thêm dispatch: pure C hoặc SIMD)
  conv.c                (thêm conv2d_avx2)
  simd_kernels.c        (MỚI — tất cả SIMD implementations)
  profiler.c            (MỚI — per-layer timing + MAC counting)
  ... (giữ nguyên các file khác)

models/
  micronet_missile.onnx (MỚI — model nhỏ cho tên lửa)

examples/
  benchmark_simd.py     (MỚI — so sánh pure C vs AVX2)
  demo_micronet.py      (MỚI — inference model nhỏ)
  profile_mobilenet.py  (MỚI — profiling MobileNetV2)
```

### Runtime dispatch (không cần build riêng)

```c
// Tự động chọn backend lúc runtime
void alo_matmul_dispatch(float* C, float* A, float* B, int M, int K, int N) {
    if (alo_has_avx2()) {
        alo_matmul_avx2(C, A, B, M, K, N);    // 8-16x nhanh hơn
    } else if (alo_has_sse2()) {
        alo_matmul_sse2(C, A, B, M, K, N);    // 4x nhanh hơn
    } else {
        alo_matmul_pure_c(C, A, B, M, K, N);  // fallback hiện tại
    }
}
```

---

## 5. Kết quả mong đợi v0.5

| Metric | v0.4.1 (hiện tại) | v0.5 (mục tiêu) | Speedup |
|--------|-------------------|------------------|---------|
| MatMul 512×512 | 110ms / 2.4 GFLOPS | ~12ms / 22 GFLOPS | 8-10x |
| MobileNetV2 | 123ms / 8 inf/sec | ~18ms / 55 inf/sec | 6-8x |
| MicroNet (32×32) | chưa có | <100μs / 10K inf/sec | — |
| Memory profiling | không có | per-layer MAC + bytes | — |

### Khi có chip Viettel thật, cần thay đổi gì?

```
Chỉ cần viết 1 file: hal_viettel.c
─────────────────────────────────────
Thay: _mm256_add_ps()     → chip_vadd_f32()
Thay: _mm256_mul_ps()     → chip_vmul_f32()
Thay: _mm256_fmadd_ps()   → chip_vfma_f32()
Thay: _mm256_load_ps()    → chip_vload()
Thay: _mm256_store_ps()   → chip_vstore()
─────────────────────────────────────
Tổng: ~200-300 dòng code
Toàn bộ engine, ONNX loader, optimizer, encryption giữ nguyên
```

---

## 6. Tổng kết: Bức tranh toàn cảnh

```
v0.1-v0.4.1 (ĐÃ XONG)          v0.5 (SẮP LÀM)         Khi có chip
─────────────────────        ─────────────────        ─────────────
Software architecture        Hardware optimization    Hardware integration
  ✓ Inference engine          → SIMD (AVX2)            → Thay intrinsics
  ✓ ONNX loader               → Micro model            → Flash model vào chip
  ✓ Graph optimizer            → Profiler               → Đo trên chip thật
  ✓ INT8 quantization          → Memory budget          → Fit vào SRAM
  ✓ AES encryption             → Runtime dispatch       → Chip-specific backend
  ✓ MISRA-C safety             →                        →
  ✓ 57 tests PASS              →                        →
                                                          
         50%                        70%                      100%
```

**v0.5 không giả vờ có chip. v0.5 chứng minh mọi thứ sẵn sàng cho chip.**

---

*Tài liệu nội bộ — Alofen Project, 05/2026*
