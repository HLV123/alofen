# SIMD Acceleration & Hardware Readiness

> Giai đoạn: v0.5.0 → v0.5.2
> Mục tiêu: Chứng minh khả năng tối ưu phần cứng, sẵn sàng cho chip thật
> Máy phát triển: Intel Core i7-11800H @ 2.30GHz, 8 cores, AVX2+FMA, 24GB RAM
> Thời gian: 23/05/2026

---

## 1. Tổng quan v0.5

### Mục tiêu đặt ra

| # | Mục tiêu | Tiêu chí | Kết quả | Đạt? |
|---|----------|----------|---------|------|
| 1 | SIMD GEMM acceleration | Speedup 8-10x so với pure C | **12x** (76 GFLOPS) | ✅ Vượt |
| 2 | Tích hợp SIMD vào engine | MobileNetV2 inference nhanh hơn | **45ms** (từ 123ms, 2.7x) | ✅ |
| 3 | Giữ nguyên accuracy | max diff vs PyTorch không đổi | **3.82e-9** | ✅ Exact |
| 4 | Per-layer Profiler | Đo time, MACs, bottleneck mỗi layer | **65 layers, bottleneck #7 = 9.8%** | ✅ |
| 5 | MicroNet cho tên lửa | <50KB weights, <1ms inference | **5.9KB INT8, 651μs** | ✅ |
| 6 | Chip deployment estimate | Ước lượng latency trên chip 32nm | **42μs (real-time capable)** | ✅ |

**Kết luận: 6/6 mục tiêu đạt.**

---

## 2. Lịch sử 3 phiên bản v0.5

### v0.5.0 — SIMD Kernel + Benchmark riêng

**Thư mục:** `alofen-v0.5.0`

**Nội dung mới:**
- `include/alofen_simd.h` (114 dòng) — header SIMD với CPU feature detection
- `src/simd_kernels.c` (510 dòng) — AVX2+FMA kernels:
  - `alo_gemm_avx2()` — GEMM 4×8 micro-kernel với cache tiling (Mc=64, Nc=256, Kc=256)
  - `alo_vadd()`, `alo_vmul()`, `alo_vrelu()`, `alo_vclip()` — element-wise AVX2
  - `alo_vsum()`, `alo_vmax()`, `alo_vdot()` — reductions AVX2
  - `alo_detect_simd()` — runtime CPUID detection
  - Pure C fallback cho mọi kernel (chạy trên mọi platform)
- `tests/benchmark_simd.c` (217 dòng) — benchmark pure C vs AVX2
- `build.bat` thêm flags `-mavx2 -mfma`

**Hạn chế:** SIMD chỉ chạy trong benchmark riêng, chưa tích hợp vào engine chính. MobileNetV2 vẫn dùng pure C GEMM.

### v0.5.1 — Tích hợp SIMD vào Engine

**Thư mục:** `alofen-v0.5.1`

**Thay đổi so với v0.5.0:**
- `src/tensor.c` — `alo_matmul()` gọi `alo_gemm()` (SIMD dispatch) thay vì naive loop
- `src/optimizer.c` — `alo_conv2d_fused()` gọi `alo_gemm()` thay vì `_gemm_tiled()`
- `python/alofen/__init__.py` — tự động gọi `alo_simd_init()` khi import

**Kết quả:** MobileNetV2 giảm từ 123ms xuống **45ms** — AVX2 GEMM được dùng thật trong inference.

### v0.5.2 — Profiler + MicroNet

**Thư mục:** `alofen-v0.5.2`

**Nội dung mới:**
- `include/alofen_profile.h` (60 dòng) — profiler API
- `src/profiler.c` (134 dòng) — per-layer timing, MAC counting, memory tracking
- `src/conv.c` — graph executor tự động ghi profiler cho mỗi node
- `examples/profile_mobilenet.py` — profile MobileNetV2 65 layers
- `examples/demo_micronet.py` (177 dòng) — MicroNet-Missile:
  - Architecture: Conv2d(1→8→16→32) + GlobalAvgPool + Linear(32→5)
  - 6,053 params, 5.9KB INT8, 166K MACs
  - Memory budget analysis cho 256KB SRAM
  - Chip latency estimation (42μs on 500MHz)
- Python API: `alofen.profiler_enable()`, `alofen.profiler_report()`

---

## 3. Benchmark: Tất cả số liệu thực đo

### 3.1 SIMD GEMM — pure C vs AVX2+FMA

**Windows (i7-11800H @ 2.30GHz, GCC 15.2.0):**

| Size | Pure C | Pure C GFLOPS | AVX2+FMA | AVX2 GFLOPS | Speedup |
|------|--------|---------------|----------|-------------|---------|
| 64×64 | 0.08ms | 6.2 | 0.01ms | **75.8** | **12.2x** |
| 128×128 | 0.68ms | 6.2 | 0.07ms | **59.6** | **9.7x** |
| 256×256 | 5.34ms | 6.3 | 0.56ms | **60.3** | **9.6x** |
| 512×512 | 42.95ms | 6.3 | 4.05ms | **66.3** | **10.6x** |
| 1024×1024 | 394.22ms | 5.4 | 33.64ms | **63.8** | **11.7x** |

**Linux server (benchmark tham khảo):**

| Size | Pure C | Pure C GFLOPS | AVX2+FMA | AVX2 GFLOPS | Speedup |
|------|--------|---------------|----------|-------------|---------|
| 64×64 | 0.04ms | 14.4 | 0.01ms | **54.9** | **3.8x** |
| 128×128 | 0.29ms | 14.7 | 0.09ms | **46.9** | **3.2x** |
| 256×256 | 2.28ms | 14.7 | 0.89ms | **37.5** | **2.6x** |
| 512×512 | 18.08ms | 14.8 | 6.71ms | **40.0** | **2.7x** |
| 1024×1024 | 281.05ms | 7.6 | 61.62ms | **34.8** | **4.6x** |

**Ghi chú:** Linux server có pure C nhanh hơn (GCC tối ưu tốt hơn trên Linux), nên speedup AVX2 thấp hơn. Peak GFLOPS trên Windows cao hơn nhờ turbo boost i7-11800H.

### 3.2 Element-wise — pure C vs AVX2 (Windows)

| Operation | n=100K (C) | n=100K (AVX2) | Speedup | n=1M (C) | n=1M (AVX2) | Speedup |
|-----------|-----------|--------------|---------|----------|-------------|---------|
| vadd | 0.032ms | 0.011ms | **2.8x** | 0.339ms | 0.227ms | **1.5x** |
| vmul | 0.031ms | 0.011ms | **2.9x** | 0.339ms | 0.222ms | **1.5x** |
| vrelu | 0.031ms | 0.008ms | **3.9x** | 0.320ms | 0.152ms | **2.1x** |
| vdot | 0.090ms | 0.011ms | **7.9x** | 0.897ms | 0.134ms | **6.7x** |

**Ghi chú:** n=1M speedup thấp hơn vì memory bandwidth bottleneck (dữ liệu không vừa L2 cache).

### 3.3 MobileNetV2 End-to-End (Windows)

| Metric | v0.4.1 (pure C) | v0.5.0 (SIMD riêng) | v0.5.1 (tích hợp) | v0.5.2 (final) |
|--------|-----------------|---------------------|-------------------|----------------|
| Inference (avg) | 123ms | 123ms* | 47ms | **46.9ms** |
| Inference (min) | 115ms | 115ms* | 46ms | **46ms** |
| Throughput | 8.1 inf/sec | 8.1* | 22 inf/sec | **22 inf/sec** |
| GFLOPS | 2.44 | 2.44* | 6.60 | **12.83** |
| Max diff vs PyTorch | 3.82e-9 | 3.82e-9 | 3.82e-9 | **3.82e-9** |

*v0.5.0 SIMD chưa tích hợp vào engine, nên MobileNetV2 vẫn dùng pure C.

**Tiến trình tối ưu MobileNetV2 qua các phiên bản:**
```
v0.3.2 (pure C, no opt)  : 147ms  → baseline
v0.3.2 (pure C, opt)     : 139ms  → Conv+ReLU fusion (-5%)
v0.4.1 (pure C, MISRA)   : 123ms  → clean code, compiler optimize better (-11%)
v0.5.2 (AVX2, opt)       :  47ms  → SIMD GEMM (-62%)
                                     Tổng speedup: 3.1x
```

### 3.4 MobileNetV2 Per-Layer Profile (Windows, v0.5.2)

**Top 5 layers tốn thời gian nhất:**

| # | Layer | Type | Time | % Total | MACs | Efficiency |
|---|-------|------|------|---------|------|------------|
| 7 | node_Conv_831 | Conv2D 3×3 dw g=144 | 4,591μs | **9.8%** | 4.06M | 885 MAC/μs |
| 1 | node_Conv_813 | Conv2D 3×3 dw g=32 | 4,044μs | **8.6%** | 3.61M | 893 MAC/μs |
| 64 | node_Gemm_964 | Linear 1280→1000 | 3,671μs | **7.8%** | 1.28M | 349 MAC/μs |
| 4 | node_Conv_822 | Conv2D 3×3 dw g=96 | 3,011μs | **6.4%** | 2.71M | 900 MAC/μs |
| 3 | node_Conv_819 | Conv2D 1×1 pw | 2,042μs | **4.4%** | 19.27M | 9,435 MAC/μs |

**Phân tích:**
- **Depthwise conv (groups>1)** chiếm ~35% tổng thời gian nhưng chỉ có ~15% tổng MACs → **memory-bound**, GEMM nhỏ nên AVX2 overhead lớn
- **Pointwise conv (1×1)** hiệu quả nhất: 9,000-19,000 MAC/μs → **compute-bound**, AVX2 phát huy tối đa
- **Linear cuối** (Gemm 1280→1000) tốn 7.8% dù chỉ 1.28M MACs → matrix nhỏ, startup overhead
- **Tổng:** 300.77M MACs, 46.9ms, throughput 12.83 GFLOPS

### 3.5 MicroNet-Missile (Windows, v0.5.2)

| Metric | Giá trị |
|--------|---------|
| Architecture | Conv2d(1→8→16→32, stride=2) + GAP + Linear(32→5) |
| Parameters | 6,053 |
| FP32 size | 23.6 KB |
| INT8 size | **5.9 KB** |
| MACs | 166,048 |
| SRAM usage | 46.9 KB / 256 KB (**18.3%**) |
| Latency (i7 x86) | **651μs** avg, 598μs min |
| Latency (chip est.) | **42μs** (500MHz, 8 MAC/cycle) |
| Throughput (x86) | 1,537 inf/sec |
| Target | <1ms | **ĐẠT** |
| Fits SRAM | <256KB | **ĐẠT** |

---

## 4. Codebase v0.5.2

### Files mới trong v0.5

| File | Dòng | Mô tả |
|------|------|-------|
| `include/alofen_simd.h` | 114 | SIMD API, CPU detection, kernel declarations |
| `include/alofen_profile.h` | 60 | Profiler API |
| `src/simd_kernels.c` | 510 | AVX2+FMA GEMM, element-wise, reductions |
| `src/profiler.c` | 134 | Per-layer timing, MAC counting |
| `tests/benchmark_simd.c` | 217 | SIMD benchmark (pure C vs AVX2) |
| `examples/profile_mobilenet.py` | 45 | Profile MobileNetV2 |
| `examples/demo_micronet.py` | 177 | MicroNet-Missile demo |
| **Tổng mới** | **1,257** | |

### Files đã sửa trong v0.5

| File | Thay đổi |
|------|----------|
| `src/tensor.c` | `alo_matmul()` → gọi `alo_gemm()` SIMD dispatch |
| `src/optimizer.c` | `alo_conv2d_fused()` → gọi `alo_gemm()` thay `_gemm_tiled()` |
| `src/conv.c` | Graph executor thêm profiler instrumentation |
| `python/alofen/__init__.py` | Thêm `alo_simd_init()`, profiler bindings |
| `build.bat` | Thêm `-mavx2 -mfma`, thêm `profiler.c`, `simd_kernels.c` |

### Tổng codebase v0.5.2

| Thành phần | Dòng |
|------------|------|
| Headers (4 files) | 806 |
| C source (9 files) | 4,711 |
| Python frontend | 1,153 |
| Tests | 768 |
| Examples + Demos | 2,085 |
| **Tổng** | **~9,500** |

---

## 5. Thư mục dự án v0.5

```
alofen-v0.5.0/   ← SIMD kernels + benchmark riêng
alofen-v0.5.1/   ← Tích hợp SIMD vào engine (MobileNetV2 45ms)
alofen-v0.5.2/   ← Profiler + MicroNet (bản hoàn chỉnh)
hardware_readiness.md  ← Phân tích chi tiết hardware readiness
```

---

## 6. Kết luận

### Bức tranh software architecture hoàn chỉnh

```
┌──────────────────────────────────────────────────────────┐
│  Python Frontend (ctypes) — 1,153 dòng                   │
│  alofen.tensor, nn, optim, OnnxModel, profiler           │
├──────────────────────────────────────────────────────────┤
│  Inference Engine — 4,711 dòng C                         │
│  tensor.c → alo_gemm() ───┐                              │
│  conv.c (graph executor) ─┤── SIMD dispatch              │
│  optimizer.c (im2col)  ───┘                              │
│  onnx.c | crypto.c | safety.c | profiler.c               │
├──────────────────────────────────────────────────────────┤
│  SIMD Layer — simd_kernels.c (510 dòng)                  │
│  ┌───────────┐  ┌─────────┐  ┌──────────────┐            │
│  │ Pure C    │  │  AVX2   │  │ Chip backend │            │
│  │ (fallback)│  │ +FMA    │  │ (chưa viết)  │            │
│  └───────────┘  └─────────┘  └──────────────┘            │
└──────────────────────────────────────────────────────────┘
```

### Khi có chip Viettel, cần thay đổi gì?

**Không cần thay đổi gì trong engine.** Chỉ cần viết thêm 1 file backend mới — xem chi tiết trong `chip_porting_guide.md`.

---

*Cập nhật: 23/05/2026*
