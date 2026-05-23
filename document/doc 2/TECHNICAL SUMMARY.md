# Alofen — Technical Summary

## Bài toán

Chạy inference model CNN (MobileNetV2, 3.5M params) trên chip embedded 32nm với 256KB SRAM, đạt real-time (<10ms), không phụ thuộc thư viện ngoài, tuân thủ MISRA-C 2012.

## Giải pháp

Inference engine viết từ đầu bằng C, bao gồm ONNX protobuf parser tự viết, graph optimizer (Conv+BN/ReLU fusion), im2col Conv2D với AVX2+FMA SIMD GEMM, INT8 symmetric quantization, AES-128-CBC model encryption, per-layer profiler, và memory pool zero-malloc inference. Python frontend qua ctypes FFI.

## Kiến trúc

```
                    Python (ctypes FFI)
                           │
          ┌────────────────┼────────────────┐
          │                │                │
     OnnxModel        nn.Sequential     Profiler
          │                │                │
          ▼                ▼                ▼
    ┌─────────────────────────────────────────────┐
    │              C Backend (5,500 LOC)          │
    │                                             │
    │  onnx.c ──► AloGraph ──► optimizer.c        │
    │                              │              │
    │              conv.c ◄────────┘              │
    │                │                            │
    │                ▼                            │
    │           im2col + alo_gemm()               │
    │                │                            │
    │       ┌────────┼────────┐                   │
    │       │        │        │                   │
    │    Pure C    AVX2    [Chip]                 │
    │   (fallback) +FMA   (future)                │
    │                                             │
    │  crypto.c │ safety.c │ profiler.c           │
    └─────────────────────────────────────────────┘
```

Dispatch point duy nhất: `alo_gemm()`. Khi có chip spec mới, viết 1 file backend (~200 dòng), toàn bộ engine giữ nguyên.

## Số liệu đo được

**GEMM (Intel i7-11800H, single-thread):**

| Size | Pure C | AVX2+FMA | Speedup |
|------|--------|----------|---------|
| 64×64 | 6.2 GFLOPS | 75.8 GFLOPS | 12.2x |
| 512×512 | 6.3 GFLOPS | 66.3 GFLOPS | 10.6x |
| 1024×1024 | 5.4 GFLOPS | 63.8 GFLOPS | 11.7x |

**MobileNetV2 (100 ONNX nodes → 65 sau optimize):**

| Metric | Giá trị |
|--------|---------|
| Inference | 47 ms (22 inf/sec) |
| Max diff vs PyTorch | 3.82 × 10⁻⁹ |
| Top-5 match | Yes |
| Throughput | 12.83 GFLOPS |
| Bottleneck | Depthwise Conv #7 (9.8%) |

**MicroNet (model cho embedded, 5 classes, 32×32 input):**

| Metric | Giá trị |
|--------|---------|
| Parameters | 6,053 (5.9 KB INT8) |
| SRAM usage | 46.9 KB / 256 KB (18%) |
| Latency (x86) | 651 μs |
| Latency (chip est. 500MHz, 8 MAC/cycle) | 42 μs |
| MACs | 166,048 |

**Code quality:**

| Metric | Giá trị |
|--------|---------|
| gcc -Wall -Wextra warnings | 0 |
| Unit tests | 57/57 pass |
| Codebase | ~9,500 LOC (C + Python) |
| External dependencies | 0 |
| MISRA-C rules checked | 8 (Rule 8.4, 10.1, 10.3, 11.5, 12.1, 15.5, 17.7, 21.3) |

## Scope và giới hạn

**Có:** Inference FP32/INT8, ONNX import, graph optimization, SIMD GEMM, AES-128, MISRA-C safety, per-layer profiling, memory pool.

**Không có:** Training on-device, multi-thread, DMA, power management, chip-specific backend (chưa có chip spec). Depthwise Conv chưa có SIMD kernel riêng — vẫn đi qua im2col+GEMM nhỏ, là bottleneck chính (35% thời gian MobileNetV2).

## Cấu trúc source

```
include/   alofen.h (424) + alofen_safety.h (208) + alofen_simd.h (114) + alofen_profile.h (60)
src/       tensor.c (1022) + conv.c (740) + onnx.c (778) + optimizer.c (586)
           simd_kernels.c (510) + crypto.c (397) + device.c (377) + safety.c (167) + profiler.c (134)
python/    __init__.py (1153)
tests/     test_basic.c (551) + benchmark_simd.c (217)
```
