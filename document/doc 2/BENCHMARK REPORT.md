# Benchmark Report

Tất cả số liệu trong tài liệu này là **thực đo**, trên hardware cụ thể, có thể reproduce bằng cách chạy scripts trong project.

---

## Môi trường đo

```
CPU     : Intel Core i7-11800H @ 2.30 GHz (Tiger Lake-H, 10nm)
         8 cores / 16 threads, turbo 4.6 GHz
SIMD    : SSE4.2, AVX2, AVX-512, FMA
Cache   : L1 48KB/core, L2 1.25MB/core, L3 24MB shared
RAM     : 24 GB DDR4-3200 (dual channel)
OS      : Windows 11 64-bit (Build 26200)
Compiler: GCC 15.2.0 (MinGW-w64), flags: -O2 -mavx2 -mfma
Python  : 3.10.11, NumPy 2.2.6
```

Script reproduce: `build\benchmark_simd.exe`, `python examples\benchmark.py`, `python examples\profile_mobilenet.py`, `python examples\demo_micronet.py`

---

## 1. GEMM Performance

### 1.1 Pure C vs AVX2+FMA (single-thread)

Đo bằng `benchmark_simd.exe`. Mỗi size chạy 5-50 lần, lấy trung bình.

| M×K×N | Pure C (ms) | Pure C (GFLOPS) | AVX2 (ms) | AVX2 (GFLOPS) | Speedup | Verify |
|-------|-------------|-----------------|-----------|---------------|---------|--------|
| 64×64×64 | 0.08 | 6.2 | 0.01 | 75.8 | 12.2x | OK |
| 128×128×128 | 0.68 | 6.2 | 0.07 | 59.6 | 9.7x | OK |
| 256×256×256 | 5.34 | 6.3 | 0.56 | 60.3 | 9.6x | OK |
| 512×512×512 | 42.95 | 6.3 | 4.05 | 66.3 | 10.6x | OK |
| 1024×1024×1024 | 394.22 | 5.4 | 33.64 | 63.8 | 11.7x | OK |

**Verify:** Output so sánh giữa pure C và AVX2, tolerance 1e-3 (do FP reordering). Tất cả OK.

**Phân tích:**
- Pure C ổn định ~6.2 GFLOPS (đạt ~67% theoretical single-core no-SIMD)
- AVX2 peak 75.8 GFLOPS ở 64×64 (data vừa L1 cache hoàn toàn)
- AVX2 giảm xuống 60-66 GFLOPS ở size lớn (L2/L3 bandwidth limit)
- 1024×1024 pure C giảm 5.4 GFLOPS (data vượt L3 → RAM bandwidth)

### 1.2 So sánh với NumPy (OpenBLAS/MKL)

Đo bằng `benchmark.py`. NumPy dùng multi-thread BLAS.

| Size | Alofen AVX2 | NumPy BLAS | Ratio |
|------|-------------|------------|-------|
| 64×64 | 59.6 GFLOPS | 104.9 GFLOPS | 0.57x |
| 128×128 | 69.9 GFLOPS | 86.5 GFLOPS | 0.81x |
| 256×256 | 72.7 GFLOPS | 269.1 GFLOPS | 0.27x |
| 512×512 | 62.0 GFLOPS | 366.8 GFLOPS | 0.17x |

**Phân tích:** Alofen single-thread AVX2 đạt 57-81% NumPy BLAS ở size nhỏ (cùng 1 thread). Ở size lớn NumPy dùng multi-thread → gap tăng. Đây là kết quả hợp lý cho hand-written GEMM vs highly-tuned BLAS.

---

## 2. Element-wise Operations

Đo bằng `benchmark_simd.exe`. 200 reps (n=100K) và 50 reps (n=1M).

### n = 100,000 (vừa L2 cache)

| Operation | Pure C | AVX2 | Speedup |
|-----------|--------|------|---------|
| vadd | 0.032ms | 0.011ms | 2.8x |
| vmul | 0.031ms | 0.011ms | 2.9x |
| vrelu | 0.031ms | 0.008ms | 3.9x |
| vdot | 0.090ms | 0.011ms | 7.9x |

### n = 1,000,000 (vượt L2, vào L3/RAM)

| Operation | Pure C | AVX2 | Speedup |
|-----------|--------|------|---------|
| vadd | 0.339ms | 0.227ms | 1.5x |
| vmul | 0.339ms | 0.222ms | 1.5x |
| vrelu | 0.320ms | 0.152ms | 2.1x |
| vdot | 0.897ms | 0.134ms | 6.7x |

**Phân tích:**
- n=100K: data vừa L2 → SIMD speedup theo đúng lý thuyết (4-8x)
- n=1M: data vượt L2 → memory bandwidth bottleneck, SIMD chỉ giúp 1.5-2x cho load/store-heavy ops
- vdot speedup cao nhất (8x) vì: 1 đọc, 1 FMA, không ghi → compute-bound, SIMD phát huy tối đa
- vrelu speedup tốt hơn vadd/vmul vì: `max(x, 0)` dùng 1 instruction (`_mm256_max_ps`) vs add/mul cũng 1 instruction nhưng có 2 loads

---

## 3. MobileNetV2 End-to-End

### 3.1 Inference latency qua các version

Đo bằng `validate_mobilenet.py` và `benchmark.py`. Input: [1, 3, 224, 224] random FP32.

| Version | Engine | Inference (avg) | Inference (min) | Throughput | GFLOPS |
|---------|--------|----------------|----------------|------------|--------|
| v0.3.2 | Pure C, no optimizer | 147 ms | 139 ms | 6.8 inf/s | — |
| v0.3.2 | Pure C, optimized | 139 ms | 127 ms | 7.2 inf/s | 2.16 |
| v0.4.1 | Pure C, MISRA-C | 123 ms | 115 ms | 8.1 inf/s | 2.44 |
| v0.5.2 | AVX2+FMA, optimized | 47 ms | 45 ms | 22 inf/s | 12.83 |

**Accuracy verification (tất cả versions):**

| Metric | Giá trị |
|--------|---------|
| Max absolute diff vs PyTorch | 3.82 × 10⁻⁹ |
| Mean absolute diff | 8.16 × 10⁻¹⁰ |
| Top-5 class match | Yes |
| Relative error | < 10⁻⁷ |

Diff giữ nguyên qua tất cả optimization stages — chứng minh optimization không ảnh hưởng numerical accuracy.

### 3.2 Graph optimization effect

| Metric | Trước | Sau | Thay đổi |
|--------|-------|-----|----------|
| Alive nodes | 100 | 65 | -35 (Clip/ReLU6 fused) |
| Dead nodes | 0 | 35 | |
| Inference | 50 ms | 46 ms | -8% |

35 Clip nodes (ReLU6 trong MobileNetV2) fused vào Conv2D. Speedup chỉ 8% vì element-wise Clip rất nhanh — tiết kiệm chính là memory bandwidth, không phải compute.

### 3.3 Per-layer profiler output (v0.5.2)

Đo bằng `profile_mobilenet.py`. 65 layers, tổng 46.9 ms.

**Top 10 layers (chiếm 62% tổng thời gian):**

| # | Layer | Type | Time (μs) | % | MACs | MAC/μs |
|---|-------|------|-----------|---|------|--------|
| 7 | node_Conv_831 | Conv2D 3×3 dw g=144 | 4,591 | 9.8% | 4.06M | 885 |
| 1 | node_Conv_813 | Conv2D 3×3 dw g=32 | 4,044 | 8.6% | 3.61M | 893 |
| 64 | node_Gemm_964 | Linear 1280→1000 | 3,671 | 7.8% | 1.28M | 349 |
| 4 | node_Conv_822 | Conv2D 3×3 dw g=96 | 3,011 | 6.4% | 2.71M | 900 |
| 3 | node_Conv_819 | Conv2D 1×1 96ch | 2,042 | 4.4% | 19.27M | 9,435 |
| 14 | node_Conv_849 | Conv2D 3×3 dw g=192 | 1,619 | 3.5% | 1.35M | 837 |
| 18 | node_Conv_858 | Conv2D 3×3 dw g=192 | 1,654 | 3.5% | 1.35M | 819 |
| 0 | node_Conv_810 | Conv2D 3×3 first | 1,251 | 2.7% | 10.84M | 8,664 |
| 4 | node_Conv_822 | Conv2D 3×3 dw g=96 | 1,287 | 2.7% | 1.02M | 790 |
| 40 | node_Conv_912 | Conv2D 3×3 dw g=576 | 1,091 | 2.3% | 1.02M | 931 |

**Phân tích efficiency theo layer type:**

| Type | Avg MAC/μs | Bottleneck? | Lý do |
|------|-----------|-------------|-------|
| Pointwise Conv (1×1) | 9,000 - 19,000 | Không | GEMM lớn, AVX2 hiệu quả |
| Standard Conv (3×3) | 8,000 - 13,000 | Không | GEMM vừa, cache-friendly |
| Depthwise Conv (g>1) | 800 - 930 | **Có** | GEMM rất nhỏ (1 channel/group), AVX2 overhead > benefit |
| Linear (Gemm) | 349 | **Có** | Matrix 1×1280 × 1280×1000 = thin, memory-bound |
| Add, Reshape, Pool | 0 MAC | Không | <100μs mỗi layer |

**Kết luận:** Depthwise Conv là bottleneck chính. Chiếm ~35% tổng thời gian nhưng chỉ ~15% tổng MACs. Giải pháp: viết depthwise kernel riêng, tính trực tiếp mà không qua im2col+GEMM.

---

## 4. MicroNet-Missile

Đo bằng `demo_micronet.py`. 1000 inference runs, input [1, 1, 32, 32] random FP32.

### 4.1 Latency

| Metric | Giá trị |
|--------|---------|
| Average | 651 μs |
| Minimum | 598 μs |
| P99 | 690 μs |
| Throughput | 1,537 inf/sec |
| Target | <1,000 μs | **ĐẠT** |

### 4.2 Model specs

| Metric | Giá trị |
|--------|---------|
| Architecture | 3×Conv2d(stride=2) + GAP + Linear |
| Parameters | 6,053 |
| FP32 size | 23.6 KB |
| INT8 size | 5.9 KB |
| MACs | 166,048 |
| FLOPs | 332,096 |

### 4.3 Memory budget (chip 256KB SRAM)

| Component | Bytes | KB |
|-----------|-------|----|
| Model weights (INT8) | 6,053 | 5.9 |
| Input buffer | 1,024 | 1.0 |
| Peak activation | 8,192 | 8.0 |
| Code + stack | 32,768 | 32.0 |
| **Total** | **48,037** | **46.9** |
| SRAM available | 262,144 | 256.0 |
| **Utilization** | | **18.3%** |

### 4.4 Chip latency estimate

| Chip config | MACs/cycle | Clock | Throughput | Est. latency |
|-------------|-----------|-------|-----------|-------------|
| No SIMD | 1 | 500 MHz | 0.5 GMAC/s | 332 μs |
| 4-wide SIMD | 4 | 500 MHz | 2.0 GMAC/s | 83 μs |
| 8-wide SIMD | 8 | 500 MHz | 4.0 GMAC/s | 42 μs |

Tất cả configurations đạt target <1 ms.

---

## 5. AES-128-CBC Encryption

Đo bằng `demo_encryption.py`.

| Metric | Giá trị |
|--------|---------|
| Encrypt time | 4.1 ms |
| Decrypt time | 2.8 ms |
| ONNX size | 10,172 bytes |
| Encrypted size | 1,644 bytes (16.2% of ONNX) |
| Diff (correct key) | 0.00 (bit-exact) |
| Wrong key output | NaN / Inf / garbage |
| File format | magic(8) + IV(16) + encrypted_tensors |

Encrypted file nhỏ hơn ONNX vì chỉ encrypt weight tensors (không encrypt graph structure, node names).

---

## 6. Code Quality

### 6.1 Compiler warnings

| File | v0.3.2 (trước MISRA) | v0.5.2 (sau MISRA) |
|------|---------------------|-------------------|
| tensor.c | 44 | 0 |
| conv.c | 43 | 0 |
| device.c | 41 | 0 |
| onnx.c | 58 | 0 |
| optimizer.c | 26 | 0 |
| crypto.c | 56 | 0 |
| safety.c | — | 0 |
| simd_kernels.c | — | 0 |
| profiler.c | — | 0 |
| **Total** | **268** | **0** |

### 6.2 Test suite

57 tests covering: tensor ops, matmul, INT8 quantization, scheduler, Conv2D (naive + im2col + fused), pooling, BatchNorm, flatten, reshape, concat, memory pool, graph optimizer (Conv+BN, activation, full pipeline), multi-channel Conv, MISRA safety (NULL handling, shape validation, overflow detection, diagnostics).

Tất cả 57 tests PASS trên cả Windows (i7-11800H) và Linux (server).

---

## 7. Tiến trình tối ưu tổng hợp

```
Version    Technique                    MobileNetV2    GEMM 512      Improvement
─────────  ───────────────────────────  ─────────────  ────────────  ───────────
v0.3.2     Baseline (naive C)           147 ms         110 ms        baseline
v0.3.2     + Graph optimizer            139 ms         110 ms        +6%
v0.4.1     + MISRA-C clean code         123 ms         110 ms        +16%*
v0.5.2     + AVX2+FMA SIMD              47 ms          4.05 ms       +213%

* MISRA-C cleanup cho phép GCC optimize tốt hơn (less undefined behavior = better optimization)
```
