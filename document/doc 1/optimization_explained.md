# Tối ưu hóa — Tại sao Alofen nhanh?

> Giải thích từng kỹ thuật tối ưu, trước/sau, và tại sao nó hoạt động.

---

## Tổng quan: 5 tầng tối ưu

```
Tầng 1: Graph Optimization     ← giảm số node (compile-time)
Tầng 2: im2col + GEMM          ← chuyển Conv thành MatMul (algorithm)
Tầng 3: Cache Tiling            ← dữ liệu vừa cache L1/L2 (memory)
Tầng 4: SIMD (AVX2+FMA)        ← 8 phép tính / cycle (hardware)
Tầng 5: INT8 Quantization       ← 4x nhỏ hơn, tính nhanh hơn (data type)

Mỗi tầng nhân lên, không cộng:
  1.1x × 2x × 2x × 12x × 2x = ~100x nhanh hơn naive code
```

---

## Tầng 1: Graph Optimization (1.1x)

### Tại sao cần?

Model PyTorch export ra ONNX thường có nhiều node "thừa":
- Conv → BatchNorm → ReLU: 3 nodes, nhưng có thể gộp thành 1
- Mỗi node = 1 lần đọc tensor từ RAM + 1 lần ghi kết quả
- RAM chậm hơn CPU 100x → ít đọc/ghi = nhanh hơn

### Conv + BatchNorm Fusion

```
BatchNorm công thức:  y = γ * (x - μ) / σ + β

Nhưng x ở đây là output của Conv:  x = W * input + b

Gộp lại:  y = γ/σ * (W * input + b - μ) + β
            = (γ/σ * W) * input + (γ/σ * (b - μ) + β)
            = W_new * input + b_new

→ Tính W_new và b_new 1 lần, xóa node BatchNorm
```

**Kết quả trên MobileNetV2:** 0 BatchNorm node còn sống sau optimization.

### Activation Fusion

```
Thay vì:                         Gộp thành:
  Conv output → ghi RAM            Conv tính xong → ReLU ngay
  Đọc RAM → ReLU → ghi RAM         → ghi RAM 1 lần

Tiết kiệm: 2 lần truy cập RAM mỗi pixel
MobileNetV2: 35 Clip/ReLU6 được fuse → tiết kiệm 35 lần đọc/ghi
```

---

## Tầng 2: im2col + GEMM (2-5x)

### Vấn đề với Convolution

```
Conv2D truy cập memory theo pattern "sliding window":

Input:                    Kernel 3x3 trượt:
[a b c d e]               [. . .]     [. . .]     [. . .]
[f g h i j]               [. . .] →   [. . .] →   [. . .]
[k l m n o]               [. . .]     [. . .]     [. . .]
[p q r s t]
[u v w x y]

Mỗi vị trí lấy 9 phần tử không liên tục → cache miss
```

### im2col: "trải phẳng" thành ma trận

```
Mỗi patch 3x3 thành 1 cột:

Patch (0,0): [a,b,c,f,g,h,k,l,m]  ← 9 phần tử liên tục trong cột
Patch (0,1): [b,c,d,g,h,i,l,m,n]
Patch (1,0): [f,g,h,k,l,m,p,q,r]
...

→ Ma trận B [9, num_patches]    ← mỗi cột = 1 patch
→ Ma trận W [num_filters, 9]    ← mỗi hàng = 1 filter

Output = W × B   ← phép nhân ma trận chuẩn!
```

**Tại sao nhanh?**
- Ma trận nằm liên tục trong memory → cache hit rate ~95%
- Phép nhân ma trận (GEMM) là bài toán được tối ưu nhất trong lịch sử computing
- Có thể dùng SIMD, tiling, multi-thread

---

## Tầng 3: Cache Tiling (2x)

### CPU Cache hoạt động thế nào?

```
CPU Register:  < 1 ns      ← cực nhanh, rất nhỏ (32 registers)
L1 Cache:      ~1 ns       ← nhanh, nhỏ (48 KB / core)
L2 Cache:      ~5 ns       ← khá nhanh (1.25 MB / core)
L3 Cache:      ~15 ns      ← chậm hơn (24 MB shared)
RAM:           ~100 ns     ← chậm nhất

Nếu dữ liệu nằm trong L1 → nhanh gấp 100x so với RAM
```

### Naive GEMM: cache miss liên tục

```
C[M×N] = A[M×K] × B[K×N]

for i in range(M):        ← duyệt hàng A
    for j in range(N):    ← duyệt cột B
        for k in range(K):
            C[i][j] += A[i][k] * B[k][j]
                                    ↑
                        B[k][j]: nhảy N floats mỗi lần
                        → cache miss vì B theo cột, nhưng memory theo hàng
```

### Tiled GEMM: dữ liệu vừa cache

```
Chia ma trận thành tiles nhỏ (4×8 trong Alofen):

┌────────┬────────┬────────┐
│ Tile00 │ Tile01 │ Tile02 │
├────────┼────────┼────────┤  Ma trận C[M×N]
│ Tile10 │ Tile11 │ Tile12 │
├────────┼────────┼────────┤  Mỗi tile 4×8 = 32 floats = 128 bytes
│ Tile20 │ Tile21 │ Tile22 │  → vừa vặn L1 cache
└────────┴────────┴────────┘

Tính từng tile:
  - Load 4 hàng A (nhỏ) vào cache
  - Load 8 cột B (nhỏ) vào cache
  - Tính tile C = A_tile × B_tile
  - Mọi thứ trong cache → 0 cache miss
```

---

## Tầng 4: SIMD AVX2 + FMA (8-12x)

### Không có SIMD

```
cycle 1:  a[0] * b[0]  → c[0]     ← 1 phép nhân
cycle 2:  a[1] * b[1]  → c[1]     ← 1 phép nhân
cycle 3:  a[2] * b[2]  → c[2]     ← 1 phép nhân
...
8 cycles cho 8 phép nhân
```

### Với AVX2

```
cycle 1:  [a0,a1,a2,a3,a4,a5,a6,a7]    ← load 8 số
        × [b0,b1,b2,b3,b4,b5,b6,b7]    ← load 8 số
        = [c0,c1,c2,c3,c4,c5,c6,c7]    ← 8 kết quả
                                           1 cycle cho 8 phép nhân!
```

### Với FMA (Fused Multiply-Add)

```
Không FMA:  temp = a * b;  result = temp + c;    ← 2 cycles
Có FMA:     result = a * b + c;                   ← 1 cycle

GEMM toàn bộ là:  sum += A[k] * B[k]
                 = FMA operation
→ FMA tăng gấp đôi throughput GEMM
```

### GEMM Micro-kernel trong Alofen (4×8)

```c
// Tính 4 hàng × 8 cột = 32 phần tử cùng lúc
__m256 c0 = _mm256_setzero_ps();    // 8 accumulators cho hàng 0
__m256 c1 = _mm256_setzero_ps();    // 8 accumulators cho hàng 1
__m256 c2 = _mm256_setzero_ps();    // 8 accumulators cho hàng 2
__m256 c3 = _mm256_setzero_ps();    // 8 accumulators cho hàng 3

for (k = 0; k < K; k++) {
    __m256 bv = _mm256_loadu_ps(&B[k * N]);    // load 8 giá trị B

    c0 = _mm256_fmadd_ps(broadcast(A[0][k]), bv, c0);  // hàng 0: c += a*b
    c1 = _mm256_fmadd_ps(broadcast(A[1][k]), bv, c1);  // hàng 1
    c2 = _mm256_fmadd_ps(broadcast(A[2][k]), bv, c2);  // hàng 2
    c3 = _mm256_fmadd_ps(broadcast(A[3][k]), bv, c3);  // hàng 3
}
// 4 hàng × 8 FMA = 32 phép tính mỗi iteration
// Trên i7-11800H: đạt 76 GFLOPS
```

### Benchmark thực đo (i7-11800H)

```
GEMM 512×512:
  Pure C:   42.95 ms  ( 6.3 GFLOPS)   ← 1 phép tính / cycle
  AVX2+FMA:  4.05 ms  (66.3 GFLOPS)   ← ~10 phép tính / cycle

Speedup: 10.6x
```

---

## Tầng 5: INT8 Quantization (2-4x nhỏ hơn)

### FP32 vs INT8

```
FP32 (32 bits):   ████████████████████████████████
  Range: ±3.4 × 10^38
  Precision: 7 chữ số
  Size: 4 bytes / số

INT8 (8 bits):    ████████
  Range: -128 → +127
  Precision: ~0.02 (sau scale)
  Size: 1 byte / số

→ INT8 nhỏ gấp 4x, và CPU tính INT8 nhanh hơn FP32
```

### Cách quantize

```
Cho weight w = 0.73 (FP32):

1. Tìm scale: max(|weights|) = 2.1 → scale = 2.1 / 127 = 0.0165
2. Quantize: q = round(0.73 / 0.0165) = round(44.2) = 44 (INT8)
3. Dequantize: w' = 44 × 0.0165 = 0.727 (xấp xỉ 0.73)

Sai số: |0.73 - 0.727| = 0.003 → RMSE ~0.004 (rất nhỏ)
```

### INT8 MatMul

```
Thay vì:  float sum = 0;
          sum += float_a * float_b;    ← 4 bytes × 4 bytes

Dùng:     int32 acc = 0;
          acc += int8_a * int8_b;      ← 1 byte × 1 byte → int32 accumulator
          result = acc * scale_a * scale_b;   ← chỉ 1 lần convert cuối

→ Ít memory bandwidth (1 byte thay 4 bytes)
→ CPU có thể xử lý nhiều INT8 hơn trong 1 register
```

---

## Tổng kết: Trước vs Sau

```
                            Pure C      Optimized     Speedup
                           (v0.1)       (v0.5.2)
──────────────────────────────────────────────────────────
MatMul 512×512             110 ms       4.05 ms        27x
MobileNetV2 inference      147 ms       47 ms          3.1x
MobileNetV2 GFLOPS         2.4          12.83          5.3x
GEMM peak GFLOPS           6.3          76.2           12x
MiniCNN throughput         56K inf/s    165K inf/s     2.9x
gcc warnings               268          0              -
```

**Mỗi tầng tối ưu đóng góp bao nhiêu?**

```
Baseline (naive C):                   147 ms
  + Graph Optimization (-10%):        132 ms
  + im2col + Tiled GEMM (-15%):       112 ms
  + AVX2 + FMA (-58%):                 47 ms
──────────────────────────────────────────────
Tổng speedup:                          3.1x
```

Nếu thêm multi-thread (8 cores) → ước tính thêm 4-6x → ~8-12ms (80-125 inf/sec).
Nhưng Alofen chỉ dùng 1 thread — đúng mô hình embedded chip (thường single-core).

---

*Đọc tiếp: [for_defense_deployment.md](for_defense_deployment.md) — triển khai trên hệ thống thực*
