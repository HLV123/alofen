# Inference Pipeline — Từ ONNX đến kết quả

> Giải thích chi tiết cách Alofen chạy 1 model AI, từng bước.

---

## 1. File ONNX chứa gì?

Khi bạn export model từ PyTorch, file `.onnx` chứa:

```
mobilenetv2.onnx (14 MB)
├── Graph definition
│   ├── Node 0: Conv2D (kernel=3x3, stride=2, padding=1)
│   ├── Node 1: Clip (min=0, max=6)  ← ReLU6
│   ├── Node 2: Conv2D (depthwise, groups=32)
│   ├── ...
│   └── Node 99: Gemm (1280 → 1000)
├── Weights (tensors)
│   ├── conv1.weight: [32, 3, 3, 3] = 864 floats
│   ├── conv1.bias: [32] = 32 floats
│   ├── ...
│   └── classifier.weight: [1000, 1280] = 1,280,000 floats
└── Input/Output info
    ├── input: [1, 3, 224, 224]
    └── output: [1, 1000]

Tổng: 3,469,766 tham số = 13.5 MB (FP32)
```

**ONNX dùng format Protobuf** (binary, compact). Alofen tự viết parser đọc format này — không dùng thư viện protobuf của Google.

---

## 2. Bước 1: Parse ONNX → Graph

```
File binary (.onnx)
    │
    │  onnx.c: alo_load_onnx()
    │  → đọc từng byte, decode protobuf fields
    │  → nhận diện: đây là Conv, đây là ReLU, đây là Add...
    │  → đọc weights từ binary → tạo AloTensor
    │
    ▼
AloGraph
├── nodes[100]     ← 100 operations (Conv, ReLU, Add, ...)
├── tensors[158]   ← 158 tensors (weights + activations)
├── input_ids[1]   ← tensor #57 là input
└── output_ids[1]  ← tensor #58 là output
```

**Mỗi node chứa:**
```
AloGraphNode {
    type     = ALO_NODE_CONV2D
    name     = "node_Conv_810"
    input_ids  = [57, 0]      ← tensor 57 (input), tensor 0 (weight)
    output_ids = [60]         ← tensor 60 (output)
    kernel_h = 3, kernel_w = 3
    stride_h = 2, stride_w = 2
    pad_h = 1, pad_w = 1
    groups = 1
}
```

---

## 3. Bước 2: Graph Optimization

Trước khi chạy, optimizer gộp các node để giảm memory access:

### Conv + BatchNorm Fusion

```
TRƯỚC (2 nodes):
                     ┌─────────┐     ┌───────────┐
  input ──────────►  │ Conv2D  │ ──► │ BatchNorm │ ──► output
                     │ W, b    │     │ γ, β, μ, σ│
                     └─────────┘     └───────────┘
                     Đọc input       Đọc Conv output     ← 2 lần đọc memory
                     Ghi output      Ghi BN output       ← 2 lần ghi memory

SAU (1 node):
                     ┌──────────────────┐
  input ──────────►  │ Conv2D           │ ──► output
                     │ W'= W*γ/σ        │
                     │ b'= (b-μ)*γ/σ+β  │
                     └──────────────────┘
                     Đọc input 1 lần  ← 1 lần đọc memory
                     Ghi output 1 lần ← 1 lần ghi memory

Công thức: W_new = W * (γ / σ)
           b_new = (b - μ) * (γ / σ) + β

Tính 1 lần trước khi inference → BN "biến mất" hoàn toàn.
```

### Activation Fusion

```
TRƯỚC:
  Conv2D ──► tensor ──► ReLU ──► tensor
          ↑ ghi      ↑ đọc    ↑ ghi    (3 memory ops)

SAU:
  Conv2D[+ReLU] ──► tensor
  Trong vòng lặp Conv:
    value = dot_product(weight, input) + bias;
    if (value < 0) value = 0;  ← ReLU ngay tại chỗ
                                  (1 memory op, tiết kiệm 2)
```

### Kết quả trên MobileNetV2

```
Trước optimization: 100 nodes
Sau optimization:    65 nodes (35 Clip/ReLU6 fused vào Conv)

Tiết kiệm: 35 lần đọc/ghi tensor trung gian
Speedup:    ~1.1x (10% nhanh hơn)
```

---

## 4. Bước 3: Chạy Inference (Graph Execute)

Graph executor duyệt từng node theo thứ tự:

```
for (int i = 0; i < num_nodes; i++) {
    node = graph.nodes[i];
    if (node.dead) continue;          ← bỏ qua node đã bị optimizer loại

    switch (node.type) {
        case CONV2D:  out = alo_conv2d_fused(...);  break;
        case RELU:    out = alo_relu(...);           break;
        case MAXPOOL: out = alo_maxpool2d(...);      break;
        case ADD:     out = alo_add(...);            break;
        case LINEAR:  out = alo_linear(...);         break;
        ...
    }

    graph.tensors[node.output_id] = out;  ← lưu kết quả
}
```

---

## 5. Conv2D — phép tính tốn nhất

Conv2D chiếm **~85% thời gian inference**. Alofen dùng kỹ thuật **im2col + GEMM**:

### Naive Conv2D (chậm)

```
Cho mỗi pixel output:
  Lấy patch 3x3 từ input
  Nhân chấm (dot product) với kernel 3x3
  = 1 giá trị output

Vấn đề: truy cập memory không liên tục, CPU cache không hiệu quả
```

### im2col + GEMM (nhanh)

```
Bước 1: im2col — "trải phẳng" tất cả patches thành ma trận

Input [1, 3, 8, 8]:              im2col → Ma trận B [27, 64]:
┌───────────┐                    ┌─────────────────────────┐
│ . . . . . │ patch 3x3          │ patch0  patch1  ... p63 │
│ . ■ ■ ■ . │ tại (1,1)    →     │ [27]    [27]    ... [27]│
│ . ■ ■ ■ . │                    │                         │
│ . ■ ■ ■ . │                    │ 27 = 3ch × 3h × 3w      │
│ . . . . . │                    │ 64 = 8h × 8w output     │
└───────────┘                    └─────────────────────────┘

Bước 2: GEMM — nhân ma trận (cực nhanh nhờ cache + SIMD)

Weight [16, 27] × im2col [27, 64] = Output [16, 64]
  (16 filters)     (27 per patch)     (16 channels, 8x8)

Đây là phép nhân ma trận thông thường → dùng được AVX2!
```

**Tại sao nhanh hơn?**
```
Naive: truy cập memory nhảy lung tung → cache miss liên tục
GEMM:  2 ma trận nằm liên tục trong memory → cache hit ~95%
AVX2:  xử lý 8 phép nhân cùng lúc → 8x throughput

Kết quả: GEMM + AVX2 nhanh hơn naive 10-50x
```

---

## 6. SIMD — xử lý 8 số cùng lúc

```
Pure C (1 số/lần):
  for (i = 0; i < n; i++)
      c[i] = a[i] + b[i];       ← 1 phép cộng / cycle

AVX2 (8 số/lần):
  for (i = 0; i < n; i += 8) {
      va = load_8_floats(&a[i]);  ← đọc 8 số vào 1 register 256-bit
      vb = load_8_floats(&b[i]);
      vc = add_8_floats(va, vb);  ← cộng 8 cặp cùng lúc
      store_8_floats(&c[i], vc);
  }                               ← 8 phép cộng / cycle

  ┌────────────────────────────────────────────────────────────┐
  │  256-bit AVX2 register                                     │
  │  [float0|float1|float2|float3|float4|float5|float6|float7] │
  │   32bit  32bit  32bit  32bit  32bit  32bit  32bit  32bit   │
  └────────────────────────────────────────────────────────────┘
```

**FMA (Fused Multiply-Add):** tính `a × b + c` trong 1 cycle thay vì 2.
Rất quan trọng cho GEMM vì toàn bộ là phép `sum += a[k] * b[k]`.

---

## 7. Kết quả: MobileNetV2 chạy 45ms

```
Profile output (65 layers):

Layer 0   Conv2D 3x3 s2      1,251 μs  │████░░░░░░░│  2.7%
Layer 1   Conv2D 3x3 dw      4,044 μs  │████████░░░│  8.6%   ← depthwise
Layer 7   Conv2D 3x3 dw      4,591 μs  │█████████░░│  9.8%   ← BOTTLENECK
Layer 64  Linear 1280→1000   3,671 μs  │███████░░░░│  7.8%
...
(55 layers khác)              33,341 μs  │...............│ 71.1%
──────────────────────────────────────────────────────
Total                         46,898 μs  = 46.9 ms

Tổng MACs: 300,774,272 (300 triệu phép nhân-cộng)
Throughput: 12.83 GFLOPS
```

**Bottleneck:** Depthwise Conv (groups=144) tốn nhiều thời gian dù ít MACs
→ lý do: GEMM rất nhỏ (mỗi group chỉ 1 channel) → AVX2 overhead lớn hơn benefit
→ giải pháp tương lai: viết kernel depthwise riêng, không qua im2col

---

## 8. Tóm tắt pipeline

```
ONNX file
    │
    │  [1] Parse protobuf → AloGraph (100 nodes)
    ▼
AloGraph
    │
    │  [2] Optimize: Conv+BN fusion, ReLU fusion → 65 nodes
    ▼
Optimized Graph
    │
    │  [3] Execute node by node:
    │      Conv2D → im2col → alo_gemm(AVX2) → fused ReLU
    │      MaxPool → loop
    │      Add → alo_vadd(AVX2)
    │      Linear → alo_gemm(AVX2)
    ▼
Output [1, 1000]
    │
    │  argmax → predicted class
    ▼
"Class 281: tabby cat" (ví dụ)
```

---

*Đọc tiếp: [optimization_explained.md](optimization_explained.md) — tại sao Alofen nhanh*
