# Kiến trúc hệ thống Alofen

> Dành cho người biết Deep Learning cơ bản, muốn hiểu bên trong engine hoạt động thế nào.

---

## 1. Bức tranh tổng thể

Khi bạn viết `model(input)` trong Python, đây là những gì xảy ra:

```
Python (bạn viết code ở đây)
    │
    │  alofen.tensor(data)
    │  model = alofen.nn.Sequential(...)
    │  output = model(input)
    │
    ▼
ctypes FFI (cầu nối Python → C)
    │
    │  Chuyển NumPy array → con trỏ float*
    │  Gọi hàm C: alo_conv2d(), alo_relu(), alo_matmul()
    │
    ▼
C Backend (tính toán thật xảy ra ở đây)
    │
    │  alo_gemm() → dispatch tới:
    │    ├── AVX2+FMA (nếu CPU hỗ trợ) → 8 phép tính/cycle
    │    └── Pure C (fallback)          → 1 phép tính/cycle
    │
    ▼
Kết quả trả về Python (NumPy array)
```

**Tại sao kiến trúc 2 lớp (Python + C)?**
- Python: dễ viết, dễ debug, quen thuộc với ML engineer
- C: nhanh gấp 100x Python, chạy được trên embedded chip
- ctypes: Python gọi C trực tiếp, không cần compile binding phức tạp

---

## 2. Tensor — đơn vị dữ liệu cơ bản

Trong PyTorch bạn dùng `torch.Tensor`. Trong Alofen, tensor được định nghĩa bằng struct C:

```
┌─────────────────────────────────────────────────┐
│  AloTensor (152 bytes trên 64-bit)              │
├─────────────────────────────────────────────────┤
│  data ──────────► [1.0, 2.0, 3.0, 4.0, ...]     │  float* (dữ liệu FP32)
│  data_int8 ────► [127, -45, 23, ...]            │  int8_t* (dữ liệu INT8)
│  grad ─────────► [0.1, -0.3, ...]               │  float* (gradient cho backprop)
│  shape          = [1, 3, 224, 224]              │  kích thước mỗi chiều
│  strides        = [150528, 50176, 224, 1]       │  bước nhảy trong memory
│  ndim           = 4                             │  số chiều
│  size           = 150528                        │  tổng số phần tử
│  dtype          = ALO_FLOAT32                   │  kiểu dữ liệu
│  requires_grad  = 0                             │  có cần tính gradient?
│  qparams.scale  = 0.015                         │  tham số quantization
└─────────────────────────────────────────────────┘
```

**So sánh với PyTorch:**
```
PyTorch:  x = torch.randn(1, 3, 224, 224)    # tạo tensor
Alofen:   x = alofen.tensor(np.randn(...))    # tạo tensor

PyTorch:  y = model(x)       # inference
Alofen:   y = model(x)       # inference (cú pháp giống hệt)
```

Khác biệt: PyTorch tensor sống trong Python runtime (nặng), Alofen tensor sống trong C memory (nhẹ, nhanh).

---

## 3. Cách Python nói chuyện với C (ctypes)

```
Python                          C
──────                          ─
x = alofen.tensor([[1,2],[3,4]])
    │
    │  Bên trong __init__.py:
    │  1. Chuyển list → NumPy array (float32)
    │  2. Lấy con trỏ: data_ptr = arr.ctypes.data
    │  3. Gọi C: _lib.alo_tensor_from_data(data_ptr, shape, ndim)
    │                                       │
    ▼                                       ▼
                                 AloTensor* alo_tensor_from_data(
                                     float* data,
                                     int* shape,
                                     int ndim
                                 ) {
                                     // calloc → copy data → return pointer
                                 }
    │
    │  4. Nhận lại con trỏ (c_void_p)
    │  5. Wrap thành Python object: Tensor(ptr)
    ▼
x.shape  → (2, 2)
x.data   → [[1, 2], [3, 4]]   # đọc từ C memory về NumPy
```

**Tất cả phép tính (matmul, conv2d, relu) đều đi theo flow này:**
```
Python gọi → ctypes chuyển → C tính toán → ctypes trả về → Python nhận
```

---

## 4. Module map — file nào làm gì

```
include/alofen.h ─────────── API chính: struct, function declarations
     │
     ├── src/tensor.c ─────── Tensor: tạo, cộng, trừ, nhân, matmul, relu
     │                         autograd (backward), SGD optimizer
     │                         ↓ gọi
     │                    alo_gemm() ──→ src/simd_kernels.c (AVX2 hoặc pure C)
     │
     ├── src/conv.c ───────── Conv2D, Pooling, BatchNorm, Flatten
     │                         Graph executor (chạy ONNX model node by node)
     │                         ↓ gọi
     │                    src/optimizer.c ──→ im2col + GEMM (SIMD)
     │
     ├── src/onnx.c ───────── Đọc file .onnx (protobuf parser tự viết)
     │                         Tạo computation graph từ ONNX
     │
     ├── src/crypto.c ─────── AES-128-CBC: encrypt/decrypt model weights
     │
     ├── src/safety.c ─────── MISRA-C: error codes, validation, diagnostics
     │
     ├── src/profiler.c ───── Đo thời gian + MACs mỗi layer
     │
     └── src/device.c ─────── Virtual chip emulator (4 cores, scheduler)

python/alofen/__init__.py ── Python frontend: Tensor class, nn.Sequential,
                              OnnxModel, SGD optimizer, ctypes bindings
```

---

## 5. nn.Sequential — giống PyTorch

```python
# PyTorch                              # Alofen
model = torch.nn.Sequential(            model = alofen.nn.Sequential(
    torch.nn.Conv2d(1, 8, 3, padding=1),    alofen.nn.Conv2d(1, 8, 3, padding=1),
    torch.nn.ReLU(),                         alofen.nn.ReLU(),
    torch.nn.MaxPool2d(2),                   alofen.nn.MaxPool2d(2),
    torch.nn.Flatten(),                      alofen.nn.Flatten(),
    torch.nn.Linear(8*4*4, 10),              alofen.nn.Linear(8*4*4, 10),
)                                        )
output = model(input)                    output = model(input)
```

**Mỗi layer trong Alofen gọi 1 hàm C:**
```
nn.Conv2d(...)   →  _lib.alo_conv2d_fused(input_ptr, weight_ptr, ...)
nn.ReLU()        →  _lib.alo_relu(input_ptr)
nn.MaxPool2d(2)  →  _lib.alo_maxpool2d(input_ptr, 2, 2, 2, 2, 0, 0)
nn.Linear(m, n)  →  _lib.alo_linear(input_ptr, weight_ptr, bias_ptr)
```

---

## 6. ONNX Model — load model PyTorch đã train

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  PyTorch     │     │  File ONNX   │     │  Alofen      │
│  (train)     │ ──► │  (.onnx)     │ ──► │  (inference) │
│              │     │              │     │              │
│  model.pth   │     │  protobuf    │     │  AloGraph    │
│  → export    │     │  format      │     │  → run       │
└──────────────┘     └──────────────┘     └──────────────┘

Bước 1: Train model bằng PyTorch (trên PC/GPU)
Bước 2: Export sang ONNX: torch.onnx.export(model, ...)
Bước 3: Alofen load ONNX: model = alofen.OnnxModel("model.onnx")
Bước 4: Inference: output = model(input)
```

**ONNX là gì?** Một format chuẩn để lưu model AI. Bên trong là danh sách các "node" (Conv, ReLU, Add, ...) và "tensor" (weights). Alofen tự viết parser đọc format này từ binary — không dùng thư viện protobuf.

---

## 7. Computation Graph — DAG thực thi

Khi load MobileNetV2, Alofen tạo ra 1 graph:

```
Input [1,3,224,224]
  │
  ▼
Conv2D (3x3, stride=2) ──→ Clip(0,6) ──→ [1,32,112,112]
  │
  ▼
Conv2D (3x3, depthwise) ──→ Clip(0,6) ──→ [1,32,112,112]
  │
  ▼
Conv2D (1x1, pointwise) ──────────────→ [1,16,112,112]
  │
  ▼
  ... (17 inverted residual blocks) ...
  │
  ▼
GlobalAvgPool ──→ [1,1280,1,1]
  │
  ▼
Linear (1280 → 1000) ──→ [1,1000]
  │
  ▼
Output (1000 class scores)

Tổng: 100 nodes → optimizer fuse 35 → còn 65 nodes thực thi
```

**Graph optimizer** tự động gộp nodes:
```
Trước: Conv2D → ReLU → MaxPool    (3 nodes, 3 lần đọc/ghi memory)
Sau:   Conv2D[+ReLU] → MaxPool    (2 nodes, 2 lần đọc/ghi memory)
                                    ↑ nhanh hơn vì ít memory access
```

---

## 8. Tóm tắt data flow toàn bộ

```
[Bạn viết Python]
       │
       ▼
┌─────────────────────────────────────────────────────────────┐
│  import alofen                                              │
│  model = alofen.OnnxModel("mobilenet.onnx")                 │
│  output = model(input)                                      │
└──────────────────────────────┬──────────────────────────────┘
                               │ ctypes FFI
                               ▼
┌─────────────────────────────────────────────────────────────┐
│  C Backend                                                  │
│                                                             │
│  1. alo_load_onnx("mobilenet.onnx")                         │
│     → parse protobuf binary                                 │
│     → tạo AloGraph (100 nodes, 158 tensors)                 │
│                                                             │
│  2. alo_graph_optimize(graph)                               │
│     → Conv+BN fusion (gộp BatchNorm vào Conv weights)       │
│     → Activation fusion (gộp ReLU/Clip vào Conv)            │
│     → 100 nodes → 65 alive                                  │
│                                                             │
│  3. alo_graph_run(graph, input)                             │
│     → chạy từng node theo thứ tự                            │
│     → Conv2D: im2col → alo_gemm() → SIMD AVX2 (8 floats)    │
│     → ReLU: alo_vrelu() → SIMD AVX2                         │
│     → MaxPool, Add, Reshape, ... → C thuần                  │
│     → kết quả: float[1000]                                  │
│                                                             │
│  4. Profiler ghi lại: thời gian, MACs, memory mỗi layer     │
└──────────────────────────────┬──────────────────────────────┘
                               │ ctypes FFI
                               ▼
┌─────────────────────────────────────────────────────────────┐
│  output.data = [0.02, 0.01, ..., 0.85, ...]  (NumPy)        │
│  predicted_class = np.argmax(output.data)  → 281 (cat)      │
└─────────────────────────────────────────────────────────────┘
```

---

*Đọc tiếp: [how_inference_works.md](how_inference_works.md) — chi tiết inference pipeline*
