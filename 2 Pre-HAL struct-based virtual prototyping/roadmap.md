# ALOFEN — Roadmap & Lịch sử phát triển

> **Alofen** — Deep Learning Inference Engine cho Edge AI Chip
> Mục tiêu: Chạy AI real-time trên chip quốc phòng Viettel (32nm, Hòa Lạc, sản xuất 2027)
> Tác giả: Sinh viên FPT University, Hà Nội
> Thời gian phát triển: Tháng 5/2026

---

## Tổng quan kiến trúc

```
┌─────────────────────────────────────────────┐
│  Python Frontend (ctypes FFI) — 1,119 dòng  │
│  alofen.tensor, alofen.nn, alofen.optim     │
├─────────────────────────────────────────────┤
│  C Backend (pure C, không phụ thuộc ngoài)  │
│  tensor.c | conv.c | onnx.c | optimizer.c   │
│  device.c | crypto.c | safety.c             │
│  Tổng: 4,026 dòng C + 632 dòng header       │
├─────────────────────────────────────────────┤
│  Virtual Chip Emulator                      │
│  4 cores, 256 MB, EDF/FIFO scheduler        │
└─────────────────────────────────────────────┘
```

**Tổng codebase:** ~8,200 dòng (C + Python + tests + examples)

---

## v0.1 — Nền tảng (Thư mục: `B`)

**Mục tiêu:** Xây dựng tensor engine cơ bản + virtual chip emulator

### Đã hoàn thành:
- **Tensor engine** (`tensor.c`): tạo tensor, cộng/trừ/nhân/chia element-wise, matmul, transpose
- **Activation functions:** ReLU, Sigmoid, Tanh, Softmax
- **Reductions:** sum, mean, max
- **Loss functions:** MSE Loss, Cross-Entropy Loss
- **Autograd:** backward pass cho add, sub, mul, relu, matmul
- **SGD Optimizer:** hỗ trợ momentum
- **Virtual chip emulator** (`device.c`): mô phỏng chip 4 cores, bộ nhớ 256MB
- **Python frontend** (`__init__.py`): ctypes FFI binding, `alofen.tensor()`, `alofen.nn.Sequential`
- **Build system:** `build.bat` cho Windows (MinGW-w64)
- **Demo:** `train_xor.py` — train XOR với backprop

### Cấu trúc file:
```
include/alofen.h
src/tensor.c, src/device.c
python/alofen/__init__.py
tests/test_basic.c
examples/train_xor.py
build.bat
```

---

## v0.2 — Quantization & Scheduler (Thư mục: `B2`)

**Mục tiêu:** INT8 quantization + real-time scheduler cho embedded deployment

### Đã hoàn thành:
- **INT8 Quantization:**
  - Symmetric affine quantization: `q = clamp(round(x / scale) + zero_point, -128, 127)`
  - `alo_calibrate()` — tự động tìm min/max để tính scale
  - `alo_quantize()` / `alo_dequantize()` — chuyển đổi FP32 ↔ INT8
  - `alo_matmul_int8()` — nhân ma trận INT8 với accumulator INT32
  - `alo_relu_int8()` — ReLU trực tiếp trên dữ liệu INT8
  - `alo_linear_int8()` — fully-connected layer INT8
  - `alo_quantize_error()` — đo RMSE giữa FP32 và INT8
- **Real-Time Scheduler:**
  - 3 chính sách: **FIFO**, **EDF** (Earliest Deadline First), **Fixed Priority**
  - Task queue (64 tasks max), deadline tracking
  - Thống kê: latency, deadline met/missed, utilization
- **Python autograd:** backward pass hoạt động end-to-end

### Kết quả test: 21/21 PASS

---

## v0.3.0 — CNN Engine + ONNX Loader (Thư mục: `B3`)

**Mục tiêu:** Chạy được CNN thật (MobileNet, YOLOv5-nano) từ file ONNX

### Đã hoàn thành:
- **Conv2D** (`conv.c`):
  - Hỗ trợ stride, padding, groups (depthwise separable)
  - im2col + cache-tiled GEMM (tối ưu cache L1/L2)
  - Fused post-ops: Conv+ReLU, Conv+Clip(ReLU6)
- **Pooling:** MaxPool2D, AvgPool2D, GlobalAvgPool
- **BatchNorm:** inference mode (fused scale+shift)
- **Tensor ops mới:** Reshape, Flatten, Concat, Clip
- **Memory Pool** — pre-allocate buffer, zero malloc trong inference (critical cho real-time)
- **Computation Graph** — DAG execution cho ONNX models
- **ONNX Protobuf Loader** (`onnx.c`):
  - Parser protobuf thủ công (không dùng thư viện ngoài)
  - Hỗ trợ: Conv, Relu, MaxPool, GlobalAveragePool, Gemm, Reshape, Add, Clip, BatchNorm
  - External data loading (cho model lớn)

### Kết quả test: 28/28 PASS

---

## v0.3.1 — Graph Optimizer (Thư mục: `B3-1`)

**Mục tiêu:** Tối ưu hóa computation graph trước khi inference

### Đã hoàn thành:
- **Conv+BatchNorm Fusion:** gộp BN vào Conv weights — giảm 1 node, tăng tốc
- **Activation Fusion:** gộp ReLU/Clip vào Conv — tiết kiệm memory read/write
- **Constant Folding:** tính trước các node có input là hằng số
- **Dead Node Elimination:** loại bỏ node không dùng
- **im2col + Cache-tiled GEMM:** tối ưu memory access pattern

### Kết quả:
- MobileNetV2: 100 nodes → **65 alive** (35 Clip/ReLU6 fused vào Conv)
- Speedup: **1.13x** trên Windows

### Kết quả test: 45/45 PASS

---

## v0.3.2 — MobileNetV2 Validation + Encryption + Benchmark

**Mục tiêu:** Chứng minh engine chạy đúng model production + bảo mật model

> Gồm 3 bản zip riêng biệt:
> - `alofen-v0.3.2.zip` → thư mục `B3-2/` — bản tổng hợp đầy đủ
> - `alofen-v0.3.2b.zip` → thư mục `B3-2b-MobileNetV2/` — tập trung MobileNetV2
> - `alofen-v0.3.2c.zip` → thư mục `B3-2c-benchmark-encryption/` — benchmark + AES

### Đã hoàn thành:

#### MobileNetV2 Validation (`B3-2b-MobileNetV2`)
- Load MobileNetV2 (3,469,766 params) từ ONNX
- So sánh output với PyTorch: **max diff = 3.82e-9** (gần bit-exact)
- 100 ONNX nodes → 65 alive sau optimization
- Inference: **127ms** (min), Load+optimize: **19ms**

#### Bugs đã sửa trong ONNX loader (10 bugs):
1. AttributeProto.ints là field 8 (không phải 7)
2. AttributeProto.f là field 4
3. TensorProto raw_data tại field 9
4. External data support (data_location=1)
5. ReduceMean → GlobalAvgPool mapping
6. Gemm transB handling
7. Reshape -1 dim inference
8. Conv kernel_shape inference từ weights
9. Stack overflow fix (256KB temp array → heap)
10. Clip với input tensors (opset ≥ 11)

#### AES-128-CBC Model Encryption (Thư mục: `B3-2c-benchmark-encryption`)
- **`crypto.c`** (395 dòng): FIPS 197 compliant AES-128
- File format `.alofen`: magic "ALOFEN\x01\x00" + IV + encrypted tensor blobs
- API: `alo_encrypt_save()` / `alo_decrypt_load()`
- Python: `model.encrypt_save(path, key)` / `model.decrypt_load(path, key)`
- Demo key: `"ViettelAIChip202"` (hex: 5669657474656c414943686970323032)
- Verified: correct key → diff=0.00, wrong key → garbage

#### Benchmark Suite (`benchmark.py`)
| Test | Thời gian | GFLOPS |
|------|-----------|--------|
| MatMul 64×64 | 0.14ms | 3.62 |
| MatMul 512×512 | 110ms | 2.43 |
| Conv2D (nhiều kích thước) | 0.4-119ms | 1.0-2.5 |
| MobileNetV2 optimized | 123ms | 2.44 |
| MobileNetV2 throughput | — | 8.1 inf/sec |
| MiniCNN | 8μs | 127,405 inf/sec |

### Technical Report: `Alofen_Technical_Report.pdf`
### Kết quả test: 45/45 PASS

---

## v0.4.0 — MISRA-C 2012 Hardening (Thư mục: `B4`)

**Mục tiêu:** Đạt tiêu chuẩn an toàn MISRA-C 2012 cho hệ thống quốc phòng

### Đã hoàn thành:

#### Safety Header mới — `alofen_safety.h` (208 dòng)
- **15 error codes:** `ALO_OK` → `ALO_ERR_POOL_FULL`
- **`alo_status_str()`** — chuyển error code thành chuỗi đọc được
- **Configurable logging:** 4 mức (NONE, ERROR, WARN, INFO, DEBUG)
- **Error state tracking:** ghi lại function, file, line của lỗi cuối
- **Validation macros:** `ALO_CHECK_NULL`, `ALO_CHECK_NULL_RET`, `ALO_CHECK`, `ALO_CHECK_RET`
- **Safe arithmetic:** `alo_safe_mul()`, `alo_safe_add()` — phát hiện overflow
- **`alo_int_to_size()` / `alo_size_to_int()`** — cast an toàn giữa int và size_t
- **Bounds-checked access:** `alo_tensor_get()`, `alo_tensor_set()`
- **Compile-time assertions:** `ALO_STATIC_ASSERT`

#### Safety Module mới — `safety.c` (167 dòng)
- `alo_calc_size_safe()` — tính kích thước tensor với overflow detection
- `alo_validate_tensor()` — kiểm tra tensor hợp lệ (NULL, dims, size match)
- `alo_validate_same_shape()` — kiểm tra 2 tensor cùng shape
- `alo_validate_4d()` — kiểm tra tensor 4D [N,C,H,W]
- `alo_validate_graph()` — kiểm tra bounds tất cả tensor references trong graph
- `alo_validate_pool()` — kiểm tra memory pool
- `alo_print_diagnostics()` — in struct sizes, config, trạng thái runtime

#### Hardened tensor.c (792 → 1,028 dòng)
- **Mọi function:** NULL checks, shape validation, alloc failure handling
- **Explicit casts:** `(size_t)(unsigned int)`, `(float)a->size` — MISRA Rule 10.1/10.3
- **Overflow protection:** `_calc_size()` kiểm tra `SIZE_MAX / dim`
- **`alo_tensor_free()`:** set pointers NULL sau khi free
- **Division-by-zero guard** trong `alo_div_tensor()`
- **Tất cả `calloc()` results** được kiểm tra

#### Sửa warnings toàn bộ codebase
| File | Trước | Sau |
|------|-------|-----|
| tensor.c | 44 warnings | **0** |
| conv.c | 43 | **0** |
| device.c | 41 | **0** |
| onnx.c | 58 | **0** |
| optimizer.c | 26 | **0** |
| crypto.c | 56 | **0** |
| safety.c | — | **0** |
| **Tổng** | **268** | **0** |

#### MISRA-C 2012 Rules đạt chuẩn:
| Rule | Mô tả | Trạng thái |
|------|--------|-----------|
| 8.4 | Compatible declarations | COMPLIANT |
| 10.1 | Explicit operand types | COMPLIANT |
| 10.3 | No narrowing conversions | COMPLIANT |
| 11.5 | Documented void* casts | COMPLIANT |
| 12.1 | Explicit precedence | COMPLIANT |
| 15.5 | Limited function exits | COMPLIANT |
| 17.7 | Return values always checked | COMPLIANT |
| 21.3 | stdlib NULL checks | COMPLIANT |

### Build: `gcc -Wall -Wextra` → **0 warnings, 0 errors**
### Kết quả test: 57/57 PASS (thêm 12 MISRA safety tests)

---

## v0.4.1 — Interactive Playground & Deployment Demo (Thư mục: `B4-1-runDEMO`)

**Mục tiêu:** Bản trải nghiệm hoàn chỉnh — build xong chạy ngay

### Đã hoàn thành:

#### `playground.py` — Demo nhanh 9 tính năng (333 dòng)
Chạy `python playground.py` → demo lần lượt:
1. Tensor operations (add, mul, matmul, relu, sigmoid)
2. Neural network training (XOR)
3. CNN inference pipeline (Conv→ReLU→Pool→Linear)
4. INT8 quantization + INT8 matmul
5. ONNX model loading + MobileNetV2
6. Graph optimizer (Conv+ReLU fusion)
7. AES-128 model encryption
8. Real-time scheduler (EDF)
9. MISRA-C safety layer

#### `run_play_update.py` — Viettel Deployment Simulation (810 dòng)
Mô phỏng đầy đủ workflow triển khai thực tế:

| Phase | Nội dung | Kết quả |
|-------|----------|---------|
| Phase 1 | Train MLP classifier (train/val/test split 70/15/15, L2 regularization, early stopping) | 100% test accuracy, no overfitting |
| Phase 2 | INT8 quantize, benchmark latency (100 runs, avg/min/p99) | 599 inf/sec, vượt 30fps target |
| Phase 3 | Load MobileNetV2 ONNX, validate vs PyTorch reference | max diff 3.82e-9 |
| Phase 4 | AES-128 encrypt, test 3 wrong keys + tamper detection | bit-exact decrypt, garbage on wrong key |
| Phase 5 | ViettelChip-32nm emulator, MatMul/Conv2D benchmarks | 3.5 GFLOPS peak |
| Phase 6 | MISRA-C safety audit, 10K stress test, memory stability | 10/10 PASS |
| Report | Deployment summary card | READY FOR HARDWARE INTEGRATION |

#### ML Best Practices trong training:
- **Train/Val/Test split:** 70/15/15 (không dùng train data để đánh giá)
- **L2 Regularization:** weight_decay=1e-4
- **Early Stopping:** patience=40 epochs, monitor val accuracy
- **Per-class accuracy:** report riêng cho từng class
- **Overfitting detection:** cảnh báo nếu train-test gap > 15%

---

## Tổng kết số liệu

### Codebase
| Thành phần | Dòng code |
|------------|-----------|
| `include/alofen.h` | 424 |
| `include/alofen_safety.h` | 208 |
| `src/tensor.c` | 1,028 |
| `src/conv.c` | 697 |
| `src/onnx.c` | 778 |
| `src/optimizer.c` | 582 |
| `src/device.c` | 377 |
| `src/crypto.c` | 397 |
| `src/safety.c` | 167 |
| `python/alofen/__init__.py` | 1,119 |
| `tests/test_basic.c` | 551 |
| Examples + Demos | 1,863 |
| **Tổng** | **~8,200** |

### Test coverage
| Version | Tests | Kết quả |
|---------|-------|---------|
| v0.1 | 6 | 6/6 PASS |
| v0.2 | 21 | 21/21 PASS |
| v0.3.0 | 28 | 28/28 PASS |
| v0.3.1 | 45 | 45/45 PASS |
| v0.3.2 | 45 | 45/45 PASS |
| v0.4.0 | 57 | 57/57 PASS |
| v0.4.1 | 57 + playground + deployment sim | ALL PASS |

### Performance (Windows, single-threaded pure C)
| Metric | Giá trị |
|--------|---------|
| MatMul 64×64 | 3.62 GFLOPS |
| MatMul 512×512 | 2.43 GFLOPS |
| Conv2D (nhiều sizes) | 1.0–2.5 GFLOPS |
| MobileNetV2 inference | 123ms (8.1 inf/sec) |
| MobileNetV2 vs PyTorch | max diff 3.82e-9 |
| MiniCNN throughput | 127,405 inf/sec |
| Custom CNN (16×16) | 599 inf/sec |
| gcc warnings | 0 |

---

## Roadmap tương lai

### v — Viettel Chip HAL (chưa có chip)

### v — Multi-threading & Tiling (chưa bắt đầu)

### v — Production Runtime (chưa bắt đầu)

---

## Thư mục dự án

Mỗi thư mục là một phiên bản độc lập, chạy từ file tương ứng:

```
B/                          ← alofen-v0.1.0.zip
B2/                         ← alofen-v0.2.0.zip
B3/                         ← alofen-v0.3.0.zip
B3-1/                       ← alofen-v0.3.1.zip
B3-2/                       ← alofen-v0.3.2.zip
B3-2b-MobileNetV2/          ← alofen-v0.3.2b.zip
B3-2c-benchmark-encryption/ ← alofen-v0.3.2c.zip
B4/                         ← alofen-v0.4.0.zip
B4-1-runDEMO/               ← alofen-v0.4.1.zip
```

---

