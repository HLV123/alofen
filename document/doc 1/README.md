# Alofen — Deep Learning Inference Engine

## Alofen là gì?

Alofen là một **inference engine** (bộ thực thi mô hình AI) viết từ đầu bằng **C thuần** (không dùng PyTorch, TensorFlow, hay bất kỳ thư viện AI nào), kết hợp Python frontend để dễ sử dụng.

```
Bạn có 1 model AI (VD: MobileNetV2) đã train xong
  → Alofen load model đó từ file ONNX
  → Chạy inference (dự đoán) trên CPU
  → Trả kết quả về Python

Tất cả bằng C tự viết, không phụ thuộc thư viện ngoài.
```

## Tại sao cần viết lại từ đầu?

```
PyTorch / TensorFlow:
  ✓ Dễ dùng, nhiều tính năng
  ✗ Nặng (hàng trăm MB), cần GPU, không chạy được trên chip nhỏ

Alofen:
  ✓ Siêu nhẹ (~50KB compiled)
  ✓ Không phụ thuộc gì (pure C)
  ✓ Chạy được trên chip embedded 256KB SRAM
  ✓ Đạt chuẩn an toàn MISRA-C (yêu cầu cho hệ thống quốc phòng)
  ✗ Chỉ hỗ trợ inference (không train)
```

## Kết quả đạt được

```
┌────────────────────────────────────────────────────────┐
│  MobileNetV2 (3.5 triệu tham số, 1000 classes)         │
│                                                        │
│  Load ONNX     : 16 ms                                 │
│  Inference      : 45 ms (22 lần/giây)                  │
│  So với PyTorch : sai lệch 0.00000000382 (gần = 0)     │
│  SIMD speedup   : 12x so với C thuần                   │
│  gcc warnings   : 0                                    │
│  Tests          : 57/57 PASS                           │
└────────────────────────────────────────────────────────┘
```

## Cách chạy

### Yêu cầu
- Windows 10/11 (64-bit)
- GCC (MinGW-w64) — [tải tại đây](https://winlibs.com/)
- Python 3.8+ và NumPy

### Build và chạy

```bash
# 1. Build
.\build.bat

# 2. Chạy demo nhanh (9 tính năng)
python playground.py

# 3. Chạy SIMD benchmark
build\benchmark_simd.exe

# 4. Profile MobileNetV2 (xem bottleneck từng layer)
python examples\profile_mobilenet.py

# 5. Demo model nhỏ cho hệ thống phản ứng nhanh
python examples\demo_micronet.py
```

## Tính năng

```
v0.1  Tensor engine (cộng, trừ, nhân ma trận, ReLU, Sigmoid)
v0.2  INT8 quantization + Real-time scheduler (EDF)
v0.3  Conv2D, Pooling, BatchNorm, ONNX loader, Graph Optimizer
v0.4  MISRA-C safety (0 warnings), AES-128 encryption
v0.5  AVX2+FMA SIMD (12x speedup), Profiler, MicroNet
```

## Cấu trúc project

```
alofen/
├── include/                 ← Header files (API definitions)
│   ├── alofen.h             ← Main API
│   ├── alofen_safety.h      ← MISRA-C error handling
│   ├── alofen_simd.h        ← SIMD kernel API
│   └── alofen_profile.h     ← Profiler API
├── src/                     ← C source code
│   ├── tensor.c             ← Tensor operations + autograd
│   ├── conv.c               ← Conv2D, Pooling, Graph executor
│   ├── onnx.c               ← ONNX protobuf parser
│   ├── optimizer.c          ← Graph optimizer + im2col
│   ├── simd_kernels.c       ← AVX2/FMA SIMD kernels
│   ├── crypto.c             ← AES-128-CBC encryption
│   ├── safety.c             ← MISRA-C validation
│   ├── profiler.c           ← Per-layer profiler
│   └── device.c             ← Virtual chip emulator
├── python/alofen/           ← Python frontend (ctypes)
├── tests/                   ← Unit tests + SIMD benchmark
├── examples/                ← Demo scripts
├── playground.py            ← Demo nhanh tất cả tính năng
├── run_play_update.py       ← Deployment simulation
└── build.bat                ← Build script (Windows)
```

## Tài liệu kỹ thuật

| File | Nội dung |
|------|----------|
| [architecture.md](architecture.md) | Kiến trúc hệ thống: Python → C → kết quả |
| [how_inference_works.md](how_inference_works.md) | Inference pipeline: ONNX → Graph → im2col → GEMM → output |
| [optimization_explained.md](optimization_explained.md) | Tại sao nhanh: SIMD, fusion, tiling, cache |
| [for_defense_deployment.md](for_defense_deployment.md) | MISRA-C, encryption, MicroNet, chip deployment |

## Thống kê

```
Ngôn ngữ    : C (backend) + Python (frontend)
Tổng code   : ~9,500 dòng
Backend C   : ~5,500 dòng (9 files)
Headers     : ~800 dòng (4 files)
Python      : ~1,150 dòng
Tests       : ~770 dòng
Examples    : ~2,100 dòng
Dependencies: không có (pure C + Python stdlib)
```
