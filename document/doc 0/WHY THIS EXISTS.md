# Why This Exists

## Bài toán

Viettel đang phát triển chip xử lý tự chủ (32nm, fab tại Hòa Lạc, dự kiến sản xuất 2027). Chip này sẽ chạy trên các thiết bị quân sự và dân sự — UAV, radar, hệ thống giám sát, thiết bị IoT quốc phòng.

Những thiết bị này cần chạy AI. Nhận diện mục tiêu từ camera, phân loại tín hiệu radar, xử lý ảnh vệ tinh, điều khiển autonomous — tất cả cần inference model deep learning tại chỗ, trên chip, real-time.

Vấn đề: **chip tự chủ không import được TensorFlow.**

```
PyTorch / TensorFlow:
  - Cần CUDA runtime (NVIDIA proprietary)
  - Cần x86 hoặc ARM instruction set
  - Cần OS với dynamic linking, filesystem, memory management
  - Binary size: hàng trăm MB
  - Dependency chain: hàng nghìn packages

Chip Viettel 32nm:
  - ISA riêng (có thể RISC-V based, chưa public)
  - 256 KB SRAM, không có OS
  - Không có GPU, không có CUDA
  - Toolchain: cross-compiler C, có thể có vector extension
  - Budget: vài chục KB cho toàn bộ firmware
```

Không có con đường nào từ `pip install torch` đến chip 256KB SRAM. Cần viết lại inference engine từ đầu.

Đây không phải vấn đề riêng của Viettel. Mọi hãng chip đều phải làm việc này:

| Chip | Inference Runtime | Ai viết |
|------|-------------------|---------|
| NVIDIA GPU | TensorRT | NVIDIA |
| Apple Silicon | Core ML | Apple |
| Google TPU | XLA | Google |
| Qualcomm Hexagon | SNPE | Qualcomm |
| ARM Cortex-M | CMSIS-NN | ARM |
| Viettel chip | **?** | **Cần người viết** |

---

## Alofen là gì

Alofen là prototype của ô trống đó — inference runtime cho chip embedded, viết bằng C thuần, không phụ thuộc thư viện ngoài.

Nó không phải framework training (không cạnh tranh PyTorch). Nó là **runtime** — nhận model đã train xong (qua ONNX), chạy inference trên hardware có sẵn, trả kết quả.

```
Pipeline thực tế:

[Trung tâm R&D]                         [Thiết bị thực địa]
                                         
Train model (PyTorch, GPU)               Chip Viettel 32nm
      │                                       │
      ▼                                       │
Export ONNX                                   │
      │                                       │
      ▼                                       │
Quantize (FP32 → INT8)                        │
      │                                       │
      ▼                                       │
Encrypt (AES-128)                             │
      │                                       │
      ▼                                       ▼
   .alofen file ─────── nạp vào chip ───► Alofen Runtime
                                               │
                                               ▼
                                         Decrypt → Load → Inference
                                               │
                                               ▼
                                         Kết quả (< 1ms)
```

## Alofen làm được gì cụ thể

**Đã hoạt động, đã đo, đã verify:**

- Load MobileNetV2 (3.5M params) từ ONNX, inference khớp PyTorch đến 3.82 × 10⁻⁹
- ONNX protobuf parser tự viết (không dùng libprotobuf) — 778 dòng C
- Graph optimizer: Conv+BN fusion, ReLU fusion — giảm 100 nodes → 65
- AVX2+FMA SIMD GEMM: 76 GFLOPS single-thread trên i7-11800H
- INT8 quantization: 4x compression, RMSE < 0.005
- AES-128-CBC model encryption: correct key = bit-exact, wrong key = garbage
- MISRA-C 2012: 0 gcc warnings trên 5,500 dòng C
- Per-layer profiler: đo time, MACs, memory, xác định bottleneck
- MicroNet: model 5.9KB INT8, inference 651μs, vừa 18% SRAM 256KB
- 57 unit tests, tất cả pass trên Windows và Linux

**Chưa có (cần chip spec):**

- Backend cho chip Viettel (cần ISA spec để viết vector intrinsics)
- DMA transfer, power management, interrupt handling
- Multi-core dispatch (nếu chip có nhiều core)

Kiến trúc đã thiết kế sẵn dispatch point: khi có chip spec, viết 1 file C (~200 dòng) thay thế AVX2 intrinsics bằng chip intrinsics. 97% codebase giữ nguyên.

---

## Ứng dụng cụ thể

### 1. Phân loại mục tiêu trên UAV

```
Camera gắn trên UAV → ảnh 32×32 grayscale (crop từ detector)
  → MicroNet inference: 42μs trên chip 500MHz
  → Output: [vehicle / person / building / terrain / unknown]
  → Gửi kết quả về trung tâm hoặc tự quyết định bay tiếp
```

Yêu cầu: <1ms latency, <50KB model, chạy offline (không có cloud).
Alofen MicroNet: 42μs estimated, 5.9KB INT8, offline hoàn toàn.

### 2. Hệ thống dẫn đường real-time

```
Guidance loop chạy 1000 Hz (1ms/cycle):
  Sensor đọc:     100 μs
  AI inference:     42 μs   ← Alofen MicroNet
  Tính trajectory: 200 μs
  Điều khiển:      100 μs
  Headroom:        558 μs
  ─────────────────────────
  Tổng:            442 μs < 1000 μs budget  ✓
```

Sai 1ms ở tốc độ km/s = sai hàng mét. Inference phải deterministic — không có garbage collection, không có dynamic allocation trong loop. Alofen dùng memory pool pre-allocated, zero malloc trong inference.

### 3. Radar signal classification

```
Raw IQ samples → FFT → spectrogram 64×64
  → CNN inference trên chip
  → Output: [friendly / hostile / noise / jamming]
  → Response time: < 5ms
```

Model lớn hơn MicroNet nhưng nhỏ hơn MobileNetV2. Alofen hỗ trợ bất kỳ model nào export được sang ONNX với operators: Conv2D, ReLU, MaxPool, GlobalAvgPool, BatchNorm, Add, Reshape, Gemm, Clip.

### 4. Edge AI dân sự

Không giới hạn quân sự. Cùng chip Viettel có thể chạy:
- Camera an ninh: nhận diện người/xe tại chỗ, không cần gửi video lên cloud
- IoT nông nghiệp: phân loại sâu bệnh từ ảnh chụp lá
- Thiết bị y tế: phân tích tín hiệu ECG real-time
- Smart factory: kiểm tra lỗi sản phẩm trên dây chuyền

Tất cả cần: inference nhỏ, nhanh, offline, trên chip rẻ. Đúng bài toán Alofen giải.

---

## Alofen so với giải pháp khác

| | Alofen | TensorFlow Lite | CMSIS-NN | TensorRT |
|---|---|---|---|---|
| Target | Chip custom | ARM/x86 mobile | ARM Cortex-M | NVIDIA GPU |
| Language | C99 | C++ | C | C++ / CUDA |
| Dependencies | 0 | FlatBuffers, Abseil | CMSIS-Core | CUDA, cuDNN |
| Binary size | ~50 KB | ~1 MB | ~20 KB | ~100 MB |
| ONNX import | Có (tự viết) | Có (convert tool) | Không | Có |
| Quantization | INT8 symmetric | INT8/FP16 | INT8/INT16 | INT8/FP16/INT4 |
| MISRA-C | Có | Không | Một phần | Không |
| Encryption | AES-128 built-in | Không | Không | Không |
| Port to new chip | 200 dòng | Viết lại delegate | Viết HAL | Không thể |

Alofen không mạnh bằng TensorRT hay TFLite về tính năng. Nhưng nó là thứ duy nhất trong bảng trên **có thể port sang chip tự chủ mà không phụ thuộc vendor nào**.

---


Viettel đang phát triển chip và cần người viết software stack cho nó — lấy ví dụ trực quan về hệ thống phản ứng nhanh, nơi sai lệch 1ms ở tốc độ cao có nghĩa sai lệch hàng mét. Và một câu hỏi đơn giản: chip tự chủ thì import TensorFlow thế nào? Không được. Vậy ai viết lại?

Alofen là câu trả lời cho câu hỏi đó — một prototype, không phải sản phẩm hoàn chỉnh, nhưng chứng minh rằng bài toán giải được: từ 0 dòng code đến MobileNetV2 chạy đúng 3.82 × 10⁻⁹ so với PyTorch, trong ~9,500 dòng C + Python, không phụ thuộc thư viện nào.
