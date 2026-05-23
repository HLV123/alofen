# Alofen v0.3.0

**AI Inference Framework for Edge Chips**

C backend + Python frontend targeting defense-grade embedded AI inference.
Designed for Viettel domestic chip integration (RISC-V / FPGA).

## What's New in v0.3

- **Conv2D** with groups support (standard + depthwise for MobileNet)
- **MaxPool2D / AvgPool2D / GlobalAvgPool**
- **BatchNorm** (fused scale+shift at inference)
- **Reshape / Flatten / Concat / Clip** (ReLU6)
- **Memory Pool** — zero-alloc inference for real-time
- **Computation Graph** — build and execute model graphs
- **ONNX Loader** — read .onnx files directly (zero dependency protobuf parser)
- **Python nn module** — Conv2d, MaxPool2d, BatchNorm2d, Flatten, GlobalAvgPool layers

## Architecture

```
+--------------------+     +-------------------+
|   Python Frontend  |     |     C Backend     |
|  (alofen/__init__) |---->|  tensor.c  ops    |
|  nn.Conv2d, etc.   |     |  conv.c    CNN    |
|  OnnxModel class   |     |  onnx.c    loader |
+--------------------+     |  device.c  chip   |
        ctypes              +-------------------+
```

## Build (Windows)

```
build.bat
```

## Build (Linux/Mac)

```bash
gcc -shared -O2 -fPIC -o libalofen.so src/tensor.c src/device.c src/conv.c src/onnx.c -Iinclude -lm
gcc -O2 -o test_basic tests/test_basic.c src/tensor.c src/device.c src/conv.c src/onnx.c -Iinclude -lm
./test_basic
```

## Quick Start

```python
import alofen

# Build a CNN
model = alofen.nn.Sequential(
    alofen.nn.Conv2d(1, 16, kernel_size=3, padding=1),
    alofen.nn.ReLU(),
    alofen.nn.MaxPool2d(2, 2),
    alofen.nn.Conv2d(16, 32, kernel_size=3, padding=1),
    alofen.nn.ReLU(),
    alofen.nn.GlobalAvgPool(),
    alofen.nn.Flatten(),
    alofen.nn.Linear(32, 10),
)

# Forward inference
x = alofen.rand(1, 1, 28, 28)  # MNIST-size
output = model(x)
probs = alofen.softmax(output, axis=-1)

# Load ONNX model
model = alofen.OnnxModel("yolov5n.onnx")
output = model(input_tensor)
```

## Test Results (v0.3)

```
28 / 28 passed — ALL TESTS PASSED
```

Covers: Device, Tensor, MatMul, INT8, Scheduler, Conv2D, Conv2D-padded,
MaxPool2D, GlobalAvgPool, BatchNorm, Flatten, Reshape, Concat,
Memory Pool, Graph execution.

## Roadmap

- v0.4: Inference-only runtime, MISRA-C, sensor fusion, model encryption
- v0.5: Viettel chip HAL, INT4/binary quantization, power management

## Project

Built for FPT University thesis / Viettel defense chip integration.
