# Alofen v0.2.0

**AI Framework with Virtual Accelerator**

A deep learning framework built from scratch with C backend and Python frontend,
targeting ultra-low-latency inference on edge AI chips.

## What's New in v0.2

- **INT8 Quantization**: Calibrate, quantize (float32 -> int8), dequantize, quantized matmul
- **Real-Time Scheduler**: FIFO / EDF / Fixed Priority with deadline tracking
- **All English**: Codebase fully converted to English
- **Plain text output**: No unicode box-drawing characters (PowerShell friendly)

## Project Structure

```
alofen/
  include/alofen.h          -- Core header (tensor, device, quantization, scheduler)
  src/tensor.c              -- Tensor engine + INT8 quantization
  src/device.c              -- Virtual chip emulator + real-time scheduler
  python/alofen/__init__.py -- Python binding (ctypes)
  tests/test_basic.c        -- C test suite
  examples/
    train_xor.py            -- XOR training demo
    demo_int8_scheduler.py  -- INT8 + scheduler demo
  build.bat                 -- Windows build script
```

## Build (Windows)

```
.\build.bat
```

Requires GCC (MinGW). The script compiles `alofen.dll`, `test_basic.exe`, and runs the tests.

## Build (Linux/Mac)

```bash
gcc -shared -O2 -fPIC -o libalofen.so src/tensor.c src/device.c -Iinclude -lm
gcc -O2 -o test_basic tests/test_basic.c src/tensor.c src/device.c -Iinclude -lm
./test_basic
```

## Python Usage

```python
import alofen

alofen.about()

# Create tensors
x = alofen.tensor([[1, 2], [3, 4]])
w = alofen.randn(2, 3)
y = x @ w

# Train a model
model = alofen.nn.Sequential(
    alofen.nn.Linear(2, 8),
    alofen.nn.ReLU(),
    alofen.nn.Linear(8, 1),
    alofen.nn.Sigmoid()
)

# Quantize for fast edge inference
model.quantize()
xq = x.quantize()
pred = model(xq)

# Virtual chip + scheduler
dev = alofen.Device("AloChip-v1", cores=4)
dev.set_scheduler(alofen.SCHED_EDF)
dev.info()
```

## Architecture

- **Tensor Engine** (C): Creation, arithmetic, matmul, activations, loss, autograd, SGD
- **INT8 Quantization** (C): Symmetric affine quantization, INT32 accumulator matmul
- **Virtual Chip** (C): Multi-core emulator with instruction-level profiling
- **Real-Time Scheduler** (C): EDF/FIFO/Priority with deadline compliance tracking
- **Python Frontend**: ctypes binding with PyTorch-like API (nn, optim, functional)

## Target Use Case

Real-time AI inference on embedded chips (e.g. missile guidance, drone navigation)
where decisions must happen within microseconds. INT8 quantization enables
3-8x faster inference on hardware with limited floating-point capability.
