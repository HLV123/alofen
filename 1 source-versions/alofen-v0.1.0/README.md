# 🔥 Alofen

**AI Framework with Virtual Accelerator — Backend C, Frontend Python**

Alofen là một deep learning framework được thiết kế với kiến trúc tương tự PyTorch/TensorFlow, nhưng chạy trên một **virtual AI accelerator** (chip ảo) thay vì GPU thật. Framework bao gồm:

- **C Backend**: Tensor engine, device emulator, autograd, optimizer
- **Python Frontend**: API giống PyTorch (`import alofen`)
- **Virtual Chip**: Mô phỏng một AI accelerator với multi-core, device memory, ISA riêng

## Cấu trúc dự án

```
alofen/
├── include/
│   └── alofen.h            # Header chính - tất cả struct và function declarations
├── src/
│   ├── tensor.c             # Tensor engine: tạo tensor, arithmetic, matmul, activation, autograd
│   └── device.c             # Virtual chip emulator: cores, memory, instruction execution, profiler
├── python/
│   └── alofen/
│       ├── __init__.py      # Python binding (ctypes) - Tensor, Device, nn, optim
│       └── libalofen.so     # Shared library (sau khi build)
├── tests/
│   └── test_basic.c         # C tests
├── examples/
│   └── train_xor.py         # Ví dụ training XOR problem
├── Makefile                 # Build system
└── README.md
```

## Build

```bash
# Yêu cầu: gcc, make, python3, numpy
make
```

## Sử dụng

### Python (giống PyTorch)

```python
import alofen

# Tạo chip ảo
device = alofen.Device("VietChip-1", cores=4)

# Tạo tensor
x = alofen.tensor([[1, 2], [3, 4]])
w = alofen.randn(2, 3)

# Phép toán
y = x @ w              # matmul
y = alofen.relu(y)     # activation
y = y.softmax(axis=1)  # softmax

# Neural network
model = alofen.nn.Sequential(
    alofen.nn.Linear(2, 16),
    alofen.nn.ReLU(),
    alofen.nn.Linear(16, 1),
    alofen.nn.Sigmoid()
)

pred = model(x)
loss = alofen.mse_loss(pred, target)

# Optimizer
optimizer = alofen.optim.SGD(model.parameters(), lr=0.01)
optimizer.step()
```

### C (dùng trực tiếp)

```c
#include "alofen.h"

int main() {
    // Tạo chip ảo
    AloDevice* dev = alo_device_create("VietChip-1", 4);
    
    // Tạo tensor
    int shape[] = {3, 4};
    AloTensor* a = alo_tensor_rand(shape, 2);
    AloTensor* b = alo_tensor_ones(shape, 2);
    
    // Phép toán
    AloTensor* c = alo_add(a, b);
    AloTensor* d = alo_relu(c);
    
    alo_tensor_print(d, "result");
    
    // Cleanup
    alo_tensor_free(a);
    alo_tensor_free(b);
    alo_tensor_free(c);
    alo_tensor_free(d);
    alo_device_destroy(dev);
    return 0;
}
```

## Kiến trúc

```
┌─────────────────────────────────────┐
│       Python Frontend (alofen)      │  ← import alofen
├─────────────────────────────────────┤
│          ctypes Binding             │  ← Python ↔ C bridge
├─────────────────────────────────────┤
│      Tensor Engine (tensor.c)       │  ← ops, autograd, loss
├─────────────────────────────────────┤
│   Virtual Device Emulator (device.c)│  ← chip ảo, cores, profiler
├─────────────────────────────────────┤
│         Hardware (CPU)              │  ← chạy thực tế trên CPU
└─────────────────────────────────────┘
```

## Virtual Chip ISA

Chip ảo Alofen có tập lệnh riêng:

| Opcode | Tên        | Mô tả                    |
|--------|------------|---------------------------|
| 0x01   | ADD        | Cộng element-wise         |
| 0x02   | SUB        | Trừ element-wise          |
| 0x03   | MUL        | Nhân element-wise         |
| 0x10   | MATMUL     | Nhân ma trận              |
| 0x20   | RELU       | Activation ReLU           |
| 0x21   | SIGMOID    | Activation Sigmoid        |
| 0x23   | SOFTMAX    | Softmax                   |
| 0x30   | SUM        | Tổng tensor               |
| 0x40   | LOAD       | Load từ device memory     |
| 0x41   | STORE      | Store vào device memory   |
| 0x50   | CONV2D     | Convolution 2D            |

## Roadmap

- [x] Tensor engine (create, arithmetic, matmul)
- [x] Activation functions (relu, sigmoid, tanh, softmax)
- [x] Virtual device emulator (multi-core, profiler)
- [x] Python binding (ctypes)
- [x] nn.Linear, nn.Sequential
- [x] SGD optimizer
- [x] Loss functions (MSE, CrossEntropy)
- [ ] Full autograd (multi-layer backprop)
- [ ] Conv2D layer
- [ ] ONNX import
- [ ] Distributed training (multi-device)
- [ ] JIT compiler (MLIR-based)

## License

MIT
