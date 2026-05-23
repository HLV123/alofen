#!/usr/bin/env python3
"""
Alofen Example: Training a simple neural network
Su dung giong het PyTorch - nhung backend la C va chay tren chip ao!

Example: XOR problem (classic neural net benchmark)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

import alofen
import numpy as np

# ============================================================
#  In thong tin framework
# ============================================================
alofen.about()

# ============================================================
#  Tao virtual device (chip ao)
# ============================================================
print("=" * 50)
print("  STEP 1: Khoi tao Alofen Virtual Accelerator")
print("=" * 50)

device = alofen.Device("VietChip-1", cores=4)
device.info()

# ============================================================
#  Chuan bi du lieu XOR
# ============================================================
print("\n" + "=" * 50)
print("  STEP 2: Chuan bi du lieu XOR")
print("=" * 50)

# XOR truth table
X_data = [[0, 0], [0, 1], [1, 0], [1, 1]]
Y_data = [[0],    [1],    [1],    [0]]

X = alofen.tensor(X_data)
Y = alofen.tensor(Y_data)

print(f"Input X:  {X.numpy()}")
print(f"Target Y: {Y.numpy().flatten()}")

# ============================================================
#  Xay dung mo hinh neural network
# ============================================================
print("\n" + "=" * 50)
print("  STEP 3: Xay dung Neural Network")
print("=" * 50)

# Tuong tu PyTorch:
#   model = nn.Sequential(
#       nn.Linear(2, 8),
#       nn.ReLU(),
#       nn.Linear(8, 1),
#       nn.Sigmoid()
#   )

model = alofen.nn.Sequential(
    alofen.nn.Linear(2, 8),
    alofen.nn.ReLU(),
    alofen.nn.Linear(8, 1),
    alofen.nn.Sigmoid()
)
print(model)

# ============================================================
#  Training loop
# ============================================================
print("\n" + "=" * 50)
print("  STEP 4: Training")
print("=" * 50)

optimizer = alofen.optim.SGD(model.parameters(), lr=0.5, momentum=0.9)
num_epochs = 1000

for epoch in range(num_epochs):
    # Forward pass
    pred = model(X)
    
    # Compute loss (MSE)
    loss = alofen.mse_loss(pred, Y)
    loss_val = loss.numpy()[0]
    
    # Manual gradient computation for this simple case
    # (full autograd would propagate through the graph)
    # Here we do numerical gradient for reliability
    params = model.parameters()
    eps = 1e-4
    
    for p in params:
        data_ptr = __import__('ctypes').c_void_p.from_address(p._ptr).value
        arr = (__import__('ctypes').c_float * p.size).from_address(data_ptr)
        
        # Allocate grad if needed
        grad_ptr_addr = p._ptr + 8
        grad_ptr = __import__('ctypes').c_void_p.from_address(grad_ptr_addr)
        if not grad_ptr.value:
            import ctypes
            grad_mem = (ctypes.c_float * p.size)(*([0.0] * p.size))
            # Store persistent reference
            p._grad_mem = grad_mem
            grad_ptr.value = ctypes.addressof(grad_mem)
        
        grad_arr = (__import__('ctypes').c_float * p.size).from_address(grad_ptr.value)
        
        for i in range(p.size):
            old_val = arr[i]
            
            arr[i] = old_val + eps
            pred_plus = model(X)
            loss_plus = alofen.mse_loss(pred_plus, Y).numpy()[0]
            
            arr[i] = old_val - eps
            pred_minus = model(X)
            loss_minus = alofen.mse_loss(pred_minus, Y).numpy()[0]
            
            arr[i] = old_val
            grad_arr[i] = (loss_plus - loss_minus) / (2 * eps)
    
    # Optimizer step
    optimizer.step()
    optimizer.zero_grad()
    
    if epoch % 100 == 0 or epoch == num_epochs - 1:
        print(f"  Epoch {epoch:4d} | Loss: {loss_val:.6f}")

# ============================================================
#  Ket qua
# ============================================================
print("\n" + "=" * 50)
print("  STEP 5: Ket qua sau training")
print("=" * 50)

final_pred = model(X)
print(f"\nInput       | Target | Predicted")
print(f"------------|--------|----------")
pred_np = final_pred.numpy()
for i in range(4):
    print(f" {X_data[i]}       |   {Y_data[i][0]}    |  {pred_np[i][0]:.4f}")

print(f"\nFinal loss: {alofen.mse_loss(final_pred, Y).numpy()[0]:.6f}")

# ============================================================
#  Profiler
# ============================================================
print("\n" + "=" * 50)
print("  STEP 6: Device Profiler")
print("=" * 50)
device.profile()

print("\n✓ Done! Framework Alofen da hoan thanh training tren chip ao.")
