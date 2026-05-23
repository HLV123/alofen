"""
Alofen v0.2.0 - INT8 Quantization + Real-Time Scheduler Demo

1. Train XOR in float32
2. Quantize to INT8
3. Compare accuracy
4. Real-time scheduler demo
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

import numpy as np
import alofen

def main():
    alofen.about()

    # ========================================
    #  Part 1: Train XOR in float32
    # ========================================
    print("  [1] Training XOR model (float32)...\n")

    X = alofen.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    Y = np.array([[0], [1], [1], [0]], dtype=np.float32)

    model = alofen.nn.Sequential(
        alofen.nn.Linear(2, 16),
        alofen.nn.ReLU(),
        alofen.nn.Linear(16, 1),
        alofen.nn.Sigmoid()
    )

    optimizer = alofen.optim.SGD(lr=0.5, momentum=0.9).bind(model)

    for epoch in range(1500):
        pred = model(X)
        diff = pred.data - Y
        loss_val = np.mean(diff ** 2)
        model.backward(2.0 * diff / Y.shape[0])
        optimizer.step()
        optimizer.zero_grad()

    pred_fp32 = model(X)
    print("  Float32 predictions:")
    for i, label in enumerate(["[0,0]", "[0,1]", "[1,0]", "[1,1]"]):
        print(f"    {label} -> {pred_fp32.data[i][0]:.4f}")
    print(f"  Final loss: {loss_val:.6f}")

    # ========================================
    #  Part 2: INT8 Quantization
    # ========================================
    print(f"\n  [2] Quantizing to INT8...\n")

    # Quantize model weights
    model.quantize()
    print(model)

    # Quantize an input tensor and measure error
    x_test = alofen.tensor([[0.0, 1.0], [1.0, 0.0]])
    x_q = x_test.quantize()
    print(f"\n  Input tensor:")
    print(f"    float32 : {x_test.data.flatten()}")
    print(f"    int8    : {x_q.data.flatten()}")

    err = alofen.quantize_error(x_test, x_q)
    print(f"    RMSE    : {err:.6f}")

    # Measure weight quantization error
    for i, layer in enumerate(model.layers):
        if isinstance(layer, alofen.nn.Linear) and layer._weight_q is not None:
            # Sync weights to C tensor first
            layer.sync_weights()
            err = alofen.quantize_error(layer.weight, layer._weight_q)
            print(f"  Layer {i} weight quant RMSE: {err:.6f}")

    # ========================================
    #  Part 3: INT8 vs FP32 MatMul
    # ========================================
    print(f"\n  [3] INT8 vs FP32 MatMul comparison...\n")

    A = alofen.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B = alofen.tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])

    fp32_result = A @ B
    print(f"  FP32 matmul:\n    {fp32_result.data}")

    Aq = A.quantize()
    Bq = B.quantize()
    int8_result = Aq @ Bq
    print(f"  INT8 matmul:\n    {int8_result.data}")
    print(f"  Max error: {np.max(np.abs(fp32_result.data - int8_result.data)):.2f}")

    # ========================================
    #  Part 4: Real-Time Scheduler
    # ========================================
    print(f"\n  [4] Real-Time Scheduler (EDF)...\n")

    dev = alofen.Device("MissileChip-v1", cores=4)
    dev.set_scheduler(alofen.SCHED_EDF)
    dev.info()
    dev.scheduler_report()
    dev.profile()

    print("  Done!\n")

if __name__ == "__main__":
    main()
