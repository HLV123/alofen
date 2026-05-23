"""
Alofen v0.2.0 - XOR Training Example
Train a small neural network to learn XOR.
Uses Python-side autograd with C tensor operations.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

import numpy as np
import alofen

def main():
    alofen.about()

    # XOR dataset
    X = alofen.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    Y = np.array([[0], [1], [1], [0]], dtype=np.float32)

    # Network: 2 -> 8 -> 1
    model = alofen.nn.Sequential(
        alofen.nn.Linear(2, 8),
        alofen.nn.ReLU(),
        alofen.nn.Linear(8, 1),
        alofen.nn.Sigmoid()
    )
    print(model)

    optimizer = alofen.optim.SGD(lr=0.5, momentum=0.9).bind(model)

    # Train
    for epoch in range(1000):
        pred = model(X)
        pred_np = pred.data

        # MSE loss + gradient
        diff = pred_np - Y
        loss_val = np.mean(diff ** 2)
        grad_out = 2.0 * diff / Y.shape[0]

        # Backprop through all layers
        model.backward(grad_out)
        optimizer.step()
        optimizer.zero_grad()

        if epoch % 200 == 0:
            print(f"  epoch {epoch:4d}  loss = {loss_val:.6f}")

    # Final result
    pred = model(X)
    p = pred.data
    print(f"\n  Final predictions:")
    print(f"  [0,0] -> {p[0][0]:.3f}  (target: 0)")
    print(f"  [0,1] -> {p[1][0]:.3f}  (target: 1)")
    print(f"  [1,0] -> {p[2][0]:.3f}  (target: 1)")
    print(f"  [1,1] -> {p[3][0]:.3f}  (target: 0)")

if __name__ == "__main__":
    main()
