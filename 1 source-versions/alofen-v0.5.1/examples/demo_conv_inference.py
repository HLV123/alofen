"""
Alofen v0.3.0 - CNN Inference Demo

Demonstrates:
  1. Building a CNN manually (Conv2d -> ReLU -> MaxPool -> Flatten -> Linear)
  2. Running forward inference through the Python API
  3. Using functional ops (conv2d, maxpool2d, batchnorm, flatten)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

import numpy as np
import alofen

def main():
    alofen.about()

    # =====================================================
    #  1. Functional API demo
    # =====================================================
    print("=== Functional API ===\n")

    # Create a 4x4 single-channel image
    img = alofen.tensor(np.arange(1, 17, dtype=np.float32).reshape(1, 1, 4, 4))
    print(f"Input shape: {img.shape}")
    print(f"Input:\n{img.data}\n")

    # Conv2D: 3x3 kernel, stride=1, pad=0 -> 2x2 output
    w = alofen.tensor(np.array([[[[1,0,0],[0,1,0],[0,0,1]]]], dtype=np.float32))
    out = alofen.conv2d(img, w, stride=1, padding=0)
    print(f"Conv2D (3x3, s=1, p=0) -> {out.shape}")
    print(f"  values: {out.data.flatten()}")

    # Conv2D with padding: pad=1 -> 4x4 output
    out_pad = alofen.conv2d(img, w, stride=1, padding=1)
    print(f"Conv2D (3x3, s=1, p=1) -> {out_pad.shape}\n")

    # MaxPool2D: 2x2 kernel, stride=2
    pooled = alofen.maxpool2d(img, kernel_size=2, stride=2)
    print(f"MaxPool2D (2x2, s=2) -> {pooled.shape}")
    print(f"  values: {pooled.data.flatten()}")

    # GlobalAvgPool
    gavg = alofen.global_avgpool(img)
    print(f"GlobalAvgPool -> {gavg.shape}, value={gavg.data.flatten()[0]:.1f}")

    # BatchNorm
    gamma = alofen.tensor(np.array([2.0], dtype=np.float32))
    beta = alofen.tensor(np.array([1.0], dtype=np.float32))
    mean = alofen.tensor(np.array([8.5], dtype=np.float32))
    var = alofen.tensor(np.array([21.25], dtype=np.float32))
    bn = alofen.batchnorm(img, gamma, beta, mean, var, eps=1e-5)
    print(f"BatchNorm -> {bn.shape}, first val={bn.data.flatten()[0]:.3f}")

    # Flatten
    flat = alofen.flatten(img, start_dim=1)
    print(f"Flatten -> {flat.shape}")

    # Reshape
    reshaped = alofen.reshape(img, (2, 8))
    print(f"Reshape (2,8) -> {reshaped.shape}")

    # Concat
    a = alofen.tensor([1, 2, 3])
    b = alofen.tensor([4, 5, 6])
    catted = alofen.concat([a, b], axis=0)
    print(f"Concat -> {catted.shape}, values={catted.data}")

    # Clip (ReLU6)
    x = alofen.tensor([-2, 0, 3, 7, 10], )
    clipped = alofen.clip(x, 0.0, 6.0)
    print(f"Clip(0,6) -> {clipped.data}")

    # =====================================================
    #  2. nn module: build a small CNN
    # =====================================================
    print("\n=== nn.Sequential CNN ===\n")

    model = alofen.nn.Sequential(
        alofen.nn.Conv2d(1, 4, kernel_size=3, padding=1),   # [1,1,8,8] -> [1,4,8,8]
        alofen.nn.ReLU(),
        alofen.nn.MaxPool2d(2, 2),                          # -> [1,4,4,4]
        alofen.nn.Conv2d(4, 8, kernel_size=3, padding=1),   # -> [1,8,4,4]
        alofen.nn.ReLU(),
        alofen.nn.GlobalAvgPool(),                           # -> [1,8,1,1]
        alofen.nn.Flatten(),                                 # -> [1,8]
        alofen.nn.Linear(8, 3),                              # -> [1,3]
    )
    print(model)

    # Random 8x8 grayscale image
    x = alofen.tensor(np.random.randn(1, 1, 8, 8).astype(np.float32))
    print(f"\nInput: {x.shape}")

    output = model(x)
    print(f"Output: {output.shape}")
    print(f"Logits: {output.data}")

    # Softmax for probabilities
    probs = alofen.softmax(output, axis=-1)
    print(f"Probabilities: {probs.data}")
    print(f"Predicted class: {np.argmax(probs.data)}")

    print("\n=== Done ===")
    print("All v0.3 features working!")

if __name__ == '__main__':
    main()
