#!/usr/bin/env python3
"""
ALOFEN v0.3.2 — ONNX Model Validation Demo
Exports a CNN from PyTorch, loads in Alofen, validates output match.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

def main():
    try:
        import torch
        import torch.nn as nn
        HAS_TORCH = True
    except ImportError:
        HAS_TORCH = False

    import numpy as np
    import alofen

    alofen.about()
    print("\n=== ONNX Model Validation ===\n")

    model_path = os.path.join(os.path.dirname(__file__), '..', 'test_model_inline.onnx')
    input_path = os.path.join(os.path.dirname(__file__), '..', 'test_input.bin')
    ref_path = os.path.join(os.path.dirname(__file__), '..', 'test_output_ref.bin')

    if HAS_TORCH and not os.path.exists(model_path):
        print("Exporting MiniCNN from PyTorch...")

        class MiniCNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(1, 4, 3, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(4)
                self.relu1 = nn.ReLU()
                self.pool1 = nn.MaxPool2d(2, 2)
                self.conv2 = nn.Conv2d(4, 8, 3, padding=1, bias=False)
                self.bn2 = nn.BatchNorm2d(8)
                self.relu2 = nn.ReLU()
                self.gap = nn.AdaptiveAvgPool2d(1)
                self.fc = nn.Linear(8, 3)
            def forward(self, x):
                x = self.relu1(self.bn1(self.conv1(x)))
                x = self.pool1(x)
                x = self.relu2(self.bn2(self.conv2(x)))
                x = self.gap(x)
                x = x.view(x.size(0), -1)
                return self.fc(x)

        model = MiniCNN()
        model.eval()
        torch.manual_seed(42)
        x = torch.randn(1, 1, 8, 8)

        with torch.no_grad():
            ref = model(x).numpy()

        torch.onnx.export(model, x, model_path,
                          input_names=["input"], output_names=["output"],
                          opset_version=11, do_constant_folding=False)
        x.numpy().tofile(input_path)
        ref.tofile(ref_path)
        print(f"  Model: {model_path}")
        print(f"  PyTorch output: {ref}\n")

    if not os.path.exists(model_path):
        print("ERROR: test_model_inline.onnx not found. Run with PyTorch to generate.")
        return

    ref_input = np.fromfile(input_path, dtype=np.float32).reshape(1, 1, 8, 8)
    ref_output = np.fromfile(ref_path, dtype=np.float32).reshape(1, 3)
    print(f"PyTorch reference: {ref_output}")

    # Load and run WITHOUT optimizer
    print("\n--- Without Optimizer ---")
    model = alofen.OnnxModel(model_path, optimize=False)
    model.print_graph()
    out = model(alofen.tensor(ref_input))
    diff = np.max(np.abs(out.data.flatten() - ref_output.flatten()))
    print(f"Alofen output: {out.data}")
    print(f"Max diff: {diff:.1e}  {'PASS' if diff < 0.001 else 'FAIL'}")

    # Load and run WITH optimizer (Conv+ReLU fusion)
    print("\n--- With Optimizer (Conv+ReLU fusion) ---")
    model_opt = alofen.OnnxModel(model_path, optimize=True)
    model_opt.print_graph()
    out_opt = model_opt(alofen.tensor(ref_input))
    diff_opt = np.max(np.abs(out_opt.data.flatten() - ref_output.flatten()))
    print(f"Alofen output: {out_opt.data}")
    print(f"Max diff: {diff_opt:.1e}  {'PASS' if diff_opt < 0.001 else 'FAIL'}")

    print(f"\n{'='*50}")
    if diff < 0.001 and diff_opt < 0.001:
        print("  ALL VALIDATIONS PASSED")
    else:
        print("  SOME VALIDATIONS FAILED")

if __name__ == "__main__":
    main()
