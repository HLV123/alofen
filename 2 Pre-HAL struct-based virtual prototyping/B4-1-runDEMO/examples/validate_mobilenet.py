#!/usr/bin/env python3
"""
ALOFEN v0.3.2 — MobileNetV2 ONNX Validation
Loads a real 3.5M-param MobileNetV2 model and validates against PyTorch.
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

def main():
    import numpy as np
    import alofen

    alofen.about()
    print("\n=== MobileNetV2 (3.5M params) ===\n")

    base = os.path.join(os.path.dirname(__file__), '..')
    model_path = os.path.join(base, 'mobilenetv2_inline.onnx')
    input_path = os.path.join(base, 'mobilenet_input.bin')
    ref_path = os.path.join(base, 'mobilenet_output_ref.bin')

    if not os.path.exists(model_path):
        print("ERROR: mobilenetv2_inline.onnx not found.")
        print("Export with: python -c \"import torch; import torchvision.models as m; ...\"")
        return

    ref_input = np.fromfile(input_path, dtype=np.float32).reshape(1, 3, 224, 224)
    ref_output = np.fromfile(ref_path, dtype=np.float32).reshape(1, 1000)

    # Load + optimize
    t0 = time.time()
    model = alofen.OnnxModel(model_path, optimize=True)
    t_load = (time.time() - t0) * 1000
    model.print_graph()

    # Benchmark
    x = alofen.tensor(ref_input)
    times = []
    for i in range(5):
        t0 = time.time()
        output = model(x)
        times.append((time.time() - t0) * 1000)

    # Validate
    alo = output.data.flatten()
    ref = ref_output.flatten()
    max_diff = np.max(np.abs(alo - ref))

    print(f"\n  Load + optimize : {t_load:.0f} ms")
    print(f"  Inference (avg) : {np.mean(times):.0f} ms")
    print(f"  Inference (min) : {np.min(times):.0f} ms")
    print(f"  Max diff        : {max_diff:.2e}")
    print(f"  Model params    : 3,469,766")
    print(f"  Input           : [1, 3, 224, 224]")
    print(f"  Output          : [1, 1000]")
    status = "PASS" if max_diff < 0.01 else "FAIL"
    print(f"\n  VALIDATION: {status}")

if __name__ == "__main__":
    main()
