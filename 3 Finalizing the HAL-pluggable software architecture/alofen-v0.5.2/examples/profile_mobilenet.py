#!/usr/bin/env python3
"""
Alofen v0.5 — Per-Layer Profiler Demo
Profile MobileNetV2 to find bottleneck layers

Usage: python examples/profile_mobilenet.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

import numpy as np
import alofen

def main():
    alofen.about()
    print("\n=== MobileNetV2 Per-Layer Profile ===\n")

    base = os.path.dirname(os.path.abspath(__file__))
    mob_path = os.path.join(base, '..', 'mobilenetv2_inline.onnx')

    if not os.path.exists(mob_path):
        print("mobilenetv2_inline.onnx not found")
        return

    # Load & optimize
    model = alofen.OnnxModel(mob_path, optimize=True)

    # Enable profiler
    alofen.profiler_enable()

    # Run inference
    inp = alofen.tensor(np.random.randn(1, 3, 224, 224).astype(np.float32))
    out = model(inp)

    # Print report
    alofen.profiler_report()
    alofen.profiler_disable()

    print(f"  Output shape: {out.shape}")
    print(f"  Top-5 classes: {np.argsort(out.data.flatten())[-5:][::-1].tolist()}")
    print()

if __name__ == "__main__":
    main()
