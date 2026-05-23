#!/usr/bin/env python3
"""
ALOFEN v0.3.2 — Performance Benchmark Suite
Measures latency, throughput, memory, and compares with NumPy baseline.

Run: python examples/benchmark.py
"""
import sys, os, time, gc
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

import numpy as np
import alofen

def bench(fn, warmup=3, runs=20, label=""):
    """Benchmark a function, return (avg_ms, min_ms, max_ms)"""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        gc.disable()
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
        gc.enable()
    avg = np.mean(times)
    mn = np.min(times)
    mx = np.max(times)
    return avg, mn, mx

def numpy_conv2d(x, w, stride=1, padding=0):
    """Pure NumPy im2col conv2d for fair comparison"""
    N, IC, IH, IW = x.shape
    OC, _, KH, KW = w.shape
    if padding > 0:
        x = np.pad(x, ((0,0),(0,0),(padding,padding),(padding,padding)))
    _, _, PH, PW = x.shape
    OH = (PH - KH) // stride + 1
    OW = (PW - KW) // stride + 1
    # im2col
    col = np.zeros((N, IC * KH * KW, OH * OW), dtype=np.float32)
    for kh in range(KH):
        for kw in range(KW):
            for ic in range(IC):
                idx = ic * KH * KW + kh * KW + kw
                for oh in range(OH):
                    for ow in range(OW):
                        ih = oh * stride + kh
                        iw = ow * stride + kw
                        col[:, idx, oh * OW + ow] = x[:, ic, ih, iw]
    w_mat = w.reshape(OC, -1)
    out = w_mat @ col[0]
    return out.reshape(1, OC, OH, OW)

def numpy_matmul(a, b):
    return a @ b

def main():
    alofen.about()
    print("\n" + "="*60)
    print("  ALOFEN PERFORMANCE BENCHMARK")
    print("="*60)

    results = []

    # -------------------------------------------------------
    # 1. MatMul benchmarks
    # -------------------------------------------------------
    print("\n--- MatMul ---")
    for M, K, N in [(64,64,64), (128,128,128), (256,256,256), (512,512,512)]:
        a_np = np.random.randn(M, K).astype(np.float32)
        b_np = np.random.randn(K, N).astype(np.float32)
        a_alo = alofen.tensor(a_np)
        b_alo = alofen.tensor(b_np)

        avg_alo, mn_alo, _ = bench(lambda: a_alo @ b_alo, runs=30)
        avg_np, mn_np, _ = bench(lambda: a_np @ b_np, runs=30)

        ops = 2 * M * K * N
        gflops_alo = ops / (mn_alo / 1000) / 1e9
        gflops_np = ops / (mn_np / 1000) / 1e9
        ratio = avg_np / avg_alo if avg_alo > 0 else 0

        print(f"  [{M}x{K}]@[{K}x{N}]  Alofen: {mn_alo:.2f}ms ({gflops_alo:.2f} GFLOPS)  "
              f"NumPy: {mn_np:.2f}ms ({gflops_np:.2f} GFLOPS)  ratio: {ratio:.2f}x")
        results.append(("MatMul", f"{M}x{K}x{N}", mn_alo, mn_np, gflops_alo))

    # -------------------------------------------------------
    # 2. Conv2D benchmarks
    # -------------------------------------------------------
    print("\n--- Conv2D (im2col + tiled GEMM) ---")
    configs = [
        (1, 3, 32, 32, 16, 3, 1, 1,   "Small (32x32, 3->16, k3)"),
        (1, 16, 56, 56, 32, 3, 1, 1,   "Medium (56x56, 16->32, k3)"),
        (1, 32, 28, 28, 64, 3, 1, 1,   "ResNet-like (28x28, 32->64, k3)"),
        (1, 64, 14, 14, 128, 3, 1, 1,  "Deep (14x14, 64->128, k3)"),
        (1, 128, 7, 7, 256, 3, 1, 1,   "Bottleneck (7x7, 128->256, k3)"),
        (1, 32, 112, 112, 32, 3, 1, 1, "MobileNet-DW (112x112, 32->32, k3)"),
        (1, 64, 56, 56, 128, 1, 1, 0,  "1x1 Pointwise (56x56, 64->128)"),
    ]
    for N, IC, H, W, OC, K, S, P, desc in configs:
        x_np = np.random.randn(N, IC, H, W).astype(np.float32)
        w_np = np.random.randn(OC, IC, K, K).astype(np.float32)
        x_alo = alofen.tensor(x_np)
        w_alo = alofen.tensor(w_np)

        avg_alo, mn_alo, _ = bench(lambda: alofen.conv2d(x_alo, w_alo, stride=S, padding=P), runs=10)

        OH = (H + 2*P - K) // S + 1
        OW = (W + 2*P - K) // S + 1
        flops = 2 * N * OC * OH * OW * IC * K * K
        gflops = flops / (mn_alo / 1000) / 1e9
        ms_per_elem = mn_alo / (N * OC * OH * OW) * 1e6  # ns per output element

        print(f"  {desc}")
        print(f"    Alofen: {mn_alo:.2f}ms  ({gflops:.2f} GFLOPS, {ms_per_elem:.0f} ns/elem)")
        results.append(("Conv2D", desc, mn_alo, 0, gflops))

    # -------------------------------------------------------
    # 3. MobileNetV2 end-to-end
    # -------------------------------------------------------
    print("\n--- MobileNetV2 End-to-End (3.5M params) ---")
    model_path = os.path.join(os.path.dirname(__file__), '..', 'mobilenetv2_inline.onnx')
    input_path = os.path.join(os.path.dirname(__file__), '..', 'mobilenet_input.bin')

    if os.path.exists(model_path):
        ref_input = np.fromfile(input_path, dtype=np.float32).reshape(1, 3, 224, 224)

        # Without optimizer
        model_raw = alofen.OnnxModel(model_path, optimize=False)
        x = alofen.tensor(ref_input)
        avg_raw, mn_raw, mx_raw = bench(lambda: model_raw(x), warmup=2, runs=5)

        # With optimizer
        model_opt = alofen.OnnxModel(model_path, optimize=True)
        avg_opt, mn_opt, mx_opt = bench(lambda: model_opt(x), warmup=2, runs=5)

        speedup = avg_raw / avg_opt if avg_opt > 0 else 0
        # Rough FLOPs for MobileNetV2: ~300M
        est_gflops = 0.3 / (mn_opt / 1000)

        print(f"  Without optimizer: {mn_raw:.0f}ms (avg {avg_raw:.0f}ms)")
        print(f"  With optimizer   : {mn_opt:.0f}ms (avg {avg_opt:.0f}ms)")
        print(f"  Speedup          : {speedup:.2f}x")
        print(f"  Est. throughput  : {1000/mn_opt:.1f} inferences/sec")
        print(f"  Est. GFLOPS      : {est_gflops:.2f}")
        results.append(("MobileNetV2", "no-opt", mn_raw, 0, 0))
        results.append(("MobileNetV2", "optimized", mn_opt, 0, est_gflops))
    else:
        print("  (mobilenetv2_inline.onnx not found, skipping)")

    # -------------------------------------------------------
    # 4. MiniCNN end-to-end
    # -------------------------------------------------------
    print("\n--- MiniCNN End-to-End (validation model) ---")
    mini_path = os.path.join(os.path.dirname(__file__), '..', 'test_model_inline.onnx')
    mini_input = os.path.join(os.path.dirname(__file__), '..', 'test_input.bin')
    if os.path.exists(mini_path):
        ref_in = np.fromfile(mini_input, dtype=np.float32).reshape(1, 1, 8, 8)
        model_mini = alofen.OnnxModel(mini_path, optimize=True)
        x_mini = alofen.tensor(ref_in)
        avg_mini, mn_mini, _ = bench(lambda: model_mini(x_mini), warmup=10, runs=100)
        print(f"  Inference: {mn_mini*1000:.0f} us (avg {avg_mini*1000:.0f} us)")
        print(f"  Throughput: {1000/avg_mini:.0f} inferences/sec")

    # -------------------------------------------------------
    # 5. Memory usage estimate
    # -------------------------------------------------------
    print("\n--- Memory Footprint ---")
    import struct
    model_mb = os.path.getsize(model_path) / 1024 / 1024 if os.path.exists(model_path) else 0
    input_mb = ref_input.nbytes / 1024 / 1024 if os.path.exists(model_path) else 0
    # Rough estimate: peak activation = largest intermediate tensor
    # For MobileNetV2 224x224: ~1.4MB peak activation
    peak_act_mb = (1 * 32 * 112 * 112 * 4) / 1024 / 1024  # largest feature map
    print(f"  Model weights  : {model_mb:.1f} MB")
    print(f"  Input tensor   : {input_mb:.1f} MB")
    print(f"  Peak activation: ~{peak_act_mb:.1f} MB (estimated)")
    print(f"  Total runtime  : ~{model_mb + input_mb + peak_act_mb:.1f} MB")

    # -------------------------------------------------------
    # Summary table
    # -------------------------------------------------------
    print("\n" + "="*60)
    print("  BENCHMARK SUMMARY")
    print("="*60)
    print(f"  {'Test':<35} {'Time':>8} {'GFLOPS':>8}")
    print(f"  {'-'*35} {'-'*8} {'-'*8}")
    for cat, name, t, _, gf in results:
        label = f"{cat}: {name}"
        if len(label) > 35: label = label[:32] + "..."
        gf_str = f"{gf:.2f}" if gf > 0 else "-"
        print(f"  {label:<35} {t:>7.2f}ms {gf_str:>8}")

    print(f"\n  Platform: {sys.platform}, Python {sys.version.split()[0]}")
    print(f"  Backend: C (single-threaded, no SIMD)")
    print(f"  Note: NumPy uses BLAS (OpenBLAS/MKL), Alofen uses pure C")
    print()

if __name__ == "__main__":
    main()
