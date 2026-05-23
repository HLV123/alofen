#!/usr/bin/env python3
"""
Alofen v0.5 — MicroNet: Tiny Model for Missile Guidance
5-class target classifier, <50KB, <1ms inference target

Usage: python examples/demo_micronet.py
"""

import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

import numpy as np
import alofen


def main():
    alofen.about()
    print("\n" + "="*60)
    print("  MicroNet-Missile: Tiny Model for Edge AI")
    print("="*60)

    # ── Architecture ──
    print("""
  Design constraints:
    - Input   : 32x32 grayscale (1ch) from IR camera
    - Classes : [target, terrain, sky, decoy, unknown]
    - Weights : <50 KB (fits 256KB SRAM)
    - Latency : <1 ms (real-time guidance loop)
    - Power   : minimal (battery on missile)
    """)

    model = alofen.nn.Sequential(
        alofen.nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=1),   # 32->16, 8ch
        alofen.nn.ReLU(),
        alofen.nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),  # 16->8, 16ch
        alofen.nn.ReLU(),
        alofen.nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), # 8->4, 32ch
        alofen.nn.ReLU(),
        alofen.nn.GlobalAvgPool(),                                     # 4->1, 32ch
        alofen.nn.Flatten(start_dim=1),                                # 32
        alofen.nn.Linear(32, 5),                                       # 5 classes
    )
    print(model)

    # ── Count parameters & memory ──
    n_params = 0
    for layer in model.layers:
        if hasattr(layer, 'parameters'):
            for p in layer.parameters():
                n_params += p.data.size

    fp32_bytes = n_params * 4
    int8_bytes = n_params * 1

    print(f"\n  Parameters : {n_params:,}")
    print(f"  FP32 size  : {fp32_bytes:,} bytes ({fp32_bytes/1024:.1f} KB)")
    print(f"  INT8 size  : {int8_bytes:,} bytes ({int8_bytes/1024:.1f} KB)")

    # ── Memory budget on chip ──
    sram_total = 256 * 1024
    input_bytes = 32 * 32 * 1  # INT8 input
    # Activations: largest intermediate = after first conv = 16*16*8*4 = 8192
    act_bytes = 16 * 16 * 8 * 4  # peak activation (FP32)
    code_bytes = 32 * 1024  # estimated code + stack
    total_on_chip = int8_bytes + input_bytes + act_bytes + code_bytes

    print(f"\n  --- Memory Budget (ViettelChip-32nm, 256KB SRAM) ---")
    print(f"  Model weights (INT8) : {int8_bytes:>6,} bytes ({int8_bytes/1024:.1f} KB)")
    print(f"  Input buffer         : {input_bytes:>6,} bytes ({input_bytes/1024:.1f} KB)")
    print(f"  Peak activation      : {act_bytes:>6,} bytes ({act_bytes/1024:.1f} KB)")
    print(f"  Code + stack         : {code_bytes:>6,} bytes ({code_bytes/1024:.1f} KB)")
    print(f"  ─────────────────────────────────────")
    print(f"  Total                : {total_on_chip:>6,} bytes ({total_on_chip/1024:.1f} KB)")
    print(f"  SRAM available       : {sram_total:>6,} bytes ({sram_total/1024:.0f} KB)")
    print(f"  Utilization          : {total_on_chip/sram_total*100:.1f}%")
    if total_on_chip < sram_total:
        print(f"  Status               : FITS IN SRAM")
    else:
        print(f"  Status               : DOES NOT FIT!")

    # ── MACs count ──
    # Conv1: 1*8*3*3 * 16*16 = 18432
    # Conv2: 8*16*3*3 * 8*8 = 73728
    # Conv3: 16*32*3*3 * 4*4 = 73728
    # Linear: 32*5 = 160
    total_macs = (1*8*3*3*16*16) + (8*16*3*3*8*8) + (16*32*3*3*4*4) + (32*5)
    print(f"\n  Total MACs           : {total_macs:,}")
    print(f"  FLOPs                : {total_macs*2:,}")

    # ── Latency benchmark ──
    print(f"\n  --- Latency Benchmark ---")

    img = alofen.tensor(np.random.randn(1, 1, 32, 32).astype(np.float32))

    # Warmup
    for _ in range(10):
        _ = model(img)

    # Benchmark
    times = []
    for _ in range(1000):
        t0 = time.perf_counter()
        out = model(img)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e6)  # microseconds

    avg_us = np.mean(times)
    min_us = np.min(times)
    p99_us = np.percentile(times, 99)
    fps = 1e6 / avg_us

    print(f"  Runs     : 1000")
    print(f"  Avg      : {avg_us:.0f} us ({avg_us/1000:.2f} ms)")
    print(f"  Min      : {min_us:.0f} us ({min_us/1000:.2f} ms)")
    print(f"  P99      : {p99_us:.0f} us ({p99_us/1000:.2f} ms)")
    print(f"  FPS      : {fps:.0f} inferences/sec")

    target_us = 1000  # 1ms target
    if avg_us < target_us:
        print(f"  Status   : MEETS TARGET (<{target_us} us)")
    else:
        print(f"  Status   : ABOVE TARGET ({avg_us:.0f} > {target_us} us)")
        print(f"  Headroom : need {avg_us/target_us:.1f}x speedup on chip")

    # ── Classification demo ──
    print(f"\n  --- Classification Demo ---")
    classes = ["target", "terrain", "sky", "decoy", "unknown"]

    np.random.seed(42)
    for scenario in ["target", "sky", "decoy"]:
        img_data = np.random.randn(1, 1, 32, 32).astype(np.float32) * 0.3
        if scenario == "target":
            img_data[0, 0, 12:20, 12:20] += 3.0  # bright blob in center
        elif scenario == "sky":
            img_data[0, 0, :, :] += 0.1  # uniform low
        elif scenario == "decoy":
            img_data[0, 0, ::4, ::4] += 2.0  # periodic pattern

        out = model(alofen.tensor(img_data))
        probs = np.exp(out.data.flatten())
        probs = probs / probs.sum()
        pred = classes[np.argmax(probs)]
        conf = np.max(probs) * 100

        print(f"  Scenario '{scenario}': predicted '{pred}' ({conf:.1f}%)")
        print(f"    probs: {dict(zip(classes, [f'{p:.1%}' for p in probs]))}")

    # ── Chip deployment estimate ──
    print(f"\n  --- Chip Deployment Estimate ---")
    chip_clock_mhz = 500  # 32nm, conservative
    chip_mac_per_cycle = 8  # assume simple SIMD
    chip_macs_per_sec = chip_clock_mhz * 1e6 * chip_mac_per_cycle
    chip_latency_us = total_macs / chip_macs_per_sec * 1e6

    print(f"  Chip clock       : {chip_clock_mhz} MHz")
    print(f"  MACs/cycle       : {chip_mac_per_cycle}")
    print(f"  Chip throughput  : {chip_macs_per_sec/1e9:.1f} GMAC/s")
    print(f"  Est. latency     : {chip_latency_us:.0f} us ({chip_latency_us/1000:.2f} ms)")
    if chip_latency_us < 1000:
        print(f"  Verdict          : REAL-TIME CAPABLE (<1ms)")
    else:
        print(f"  Verdict          : needs optimization")

    # ── Summary ──
    print(f"\n{'='*60}")
    print(f"  MicroNet-Missile Summary")
    print(f"{'='*60}")
    print(f"  Parameters     : {n_params:,} ({int8_bytes/1024:.1f} KB INT8)")
    print(f"  MACs           : {total_macs:,} ({total_macs*2/1000:.0f} FLOPs)")
    print(f"  SRAM usage     : {total_on_chip/1024:.1f} KB / 256 KB ({total_on_chip/sram_total*100:.0f}%)")
    print(f"  Latency (x86)  : {avg_us:.0f} us")
    print(f"  Latency (chip) : {chip_latency_us:.0f} us (estimated)")
    print(f"  Real-time      : {'YES' if chip_latency_us < 1000 else 'NO'}")
    print()

if __name__ == "__main__":
    main()
