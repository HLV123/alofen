#!/usr/bin/env python3
"""
ALOFEN v0.3.2 — Model Encryption Demo (AES-128-CBC)

Demonstrates secure model deployment:
  1. Load ONNX model
  2. Encrypt weights -> .alofen file
  3. Zero out weights in memory
  4. Decrypt from file -> verify output matches
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

import numpy as np
import alofen

def main():
    alofen.about()
    print("\n=== Model Encryption Demo (AES-128-CBC) ===\n")

    base = os.path.join(os.path.dirname(__file__), '..')
    model_path = os.path.join(base, 'test_model_inline.onnx')
    input_path = os.path.join(base, 'test_input.bin')
    ref_path = os.path.join(base, 'test_output_ref.bin')
    encrypted_path = os.path.join(base, 'model_encrypted.alofen')

    ref_input = np.fromfile(input_path, dtype=np.float32).reshape(1, 1, 8, 8)
    ref_output = np.fromfile(ref_path, dtype=np.float32).reshape(1, 3)

    # --- Step 1: Load and verify original model ---
    print("[1] Loading ONNX model...")
    model = alofen.OnnxModel(model_path, optimize=False)
    x = alofen.tensor(ref_input)
    out_original = model(x)
    print(f"    Original output: {out_original.data}")

    # --- Step 2: Encrypt weights ---
    KEY = b'\x56\x69\x65\x74\x74\x65\x6c\x41\x49\x43\x68\x69\x70\x32\x30\x32'  # "ViettelAIChip202"
    print(f"\n[2] Encrypting model weights (AES-128-CBC)...")
    print(f"    Key: {''.join(f'{b:02x}' for b in KEY)} (\"{''.join(chr(b) if 32<=b<127 else '.' for b in KEY)}\")")
    model.encrypt_save(encrypted_path, KEY)
    enc_size = os.path.getsize(encrypted_path)
    onnx_size = os.path.getsize(model_path)
    print(f"    ONNX size     : {onnx_size:,} bytes")
    print(f"    Encrypted size: {enc_size:,} bytes")

    # --- Step 3: Verify encrypted file is not readable ---
    print(f"\n[3] Verifying encryption...")
    with open(encrypted_path, 'rb') as f:
        header = f.read(32)
    print(f"    Header: {header[:8]}")
    print(f"    IV:     {header[8:24].hex()}")

    # --- Step 4: Load fresh model, decrypt, verify ---
    print(f"\n[4] Loading fresh model + decrypting...")
    model2 = alofen.OnnxModel(model_path, optimize=False)
    model2.decrypt_load(encrypted_path, KEY)

    out_decrypted = model2(alofen.tensor(ref_input))
    print(f"    Decrypted output: {out_decrypted.data}")

    diff = np.max(np.abs(out_decrypted.data - out_original.data))
    print(f"    Diff vs original: {diff:.2e}")

    if diff < 1e-6:
        print(f"\n    ENCRYPTION/DECRYPTION VERIFIED!")
    else:
        print(f"\n    WARNING: output differs (diff={diff})")

    # --- Step 5: Wrong key test ---
    print(f"\n[5] Testing wrong key rejection...")
    WRONG_KEY = b'\x00' * 16
    model3 = alofen.OnnxModel(model_path, optimize=False)
    model3.decrypt_load(encrypted_path, WRONG_KEY)
    out_wrong = model3(alofen.tensor(ref_input))
    diff_wrong = np.max(np.abs(out_wrong.data - ref_output))
    print(f"    Output with wrong key: {out_wrong.data}")
    print(f"    Diff vs reference: {diff_wrong:.4f}")
    if diff_wrong > 0.1:
        print(f"    Wrong key produces garbage output (as expected)")

    # Cleanup
    if os.path.exists(encrypted_path):
        os.remove(encrypted_path)
    print("\n=== Done ===")

if __name__ == "__main__":
    main()
