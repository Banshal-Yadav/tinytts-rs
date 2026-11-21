"""Measure the ONNX Runtime noise floor for the Pocket TTS decoder.

Establishes what accuracy is *achievable* before any exact-match gate is written.
Two measurements, both on the exact input the golden dump used:

  A. ORT vs itself, different intra-op thread counts, identical input.
     This is the floor caused by non-deterministic accumulation order.
  B. ORT vs itself, identical input but one latent element perturbed.
     This is the model's own sensitivity: how much audio error a 1-ULP change
     to the decoder's input produces.

If B is large, the decoder amplifies input noise, and an exact per-element gate
on the decoder output is not a meaningful target - correlation/SNR is.

Usage: python scripts/verify/pocket_noise_floor.py <bundle_dir> [golden_dir]
"""

import json
import os
import sys

import numpy as np
import onnxruntime as ort

BUNDLE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.environ.get("TEMP", "/tmp"), "nircode", "scratch", "pocket-tts"
)
GOLDEN = sys.argv[2] if len(sys.argv) > 2 else "pocket_golden"


def metrics(x, y):
    rms_sig = float(np.sqrt((y ** 2).mean()))
    rms_err = float(np.sqrt(((x - y) ** 2).mean()))
    snr = 20 * np.log10(rms_sig / rms_err) if rms_err > 0 else float("inf")
    corr = float(np.corrcoef(x.ravel(), y.ravel())[0, 1])
    return float(np.abs(x - y).max()), snr, corr


def session(name, threads=1):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    return ort.InferenceSession(
        os.path.join(BUNDLE, f"{name}.onnx"), so, providers=["CPUExecutionProvider"]
    )


def feeds_from_golden(case):
    d = os.path.join(GOLDEN, case, "feeds")
    return {f[:-4]: np.load(os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".npy")}


def main():
    name = "mimi_decoder_int8"
    s = session(name, 1)
    feeds = feeds_from_golden("decode")
    base = s.run(None, feeds)[0]
    print(f"decoder on the golden input: peak={np.abs(base).max():.4f} "
          f"rms={np.sqrt((base**2).mean()):.5f} samples={base.shape[-1]}")

    print("\nA. ORT vs ORT, identical input, different thread counts")
    for th in (2, 4, 8):
        other = session(name, th).run(None, feeds)[0]
        a, snr, corr = metrics(other, base)
        print(f"   threads={th} vs 1 : max_abs={a:.3e}  SNR={snr:6.2f} dB  corr={corr:.7f}")

    print("\nB. ORT vs ORT, identical input, ONE latent element perturbed")
    for delta in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
        f2 = dict(feeds)
        f2["latent"] = feeds["latent"].copy()
        f2["latent"][0, 0, 0] += delta
        other = s.run(None, f2)[0]
        a, snr, corr = metrics(other, base)
        print(f"   latent+{delta:.0e} : max_abs={a:.3e}  SNR={snr:6.2f} dB  corr={corr:.7f}")
    print("\nThe 1e-5 row is the key number: that is the scale of the difference our "
          "LayerNormalization\nproduces, and it moves the decoder's own output to this "
          "SNR. Any gate on decoder\naudio must therefore be correlation/SNR based, not "
          "per-element exact.")


if __name__ == "__main__":
    main()
