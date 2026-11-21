"""Replay the Rust frame loop's own conditioning/z through ONNX Runtime.

End-to-end gate for the autoregressive loop. The Rust runtime records, for every
frame, the `conditioning` it computed and the `z` it drew; this script feeds
exactly those back through ORT's `flow_lm_flow` (and the same latents through
`mimi_decoder`) and compares.

Feeding the *same* conditioning and z to both sides isolates the arithmetic from
any difference in the frame loop's control flow (EOS timing, priming, chunking).

Gate: correlation > 0.99, and SNR within the same order as the ORT-vs-ORT
(1e-5 perturbed) floor of ~17 dB.

Usage:
    python scripts/verify/pocket_replay.py <bundle_dir> <trace.json> [rust_audio.npy]
"""

import json
import os
import sys

import numpy as np
import onnxruntime as ort

BUNDLE = sys.argv[1]
TRACE_JSON = sys.argv[2]
RUST_AUDIO = sys.argv[3] if len(sys.argv) > 3 else None
SAMPLE_RATE = 24000
DECODE_BATCH = 12


def metrics(x, y):
    rms_sig = float(np.sqrt((y ** 2).mean()))
    rms_err = float(np.sqrt(((x - y) ** 2).mean()))
    snr = 20 * np.log10(rms_sig / rms_err) if rms_err > 0 else float("inf")
    corr = float(np.corrcoef(x.ravel(), y.ravel())[0, 1])
    return float(np.abs(x - y).max()), snr, corr


def load_audio(path):
    """Accept a `.npy` or a raw little-endian f32 dump (what the Rust example emits)."""
    if path.endswith(".npy"):
        return np.load(path)
    return np.fromfile(path, dtype="<f4")


def load_latents(path, dim=32):
    """Accept a `.npy` or a raw f32 dump of [frames, dim] latents."""
    if path.endswith(".npy"):
        a = np.load(path)
        return a.reshape(-1, dim)
    return np.fromfile(path, dtype="<f4").reshape(-1, dim)


def fresh_state(sess, skip):
    """Initial state tensors, exactly as bundle.json's mimi manifest prescribes."""
    meta = json.load(open(os.path.join(BUNDLE, "bundle.json")))
    entries = {e["input_name"]: e for e in meta["mimi_state_manifest"]}
    out = {}
    for i in sess.get_inputs():
        if i.name in skip:
            continue
        e = entries[i.name]
        shape = e["shape"]
        if i.type == "tensor(bool)":
            out[i.name] = np.full(shape, e.get("fill") == "ones", dtype=bool)
        elif i.type == "tensor(int64)":
            out[i.name] = np.zeros(shape, dtype=np.int64)
        else:
            out[i.name] = np.full(
                shape, np.nan if e.get("fill") == "nan" else 0.0, dtype=np.float32
            )
    return out


def main():
    tr = json.load(open(TRACE_JSON))
    frames = tr["frames"]
    print(f"trace: {len(frames)} frames, text={tr['text']!r}")

    # 1. flow: same c and same z in, compare latent.
    flow = ort.InferenceSession(
        os.path.join(BUNDLE, "flow_lm_flow_int8.onnx"), providers=["CPUExecutionProvider"]
    )
    c = np.array([f["conditioning"] for f in frames], dtype=np.float32)
    z = np.array([f["z"] for f in frames], dtype=np.float32)
    rust_lat = np.array([f["latent"] for f in frames], dtype=np.float32)
    ort_lat = np.concatenate(
        [flow.run(None, {"c": c[i : i + 1], "x": z[i : i + 1]})[0] for i in range(len(frames))],
        axis=0,
    )
    a, s, r = metrics(ort_lat, rust_lat)
    print(f"\nflow    (same conditioning + same z): max_abs={a:.3e} SNR={s:6.2f} dB corr={r:.7f}")

    # 2. decoder: same latents in, compare audio. The decoder is stateful, so the
    #    out_state_* outputs are threaded back in for the next batch.
    dec = ort.InferenceSession(
        os.path.join(BUNDLE, "mimi_decoder_int8.onnx"), providers=["CPUExecutionProvider"]
    )
    state = fresh_state(dec, skip={"latent"})
    audio_parts = []
    for i in range(0, len(frames), DECODE_BATCH):
        lat = rust_lat[i : i + DECODE_BATCH].astype(np.float32)
        feeds = dict(state)
        # latent is [1, frames, 32]; rust_lat is [frames, 32].
        feeds["latent"] = lat[None, :, :]
        res = dec.run(None, feeds)
        audio_parts.append(res[0])
        for j in range(len(state)):
            state[f"state_{j}"] = res[1 + j]
    ort_audio = np.concatenate(audio_parts, axis=-1).ravel()
    print(
        f"decoder (same latents): {ort_audio.shape[0]} samples "
        f"({ort_audio.shape[0] / SAMPLE_RATE:.3f} s)"
    )

    if RUST_AUDIO:
        rust_audio = load_audio(RUST_AUDIO).ravel()
        n = min(len(rust_audio), len(ort_audio))
        if len(rust_audio) != len(ort_audio):
            print(
                f"  NOTE: length differs, rust={len(rust_audio)} ort={len(ort_audio)}, "
                f"comparing first {n}"
            )
        a, s, r = metrics(ort_audio[:n], rust_audio[:n])
        print(f"\ndecoder (same latents): max_abs={a:.3e} SNR={s:6.2f} dB corr={r:.7f}")
        print(
            f"  gate: corr>0.99 -> {'PASS' if r > 0.99 else 'FAIL'}; "
            f"SNR>=15 dB -> {'PASS' if s >= 15 else 'FAIL'}"
        )


if __name__ == "__main__":
    main()
