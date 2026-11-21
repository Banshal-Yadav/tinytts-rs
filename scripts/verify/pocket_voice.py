"""Build a REAL voice state from a reference clip, using ONNX Runtime.

This is the reference implementation of the cloning step:

  1. read the reference WAV, downmix to mono
  2. resample to the model's rate (24 kHz) - windowed sinc, not linear
  3. zero-pad to a whole number of `samples_per_frame` frames (cap 30 s)
  4. mimi_encoder -> latents [1, frames, conditioning_dim]
  5. prepend `bos_before_voice.npy` (1 frame) when the bundle asks for it
  6. flow_lm_main with an EMPTY sequence and those text embeddings -> the 16
     voice state tensors (KV caches), written as .npy for the Rust side

The resulting `voice/<state_N>.npy` files are exactly what
`runtime/examples/pocket.rs --voice <dir>` loads, so the Rust runtime and this
script start from a bit-identical voice.

Usage:
    python scripts/verify/pocket_voice.py <bundle_dir> <ref.wav> <out_dir>
"""

import json
import os
import sys
import wave

import numpy as np
import onnxruntime as ort

MAX_CLIP_SECONDS = 30.0


def read_wav_mono(path):
    """Read PCM16/24/32f WAV, average to mono, return (samples, rate)."""
    with wave.open(path, "rb") as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        a = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sw == 4:
        a = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8)
             | (b[:, 2].astype(np.int32) << 16))
        v = (v << 8) >> 8
        a = v.astype(np.float64) / 8388608.0
    else:
        raise SystemExit(f"unsupported WAV sample width {sw}")
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return a, sr


def resample_sinc(src, from_sr, to_sr, half=16, beta=8.6):
    """Windowed-sinc (Kaiser) resampler, matching runtime/src/pocket.rs."""
    if from_sr == to_sr or len(src) == 0:
        return src.copy()
    ratio = from_sr / to_sr
    out_len = int(np.floor(len(src) / ratio))
    n = 2 * half + 1
    t = np.arange(n) - half
    x = t / half
    win = np.where(
        np.abs(x) <= 1.0,
        np.i0(beta * np.sqrt(np.maximum(1.0 - x * x, 0.0))) / np.i0(beta),
        0.0,
    )
    cutoff = min(1.0, to_sr / from_sr)
    out = np.zeros(out_len, dtype=np.float64)
    idx = np.arange(len(src))
    for i in range(out_len):
        center = i * ratio
        base = int(np.floor(center))
        taps = base + t
        valid = (taps >= 0) & (taps < len(src))
        if not valid.any():
            continue
        d = center - taps[valid]
        s = np.where(d == 0.0, 1.0, np.sin(np.pi * d * cutoff) / (np.pi * d))
        c = s * win[valid]
        out[i] = (src[taps[valid]] * c).sum() / c.sum() if c.sum() != 0 else 0.0
    _ = idx
    return out


def fresh_state(entries, sess):
    """Initial state tensors from the flow_lm_main manifest, verbatim."""
    feeds = {}
    for e in entries:
        shape = e["shape"]
        n = int(np.prod(shape)) if shape else 1
        if e["dtype"] == "int64":
            feeds[e["input_name"]] = np.zeros(shape, dtype=np.int64)
        elif e["dtype"] == "bool":
            feeds[e["input_name"]] = np.full(
                shape, e.get("fill") == "ones", dtype=bool
            )
        else:
            fill = np.nan if e.get("fill") == "nan" else (1.0 if e.get("fill") == "ones" else 0.0)
            feeds[e["input_name"]] = np.full(shape, fill, dtype=np.float32)
        _ = n
    return feeds


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(2)
    bundle, ref_wav, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)

    meta = json.load(open(os.path.join(bundle, "bundle.json")))
    sr = int(meta["sample_rate"])
    spf = int(meta["samples_per_frame"])
    dim = int(meta["conditioning_dim"])
    flow_entries = meta["flow_lm_state_manifest"]

    audio, ref_sr = read_wav_mono(ref_wav)
    print(f"reference: {ref_wav}  {len(audio)/ref_sr:.3f}s @ {ref_sr} Hz")
    audio = resample_sinc(audio, ref_sr, sr)
    print(f"resampled: {len(audio)/sr:.3f}s @ {sr} Hz (windowed sinc)")

    # Cap and pad to whole frames, exactly as the reference implementation does.
    cap = int(MAX_CLIP_SECONDS * sr)
    if len(audio) > cap:
        audio = audio[:cap]
        print(f"capped at {MAX_CLIP_SECONDS:.0f}s")
    frames = int(np.ceil(len(audio) / spf))
    padded = np.zeros(frames * spf, dtype=np.float32)
    padded[: len(audio)] = audio.astype(np.float32)
    print(f"padded to {frames} frames ({len(padded)} samples)")

    enc = ort.InferenceSession(
        os.path.join(bundle, "mimi_encoder_int8.onnx"), providers=["CPUExecutionProvider"]
    )
    lat = enc.run(None, {"audio": padded[None, None, :]})[0]
    print(f"mimi_encoder -> latents {lat.shape}")

    # bos_before_voice, then the clip's frames.
    parts = []
    if meta.get("insert_bos_before_voice"):
        bos = np.load(os.path.join(bundle, meta["bos_before_voice_file"]))
        assert bos.shape[-1] == dim, f"bos last dim {bos.shape[-1]} != {dim}"
        parts.append(bos.astype(np.float32))
        print(f"bos_before_voice: {bos.shape}")
    parts.append(lat.astype(np.float32))
    embeddings = np.concatenate(parts, axis=1)
    print(f"text_embeddings: {embeddings.shape}")

    # Prime: empty sequence, voice embeddings, fresh state.
    flow = ort.InferenceSession(
        os.path.join(bundle, "flow_lm_main_int8.onnx"), providers=["CPUExecutionProvider"]
    )
    feeds = {"sequence": np.zeros((1, 0, int(meta["latent_dim"])), dtype=np.float32),
             "text_embeddings": embeddings}
    feeds.update(fresh_state(flow_entries, flow))
    out = flow.run(None, feeds)
    names = [o.name for o in flow.get_outputs()]
    print(f"priming: conditioning={out[0].ravel()[:4]} eos_logit={out[1].ravel()}")

    total = 0
    for e in flow_entries:
        idx = names.index(e["output_name"])
        arr = out[idx]
        p = os.path.join(out_dir, f"{e['input_name']}.npy")
        np.save(p, arr)
        total += arr.nbytes
    print(f"wrote {len(flow_entries)} state tensors to {out_dir} ({total:,} B)")

    # The audio the state came from, for listening/reference.
    np.save(os.path.join(out_dir, "_ref_24k.npy"), padded)
    print(f"voice ready: {out_dir}")


if __name__ == "__main__":
    main()