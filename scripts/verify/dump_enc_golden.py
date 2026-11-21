"""Golden for the voice-cloning path (Milestone C): ORT `mimi_encoder` latents.

Runs exactly the pre-encoder steps of `pocket_voice.py` on a reference clip
(read -> mono -> windowed-sinc resample to the model rate -> cap 30 s -> pad to a
whole frame), then the ORT encoder, and saves:

    <out>/latents.npy   ORT encoder output  [1, frames, 112]
    <out>/_padded.npy   the exact f32 clip that was fed, after resampling/padding
    <out>/meta.json     frames, samples, source clip

`runtime/tests/enc_gate.rs` feeds `_padded.npy` through the Rust encoder and
compares against `latents.npy`. Splitting the golden at the encoder boundary is
deliberate: if the comparison fails, it is the encoder, not the resampler - the
resampler is checked separately by reproducing `_padded.npy`.

Usage:
    python scripts/verify/dump_enc_golden.py <bundle_dir> <ref.wav> <out_dir>
"""

import json
import os
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pocket_voice import MAX_CLIP_SECONDS, read_wav_mono, resample_sinc  # noqa: E402


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(2)
    bundle, ref_wav, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)

    meta = json.load(open(os.path.join(bundle, "bundle.json")))
    sr = int(meta["sample_rate"])
    spf = int(meta["samples_per_frame"])

    audio, ref_sr = read_wav_mono(ref_wav)
    print(f"ref      : {ref_wav}  {len(audio)} samples @ {ref_sr} Hz ({len(audio)/ref_sr:.3f}s)")
    audio = resample_sinc(audio, ref_sr, sr)
    cap = int(MAX_CLIP_SECONDS * sr)
    if len(audio) > cap:
        audio = audio[:cap]
        print(f"capped at {MAX_CLIP_SECONDS:.0f}s")
    frames = int(np.ceil(len(audio) / spf))
    padded = np.zeros(frames * spf, dtype=np.float32)
    padded[: len(audio)] = audio.astype(np.float32)
    print(f"padded   : {frames} frames ({len(padded)} samples @ {sr} Hz)")

    enc = ort.InferenceSession(
        os.path.join(bundle, "mimi_encoder_int8.onnx"), providers=["CPUExecutionProvider"]
    )
    lat = enc.run(None, {"audio": padded[None, None, :]})[0].astype(np.float32)
    print(f"latents  : {lat.shape}  rms={np.sqrt((lat.astype(np.float64) ** 2).mean()):.6f}")

    np.save(os.path.join(out_dir, "latents.npy"), lat)
    np.save(os.path.join(out_dir, "_padded.npy"), padded)
    json.dump(
        {
            "source": ref_wav,
            "source_rate": ref_sr,
            "source_samples": int(len(audio)),
            "frames": frames,
            "samples": int(len(padded)),
            "latent_dim": int(lat.shape[2]),
        },
        open(os.path.join(out_dir, "meta.json"), "w"),
        indent=2,
    )
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
