"""Encode one reference clip with the ONNX Runtime encoder, for an A/B against ours.

Reuses the same pre-encoder steps the Rust side performs (mono, windowed-sinc
resample to the model rate, 30 s cap, pad to a whole frame) so the two encoders
see identical input bytes, then writes the latents as .npy.

Usage: python scripts/verify/enc_ref_ort.py <bundle_dir> <ref.wav> <out.npy>
"""
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, __file__.rsplit("\\", 1)[0] if "\\" in __file__ else ".")
from pocket_voice import MAX_CLIP_SECONDS, read_wav_mono, resample_sinc  # noqa: E402


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    bundle, ref, out = sys.argv[1:4]

    import json
    meta = json.load(open(f"{bundle}/bundle.json", encoding="utf-8"))
    meta_sr = int(meta["sample_rate"])
    spf = int(meta["samples_per_frame"])
    audio, sr = read_wav_mono(ref)
    audio = resample_sinc(audio, sr, meta_sr)
    cap = int(MAX_CLIP_SECONDS * meta_sr)
    if audio.size > cap:
        audio = audio[:cap]

    # Pad to a whole frame, exactly as Bundle::encode_voice does.
    frames = -(-audio.size // spf)
    padded = np.zeros(frames * spf, dtype=np.float32)
    padded[: audio.size] = audio[: padded.size]

    sess = ort.InferenceSession(
        f"{bundle}/mimi_encoder_int8.onnx", providers=["CPUExecutionProvider"]
    )
    lat = sess.run(None, {"audio": padded.reshape(1, 1, -1)})[0]
    np.save(out, lat)
    print(f"{ref} -> {out}: latents {lat.shape}  padded {padded.size} samples ({frames} frames)")


main()