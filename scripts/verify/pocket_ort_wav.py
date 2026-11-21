"""Decode a latent file with ONNX Runtime and write a WAV.

The counterpart to `runtime/examples/pocket.rs` for listening tests: both sides
decode the *same* latents, so any difference you hear is the runtime, not the
generation.

Usage:
    python scripts/verify/pocket_ort_wav.py <bundle_dir> <latents.raw|.npy> <out.wav>
                                            [--shift FRAME:ELEM:DELTA]
"""

import json
import os
import sys
import wave

import numpy as np
import onnxruntime as ort

BATCH = 12


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(2)
    bundle, lat_path, out_wav = sys.argv[1:4]
    shift = None
    if "--shift" in sys.argv:
        i = sys.argv.index("--shift")
        f, e, d = sys.argv[i + 1].split(":")
        shift = (int(f), int(e), float(d))

    lat = np.fromfile(lat_path, dtype="<f4").reshape(-1, 32).astype(np.float32)
    if shift:
        lat[shift[0], shift[1]] += shift[2]
        print(f"perturbed latent[{shift[0]},{shift[1]}] by {shift[2]:g}")

    meta = json.load(open(os.path.join(bundle, "bundle.json")))
    sr = int(meta["sample_rate"])
    sess = ort.InferenceSession(
        os.path.join(bundle, "mimi_decoder_int8.onnx"), providers=["CPUExecutionProvider"]
    )
    entries = {e["input_name"]: e for e in meta["mimi_state_manifest"]}

    state = {}
    for i in sess.get_inputs():
        if i.name == "latent":
            continue
        e = entries[i.name]
        if i.type == "tensor(bool)":
            state[i.name] = np.full(e["shape"], e.get("fill") == "ones", dtype=bool)
        elif i.type == "tensor(int64)":
            state[i.name] = np.zeros(e["shape"], dtype=np.int64)
        else:
            state[i.name] = np.full(
                e["shape"], np.nan if e.get("fill") == "nan" else 0.0, dtype=np.float32
            )

    parts = []
    for s in range(0, len(lat), BATCH):
        feeds = dict(state)
        feeds["latent"] = lat[None, s : s + BATCH, :]
        res = sess.run(None, feeds)
        parts.append(res[0])
        for j in range(len(state)):
            state[f"state_{j}"] = res[1 + j]
    audio = np.concatenate(parts, axis=-1).ravel()
    print(f"ORT decoded {len(lat)} frames -> {len(audio)} samples ({len(audio)/sr:.3f} s)")

    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767.0).round().astype("<i2")
    with wave.open(out_wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    print(f"wrote {out_wav}")


if __name__ == "__main__":
    main()