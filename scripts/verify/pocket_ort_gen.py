"""Full ORT reference generation: does EOS fire, and produce the reference WAV.

Implements exactly the loop in `web/src/pocket.ts` so there is an authoritative
answer per question (EOS timing, frame count, audio) rather than an inference.

Steps: tokenize -> text_conditioner -> prime flow_lm_main with the real voice
state -> per-frame flow_lm_main + flow -> batched mimi_decoder -> WAV.

Usage:
    python scripts/verify/pocket_ort_gen.py <bundle_dir> <voice_dir> <text> <out.wav>
                                            [--max-frames N] [--seed N]
"""

import json
import os
import sys
import wave

import numpy as np
import onnxruntime as ort

DECODE_BATCH = 12


# --- tokenizer -------------------------------------------------------------
SPACE = "\u2581"
UNK_PENALTY = 10.0


def parse_sentencepiece(path):
    """Minimal ModelProto reader: return [(piece_str, score)] in id order."""
    b = open(path, "rb").read()

    def varint(p):
        r = 0
        s = 0
        while True:
            c = b[p]
            p += 1
            r |= (c & 0x7F) << s
            s += 7
            if not c & 0x80:
                return r, p

    pieces = []
    p = 0
    while p < len(b):
        tag, p = varint(p)
        field, wire = tag >> 3, tag & 7
        if wire == 2:
            ln, p = varint(p)
            end = p + ln
            if field == 1:  # SentencePiece
                text, score = "", 0.0
                j = p
                while j < end:
                    pt, j = varint(j)
                    pf, pw = pt >> 3, pt & 7
                    if pw == 2:
                        pl, j = varint(j)
                        if pf == 1:
                            text = b[j : j + pl].decode("utf-8", "replace")
                        j += pl
                    elif pw == 5:
                        if pf == 2:
                            score = float(np.frombuffer(b[j : j + 4], dtype="<f4")[0])
                        j += 4
                    elif pw == 1:
                        j += 8
                    elif pw == 0:
                        _, j = varint(j)
                pieces.append((text, score))
            p = end
        elif wire == 0:
            _, p = varint(p)
        elif wire == 5:
            p += 4
        elif wire == 1:
            p += 8
    return pieces


class Tok:
    def __init__(self, path):
        self.pieces = parse_sentencepiece(path)
        self.id = {t: i for i, (t, _) in enumerate(self.pieces)}
        self.score = [s for _, s in self.pieces]
        self.byte_id = {}
        for i, (t, _) in enumerate(self.pieces):
            if len(t) == 6 and t.startswith("<0x") and t.endswith(">"):
                self.byte_id[int(t[3:5], 16)] = i
        self.min_score = min(self.score)
        self.max_chars = max(len(t) for t, _ in self.pieces)

    def encode(self, text):
        chars = list(SPACE + text.replace(" ", SPACE))
        n = len(chars)
        best = [-1e18] * (n + 1)
        back = [(-1, 0)] * (n + 1)
        best[0] = 0.0
        for i in range(n):
            if best[i] <= -1e17:
                continue
            acc = ""
            for ln in range(1, min(self.max_chars, n - i) + 1):
                acc += chars[i + ln - 1]
                pid = self.id.get(acc)
                if pid is None:
                    continue
                s = best[i] + self.score[pid]
                if s > best[i + ln]:
                    best[i + ln] = s
                    back[i + ln] = (pid, i)
            s = best[i] + self.min_score - UNK_PENALTY
            if s > best[i + 1]:
                best[i + 1] = s
                back[i + 1] = (-1, i)
        segs = []
        p = n
        while p > 0:
            pid, st = back[p]
            segs.append((pid, st, p))
            p = st
        segs.reverse()
        ids = []
        for pid, st, en in segs:
            if pid >= 0:
                ids.append(pid)
            else:
                for byte in "".join(chars[st:en]).encode("utf-8"):
                    ids.append(self.byte_id[byte])
        return ids


# --- state -----------------------------------------------------------------
def init_state(entries, sess, skip=()):
    state = {}
    for i in sess.get_inputs():
        if i.name in skip:
            continue
        e = next(x for x in entries if x["input_name"] == i.name)
        shape = e["shape"]
        if e["dtype"] == "int64":
            state[i.name] = np.zeros(shape, dtype=np.int64)
        elif e["dtype"] == "bool":
            state[i.name] = np.full(shape, e.get("fill") == "ones", dtype=bool)
        else:
            fill = np.nan if e.get("fill") == "nan" else (1.0 if e.get("fill") == "ones" else 0.0)
            state[i.name] = np.full(shape, fill, dtype=np.float32)
    return state


def update_state(state, out, names, entries):
    for e in entries:
        state[e["input_name"]] = out[names.index(e["output_name"])]


def write_wav(path, audio, sr):
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767.0).round().astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def main():
    if len(sys.argv) < 5:
        print(__doc__)
        sys.exit(2)
    bundle, voice_dir, text, out_wav = sys.argv[1:5]
    max_frames = 500
    seed = 20261026
    if "--max-frames" in sys.argv:
        max_frames = int(sys.argv[sys.argv.index("--max-frames") + 1])
    if "--seed" in sys.argv:
        seed = int(sys.argv[sys.argv.index("--seed") + 1])

    meta = json.load(open(os.path.join(bundle, "bundle.json")))
    sr = int(meta["sample_rate"])
    dim = int(meta["latent_dim"])
    cond = int(meta["conditioning_dim"])
    temperature = float(meta.get("default_temperature", 0.7))
    eos_thr = float(meta.get("default_eos_threshold", -4.0))
    min_before = int(meta.get("min_frames_before_eos", 0))
    words = len([w for w in text.split(" ") if w])
    frames_after = meta.get("model_recommended_frames_after_eos")
    if frames_after is None:
        frames_after = (3 if words <= 4 else 1) + int(meta.get("frames_after_eos_offset", 0))
    frames_after = int(frames_after)
    print(f"text={text!r}\n  temperature={temperature} eos_threshold={eos_thr} "
          f"min_frames_before_eos={min_before} frames_after_eos={frames_after} "
          f"max_frames={max_frames}")

    tok = Tok(os.path.join(bundle, meta["tokenizer_file"]))
    ids = tok.encode(text)
    print(f"  token ids ({len(ids)}): {ids}")

    enc = ort.InferenceSession(os.path.join(bundle, "text_conditioner_int8.onnx"),
                               providers=["CPUExecutionProvider"])
    flow = ort.InferenceSession(os.path.join(bundle, "flow_lm_main_int8.onnx"),
                                providers=["CPUExecutionProvider"])
    flowi = ort.InferenceSession(os.path.join(bundle, "flow_lm_flow_int8.onnx"),
                                 providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(os.path.join(bundle, "mimi_decoder_int8.onnx"),
                               providers=["CPUExecutionProvider"])

    text_emb = enc.run(None, {"token_ids": np.array([ids], dtype=np.int64)})[0]
    print(f"  text_embeddings {text_emb.shape}")

    flow_names = [o.name for o in flow.get_outputs()]
    dec_names = [o.name for o in dec.get_outputs()]

    # Voice state, loaded from the real-clip priming dump.
    voice = {}
    for e in meta["flow_lm_state_manifest"]:
        p = os.path.join(voice_dir, f"{e['input_name']}.npy")
        voice[e["input_name"]] = np.load(p)
    print(f"  voice state: {len(voice)} tensors from {voice_dir}")

    # Condition on the text: empty sequence so only the text embeddings land.
    state = dict(voice)
    out = flow.run(None, {"sequence": np.zeros((1, 0, dim), dtype=np.float32),
                          "text_embeddings": text_emb.astype(np.float32), **state})
    update_state(state, out, flow_names, meta["flow_lm_state_manifest"])

    rng = np.random.default_rng(seed)
    std = np.sqrt(temperature)
    mimi = init_state(meta["mimi_state_manifest"], dec, skip=("latent",))
    latents = []
    zs = []
    conds = []
    eoss = []
    audio = []
    pending = []
    current = np.full((1, 1, dim), np.nan, dtype=np.float32)
    eos_step = None
    stop_reason = "max_frames"

    for step in range(max_frames):
        out = flow.run(None, {"sequence": current,
                              "text_embeddings": np.zeros((1, 0, cond), dtype=np.float32),
                              **state})
        cond_v = out[0]
        eos_logit = float(out[1].ravel()[0])
        conds.append(cond_v.ravel().copy())
        eoss.append(eos_logit)
        if eos_logit > eos_thr and eos_step is None and step >= min_before:
            eos_step = step
            print(f"  EOS fired at frame {step} (logit {eos_logit:.4f} > {eos_thr})")
        should_stop = eos_step is not None and step >= eos_step + frames_after

        z = (rng.standard_normal(dim) * std).astype(np.float32)
        zs.append(z.copy())
        latent = flowi.run(None, {"c": cond_v, "x": z[None, :]})[0]
        latents.append(latent.ravel().copy())
        pending.append(latent.ravel().copy())
        current = latent.reshape(1, 1, dim)
        state = dict(state)
        update_state(state, out, flow_names, meta["flow_lm_state_manifest"])

        if len(pending) >= DECODE_BATCH or (should_stop and pending):
            batch = np.stack(pending).reshape(1, len(pending), dim).astype(np.float32)
            dres = dec.run(None, {"latent": batch, **mimi})
            audio.append(dres[0].ravel())
            pending = []
            update_state(mimi, dres, dec_names, meta["mimi_state_manifest"])

        if should_stop:
            stop_reason = f"eos (frame {step}, eos_step {eos_step})"
            break

    audio = np.concatenate(audio) if audio else np.zeros(0, dtype=np.float32)
    print(f"  frames={len(latents)} stop={stop_reason}")
    print(f"  audio={len(audio)} samples ({len(audio)/sr:.3f}s) peak={np.abs(audio).max():.4f}")
    write_wav(out_wav, audio, sr)
    print(f"  wrote {out_wav}")
    np.save(os.path.join(os.path.dirname(out_wav) or ".", "ort_latents.npy"),
            np.array(latents, dtype=np.float32))
    # The exact z sequence, so the Rust runtime can draw the same noise and the
    # two runs differ only by arithmetic.
    zp = os.path.join(os.path.dirname(out_wav) or ".", "ort_z.f32")
    np.array(zs, dtype=np.float32).tofile(zp)
    print(f"  wrote {zp} ({len(zs)} frames of z)")
    np.save(os.path.join(os.path.dirname(out_wav) or ".", "ort_cond.npy"),
            np.array(conds, dtype=np.float32))
    np.save(os.path.join(os.path.dirname(out_wav) or ".", "ort_eos.npy"),
            np.array(eoss, dtype=np.float32))


if __name__ == "__main__":
    main()