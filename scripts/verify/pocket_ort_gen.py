"""Full ORT reference generation for Pocket-TTS.

This is a faithful port of `pocket_tts/models/tts_model.py` and
`pocket_tts/models/text_chunking.py` from kyutai-labs/pocket-tts, run against the
ONNX export in `pocket_bundle`. It is the oracle the Rust runtime is gated on.

The pieces that matter for correctness, all taken from the reference:

  * text is chunked by `split_into_best_sentences` (chunker_ref.py), not passed
    whole, and every chunk starts afresh from the voice state
  * a chunk's frame budget is `ceil((tokens/3 + 2) * frame_rate)`, not a constant
  * EOS is only honoured from frame `min_frames_before_eos` on
  * once `step >= eos_step + frames_after_eos` the loop breaks BEFORE emitting,
    so the stopping frame's latent is dropped, not decoded
  * `frames_after_eos` is `(3 if words <= 4 else 1) + offset`
  * a fresh Mimi state gets a 5 ms linear fade-in on its first decoded samples
  * the decoder is fed whatever latents are queued (batch size only bounds latency)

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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chunker_ref import Tok, split_into_best_sentences

DECODE_BATCH = 12
TOKENS_PER_SECOND_ESTIMATE = 3.0
GEN_SECONDS_PADDING = 2.0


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
    max_frames = None
    seed = 20261026
    if "--max-frames" in sys.argv:
        max_frames = int(sys.argv[sys.argv.index("--max-frames") + 1])
    if "--seed" in sys.argv:
        seed = int(sys.argv[sys.argv.index("--seed") + 1])

    meta = json.load(open(os.path.join(bundle, "bundle.json")))
    sr = int(meta["sample_rate"])
    dim = int(meta["latent_dim"])
    cond = int(meta["conditioning_dim"])
    frame_rate = float(meta["frame_rate"])
    temperature = float(meta.get("default_temperature", 0.7))
    eos_thr = float(meta.get("default_eos_threshold", -4.0))
    min_before = int(meta.get("min_frames_before_eos", 0))
    max_tokens = int(meta.get("max_token_per_chunk", 50))
    offset = int(meta.get("frames_after_eos_offset", 2))
    chunk_opts = dict(
        pad_with_spaces_for_short_inputs=meta.get("pad_with_spaces_for_short_inputs", False),
        remove_semicolons=meta.get("remove_semicolons", False),
        replace_characters=meta.get("replace_characters"),
    )

    tok = Tok(os.path.join(bundle, meta["tokenizer_file"]))
    chunks = split_into_best_sentences(tok, text, max_tokens, **chunk_opts)
    print(f"text={text!r}")
    print(f"  temperature={temperature} eos_threshold={eos_thr} min_frames_before_eos={min_before} "
          f"frames_after_eos_offset={offset} max_token_per_chunk={max_tokens}")
    for i, c in enumerate(chunks):
        print(f"  chunk {i}: {len(tok.encode(c))} tokens :: {c!r}")
    if not chunks:
        print("  no chunks")
        return

    enc = ort.InferenceSession(os.path.join(bundle, "text_conditioner_int8.onnx"),
                               providers=["CPUExecutionProvider"])
    flow = ort.InferenceSession(os.path.join(bundle, "flow_lm_main_int8.onnx"),
                                providers=["CPUExecutionProvider"])
    flowi = ort.InferenceSession(os.path.join(bundle, "flow_lm_flow_int8.onnx"),
                                 providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(os.path.join(bundle, "mimi_decoder_int8.onnx"),
                               providers=["CPUExecutionProvider"])

    flow_names = [o.name for o in flow.get_outputs()]
    dec_names = [o.name for o in dec.get_outputs()]

    voice = {}
    for e in meta["flow_lm_state_manifest"]:
        voice[e["input_name"]] = np.load(os.path.join(voice_dir, f"{e['input_name']}.npy"))
    print(f"  voice state: {len(voice)} tensors from {voice_dir}")

    rng = np.random.default_rng(seed)
    std = np.sqrt(temperature)
    fade = np.linspace(0, 1, sr // 200).astype(np.float32)

    audio_out = []
    zs_all, lat_all, cond_all, eos_all = [], [], [], []
    frames_total = 0
    # Per-chunk frame-loop facts. These are the things the Rust frame loop must
    # reproduce: the EOS frame, the break frame (which is not emitted), the frame
    # budget, and the EOS delay. A mismatch in any of them changes the audio.
    chunk_stats = []

    def flush(pending, mimi, fade_in):
        batch = np.stack(pending).reshape(1, len(pending), dim).astype(np.float32)
        dres = dec.run(None, {"latent": batch, **mimi})
        pcm = dres[0].ravel().copy()
        n = min(len(fade_in), len(pcm))
        if n:
            pcm[:n] *= fade_in[:n]
        audio_out.append(pcm)
        update_state(mimi, dres, dec_names, meta["mimi_state_manifest"])

    for ci, chunk in enumerate(chunks):
        frames_after = (3 if len(chunk.split()) <= 4 else 1) + offset
        token_count = len(tok.encode(chunk))
        if max_frames is not None:
            max_gen_len = max_frames
        else:
            max_gen_len = int(np.ceil((token_count / TOKENS_PER_SECOND_ESTIMATE
                                       + GEN_SECONDS_PADDING) * frame_rate))

        state = dict(voice)
        ids = tok.encode(chunk)
        text_emb = enc.run(None, {"token_ids": np.array([ids], dtype=np.int64)})[0]
        out = flow.run(None, {"sequence": np.zeros((1, 0, dim), dtype=np.float32),
                              "text_embeddings": text_emb.astype(np.float32), **state})
        update_state(state, out, flow_names, meta["flow_lm_state_manifest"])

        mimi = init_state(meta["mimi_state_manifest"], dec, skip=("latent",))
        pending = []
        current = np.full((1, 1, dim), np.nan, dtype=np.float32)
        eos_step = None
        stop_reason = "max_gen_len"
        n_frames = 0
        fade_in = fade.copy()

        for step in range(max_gen_len):
            out = flow.run(None, {"sequence": current,
                                  "text_embeddings": np.zeros((1, 0, cond), dtype=np.float32),
                                  **state})
            cond_v = out[0]
            eos_logit = float(out[1].ravel()[0])
            cond_all.append(cond_v.ravel().copy())
            eos_all.append(eos_logit)
            if eos_logit > eos_thr and eos_step is None and step >= min_before:
                eos_step = step
                print(f"  chunk {ci}: EOS at frame {step} (logit {eos_logit:.4f} > {eos_thr}), "
                      f"frames_after_eos={frames_after}")
            # The reference breaks BEFORE emitting: the stopping frame is dropped.
            if eos_step is not None and step >= eos_step + frames_after:
                stop_reason = f"eos (frame {step}, eos_step {eos_step})"
                break

            z = (rng.standard_normal(dim) * std).astype(np.float32)
            zs_all.append(z.copy())
            latent = flowi.run(None, {"c": cond_v, "x": z[None, :]})[0]
            lat_all.append(latent.ravel().copy())
            pending.append(latent.ravel().copy())
            current = latent.reshape(1, 1, dim)
            state = dict(state)
            update_state(state, out, flow_names, meta["flow_lm_state_manifest"])
            n_frames += 1

            if len(pending) >= DECODE_BATCH:
                flush(pending, mimi, fade_in)
                pending = []
                fade_in = np.zeros(0, dtype=np.float32)

        if pending:
            flush(pending, mimi, fade_in)

        frames_total += n_frames
        chunk_stats.append(
            {
                "chunk": chunk,
                "tokens": token_count,
                "words": len(chunk.split()),
                "frames": n_frames,
                "budget": max_gen_len,
                "frames_after_eos": frames_after,
                "eos_step": eos_step,
                "stop_reason": stop_reason,
                "eos_logits": eos_all[-max_gen_len:],
            }
        )
        print(f"  chunk {ci}: frames={n_frames} budget={max_gen_len} stop={stop_reason}")

    audio = np.concatenate(audio_out) if audio_out else np.zeros(0, dtype=np.float32)
    print(f"  total frames={frames_total} audio={len(audio)} samples "
          f"({len(audio)/sr:.3f}s) peak={np.abs(audio).max():.4f}")
    write_wav(out_wav, audio, sr)
    print(f"  wrote {out_wav}")

    d = os.path.dirname(out_wav) or "."
    np.array(zs_all, dtype=np.float32).tofile(os.path.join(d, "ort_z.f32"))
    np.save(os.path.join(d, "ort_latents.npy"), np.array(lat_all, dtype=np.float32))
    np.save(os.path.join(d, "ort_cond.npy"), np.array(cond_all, dtype=np.float32))
    np.save(os.path.join(d, "ort_eos.npy"), np.array(eos_all, dtype=np.float32))
    print(f"  wrote {d}/ort_z.f32 ({len(zs_all)} frames of z)")

    if "--stats" in sys.argv:
        stats = {
            "text": text,
            "seed": seed,
            "max_frames": max_frames,
            "temperatures": {k: meta.get(k) for k in (
                "default_temperature", "default_eos_threshold",
                "min_frames_before_eos", "frames_after_eos_offset",
                "max_token_per_chunk", "max_decode_frames")},
            "sample_rate": sr,
            "samples_per_frame": int(meta["samples_per_frame"]),
            "total_frames": frames_total,
            "total_samples": int(len(audio)),
            "peak": float(np.abs(audio).max()),
            "chunks": chunk_stats,
        }
        sp = os.path.join(d, "frame_loop.json")
        json.dump(stats, open(sp, "w"), indent=1)
        print(f"  wrote {sp} ({len(chunk_stats)} chunks)")


if __name__ == "__main__":
    main()