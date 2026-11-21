"""Dump per-node golden tensors for the Pocket TTS (ken107) 5-graph bundle.

Runs each graph through ONNX Runtime once on deterministic inputs and writes:

    pocket_golden/<case>/t<NNNN>.npy     one file per tensor, indexed
    pocket_golden/<case>/manifest.json   node order, ops, tensor names/dtypes/shapes
    pocket_golden/voice/<name>.npy       the voice state (flow_lm_main prime outputs)
    pocket_golden/case.json              how the cases chain together

Cases, in pipeline order:

    enc      text_conditioner   token_ids -> embeddings
    voice    mimi_encoder       reference audio -> latents      (step C only)
    prime    flow_lm_main       empty sequence + voice text_embeddings -> 16 voice states
    step     flow_lm_main       one latent frame + prime states  -> conditioning, eos_logit
    flow     flow_lm_flow       c, x -> latent
    decode   mimi_decoder       latent frames + fresh states -> audio

The KV caches are filled exactly as `bundle.json` prescribes (`nan` for
flow_lm_main's attention caches, `ones` for the decoder's `first` flags), so the
golden matches what the reference JS runtime feeds.

The Rust differential test (runtime/tests/pocket_diff.rs) consumes only these
files: no Python or onnxruntime at test time.

Usage:
    python scripts/verify/dump_pocket_golden.py <bundle_dir> [out_dir]
"""

import json
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort

BUNDLE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.environ.get("TEMP", "/tmp"), "nircode", "scratch", "pocket-tts"
)
OUT = sys.argv[2] if len(sys.argv) > 2 else "pocket_golden"

# Deterministic seeds. The graphs contain no RNG, so a fixed input is a fixed output.
SEED = 20261026
LATENT_DIM = 32
COND_DIM = 112
SAMPLES_PER_FRAME = 1920
TEXT = "Hello, this is a test."
# Reference clip length for the voice encode: 40 frames = 3.2 s, long enough to
# exercise every stride in the encoder.
VOICE_FRAMES = 40
# Frames the decoder is asked to synthesise in one call.
DECODE_FRAMES = 12


def rng(seed=SEED):
    return np.random.default_rng(seed)


def fill_state(entry):
    """Build a state tensor exactly as bundle.json prescribes."""
    dt = {"float32": np.float32, "int64": np.int64, "bool": np.bool_}[entry["dtype"]]
    shape = entry["shape"]
    n = int(np.prod(shape)) if shape else 1
    kind = entry.get("fill", "zeros")
    if kind == "nan":
        data = np.full(n, np.nan, dtype=dt)
    elif kind == "ones":
        data = np.ones(n, dtype=dt)
    elif kind == "empty":
        data = np.zeros(0, dtype=dt)
    else:
        data = np.zeros(n, dtype=dt)
    return np.array(data, dtype=dt).reshape(shape)


def add_all_outputs(model):
    """Expose every node output as a graph output so ORT materialises it."""
    g = model.graph
    init_names = {i.name for i in g.initializer}
    existing = {o.name for o in g.output}
    for n in g.node:
        for o in n.output:
            if o and o not in existing and o not in init_names:
                existing.add(o)
                vi = onnx.helper.ValueInfoProto()
                vi.name = o
                g.output.append(vi)
    return model


def dump_case(case, graph_path, feeds, out_root):
    """Run one graph on one fixed input, dumping every tensor."""
    d = os.path.join(out_root, case)
    os.makedirs(d, exist_ok=True)

    model = add_all_outputs(onnx.load(graph_path))
    probe = os.path.join(d, "_probe.onnx")
    onnx.save(model, probe)
    sess = ort.InferenceSession(probe, providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    results = sess.run(out_names, feeds)

    tensors = {}
    for i, (name, arr) in enumerate(zip(out_names, results)):
        fn = f"t{i:04d}.npy"
        np.save(os.path.join(d, fn), arr)
        tensors[name] = {
            "file": fn,
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
        }

    nodes = [
        {
            "index": i,
            "op": n.op_type,
            "name": n.name,
            "inputs": list(n.input),
            "outputs": list(n.output),
        }
        for i, n in enumerate(model.graph.node)
    ]
    manifest = {
        "case": case,
        "model": os.path.basename(graph_path),
        "graph_inputs": [i.name for i in model.graph.input],
        "graph_outputs": [o.name for o in model.graph.output],
        "nodes": nodes,
        "tensors": tensors,
    }
    # Also save the feeds, so the Rust side can rebuild the exact input without
    # duplicating the seeding logic.
    fd = os.path.join(d, "feeds")
    os.makedirs(fd, exist_ok=True)
    feed_meta = {}
    for name, arr in feeds.items():
        fn = f"{name}.npy"
        np.save(os.path.join(fd, fn), arr)
        feed_meta[name] = {"file": fn, "dtype": str(arr.dtype), "shape": list(arr.shape)}
    manifest["feeds"] = feed_meta
    with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    os.remove(probe)
    print(f"  {case:<8} {os.path.basename(graph_path):<26} nodes={len(nodes):>5} "
          f"tensors={len(tensors):>5} -> {d}")
    return {name: arr for name, arr in zip(out_names, results)}


def main():
    os.makedirs(OUT, exist_ok=True)
    meta = json.load(open(os.path.join(BUNDLE, "bundle.json"), encoding="utf-8"))
    flow_manifest = meta["flow_lm_state_manifest"]
    mimi_manifest = meta["mimi_state_manifest"]
    g = lambda name: os.path.join(BUNDLE, f"{name}.onnx")

    print(f"bundle {BUNDLE}")
    print(f"  sample_rate={meta['sample_rate']} frame_rate={meta['frame_rate']} "
          f"latent_dim={meta['latent_dim']} cond_dim={meta['conditioning_dim']}")

    # --- 1. text_conditioner -------------------------------------------------
    token_ids = np.array([[5, 40, 21, 33, 8, 12, 3]], dtype=np.int64)
    r = dump_case("enc", g("text_conditioner_int8"), {"token_ids": token_ids}, OUT)
    text_embeddings = r["embeddings"]

    # --- 2. mimi_encoder (voice reference audio) -----------------------------
    # The encoder golden is large (~650 MB of intermediates) and is only needed
    # for step C, so it is opt-in. The prime case below uses synthetic latents of
    # the same shape either way.
    if os.environ.get("ENCODER") == "1":
        audio = (rng().standard_normal(VOICE_FRAMES * SAMPLES_PER_FRAME) * 0.05).astype(np.float32)
        r_enc = dump_case(
            "mimi_enc", g("mimi_encoder_int8"), {"audio": audio.reshape(1, 1, -1)}, OUT
        )
        latents = r_enc["latents"]
    else:
        latents = (rng(SEED + 7).standard_normal((1, VOICE_FRAMES, COND_DIM)) * 0.3).astype(
            np.float32
        )

    # --- 3. flow_lm_main, priming (voice state) ------------------------------
    bos = np.load(os.path.join(BUNDLE, meta["bos_before_voice_file"]))
    voice_emb = np.concatenate([bos.astype(np.float32), latents.astype(np.float32)], axis=1)
    prime_feeds = {
        "sequence": np.zeros((1, 0, LATENT_DIM), dtype=np.float32),
        "text_embeddings": voice_emb,
    }
    for e in flow_manifest:
        prime_feeds[e["input_name"]] = fill_state(e)
    r_prime = dump_case("prime", g("flow_lm_main_int8"), prime_feeds, OUT)

    # The voice state: the 16 outputs of the priming call.
    vd = os.path.join(OUT, "voice")
    os.makedirs(vd, exist_ok=True)
    voice = {}
    for e in flow_manifest:
        arr = r_prime[e["output_name"]]
        fn = f"{e['input_name']}.npy"
        np.save(os.path.join(vd, fn), arr)
        voice[e["input_name"]] = fn
    with open(os.path.join(vd, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"entries": flow_manifest, "files": voice}, f)
    nbytes = sum(r_prime[e["output_name"]].nbytes for e in flow_manifest)
    print(f"  voice    {len(flow_manifest)} state tensors, {nbytes:,} bytes")

    # --- 4. flow_lm_main, one autoregressive step ----------------------------
    step_feeds = {
        "sequence": rng(SEED + 1).standard_normal((1, 1, LATENT_DIM)).astype(np.float32),
        "text_embeddings": np.zeros((1, 0, COND_DIM), dtype=np.float32),
    }
    for e in flow_manifest:
        step_feeds[e["input_name"]] = r_prime[e["output_name"]]
    r_step = dump_case("step", g("flow_lm_main_int8"), step_feeds, OUT)

    # --- 5. flow_lm_flow -----------------------------------------------------
    flow_feeds = {
        "c": r_step["conditioning"],
        "x": rng(SEED + 2).standard_normal((1, LATENT_DIM)).astype(np.float32),
    }
    r_flow = dump_case("flow", g("flow_lm_flow_int8"), flow_feeds, OUT)

    # --- 6. mimi_decoder -----------------------------------------------------
    dec_feeds = {
        "latent": np.tile(
            r_flow["latent"].reshape(1, 1, LATENT_DIM), (1, DECODE_FRAMES, 1)
        ).astype(np.float32)
    }
    for e in mimi_manifest:
        dec_feeds[e["input_name"]] = fill_state(e)
    r_dec = dump_case("decode", g("mimi_decoder_int8"), dec_feeds, OUT)

    audio_out = r_dec["audio"]
    print(f"  decoder produced {audio_out.shape[-1]:,} samples "
          f"({audio_out.shape[-1] / meta['sample_rate']:.3f} s @ {meta['sample_rate']} Hz)")
    print(f"  audio finite: {np.isfinite(audio_out).all()}  "
          f"peak {np.abs(audio_out).max():.4f}")

    # Record how the cases chain, so the Rust side can rebuild the same flow.
    chain = {
        "bundle": os.path.abspath(BUNDLE),
        "seed": SEED,
        "text": TEXT,
        "token_ids": token_ids.tolist(),
        "voice_frames": VOICE_FRAMES,
        "decode_frames": DECODE_FRAMES,
        "cases": ["enc", "voice", "prime", "step", "flow", "decode"],
        "flow_lm_state_manifest": flow_manifest,
        "mimi_state_manifest": mimi_manifest,
        "sample_rate": meta["sample_rate"],
        "samples_per_frame": meta["samples_per_frame"],
        "latent_dim": LATENT_DIM,
        "conditioning_dim": COND_DIM,
    }
    with open(os.path.join(OUT, "case.json"), "w", encoding="utf-8") as f:
        json.dump(chain, f, indent=1)
    print(f"\nwrote {OUT}/case.json")


if __name__ == "__main__":
    main()
