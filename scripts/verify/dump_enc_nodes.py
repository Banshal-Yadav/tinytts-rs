"""Per-node signature dump for `mimi_encoder`, to localize a divergence.

A full per-node dump for this graph is ~3 GB: the encoder transformer runs over
2000 positions (125 frames x 16 stride-16 positions) with 8 heads, so each
attention tensor is 1x8x2000x2000 = 128 MB and there are ~20 of them. Dumping
those to disk to answer "which node is wrong" is wasteful.

Instead this writes, for every node output, a compact signature:

    shape, dtype, n, rms, mean, min, max, nan_count, and a fixed 16-sample probe
    at evenly spaced positions

`runtime/tests/enc_gate.rs::per_node_signatures` walks the same graph in our
runtime and compares the signatures in topological order. The first node whose
rms or probe disagrees is the culprit; everything after it is downstream.

Usage:
    python scripts/verify/dump_enc_nodes.py <bundle_dir> <out_dir>
"""

import json
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PROBE = 16


def add_all_outputs(model):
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


def signature(arr):
    a = arr
    flat = a.ravel()
    is_float = a.dtype.kind == "f"
    nan = int(np.isnan(flat).sum()) if is_float else 0
    if is_float:
        m = ~np.isnan(flat)
        v = flat[m].astype(np.float64)
    else:
        v = flat.astype(np.float64)
    if v.size == 0:
        return {"shape": list(a.shape), "dtype": str(a.dtype), "n": 0}
    idx = np.linspace(0, v.size - 1, PROBE).astype(np.int64)
    sig = {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "n": int(v.size),
        "nan": nan,
        "rms": float(np.sqrt((v * v).mean())),
        "mean": float(v.mean()),
        "min": float(v.min()),
        "max": float(v.max()),
        "probe": [float(x) for x in v[idx]],
    }
    # The attention mask is -inf off the diagonal, and JSON has no -inf. The
    # mask is exact (0.0 / -inf) and carries no information, so it is dropped
    # from the signature: the Rust side compares it by shape and -inf count.
    if not np.isfinite(sig["rms"]):
        sig["rms"] = None
        sig["mean"] = None
        sig["min"] = None
        sig["probe"] = [None if not np.isfinite(x) else x for x in sig["probe"]]
    return sig


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(2)
    bundle, out_dir = sys.argv[1:3]
    ref = sys.argv[3] if len(sys.argv) > 3 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "pocket_golden",
        "encoder", "_padded.npy"
    )
    os.makedirs(out_dir, exist_ok=True)

    padded = np.load(ref).astype(np.float32)
    model = add_all_outputs(onnx.load(os.path.join(bundle, "mimi_encoder_int8.onnx")))
    probe_path = os.path.join(out_dir, "_probe.onnx")
    onnx.save(model, probe_path)
    sess = ort.InferenceSession(probe_path, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    results = sess.run(names, {"audio": padded[None, None, :]})
    os.remove(probe_path)

    sig = {name: signature(arr) for name, arr in zip(names, results)}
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
    with open(os.path.join(out_dir, "signatures.json"), "w", encoding="utf-8") as f:
        json.dump({"nodes": nodes, "tensors": sig}, f)
    print(f"{len(nodes)} nodes, {len(sig)} tensors -> {out_dir}/signatures.json")


if __name__ == "__main__":
    main()
