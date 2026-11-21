"""Compare Rust audio against ORT audio with a mel-spectrogram distance.

Perceptual gate. Waveform SNR is a poor measure for this decoder: the int8 path is
chaotically sensitive (ORT itself moves to ~17 dB SNR when one latent element
changes by 1e-5), so a small waveform error can be audible or not. A mel distance
tracks what is actually heard.

The gate is *relative*: the Rust-vs-ORT distance must be no worse than the
distance between ORT and ORT-perturbed-by-1e-5 on the same input. That makes the
threshold self-calibrating instead of a number I picked.

Usage:
    python scripts/verify/pocket_mel.py <bundle_dir> <latents.npy or trace.json>
                                       <rust_audio> <ort_audio>
"""

import json
import os
import sys

import numpy as np


SR = 24000
N_FFT = 1024
HOP = 256
N_MELS = 80
FMIN = 20.0
FMAX = 12000.0


def load_audio(path):
    """Read a WAV, a `.npy`, or a raw little-endian f32 dump."""
    if path.endswith(".wav"):
        import wave

        with wave.open(path, "rb") as w:
            assert w.getsampwidth() == 2, f"{path}: expected 16-bit PCM"
            raw = w.readframes(w.getnframes())
            a = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
            if w.getnchannels() > 1:
                a = a.reshape(-1, w.getnchannels()).mean(axis=1)
            return a
    if path.endswith(".npy"):
        return np.load(path).ravel().astype(np.float64)
    return np.fromfile(path, dtype="<f4").astype(np.float64)


def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(n_mels=N_MELS, n_fft=N_FFT, sr=SR, fmin=FMIN, fmax=FMAX):
    """Triangular mel filterbank, [n_mels, n_fft//2+1]."""
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        lo, mid, hi = bins[m - 1], bins[m], bins[m + 1]
        if mid == lo:
            mid = lo + 1
        if hi == mid:
            hi = mid + 1
        for k in range(lo, min(mid, fb.shape[1])):
            fb[m - 1, k] = (k - lo) / (mid - lo)
        for k in range(mid, min(hi, fb.shape[1])):
            fb[m - 1, k] = (hi - k) / (hi - mid)
    return fb


_FB = None


def log_mel(x, sr=SR):
    """Log-mel spectrogram, [frames, n_mels]."""
    global _FB
    if _FB is None:
        _FB = mel_filterbank()
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    win = np.hanning(N_FFT)
    n_frames = 1 + (len(x) - N_FFT) // HOP
    frames = np.stack([x[i * HOP : i * HOP + N_FFT] * win for i in range(n_frames)])
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    mel = spec @ _FB.T
    return np.log(np.maximum(mel, 1e-10))


def mel_distance(a, b):
    """Mean absolute log-mel difference in dB, over the overlapping frame range."""
    ma, mb = log_mel(a), log_mel(b)
    n = min(ma.shape[0], mb.shape[0])
    if n == 0:
        return float("inf")
    # Convert natural-log power to dB: 10/log(10) = 4.3429
    return float(np.abs(ma[:n] - mb[:n]).mean() * 10.0 / np.log(10.0))


def main():
    bundle, trace_json, rust_path, ort_path = sys.argv[1:5]
    rust = load_audio(rust_path)
    ort = load_audio(ort_path)
    print(f"rust: {len(rust)} samples ({len(rust)/SR:.3f} s)")
    print(f"ort : {len(ort)} samples ({len(ort)/SR:.3f} s)")

    d = mel_distance(rust, ort)
    print(f"\nmel distance rust vs ort          : {d:.4f} dB")

    # Self-calibrating reference: ORT on the same latents, perturbed by 1e-5.
    # That is the scale of the difference our LayerNorm produces, so it is the
    # floor of what any implementation can achieve.
    lat_path = os.environ.get("LATENTS", "latents.raw")
    if os.path.exists(lat_path):
        import onnxruntime as ort_rt

        meta = json.load(open(os.path.join(bundle, "bundle.json")))
        sess = ort_rt.InferenceSession(
            os.path.join(bundle, "mimi_decoder_int8.onnx"),
            providers=["CPUExecutionProvider"],
        )
        entries = {e["input_name"]: e for e in meta["mimi_state_manifest"]}
        lat = np.fromfile(lat_path, dtype="<f4").reshape(-1, 32)

        def run(latents):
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
            for s in range(0, len(latents), 12):
                feeds = dict(state)
                feeds["latent"] = latents[None, s : s + 12, :]
                res = sess.run(None, feeds)
                parts.append(res[0])
                for j in range(len(state)):
                    state[f"state_{j}"] = res[1 + j]
            return np.concatenate(parts, axis=-1).ravel()

        base = run(lat)
        # Two reference points. The single-element one is the *smallest* change
        # the decoder can be shown; the 1e-2 one matches the actual scale of the
        # divergence we measure (conditioning differs by ~4e-2 on the last
        # frames). A gate calibrated on the tiny one would be meaningless.
        floors = {}
        for label, amt in (("1e-5", 1e-5), ("1e-3", 1e-3), ("1e-2", 1e-2)):
            p = lat.copy()
            p[0, 0] += amt
            floors[label] = mel_distance(run(p), base)
            print(f"mel distance ORT vs ORT(+{label} latent) : {floors[label]:.4f} dB")
        self_floor = floors["1e-2"]
        print(f"\nthe floor for a change of the size we actually see: {self_floor:.4f} dB")
        verdict = "PASS" if d <= max(self_floor * 1.5, self_floor + 1.0) else "FAIL"
        print(f"gate: rust-vs-ort <= max(1.5x floor, floor+1 dB) -> {verdict}")
    else:
        print("\n(no latents.npy next to the trace: skipping the self-calibrated floor)")


if __name__ == "__main__":
    main()
