"""Check that a synthesized WAV is speech-like, and compare two clips.

Guards against the failure mode where the pipeline emits technically valid audio
that is silence, noise, a buzz, or the wrong duration. Reports energy over time
(does it start and stop like an utterance), zero-crossing rate (voiced vs noise),
and the spectral centroid (rough timbre), then correlates two clips on a
frame-energy envelope.

Usage: python scripts/verify/check_audio.py <a.wav> [b.wav]
"""
import sys

import numpy as np
import soundfile as sf


def load(p):
    a, r = sf.read(p, dtype="float32", always_2d=True)
    return a.mean(axis=1), r


def analyse(p):
    x, sr = load(p)
    if x.size == 0:
        return p, None
    peak = float(np.abs(x).max())
    rms = float(np.sqrt((x**2).mean()))
    # Frame energy: 20 ms hops, tells us whether the utterance has a start/stop
    # structure rather than being one continuous blob.
    hop = int(0.02 * sr)
    nf = x.size // hop
    if nf == 0:
        return p, None
    e = np.array([np.sqrt((x[i * hop : (i + 1) * hop] ** 2).mean()) for i in range(nf)])
    thr = e.max() * 0.1
    active = e > thr
    # Longest run of active frames = the speech body; leading/trailing = silence.
    first = int(np.argmax(active)) if active.any() else 0
    last = int(len(active) - np.argmax(active[::-1])) if active.any() else 0
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x).astype(np.int8)))))
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    freqs = np.fft.rfftfreq(x.size, 1 / sr)
    centroid = float((spec * freqs).sum() / spec.sum()) if spec.sum() > 0 else 0.0
    return p, dict(
        dur=x.size / sr,
        peak=peak,
        rms=rms,
        active_frac=float(active.mean()),
        onset=first * 0.02,
        offset=last * 0.02,
        zcr=zcr,
        centroid=centroid,
        env=e,
    )


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    res = [analyse(p) for p in sys.argv[1:]]
    for p, d in res:
        if d is None:
            print(f"{p}: EMPTY")
            continue
        print(
            f"{p}\n  {d['dur']:.2f}s  peak {d['peak']:.3f}  rms {d['rms']:.4f}  "
            f"active {d['active_frac']*100:.0f}%  speech {d['onset']:.2f}-{d['offset']:.2f}s  "
            f"zcr {d['zcr']:.4f}  centroid {d['centroid']:.0f} Hz"
        )
        # Sanity verdicts: an all-silent or pure-noise clip trips these.
        if d["rms"] < 1e-4:
            print("  WARN: near-silent")
        if d["active_frac"] < 0.15:
            print("  WARN: little sustained energy (gaps or dropout)")
        if d["centroid"] > 6000:
            print("  WARN: centroid very high, sounds like noise not voice")

    if len(res) == 2 and all(d is not None for _, d in res):
        a, b = res[0][1]["env"], res[1][1]["env"]
        n = min(a.size, b.size)
        if n > 4:
            am, bm = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
            den = np.sqrt((am**2).sum() * (bm**2).sum())
            r = float((am * bm).sum() / den) if den > 0 else 0.0
            print(f"\nenvelope correlation over {n} frames: {r:.4f}")
            print("  (>0.8 same utterance and pacing, <0.3 different content/timing)")


main()