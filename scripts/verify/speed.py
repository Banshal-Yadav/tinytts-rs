"""Playback-rate correction: `<speed> 1.0` slows audio down, `> 1.0` speeds it up.

The bundle has no speed input. `paradee` has one (`speed [1]`); Pocket-TTS's
`bundle.json` exposes sample_rate, frame_rate, temperature, eos_threshold and
the chunk sizes, and none of them scale duration. So slowing playback means
resampling the finished waveform, which scales pitch and duration together.

Sinc interpolation with a Kaiser window, Hann-windowed sum for the fraction.
Kept in the verify scripts rather than the runtime because it is a
post-processor, not part of inference: the runtime has no business knowing
about playback rate.

Usage:
    python scripts/verify/speed.py <in.wav> <out.wav> [--speed 0.8]

The output keeps the input's declared sample rate. At 0.8 the clip is 1/0.8 =
1.25x longer and 0.8x the pitch.
"""
import argparse
import sys

import numpy as np
import soundfile as sf


def resample_sinc(x, speed, taps=32, rolloff=0.95):
    """Read one output sample every `speed` input samples."""
    n_out = int(np.floor(len(x) / speed))
    pos = np.arange(n_out) * speed
    base = np.floor(pos).astype(np.int64)
    frac = pos - base

    # Kaiser-windowed sinc per fractional offset. taps on each side.
    idx = np.arange(-taps, taps + 1)
    acc = np.zeros(n_out, dtype=np.float64)
    norm = np.zeros(n_out, dtype=np.float64)
    for t in idx:
        k = np.sinc(rolloff * (t - frac)) * rolloff
        # Kaiser beta 8.6 ~= -90 dB stopband.
        w = np.i0(8.6 * np.sqrt(np.clip(1 - ((t - frac) / taps) ** 2, 0, 1))) / np.i0(8.6)
        c = k * w
        j = np.clip(base + t, 0, len(x) - 1)
        acc += x[j] * c
        norm += c
    return (acc / np.maximum(norm, 1e-12)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()
    if a.speed <= 0:
        sys.exit("speed must be positive")

    x, sr = sf.read(a.inp, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if abs(a.speed - 1.0) < 1e-9:
        sf.write(a.out, x, sr)
        print(f"speed 1.0: copied {len(x) / sr:.3f}s")
        return
    y = resample_sinc(x.astype(np.float64), a.speed)
    peak = float(np.abs(y).max())
    if peak > 0.99:
        y = y * (0.99 / peak)
    sf.write(a.out, y, sr)
    print(
        f"speed {a.speed}: {len(x) / sr:.3f}s -> {len(y) / sr:.3f}s "
        f"({len(x) / len(y):.3f}x duration), peak {peak:.3f}"
    )


if __name__ == "__main__":
    main()