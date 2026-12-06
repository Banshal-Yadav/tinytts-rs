"""Playback-rate correction: `<speed> 1.0` slows audio down, `> 1.0` speeds it up.

The bundle has no speed input. `paradee` has one (`speed [1]`); Pocket-TTS's
`bundle.json` exposes sample_rate, frame_rate, temperature, eos_threshold and
the chunk sizes, and none of them scale duration. So slowing playback means
post-processing the finished waveform.

Two modes:
  --mode rate   (default) resample. Duration and pitch scale together, so the
                voice drops ~0.9 semitone at 0.95.
  --mode phase  phase vocoder (STFT phase advance + identity phase locking).
                Duration scales, pitch does not: F0 after the stretch matches
                F0 before it, so the voice keeps its register.

Kept in the verify scripts rather than the runtime because it is a
post-processor, not part of inference: the runtime has no business knowing
about playback rate.

Usage:
    python scripts/verify/speed.py <in.wav> <out.wav> [--speed 0.8] [--mode phase]

The output keeps the input's declared sample rate. At 0.8 the clip is 1/0.8 =
1.25x longer.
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


def _princarg(a):
    """Wrap phase to (-pi, pi]."""
    return np.mod(a + np.pi, 2.0 * np.pi) - np.pi


def _peaks(mag):
    """Local maxima indices of a magnitude spectrum."""
    interior = np.flatnonzero((mag[1:-1] > mag[:-2]) & (mag[1:-1] >= mag[2:])) + 1
    if len(interior) == 0:
        return np.flatnonzero(mag > 0)[:1]
    cs = [0] if mag[0] > mag[1] else []
    cs += list(interior)
    if mag[-1] > mag[-2]:
        cs.append(len(mag) - 1)
    return np.asarray(cs, dtype=np.int64)


def stretch_phase(x, ratio, n_fft=1024, hop_s=256):
    """Time-stretch by `ratio` (output_len / input_len) at constant pitch.

    Standard phase vocoder: the analysis hop is `hop_s / ratio`, each bin's
    phase advances by its measured instantaneous frequency, then the spectrum is
    re-synthesised on a fixed `hop_s` grid. Identity phase locking (Laroche and
    Dolson 1999) sets the bins in a peak's region of influence to that peak's
    synthesis phase plus their own analysis-phase offset, which is what stops
    the "phasiness" and keeps transients together.
    """
    win = np.hanning(n_fft + 1)[:-1].astype(np.float64)
    hop_a = hop_s / ratio

    # Pad with n_fft zeros each side. The window sum only reaches full coverage
    # 3 hops in, and at the edges it ramps from zero; dividing by that ramp blows
    # the first samples up by ~900x. With the pad the ramp sits over silence and
    # the real audio is trimmed back to length*ratio afterwards.
    pad = n_fft
    xp = np.concatenate((np.zeros(pad), x.astype(np.float64), np.zeros(pad)))
    n_frames = int(np.floor((len(xp) - n_fft) / hop_a)) + 1
    if n_frames < 2:
        return x.copy()

    nbins = n_fft // 2 + 1
    omega = 2.0 * np.pi * np.arange(nbins) / n_fft
    shift = omega * hop_a

    out_len = (n_frames - 1) * hop_s + n_fft
    y = np.zeros(out_len, dtype=np.float64)
    wsum = np.zeros(out_len, dtype=np.float64)
    prev = np.zeros(nbins, dtype=np.float64)
    acc = np.zeros(nbins, dtype=np.float64)

    for i in range(n_frames):
        t = int(round(i * hop_a))
        spec = np.fft.rfft(xp[t : t + n_fft] * win)
        mag = np.abs(spec)
        ph = np.angle(spec)

        acc = _princarg(acc + (omega + _princarg(ph - prev - shift) / hop_a) * hop_s)
        prev = ph

        pk = _peaks(mag)
        out_ph = acc.copy()
        for j, p in enumerate(pk):
            lo = 0 if j == 0 else (pk[j - 1] + p) // 2 + 1
            hi = nbins - 1 if j == len(pk) - 1 else (p + pk[j + 1]) // 2
            out_ph[lo : hi + 1] = acc[p] + (ph[lo : hi + 1] - ph[p])

        s = i * hop_s
        y[s : s + n_fft] += np.fft.irfft(mag * np.exp(1j * out_ph), n_fft) * win
        wsum[s : s + n_fft] += win * win

    y /= np.maximum(wsum, 1e-9)

    # Padded sample p lands at output position p * ratio, so the original signal
    # starts at pad*ratio. Trim to the requested length.
    start = int(round(pad * ratio))
    n_out = int(round(len(x) * ratio))
    return y[start : start + n_out].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--mode", choices=("rate", "phase"), default="rate")
    ap.add_argument("--n-fft", type=int, default=1024)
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

    if a.mode == "rate":
        y = resample_sinc(x.astype(np.float64), a.speed)
    else:
        y = stretch_phase(x.astype(np.float64), 1.0 / a.speed, n_fft=a.n_fft)

    peak = float(np.abs(y).max())
    if peak > 0.99:
        y = y * (0.99 / peak)
    sf.write(a.out, y, sr)
    print(
        f"speed {a.speed} ({a.mode}): {len(x) / sr:.3f}s -> {len(y) / sr:.3f}s "
        f"({len(y) / len(x):.3f}x duration), peak {peak:.3f}"
    )


if __name__ == "__main__":
    main()
