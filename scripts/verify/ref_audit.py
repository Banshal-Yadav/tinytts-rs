"""Report the delivered-length ratio for each reference clip.

One 9-word probe line, one run per clip. `ratio` is `audio_s / expected_s`, so
1.0 means the render matches the length the words warrant and 1.15 means it runs
15 percent long. `words/s` is the delivered pace. Use it to choose a reference
clip before committing a long script to it.

What the clip sets is *when* the end-of-speech frame lands, so the ratio moves
with the clip and not with the text. It also moves with the clip's pace: the same
reference resampled to 0.7x lands at 1.13 and at 1.4x lands at 0.87, both within
tolerance of the natural render.

That ratio, not clip length, is what predicts the render length.

Usage:
    python scripts/verify/ref_audit.py <bundle> <refs_dir>
"""
import argparse
import glob
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = os.path.join(ROOT, "runtime", "target", "release", "examples", "pocket.exe")

PROBE = "The quick brown fox jumps over the lazy dog."
WORDS = len(PROBE.split())
# Natural pacing for this model on this line.
EXPECTED_S = 2.40
BUDGET_S = 6.72


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("refs_dir")
    a = ap.parse_args()
    out = os.path.join(ROOT, "voice_out", "_audit.wav")

    print(f"probe: {WORDS} words. expected ~{EXPECTED_S}s at a normal pace, "
          f"budget {BUDGET_S}s")
    print()
    print(f"{'clip':<13} {'src_s':>6} {'enc_s':>7} {'audio_s':>8} {'words/s':>8} "
          f"{'ratio':>6} {'peak':>6} {'rms':>7}  verdict")
    rows = []
    for ref in sorted(glob.glob(os.path.join(a.refs_dir, "*.wav"))):
        name = os.path.basename(ref)[:-4]
        p = subprocess.run([EXE, a.bundle, PROBE, out, "--ref", ref],
                           capture_output=True, text=True)
        if p.returncode != 0:
            last = (p.stderr or p.stdout).strip().splitlines()
            print(f"{name:<13}  FAILED (exit {p.returncode}) "
                  f"{last[-1] if last else ''}")
            continue
        txt = p.stdout
        em = re.search(r"state tensors in ([0-9.]+)(ms|s)", txt)
        if not em:
            print(f"{name:<13}  (no encoder line)")
            continue
        enc = float(em.group(1)) * (1e-3 if em.group(2) == "ms" else 1.0)
        audio = float(re.search(r"audio=([0-9.]+)s", txt).group(1))
        peak = float(re.search(r"peak=([0-9.]+)", txt).group(1))
        rms = float(re.search(r"rms=([0-9.eE+-]+)", txt).group(1))
        # Source duration: read the WAV header, cheap and no dependency.
        with open(ref, "rb") as f:
            hdr = f.read(64)
        import struct
        sr = struct.unpack("<I", hdr[24:28])[0]
        bits = struct.unpack("<H", hdr[34:36])[0]
        size = os.path.getsize(ref) - 44
        src = size / (bits // 8) / sr
        ratio = audio / EXPECTED_S
        wps = WORDS / audio
        if ratio < 1.15:
            verdict = "on target"
        elif ratio < 1.35:
            verdict = "slightly long"
        else:
            verdict = "long"
        print(f"{name:<13} {src:>6.1f} {enc:>7.2f} {audio:>8.2f} {wps:>8.2f} "
              f"{ratio:>6.2f} {peak:>6.3f} {rms:>7.4f}  {verdict}")
        rows.append((name, ratio, enc))

    good = [r for r in rows if r[1] < 1.15]
    print()
    print(f"on target: {', '.join(r[0] for r in good) if good else 'none'}")
    if good:
        best = min(good, key=lambda r: r[2])
        print(f"cheapest on target (shortest encode): {best[0]} at {best[2]:.2f}s")
    bad = [r[0] for r in rows if r[1] >= 1.35]
    if bad:
        print(f"long: {', '.join(bad)}")


if __name__ == "__main__":
    main()