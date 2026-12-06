"""Audit every reference clip with one short probe line.

Answers "which of these clips is usable" in one run, before generating minutes of
audio. A 9-word probe line should come out near 2.4 s (about 3.9 words/s); a clip
whose end-of-speech frame lands late instead produces the full frame budget (6.7 s
here), and the surplus frames read as babble.

What varies between clips is *when* the end-of-speech frame fires, not whether it
fires. Measured: `claude` stops at frame 28 (1.03x), eight further clips stop
between frame 47 and 70 (1.67x to 2.43x), and only `satish` never crosses the
threshold at all (2.80x). The stop frame does not move with clip length
(measured: `satish` gives 6.72 s at every length from 2 s to 20 s).

`worst` is `audio_s / expected_s`, so 1.0 is ideal and ~2.9 means it ran to
budget. That ratio, not clip length, is what predicts a bad render.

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
# Reference pacing for this model on this line, measured on clips that terminate.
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
            print(f"{name:<13}  FAILED")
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
            verdict = "usable"
        elif ratio < 1.35:
            verdict = "slightly long"
        else:
            verdict = "RUNS TO BUDGET"
        print(f"{name:<13} {src:>6.1f} {enc:>7.2f} {audio:>8.2f} {wps:>8.2f} "
              f"{ratio:>6.2f} {peak:>6.3f} {rms:>7.4f}  {verdict}")
        rows.append((name, ratio, enc))

    good = [r for r in rows if r[1] < 1.15]
    print()
    print(f"usable: {', '.join(r[0] for r in good) if good else 'none'}")
    if good:
        best = min(good, key=lambda r: r[2])
        print(f"cheapest usable (shortest encode): {best[0]} at {best[2]:.2f}s")
    bad = [r[0] for r in rows if r[1] >= 1.35]
    if bad:
        print(f"avoid: {', '.join(bad)}")


if __name__ == "__main__":
    main()