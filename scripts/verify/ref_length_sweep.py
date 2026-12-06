"""How long a reference clip can be, measured, not assumed.

`encode_voice` pads the clip to whole 1920-sample frames and runs the encoder,
so encoder cost is linear in clip seconds. What is NOT linear is the *quality*:
the encoder is a small convolutive model and compounding padding frames
eventually dominate the voice state. This measures both.

For each clip length:
  * seconds of reference audio actually fed
  * wall time to encode + prime
  * the resulting audio length for a fixed 9-word probe line, and its words/s

Too short and the state is under-determined (fast, unstable). Too long and the
trailing zero-padded frames drown the actual speech. The useful range is where
audio length for the probe line is stable across neighbouring clip lengths.

Usage:
    python scripts/verify/ref_length_sweep.py <bundle> <ref.wav> <textfile>
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = os.path.join(ROOT, "runtime", "target", "release", "examples", "pocket.exe")
PROBE = "The quick brown fox jumps over the lazy dog."
WORDS = len(PROBE.split())
LENGTHS = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30]


def read_wav(p):
    with wave.open(p, "rb") as w:
        n, sw, ch = w.getnframes(), w.getsampwidth(), w.getnchannels()
        raw = w.readframes(n)
    if sw != 2:
        raise SystemExit(f"{p}: expected 16-bit, got {sw * 8}-bit")
    import array
    a = array.array("h")
    a.frombytes(raw)
    if ch > 1:
        a = array.array("h", a[::ch])
    return a, w.getframerate()


def write_wav(p, samples, rate):
    with wave.open(p, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("ref")
    ap.add_argument("textfile", nargs="?", default=None)
    a = ap.parse_args()

    samples, rate = read_wav(a.ref)
    total_s = len(samples) / rate
    out = os.path.join(ROOT, "voice_out", "_sweep.wav")
    tmpdir = tempfile.mkdtemp(prefix="sweep_")

    print(f"source {os.path.basename(a.ref)}: {total_s:.2f}s @ {rate} Hz")
    print(f"probe line: {WORDS} words")
    print()
    print(f"{'clip_s':>7} {'enc_s':>7} {'audio_s':>8} {'words/s':>8} {'peak':>7} {'rms':>7}  note")
    prev = None
    for sec in LENGTHS:
        n = int(sec * rate)
        if n > len(samples):
            print(f"{sec:>7}        -        -        -       -       -  (source shorter than this)")
            continue
        clip = os.path.join(tmpdir, f"c{sec}.wav")
        write_wav(clip, samples[:n], rate)

        p = subprocess.run([EXE, a.bundle, PROBE, out, "--ref", clip],
                           capture_output=True, text=True)
        if p.returncode != 0:
            print(f"{sec:>7}  FAILED")
            continue
        txt = p.stdout
        # Duration is Debug-formatted, so it switches ms/s with magnitude.
        em = re.search(r"state tensors in ([0-9.]+)(ms|s)", txt)
        if not em:
            print(f"{sec:>7}  (no encoder line)")
            continue
        enc = float(em.group(1)) * (1e-3 if em.group(2) == "ms" else 1.0)
        audio = float(re.search(r"audio=([0-9.]+)s", txt).group(1))
        peak = float(re.search(r"peak=([0-9.]+)", txt).group(1))
        rms = float(re.search(r"rms=([0-9.eE+-]+)", txt).group(1))
        wps = WORDS / audio
        note = ""
        if prev is not None:
            drift = abs(audio - prev) / prev
            if drift < 0.08:
                note = "stable"
            else:
                note = f"shift {drift * 100:+.0f}%"
        print(f"{sec:>7} {enc:>7.2f} {audio:>8.2f} {wps:>8.2f} {peak:>7.3f} {rms:>7.4f}  {note}")
        prev = audio

    for f in os.listdir(tmpdir):
        os.remove(os.path.join(tmpdir, f))
    os.rmdir(tmpdir)


if __name__ == "__main__":
    main()