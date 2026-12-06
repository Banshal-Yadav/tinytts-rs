"""Summarize per-chunk EOS behaviour of the Rust runtime on one script.

Captures stdout and stderr separately (PowerShell merging drops lines when the
volume is large) and reports, per chunk, how many frames ran, whether EOS fired,
and the logit trajectory. `EOS_DEBUG=1` is what makes the runtime emit the
per-step lines.

This exists because the frame the EOS fires on is the one number that sets a
chunk's audio length. A late stop and a missing stop both overshoot: `claude`
stops at frame 28 on the 9-word probe, eight other clips stop between frame 47
and 70, and `satish` never crosses the threshold and runs its full budget.

Usage:
    python scripts/verify/eos_report.py <bundle> <voice_dir_or_-> <textfile> <out.wav>
                                        [--ref <wav>]
"""
import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = os.path.join(ROOT, "runtime", "target", "release", "examples", "pocket.exe")

EOS = re.compile(
    r"\[eos\] chunk=(\d+) step=(\d+) logit=([-+0-9.]+) threshold=([-+0-9.]+) "
    r"eos_step=(None|Some\((\d+)\)) min_before=(\d+)"
)
DONE = re.compile(r"synthesizing .*")
STAT = re.compile(r"synth=([0-9.]+)(ms|s) audio=([0-9.]+)s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("voice", help="--voice dir, or - to use --ref")
    ap.add_argument("textfile")
    ap.add_argument("out")
    ap.add_argument("--ref", default=None)
    a = ap.parse_args()

    text = open(a.textfile, encoding="utf-8").read().strip()
    cmd = [EXE, a.bundle, text, a.out]
    if a.ref:
        cmd += ["--ref", a.ref]
    elif a.voice != "-":
        cmd += ["--voice", a.voice]

    env = dict(os.environ, EOS_DEBUG="1")
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        sys.exit(f"runtime failed:\n{p.stderr[-3000:]}")

    # Python's text=True with universal newlines keeps every line; PowerShell's
    # merged 2>&1 stream does not.
    rows = []
    for line in p.stderr.splitlines():
        m = EOS.search(line)
        if m:
            rows.append(
                (
                    int(m.group(1)),
                    int(m.group(2)),
                    float(m.group(3)),
                    m.group(5),
                    int(m.group(6)) if m.group(6) else -1,
                    int(m.group(7)),
                )
            )

    if not rows:
        sys.exit("no [eos] lines captured; is EOS_DEBUG plumbed?")

    print(f"steps logged: {len(rows)}")
    print(f"{'chunk':>5} {'steps':>6} {'eos_at':>7} {'max_logit':>10} {'first5_logits':>28}  verdict")
    by = {}
    for r in rows:
        by.setdefault(r[0], []).append(r)
    for ci in sorted(by):
        g = by[ci]
        eos = [r for r in g if r[4] >= 0]
        eos_at = eos[0][4] if eos else -1
        mx = max(r[2] for r in g)
        first5 = " ".join(f"{r[2]:+.2f}" for r in g[:5])
        verdict = f"EOS at {eos_at}" if eos_at >= 0 else "RAN TO BUDGET (no EOS)"
        print(f"{ci:>5} {len(g):>6} {eos_at:>7} {mx:>10.3f} {first5:>28}  {verdict}")

    st = STAT.search(p.stdout)
    print()
    if st:
        unit = 1e-3 if st.group(2) == "ms" else 1.0
        print(f"synth {float(st.group(1)) * unit:.3f}s   audio {float(st.group(3)):.3f}s")
    total = sum(len(v) for v in by.values())
    print(f"frames (steps) total {total}, emitted audio frames {float(st.group(3)) * 12.5:.0f}" if st else "")


if __name__ == "__main__":
    main()