"""Per-chunk EOS margin for every reference clip.

A chunk that never crosses the EOS threshold runs its whole frame budget, which
is what makes one script render as 15 s for one voice and 40 s for another.
Retrying such a chunk with fresh noise only helps if the logit came NEAR the
threshold; if the peak sits several units below, no reseed will rescue it. So
measure the peak logit of the chunks that fail before building a retry.

`margin` is `peak_logit - eos_threshold`. Positive means it fired. On the 9-word
probe only `satish` reports BUDGET; the other clips fire late rather than never,
so a low margin is the wrong signal to look for there. Use `eos_report.py` to see
the frame the stop landed on.

Usage:
    python scripts/verify/eos_margin.py <bundle> <refs_dir> <textfile>
"""
import argparse
import glob
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = os.path.join(ROOT, "runtime", "target", "release", "examples", "pocket.exe")

EOS = re.compile(
    r"\[eos\] chunk=(\d+) step=(\d+) logit=([-+0-9.]+) threshold=([-+0-9.]+) "
    r"eos_step=(None|Some\((\d+)\))"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("refs_dir")
    ap.add_argument("textfile")
    a = ap.parse_args()

    text = open(a.textfile, encoding="utf-8").read().strip()
    out = os.path.join(ROOT, "voice_out", "_margin.wav")
    env = dict(os.environ, EOS_DEBUG="1")

    print(f"{'voice':<13} {'chunk':>5} {'steps':>6} {'peak':>8} {'thr':>7} {'margin':>8} {'verdict':>10}")
    fails = 0
    total = 0
    for ref in sorted(glob.glob(os.path.join(a.refs_dir, "*.wav"))):
        name = os.path.basename(ref)[:-4]
        p = subprocess.run([EXE, a.bundle, text, out, "--ref", ref],
                           capture_output=True, text=True, env=env)
        if p.returncode != 0:
            print(f"{name:<13} FAILED")
            continue
        by = {}
        thr = None
        for line in p.stderr.splitlines():
            m = EOS.search(line)
            if m:
                thr = float(m.group(4))
                by.setdefault(int(m.group(1)), []).append(
                    (float(m.group(3)), m.group(5) != "None"))
        for ci in sorted(by):
            g = by[ci]
            peak = max(x[0] for x in g)
            fired = any(x[1] for x in g)
            total += 1
            if not fired:
                fails += 1
            print(f"{name:<13} {ci:>5} {len(g):>6} {peak:>8.3f} {thr:>7.2f} "
                    f"{peak - thr:>+8.3f} {'fired' if fired else 'BUDGET':>10}")
    print()
    print(f"chunks {total}, ran to budget {fails} ({fails / max(total, 1) * 100:.0f}%)")


if __name__ == "__main__":
    main()