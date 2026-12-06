"""Interleaved A/B for the pocket frame loop. Alternates A,B,A,B in one session.

Cross-session ms on this laptop drift 20%+, so only the paired ratio is
reported. Invocations are fast enough (bundle load + 3 reps ~ 5 s) to interleave
whole processes rather than passes inside one process.

Usage:
    python scripts/bench/pocket_ab.py --a <exeA> --b <exeB> [--rounds 6] [--text "..."]
"""
import argparse
import re
import statistics
import subprocess
import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_TEXT = "Hello there, this is a test."
CLEAN = re.compile(r"clean=([0-9.]+)s")
PERFRAME = re.compile(r"measured ([0-9.]+) ms/frame")
# The per-graph table line: `flow_lm_main  176.02  24  7.33  37.0%`. The phase ms
# comes from the CLEAN pass (wall phase timers only, no per-node attribution).
PHASE = re.compile(r"^(flow_lm_main|mimi_decoder|flow_lm_flow)\s+([0-9.]+)\s+[0-9]+\s+[0-9.]+\s+[0-9.]+%", re.M)
# The per-op line inside a graph block, signed with the 4-space indent.
TRANS = re.compile(r"^\s{4}Transpose\s+([0-9.]+)\s+[0-9.]+%", re.M)


def run_once(exe, bundle, voice, text, reps, cwd):
    p = subprocess.run(
        [exe, bundle, text, "--voice", voice, "--reps", str(reps)],
        cwd=cwd, capture_output=True, text=True,
    )
    if p.returncode != 0:
        sys.exit(f"{exe} failed:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    cleans = [float(m) for m in CLEAN.findall(p.stdout)]
    per = [float(m) for m in PERFRAME.findall(p.stdout)]
    if not cleans or not per:
        sys.exit(f"{exe}: no metrics parsed from output")
    phases = {k: float(v) for k, v in PHASE.findall(p.stdout)}
    trans = [float(v) for v in TRANS.findall(p.stdout)]
    # Min over the reps in one invocation: closest to an uncontended run.
    return min(cleans), min(per), phases, (max(trans) if trans else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--text", default=DEFAULT_TEXT)
    ap.add_argument("--cwd", default=os.path.join(ROOT, "runtime"))
    ap.add_argument("--bundle", default=os.path.join(ROOT, "pocket_bundle"))
    ap.add_argument("--voice", default=os.path.join(ROOT, "voice_real"))
    a = ap.parse_args()

    a_exe = os.path.abspath(a.a)
    b_exe = os.path.abspath(a.b)
    bundle = os.path.abspath(a.bundle)
    voice = os.path.abspath(a.voice)

    print(f"A = {a_exe}\nB = {b_exe}\nrounds={a.rounds} reps={a.reps}\n")
    print(
        f"{'>':>3} {'A clean':>9} {'B clean':>9} {'B/A':>6}   "
        f"{'A main':>8} {'B main':>8} {'B/A':>6}   {'A trans':>8} {'B trans':>8} {'B/A':>6}"
    )
    rows = []
    # One warm-up pass each so page-cache and CPU-boost state are shared.
    run_once(a_exe, bundle, voice, a.text, 1, a.cwd)
    run_once(b_exe, bundle, voice, a.text, 1, a.cwd)
    for i in range(a.rounds):
        if i % 2 == 0:
            ra = run_once(a_exe, bundle, voice, a.text, a.reps, a.cwd)
            rb = run_once(b_exe, bundle, voice, a.text, a.reps, a.cwd)
        else:
            rb = run_once(b_exe, bundle, voice, a.text, a.reps, a.cwd)
            ra = run_once(a_exe, bundle, voice, a.text, a.reps, a.cwd)
        ca, pa, pha, tra = ra
        cb, pb, phb, trb = rb
        ma = pha.get("flow_lm_main", float("nan"))
        mb = phb.get("flow_lm_main", float("nan"))
        rows.append((ca, cb, pa, pb, ma, mb, tra, trb))
        print(
            f"{i:>3} {ca:>9.3} {cb:>9.3} {cb/ca:>6.3f}   "
            f"{ma:>8.2f} {mb:>8.2f} {mb/ma:>6.3f}   {tra:>8.2f} {trb:>8.2f} {trb/tra:>6.3f}"
        )

    def med(idx):
        return statistics.median(r[idx] for r in rows)

    def mn(idx):
        return min(r[idx] for r in rows)

    print()
    print(f"clean    p50 A={med(0):.3f}s B={med(1):.3f}s ratio={med(1)/med(0):.3f}   min ratio={mn(1)/mn(0):.3f}")
    print(f"ms/frame p50 A={med(2):.2f} B={med(3):.2f} ratio={med(3)/med(2):.3f}   min ratio={mn(3)/mn(2):.3f}")
    print(f"main ms  p50 A={med(4):.2f} B={med(5):.2f} ratio={med(5)/med(4):.3f}")
    print(f"transpose ms (instrumented) p50 A={med(6):.2f} B={med(7):.2f} ratio={med(7)/med(6):.3f}")
    print("\nA = before (16x16 byte tiles), B = after (8x8 AVX2 tile)")
    print(f"paired mean of per-round clean ratios = {statistics.mean(r[1]/r[0] for r in rows):.3f}")
    print(f"paired mean of per-round main-phase ratios = {statistics.mean(r[5]/r[4] for r in rows):.3f}")


if __name__ == "__main__":
    main()
