"""Applies the Phase 2 selection rules fixed in docs/phase2/README.md, using validation data only.

  python scripts/phase2_select.py design   runs/phase2   # Rule 1: default feedback design (Stage A)
  python scripts/phase2_select.py halting  runs/phase2   # Rule 4: halting threshold for H3(b)
  python scripts/phase2_select.py verdicts runs/phase2   # Applies rules 1 and 4, then runs every Phase 2
                                                         # verdict with abpnn compare (H1 retest, H3)

Each configuration is taken at its learning rate with the best mean validation accuracy (D26),
the same choice `abpnn compare` makes.
"""
import glob
import json
import os
import statistics
import subprocess
import sys

ABPNN = os.path.join("build", "bin", "abpnn.exe" if os.name == "nt" else "abpnn")
PHASE1 = "runs/phase1"


def summaries(directory):
    out = []
    for path in sorted(glob.glob(os.path.join(directory, "seed*", "summary.json"))):
        with open(path, encoding="utf-8") as f:
            out.append(json.load(f))
    return out


def unstable(runs):
    """Pre-registration rule 6: more than 1 of 5 seeds diverged or failed (as `abpnn report`)."""
    return 5 * sum(s.get("status") != "ok" for s in runs) > len(runs)


def best_variant(runs_dir, base, required=True):
    """Returns (directory, ok summaries, all summaries) of the stable variant with the best mean val_acc.
    If no variant is stable, exits, or returns None when required is False."""
    best = None
    for directory in sorted(glob.glob(os.path.join(runs_dir, base + "__*"))):
        runs = summaries(directory)
        ok = [s for s in runs if s.get("status") == "ok"]
        if not ok or unstable(runs):
            continue
        mean_val = statistics.mean(s["metrics"]["val_acc"] for s in ok)
        if best is None or mean_val > best[0]:
            best = (mean_val, directory, ok, runs)
    if best is None:
        if not required:
            return None
        sys.exit(f"no stable variant with finished runs for {base} in {runs_dir}")
    return best[1], best[2], best[3]


def design(runs_dir):
    rows = []
    bases = sorted({os.path.basename(d).split("__")[0] for d in glob.glob(os.path.join(runs_dir, "p2_*__*"))})
    unstable_bases = []
    for base in bases:
        found = best_variant(runs_dir, base, required=False)
        if found is None:
            unstable_bases.append(base)
            continue
        directory, ok, runs = found
        val = statistics.mean(s["metrics"]["val_acc"] for s in ok)
        residual = statistics.mean(s["info"]["stats"]["residual"] for s in ok)
        stable = len(ok) >= 4 and len(runs) >= 5
        rows.append((base, os.path.basename(directory).split("__", 1)[1], val, residual, len(ok), len(runs), stable))
    print(f"{'configuration':28s} {'learning rate':16s} {'val_acc':>8s} {'residual':>9s} {'ok':>5s}  stable")
    for base, lr, val, residual, n_ok, n, stable in rows:
        print(f"{base:28s} {lr:16s} {100 * val:7.2f}% {residual:9.4f} {n_ok:>2d}/{n:<2d}  {stable}")
    for base in unstable_bases:
        print(f"{base:28s} every learning rate is unstable (rule 6)")
    candidates = [r for r in rows if r[6]]
    if not candidates:
        sys.exit("no configuration is stable in at least 4 of 5 seeds")
    top = max(r[2] for r in candidates)
    close = [r for r in candidates if top - r[2] <= 0.001]  # Within 0.1 points: lower residual wins.
    chosen = min(close, key=lambda r: r[3])
    print(f"\nSelected (rule 1): {chosen[0]} at {chosen[1]}")
    return chosen[0]


def halting(runs_dir):
    directory, ok, _ = best_variant(runs_dir, "h3_occluded_k20")
    print(f"H3(b) runs: {os.path.basename(directory)} ({len(ok)} ok)")
    fixed = statistics.mean(s["metrics"]["val_acc"] for s in ok)
    keys = sorted({k for s in ok for k in s["metrics"] if k.startswith("val_acc@halt=")},
                  key=lambda k: float(k.split("=")[1]))
    print(f"fixed K = 20: val_acc {100 * fixed:.2f}%")
    chosen = None
    for key in keys:
        eps = key.split("=")[1]
        val = statistics.mean(s["metrics"][key] for s in ok)
        steps = statistics.mean(s["metrics"]["val_steps@halt=" + eps] for s in ok)
        qualifies = val >= fixed - 0.0025
        print(f"  eps {eps:>6s}: val_acc {100 * val:.2f}%, mean steps {steps:5.2f}, within 0.25 points: {qualifies}")
        if qualifies:
            chosen = eps  # Keys are in increasing order, so this ends at the largest qualifying threshold.
    if chosen is None:
        chosen = keys[0].split("=")[1]
        print("No threshold qualifies; using the smallest (rule 4).")
    print(f"\nSelected (rule 4): eps* = {chosen}")
    return chosen


def compare(title, args):
    print(f"\n=== {title}")
    print("> abpnn compare " + " ".join(args))
    result = subprocess.run([ABPNN, "compare", *args], capture_output=True, text=True)
    print((result.stdout + result.stderr).rstrip())
    if result.returncode != 0:
        sys.exit(f"abpnn compare failed with exit code {result.returncode}")


def verdicts(runs_dir):
    print("Phase 2 verdicts, from `python scripts/phase2_select.py verdicts " + runs_dir + "`.\n")
    print("--- Rule 1: Phase 2 default design (validation data only)")
    selected = design(runs_dir)
    print("\n--- Rule 4: halting threshold (validation data only)")
    eps = halting(runs_dir)

    for comparator in ("h1_abpnn_forward", "h1_mlp", "h1_mlp_wide", "h1_rnn", "h1_gru"):
        compare(f"H1 retest vs {comparator}",
                [f"{runs_dir}/{selected}", f"{PHASE1}/{comparator}", "--metric", "test_acc", "--margin", "0.01"])

    run = lambda name: f"{runs_dir}/{name}"
    compare("H3(a) superiority: K = 20 vs K = 5 on occluded digits",
            [run("h3_occluded_k20"), run("h3_occluded_k5"), "--metric", "test_acc", "--margin", "0.01"])
    compare("H3(a) interaction: (occluded K = 20 - K = 5) - (clean K = 20 - K = 5), one-sided",
            [run("h3_occluded_k20"), run("h3_occluded_k5"), run("h3_clean_k20"), run("h3_clean_k5"),
             "--metric", "test_acc", "--margin", "0"])
    compare(f"H3(b) accuracy: halting at eps* = {eps} vs fixed K = 20, in the same runs",
            [run("h3_occluded_k20"), run("h3_occluded_k20"), "--metric", f"test_acc@halt={eps}",
             "--metric-b", "test_acc", "--margin", "0.005", "--noninferiority"])

    directory, ok, _ = best_variant(runs_dir, "h3_occluded_k20")
    steps = [s["metrics"][f"test_steps@halt={eps}"] for s in ok]
    mean_steps = statistics.mean(steps)
    print(f"\n=== H3(b) steps: mean test inner steps at eps* = {eps} ({os.path.basename(directory)})")
    print("Per seed: " + ", ".join(f"{x:.2f}" for x in steps))
    print(f"Mean {mean_steps:.2f} of 20 ({100 * (1 - mean_steps / 20):.1f}% fewer). Rule: at most 15, a 25% reduction.")
    print("Result: " + ("SUPPORTED" if mean_steps <= 15 else "NOT SUPPORTED"))


if __name__ == "__main__":
    commands = {"design": design, "halting": halting, "verdicts": verdicts}
    if len(sys.argv) != 3 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](sys.argv[2])
