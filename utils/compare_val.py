"""Compare rerun-v2 runs on their validation dumps under ONE yardstick.

Each run's own early-stopping return uses its own reward, so two runs with
different reward knobs are not comparable on it (the leak-gated reward pays
less by construction). This recomputes, for every <save_dir>/val/step_N.jsonl,
the per-dialogue return under each reward variant listed, plus the plain
metrics, so arms can be read side by side.

    python utils/compare_val.py --simulator userlm \\
        runs/v2-userlm-w0.5 \\
        runs/v2-userlm-abl-no-leak-gate
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from judge_rewards import (learning_scalar, per_turn_rewards, quit_surprisal_scalar,
                           set_quit_surprisal_calibration)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulator", required=True)
    ap.add_argument("--window", default=None, help="lo,hi (default: simulator constant)")
    ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    win = [float(x) for x in args.window.split(",")] if args.window else None
    set_quit_surprisal_calibration(args.simulator, win)

    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    print(f"{'run':<34}{'step':>5}{'ret_old':>9}{'ret_gate':>9}{'learn':>7}{'eng':>7}"
          f"{'quit':>6}{'leak':>6}{'msgs':>6}")
    for run in args.runs:
        for f in sorted(glob.glob(os.path.join(run, "val", "step_*.jsonl"))):
            step = int(re.search(r"step_(\d+)", f).group(1))
            rows = [json.loads(l) for l in open(f)]
            r_old, r_gate, learn, eng = [], [], [], []
            for r in rows:
                qs = r.get("quit_surprisals") or []
                ts = r.get("turn_scores") or [{} for _ in qs]
                kw = dict(learning_turn_scores=r.get("learning_turn_scores"),
                          learning_weight=1.0, engagement_weight=args.w,
                          quit_surprisals=qs, teacher_truncated=r.get("teacher_truncated"))
                r_old.append(sum(per_turn_rewards(ts, **kw)))
                r_gate.append(sum(per_turn_rewards(ts, leak_gate_engagement=True, **kw)))
                lt = [learning_scalar(x) for x in (r.get("learning_turn_scores") or []) if x]
                learn.append(mean(lt) if lt else 0.0)
                eng.append(mean([quit_surprisal_scalar(s) for s in qs]) if qs else 0.0)
            print(f"{os.path.basename(run.rstrip('/')):<34}{step:>5}{mean(r_old):>9.3f}"
                  f"{mean(r_gate):>9.3f}{mean(learn):>7.3f}{mean(eng):>7.3f}"
                  f"{mean([r['disengaged'] for r in rows]):>6.2f}"
                  f"{mean([bool(r.get('tutor_leaked')) for r in rows]):>6.2f}"
                  f"{mean([len(r['conversation']) for r in rows]):>6.1f}")


if __name__ == "__main__":
    main()
