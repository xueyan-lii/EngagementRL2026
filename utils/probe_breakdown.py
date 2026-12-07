"""Explain the E8 solve-rate probe: does the probe gain come from the gold
answer being written in the transcript?

For each tutor (per simulator) splits dialogues by whether the gold answer
appears in the transcript (check_solved.check_dialogue: any student turn or any
tutor turn matches gold with math_verify) and reports the probe gain
(post - shared pre) in each group, plus the share of transcripts with it.

  python utils/probe_breakdown.py --out logs/v2/rebuttal/solve_probe/breakdown.json
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_solved import check_dialogue  # noqa: E402


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", default="logs/v2/rebuttal/solve_probe")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    report = {}
    for sim in ("userlm", "osim"):
        pre = json.load(open(os.path.join(args.probe_dir, f"{sim}__PRE.json")))["per_problem"]
        for f in sorted(glob.glob(os.path.join(args.probe_dir, f"{sim}__*.json"))):
            name = os.path.basename(f)[len(sim) + 2:-5]
            if name == "PRE":
                continue
            post = json.load(open(f))["post"]
            D = [json.loads(l) for l in open(f"logs/v2/test_{sim}/{name}_dialogues.jsonl")]
            rows = [check_dialogue(d) for d in D]
            has = [r["verified_any"] or r["tutor_stated"] for r in rows]
            gain = [p - q for p, q in zip(post, pre)]
            rep = {
                "answer_in_transcript": mean(has),
                "student_reached_answer": mean(r["verified_any"] for r in rows),
                "tutor_stated_answer": mean(r["tutor_stated"] for r in rows),
                "gain_all": mean(gain),
                "gain_answer_in_transcript": mean(g for g, h in zip(gain, has) if h),
                "gain_answer_not_in_transcript": mean(g for g, h in zip(gain, has) if not h),
                "n_answer_in_transcript": sum(has),
            }
            report[f"{sim}/{name}"] = rep
            print(sim, name, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in rep.items()}), flush=True)
    json.dump(report, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
