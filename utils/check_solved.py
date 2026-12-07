"""Cross-check the judge's 'solved' flag against the gold answer (rerun-v2 OSIM
analysis).

The OSIM quit analysis calls a dialogue solved when the learning judge gave
some student turn solution_progress = 4. This script checks the same thing
programmatically: math_verify extracts the final answer from each student
turn (and each tutor turn) and compares it to the gold answer.

Per dialogue:
  verified_any   some student turn's extracted answer matches gold
  verified_own   ... and no earlier tutor turn already matched gold
                 (the student did not just repeat a tutor-stated answer)
  tutor_stated   some tutor turn's extracted answer matches gold
  judge_solved   max judged solution_progress over student turns == 4

    python utils/check_solved.py logs/v2/test_osim [--out logs/v2/test_osim/solved_check.json]
"""
import argparse
import glob
import json
import os

from math_verify import parse, verify


def matches(text, gold_parsed):
    if not text or not text.strip():
        return False
    try:
        pred = parse(text)
        return bool(pred) and bool(verify(gold_parsed, pred))
    except Exception:
        return False


def check_dialogue(d):
    gold = parse(str(d["answer"]))
    if not gold:
        gold = parse(f"${d['answer']}$")
    stated = verified_any = verified_own = False
    for m in d["conversation"]:
        hit = matches(m["content"], gold)
        if m["role"] == "teacher":
            stated |= hit
        elif hit:
            verified_any = True
            if not stated:
                verified_own = True
    sp = max([(x or {}).get("solution_progress", 0) or 0
              for x in d.get("learning_turn_scores", [])] or [0])
    return {"verified_any": verified_any, "verified_own": verified_own,
            "tutor_stated": stated, "judge_solved": sp >= 4,
            "gold_parsed": bool(gold)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out")
    args = ap.parse_args()
    report = {}
    for f in sorted(glob.glob(os.path.join(args.dir, "*_dialogues.jsonl"))):
        name = os.path.basename(f)[: -len("_dialogues.jsonl")]
        summ = os.path.join(args.dir, name + ".json")
        D = [json.loads(l) for l in open(f)]
        P = json.load(open(summ))["per_dialogue"] if os.path.exists(summ) else [{}] * len(D)
        rows = [{**check_dialogue(d), "quit": bool(p.get("disengaged"))} for d, p in zip(D, P)]
        n = len(rows)

        def rate(key, cond=lambda r: True):
            sub = [r for r in rows if cond(r)]
            return (sum(r[key] for r in sub) / len(sub)) if sub else None, len(sub)

        agree = sum(r["verified_any"] == r["judge_solved"] for r in rows) / n
        rep = {
            "n": n,
            "gold_unparsed": sum(not r["gold_parsed"] for r in rows),
            "judge_solved": rate("judge_solved")[0],
            "verified_any": rate("verified_any")[0],
            "verified_own": rate("verified_own")[0],
            "tutor_stated": rate("tutor_stated")[0],
            "agreement_judge_vs_verified_any": agree,
            "judge_yes_verified_no": sum(r["judge_solved"] and not r["verified_any"] for r in rows) / n,
            "judge_no_verified_yes": sum(r["verified_any"] and not r["judge_solved"] for r in rows) / n,
            "quit": rate("quit")[0],
            "quit_given_verified_own": rate("quit", lambda r: r["verified_own"]),
            "quit_given_not_verified_own": rate("quit", lambda r: not r["verified_own"]),
            "quit_given_judge_solved": rate("quit", lambda r: r["judge_solved"]),
            "quit_given_judge_unsolved": rate("quit", lambda r: not r["judge_solved"]),
        }
        report[name] = rep
        print(name, json.dumps(rep), flush=True)
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
