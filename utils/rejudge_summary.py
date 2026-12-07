"""Re-aggregate rejudge.py outputs with a lenient JSON parse (rebuttal E3/E5/E6).

The judges often write LaTeX (\\( x \\)) inside their JSON rationales, which is
an invalid JSON escape. The training/eval parser (judge_rewards._extract_scores)
then falls back to the default scores (1,1,1). rejudge.py keeps the last 1500
chars of every learning output, so this script re-parses those with stray
backslashes escaped, and recomputes the learning summary exactly as rejudge.py
does. Engagement is taken from the file unchanged (its raw output is not kept).

  python utils/rejudge_summary.py logs/v2/rebuttal/rejudge/gptoss_repair_na
prints one row per (simulator, tutor) and writes <dir>/summary_lenient.json.
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import judge_rewards as jr  # noqa: E402

BAD_ESC = re.compile(r'\\(?!["\\/bfnrtu])')


def lenient_parse(text, na_ok):
    for cand in reversed(jr._JSON_RE.findall(text or "")):
        for c in (cand, BAD_ESC.sub(r"\\\\", cand)):
            try:
                obj = json.loads(c)
                out = {}
                for k in jr.LEARNING_DIMS:
                    s = obj[k]["score"]
                    if na_ok and k == "misconception_repair" and str(s).strip().upper() in ("NA", "N/A"):
                        out[k] = None
                        continue
                    s = int(s)
                    if not 0 <= s <= 4:
                        raise ValueError
                    out[k] = s
                try:
                    out["tutor_leaked"] = bool(obj["tutor_leaked"]["leaked"])
                except (KeyError, TypeError):
                    out["tutor_leaked"] = False
                return out
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return None


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def lturn(s, mode):
    vals = [s[k] for k in jr.LEARNING_DIMS]
    if mode == "na0":
        return mean(0 if v is None else v for v in vals) / 4
    if mode == "skip":
        return mean(v for v in vals if v is not None) / 4
    return mean(s[k] for k in ("solution_progress", "understanding")) / 4


def summarize(path):
    d = json.load(open(path))
    s0 = d["summary"]
    na_ok = s0.get("variant") == "repair_na"
    fixed = still_bad = 0
    per = []
    for p in d["per_dialogue"]:
        turns = []
        for s, raw in zip(p["lrn"], p["lrn_raw"]):
            if raw:  # judged turn (empty raw = silent turn, zero scores)
                q = lenient_parse(raw, na_ok)
                if q is None:
                    still_bad += 1
                    q = s
                elif q != {k: s.get(k) for k in q}:
                    fixed += 1
                s = q
            turns.append(s)
        per.append(turns)
    flat = [s for t in per for s in t]
    out = {k: s0.get(k) for k in ("name", "simulator", "judge", "variant", "n_dialogues", "engagement",
                                   "behavioral", "affective", "cognitive")}
    out["n_turns"] = len(flat)
    out["reparsed_turns"] = fixed
    out["unparsed_turns"] = still_bad
    for mode, key in (("na0", "learning"), ("skip", "learning_na_skip"), ("2dim", "learning_2dim")):
        out[key] = mean(mean(lturn(s, mode) for s in t) if t else 0.0 for t in per)
    for k in jr.LEARNING_DIMS:
        out[k] = mean(s[k] for s in flat if s[k] is not None)
    out["repair_na_turn_rate"] = mean(s["misconception_repair"] is None for s in flat)
    out["leak_turn"] = mean(s.get("tutor_leaked", False) for s in flat)
    out["leak_dialog"] = mean(any(s.get("tutor_leaked", False) for s in t) for t in per)
    out["per_dialogue_learning"] = [mean(lturn(s, "na0") for s in t) if t else 0.0 for t in per]
    out["per_dialogue_leak"] = [any(s.get("tutor_leaked", False) for s in t) for t in per]
    return out


def main():
    root = sys.argv[1]
    rows = [summarize(f) for f in sorted(glob.glob(os.path.join(root, "*", "*.json")))]
    for r in rows:
        print("%-7s %-30s eng=%s L=%.3f skip=%.3f 2dim=%.3f na=%.2f leakT=%.3f leakD=%.3f reparsed=%d bad=%d/%d" % (
            r["simulator"], r["name"], "%.3f" % r["engagement"] if r["engagement"] is not None else "  -  ",
            r["learning"], r["learning_na_skip"], r["learning_2dim"], r["repair_na_turn_rate"],
            r["leak_turn"], r["leak_dialog"], r["reparsed_turns"], r["unparsed_turns"], r["n_turns"]))
    json.dump(rows, open(os.path.join(root, "summary_lenient.json"), "w"))


if __name__ == "__main__":
    main()
