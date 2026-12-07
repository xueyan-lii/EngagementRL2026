"""E4 round 3: the other 400 test problems (all 500 minus the 100 of key.json), in exactly the
round-2 Prolific format (make_prolific_v1.py: plain-text maths, end-of-chat lines, same intro,
questions and layout). First-message quits are kept, no difficulty filter.

Problems are shuffled (seed 2028) and ours is on side A in exactly half (shuffled, same seed).
Writes
  human_eval/prolific_v2/{items.jsonl, items.csv, schema.json, batch_items.json, task_details.json, instructions.json}
  logs/v2/rebuttal/e4/prolific_v2_key.json
"""
import collections
import csv
import json
import os
import random
import re
import shutil
import sys

sys.path.insert(0, "human_eval")
from latex_plain import plain  # noqa: E402
from make_prolific import n_tutor  # noqa: E402
from make_prolific_v1 import chat_text, end_reason  # noqa: E402
from sample_pairs import BASE, OURS, load, msgs  # noqa: E402

SEED = 2028


def clean(s):
    """Leftover escapes after plain(): money written as \\1$ -> $1, \\{ \\} \\$ -> { } $, stray backslashes dropped
    (Prolific strips backslashes, so \\1$ would show as 1$)."""
    s = re.sub(r"\\(\d[\d,.]*)\$", r"$\1", s)
    s = s.replace("\\$", "$").replace("\\{", "{").replace("\\}", "}")
    return s.replace("\\", "")


SRC, OUT = "human_eval/prolific", "human_eval/prolific_v2"


def main():
    A, B = load(OURS), load(BASE)
    assert all(a["problem"] == b["problem"] for a, b in zip(A, B))
    used = {p["test_index"] for p in json.load(open("logs/v2/rebuttal/e4/key.json"))["pairs"]}
    rest = [i for i in range(len(A)) if i not in used]
    rng = random.Random(SEED)
    rng.shuffle(rest)
    sides = [True] * (len(rest) // 2) + [False] * (len(rest) - len(rest) // 2)
    rng.shuffle(sides)
    rows, key = [], []
    for k, (i, ours_a) in enumerate(zip(rest, sides)):
        L, R = (A[i], B[i]) if ours_a else (B[i], A[i])
        pid = "s%03d" % (k + 1)
        rows.append({"Problem": clean(plain(A[i]["problem"])), "Correct Answer": clean(plain(str(A[i]["answer"]))),
                     "Chat A": clean(chat_text(L)), "Chat B": clean(chat_text(R)),
                     "META_pair_id": pid, "META_batch": "%02d" % (k // 25 + 1)})
        sc = lambda d: {"engagement": d["engagement"], "learning": d["learning"],
                        "leak": any(t.get("tutor_leaked") for t in d.get("learning_turn_scores") or [] if t),
                        "quit": msgs(d)[1], "end": end_reason(d), "n_tutor_msgs": n_tutor(d)}
        key.append({"id": pid, "test_index": i, "ours_side": "A" if ours_a else "B",
                    "ours": sc(A[i]), "tutorrl": sc(B[i])})
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/items.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)
    with open(f"{OUT}/items.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({**{k: r[k] for k in ("Problem", "Correct Answer", "Chat A", "Chat B")},
                                "pair_id": r["META_pair_id"], "batch": r["META_batch"]}, ensure_ascii=False) + "\n")
    for fn in ("schema.json", "batch_items.json", "task_details.json", "instructions.json"):
        shutil.copy(f"{SRC}/{fn}", f"{OUT}/{fn}")
    json.dump({"source": "test problems not in key.json, seed %d" % SEED, "ours": OURS, "baseline": BASE,
               "pairs": key}, open("logs/v2/rebuttal/e4/prolific_v2_key.json", "w"), indent=1)
    print("chat endings:", collections.Counter(p[w]["end"] for p in key for w in ("ours", "tutorrl")),
          "| tutorrl:", collections.Counter(p["tutorrl"]["end"] for p in key))
    first = sum(p["ours"]["n_tutor_msgs"] <= 1 or p["tutorrl"]["n_tutor_msgs"] <= 1 for p in key)
    print(f"{len(rows)} pairs; ours on side A {sum(p['ours_side'] == 'A' for p in key)}; pairs with a first-message "
          f"quit {first}; quits ours {sum(p['ours']['quit'] for p in key)} tutorrl {sum(p['tutorrl']['quit'] for p in key)}")


if __name__ == "__main__":
    main()
