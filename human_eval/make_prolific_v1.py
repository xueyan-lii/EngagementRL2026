"""E4 round 2: the ORIGINAL 100 pairs (sample_pairs.py, seed 2027), first-message quits kept,
in the same Prolific format as make_prolific.py (plain-text maths, same intro, questions and layout).

Pairs, sides and order come from logs/v2/rebuttal/e4/key.json. Writes
  human_eval/prolific_v1/{items.jsonl, items.csv, schema.json, batch_items.json, task_details.json, instructions.json}
  logs/v2/rebuttal/e4/prolific_v1_key.json
"""
import collections
import csv
import json
import os
import shutil
import sys

sys.path.insert(0, "human_eval")
from latex_plain import plain  # noqa: E402
from make_prolific import n_tutor  # noqa: E402
from sample_pairs import BASE, OURS, load, msgs  # noqa: E402

SRC, OUT = "human_eval/prolific", "human_eval/prolific_v1"
MAX_MSGS = 15  # generation.max_turns: 15 messages = 8 tutor + 7 student turns
END = {"left": "[THE STUDENT LEFT THE CHAT HERE.]",
       "turns": "[END OF CHAT: the maximum number of turns was reached. The student stayed until the end.]",
       "tutor": "[END OF CHAT: the tutor ended the conversation. The student did not leave.]"}


def end_reason(d):
    """left: last student message is empty (the student sent <end_of_conversation>);
    turns: the dialogue hit max_turns; tutor: it stopped earlier on a tutor message, i.e. the tutor
    sent <end_of_conversation> (only TutorRL does this; all such chats are far below the token cap)."""
    if msgs(d)[1]:
        return "left"
    return "turns" if len(d["conversation"]) >= MAX_MSGS else "tutor"


def chat_text(d):
    ms, _ = msgs(d)
    lines = [("🔵 TUTOR\n" if m["r"] == "tutor" else "🟠 STUDENT\n") + plain(m["t"]) for m in ms]
    lines.append(END[end_reason(d)])
    return "\n\n".join(lines)


def main():
    A, B = load(OURS), load(BASE)
    key0 = json.load(open("logs/v2/rebuttal/e4/key.json"))
    rows, key = [], []
    for k, p in enumerate(key0["pairs"]):
        i, o = p["test_index"], p["ours_side"]
        L, R = (A[i], B[i]) if o == "A" else (B[i], A[i])
        pid = "r%03d" % (k + 1)
        rows.append({"Problem": plain(A[i]["problem"]), "Correct Answer": plain(str(A[i]["answer"])),
                     "Chat A": chat_text(L), "Chat B": chat_text(R),
                     "META_pair_id": pid, "META_batch": "ABCD"[k // 25]})
        sc = lambda d: {"engagement": d["engagement"], "learning": d["learning"],
                        "leak": any(t.get("tutor_leaked") for t in d.get("learning_turn_scores") or [] if t),
                        "quit": msgs(d)[1], "end": end_reason(d), "n_tutor_msgs": n_tutor(d)}
        key.append({"id": pid, "test_index": i, "ours_side": o, "ours": sc(A[i]), "tutorrl": sc(B[i])})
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
    json.dump({"source": "key.json (sample_pairs.py, seed 2027)", "ours": OURS, "baseline": BASE, "pairs": key},
              open("logs/v2/rebuttal/e4/prolific_v1_key.json", "w"), indent=1)
    print("chat endings:", collections.Counter(p[w]["end"] for p in key for w in ("ours", "tutorrl")),
          "| tutorrl:", collections.Counter(p["tutorrl"]["end"] for p in key))
    first = sum(p["ours"]["n_tutor_msgs"] <= 1 or p["tutorrl"]["n_tutor_msgs"] <= 1 for p in key)
    print(f"{len(rows)} pairs; ours on side A {sum(p['ours_side'] == 'A' for p in key)}; pairs with a first-message "
          f"quit {first}; quits ours {sum(p['ours']['quit'] for p in key)} tutorrl {sum(p['tutorrl']['quit'] for p in key)}")


if __name__ == "__main__":
    main()
