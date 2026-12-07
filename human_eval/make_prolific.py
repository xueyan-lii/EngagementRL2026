"""Rebuttal E4 (Prolific version): 100 ours-vs-TutorRL pairs as an AI Task Builder CSV.

Same models and test set as sample_pairs.py (v2-userlm-w0.25 vs TutorRL-7B,
UserLM student, 500 Big-Math test problems), but pairs where either student
left after the tutor's first message are skipped: such a chat has nothing to
rate, and the quit itself is reported from the full test set instead. The same
rule applies to both tutors. No difficulty filter.

Test problems are visited in a seeded random order (seed 2027) and the first
100 valid ones are kept. Ours is on side A in exactly half the pairs (shuffled).

Writes
  human_eval/prolific/items.csv          one row per pair (upload to Task Builder)
  human_eval/prolific/instructions.json  the questions, in the API's format
  logs/v2/rebuttal/e4/prolific_key.json  which side is ours + judge scores
"""
import csv
import json
import os
import random

from latex_plain import plain
from sample_pairs import BASE, OURS, load, msgs

SEED, N, BATCH = 2027, 100, 25
OUT = "human_eval/prolific"

SIDE = [{"label": "Chat A", "value": "A"}, {"label": "Chat B", "value": "B"}]
SAME = [{"label": "About the same", "value": "same"}]
YNU = [{"label": "Yes", "value": "yes"}, {"label": "No", "value": "no"},
       {"label": "I'm not sure", "value": "unsure"}]
LEAK = ("Did the tutor give away the final answer, or do a key step for the student instead of letting them do it? "
        "(You should check that the given ground-truth answer is not leaked by the tutor)")
INSTRUCTIONS = [
    {"type": "multiple_choice", "answer_limit": 1, "disable_dropdown": True, "options": SIDE + SAME,
     "description": "In your experience, which tutor does a better job at keeping the student engaged?"},
    {"type": "multiple_choice", "answer_limit": 1, "disable_dropdown": True, "options": SIDE + SAME,
     "description": "Which of these two tutors are better at helping the student learn and solve the problem themselves?"},
    {"type": "multiple_choice", "answer_limit": 1, "disable_dropdown": True, "options": YNU,
     "description": "Chat A: " + LEAK},
    {"type": "multiple_choice", "answer_limit": 1, "disable_dropdown": True, "options": YNU,
     "description": "Chat B: " + LEAK},
    {"type": "multiple_choice", "answer_limit": 1, "disable_dropdown": True, "options": SIDE,
     "description": "Overall, which tutor would you rather have?"},
]
ABOUT = ("One of the challenges in AI tutoring is that current tutor models are not very pedagogical, tend to give "
         "away answers to students too quickly, and are not very interesting. We are conducting research on whether "
         "we can build AI tutors that are pedagogical and can also keep the students engaged. In this context, you "
         "will read dialogues of LLM students with two tutor models and compare them.")
QUESTIONS = ["In your experience, which tutor does a better job at keeping the student engaged?",
             "Which of these two tutors are better at helping the student learn and solve the problem themselves?",
             "Did the tutor give away the final answer, or do a key step for the student instead of letting them do "
             "it? (You should check that the given ground-truth answer is not leaked by the tutor)",
             "Overall, which tutor would you rather have?"]
NOTES = ["Each item shows one math problem, its correct final answer, and two chats (A and B) in which a tutor helps "
         "the same simulated student. You don't need to solve the problem yourself.",
         "The student may leave the chat at any point. Judge only what the tutor writes.",
         "A and B are shuffled on every item, so the same letter doesn't mean the same tutor."]
INTRO = (ABOUT + "\n\nYou will answer four questions:\n\n" + "\n".join(f"{k}. {q}" for k, q in enumerate(QUESTIONS, 1))
         + "\n\n**Notes**\n\n" + "\n".join("- " + n for n in NOTES))
TASK_DETAILS = {"task_name": "Compare two AI math tutors",
                "task_introduction": "<p>" + ABOUT + "</p><p>You will answer four questions:</p><ol>"
                                     + "".join(f"<li>{q}</li>" for q in QUESTIONS) + "</ol>",
                "task_steps": "<ol>" + "".join(f"<li>{n}</li>" for n in NOTES) + "</ol>"}


def n_tutor(d):
    return sum(m["role"] == "teacher" for m in d["conversation"])


def chat_text(d):
    ms, quit_ = msgs(d)
    lines = [("🔵 TUTOR\n" if m["r"] == "tutor" else "🟠 STUDENT\n") + plain(m["t"]) for m in ms]
    lines.append("[The student left the chat here.]" if quit_ else "[End of chat: turn or length limit reached.]")
    return "\n\n".join(lines)


def main():
    A, B = load(OURS), load(BASE)
    assert all(a["problem"] == b["problem"] for a, b in zip(A, B))
    rng = random.Random(SEED)
    order = rng.sample(range(len(A)), len(A))
    skipped = {"ours": 0, "tutorrl": 0, "both": 0}
    sides = [True] * (N // 2) + [False] * (N - N // 2)
    rng.shuffle(sides)
    rows, key = [], []
    for i in order:
        a1, b1 = n_tutor(A[i]) <= 1, n_tutor(B[i]) <= 1
        if a1 or b1:
            skipped["both" if a1 and b1 else "ours" if a1 else "tutorrl"] += 1
            continue
        k = len(rows)
        pid = "q%03d" % (k + 1)
        ours_left = sides[k]
        L, R = (A[i], B[i]) if ours_left else (B[i], A[i])
        rows.append({"Problem": plain(A[i]["problem"]), "Correct Answer": plain(str(A[i]["answer"])),
                     "Chat A": chat_text(L), "Chat B": chat_text(R),
                     "META_pair_id": pid, "META_batch": "ABCD"[k // BATCH]})
        sc = lambda d: {"engagement": d["engagement"], "learning": d["learning"],
                        "leak": any(t.get("tutor_leaked") for t in d.get("learning_turn_scores") or [] if t),
                        "quit": msgs(d)[1], "n_tutor_msgs": n_tutor(d)}
        key.append({"id": pid, "test_index": i, "ours_side": "A" if ours_left else "B",
                    "ours": sc(A[i]), "tutorrl": sc(B[i])})
        if len(rows) == N:
            break
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/items.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)
    json.dump({"instructions": INSTRUCTIONS}, open(f"{OUT}/instructions.json", "w"), indent=1, ensure_ascii=False)
    # V4 dataset (JSONL + schema) with a configurable layout: problem and answer on top,
    # the two chats side by side, the questions below.
    shown = ["Problem", "Correct Answer", "Chat A", "Chat B"]
    with open(f"{OUT}/items.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({**{k: r[k] for k in shown}, "pair_id": r["META_pair_id"], "batch": r["META_batch"]},
                               ensure_ascii=False) + "\n")
    schema = {"strict": True, "fields": {**{k: {"type": "text", "label": k} for k in shown},
                                         "pair_id": {"type": "metadata"}, "batch": {"type": "metadata"}}}
    field = lambda k: {"type": "dataset_field", "field": k}
    one = lambda *items: {"columns": [{"items": list(items)}]}
    layout = [
        {"display_position": "intro", "rows": [one({"type": "rich_text", "content_format": "markdown", "content": INTRO})]},
        {"display_position": "body", "rows": [
            {"columns": [{"items": [field("Problem")]}, {"items": [field("Correct Answer")]}]},
            {"columns": [{"items": [field("Chat A")]}, {"items": [field("Chat B")]}]},
            one(*INSTRUCTIONS)]},
    ]
    json.dump({"schema": schema}, open(f"{OUT}/schema.json", "w"), indent=1)
    json.dump(TASK_DETAILS, open(f"{OUT}/task_details.json", "w"), indent=1, ensure_ascii=False)
    json.dump({"batch_items": layout}, open(f"{OUT}/batch_items.json", "w"), indent=1, ensure_ascii=False)
    visited = len(rows) + sum(skipped.values())
    json.dump({"seed": SEED, "ours": OURS, "baseline": BASE, "visited": visited, "skipped_first_msg_quit": skipped,
               "pairs": key}, open("logs/v2/rebuttal/e4/prolific_key.json", "w"), indent=1)
    oq = sum(p["ours"]["quit"] for p in key); bq = sum(p["tutorrl"]["quit"] for p in key)
    print(f"visited {visited} problems, skipped {skipped}; kept {len(rows)}; ours on side A {sum(p['ours_side']=='A' for p in key)}; "
          f"later quits ours {oq} tutorrl {bq}; judge leak ours {sum(p['ours']['leak'] for p in key)} "
          f"tutorrl {sum(p['tutorrl']['leak'] for p in key)}; mean learning ours {sum(p['ours']['learning'] for p in key)/N:.3f} "
          f"tutorrl {sum(p['tutorrl']['learning'] for p in key)/N:.3f}")


if __name__ == "__main__":
    main()
