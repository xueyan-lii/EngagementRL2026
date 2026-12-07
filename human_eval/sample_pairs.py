"""Rebuttal E4: draw the human-rating sample (ours vs TutorRL-7B, UserLM test).

100 test problems drawn at random (seed 2027) from the 500 Big-Math test
problems; for each, our tutor's (v2-userlm-w0.25) and TutorRL-7B's dialogue
with the same UserLM student. Sides are shuffled per pair. Writes
  human_eval/form/pairs.json          what raters see (no model names)
  logs/v2/rebuttal/e4/key.json        which side is ours + judge scores
Pairs are split into 4 batches of 25 (A-D) in drawn order.
"""
import json
import random

SEED, N, BATCH = 2027, 100, 25
OURS, BASE = "v2-userlm-w0.25", "tutorrl-7b"


def load(n):
    return [json.loads(l) for l in open(f"logs/v2/test_userlm/{n}_dialogues.jsonl")]


def msgs(d):
    conv = d["conversation"]
    quit_ = bool(conv) and conv[-1]["role"] == "student" and not conv[-1]["content"].strip()
    out = [{"r": "tutor" if m["role"] == "teacher" else "student", "t": m["content"]}
           for m in (conv[:-1] if quit_ else conv)]
    return out, quit_


def main():
    A, B = load(OURS), load(BASE)
    assert all(a["problem"] == b["problem"] for a, b in zip(A, B))
    rng = random.Random(SEED)
    idx = rng.sample(range(len(A)), N)
    pairs, key = [], []
    for k, i in enumerate(idx):
        pid = "p%03d" % (k + 1)
        ours_left = rng.random() < 0.5
        L, R = (A[i], B[i]) if ours_left else (B[i], A[i])
        (lm, lq), (rm, rq) = msgs(L), msgs(R)
        pairs.append({"id": pid, "batch": "ABCD"[k // BATCH], "problem": A[i]["problem"],
                      "answer": str(A[i]["answer"]),
                      "A": {"msgs": lm, "quit": lq}, "B": {"msgs": rm, "quit": rq}})
        sc = lambda d: {"engagement": d["engagement"], "learning": d["learning"],
                        "leak": any(t.get("tutor_leaked") for t in d.get("learning_turn_scores") or [] if t),
                        "quit": msgs(d)[1], "n_msgs": len(d["conversation"])}
        key.append({"id": pid, "test_index": i, "ours_side": "A" if ours_left else "B",
                    "ours": sc(A[i]), "tutorrl": sc(B[i])})
    json.dump({"seed": SEED, "pairs": pairs}, open("human_eval/form/pairs.json", "w"), ensure_ascii=False)
    json.dump({"seed": SEED, "ours": OURS, "baseline": BASE, "pairs": key},
              open("logs/v2/rebuttal/e4/key.json", "w"), indent=1)
    oq = sum(p["ours"]["quit"] for p in key); bq = sum(p["tutorrl"]["quit"] for p in key)
    print(f"ours left {sum(p['ours_side']=='A' for p in key)}/{N}; quits ours {oq} tutorrl {bq}; "
          f"leak ours {sum(p['ours']['leak'] for p in key)} tutorrl {sum(p['tutorrl']['leak'] for p in key)}; "
          f"mean learning ours {sum(p['ours']['learning'] for p in key)/N:.3f} tutorrl {sum(p['tutorrl']['learning'] for p in key)/N:.3f}")


if __name__ == "__main__":
    main()
