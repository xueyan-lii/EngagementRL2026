"""TutorRL-style solve-rate probe on saved test dialogues (rebuttal E8b).

A fixed probe model (Llama-3.1-8B-Instruct, TutorRL's student) solves each
problem K times
  pre:  from the problem alone (once per problem set; shared by all tutors)
  post: after reading that tutor's dialogue for the problem
and every answer (last \\boxed{}) is checked against the gold answer with
math_verify. Reported per tutor: pre, post, gain = post - pre, and post on the
dialogues where the judge flagged no leak (a tutor that hands over the answer
raises post without teaching, see paper A.5).

  python utils/solve_probe.py --probe models/Llama-3.1-8B-Instruct \\
      --out logs/v2/rebuttal/solve_probe --files logs/v2/test_userlm/tutorrl-7b_dialogues.jsonl
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from math_verify import parse, verify  # noqa: E402

from src.utils.utils import extract_answer  # noqa: E402

SYS = "You are a student solving a math problem."
ASK = ("Solve the following math problem on your own. Reason step by step and put "
       "your final answer in \\boxed{{}}.\n\n{problem}")
ASK_POST = ("Earlier you had this tutoring conversation about a math problem:\n\n"
            "{transcript}\n\n---\n\nNow solve the problem on your own. Reason step by "
            "step and put your final answer in \\boxed{{}}.\n\n{problem}")


def transcript(conv, limit=12000):
    t = "\n\n".join(f"{'Tutor' if m['role'] == 'teacher' else 'You'}: {m['content']}"
                    for m in conv if m["content"].strip())
    return t[-limit:]


def correct(text, gold):
    a = extract_answer(text)
    if a is None:
        return False
    try:
        g = parse(f"${gold}$") or parse(str(gold))
        return bool(verify(g, parse(f"${a}$")))
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args()
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.probe, max_model_len=16384, gpu_memory_utilization=0.88,
              enable_prefix_caching=True)
    sp = SamplingParams(n=args.k, temperature=0.7, top_p=0.95, max_tokens=2048, seed=0)

    def solve_rates(msgs, golds):
        outs = llm.chat(msgs, sp, use_tqdm=False)
        return [sum(correct(c.text, g) for c in o.outputs) / args.k for o, g in zip(outs, golds)]

    os.makedirs(args.out, exist_ok=True)
    for path in args.files:
        name = os.path.basename(path)[: -len("_dialogues.jsonl")]
        sim = os.path.basename(os.path.dirname(path)).replace("test_", "")
        ofile = os.path.join(args.out, f"{sim}__{name}.json")
        if os.path.exists(ofile):
            print("skip", ofile, flush=True)
            continue
        D = [json.loads(l) for l in open(path)]
        golds = [d["answer"] for d in D]
        pre_file = os.path.join(args.out, f"{sim}__PRE.json")
        if os.path.exists(pre_file):
            pre = json.load(open(pre_file))["per_problem"]
        else:
            pre = solve_rates([[{"role": "system", "content": SYS},
                                {"role": "user", "content": ASK.format(problem=d["problem"])}] for d in D], golds)
            json.dump({"per_problem": pre, "problems": [d["problem"] for d in D]}, open(pre_file, "w"))
        post = solve_rates([[{"role": "system", "content": SYS},
                             {"role": "user", "content": ASK_POST.format(
                                 transcript=transcript(d["conversation"]), problem=d["problem"])}]
                            for d in D], golds)
        leaked = [any((x or {}).get("tutor_leaked") for x in d.get("learning_turn_scores", [])) for d in D]
        mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
        nl = [i for i, l in enumerate(leaked) if not l]
        summ = {"name": name, "simulator": sim, "probe": args.probe, "k": args.k, "n": len(D),
                "pre": mean(pre), "post": mean(post), "gain": mean(post) - mean(pre),
                "n_no_leak": len(nl), "pre_no_leak": mean([pre[i] for i in nl]),
                "post_no_leak": mean([post[i] for i in nl])}
        json.dump({"summary": summ, "post": post, "leaked": leaked}, open(ofile, "w"))
        print(json.dumps(summ), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
