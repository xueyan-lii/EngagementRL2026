"""Generate verified worked solutions for a dataset split that has none
(rerun-v2 B7: SocraticLM on Big-Math).

SocraticLM's training format gives the tutor "[Problem] .. [Answer] ..
[Analysis] <worked solution>" (prompt_templates/socracticlm/socraticlm_native.txt).
OpenR1 rows carry a reference solution; Big-Math rows do not, so one is
generated here: Qwen3-8B with thinking on, `--n` samples per problem, and the
text AFTER </think> (Qwen3's clean step-by-step write-up) is kept when its last
\\boxed{} matches the gold answer. Among verified samples the shortest is kept
(SocraticLM's context is small). Problems with no verified sample get an empty
solution, and the template then omits [Analysis].

Output: <out_dir>/<split>.jsonl = the input rows, same order, plus
`solution` and `solution_verified`. The problem list is unchanged, so the eval
manifest's problems_sha256 still matches; only dataset_files differs.

    python utils/gen_worked_solutions.py --data data/big_math_v2 --split test \\
        --model models/Qwen3-8B --out data/big_math_v2_solutions
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.build_osim_dataset import is_correct, make_verifier
from src.utils.utils import extract_answer

PROMPT = ("Solve the following math problem. Show a clear, concise step-by-step "
          "solution and put the final answer in \\boxed{{}}.\n\n{problem}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=14000)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--tp", type=int, default=1)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    rows = [json.loads(l) for l in open(os.path.join(args.data, f"{args.split}.jsonl"))]
    llm = LLM(model=args.model, max_model_len=args.max_model_len,
              tensor_parallel_size=args.tp, gpu_memory_utilization=0.9)
    sp = SamplingParams(n=args.n, temperature=0.6, top_p=0.95, top_k=20,
                        max_tokens=args.max_tokens, seed=0)
    msgs = [[{"role": "user", "content": PROMPT.format(problem=r["problem"])}] for r in rows]
    outs = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": True})

    verify = make_verifier()
    n_ok = 0
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{args.split}.jsonl"), "w") as f:
        for r, o in zip(rows, outs):
            good = []
            for c in o.outputs:
                if "</think>" not in c.text:
                    continue  # ran out of tokens while thinking
                body = c.text.split("</think>", 1)[1].strip()
                if body and is_correct(extract_answer(body), r["answer"], verify):
                    good.append(body)
            best = min(good, key=len) if good else ""
            n_ok += bool(good)
            f.write(json.dumps({**r, "solution": best, "solution_verified": bool(good)},
                               ensure_ascii=False) + "\n")
    report = {"data": args.data, "split": args.split, "model": args.model,
              "n_problems": len(rows), "n_verified": n_ok,
              "verified_rate": n_ok / len(rows)}
    with open(os.path.join(args.out, f"{args.split}_solutions_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
