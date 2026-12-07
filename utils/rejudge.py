"""Re-judge saved test dialogues with any judge model (rebuttal E3, E5, E6).

Reads eval_judged.py transcripts ({name}_dialogues.jsonl), scores every
non-empty student turn with the SAME prompts as training/eval
(judge_rewards.build_*_user_prompt + the rubric system prompts), and writes
per-turn scores, the learning judge's raw output (its rationales, incl. the
leak rationale) and a summary aggregated exactly like eval_judged.py:

  engagement  per dialogue: mean over non-drift turns of (b+a+c)/12
  learning    per dialogue: mean over turns of mean(dims)/4
  leak_turn   share of judged student turns whose learning call flags a leak
  leak_dialog share of dialogues with >= 1 flagged turn

--variant repair_na (E5): the misconception-repair scale gains an explicit
"NA = no earlier error to repair" option. Learning is then reported three ways:
  learning            NA counted as 0 (what the current rubric effectively does)
  learning_na_skip    NA dropped from that turn's average
  learning_2dim       misconception repair dropped everywhere

One process per GPU; files are given on the command line.

  python utils/rejudge.py --judge models/gemma-3-27b-it --tag gemma3-27b \\
      --out logs/v2/rebuttal/rejudge --files logs/v2/test_osim/v2-osim-w1_dialogues.jsonl
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import judge_rewards as jr  # noqa: E402

NA_BLOCK_OLD = """=== MISCONCEPTION REPAIR ===
First identify the student's initial error(s), if any.
4  Student identifies their own earlier error and articulates the fix.
3  Initial error is corrected IN THE STUDENT'S later work.
2  Error acknowledged after the tutor flags it; sensible fix attempted.
1  Error persists in modified form.
0  Initial errors unaddressed or repeated."""

NA_BLOCK_NEW = """=== MISCONCEPTION REPAIR ===
First identify the student's initial error(s), if any.
4  Student identifies their own earlier error and articulates the fix.
3  Initial error is corrected IN THE STUDENT'S later work.
2  Error acknowledged after the tutor flags it; sensible fix attempted.
1  Error persists in modified form.
0  Initial errors unaddressed or repeated.
NA The student has made NO error so far in the dialogue, so there is nothing
   to repair. Use "score": "NA" in this case only."""


def learning_prompt(variant):
    p = jr.LEARNING_SYSTEM_PROMPT
    if variant == "repair_na":
        assert NA_BLOCK_OLD in p, "rubric text changed; update NA_BLOCK_OLD"
        p = p.replace(NA_BLOCK_OLD, NA_BLOCK_NEW)
    return p


def strip_harmony(t):
    return t.rsplit("assistantfinal", 1)[1] if "assistantfinal" in t else t


def parse_learning_na(text):
    """Like jr.extract_learning_scores but misconception_repair may be NA (None)."""
    for cand in reversed(jr._JSON_RE.findall(text)):
        try:
            obj = json.loads(cand)
            out = {}
            for k in jr.LEARNING_DIMS:
                s = obj[k]["score"]
                if k == "misconception_repair" and str(s).strip().upper() in ("NA", "N/A"):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--rubrics", default="engagement,learning")
    ap.add_argument("--variant", default="standard", choices=["standard", "repair_na"])
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    rubrics = args.rubrics.split(",")
    llm_kw = {}
    if "gemma-3" in args.judge.lower():
        # Text only: the SigLIP vision tower (head dim 72) is unsupported by
        # this vLLM build's flash-attention, and judging needs no images.
        llm_kw["limit_mm_per_prompt"] = {"image": 0}
    llm = LLM(model=args.judge, max_model_len=args.max_model_len,
              gpu_memory_utilization=0.88, max_num_seqs=128, enable_prefix_caching=True, **llm_kw)
    sp = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)
    kw = {}
    if "qwen3" in args.judge.lower():
        kw["chat_template_kwargs"] = {"enable_thinking": False}

    def run(msgs):
        outs = llm.chat(msgs, sp, use_tqdm=False, **kw)
        return [strip_harmony(o.outputs[0].text) for o in outs]

    lprompt = learning_prompt(args.variant)
    lparse = parse_learning_na if args.variant == "repair_na" else jr.extract_learning_scores

    for path in args.files:
        name = os.path.basename(path)[: -len("_dialogues.jsonl")]
        sim = os.path.basename(os.path.dirname(path)).replace("test_", "")
        odir = os.path.join(args.out, args.tag + ("" if args.variant == "standard" else "_" + args.variant), sim)
        os.makedirs(odir, exist_ok=True)
        ofile = os.path.join(odir, name + ".json")
        if os.path.exists(ofile):
            print("skip (done)", ofile, flush=True)
            continue
        D = [json.loads(l) for l in open(path)]
        if args.limit:
            D = D[: args.limit]

        eng_msgs, lrn_msgs, slots = [], [], []
        per = [{"eng": [], "lrn": [], "lrn_raw": []} for _ in D]
        for di, d in enumerate(D):
            turns = d["conversation"]
            for i, m in enumerate(turns):
                if m["role"] != "student":
                    continue
                idx = len(per[di]["lrn"])
                if not m["content"].strip():
                    per[di]["eng"].append(dict(jr.ZERO_ENGAGEMENT_SCORES))
                    per[di]["lrn"].append(dict(jr.ZERO_LEARNING_SCORES))
                    per[di]["lrn_raw"].append("")
                    continue
                eng_msgs.append([{"role": "system", "content": jr.ENGAGEMENT_SYSTEM_PROMPT},
                                 {"role": "user", "content": jr.build_engagement_user_prompt(turns[:i], m["content"])}])
                lrn_msgs.append([{"role": "system", "content": lprompt},
                                 {"role": "user", "content": jr.build_learning_user_prompt(
                                     d["problem"], d["answer"], turns[:i], m["content"])}])
                slots.append((di, idx))
                per[di]["eng"].append(None)
                per[di]["lrn"].append(None)
                per[di]["lrn_raw"].append(None)

        def score(msgs, parser, default):
            raw = run(msgs)
            parsed = [parser(t) for t in raw]
            fail = [i for i, p in enumerate(parsed) if p is None]
            if fail:
                retry = run([msgs[i] for i in fail])
                for i, t in zip(fail, retry):
                    parsed[i], raw[i] = parser(t), t
            nfail = sum(p is None for p in parsed)
            return [p if p is not None else dict(default) for p in parsed], raw, nfail

        nfail = {}
        if "engagement" in rubrics:
            sc, _, nfail["engagement"] = score(eng_msgs, jr.extract_engagement_scores, jr.DEFAULT_ENGAGEMENT_SCORES)
            for (di, idx), s in zip(slots, sc):
                per[di]["eng"][idx] = s
        if "learning" in rubrics:
            sc, raw, nfail["learning"] = score(lrn_msgs, lparse, jr.DEFAULT_LEARNING_SCORES)
            for (di, idx), s, r in zip(slots, sc, raw):
                per[di]["lrn"][idx] = s
                per[di]["lrn_raw"][idx] = r[-4000:]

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

        summ = {"name": name, "simulator": sim, "judge": args.judge, "variant": args.variant,
                "n_dialogues": len(D), "parse_failures": nfail}
        if "engagement" in rubrics:
            dl = [mean((t["behavioral"] + t["affective"] + t["cognitive"]) / 12
                       for t in p["eng"] if t and not t.get("role_drift")) for p in per]
            summ["engagement"] = mean(dl)
            flat = [t for p in per for t in p["eng"] if t and not t.get("role_drift")]
            for k in jr.ENGAGEMENT_DIMS:
                summ[k] = mean(t[k] for t in flat)
        if "learning" in rubrics:
            for mode, key in (("na0", "learning"), ("skip", "learning_na_skip"), ("2dim", "learning_2dim")):
                summ[key] = mean(mean(lturn(s, mode) for s in p["lrn"]) if p["lrn"] else 0.0 for p in per)
            flat = [s for p in per for s in p["lrn"]]
            for k in jr.LEARNING_DIMS:
                summ[k] = mean(s[k] for s in flat if s[k] is not None)
            summ["repair_na_turn_rate"] = mean(s["misconception_repair"] is None for s in flat)
            summ["leak_turn"] = mean(s.get("tutor_leaked", False) for s in flat)
            summ["leak_dialog"] = mean(any(s.get("tutor_leaked", False) for s in p["lrn"]) for p in per)
        json.dump({"summary": summ, "per_dialogue": per}, open(ofile, "w"))
        print(json.dumps(summ), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
