"""Rescore saved dialogues with the start-only and the whole-turn quit
surprisal (rerun-v2 tests B2 and B3).

For every student turn of every dialogue, rebuilds the exact prompt the
simulator was sampled from (same construction as TrainEngagementClassroom /
TrainOsimClassroom) and reads, in prefill only:

  s_start      mean per-token surprisal of the end marker at the reply's start
  logp_after   log P(marker right after the reply's own text), summed over
               separators for OSIM (None for an empty reply)
  s_turn       judge_rewards.combine_quit_surprisal(s_start, logp_after)

Quit label: the dialogue's LAST student turn, when the dialogue ended on a
student turn before the cap. Saved transcripts strip the marker, so the stored
text of that turn is exactly the text the marker followed.

Reports, per scope: AUC of -s for predicting the quit turn (B2; also split into
empty-last-turn and text-then-quit), the 5th/95th percentiles of s (B3: the new
calibration window), and for UserLM the correlation between the start and
whole-turn ENGAGEMENT rewards under the current window (B5 precondition:
> 0.99 means the change is a near no-op for UserLM).

    python utils/rescore_quit.py --simulator osim \\
        --model models/osim-8b --dialogues a_dialogues.jsonl [...] \\
        --out logs/rescore_quit_osim.json
"""
import argparse
import json
import math
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from engagement_classroom import _clean_for_userlm
from judge_rewards import (QUIT_SURPRISAL_CALIBRATION, combine_quit_surprisal)

OSIM_MARKER = "<end_of_conversation>"
USERLM_TOKEN = "<|endconversation|>"
OSIM_SEPS = ("", " ", "\n", "\n\n")
USERLM_INTENT = "You are a student trying to solve a math problem."


def auc(pos, neg):
    """P(score_pos > score_neg), ties half; scores where larger = quit."""
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2.0
        rank_sum += r * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    n1, n0 = len(pos), len(neg)
    return (rank_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def pct(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def load(paths, max_turns):
    """-> list of (problem, conversation, quit_index or None)."""
    out = []
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            conv = r["conversation"]
            n_student = sum(1 for m in conv if m["role"] == "student")
            ended_early = (conv and conv[-1]["role"] == "student"
                           and len(conv) < max_turns)
            out.append((r["problem"], conv, n_student - 1 if ended_early else None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulator", choices=["osim", "userlm"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dialogues", nargs="+", required=True)
    ap.add_argument("--persona", default="prompt_templates/personas/osim_disengaged.txt")
    ap.add_argument("--max-turns", type=int, default=15)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    osim = args.simulator == "osim"
    persona = open(args.persona).read().strip() if osim else None
    if osim:
        m_tokens = len(tok.encode(OSIM_MARKER, add_special_tokens=False))
    else:
        m_tokens = 1
        endconv_id = tok.convert_tokens_to_ids(USERLM_TOKEN)

    def messages(problem, history):
        if osim:
            msgs = [{"role": "system", "content":
                     f"{persona}\n\nThe problem you are working on:\n\n{problem}"}]
            for m in history:
                msgs.append({"role": "assistant" if m["role"] == "student" else "user",
                             "content": _clean_for_userlm(m["content"])})
        else:
            msgs = [{"role": "system", "content": USERLM_INTENT},
                    {"role": "user", "content":
                     f"Here's a problem I'm trying to solve:\n\n{problem}\n\nCan you help me?"}]
            for m in history:
                msgs.append({"role": "user" if m["role"] == "student" else "assistant",
                             "content": _clean_for_userlm(m["content"])})
        return msgs

    def prefix_ids(problem, history):
        if osim:
            text = tok.apply_chat_template(messages(problem, history), tokenize=False,
                                           add_generation_prompt=True)
            return text, None
        ids = list(tok.apply_chat_template(messages(problem, history),
                                           add_generation_prompt=True, tokenize=True))
        if tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
            ids = [tok.bos_token_id] + ids
        return None, ids

    def osim_req(prefix_text, tail):
        ids_p = tok.encode(prefix_text, add_special_tokens=False)
        ids_f = tok.encode(prefix_text + tail, add_special_tokens=False)
        cut = 0
        for a, b in zip(ids_p, ids_f):
            if a != b:
                break
            cut += 1
        return ids_f, cut

    # Build every scoring request: (turn_key, kind, ids, cut)
    data = load(args.dialogues, args.max_turns)
    reqs, turns = [], []
    for d, (problem, conv, quit_idx) in enumerate(data):
        si = -1
        for k, m in enumerate(conv):
            if m["role"] != "student":
                continue
            si += 1
            # Training-classroom transcripts keep OSIM's marker in the stored
            # turn (eval transcripts strip it); the after-reply score must be
            # read after the text the marker followed, never after the marker.
            hist = conv[:k]
            body = m["content"].split(OSIM_MARKER)[0].replace(USERLM_TOKEN, "").strip()
            key = len(turns)
            turns.append({"d": d, "i": si, "quit": si == quit_idx,
                          "empty_quit": si == quit_idx and body == ""})
            ptxt, pids = prefix_ids(problem, hist)
            if osim:
                ids, cut = osim_req(ptxt, OSIM_MARKER)
                reqs.append((key, "start", ids, cut))
                if body:
                    for sep in OSIM_SEPS:
                        ids, cut = osim_req(ptxt + body, sep + OSIM_MARKER)
                        reqs.append((key, "after", ids, cut))
            else:
                reqs.append((key, "start", pids + [endconv_id], len(pids)))
                if body:
                    b = tok.encode(body, add_special_tokens=False)
                    reqs.append((key, "after", pids + b + [endconv_id], len(pids) + len(b)))
    reqs = [r for r in reqs if len(r[2]) < args.max_model_len]
    print(f"{len(data)} dialogues, {len(turns)} student turns, {len(reqs)} prefills", flush=True)

    llm = LLM(model=args.model, max_model_len=args.max_model_len, enforce_eager=True,
              gpu_memory_utilization=0.85)
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
    outs = llm.generate([{"prompt_token_ids": r[2]} for r in reqs], sp)

    starts, afters = {}, {}
    for (key, kind, ids, cut), o in zip(reqs, outs):
        plps = o.prompt_logprobs or []
        lps = []
        for pos in range(cut, len(ids)):
            e = plps[pos].get(ids[pos]) if pos < len(plps) and plps[pos] else None
            if e is None:
                lps = None
                break
            lps.append(e.logprob)
        if not lps:
            continue
        if kind == "start":
            starts[key] = -sum(lps) / len(lps)
        else:
            afters.setdefault(key, []).append(sum(lps))

    rows = []
    for key, t in enumerate(turns):
        if key not in starts:
            continue
        la = None
        if key in afters:
            m = max(afters[key])
            la = m + math.log(sum(math.exp(x - m) for x in afters[key]))
        t.update(s_start=starts[key], logp_after=la,
                 s_turn=combine_quit_surprisal(starts[key], la, m_tokens))
        rows.append(t)

    lo, hi = QUIT_SURPRISAL_CALIBRATION[args.simulator]
    scal = lambda s: min(1.0, max(0.0, (s - lo) / (hi - lo)))
    report = {"simulator": args.simulator, "n_turns": len(rows),
              "n_quits": sum(r["quit"] for r in rows),
              "n_empty_quits": sum(r["empty_quit"] for r in rows),
              "marker_tokens": m_tokens}
    for scope in ("s_start", "s_turn"):
        neg = [-r[scope] for r in rows if not r["quit"]]
        report[scope] = {
            "auc_all": auc([-r[scope] for r in rows if r["quit"]], neg),
            "auc_empty_quits": auc([-r[scope] for r in rows if r["empty_quit"]], neg),
            "auc_text_quits": auc([-r[scope] for r in rows
                                   if r["quit"] and not r["empty_quit"]], neg),
            "p5": pct([r[scope] for r in rows], 0.05),
            "p95": pct([r[scope] for r in rows], 0.95),
        }
    es = [scal(r["s_start"]) for r in rows]
    et = [scal(r["s_turn"]) for r in rows]
    if len(rows) > 2 and st.pstdev(es) > 0 and st.pstdev(et) > 0:
        report["corr_engagement_start_vs_turn_current_window"] = st.correlation(es, et)
    report["mean_abs_engagement_change_current_window"] = (
        sum(abs(a - b) for a, b in zip(es, et)) / len(rows) if rows else None)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"report": report, "turns": rows}, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
