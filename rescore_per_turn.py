"""Per-turn rewards for already-generated dialogues, without regenerating them.

eval_judged.py judges every student turn but keeps only the dialogue means, and
it never computes the quit-surprisal engagement signal that training rewards.
This rescores its saved transcripts ({run}_dialogues.jsonl) turn by turn:

  - judged learning (solution_progress / understanding / misconception_repair,
    each 0-4) and the tutor_leaked flag -- judge_rewards.judge_dialogues, the
    same rubric and judge as training and eval;
  - judged engagement (behavioral / affective / cognitive, each 0-4);
  - quit surprisal, -log P(student walks out now | dialogue so far), scored by
    the simulator exactly as TrainEngagementClassroom / TrainOsimClassroom do
    in training (same methods, called on the saved prefix);
  - teacher truncation, re-derived by counting the tutor turn's tokens against
    generation.max_tokens_per_turn (training records vLLM's finish_reason
    instead; see --validate for how well the two agree);
  - the two reward terms and r_t = lw * learn_gated + ew * e_quit, via
    judge_rewards.per_turn_rewards, so the numbers are the training reward.

Output: one CSV row per student turn (long format, ready for a turn-indexed
plot), plus a small {cell}.summary.json.

The judge samples at the eval temperature, so re-judged dialogue means move by
roughly +-0.01 from the ones eval_judged.py reported. Dialogue files written by
eval_judged.py after it started storing per-turn scores are not re-judged: the
stored scores are used and only the quit surprisal is computed. Quit surprisal is a
greedy prefill and is deterministic up to kernel numerics.

Usage (inside the container, one GPU per process):
  python rescore_per_turn.py --simulator userlm --gpu 0 \\
      --cell pre_baseline=evals/bigmath_judged/pre_baseline_dialogues.jsonl \\
      --cell v6_learn_only=evals/bigmath_judged/v6_learn_only_dialogues.jsonl \\
      --out-dir evals/per_turn

  --validate points at TRAINING dumps (runs/<run>/dialogues/batch_*.jsonl),
  which carry the quit surprisals and truncation flags training computed, and
  reports how closely the recomputed values match them. No judge is loaded.

Model paths default to config/eval/judged.yaml (--judge-model etc. override).
"""
import argparse
import csv
import json
import logging
import math
import os
import sys
from types import SimpleNamespace

from omegaconf import OmegaConf

logger = logging.getLogger("rescore_per_turn")

LEARN_DIMS = ("solution_progress", "understanding", "misconception_repair")
ENG_DIMS = ("behavioral", "affective", "cognitive")


def _args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cell", action="append", required=True,
                   help="name=path/to/{run}_dialogues.jsonl (repeatable)")
    p.add_argument("--simulator", choices=("userlm", "osim"), required=True)
    p.add_argument("--out-dir", default="logs/per_turn")
    p.add_argument("--gpu", type=int, default=0, help="simulator GPU")
    p.add_argument("--judge-gpu", type=int, default=None,
                   help="default: same as --gpu. Give the judge its own card "
                        "for large cells: prompt_logprobs over a full vocab "
                        "leaves tens of GB cached on the simulator's card "
                        "(OSIM, ~3k turns: the co-located judge then OOMs)")
    p.add_argument("--config", default="config/eval/judged.yaml")
    p.add_argument("--sim-model", default=None,
                   help="default: judged.yaml engagement_model (UserLM); required for osim")
    p.add_argument("--sim-max-len", type=int, default=None,
                   help="default: judged.yaml engagement_model.vllm.max_length")
    p.add_argument("--judge-model", default=None)
    p.add_argument("--teacher-tokenizer", default=None,
                   help="for re-deriving truncation; default judged.yaml teacher")
    p.add_argument("--persona", default="prompt_templates/personas/osim_disengaged.txt")
    p.add_argument("--learning-weight", type=float, default=1.0)
    p.add_argument("--engagement-weight", type=float, default=0.0,
                   help="only used for the r_t column; the two terms are "
                        "written separately so any weighting can be redone")
    p.add_argument("--no-leak-gate", action="store_true")
    p.add_argument("--judge-util", type=float, default=0.40)
    p.add_argument("--sim-util", type=float, default=0.35)
    p.add_argument("--validate", action="store_true",
                   help="cells are TRAINING dumps: compare recomputed quit "
                        "surprisal / truncation to the stored ones; no judge")
    p.add_argument("--limit", type=int, default=None, help="first N dialogues only")
    return p.parse_args()


def _load_cfg(path):
    # The eval's own structured config, so defaults (judge top_p, lengths)
    # resolve exactly as they did when the dialogues were generated.
    from eval_judged import JudgedEvalConfig
    return OmegaConf.merge(OmegaConf.structured(JudgedEvalConfig), OmegaConf.load(path))


def _load_cell(path, limit):
    with open(path) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    if limit:
        rows = rows[:limit]
    # Dialogue-level outcome (walk-out or not) lives in the sibling {run}.json,
    # positionally aligned with the dialogues file.
    meta = [{} for _ in rows]
    summary_path = path.replace("_dialogues.jsonl", ".json")
    if summary_path != path and os.path.exists(summary_path):
        with open(summary_path) as f:
            per = json.load(f).get("per_dialogue", [])
        if len(per) >= len(rows):
            meta = per[:len(rows)]
        else:
            logger.warning(f"{summary_path}: {len(per)} per_dialogue rows vs "
                           f"{len(rows)} dialogues; outcome columns left blank")
    return rows, meta


def _classroom_shim(simulator, sim_model, sim_path, persona_path):
    """A Train*Classroom with only the simulator attached, so _quit_surprisals
    and the message builders run as the very same code training ran, without
    building the teacher, judge and trainer plumbing its __init__ sets up."""
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    if simulator == "osim":
        from train_osim_classroom import TrainOsimClassroom as C
    else:
        from train_engagement_classroom import TrainEngagementClassroom as C
    from engagement_classroom import END_CONV_TOKEN
    from src.utils.utils import local_model_path

    shim = object.__new__(C)
    shim.engagement_model = sim_model
    shim.engagement_tokenizer = AutoTokenizer.from_pretrained(local_model_path(sim_path))
    shim.sampling_params_quit_surprisal = SamplingParams(
        temperature=0.0, max_tokens=1, prompt_logprobs=0)
    if simulator == "osim":
        with open(persona_path) as f:
            shim.persona = f.read().strip()
    else:
        shim.endconv_id = shim.engagement_tokenizer.convert_tokens_to_ids(END_CONV_TOKEN)
    return shim


def _prefixes(rec):
    """One pseudo-conversation per student turn: the transcript up to, not
    including, that student message -- the prompt the simulator was sampled
    from, which is where training scores the surprisal."""
    conv = rec["conversation"]
    return [SimpleNamespace(problem=rec["problem"], conversation=conv[:i])
            for i, m in enumerate(conv) if m["role"] == "student"]


def _teacher_tokens(rec, tok):
    """Token count of the tutor turn that elicited each student turn."""
    conv, out, last_teacher = rec["conversation"], [], None
    for m in conv:
        if m["role"] == "teacher":
            last_teacher = m["content"]
        elif m["role"] == "student":
            out.append(len(tok.encode(last_teacher or "", add_special_tokens=False)))
    return out


def _vllm(path, gpu, util, max_len, max_num_seqs):
    from src.vllm.data_parallel_vllm import ParallelvLLMInference
    return ParallelvLLMInference(
        model_path=path, gpu_ids=[gpu], gpu_memory_utilization=util,
        max_model_len=max_len, max_num_seqs=max_num_seqs, model_save_path=None,
        load_and_unload=False, enable_sleep_mode=False, enforce_eager=True,
        use_v0=False, userlm_mode=False,
    )


def main():
    a = _args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = _load_cfg(a.config)
    cells = [c.split("=", 1) for c in a.cell]

    if a.simulator == "osim" and not a.sim_model:
        sys.exit("--sim-model is required for osim (judged.yaml's default "
                 "engagement_model is UserLM)")
    sim_path = a.sim_model or cfg.engagement_model.model_name_or_path
    judge_path = a.judge_model or cfg.judge_model.model_name_or_path
    teacher_tok_path = a.teacher_tokenizer or cfg.teacher_model.model_name_or_path
    cap = int(cfg.generation.max_tokens_per_turn)
    logger.info(f"simulator={a.simulator} ({sim_path}) judge={judge_path} "
                f"teacher_tok={teacher_tok_path} max_tokens_per_turn={cap}")

    from transformers import AutoTokenizer
    from src.utils.utils import local_model_path
    teacher_tok = AutoTokenizer.from_pretrained(local_model_path(teacher_tok_path))

    # Simulator first: a prefill-only workload, small KV footprint. Same
    # context length as training and eval (8192: UserLM's position limit).
    sim = _vllm(sim_path, a.gpu, a.sim_util,
                a.sim_max_len or int(cfg.engagement_model.vllm.max_length), 64)
    shim = _classroom_shim(a.simulator, sim, sim_path, a.persona)

    # The judge is loaded only for a cell that needs it: eval_judged.py now
    # stores its per-turn scores, and those are reused rather than re-judged.
    judge = {}

    def run_batch(messages):
        if not judge:
            from vllm import SamplingParams
            jv = cfg.judge_model.vllm
            g = a.gpu if a.judge_gpu is None else a.judge_gpu
            judge["m"] = _vllm(judge_path, g, a.judge_util,
                               int(jv.max_length), int(jv.max_num_seqs))
            judge["sp"] = SamplingParams(
                temperature=jv.temperature, top_p=jv.top_p,
                max_tokens=cfg.generation.max_tokens_per_judge_attempt)
        return [o.outputs[0].text for o in judge["m"].run_batch(messages, judge["sp"])]

    from judge_rewards import (judge_dialogues, learning_scalar, per_turn_rewards,
                               quit_surprisal_scalar, set_quit_surprisal_calibration)
    # As train_server.py does: the [0,1] rescaling window is per simulator, and
    # the module default is OSIM's -- left there, every UserLM turn clips to 1.
    lo, hi = set_quit_surprisal_calibration(a.simulator)
    logger.info(f"quit-surprisal window ({a.simulator}): p5={lo} p95={hi}")

    os.makedirs(a.out_dir, exist_ok=True)
    for name, path in cells:
        if not a.validate and os.path.exists(os.path.join(a.out_dir, f"{name}.summary.json")):
            logger.info(f"[{name}] already done, skipping")
            continue
        logger.info(f"[{name}] {path}")
        rows, meta = _load_cell(path, a.limit)

        # ---- quit surprisal: one prefill per student turn ----------------
        flat, owner = [], []
        for di, r in enumerate(rows):
            for p in _prefixes(r):
                flat.append(p)
                owner.append(di)
        qs_flat = shim._quit_surprisals(flat) if flat else []
        qs = [[] for _ in rows]
        for di, s in zip(owner, qs_flat):
            qs[di].append(s)
        ttoks = [_teacher_tokens(r, teacher_tok) for r in rows]
        trunc = [[n >= cap for n in t] for t in ttoks]

        if a.validate:
            _report_validation(name, rows, qs, ttoks, trunc, a.out_dir)
            continue

        # ---- judge: both rubrics, every student turn ---------------------
        if all("turn_scores" in r and "learning_turn_scores" in r for r in rows):
            logger.info(f"[{name}] reusing the eval's stored per-turn judge scores")
            turn_scores = [r["turn_scores"] for r in rows]
            learn_scores = [r["learning_turn_scores"] for r in rows]
        else:
            turn_scores, learn_scores = judge_dialogues(
                run_batch, [r["conversation"] for r in rows],
                [r["problem"] for r in rows], [r["answer"] for r in rows])

        # ---- assemble ----------------------------------------------------
        out_csv = os.path.join(a.out_dir, f"{name}.csv")
        fields = ["cell", "dialogue", "turn", "n_turns", "is_last_turn",
                  "dialogue_disengaged", "disengage_reason",
                  "quit_surprisal", "e_quit",
                  *ENG_DIMS, "e_judged", *LEARN_DIMS, "learning",
                  "tutor_leaked", "leaked_so_far", "role_drift",
                  "teacher_tokens", "teacher_truncated",
                  "r_learning", "r_engagement", "r_t"]
        n_rows = 0
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for di, r in enumerate(rows):
                ts, ls, q, tr = turn_scores[di], learn_scores[di], qs[di], trunc[di]
                kw = dict(quit_surprisals=q, teacher_truncated=tr,
                          leak_gate=not a.no_leak_gate)
                # per_turn_rewards is linear in the weights, so the two terms
                # come out exactly by switching one weight off at a time.
                r_l = per_turn_rewards(ts, ls, 1.0, 0.0, **kw)
                r_e = per_turn_rewards(ts, ls, 0.0, 1.0, **kw)
                leaked = False
                n = len(ts)
                for t in range(n):
                    t_s, l_s = ts[t], (ls[t] if t < len(ls) else {}) or {}
                    leaked = leaked or bool(l_s.get("tutor_leaked", False))
                    eng_ok = all(d in t_s for d in ENG_DIMS)
                    lrn_ok = all(d in l_s for d in LEARN_DIMS)
                    w.writerow({
                        "cell": name, "dialogue": di, "turn": t + 1, "n_turns": n,
                        "is_last_turn": int(t == n - 1),
                        "dialogue_disengaged": _int(meta[di].get("disengaged")),
                        "disengage_reason": meta[di].get("disengage_reason") or "",
                        "quit_surprisal": _f(q[t] if t < len(q) else None),
                        "e_quit": _f(quit_surprisal_scalar(q[t] if t < len(q) else None)),
                        **{d: (t_s[d] if eng_ok else "") for d in ENG_DIMS},
                        "e_judged": _f(sum(t_s[d] for d in ENG_DIMS) / 12.0) if eng_ok else "",
                        **{d: (l_s[d] if lrn_ok else "") for d in LEARN_DIMS},
                        "learning": _f(learning_scalar(l_s)) if lrn_ok else "",
                        "tutor_leaked": int(bool(l_s.get("tutor_leaked", False))),
                        "leaked_so_far": int(leaked),
                        "role_drift": int(bool(t_s.get("role_drift", False))),
                        "teacher_tokens": ttoks[di][t] if t < len(ttoks[di]) else "",
                        "teacher_truncated": int(tr[t]) if t < len(tr) else "",
                        "r_learning": _f(r_l[t]), "r_engagement": _f(r_e[t]),
                        "r_t": _f(a.learning_weight * r_l[t]
                                  + a.engagement_weight * r_e[t]),
                    })
                    n_rows += 1
        _write_summary(name, path, out_csv, rows, turn_scores, learn_scores,
                       qs, trunc, a, n_rows)

    # vLLM's teardown can hang in join() (see eval_judged.py); everything is
    # on disk by now.
    sys.stdout.flush()
    os._exit(0)


def _f(x):
    return "" if x is None else round(float(x), 6)


def _int(x):
    return "" if x is None else int(bool(x))


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def _write_summary(name, path, out_csv, rows, turn_scores, learn_scores, qs,
                   trunc, a, n_rows):
    from judge_rewards import learning_scalar, quit_surprisal_scalar
    per_turn = {}
    max_t = max((len(t) for t in turn_scores), default=0)
    for t in range(max_t):
        alive = [di for di in range(len(rows)) if t < len(turn_scores[di])]
        per_turn[t + 1] = {
            "n_dialogues": len(alive),
            "learning": _mean([learning_scalar(learn_scores[di][t])
                               for di in alive if learn_scores[di][t]]),
            "e_quit": _mean([quit_surprisal_scalar(qs[di][t])
                             for di in alive if t < len(qs[di])]),
            "e_judged": _mean([sum(turn_scores[di][t].get(d, 0) for d in ENG_DIMS) / 12.0
                               for di in alive
                               if all(d in turn_scores[di][t] for d in ENG_DIMS)]),
            "truncated_rate": _mean([float(trunc[di][t]) for di in alive
                                     if t < len(trunc[di])]),
        }
    summ = {"cell": name, "source": path, "csv": out_csv, "n_dialogues": len(rows),
            "n_turn_rows": n_rows, "simulator": a.simulator,
            "learning_weight": a.learning_weight,
            "engagement_weight": a.engagement_weight,
            "leak_gate": not a.no_leak_gate, "per_turn_means": per_turn}
    with open(os.path.join(a.out_dir, f"{name}.summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    logger.info(f"[{name}] {len(rows)} dialogues, {n_rows} turn rows -> {out_csv}")
    for t, v in per_turn.items():
        logger.info(f"  turn {t}: n={v['n_dialogues']:4d} learn={v['learning']:.3f} "
                    f"e_quit={v['e_quit']:.3f} e_judged={v['e_judged']:.3f} "
                    f"trunc={v['truncated_rate']:.3f}")


def _report_validation(name, rows, qs, ttoks, trunc, out_dir):
    """Recomputed vs stored, on training dumps that recorded both."""
    pairs, tpairs, tokpairs, misaligned = [], [], [], 0
    for r, q, tt, tr in zip(rows, qs, ttoks, trunc):
        sq = r.get("quit_surprisals") or []
        st = r.get("teacher_truncated") or []
        stok = r.get("teacher_turn_tokens") or []
        if len(sq) != len(q):
            misaligned += 1
        pairs += [(a, b) for a, b in zip(sq, q) if a is not None and b is not None]
        tpairs += list(zip(st, tr))
        tokpairs += list(zip(stok, tt))
    d = [abs(a - b) for a, b in pairs]
    ma = _mean([a for a, _ in pairs]); mb = _mean([b for _, b in pairs])
    cov = sum((a - ma) * (b - mb) for a, b in pairs)
    va = sum((a - ma) ** 2 for a, _ in pairs); vb = sum((b - mb) ** 2 for _, b in pairs)
    corr = cov / math.sqrt(va * vb) if va and vb else float("nan")
    agree = _mean([float(bool(a) == bool(b)) for a, b in tpairs])
    tp = sum(1 for a, b in tpairs if a and b); fn = sum(1 for a, b in tpairs if a and not b)
    fp = sum(1 for a, b in tpairs if b and not a)
    tokd = _mean([abs(a - b) for a, b in tokpairs])
    res = {"cell": name, "n_dialogues": len(rows), "n_turns": len(pairs),
           "turn_count_mismatches": misaligned,
           "surprisal_corr": corr, "surprisal_mean_abs_diff": _mean(d),
           "surprisal_max_abs_diff": max(d) if d else None,
           "stored_mean": ma, "recomputed_mean": mb,
           "truncation_agreement": agree, "truncation_tp": tp,
           "truncation_missed": fn, "truncation_false_pos": fp,
           "teacher_token_mean_abs_diff": tokd}
    with open(os.path.join(out_dir, f"{name}.validation.json"), "w") as f:
        json.dump(res, f, indent=1)
    logger.info(f"[{name}] VALIDATION {json.dumps(res)}")


if __name__ == "__main__":
    main()
