"""Policy-free rollouts with the TRAINING classroom and reward (rerun-v2
tests B1 and B3). No trainer, no server: the classroom is built exactly as
train_server.py builds it from a training config, and the base tutor plays.

B1 (noise floor): --split val --repeats 2. The same problems are played
`repeats` times; reports the mean per-dialogue return (the early-stopping
selection metric), its standard error, and the repeat-to-repeat difference,
i.e. how far two evaluations of the SAME policy land apart. That difference is
what early_stop_min_delta has to exceed.

B3 (calibration rollouts): --split train --n 400 --repeats 1. The dumped
dialogues go to utils/rescore_quit.py for the new quit-surprisal window.

    python utils/val_rollouts.py --config v2-smoke-osim --split val --repeats 2 \\
        --out runs/b1/osim
"""
import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omegaconf import OmegaConf

from config.train_rl_engagement_model import TrainEngagementRLConfig
from judge_rewards import set_quit_surprisal_calibration
from utils.data import _load_one


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="name under config/train_rl")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=-1, help="first n problems (-1 = all)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("overrides", nargs="*", help="dotlist overrides, e.g. reward.quit_scope=turn")
    args = ap.parse_args()

    cfg = OmegaConf.merge(
        OmegaConf.structured(TrainEngagementRLConfig),
        OmegaConf.load(f"config/train_rl/{args.config}.yaml"),
        OmegaConf.from_dotlist(args.overrides),
    )
    simulator = cfg.simulator
    lo, hi = set_quit_surprisal_calibration(simulator, cfg.reward.quit_surprisal_window)
    print(f"[val_rollouts] {args.config} simulator={simulator} window=({lo:.3f},{hi:.3f})", flush=True)

    # Same dataset as the run's own validation / training split.
    src = (cfg.dataset.eval_datasets[0] if args.split == "val"
           else cfg.dataset.train_datasets[0]).name_or_path
    ds = _load_one(src, args.split)
    if args.n > 0:
        ds = ds.shuffle(seed=cfg.seed).select(range(min(args.n, len(ds))))
    problems, answers = list(ds["problem"]), [str(a) for a in ds["answer"]]
    solutions = list(ds["solution"]) if "solution" in ds.column_names else None

    from train_engagement_classroom import TrainEngagementClassroom
    from train_osim_classroom import TrainOsimClassroom
    policy_dir = tempfile.mkdtemp(prefix="val_rollouts_policy_")  # empty: base weights
    kwargs = dict(
        teacher_model_cfg=cfg.teacher_model, engagement_model_cfg=cfg.engagement_model,
        judge_model_cfg=cfg.judge_model, generation_cfg=cfg.generation,
        model_save_path=policy_dir,
        leak_multiplier=cfg.reward.leak_multiplier,
        learning_weight=cfg.reward.learning_weight,
        engagement_weight=cfg.reward.engagement_weight,
        score_engagement_judge=cfg.reward.score_engagement_judge,
        zero_reward_on_truncation=cfg.reward.zero_reward_on_truncation,
        engagement_from_judge=cfg.reward.engagement_from_judge,
        per_turn_leak_gate=cfg.reward.per_turn_leak_gate,
        leak_gate_engagement=cfg.reward.leak_gate_engagement,
        quit_scope=cfg.reward.quit_scope,
    )
    classroom = (TrainOsimClassroom(persona_path=cfg.persona_path, **kwargs)
                 if simulator == "osim" else TrainEngagementClassroom(**kwargs))

    os.makedirs(args.out, exist_ok=True)
    per_rep = []
    for rep in range(args.repeats):
        convs = classroom.sample_conversations(problems, answers, meta={}, solutions=solutions)
        rets = [sum(classroom.get_per_turn_rewards(c)) for c in convs]
        per_rep.append(rets)
        with open(os.path.join(args.out, f"{args.split}_rep{rep}_dialogues.jsonl"), "w") as f:
            for c, r in zip(convs, rets):
                f.write(json.dumps({
                    "problem": c.problem, "answer": c.answer, "return": r,
                    "disengaged": c.disengaged, "disengage_reason": c.disengage_reason,
                    "conversation": c.conversation,
                    "quit_surprisals": c.quit_surprisals,
                    "quit_surprisals_start": c.quit_surprisals_start,
                    "quit_logp_after": c.quit_logp_after,
                    "learning_turn_scores": c.learning_turn_scores,
                }, ensure_ascii=False) + "\n")
        n = len(rets)
        m = sum(rets) / n
        se = (sum((r - m) ** 2 for r in rets) / (n - 1) / n) ** 0.5 if n > 1 else 0.0
        print(f"[val_rollouts] rep {rep}: return {m:.4f} (se {se:.4f}), "
              f"quit {sum(c.disengaged for c in convs)/n:.3f}", flush=True)

    rep_means = [sum(r) / len(r) for r in per_rep]
    report = {"config": args.config, "split": args.split, "n": len(problems),
              "window": [lo, hi], "rep_means": rep_means}
    if args.repeats >= 2:
        # Paired by problem: what a second evaluation of the same policy changes.
        diffs = [a - b for a, b in zip(per_rep[0], per_rep[1])]
        md = sum(diffs) / len(diffs)
        sd = (sum((d - md) ** 2 for d in diffs) / (len(diffs) - 1)) ** 0.5
        report.update(rep_diff=rep_means[0] - rep_means[1],
                      se_of_rep_diff=sd / len(diffs) ** 0.5,
                      se_of_one_eval=sd / (2 * len(diffs)) ** 0.5)
    with open(os.path.join(args.out, f"{args.split}_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    os._exit(0)  # vLLM engines keep worker processes alive on a normal exit


if __name__ == "__main__":
    main()
