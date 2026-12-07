"""Rollout/reward server for engagement-conditioned RL training.

Same contract as vllm_server.py (the GRPO trainer's counterpart), but hosts
TrainEngagementClassroom: policy rollouts against UserLM-8b plus gpt-oss-20b
judge rewards (per-turn engagement, terminal learning outcome).

Endpoints: /sample_conversations, /get_engagement_reward, /get_learning_reward,
/wait_batch. Run inside .venv-eval with env_eval.sh sourced.
"""
import json
import os
import threading
import warnings
from typing import List, Optional

import hydra
import uvicorn
import wandb
from dotenv import load_dotenv
from fastapi import FastAPI
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
from pydantic import BaseModel

from config.train_rl_engagement_model import TrainEngagementRLConfig
from train_engagement_classroom import TrainEngagementClassroom
from train_osim_classroom import TrainOsimClassroom
from judge_rewards import (
    ENGAGEMENT_DIMS,
    learning_scalar,
    quit_surprisal_scalar,
    set_quit_surprisal_calibration,
)
from src.classroom import Conversation
from src.utils.utils import init_logger

logger = init_logger()
warnings.filterwarnings("ignore")
load_dotenv()

lock = threading.Lock()

cs = ConfigStore.instance()
cs.store(name="config", node=TrainEngagementRLConfig)

classroom: TrainEngagementClassroom = None
config: TrainEngagementRLConfig = None
app = FastAPI()


class ConversationSampleRequest(BaseModel):
    problems: List[str]
    answers: List[str]
    meta: dict = {}
    # Worked reference solutions, positionally aligned with `problems`. Shown
    # only to the teacher (see Conversation.reference_solution). Optional so
    # datasets without a solution column keep working unchanged.
    solutions: Optional[List[str]] = None


class RewardRequest(BaseModel):
    conversations: list[str]


@app.post("/sample_conversations")
def sample_conversations(request: ConversationSampleRequest):
    global classroom, config

    with lock:
        conversations = classroom.sample_conversations(
            problems=request.problems, answers=request.answers, meta=request.meta,
            solutions=request.solutions,
        )

    eng = [classroom.get_engagement_reward(c) for c in conversations]
    lea = [classroom.get_learning_reward(c) for c in conversations]
    # The three reward COMPONENTS, logged separately: with per-turn credit
    # assignment the trainer builds advantages directly and TRL's
    # rewards/<func> metrics no longer describe what is being optimised.
    def _mean(xs):
        return sum(xs) / len(xs) if xs else 0.0
    pt_eng, pt_learn = [], []
    for c in conversations:
        kept = [t for t in c.turn_scores if not t.get("role_drift", False)]
        # v12: the engagement component is quit-surprisal, not the judged
        # rubric. Same series name on purpose -- same construct, new instrument.
        # Empty surprisals (non-OSIM simulator, or a pre-v12 replay) fall back
        # to the rubric so the metric never silently becomes zero.
        qs = getattr(c, "quit_surprisals", None)
        if qs:
            pt_eng.append(_mean([quit_surprisal_scalar(s) for s in qs]))
        else:
            # Rubric path. Turns marked judged=False were never scored (the
            # engagement rubric is off), so average only the ones that were --
            # counting them as 0 would report "engagement collapsed" when the
            # truth is "not measured".
            scored_turns = [t for t in kept if t.get("judged", True)]
            pt_eng.append(
                _mean([sum(t[d] for d in ENGAGEMENT_DIMS) / 12.0
                       for t in scored_turns])
            )
        lts = [x for x in getattr(c, "learning_turn_scores", []) if x]
        pt_learn.append(_mean([learning_scalar(x) for x in lts]))
    # Dialogue LENGTH IN TURNS. completion_length in the trainer counts tokens,
    # which conflates "more turns" with "longer turns" -- the distinction the
    # engagement reward is supposed to move.
    n_msgs = [len(c.conversation) for c in conversations]
    n_student = [
        sum(1 for m in c.conversation if m["role"] == "student") for c in conversations
    ]
    cap = config.generation.max_turns
    hit_cap = sum(1 for n in n_msgs if n >= cap)
    # TURN-level truncation: the tutor running out of token budget mid-sentence.
    # Distinct from cap-hit above, which is the DIALOGUE running out of turns.
    tr_flags = [t for c in conversations for t in getattr(c, "teacher_truncated", [])]
    tr_rate = (sum(1 for t in tr_flags if t) / len(tr_flags)) if tr_flags else 0.0
    tok_all = [t for c in conversations for t in getattr(c, "teacher_turn_tokens", [])]
    tok_mean = (sum(tok_all) / len(tok_all)) if tok_all else 0.0
    dis = [c.disengaged for c in conversations]
    drift_trunc = sum(c.role_drifted for c in conversations)
    drift_resamples = sum(c.drift_resamples for c in conversations)
    judge_drift = sum(
        1
        for c in conversations
        for t in c.turn_scores
        if t.get("role_drift", False)
    )
    leaked = sum(
        1
        for c in conversations
        if getattr(c, "learning_scores", {}).get("tutor_leaked", False)
    )

    # Persist every rollout batch (full turns + judge scores) for inspection.
    dump_dir = os.path.join(config.logging.save_dir, "dialogues")
    os.makedirs(dump_dir, exist_ok=True)
    dump_path = os.path.join(
        dump_dir, f"batch_{len(classroom.conversation_sets):04d}.jsonl"
    )
    with open(dump_path, "w") as f:
        for c, e, l in zip(conversations, eng, lea):
            f.write(
                json.dumps(
                    {
                        "problem": c.problem,
                        "answer": c.answer,
                        "disengaged": c.disengaged,
                        "disengage_reason": c.disengage_reason,
                        "role_drifted": c.role_drifted,
                        "drift_resamples": c.drift_resamples,
                        "tutor_leaked": getattr(c, "learning_scores", {}).get(
                            "tutor_leaked", False
                        ),
                        "conversation": c.conversation,
                        "quit_surprisals": getattr(c, "quit_surprisals", []),
                        "quit_surprisals_start": getattr(c, "quit_surprisals_start", []),
                        "quit_logp_after": getattr(c, "quit_logp_after", []),
                        "teacher_truncated": getattr(c, "teacher_truncated", []),
                        "teacher_turn_tokens": getattr(c, "teacher_turn_tokens", []),
                        "turn_scores": c.turn_scores,
                        "learning_turn_scores": c.learning_turn_scores,
                        "learning_scores": c.learning_scores,
                        "engagement_reward": e,
                        "learning_reward": l,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    logger.info(f"Dialogues dumped to {dump_path}")
    logger.info(
        f"Batch of {len(conversations)}: "
        f"engagement mean {sum(eng)/len(eng):.3f}, "
        f"learning mean {sum(lea)/len(lea):.3f}, "
        f"turns {_mean(n_msgs):.1f} msgs / {_mean(n_student):.1f} student, "
        f"cap-hit {hit_cap}/{len(conversations)}, "
        f"tutor {tok_mean:.0f} tok/turn ({100*tr_rate:.0f}% truncated), "
        f"disengaged {sum(dis)}/{len(dis)}, "
        f"drift: {drift_resamples} resamples, {drift_trunc} truncated, "
        f"{judge_drift} judge-flagged turns, leaked {leaked}/{len(conversations)} | "
        f"components: per-turn eng {_mean(pt_eng):.3f}, "
        f"per-turn learning {_mean(pt_learn):.3f}"
    )

    if config.logging.wandb:
        # Full rollout transcripts go to the local dialogues/ dump above only
        # (not wandb) -- a per-batch wandb.Table of every conversation ran up
        # wandb's storage fast over a 200-step run. Scalar batch metrics still
        # get logged for the live training curves.
        wandb.log(
            {
                "server/engagement_reward_mean": sum(eng) / len(eng),
                "server/learning_reward_mean": sum(lea) / len(lea),
                "server/disengagement_rate": sum(dis) / len(dis),
                "server/drift_truncation_rate": drift_trunc / len(conversations),
                "server/drift_resamples": drift_resamples,
                "server/judge_flagged_drift_turns": judge_drift,
                "server/leak_rate": leaked / len(conversations),
                "server/per_turn_engagement_mean": _mean(pt_eng),
                "server/per_turn_learning_mean": _mean(pt_learn),
                "server/turns_mean": _mean(n_msgs),
                "server/student_turns_mean": _mean(n_student),
                "server/cap_hit_rate": hit_cap / len(conversations),
                "server/tutor_tokens_mean": tok_mean,
                "server/tutor_truncation_rate": tr_rate,
            }
        )

    return [c.get_trainable_representation() for c in conversations]


@app.post("/get_engagement_reward")
def get_engagement_reward(request: RewardRequest):
    global classroom
    conversations: list[Conversation] = [
        classroom.get_conversation_by_text(c) for c in request.conversations
    ]
    return [classroom.get_engagement_reward(c) for c in conversations]


@app.post("/get_learning_reward")
def get_learning_reward(request: RewardRequest):
    global classroom
    conversations: list[Conversation] = [
        classroom.get_conversation_by_text(c) for c in request.conversations
    ]
    return [classroom.get_learning_reward(c) for c in conversations]


@app.post("/get_per_turn_rewards")
def get_per_turn_rewards(request: RewardRequest):
    """Per-student-turn rewards, aligned with each dialogue's student turns.
    Returns a ragged list-of-lists; the trainer maps entry t onto the tokens of
    teacher turn t."""
    global classroom
    conversations: list[Conversation] = [
        classroom.get_conversation_by_text(c) for c in request.conversations
    ]
    return [classroom.get_per_turn_rewards(c) for c in conversations]


class ValidateRequest(BaseModel):
    problems: List[str]
    answers: List[str]
    solutions: Optional[List[str]] = None
    step: int = 0


@app.post("/validate")
def validate(request: ValidateRequest):
    """Early-stopping validation: one dialogue per held-out problem with the
    policy the trainer just published, scored with EXACTLY the training reward.

    Selection metric `return` = mean over dialogues of sum_t r_t (zero-padded
    turns contribute 0, as in the baseline), so it rewards both per-turn
    quality and keeping the student. The rollouts never enter training: their
    conversation set is popped before the lock is released, so the next
    /get_per_turn_rewards lookup still sees the training batch."""
    global classroom, config
    with lock:
        conversations = classroom.sample_conversations(
            problems=request.problems, answers=request.answers, meta={},
            solutions=request.solutions,
        )
        classroom.conversation_sets.pop()
        returns = [sum(classroom.get_per_turn_rewards(c)) for c in conversations]

    def _mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    def _turn_mean(c, vals):
        return _mean(vals) if vals else 0.0

    n = len(conversations)
    eng = [_turn_mean(c, [quit_surprisal_scalar(s) for s in getattr(c, "quit_surprisals", [])])
           for c in conversations]
    learn = [_turn_mean(c, [learning_scalar(x) for x in getattr(c, "learning_turn_scores", []) if x])
             for c in conversations]
    leaked = [bool(getattr(c, "learning_scores", {}).get("tutor_leaked", False))
              for c in conversations]
    quit_ = [bool(c.disengaged) for c in conversations]
    msgs = [len(c.conversation) for c in conversations]
    mean_ret = _mean(returns)
    var = _mean([(r - mean_ret) ** 2 for r in returns])
    metrics = {
        "step": request.step,
        "n": n,
        "return": mean_ret,
        # Standard error of `return` over dialogues: what an improvement has
        # to clear to count (early_stop_min_delta is set from B1's measured noise).
        "return_se": (var / max(1, n - 1)) ** 0.5 if n > 1 else 0.0,
        "engagement": _mean(eng),
        "learning": _mean(learn),
        "leak_rate": _mean(leaked),
        "quit_rate": _mean(quit_),
        "messages": _mean(msgs),
    }

    dump_dir = os.path.join(config.logging.save_dir, "val")
    os.makedirs(dump_dir, exist_ok=True)
    with open(os.path.join(dump_dir, f"step_{request.step:04d}.jsonl"), "w") as f:
        for c, r in zip(conversations, returns):
            f.write(json.dumps({
                "problem": c.problem,
                "answer": c.answer,
                "return": r,
                "disengaged": c.disengaged,
                "disengage_reason": c.disengage_reason,
                "tutor_leaked": getattr(c, "learning_scores", {}).get("tutor_leaked", False),
                "conversation": c.conversation,
                "quit_surprisals": getattr(c, "quit_surprisals", []),
                "quit_surprisals_start": getattr(c, "quit_surprisals_start", []),
                "quit_logp_after": getattr(c, "quit_logp_after", []),
                "teacher_truncated": getattr(c, "teacher_truncated", []),
                "learning_turn_scores": c.learning_turn_scores,
                "turn_scores": c.turn_scores,
            }, ensure_ascii=False) + "\n")
    logger.info(f"Validation @ step {request.step}: {metrics}")
    if config.logging.wandb:
        wandb.log({f"val/{k}": v for k, v in metrics.items() if k != "step"})
    return metrics


@app.get("/wait_batch")
def wait_batch():
    with lock:
        return {"message": "Batch has been run."}


@hydra.main(config_path="config/train_rl", version_base=None)
def main(cfg: TrainEngagementRLConfig):
    global classroom, config

    default_config = OmegaConf.structured(TrainEngagementRLConfig)
    cfg = OmegaConf.merge(default_config, cfg)
    config = cfg

    logger.info("Resolved config:\n" + OmegaConf.to_yaml(cfg))

    if cfg.logging.wandb:
        wandb.init(
            project=cfg.logging.wandb_project + "-server",
            name=cfg.logging.wandb_run_name,
            entity=cfg.logging.wandb_entity,
            group=cfg.logging.run_group,
            tags=cfg.logging.wandb_tags,
            config=OmegaConf.to_object(cfg),
        )

    # simulator selects the in-dialogue student. Only the classroom changes;
    # the reward path is shared, so the two are a controlled pair.
    simulator = getattr(cfg, "simulator", "userlm")
    # The engagement reward rescales the quit surprisal against a window
    # calibrated PER SIMULATOR (OSIM's s ~0-2 over 6 marker tokens, UserLM's
    # ~7-12 over one). Wrong window = every turn clipped to the same value and a
    # constant reward, which looks like a converged run rather than a bug.
    lo, hi = set_quit_surprisal_calibration(
        simulator, getattr(cfg.reward, "quit_surprisal_window", None))
    logger.info(f"Quit-surprisal window for {simulator}: p5={lo:.3f} p95={hi:.3f}")
    kwargs = dict(
        teacher_model_cfg=cfg.teacher_model,
        engagement_model_cfg=cfg.engagement_model,
        judge_model_cfg=cfg.judge_model,
        generation_cfg=cfg.generation,
        # Mirrors the trainer's policy_dir resolution exactly (see
        # train_rl_engagement.py). The teacher engine polls this directory for
        # checkpoint-N and hot-reloads; if the two sides disagree it finds
        # nothing new and keeps serving step-0 weights without ever erroring.
        model_save_path=(
            cfg.logging.policy_scratch_dir
            or os.path.join(cfg.logging.save_dir, "policy")
        ),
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
    if simulator == "osim":
        logger.info(f"Simulator: OSIM (persona {cfg.persona_path})")
        classroom = TrainOsimClassroom(persona_path=cfg.persona_path, **kwargs)
    elif simulator == "userlm":
        logger.info("Simulator: UserLM-8b")
        classroom = TrainEngagementClassroom(**kwargs)
    else:
        raise ValueError(f"Unknown simulator {simulator!r}")

    uvicorn.run(app, host="0.0.0.0", port=cfg.generation.server_port)


if __name__ == "__main__":
    main()
