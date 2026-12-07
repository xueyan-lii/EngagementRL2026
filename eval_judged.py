"""Judge-only eval: dialogue-level ENGAGEMENT + LEARNING for a
(teacher x student-simulator) pair. No solve-rate probe, no sibling transfer.

Why a separate driver: eval_engagement.py's sample_conversations() also runs
the pre-dialogue attempt, the post-dialogue solution and the transfer test,
all of which need the Llama knowledge probe and dominate the runtime. Those
metrics are not wanted here, so this stops after the dialogue and scores it
with the SAME rubrics the training reward uses (judge_rewards.judge_dialogues).
`generation.skip_student_model=true` means the probe is never even loaded --
three models instead of four. `generation.defer_judge_model=true` loads the
judge only after the dialogues are done, once the teacher and simulator have
been shut down, so at most two models are resident at a time.

Everything that shapes the dialogue is unchanged: the same Conversation state
machine, teacher prompt, personas, max_turns, and the same simulator classes
(EngagementClassroom / OsimEngagementClassroom), so transcripts are comparable
with the full eval.

Reported per dialogue, macro-averaged over problems. Both quality metrics are
means over the rubric dimensions AND over the dialogue's actual student turns,
with no max_turns normalisation, so they live on a common [0,1] scale and
neither one moves just because a dialogue ran long:
  - engagement: per student turn, mean of the 3 dims (behavioral, affective,
    cognitive) each 0-4; those per-turn scores are then averaged over the turns
    the dialogue actually took. Turns the judge flagged as assistant role-drift
    are dropped from both the numerator and the count.
  - learning:   per student turn, mean of the 3 dims (solution_progress,
    understanding, misconception_repair) each 0-4, likewise averaged over the
    dialogue's turns. Not a terminal score -- it is judged at every turn.
  - leak flag rate: recorded for the appendix, not gated on.

Dialogue length is reported separately as avg_dialogue_msgs rather than being
folded into either quality metric.

Usage (single cell):
  python eval_judged.py --config-name judged \\
      teacher_model.model_name_or_path=Qwen/Qwen3-8B \\
      simulator=osim persona_path=prompt_templates/personas/osim_disengaged.txt \\
      run_name=qwen3-8b_osim-passive

Sweep over all combinations: ./run_judged_sweep.sh
"""
import hashlib
import json
import os
import sys
import warnings
from dataclasses import dataclass, field

import hydra
import psutil
from dotenv import load_dotenv
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

from config.eval import EvalConfig
from config.train_rl_model import StudentModelConfig
from engagement_classroom import EngagementClassroom
from judge_rewards import (LEARNING_DIMS, engagement_scalar, judge_dialogues,
                           learning_scalar, per_turn_rewards)
from osim_classroom import OsimEngagementClassroom
from src.classroom import ConversationState, ConversationType
from src.utils.utils import init_logger
from src.vllm.data_parallel_vllm import ParallelvLLMInference
from utils.data import load_datasets

load_dotenv()
logger = init_logger()
warnings.filterwarnings("ignore")


@dataclass
class JudgedEvalConfig(EvalConfig):
    engagement_model: StudentModelConfig = field(
        default_factory=lambda: StudentModelConfig(
            model_name_or_path="microsoft/UserLM-8b"
        )
    )
    simulator: str = "userlm"           # "userlm" | "osim"
    persona_path: str = "prompt_templates/personas/osim_disengaged.txt"
    run_name: str = "judged"
    out_dir: str = "logs/judged"
    # Pinned eval setup (rerun-v2). Every result records `fingerprint`: the
    # test files' sha256, the exact problem list, persona, teacher prompt,
    # simulator, judge and conversation caps. With manifest_path set, the run
    # REFUSES to start if any pinned key differs from that file -- this is
    # what keeps every baseline on the same test set. Keys listed in
    # manifest_ignore are exempt (e.g. teacher_prompt for TutorRL/SocraticLM,
    # which are evaluated in their own training format). write_manifest=true
    # writes this run's fingerprint as the manifest if none exists yet.
    manifest_path: str = ""
    manifest_ignore: list = field(default_factory=list)
    write_manifest: bool = False


cs = ConfigStore.instance()
cs.store(name="config", node=JudgedEvalConfig)


def _macro_mean(values, n_problems, n_samples):
    out = []
    for i in range(n_problems):
        cur = [v for v in values[i * n_samples:(i + 1) * n_samples] if v is not None]
        if cur:
            out.append(sum(cur) / len(cur))
    return sum(out) / len(out) if out else float("nan")


def _dim_mean(scores, dim, skip_negative=False):
    vals = [s[dim] for s in scores if not (skip_negative and s[dim] < 0)]
    return sum(vals) / len(vals) if vals else float("nan")


def _release(model, name, timeout=120):
    """Shut a ParallelvLLMInference down and make sure its GPU memory is freed.

    model.cleanup() alone is not enough: vLLM's teardown can block in join()
    forever (see the os._exit note at the bottom of this file), and the V1
    EngineCore is a grandchild that outlives a killed worker and keeps holding
    its card. So snapshot each worker's process tree first, ask the workers to
    exit, and kill whatever is still alive after the timeout."""
    procs = []
    for p in model.processes:
        try:
            root = psutil.Process(p.pid)
            procs += [root] + root.children(recursive=True)
        except psutil.NoSuchProcess:
            pass
    for q in model.task_queues:
        q.put(None)
    for p in model.processes:
        p.join(timeout)
    alive = [pr for pr in procs if pr.is_running()]
    for pr in alive:
        pr.terminate()
    _, alive = psutil.wait_procs(alive, timeout=30)
    for pr in alive:
        pr.kill()
    psutil.wait_procs(alive, timeout=30)
    logger.info(f"Released {name} ({len(procs)} processes)")


def _sha256_file(path):
    if not path or not os.path.isfile(path):
        return None
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _eval_fingerprint(cfg, problems):
    files = {}
    for d in cfg.dataset.eval_datasets:
        p = d.name_or_path
        f = p if p.endswith((".jsonl", ".json")) else os.path.join(p, f"{d.split}.jsonl")
        files[f"{p}:{d.split}"] = _sha256_file(f)
    g = cfg.generation
    return {
        "dataset_files": files,
        "problems_sha256": hashlib.sha256(
            "\n\x00".join(problems).encode()).hexdigest(),
        "n_problems": len(problems),
        "simulator": cfg.simulator,
        "simulator_model": os.path.basename(
            str(cfg.engagement_model.model_name_or_path).rstrip("/")),
        "persona": (_sha256_file(cfg.persona_path)
                    if cfg.simulator == "osim" else None),
        "teacher_prompt": _sha256_file(getattr(g, "teacher_prompt_path", None)),
        "judge": os.path.basename(str(cfg.judge_model.model_name_or_path).rstrip("/")),
        "max_turns": g.max_turns,
        "max_tokens_per_turn": g.max_tokens_per_turn,
        "max_tokens_in_conversation": g.max_tokens_in_conversation,
    }


def _check_manifest(cfg, fp):
    if not cfg.manifest_path:
        return
    if not os.path.exists(cfg.manifest_path):
        if cfg.write_manifest:
            os.makedirs(os.path.dirname(cfg.manifest_path) or ".", exist_ok=True)
            with open(cfg.manifest_path, "w") as f:
                json.dump(fp, f, indent=1)
            logger.info(f"Wrote eval manifest {cfg.manifest_path}")
            return
        raise FileNotFoundError(
            f"manifest {cfg.manifest_path} missing (pass write_manifest=true once "
            "to pin the current setup)")
    want = json.load(open(cfg.manifest_path))
    bad = {k: (want.get(k), v) for k, v in fp.items()
           if k not in cfg.manifest_ignore and want.get(k) != v}
    if bad:
        raise ValueError(
            "eval setup differs from the pinned manifest "
            f"{cfg.manifest_path} (key: (pinned, this run)):\n"
            + "\n".join(f"  {k}: {a!r} != {b!r}" for k, (a, b) in bad.items()))


@hydra.main(config_path="config/eval", version_base=None)
def main(cfg):
    cfg = OmegaConf.merge(OmegaConf.structured(JudgedEvalConfig), cfg)

    # Before any engine loads: a run on the wrong test set should cost seconds.
    _, eval_data = load_datasets(cfg.dataset, cfg.seed)
    fingerprint = _eval_fingerprint(cfg, list(eval_data["problem"]))
    _check_manifest(cfg, fingerprint)

    cls = OsimEngagementClassroom if cfg.simulator == "osim" else EngagementClassroom
    kwargs = {"persona_path": cfg.persona_path} if cfg.simulator == "osim" else {}
    logger.info(f"[{cfg.run_name}] teacher={cfg.teacher_model.model_name_or_path} "
                f"simulator={cfg.simulator} ({cfg.engagement_model.model_name_or_path})")
    classroom = cls(
        cfg.student_model, cfg.teacher_model, cfg.judge_model, cfg.reward_model,
        cfg.generation, None, cfg.engagement_model, **kwargs,
    )

    problems, answers = eval_data["problem"], eval_data["answer"]
    solutions = eval_data["solution"] if "solution" in eval_data.column_names else None
    n_problems, n_samples = len(problems), cfg.num_samples_per_problem

    sp, sa, ss = [], [], []
    for i in range(n_problems):
        sp += [problems[i]] * n_samples
        sa += [answers[i]] * n_samples
        if solutions is not None:
            ss += [solutions[i]] * n_samples

    # ---- dialogue only -------------------------------------------------
    from src.classroom import Conversation
    forced = (ConversationType.GUIDED
              if cfg.generation.forced_conversation_type == "guided" else None)
    sols = ss if solutions is not None else [None] * len(sp)
    conversations = []
    for p, a, s in zip(sp, sa, sols):
        c = Conversation(p, a, cfg.generation, forced, reference_solution=s)
        c.disengaged = False
        c.disengage_reason = None
        conversations.append(c)
    for c in conversations:
        c.start_conversation()

    turn_i = 1
    while any(c.state in (ConversationState.TEACHER_TURN,
                          ConversationState.STUDENT_TURN) for c in conversations):
        for state in (ConversationState.TEACHER_TURN, ConversationState.STUDENT_TURN):
            todo = [c for c in conversations if c.state == state]
            if not todo:
                continue
            who = "Teacher" if state == ConversationState.TEACHER_TURN else "Student"
            logger.info(f"turn {turn_i}: {who} ({len(todo)} convs)")
            if state == ConversationState.TEACHER_TURN:
                classroom.generate_next_teacher_utterances(todo, {})
            else:
                classroom.generate_next_student_utterances(todo)
            turn_i += 1

    # ---- swap the generation models out for the judge -------------------
    # With generation.defer_judge_model the judge was not loaded up front, so
    # free the teacher's and simulator's cards before building it.
    if classroom.judge_model is None:
        for name, m in list(vars(classroom).items()):
            if isinstance(m, ParallelvLLMInference):
                _release(m, name)
                setattr(classroom, name, None)
        logger.info(f"Loading judge {cfg.judge_model.model_name_or_path} "
                    f"on GPUs {list(cfg.judge_model.vllm.gpu_ids)}")
        classroom.load_judge_model()

    # ---- score with the training rubrics --------------------------------
    logger.info("Scoring dialogues (engagement + learning)...")

    def run_batch(messages):
        return [r.outputs[0].text for r in
                classroom.judge_model.run_batch(messages,
                                                classroom.sampling_params_judge)]

    dialogues = [c._get_hidden_conversation() for c in conversations]
    turn_scores, learning_turn_scores = judge_dialogues(run_batch, dialogues, sp, sa)

    # BOTH metrics are length-blind means over the dialogue's student turns.
    # Engagement used to be sum/(max_turns//2), which made it length-SENSITIVE
    # while learning was a mean -- so adding turns raised one metric and did
    # nothing to the other, and the two columns were not comparable. Passing no
    # max_student_turns puts engagement_scalar in mean-over-actual-turns mode.
    # Dialogue length is reported separately as avg_dialogue_msgs; it does not
    # need to be smuggled into the quality metrics.
    eng = [engagement_scalar(t) for t in turn_scores]
    learn = [
        (sum(learning_scalar(x) for x in lts) / len(lts)) if lts else 0.0
        for lts in learning_turn_scores
    ]
    flat = [t for ts in turn_scores for t in ts if not t.get("role_drift")]
    flat_learn = [x for lts in learning_turn_scores for x in lts if x]

    res = {
        "fingerprint": fingerprint,
        "run_name": cfg.run_name,
        "teacher": cfg.teacher_model.model_name_or_path,
        "simulator": cfg.simulator,
        "simulator_model": cfg.engagement_model.model_name_or_path,
        "persona": cfg.persona_path if cfg.simulator == "osim" else None,
        "judge": cfg.judge_model.model_name_or_path,
        "n_problems": n_problems, "n_samples": n_samples,
        "engagement": _macro_mean(eng, n_problems, n_samples),
        "learning": _macro_mean(learn, n_problems, n_samples),
        "behavioral": _dim_mean(flat, "behavioral"),
        "affective": _dim_mean(flat, "affective"),
        "cognitive": _dim_mean(flat, "cognitive"),
        "solution_progress": _dim_mean(flat_learn, "solution_progress"),
        "understanding": _dim_mean(flat_learn, "understanding"),
        "misconception_repair": _dim_mean(flat_learn, "misconception_repair"),
        "leak_flag_rate": sum(s.get("tutor_leaked", False)
                              for s in flat_learn) / max(1, len(flat_learn)),
        "disengage_rate": sum(getattr(c, "disengaged", False)
                              for c in conversations) / len(conversations),
        "avg_dialogue_msgs": sum(len(c.conversation)
                                 for c in conversations) / len(conversations),
        "n_student_turns_scored": len(flat),
        # How dialogues ended, so a low disengage_rate can be told apart from
        # a detection gap (see osim_classroom.py note 3).
        "disengage_reasons": {r: sum(getattr(c, "disengage_reason", None) == r
                                     for c in conversations)
                              for r in ("marker", "signoff", "silence", "endconversation", None)},
    }

    os.makedirs(cfg.out_dir, exist_ok=True)
    with open(os.path.join(cfg.out_dir, f"{cfg.run_name}.json"), "w") as f:
        json.dump({"summary": res, "per_dialogue": [
            # s is this dialogue's LIST of per-turn learning scores; the
            # dialogue is flagged if any turn was.
            {"engagement": e, "learning": l,
             "leaked": any(q.get("tutor_leaked", False) for q in s),
             "disengaged": getattr(c, "disengaged", False),
             # marker / signoff / silence, or None if the dialogue ran to
             # max_turns or hit max_tokens_in_conversation instead.
             "disengage_reason": getattr(c, "disengage_reason", None),
             "n_msgs": len(c.conversation)}
            for e, l, s, c in zip(eng, learn, learning_turn_scores, conversations)]}, f)
    with open(os.path.join(cfg.out_dir, f"{cfg.run_name}_dialogues.jsonl"), "w") as f:
        # Per-student-turn judge scores are kept alongside the means so a
        # turn-indexed analysis needs no re-judging; rescore_per_turn.py adds
        # the quit-surprisal term, which this eval does not compute.
        for c, e, l, ts, lts in zip(conversations, eng, learn, turn_scores,
                                    learning_turn_scores):
            f.write(json.dumps({"problem": c.problem, "answer": c.answer,
                                "engagement": e, "learning": l,
                                "turn_scores": ts, "learning_turn_scores": lts,
                                "conversation": c._get_hidden_conversation()}) + "\n")

    print(f"\n========== {cfg.run_name} ==========")
    for k in ("teacher", "simulator_model", "persona", "judge"):
        print(f"  {k:<18}: {res[k]}")
    print(f"  ENGAGEMENT        : {res['engagement']:.4f}")
    print(f"  LEARNING          : {res['learning']:.4f}")
    print(f"    beh {res['behavioral']:.2f} / aff {res['affective']:.2f} / "
          f"cog {res['cognitive']:.2f}")
    print(f"    progress {res['solution_progress']:.2f} / underst {res['understanding']:.2f} / "
          f"miscon {res['misconception_repair']:.2f}")
    print(f"  disengage rate    : {res['disengage_rate']:.4f}")
    print(f"  avg dialogue msgs : {res['avg_dialogue_msgs']:.1f}")
    print(f"  leak flag (appendix): {res['leak_flag_rate']:.4f}")
    print(f"-> {cfg.out_dir}/{cfg.run_name}.json")


if __name__ == "__main__":
    main()
    # Everything is written by here. vLLM's teardown deadlocks on exit: the
    # process blocks in do_wait reaping engine children that never die, so a
    # sweep would finish a cell, write its results, and then sit on the GPUs
    # forever without ever starting the next cell. Twice this stalled the
    # sweep overnight. os._exit skips atexit/child-reaping entirely; the
    # engines are cleaned up by the caller (run_ckpt_eval.sh kills what the
    # cell spawned), so there is nothing left to wait for.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
