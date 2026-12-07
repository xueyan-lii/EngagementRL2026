from dataclasses import dataclass, field
from typing import List, Optional

from config.train_rl_model import (
    RLTrainingConfigBase,
    StudentModelConfig,
    JudgeModelConfig,
)


@dataclass
class EngagementRewardConfig:
    # R = learning_weight * learning + engagement_weight * engagement.
    # With GRPO group-normalization only the ratio matters (the Pareto knob).
    engagement_weight: float = 0.5
    learning_weight: float = 1.0
    # Run the per-turn ENGAGEMENT rubric? Off from v12: engagement is measured
    # behaviourally (quit surprisal) and the rubric correlated +0.61 per turn
    # with the learning score beside it, so it was neither used nor
    # independent. Off halves the judge calls per step. Set true only to
    # reproduce a pre-v12 run or to re-measure the rubric for comparison.
    score_engagement_judge: bool = False
    # A TEACHER turn that hits generation.max_tokens_per_turn is cut off
    # mid-sentence; that turn scores 0 (no learning credit, no engagement
    # credit). Hard constraint, no knob. v12 drifted 272 -> 366 tokens/turn with
    # 43% of turns truncated; measured on those rollouts this gives a
    # within-group corr(length, advantage) of -0.417, beating a graded length
    # penalty at any setting tried.
    zero_reward_on_truncation: bool = True
    # Multiplier applied to the learning reward when the terminal judge flags
    # tutor leakage (tutor_leaked). 0.0 = leaking forfeits all learning credit.
    # 1.0 = gate OFF. Leakage is no longer a headline metric (it is TutorRL's
    # focus, not ours), and the terminal learning rubric's EVIDENCE RULE already
    # penalises tutor-stated answers per-dimension. The multiplicative gate on
    # top of that was firing on ~70% of dialogues lasting more than one turn
    # (measured over 3840 v3 training dialogues) and is anti-correlated with
    # engagement -- it zeroed learning precisely on the long, engaged dialogues
    # the objective is trying to produce. Leak rate is still recorded.
    leak_multiplier: float = 1.0
    # ---- ABLATION KNOBS. Both defaults reproduce every run made so far. ----
    # Take the per-turn ENGAGEMENT term from the judged rubric instead of quit
    # surprisal. Needs score_engagement_judge as well (the rubric has to run);
    # the classroom raises at startup if it is not set. NOTE the two terms are
    # not on one scale -- the judged terms varied ~1.7x harder in v9 -- so
    # engagement_weight does NOT mean the same thing under this flag.
    engagement_from_judge: bool = False
    # Zero the LEARNING term from the leaking turn onward in the PER-TURN
    # reward. True is what per_turn_rewards has always done. Note that
    # reward.leak_multiplier does NOT control this path: it only scales the
    # dialogue-level learning reward in get_learning_reward, which is why
    # leak_multiplier: 1.0 ("gate off") never switched this off.
    per_turn_leak_gate: bool = True
    # Also zero the ENGAGEMENT term from the leaking turn onward (the whole
    # per-turn reward). Off reproduces every run before rerun-v2.
    leak_gate_engagement: bool = False
    # Where the quit surprisal looks for the student leaving. "start": the end
    # marker at the first position of the reply (every run before rerun-v2).
    # "turn": also the marker right after the reply's own text, combined as
    # P(quit) = p_start + (1-p_start)*p_after (judge_rewards.combine_quit_surprisal).
    # OSIM leaves text-then-marker in 42% (base) to 78% (w0.6) of walk-outs.
    quit_scope: str = "start"
    # [p5, p95] window that maps raw quit surprisal to e_t in [0,1]. None =
    # the per-simulator constant in judge_rewards.QUIT_SURPRISAL_CALIBRATION.
    # rerun-v2 sets it from test B3 (utils/rescore_quit.py) so the window in
    # force is recorded in the run config, not only in code.
    quit_surprisal_window: Optional[List[float]] = None


@dataclass
class TrainEngagementRLConfig(RLTrainingConfigBase):
    """RL training config with a UserLM engagement simulator and judge-based
    rewards.

    Extends RLTrainingConfigBase, NOT RLModelTrainingConfig, so the knowledge
    probe (`student_model`) is absent rather than merely unused. This path can
    never load one -- TrainEngagementClassroom does not call
    Classroom.__init__ -- but as an inherited field it still resolved to its
    default and showed up in the wandb config dump as a fourth model.
    Delta Solve Rate, which is what the probe measures, is not computed on this
    path; learning is scored by the judge rubric instead. The probe is still
    available to the eval entry points via config/eval.py's own EvalConfig.

    `reward_model` is still inherited and still unused at train time (kept so
    shared code paths don't break)."""

    engagement_model: StudentModelConfig = field(
        default_factory=lambda: StudentModelConfig(
            model_name_or_path="microsoft/UserLM-8b"
        )
    )
    reward: EngagementRewardConfig = field(default_factory=EngagementRewardConfig)
    # Which model drives the in-dialogue student turns: "userlm" or "osim".
    simulator: str = "userlm"
    # OSIM only: persona placed in the system slot alongside the problem.
    persona_path: str = "prompt_templates/personas/osim_disengaged.txt"
