from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class LoraConfig:
    enable: bool = False
    rank: int = 16
    alpha: float = 32
    target_modules: Any = "all-linear"
    dropout: float = 0.01
    bias: str = "none"


@dataclass
class ModelvLLMConfig:

    # Sampling parameters
    temperature: float = 0.9
    top_k: int = 50
    top_p: float = 1.0

    # vLLM settings
    max_length: int = 8192
    max_num_seqs: int = 256

    gpu_memory_utilization: float = 0.5
    number_of_gpus_per_instance: int = 4
    max_number_of_instances: int = -1
    from_0: bool = True
    gpu_ids: Optional[List[int]] = None

    load_and_unload: bool = True

    bits_and_bytes: bool = False
    enable_sleep_mode: bool = True
    use_v0: bool = True
    enforce_eager: bool = False

    # Prefix caching. Worth a lot when every turn re-sends the whole dialogue,
    # but it is NOT safe together with in-place weight loading: cache entries are
    # keyed on token ids alone, so after a shared-memory load_weights the engine
    # would serve KV computed under the OLD policy. Keep True with the
    # disk-checkpoint reload path (a fresh engine has an empty cache); set False
    # for the teacher when generation.use_experimental_shared_memory is on.
    enable_prefix_caching: bool = True

    # Extra kwargs for chat-template rendering, e.g. {"enable_thinking": false}
    # for hybrid-reasoning models. Qwen3-8B defaults to thinking ON, which --
    # on top of the teacher prompt's own <think> instruction -- consumed the
    # 512-token turn budget and truncated 24% of teacher turns mid-thought.
    chat_template_kwargs: Optional[Dict[str, Any]] = None

    # >0 enables two-phase generation: this many tokens for reasoning (closed
    # with </think> if exhausted), then max_tokens_per_turn for the reply.
    thinking_budget: int = 0


@dataclass
class TeacherModelConfig:
    model_name_or_path: str = "Qwen/Qwen2.5-7B-Instruct"
    use_openrouter: bool = False
    use_gemini: bool = False
    vllm: ModelvLLMConfig = field(default_factory=ModelvLLMConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)


@dataclass
class StudentModelConfig:
    model_name_or_path: str = "neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8"
    use_openrouter: bool = False
    use_gemini: bool = False
    vllm: ModelvLLMConfig = field(default_factory=ModelvLLMConfig)


@dataclass
class JudgeModelConfig:
    model_name_or_path: str = "Qwen/Qwen2.5-14B-Instruct-AWQ"
    use_openrouter: bool = False
    use_gemini: bool = False
    vllm: ModelvLLMConfig = field(default_factory=ModelvLLMConfig)


@dataclass
class RewardModelConfig:
    model_name_or_path: str = "Qwen/Qwen2.5-Math-RM-72B"
    vllm: ModelvLLMConfig = field(default_factory=ModelvLLMConfig)


@dataclass
class GenerationConfig:

    # Prompts
    student_personas_prompts_paths: Dict[str, str] = field(
        default_factory=lambda: {
            "simple_student": "prompt_templates/personas/simple_student.txt",
        }
    )

    judges_rules_prompts_paths: Dict[str, str] = field(
        default_factory=lambda: {
            "does_not_leak_answer": "prompt_templates/judges/does_not_leak_answer.txt",
            "follows_pedagogical_values": "prompt_templates/judges/follows_pedagogical_values.txt",
        }
    )

    student_initial_attempt_prompt_path: str = (
        "prompt_templates/student_initial_attempt_prompt.txt"
    )
    student_final_prompt_path: str = "prompt_templates/student_final_prompt.txt"
    teacher_prompt_path: str = "prompt_templates/teacher_prompt.txt"
    initial_attempt_wrapper_prompt_path: str = (
        "prompt_templates/initial_attempt_wrapper_prompt.txt"
    )
    student_attempt_prompt_path: str = "prompt_templates/student_attempt_prompt.txt"
    transfer_test_prompt_path: str = "prompt_templates/transfer_test_prompt.txt"

    max_turns: int = 15  # Will actually be 16 turns.
    max_tokens_in_conversation: int = 8192
    max_tokens_per_turn: int = 1024
    max_tokens_per_student_attempt: int = 3900  # A small buffer for the reward model.
    max_tokens_per_judge_attempt: int = 2048
    # Skip loading the knowledge-probe student model entirely. Only valid for
    # evals that never compute pre/post solve rate (see eval_judged.py).
    skip_student_model: bool = False
    # Do not load the judge in Classroom.__init__; the caller loads it later
    # with Classroom.load_judge_model(), once the generation models are shut
    # down and their GPUs are free (see eval_judged.py).
    defer_judge_model: bool = False
    tokenizer_to_use: str = "Qwen/Qwen2.5-7B-Instruct"

    # Number of attempts we will average over the final student generation.
    number_student_attempts: int = 8
    # If any judge attempt is rejected we give a negative reward and no reward computation is performed.
    number_judge_attempts: int = 2
    ignore_rejected_judge: bool = False  # We do not ignore rejected judge attempts.
    forced_conversation_type: Optional[str] = None  # 'guided' or 'attempt
    use_thinking: bool = False
    force_thinking: bool = False

    # Reward config
    extra_penalty_for_rejected_judges: float = 0.25

    # Server settings
    server_port: int = 8005
    use_experimental_shared_memory: bool = False

    student_names: list[str | None] = field(
        default_factory=lambda: [
            "Alex",
            "Jamie",
            "Taylor",
            "Jordan",
            "Sam",
            "Casey",
            "Morgan",
            "Riley",
            None,
        ]
    )


@dataclass
class Dataset:
    name_or_path: str = "rd211/Big-Math-RL-Verified-Filtered"
    split: str = "train"
    ratio: float = 1.0


@dataclass
class DatasetConfig:
    train_datasets: list[Dataset] = field(default_factory=lambda: [Dataset()])
    max_train_examples: int = -1
    # Early-stopping validation split (train.eval_every_n_steps > 0). Empty
    # = no validation, the behaviour of every run before rerun-v2.
    eval_datasets: list[Dataset] = field(default_factory=list)
    max_val_examples: int = -1


@dataclass
class TrainConfig:
    # Credit each teacher turn with the student turn it elicited, instead of
    # broadcasting one trajectory-level advantage across every token.
    per_turn_rewards: bool = False
    per_turn_min_group: int = 4
    # "pooled" | "index_padded" -- see GRPOTrainer._per_turn_advantage_lists
    per_turn_baseline: str = "pooled"
    gradient_checkpointing: bool = True

    num_samples_per_problem: int = 8
    number_of_problems_per_batch: int = 16
    per_device_train_batch_size: int = 2

    lr_scheduler_type: str = "constant"
    optimizer: str = "paged_adamw_8bit"

    epochs: int = 1
    max_steps: int = -1
    deepspeed_config_path: Optional[str] = None

    beta: float = 0.001
    learning_rate: float = 5e-7

    mu: int = 2
    epsilon: float = 0.2

    batch_size_ref_model: int = 4
    save_policy_to_disk_every_n: int = 1
    # Write only the 16-bit weights at save_steps, not the DeepSpeed optimiser
    # state. For a 7.6B policy that is ~15GB per checkpoint instead of ~96GB
    # (measured), which is the difference between fitting and not fitting on a
    # quota'd home. The cost is that resume_from_checkpoint restores weights
    # with a FRESH optimiser -- no Adam moments, no LR-schedule position -- so
    # a mid-run crash does not resume bit-exactly. Leave False wherever there
    # is disk for it.
    save_only_model: bool = False
    # sdpa is the safe default (some flash-attn wheels predate newer GPU
    # archs); set to "flash_attention_2" on hardware where it's supported.
    attn_implementation: str = "sdpa"

    # ---- Early stopping (rerun-v2). eval_every_n_steps=0 disables it. ----
    # Every N steps the just-published policy plays one dialogue per
    # dataset.eval_datasets problem; the server scores them with the training
    # reward (POST /validate). Selection metric: mean per-dialogue return,
    # EMA-smoothed with early_stop_ema_alpha (1.0 = no smoothing). A step is a
    # new best only if it beats the previous best by more than
    # early_stop_min_delta (set from the measured noise floor). Training stops
    # after early_stop_patience evals without a new best. Steps whose val leak
    # rate exceeds the step-0 rate by more than early_stop_leak_slack cannot be
    # best (negative = no leak constraint). The best policy is copied to
    # <save_dir>/best; history persists in <save_dir>/early_stop.json across
    # resumes.
    eval_every_n_steps: int = 0
    early_stop_patience: int = 3
    early_stop_min_delta: float = 0.0
    # > 0: the improvement bar is this many standard errors of the current
    # eval's return (overrides early_stop_min_delta), so it holds across reward
    # scales. B1: the per-eval SE overstates the paired noise ~1.35x, so 0.75
    # reproduces a one-paired-SE bar.
    early_stop_min_delta_se: float = 0.0
    early_stop_ema_alpha: float = 1.0
    early_stop_leak_slack: float = -1.0
    # No early stop before this step, whatever the patience count says. Sparse
    # or noisy rewards (learning-only, judged engagement) stayed flat for the
    # first 60 steps and were stopped at best = step 0 under patience 3 alone.
    early_stop_min_steps: int = 0


@dataclass
class HuggingFaceConfig:
    name: str = "<model_name>"
    push_to_hub: bool = False


@dataclass
class LoggingConfig:
    wandb: bool = False
    wandb_project: str = "train_rl"
    wandb_run_name: str = "Qwen2.5-7B-Instruct"
    wandb_entity: Optional[str] = None
    run_group: str = "7b"
    wandb_tags: list[str] = field(default_factory=list)
    save_dir: str = "checkpoints"
    save_steps: int = 10
    # Where the per-step policy hand-off to the rollout server is staged.
    # Empty => <save_dir>/policy, the original behaviour.
    #
    # This is the hot path: save_policy_to_disk_every_n must stay 1 (with mu=1
    # the trainer sets the PPO ratio to 1 by construction and there is NO
    # importance correction, so stale rollout weights would be uncorrected
    # off-policy error), which means the full ~15GB policy is written before
    # EVERY step. Measured on this cluster: 3m21s to Kerberos NFS home versus
    # ~35s to node-local disk -- roughly 9 hours over a 200-step run.
    #
    # Safe to put on volatile local storage: the directory is written, read
    # once by the vLLM teacher on the SAME node, then deleted. It is not an
    # artifact. Keep save_dir itself on real storage for the checkpoints.
    policy_scratch_dir: str = ""


@dataclass
class RLTrainingConfigBase:
    """Everything shared by the RL training entry points EXCEPT the knowledge
    probe.

    The probe (`student_model`) lives on RLModelTrainingConfig below rather
    than here, so the engagement/OSIM arms do not carry a model they never
    load. TrainEngagementClassroom deliberately does not call
    Classroom.__init__, so nothing on that path can construct a probe -- but
    while the field sat on the shared base it still resolved to its default
    (neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8) and was written into every
    wandb config dump, where it read as a fourth model in the run.
    """
    train: TrainConfig = field(default_factory=TrainConfig)

    teacher_model: TeacherModelConfig = field(default_factory=TeacherModelConfig)
    judge_model: JudgeModelConfig = field(default_factory=JudgeModelConfig)
    reward_model: RewardModelConfig = field(default_factory=RewardModelConfig)

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    huggingface: HuggingFaceConfig = field(default_factory=HuggingFaceConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    skip_first_samples: int = 0

    seed: int = 42


@dataclass
class RLModelTrainingConfig(RLTrainingConfigBase):
    """Base config PLUS the knowledge probe.

    Used by the original RL path -- train_rl.py and vllm_server.py, which
    passes cfg.student_model straight into Classroom() -- and by
    config/train_rl/7b.yaml, which sets a `student_model:` block. Removing the
    field outright would make hydra reject that yaml, so it stays here and is
    simply absent from the engagement arms.
    """
    student_model: StudentModelConfig = field(default_factory=StudentModelConfig)
