"""GRPO training entry point for engagement-conditioned tutoring.

Adapted from train_rl.py; differences:
  - config class TrainEngagementRLConfig (adds engagement_model + reward weights)
  - rewards = judge-based engagement + learning (served by train_server.py)
    instead of solve-rate/thinking/end/length
  - attn_implementation = sdpa (no flash-attn build needed on Blackwell)
"""
from datetime import timedelta

import glob
import os
import re
import warnings

import hydra
import requests
import torch
import wandb
from accelerate import Accelerator, InitProcessGroupKwargs
from datasets import Dataset
from dotenv import load_dotenv
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
from transformers import AutoTokenizer, set_seed
from transformers.trainer_utils import get_last_checkpoint

from config.train_rl_engagement_model import TrainEngagementRLConfig
from src.grpo.config import ClassroomGRPOConfig
from src.grpo.trainer import ClassroomGRPOTrainer
from src.utils.utils import init_logger, local_model_path
from utils.data import load_datasets

warnings.filterwarnings("ignore")
load_dotenv()

logger = init_logger()


def _last_complete_checkpoint(save_dir):
    """Newest checkpoint-N under save_dir that was FULLY written, else None.

    get_last_checkpoint returns the highest N without looking inside it. A job
    killed by the Slurm time limit mid-save leaves checkpoint-N holding the
    DeepSpeed global_step* state but not trainer_state.json, which HF writes
    last -- and resuming into that dies at once with FileNotFoundError. That
    is what killed osim_v9's third job (3350477): checkpoint-225 had 16 of 22
    files. trainer_state.json is the completeness marker, so skip anything
    without it, loudly, and fall back to the previous checkpoint.
    """
    if not os.path.isdir(save_dir):
        return None
    cands = []
    for d in os.listdir(save_dir):
        m = re.fullmatch(r"checkpoint-(\d+)", d)
        if m and os.path.isdir(os.path.join(save_dir, d)):
            cands.append((int(m.group(1)), os.path.join(save_dir, d)))
    for _, path in sorted(cands, reverse=True):
        if os.path.isfile(os.path.join(path, "trainer_state.json")):
            return path
        logger.warning(
            f"Skipping incomplete checkpoint {path}: no trainer_state.json "
            "(interrupted mid-save); falling back to an earlier one."
        )
    return None

cs = ConfigStore.instance()
cs.store(name="config", node=TrainEngagementRLConfig)


def construct_per_turn_reward_fn(server_port: int):
    """Fetch ragged per-student-turn rewards for a batch of completions.
    Weighting is applied server-side (reward.learning_weight / engagement_weight
    / terminal_weight), unlike the trajectory path which weights here."""
    def fn(completions):
        response = requests.post(
            f"http://localhost:{server_port}/get_per_turn_rewards",
            json={"conversations": list(completions)},
        )
        response.raise_for_status()
        return response.json()

    return fn


def construct_judge_reward_func(endpoint: str, server_port: int, weight: float):
    def reward_func(completions, **kwargs):
        response = requests.post(
            f"http://localhost:{server_port}/{endpoint}",
            json={"conversations": completions},
        )
        response.raise_for_status()
        return [weight * r for r in response.json()]

    reward_func.__name__ = endpoint
    return reward_func


@hydra.main(config_path="config/train_rl", version_base=None)
def main(cfg: TrainEngagementRLConfig):

    default_config = OmegaConf.structured(TrainEngagementRLConfig)
    cfg = OmegaConf.merge(default_config, cfg)

    model_config = cfg.teacher_model
    train_config = cfg.train
    logging_config = cfg.logging
    data_config = cfg.dataset

    set_seed(cfg.seed)

    kwargs = [InitProcessGroupKwargs(timeout=timedelta(hours=10))]
    accelerator = Accelerator(kwargs_handlers=kwargs)

    if accelerator.is_main_process:
        logger.info("Resolved config:\n" + OmegaConf.to_yaml(cfg))

    if logging_config.wandb and accelerator.is_main_process:
        wandb.init(
            project=logging_config.wandb_project,
            name=logging_config.wandb_run_name,
            entity=logging_config.wandb_entity,
            group=logging_config.run_group,
            tags=logging_config.wandb_tags,
            config=OmegaConf.to_object(cfg),
        )
    accelerator.wait_for_everyone()

    model_kwargs = dict(
        trust_remote_code=True,
        attn_implementation=train_config.attn_implementation,
        torch_dtype=torch.bfloat16,
        use_cache=False if train_config.gradient_checkpointing else True,
    )
    # local_model_path, not the raw id: transformers >=4.57.3 hits the Hub API
    # for any vocab >100k tokenizer (Qwen2.5-7B is 152064) and dies under
    # HF_HUB_OFFLINE=1. See src/utils/utils.local_model_path.
    tokenizer = AutoTokenizer.from_pretrained(
        local_model_path(model_config.model_name_or_path), trust_remote_code=True
    )

    logger.info(f"Loading datasets from {data_config.train_datasets}")
    train_dataset, val_dataset = load_datasets(data_config, cfg.seed)
    logger.info(f"Loaded {len(train_dataset)} training examples")
    if train_config.eval_every_n_steps > 0 and val_dataset is None:
        raise ValueError(
            "train.eval_every_n_steps > 0 but dataset.eval_datasets loaded "
            "nothing; early stopping would silently never run.")
    if val_dataset is not None:
        # The val split must never overlap training: early stopping on
        # problems the policy has trained on selects for memorisation.
        overlap = set(val_dataset["problem"]) & set(train_dataset["problem"])
        if overlap:
            raise ValueError(f"{len(overlap)} validation problems are also in "
                             "the training set")
        logger.info(f"Loaded {len(val_dataset)} validation examples")

    train_dataset: Dataset = train_dataset.map(
        # `solution` is carried through when present so the teacher prompt can
        # render its reference-solution block. Datasets without the column pass
        # None and the block stays empty.
        lambda ex: {"prompt": ex["problem"], "answer": ex["answer"],
                    "solution": ex.get("solution")},
        num_proc=4,
        desc="Applying template",
    )

    engagement_reward = construct_judge_reward_func(
        "get_engagement_reward",
        cfg.generation.server_port,
        cfg.reward.engagement_weight,
    )
    learning_reward = construct_judge_reward_func(
        "get_learning_reward",
        cfg.generation.server_port,
        cfg.reward.learning_weight,
    )

    trainer = ClassroomGRPOTrainer(
        model=model_config.model_name_or_path,
        reward_funcs=[learning_reward, engagement_reward],
        args=ClassroomGRPOConfig(
            gradient_accumulation_steps=cfg.train.num_samples_per_problem
            * cfg.train.number_of_problems_per_batch
            // cfg.train.per_device_train_batch_size
            // accelerator.num_processes,
            gradient_checkpointing=train_config.gradient_checkpointing,
            num_generations=cfg.train.num_samples_per_problem,
            per_device_train_batch_size=cfg.train.per_device_train_batch_size,
            num_iterations=cfg.train.mu,
            epsilon=cfg.train.epsilon,
            beta=cfg.train.beta,
            learning_rate=cfg.train.learning_rate,
            optim=cfg.train.optimizer,
            bf16=True,
            run_name=cfg.logging.wandb_run_name,
            model_init_kwargs=model_kwargs,
            hub_model_id=cfg.huggingface.name,
            hub_private_repo=False,
            report_to=["wandb"] if logging_config.wandb else [],
            save_strategy="steps",
            lr_scheduler_type=train_config.lr_scheduler_type,
            num_train_epochs=train_config.epochs,
            max_steps=train_config.max_steps,
            max_completion_length=model_config.vllm.max_length,
            logging_steps=1,
            save_steps=cfg.logging.save_steps,
            save_on_each_node=False,
            # False keeps the full DeepSpeed checkpoint (weights + fp32 Adam
            # state): ~96GB each, measured. True drops it to ~15GB of 16-bit
            # weights at the cost of exact mid-run resume -- see TrainConfig.
            save_only_model=train_config.save_only_model,
            save_total_limit=2,  # 96GB each full / ~15GB weights-only
            output_dir=cfg.logging.save_dir,
            max_grad_norm=1.0,
            temperature=cfg.teacher_model.vllm.temperature,
            vllm_server_port=cfg.generation.server_port,
            use_experimental_shared_memory=cfg.generation.use_experimental_shared_memory,
            batch_size_reference_model=cfg.train.batch_size_ref_model,
            # Dr.GRPO: raw advantages. std-normalization turned all-zero-reward
            # batches into amplified noise (v0 collapse at ~step 95).
            scale_rewards=False,
            per_turn_rewards=cfg.train.per_turn_rewards,
            per_turn_min_group=cfg.train.per_turn_min_group,
            per_turn_baseline=cfg.train.per_turn_baseline,
            save_policy_to_disk_every_n_steps=cfg.train.save_policy_to_disk_every_n,
            # Must resolve to the SAME directory train_server.py hands the
            # teacher engine as model_save_path, or the trainer writes new
            # weights somewhere the rollout server never looks and the policy
            # silently generates with its step-0 weights for the whole run.
            policy_dir=(cfg.logging.policy_scratch_dir or None),
        ),
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )

    last_ckpt = None
    if os.path.isdir(cfg.logging.save_dir):
        last_ckpt = _last_complete_checkpoint(cfg.logging.save_dir)
        logger.info(f"Last checkpoint: {last_ckpt}")
        # A checkpoint written with save_only_model=true has weights but no
        # sharded optimiser state, and DeepSpeed refuses it with a bare
        # "Can't find a valid checkpoint at ...". Passing it to train() is
        # therefore guaranteed to fail -- which is exactly what happened when
        # the watchdog tried to restart a stalled run into its own checkpoint,
        # burning three attempts on an error that could never succeed.
        # Fail HERE, before the engines are loaded, and say what to do instead.
        if last_ckpt and not glob.glob(os.path.join(last_ckpt, "global_step*")):
            raise RuntimeError(
                f"{last_ckpt} has no global_step* directory, so it carries no "
                "optimiser state and DeepSpeed cannot resume from it (it was "
                "written with train.save_only_model=true).\n"
                "Either point logging.save_dir at a fresh directory, or warm-"
                "restart from the weights:\n"
                f"  teacher_model.model_name_or_path={last_ckpt} \\\n"
                "  logging.save_dir=<new dir> +seed=<new seed>\n"
                "Note a warm restart resets the Adam moments; it is not a "
                "bit-exact continuation."
            )

    if val_dataset is not None and train_config.eval_every_n_steps > 0:
        trainer.val_examples = [
            {"prompt": ex["problem"], "answer": ex["answer"],
             "solution": ex.get("solution")}
            for ex in val_dataset
        ]
        trainer.early_stop = {
            "eval_every": train_config.eval_every_n_steps,
            "patience": train_config.early_stop_patience,
            "min_delta": train_config.early_stop_min_delta,
            "min_delta_se": train_config.early_stop_min_delta_se,
            "ema_alpha": train_config.early_stop_ema_alpha,
            "leak_slack": train_config.early_stop_leak_slack,
            "min_steps": train_config.early_stop_min_steps,
            "best_dir": os.path.join(cfg.logging.save_dir, "best"),
            "state_path": os.path.join(cfg.logging.save_dir, "early_stop.json"),
        }
        logger.info(f"Early stopping ENABLED: {trainer.early_stop}")

    logger.info("Training...")
    # Per-turn credit assignment needs a channel to the server's ragged per-turn
    # rewards; TRL's reward_funcs interface only returns scalars. Without this
    # the trainer silently falls back to trajectory-level advantages.
    if cfg.train.per_turn_rewards:
        trainer.per_turn_reward_fn = construct_per_turn_reward_fn(
            cfg.generation.server_port
        )
        logger.info("Per-turn credit assignment ENABLED")
    else:
        logger.info("Per-turn credit assignment disabled (trajectory-level)")

    train_results = trainer.train(resume_from_checkpoint=last_ckpt)
    logger.info("Training complete!")
    logger.info(train_results)

    trainer.model.config.use_cache = True
    trainer.save_model(logging_config.save_dir + "/model")

    if cfg.huggingface.push_to_hub:
        logger.info("Pushing to hub...")
        trainer.push_to_hub()


if __name__ == "__main__":
    main()
