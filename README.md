# Optimizing Tutor LLMs for Pedagogy While Maintaining Student Engagement

Code for training LLM math tutors with multi-turn reinforcement learning against
simulated students that can lose interest and leave the conversation.

The tutor talks with a student simulator for up to 15 messages. Each tutor turn
is rewarded with

- **learning**: an LLM judge (gpt-oss-20b) scores how much the student's next turn
  shows progress, understanding and misconception repair; the reward is zero on
  turns where the tutor gives away the answer;
- **engagement**: how unlikely the student simulator is to end the conversation
  after the tutor's turn (the surprisal of its end-of-conversation token).

The two are combined as `learning + w * engagement`. Training uses GRPO.

Two student simulators are used:

| Student | Tutor base model | Problems |
|---|---|---|
| [UserLM-8b](https://huggingface.co/microsoft/UserLM-8b) | Qwen2.5-7B-Instruct | Big-Math |
| [OSIM-8b](https://huggingface.co/cmu-lti/osim-8b) with a disengaged persona | Qwen3-8B | OpenR1-Math |

## Setup

All runs used one node with 4 GH200 GPUs and the container in `docker/`
(NVIDIA vLLM image 25.12; vLLM 0.12, transformers 4.57, TRL 1.17). Without the
container, `pip install -r requirements.txt`.

Download the models into `models/`:

```bash
bash scripts/download_models.sh
```

## Data

`data/` holds the splits used in the paper; each folder's `manifest.json` lists
the source dataset, seed and file hashes.

- `data/big_math_v2/`: Big-Math (train / 200 val / 500 test), from
  `rd211/Big-Math-RL-Verified-Filtered` via `utils/split_bigmath.py`.
- `data/openr1_full/`: OpenR1-Math (200 val / 500 test). The training file is too
  large for git; rebuild it with `utils/build_osim_dataset.py` (stages `prefilter`
  and `assemble-full`) and check it against the hash in the manifest.
- `data/big_math_v2_solutions/`: the Big-Math test set with worked solutions,
  needed by the SocraticLM baseline (`utils/gen_worked_solutions.py`).

## Training

One config per run in `config/train_rl/`:

| Configs | What they are |
|---|---|
| `v2-userlm-w{0,0.25,0.5,1,inf}` | UserLM student, engagement weight w (`winf` = engagement only) |
| `v2-osim-w{0,0.25,0.5,1,inf}` | OSIM student, same weights |
| `v2-userlm-abl-*` | ablations of the reward (judged engagement, no leak gate, no zero reward on truncation, no zero padding) |
| `v2-asst-llama-w0.5` | Llama-3.1-8B-Instruct as the student instead of a user model |

```bash
bash scripts/train.sh v2-userlm-w0.25
```

Checkpoints are written to `runs/<config>/`; the one selected on the validation
set is `runs/<config>/best`.

## Evaluation

`scripts/eval.sh` runs judged test dialogues for a list of tutors. Each line of a
list gives a name, a checkpoint and any extra settings.

```bash
bash scripts/eval.sh userlm scripts/cells/userlm.txt   # UserLM student, Big-Math
bash scripts/eval.sh osim   scripts/cells/osim.txt     # OSIM student, OpenR1
```

| List | Contents |
|---|---|
| `userlm.txt`, `osim.txt` | trained tutors, base models and baselines (TutorRL-7B, SocraticLM, gpt-oss-20b) |
| `transfer_<student>_<problems>.txt` | tutors tested with the other student and/or the other problem set |

The UserLM and OSIM test setups are pinned by `config/eval/manifests/`.

## Further analyses

| Script | What it does |
|---|---|
| `rescore_per_turn.py` | per-turn learning and engagement rewards for saved test dialogues |
| `utils/rejudge.py`, `utils/rejudge_summary.py` | re-score saved dialogues with other judges (Gemma-3-27B, Qwen3-32B) |
| `utils/check_solved.py` | check whether the student reached the reference answer, without a judge (math-verify) |
| `utils/solve_probe.py`, `utils/probe_breakdown.py` | solve-rate probe: a fixed model solves each problem before and after reading the dialogue |
| `utils/val_rollouts.py`, `utils/rescore_quit.py` | calibrate the engagement signal (the quit-surprisal range in the configs) from base-tutor rollouts |
| `utils/compare_val.py` | compare runs on their validation dialogues with one common reward |
| `utils/collate_judged.py` | collect eval results into one table |

## Human evaluation

`human_eval/` contains the pairwise study run on Prolific, comparing our tutor
with TutorRL-7B on the same problems and UserLM student:

- `sample_pairs.py`, `make_prolific*.py`: build the rating items (chats side by
  side, sides randomised); `latex_plain.py` turns LaTeX into plain text.
- `prolific*/`: the items, questions and instructions shown to raters.
- `prolific_upload.py`: upload items to Prolific AI Task Builder as a draft
  (needs a Prolific API token in `$PROLIFIC_TOKEN`).
- `analyze_prolific.py`: download and unblind the ratings and run the sign tests.

## Code layout

| Path | Contents |
|---|---|
| `train_rl_engagement.py` | GRPO training entry point |
| `train_server.py` | rollout and reward server used during training |
| `train_engagement_classroom.py`, `train_osim_classroom.py` | tutor-student dialogues and rewards for UserLM and OSIM |
| `engagement_classroom.py`, `osim_classroom.py` | the same dialogues for evaluation |
| `judge_rewards.py` | learning and engagement judge prompts and score parsing |
| `eval_judged.py` | judged test evaluation |
| `src/` | GRPO trainer, vLLM engines, base dialogue loop |
| `config/` | Hydra config classes, training configs, DeepSpeed config |
| `prompt_templates/` | tutor, student and judge prompts |

## Acknowledgements

This code builds on [PedagogicalRL / TutorRL](https://github.com/eth-lre/PedagogicalRL)
(CC-BY-4.0).
