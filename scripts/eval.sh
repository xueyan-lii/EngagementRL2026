#!/bin/bash
# Judged test evaluation on a single node with 3 GPUs (tutor, student, judge).
#   bash scripts/eval.sh userlm scripts/cells/userlm.txt
#   bash scripts/eval.sh osim   scripts/cells/transfer_osim_bigmath.txt
# The first argument is the student (userlm | osim | llama); the second is a list
# of tutors, one per line: "name | checkpoint | extra Hydra overrides".
# Writes logs/eval/<list name>/<name>.json (scores) and <name>_dialogues.jsonl.
set -uo pipefail
cd "$(dirname "$0")/.."
SIM=${1:?student: userlm|osim|llama}; CELLS=${2:?cells file}
OUT=${OUTDIR:-logs/eval/$(basename "$CELLS" .txt)}; mkdir -p "$OUT"

if [[ $SIM == llama ]]; then   # Llama-3.1-8B-Instruct playing the student, Big-Math
  COMMON="simulator=osim persona_path=prompt_templates/personas/osim_disengaged.txt
    engagement_model.model_name_or_path=models/Llama-3.1-8B-Instruct
    ++generation.max_tokens_in_conversation=6000 ++teacher_model.vllm.max_length=16384
    ++engagement_model.vllm.max_length=16384"
  DATA="++dataset.eval_datasets=[{name_or_path: data/big_math_v2, split: test, ratio: 1.0}]"
  TOK=models/Qwen2.5-7B-Instruct; MAN=""
elif [[ $SIM == osim ]]; then
  COMMON="simulator=osim persona_path=prompt_templates/personas/osim_disengaged.txt
    engagement_model.model_name_or_path=models/osim-8b
    ++generation.max_tokens_in_conversation=12000 ++teacher_model.vllm.max_length=16384
    ++engagement_model.vllm.max_length=16384"
  DATA="++dataset.eval_datasets=[{name_or_path: data/openr1_full, split: test, ratio: 1.0}]"
  TOK=models/Qwen3-8B; MAN=config/eval/manifests/v2_osim.json
else
  COMMON="simulator=userlm engagement_model.model_name_or_path=models/UserLM-8b"
  DATA="++dataset.eval_datasets=[{name_or_path: data/big_math_v2, split: test, ratio: 1.0}]"
  TOK=models/Qwen2.5-7B-Instruct; MAN=config/eval/manifests/v2_userlm.json
fi
# The manifest pins the test set and eval settings; transfer lists change the
# problem set, so they run without it.
[[ "$(basename "$CELLS")" == transfer_* ]] && MAN=""

grep -v '^\s*#' "$CELLS" | grep -v '^\s*$' | while IFS='|' read -r name teacher extra; do
  name=$(echo $name); teacher=$(echo $teacher)
  [[ -f "$OUT/$name.json" ]] && { echo "[skip] $name"; continue; }
  args=()
  [[ "$extra" == *eval_datasets* ]]       || args+=("$DATA")
  [[ "$extra" == *teacher_prompt_path* ]] || args+=("++generation.teacher_prompt_path=prompt_templates/teacher_prompt_no_end.txt")
  [[ "$extra" == *tokenizer_to_use* ]]    || args+=("++generation.tokenizer_to_use=$TOK")
  [[ -n "$MAN" ]] && args+=("++manifest_path=$MAN")
  argstr=""; for a in "${args[@]}"; do argstr+=" '$a'"; done
  echo "=== $name ($teacher)"
  eval python -u eval_judged.py --config-name judged \
    "teacher_model.model_name_or_path='$teacher'" \
    judge_model.model_name_or_path=models/gpt-oss-20b \
    "run_name='$name'" "out_dir='$OUT'" $COMMON \
    $argstr \
    ++dataset.max_val_examples=-1 ++generation.defer_judge_model=false \
    "++teacher_model.vllm.gpu_ids='[0]'" ++teacher_model.vllm.gpu_memory_utilization=0.85 \
    "++engagement_model.vllm.gpu_ids='[1]'" ++engagement_model.vllm.gpu_memory_utilization=0.85 \
    "++judge_model.vllm.gpu_ids='[2]'" ++judge_model.vllm.gpu_memory_utilization=0.85 \
    $extra < /dev/null
done
python utils/collate_judged.py --dir "$OUT"
