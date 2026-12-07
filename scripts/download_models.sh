#!/bin/bash
# Download the base models, student simulators, judges and baselines into models/.
set -euo pipefail
cd "$(dirname "$0")/.."
get(){ hf download "$1" --local-dir "models/$2"; }
get Qwen/Qwen2.5-7B-Instruct            Qwen2.5-7B-Instruct    # tutor base (UserLM runs)
get Qwen/Qwen3-8B                       Qwen3-8B               # tutor base (OSIM runs)
get microsoft/UserLM-8b                 UserLM-8b              # student simulator
get cmu-lti/osim-8b                     osim-8b                # student simulator
get openai/gpt-oss-20b                  gpt-oss-20b            # judge
get meta-llama/Llama-3.1-8B-Instruct    Llama-3.1-8B-Instruct  # assistant-model student; solve probe
# Baselines
get eth-nlped/TutorRL-7B                TutorRL-7B
get CogBase-USTC/SocraticLM             SocraticLM
# Extra judges used to re-score dialogues
get google/gemma-3-27b-it               gemma-3-27b-it
get Qwen/Qwen3-32B                      Qwen3-32B
# SocraticLM with YaRN rope scaling (factor 4), so it fits the 16k-token dialogues.
python - <<'PY'
import json, shutil
shutil.copytree("models/SocraticLM", "models/SocraticLM-yarn16k", dirs_exist_ok=True)
c = json.load(open("models/SocraticLM-yarn16k/config.json"))
c["rope_scaling"] = {"type": "yarn", "rope_type": "yarn", "factor": 4.0,
                     "original_max_position_embeddings": 4096}
json.dump(c, open("models/SocraticLM-yarn16k/config.json", "w"), indent=2)
PY
