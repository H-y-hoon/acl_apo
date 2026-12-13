#!/usr/bin/env bash
# Rebuild the experiment environment on a new server (2026-12-13). Run from this folder (jiyul-poc-repro/).
#   1. two conda-forge envs: .venv (experiments) and .venv-vllm (vLLM servers), from the frozen package lists
#      taken on etri12 (requirements.venv.freeze.txt, requirements.vllm.freeze.txt). Python 3.12.
#   2. models and data from the Hugging Face Hub at the same revisions as on etri12 (config.TASK_TOKENIZER pins the
#      Llama snapshot). Llama is gated: log in first (`.venv/bin/hf auth login`) with an account that has access.
#   3. nltk punkt_tab (sentence splitting in some analysis scripts).
# Needs conda (Miniforge/Miniconda). Anaconda's default channels need a terms acceptance, so only conda-forge is used.
#   HF_HUB_CACHE=/path/to/hub ./setup_new_server.sh        # where the models go (default ~/.cache/huggingface/hub)
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}

for env in .venv .venv-vllm; do
  if [ ! -x "$env/bin/python" ]; then
    conda create -y -p "$env" -c conda-forge --override-channels python=3.12 pip
  fi
done
.venv/bin/pip install -r requirements.venv.freeze.txt
.venv-vllm/bin/pip install -r requirements.vllm.freeze.txt

HF=.venv/bin/hf
$HF download meta-llama/Llama-3.1-8B-Instruct --revision 0e9e39f249a16976918f6564b8830bc894c89659
$HF download Qwen/Qwen3.8-27B-FP8 --revision c3a462cc3d38cf351f3b26cbd763469eeb74ef81
$HF download bert-base-uncased --revision 86b5e0934494bd15c9632b12f734a8a67f723594
$HF download knkarthick/samsum --repo-type dataset --revision 6b929ff10edec703164e3ddb2e94aae058c9ab5f

.venv/bin/python -c "import nltk; nltk.download('punkt_tab')"

echo "done. HF_HUB_CACHE=$HF_HUB_CACHE  (put 'export HF_HUB_CACHE=$HF_HUB_CACHE' in ~/.bashrc)"
