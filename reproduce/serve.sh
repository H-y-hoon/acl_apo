#!/usr/bin/env bash
# 사전에 nvidia-smi로 확인한 GPU 한 장에서 터미널별로 한 모델을 실행한다.
set -euo pipefail
cd "$(dirname "$0")/../research_colabo/jiyul-poc-repro"
bin="$PWD/.venv-vllm/bin"
export PATH="$bin:$PATH" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${GPU:?GPU 번호를 지정하세요}"
hub=${HF_HUB_CACHE:?HF_HUB_CACHE 경로를 설정하세요}
case "${1:-}" in
  qwen)
    model="$hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
    args=(--port 8004 --served-model-name qwen3.8-27b --reasoning-parser qwen3
          --language-model-only --gdn-prefill-backend triton --max-num-seqs 256
          --gpu-memory-utilization "${MEM:-0.43}" --max-model-len 65536)
    ;;
  llama)
    model="$hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659"
    args=(--port 8002 --served-model-name llama-3.1-8b-instruct
          --gpu-memory-utilization "${MEM:-0.20}" --max-model-len 32768)
    ;;
  *) echo "사용법: GPU=0 bash reproduce/serve.sh qwen|llama" >&2; exit 2 ;;
esac
test -f "$model/config.json" || { echo "모델 경로 확인 필요: $model" >&2; exit 1; }
exec "$bin/vllm" serve "$model" --host 127.0.0.1 "${args[@]}"
