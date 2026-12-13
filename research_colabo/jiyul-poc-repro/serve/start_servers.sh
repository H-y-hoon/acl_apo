#!/usr/bin/env bash
# Llama-3.1-8B-Instruct(task_llm)를 vLLM으로 띄운다. 최적화·judge는 Claude API라 서버가 없다(2026-12-04부터).
# GPU는 다른 사용자와 공유하므로 띄우기 전에 nvidia-smi로 확인한다. 0.25로는 KV 캐시가 1.15G만 남아 뜨지 않았다.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

# etri12 GPUs are split by MIG into two 71GB instances each, so an index like 1 means the second instance of GPU0.
# Pick one with a MIG UUID from `nvidia-smi -L` (GPU1's first instance: MIG-c68f00c9-42bd-5371-ab58-fd28b55d6504).
# On a whole H200 without MIG shared with Qwen: GPU=0 MEM=0.20.
GPU=${GPU:-0}
MEM=${MEM:-0.40}
MAX_LEN=${MAX_LEN:-32768}
PORT=${PORT:-8002}  # experiment session 2 runs a second server on 8003
HUB=${HF_HUB_CACHE:-/home/.cache/huggingface/hub}  # etri12 shared cache; set HF_HUB_CACHE on another server
VENV=$(cd ../.venv-vllm/bin && pwd)  # absolute: vLLM compiles from other directories, where a relative PATH entry misses ninja

# vLLM이 컴파일할 때 venv의 ninja를 찾도록 PATH에 넣는다. 모델은 공용 HF 캐시에 있어 오프라인으로 읽는다.
PATH=$VENV:$PATH CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 HF_HUB_CACHE=$HUB nohup $VENV/vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --port "$PORT" --served-model-name llama-3.1-8b-instruct \
  --gpu-memory-utilization "$MEM" --max-model-len "$MAX_LEN" > logs/llama-3.1-8b-$PORT.log 2>&1 &
PID=$!; echo "$PID" > logs/llama-3.1-8b-$PORT.pid

until curl -sf "http://localhost:$PORT/health" >/dev/null; do
  kill -0 "$PID" 2>/dev/null || { echo "server on :$PORT exited; see logs/llama-3.1-8b-$PORT.log"; exit 1; }
  sleep 5
done
echo "ready :$PORT"
