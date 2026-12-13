#!/usr/bin/env bash
# Qwen3.8-27B-FP8을 vLLM으로 띄운다. API(Claude) 대신 최적화기·judge 역할을 맡기는 로컬 큰 모델(2026-12-10부터).
# GPU1의 두 번째 MIG 칸(71GB)을 혼자 쓴다고 보고 MEM 0.85로 잡는다. MIG 없는 H200 한 장에 Llama와 함께 띄우면 GPU=0 MEM=0.43. 띄우기 전에 nvidia-smi로 칸이 비었는지 확인한다.
# 설정은 vLLM 레시피(recipes.vllm.ai/Qwen/Qwen3.8-27B)를 따른다: --reasoning-parser qwen3. 텍스트만 쓰므로 --language-model-only.
# setsid: 호출한 셸이 끝나도 서버가 함께 죽지 않게 한다. GDN prefill은 FlashInfer JIT 대신 triton(첫 실행 때 엔진이 컴파일 중 멈췄다).
# --max-num-seqs 256: 기본 1024는 선형 어텐션(Mamba) 캐시 칸 563개를 넘어 시작이 거부된다.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

GPU=${GPU:-MIG-ef8d9521-b326-530f-bf9a-10290a7a51fb}
MEM=${MEM:-0.85}
MAX_LEN=${MAX_LEN:-32768}
PORT=${PORT:-8004}
HUB=${HF_HUB_CACHE:-/home/.cache/huggingface/hub}  # etri12 shared cache; set HF_HUB_CACHE on another server
VENV=$(cd ../.venv-vllm/bin && pwd)

PATH=$VENV:$PATH CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 HF_HUB_CACHE=$HUB setsid nohup $VENV/vllm serve Qwen/Qwen3.8-27B-FP8 \
  --port "$PORT" --served-model-name qwen3.8-27b \
  --reasoning-parser qwen3 --language-model-only --gdn-prefill-backend triton --max-num-seqs 256 \
  --gpu-memory-utilization "$MEM" --max-model-len "$MAX_LEN" > logs/qwen3.8-27b-$PORT.log 2>&1 &
PID=$!; echo "$PID" > logs/qwen3.8-27b-$PORT.pid

until curl -sf "http://localhost:$PORT/health" >/dev/null; do
  kill -0 "$PID" 2>/dev/null || { echo "server on :$PORT exited; see logs/qwen3.8-27b-$PORT.log"; exit 1; }
  sleep 5
done
echo "ready :$PORT"
