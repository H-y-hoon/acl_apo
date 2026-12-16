# 다른 서버에서 APO 연구 이어가기

2026-12-16에 사용한 환경은 Ubuntu 22.04 x86_64, H200 한 장(MIG 꺼짐), NVIDIA 드라이버 580.126.20, Python 3.12.16이다. 먼저 [작업 규칙](../AGENTS.md), [연구 기억](../MEMORY.md), [진행 상황](../TODO.md)을 확인한다.

## 1. 코드와 비공개 기록 복원

일부 분석 코드는 저장소 루트에서 세 단계 위의 경로를 기준으로 캐시와 zstd를 찾는다. 아래 배치를 유지한다. `BASE`는 새 서버의 보존 경로로 바꿀 수 있다.

```bash
export BASE="$HOME"
export HF_HUB_CACHE="$BASE/.cache/huggingface/hub"
export PYTHONNOUSERSITE=1
export PATH="$BASE/miniconda3/bin:$PATH"
export REPO="$BASE/workspace/acl_apo/APO"
```

- 비공개 이관 폴더를 받았다면 그 안에서 `bash restore.sh "$BASE"`를 한 번 실행한다. 백업 시점의 Git 이력과 미커밋 작업까지 복원한다.
- GitHub를 이용할 때는 이 안내문이 포함된 커밋을 위 `$REPO` 경로에 새로 복제한다. **빈 로그 경로에서만** 비공개 이관 폴더의 `sha256sum -c SHA256SUMS`가 통과한 뒤 `tar -xkzf research.tar.gz -C "$REPO"`로 데이터를 넣는다. 두 방식 중 하나만 사용한다.

고정 3쌍이 담긴 `experiment_data.tar.zst`와 실험별 `logs/`는 공개하지 않는다. [표본](../memory/samples.md)과 저장된 순서를 그대로 사용한다. 과거 PID 파일은 현재 서버의 프로세스와 무관하다.

## 2. 환경 준비

`$BASE/miniconda3/bin/`에 conda와 zstd가 있어야 한다. 다른 위치에 설치한 경우 해당 경로에 맞게 연결한다. Llama 접근 권한이 있는 계정으로 사용자가 직접 HF에 로그인한다. HF 토큰과 Claude 인증 정보는 복사하거나 커밋하지 않는다.

```bash
cd "$REPO/research_colabo/jiyul-poc-repro"
test -x "$BASE/miniconda3/bin/zstd" || exit 1
for env in .venv .venv-vllm; do
  conda create -y -p "$PWD/$env" -c conda-forge --override-channels python=3.12.16 pip=26.3.1
done
.venv/bin/python -m pip install -r requirements.venv.freeze.txt
.venv-vllm/bin/python -m pip install packaging==26.4
.venv/bin/hf auth login
bash setup_new_server.sh
.venv/bin/python -m pip check
.venv-vllm/bin/python -m pip check
```

설치 스크립트가 두 환경의 고정 패키지와 네 가지 HF 리비전, NLTK 데이터를 받는다. 기존 환경에서는 사용자 경로에서 불러오던 `defusedxml==0.7.1`도 실험 환경의 고정 목록에 포함되어 있다.

## 3. 저장된 결과 확인

아래 두 검사는 GPU와 API를 쓰지 않는다. 첫 검사는 표본과 판정 기록을 확인한다. 두 번째는 기존 판정으로 [최근 결과](../research_colabo/jiyul-poc-repro/analysis/feedback_generalization/결과.md)를 다시 집계해 기존 JSON과 바이트 단위로 비교한다.

```bash
cd "$REPO/research_colabo/jiyul-poc-repro"
.venv/bin/python -B "$REPO/reproduce/check.py"
test -f analysis/feedback_generalization/results.json && OPENBLAS_NUM_THREADS=1 .venv/bin/python -B -m analysis.feedback_generalization.analyze
```

## 4. 새 실험 준비

GPU 점유와 포트를 확인한다. 새 실험이 승인되면 위 환경 변수를 설정한 터미널 두 개에서 각각 하나씩 실행한다. 기본 메모리 비율은 H200 한 장용이다. 다른 GPU에서는 가용량에 맞춰 `GPU`와 `MEM`을 지정한다.

```bash
nvidia-smi
GPU=0 bash "$REPO/reproduce/serve.sh" qwen
# 별도 터미널에서 실행
GPU=0 bash "$REPO/reproduce/serve.sh" llama
```

`127.0.0.1`의 8004(Qwen), 8002(Llama)에서 각각 `/health`를 확인한다. Claude를 사용할 때는 사용자가 `ANTHROPIC_API_KEY`와 `ANTHROPIC_WORKSPACE_ID`를 별도로 설정한다. 새 생성 결과는 모델 서비스와 하드웨어에 따라 달라질 수 있다. 기존 출력은 보존하고 새 실험은 새 경로에서 실행한다.
