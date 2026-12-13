# 새 서버로 옮기기 (2026-12-13 작성)

etri12(H200, MIG 분할)에서 하던 APO 실험을 다른 H200 서버(MIG 없음)에서도 이어 가기 위한 안내다. 코드와 문서는 이 비공개 저장소로, 실험 산출물은 묶음 파일로, 모델과 가상환경은 새 서버에서 다시 받는다.

## 저장소에 있는 것 / 없는 것
- 있음: `CLAUDE.md`, 구현 명세·설계 카드·실험 규약, `CriSPO/`(amazon-science/CriSPO 커밋 411864a 위에 우리 수정과 `experiments/jiyul/`), 서버 스크립트(`serve/`), 문헌 조사(`critic-apo-novelty/`), Claude 메모리 사본(`handoff/claude_memory/`).
- 없음: `CriSPO/data/`(실험 산출물), `logs/`, 가상환경, 모델, API 키·`.env`, `yul_collabo/`(따로 공개 저장소), `spo-repro/`(닫은 SPO 재현), `.bertscore_pkgs/`.
- etri12의 `CriSPO/.git`은 `CriSPO/.git.upstream-crispo/`로 이름을 바꿔 두었다(원본 CriSPO 기록. 저장소에는 넣지 않음).

## 새 서버에서 할 일
1. 저장소를 같은 이름으로 받는다: `git clone <비공개 저장소> APO` (경로가 `.../APO/research_colabo/...`가 되도록).
2. conda(Miniforge 권장)가 없으면 설치한다.
3. 모델 받을 곳을 정하고 HF에 로그인한다(Llama는 접근 승인 필요).
   - `export HF_HUB_CACHE=/원하는/경로/hub` 를 `~/.bashrc`에 넣는다.
4. `cd research_colabo/jiyul-poc-repro && ./setup_new_server.sh`
   - 가상환경 둘(`.venv`, `.venv-vllm`)을 etri12와 같은 패키지 버전으로 만들고, Llama-3.1-8B·Qwen3.8-27B-FP8·bert-base-uncased·SAMSum을 etri12와 같은 리비전으로 받는다.
5. 실험 산출물 옮기기(etri12에서 루프가 끝난 뒤):
   - etri12: `./data_bundle.sh pack` → `jiyul_data.tar.zst`, `.sha256` 두 파일을 scp/rsync로 복사.
   - 새 서버: 같은 폴더에 두고 `./data_bundle.sh unpack`.
   - 이게 없으면 val300 id, 고정 정답 3개, 질문·생성 캐시가 없어 기준선부터 다시 돌아야 하고 Qwen 채점 숫자가 조금 달라질 수 있다.
6. API 키: `~/.anthropic_env`에 `export ANTHROPIC_API_KEY=...`를 두고 `~/.bashrc`에서 `source` 한다(저장소에 넣지 않는다).
7. vLLM 서버 띄우기(GPU 한 장에 둘, etri12와 같은 메모리 양):
   - `GPU=0 MEM=0.43 MAX_LEN=65536 serve/start_qwen.sh` (Qwen :8004)
   - `GPU=0 MEM=0.20 serve/start_servers.sh` (Llama :8002)
   - 띄우기 전에 `nvidia-smi`로 다른 사용자가 쓰는지 본다.
8. 확인: `cd CriSPO && ../.venv/bin/python -m experiments.jiyul.hyp_h30 --no-nli --optimizer sonnet --debug`
9. Claude Code 메모리 사본(`handoff/claude_memory/`)은 etri12의 실험 운영 방식이 섞여 있어 새 서버 메인 세션에는 복사하지 않는다(사용자 결정 12-13). 주제·전제는 사용자가 붙여 넣는 시작 프롬프트로 넘긴다.

## 두 서버를 같이 쓸 때
- 새 서버도 같은 주제의 메인 세션이지만 실험 루프와 운영 방식은 새로 정한다.
- 새 서버는 새 파일·새 폴더에만 쓰고, 기존 문서(구현 명세, 가설 장부, 설계 카드)는 etri12 메인만 고친다. git 충돌을 피하기 위해서다.
- 같은 캐시 접두사·출력 폴더로 두 서버에서 동시에 돌리지 않는다.
- 역할별 모델은 같다: 최적화기 Claude Sonnet 4.6(생각 끔), 판정·QA Qwen3.8-27B-FP8, 작업 Llama-3.1-8B.
