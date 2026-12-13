# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# APO 협업 작업 안내

## 목적
함지율(협업자, 회사 재직)이 제안한 critic 기반 black-box 자동 프롬프트 최적화(APO) PoC를 다룬다.
파이프라인은 Eval(judge) → Root Cause Analysis → Solution Generation 순서로 돈다.
작업은 세 갈래다: 선행연구 대비 novelty 검토, PoC 재현, 재현 위에서 하는 사용자 본인의 확장 실험(2026-11-03부터).

서버를 옮긴 직후라면 `HANDOFF_etri12.md`를 먼저 읽는다(환경 미구축, GPU 공유 상황). 코드 안의 예전 경로(`/home/work/ham/...`)는 2026-12-03에 고쳤다.

## 폴더 구성 (`research_colabo/`)
APO 최상위는 git 저장소가 아니다. 아래 두 코드 폴더만 각자 git 저장소다.

- `critic-apo-novelty/`: 문헌 조사. 빌드·테스트 없음.
  - `reports/`: 한국어 보고서. `research_notes/블랙박스 APO 문헌과 critic 신규성/`: 영어 조사 노트.
  - `apo-skeleton-player.html`, `apo-skeleton-atlas.html`: 단일 파일 페이지, 외부 의존은 Google Fonts뿐.
- `jiyul-poc-repro/`: 실험을 실제로 돌리는 곳. 2026-12-04부터 최적화·RCA·judge는 Claude API(`claude-sonnet-4-6`), 작업 모델은 vLLM의 Llama-3.1-8B-Instruct. 그 전 기록(구현 명세 10.4–10.32)은 gpt-oss-120b/20b 결과라 직접 비교하지 않는다.
  - `구현 명세.md`: 실험 기록의 기준 문서. 맨 앞 "실험 흐름 요약" 표와 10장의 절별 기록. 코드 주석의 `spec 10.x`가 이 문서의 절 번호다. 지운 옛 절은 `archive/`의 전체본에 있다.
  - `CriSPO/`: amazon-science/CriSPO 클론. PoC 코드는 `CriSPO/experiments/jiyul/`에 있다.
  - `serve/`: vLLM 서버 시작·중지 스크립트. `logs/`: 실행 로그. `assets/`, `slides/`: 그림과 랩미팅 슬라이드 생성 스크립트.
- `yul_collabo/`: 지율에게 넘기는 공개 저장소(origin `H-y-hoon/yul_collabo`, upstream CriSPO). `jiyul-poc-repro/CriSPO`의 축약본이다.
  - 차이: Claude API 백엔드(`crispo/llms/anthropic_llm.py`, `--backend claude` 기본, `claude-haiku-5-5` 한 모델이 모든 역할)를 더했다. PoC의 다섯 설정(현재 프롬프트 유지, judge+ROUGE 점수, concise, 5줄 제한, RCA 상위3·하위2)이 플래그가 아니라 기본 동작이다. 확장 실험용 스크립트·플래그는 없다.
  - 코드와 README만 올린다(구현 명세·결과 제외). 커밋·푸시는 사용자가 직접 한다. `.env`(API 키)는 읽거나 옮기지 않는다.

## PoC 코드 구조 (`experiments/jiyul/`)
CriSPO의 `Trainer`와 OpenAI 호환 LLM 클라이언트 위에 PoC 루프를 얹었다. 여러 파일을 같이 봐야 흐름이 잡힌다.

- `config.py`: 모델(Claude는 API, Llama는 :8002), 토크나이저 경로(`HF_HUB_CACHE`, etri12에서는 공용 `/home/.cache/huggingface/hub`), 데이터 크기(train 200 / dev 100 / test 500), judge 루브릭 5개, 초기 프롬프트. `[An]` 표시는 구현 명세 5절의 가정 번호.
- `crispo/llms/anthropic_llm.py`: Claude 클라이언트. SDK 1.x(API 버전 2023-06-01)라야 temperature를 보낼 수 있다(`extra_body`). meta는 thinking + temperature 1.0, judge는 thinking 없이 temperature 0.
- `judge_metric.py`: 정답 없이 대화+요약만 보는 루브릭 judge, 그리고 judge+ROUGE 선택 점수.
- `rca_prompt.py` → `solgen_meta_prompt.py`: RCA가 원인을 쓰고, Solution Generation이 후보 K=3개를 만든다.
- `compare.py`: 현재 주 진입점. PoC·OPRO·CriSPO를 같은 조건으로 돌리고 dev로 최종 프롬프트를 골라 test ROUGE-1로 비교한다. PoC 확장은 모두 플래그(`--keep-current`, `--judge-rouge`, `--concise`, `--line-limit`, `--rca-top-bottom`, `--history`, `--judge-form` 등)이고, 각 플래그 help에 해당 spec 절이 적혀 있다.
- `run.py`: 초기 재현용 옛 진입점(`--method jiyul|opro`, `run_seeds.sh`가 사용). `compare.py`가 여기서 데이터 로더와 메타 프롬프트를 가져다 쓴다.
- `judge_induced_*.py`, `judge_spec_*.py`, `*_check.py`, `test_*.py`, `noise.py`, `bertscore_current.py`: 루프 없이 한 번 돌리는 진단 스크립트. 아직 gpt-oss 설정(`C.META_URL` 등)을 쓰므로 Claude로 옮기기 전에는 돌지 않는다. `run.py`의 main도 같다.
- 결과 폴더 이름이 켠 플래그를 그대로 나타낸다: `CriSPO/data/experiments/jiyul/compare_sonnet46_llama8b/poc_keep_jr_concise_lines_zerarca_..._{N}steps_seed42/`. `compare/`에는 gpt-oss 시절 결과가 있다. 진단 스크립트 일부는 아직 `compare/`의 gpt-oss 산출물(`judge_induced_keepone.json` 등)을 읽는다.

## 실행
`jiyul-poc-repro/CriSPO/`에서 실행한다. 가상환경은 conda-forge로 만든 `jiyul-poc-repro/.venv`(`requirements.lock.txt` + `anthropic==1.17.0`)와 `jiyul-poc-repro/.venv-vllm`(vLLM 0.24.0). Anaconda 기본 채널은 약관 동의가 필요해 쓰지 않았다. Claude 호출에는 `ANTHROPIC_API_KEY`(사용자가 `~/.anthropic_env`에 두고 `~/.bashrc`에서 읽음)가 필요하다.

```bash
../serve/start_servers.sh          # Llama 8B(:8002). GPU, MEM(기본 0.40), MAX_LEN 환경변수로 조정
../.venv/bin/python -m experiments.jiyul.compare --method poc --debug --steps 1 --keep-current --judge-rouge   # 각 데이터 2개로 끝까지 도는지 확인
../.venv/bin/python -m experiments.jiyul.compare --method poc --steps 50 --keep-current --judge-rouge --concise --line-limit --rca-top-bottom
../serve/stop_servers.sh
```

- 긴 실행은 `nohup ... > ../logs/<이름>.log 2>&1 &`로 돌린다. 50스텝 실행은 시간 단위가 걸린다.
- `yul_collabo`는 README의 명령(`python -m experiments.jiyul.compare --method poc --steps 5`, 저장소 최상위에서)을 따른다.
- 별도 테스트·린트는 없다. 변경 확인은 `--debug --steps 1` 실행으로 한다.

## 게시 페이지
수정하면 새 링크를 만들지 말고 아래 링크로 다시 게시한다.
- APO 루프 재생기 (`apo-skeleton-player.html`): https://claude.ai/artifact/Eun6NjfJa2qecHnUXjfnrN
- APO 골격 비교 (`apo-skeleton-atlas.html`): https://claude.ai/artifact/D6CaeJSHt8qbYHQcBbc3uQ

## 작성 원칙
- 논문 내용은 기억이 아니라 원문(arXiv/학회판)이나 공식 코드로 확인한다. 판본(v1/v2, arXiv/ACL)이 다르면 어느 판본 기준인지 적는다.
- 영어 인용은 원문 텍스트와 대조한 것만 쓴다.
- 논문 서술과 공식 코드 동작이 다르면 논문 기준으로 쓰고, 코드 쪽 차이를 함께 적는다.
- 예시 프롬프트, 출력, 점수는 직접 쓴 설명용 값임을 표시하고 성능 비교처럼 읽히지 않게 한다.
- 지율 PoC에서 확인되지 않은 사항(선택 기준, 반복 간 분석 전달 등)은 "확인 필요"로 표시하고 가정으로만 다룬다.
- 원문 내용, 풀어 쓴 설명, 해석(어떻게 받아들일지)을 구분해 쓴다.

## 문서 관례
- 조사 노트(`research_notes/`)는 영어로, 보고서(`reports/`)는 한국어로 쓴다.
- 노트 첫머리에 Scope note를 두고 수집 날짜, 실제로 열어 본 출처, 검증 수준을 적는다.
- 발표처는 "검증"(공식 페이지 확인), "저자 표기"(arXiv comment 기준), "미검증"으로 구분한다.
- 기억에 근거한 내용은 `[prior knowledge, not re-fetched]`로 표시한다.
- 원문을 확인한 날짜를 함께 적는다. 예: "2026-10-20 원문 확인"
- 실험을 하나 끝내면 `구현 명세.md`의 10장 상세 절과 맨 앞 요약 표 한 줄을 함께 갱신한다. 코드 주석은 해당 `spec 10.x` 절을 가리킨다.
