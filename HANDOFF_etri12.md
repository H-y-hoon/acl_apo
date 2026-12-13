이 폴더(/home/yanghoon/workspace/research/APO)는 KT Cloud Backend.AI GPU 서버(/home/work/ham/workspace/research/APO)에서 2026-12-03에 옮겨 온 APO 연구 작업이다. 이전 서버에서 하던 작업을 이 서버(etri12)에서 이어 간다.

## 먼저 읽을 것
1. ./CLAUDE.md (프로젝트 안내)
2. 자동으로 불러오는 메모리 ~/.claude/projects/-home-yanghoon-workspace-research-APO/memory/MEMORY.md 와 각 메모리 파일 (작업 규칙, 사용자 선호)
3. research_colabo/jiyul-poc-repro/구현 명세.md: 맨 앞 실험 흐름 요약 표, 그리고 맨 뒤 절들(10.29–10.32)
4. 더 자세한 경위가 필요하면 이전 대화 기록: ~/.claude/projects/-home-yanghoon-workspace-research-APO/3fece20f-0304-40d5-938c-577570b923d3.jsonl (가장 최근 세션)

## 연구 상황 요약
- 협업자 함지율의 critic/RCA 기반 black-box APO PoC(Eval → Root Cause Analysis → Solution Generation)를 재현한 뒤, 지금은 사용자 본인의 확장 실험 단계다.
- 설정: SAMSum, train 200 / dev 100 / test 500, seed 42. optimizer·RCA·judge = gpt-oss-120b(port 8001), task = gpt-oss-20b(port 8002), vLLM.
- 연구 가정: 회사 환경처럼 신호가 전혀 없다(정답 요약, 예시, 형식 설명 없음). judge 점수만으로 선택한다. RCA는 빼지 않는다(노블티의 핵심).
- test ROUGE-1 결과: 원래 judge만 0.291 / "하나만 남기기" 설명 judge(정답 없이 만듦) 0.373 / 정답 통계 설명 judge(진단용) 0.405 / ROUGE로 선택 0.423.
- 마지막 발견: judge가 대화를 중계하는 문체("A asks…, B responds…")를 사실만 쓴 요약보다 높게 준다. 충실성은 같았다. 원인은 기준별 감점 폭 차이다. conciseness 지적은 흔하고 값싸고(총점 −0.07), clarity·faithfulness·coverage 지적은 비싸다(−0.2 이상). judge 설명 문단만 바꿔서는 이 비중이 바뀌지 않았다.

## 다음 후보 (사용자가 아직 고르지 않음)
1. (추천했던 것) 채점 방식 바꾸기: 기준별 점수를 따로 받아 고정 비중으로 합치거나 conciseness를 총점에 강하게 반영. 루프 없는 거르기로 먼저 확인(기존 BERTScore 순서 10쌍 + keep-one 루프 step 35 > step 40).
2. RCA가 judge 설명을 반복해서 고치는 버전(노블티 핵심, 미구현).
3. 두 번째 데이터셋으로 일반화 확인.
- 노션 "2-b차 실험" 페이지에는 keep-one 이후 결과가 아직 없다(구현 명세에는 다 기록됨).

## 서버를 옮겨서 생긴 일 (실험 전에 먼저 정리)
- 옮기지 않은 것: 가상환경(.venv), jev-po 폴더 전체(사용자가 제외함), HF 모델 캐시, vLLM. 이전 서버의 vLLM은 도커 이미지에 들어 있던 것(vllm 0.24.0, CUDA 13.0)이라 여기서는 따로 설치해야 한다.
- 이 서버에는 python3 3.12만 있고 uv, conda는 없다(2026-12-03 확인).
- 예전 경로(/home/work/ham/...)가 하드코딩된 파일: research_colabo/jiyul-poc-repro/CriSPO/experiments/jiyul/config.py (HF_HOME 기본값, 토크나이저 경로), research_colabo/jiyul-poc-repro/serve/start_servers.sh (/home/work/ham/.session-env.sh), research_colabo/jiyul-poc-repro/logs/run_after_lines.sh, research_colabo/yul_collabo/experiments/jiyul/config.py. 메모리와 문서 안에도 예전 경로가 남아 있다.
- 이전 서버 전용 규칙("/home/work/ham에만 저장", Backend.AI 관련)은 여기에 해당하지 않는다.
- GPU: H200 NVL 2장이지만 다른 사용자와 공유한다. 12-03 기준 0번 132G 사용 중, 1번 34G 사용 중. 기존 설정은 GPU 한 장에 120b(0.62)와 20b(0.25)를 함께 올렸으므로 그대로는 안 들어갈 수 있다. 띄우기 전에 nvidia-smi로 확인하고 GPU와 메모리 비율을 사용자와 정한다.

## 첫 작업
1. 위 문서들을 읽고 상황을 파악한다.
2. 환경을 점검한다: nvidia-smi, python, 디스크, 인터넷(HF 접근), 예전 경로 목록.
3. 환경 준비 계획을 짧게 제안한다: 가상환경(research_colabo/jiyul-poc-repro/requirements.lock.txt 기준), vLLM 설치, gpt-oss-120b/20b 내려받기, 경로 수정, 사용할 GPU. 설치는 내 확인을 받고 진행한다.
4. 환경이 준비되면 다음 실험 후보 중 무엇을 할지 나에게 묻는다.

## 지켜야 할 것
- 설명은 쉬운 한국어로 짧게. 실험을 절 번호("10.31")로 부르지 말고 이름으로 부른다.
- 코드 작업은 karpathy-guidelines 스킬을 따른다. 실험마다 구현 명세 맨 앞 요약 표에 한 줄 추가한다.
- 시드를 여러 개 돌리지 않는다. vLLM 서버를 내리기 전에는 묻는다.
- 노션 "1차 구현" 페이지 토글 안의 API 키와 워크스페이스 ID는 복사하거나 옮기지 않는다.
