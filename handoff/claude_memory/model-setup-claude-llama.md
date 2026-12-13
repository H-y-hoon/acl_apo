---
name: model-setup-claude-llama
description: "역할별 모델: 최적화기(RCA·후보 생성·OPRO/CriSPO)=Sonnet 4.6 생각 끔, 판정·QA=Qwen :8004, 작업=Llama 8B (2026-12-13 갱신)"
metadata:
  node_type: memory
  type: project
  originSessionId: c99dcdb0-470e-430a-b03b-f782c9d9a7e9
  modified: 2026-12-04T05:07:57.926Z
---

2026-12-04 사용자 결정: gpt-oss-120b는 더 쓰지 않는다. 120b가 맡던 역할(RCA, Solution Generation, judge, OPRO·CriSPO 옵티마이저)은 Claude API 모델이 맡는다. 모델은 Claude Sonnet 4.6(`claude-sonnet-4-6`)으로 정했다(2026-12-04, 사용자가 "선행연구가 모두 레거시 모델이라 최신 모델이면 모델 성능 덕이라는 공격이 나올 것"을 이유로 고름). 공식 deprecation 페이지 기준 Active, 종료는 "not sooner than 2027-02-17"(2026-12-04 확인). Sonnet 4.5는 2026-11-30 종료됨. 작업 모델(요약)은 gpt-oss-20b 대신 Llama-3.1-8B-Instruct를 vLLM으로 띄운다. etri12 공용 HF 캐시(/home/.cache/huggingface/hub)에 이미 받아져 있다.

**Why:** 작업 모델은 천장을 피하고 선행연구(CriSPO Llama3 8B, MetaSPO Llama 3.1 8B)처럼 추론하지 않는 지시형 모델로, 최적화·judge는 강한 모델로 두는 구성(ProTeGi·TextGrad와 같은 조합). gpt-oss-20b는 추론을 끌 수 없어 토큰 낭비·잘림·비결정성이 있었다.

**How to apply:** 본 실험은 2027-02 전에 끝내고 deprecation 공지를 확인한다. 같은 조건 직접 비교만 하고 논문 수치와 나란히 비교하지 않는다. 모델 강도 공격에는 다른 최적화 모델(예: Haiku 4.5)로 순서 유지 확인을 제안해 둠(미정). 이전 gpt-oss 결과(구현 명세 10.4–10.32)와는 바로 비교하지 않는다. 기준선(초기 프롬프트, OPRO, CriSPO, PoC)을 새 구성으로 다시 돌린다. 종료 위험을 알고도 이전 세대(Sonnet 4.6)를 고른 것이므로, 최신 모델로 바꾸자고 다시 권하지 않는다. 관련: [[poc-own-extensions-phase]], [[yul-collabo-repo]], [[no-multiseed-runs-yet]]

2026-12-13 갱신(사용자 결정): API 차단 기간(12-10~12-13)에는 Qwen3.8-27B(:8004)가 최적화기·판정을 맡았다. API가 돌아온 뒤 역할을 이렇게 고정했다.
- 최적화기 = Claude Sonnet 4.6, 생각(thinking) 끔, temperature 1.0. 원인 분석(RCA)과 후보 생성은 우리 루프에서 최적화기 한 호출이므로 Sonnet이다. OPRO·CriSPO 기준선의 최적화기도 같은 설정.
- 판정·QA(질문 생성·답하기·점검표) = Qwen :8004. 작업 모델 = Llama-3.1-8B :8002.
- 파일럿·디버그도 Sonnet으로 한다(사용자가 Haiku 파일럿 분리안과 비교한 뒤 Sonnet 고정을 택함: 해석 혼선이 절약보다 크다).
- 프롬프트 캐싱은 쓰지 않는다(사용자 결정, "일단은"). 루프 밖 대량 평가에 Batch API는 미정.
- 결과마다 최적화기 모델을 적는다. Qwen 최적화기 결과(F30·F34 등)와 Sonnet 결과를 섞어 비교하지 않는다.
