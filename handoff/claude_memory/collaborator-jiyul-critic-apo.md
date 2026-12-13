---
name: collaborator-jiyul-critic-apo
description: 함지율(협업자)이 제안한 critic/root-cause-analysis 에이전트 기반 black-box APO 파이프라인과 사용자가 맡은 후속 과제
metadata:
  node_type: memory
  type: project
  originSessionId: 093305c1-2993-4249-81ee-1214b8fa381f
  modified: 2026-10-25T14:02:13.574Z
---

2026-10-20 사용자가 공유한 통화 기록: 함지율(회사 재직, 연구 주제 제안자)이 사내 통화 요약(익시오 추정; 한줄/상세 요약·키워드·AI 추천 4태스크) 데이터로 만든 POC.
구조: 현재 프롬프트(System+User+Query, 보안/가드레일) → 태스크 LLM 출력 → Eval 에이전트(LLM judge, 5개 정성 지표+정량 점수, 사내 EvalOps는 Gemini/OpenAI/Claude 3라운드 상호평가, POC는 단일 LLM 1라운드) → 95점 미만이면 Root-Cause-Analysis(critic) 메타프롬프트가 근본 원인+행동 정책 출력 → Solution-Generation 메타프롬프트가 K개 후보 생성·선택 → 반복.
주장: OPRO(eval→optimizer) 대비 critic 추가 시 더 빠르고 좋게 수렴(~10회, 5회 반복 평균/분산 그래프), "더 품질 높은 gradient". 공개 벤치마크 미실행. 지연 개선 사례(AICC; 통화 기록 STT에는 ARCC로 표기됨)는 아키텍처가 아니라 eval 루브릭을 저지연용 ~10개 규칙으로 바꾼 것.
지율이 추천한 선행연구: OPRO, P3, PromptWizard, ERM(exemplar-guided reflection+memory), C-Evolve, MARS, Reflexion, MetaSPO(KAIST, NeurIPS 2025).

novelty 검토 결과(보고서·연구 노트 4개·시각화 HTML 2개)는 `/home/yanghoon/workspace/research/APO/research_colabo/critic-apo-novelty/`에 있음(2026-10-25 사용자가 `notes/`에서 옮김). 게시 페이지: 재생기 https://claude.ai/artifact/Eun6NjfJa2qecHnUXjfnrN , 골격 비교 https://claude.ai/artifact/D6CaeJSHt8qbYHQcBbc3uQ (수정 시 같은 URL로 재게시). 핵심 결론: CriSPO(AAAI 2025)가 거의 같은 구조를 선점, 차별점은 설정 수준(참조 없는 rubric judge, 가드레일 보존, 한국어 통화 요약)뿐이고 공개 벤치마크는 GSM8K보다 SAMSum/MeetingBank 권장.

2026-10-30 구현 방향(사용자): 비상업 연구 목적(사내 혼자 한 실험을 사용자와 연구로 살리는 것). 사내 원문(메타프롬프트·코드)은 반출 불가, 파이프라인 그림 1장과 통화 기록만 있음(그림 원본은 세션 093305c1 jsonl 첫 user 메시지의 이미지). 그래서 "말한 것 그대로" 가정 기반으로 구현한 뒤 검토로 고쳐 가는 방식. 기반 코드는 CriSPO 공식 코드(CC BY-NC 4.0, 비상업이라 문제없음; 같은 Trainer로 OPRO 기준선) 추천됨. 2026-10-30 기준 구현은 아직 시작 전. 구현 명세 v0(가정 A1–A14, 지율 질문 10개)와 그림 사본은 `research_colabo/jiyul-poc-repro/`에 있음.

2026-10-30 구현 정리 슬라이드(18장, 파일럿 결과 제외): https://claude.ai/artifact/58mUXUBVHPmiBSS4ifdHDQ (수정 시 같은 URL).

**Why:** 지율의 질문은 "이 방법이 현재 트렌드 대비 novelty/쓸모가 있는가". 사용자는 black-box APO 트렌드 조사, novelty 검토, GSM8K 등 공개 벤치마크 재현을 맡겠다고 함.
**How to apply:** 이 주제 후속 작업 시 `research_colabo/critic-apo-novelty/`의 결론에서 출발. 예전 APO 실험 규칙(`research/notuse/[old]APO/AGENTS.md`: 로컬 공개모델만, 독점 API 금지 등)은 사용자가 2026-10-25 "적용하지 마"라고 지시함. 모델·API 제약 등 실험 조건은 새 프로젝트 기준으로 사용자에게 확인.
