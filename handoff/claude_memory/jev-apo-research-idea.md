---
name: jev-apo-research-idea
description: "사용자가 Jev(TypeSafe 결정 모델)를 프롬프트 최적화에 적용하는 독립 연구를 구상 중 (2026-10-25 시작, 디렉션 미정)"
metadata:
  node_type: memory
  type: project
  originSessionId: 8221134d-6ca3-4e06-b4f4-a2f7c8c91c6d
  modified: 2026-10-25T18:15:50.618Z
---

2026-10-25 사용자가 Jev(TypeSafe AI의 System One 결정 모델, 2026-09 출시)를 프롬프트 최적화(APO)에 적용하는 연구를 시작하고 싶다고 함. 디렉션은 아직 없음. 지율 POC와는 별개 연구로 취급 ([[no-forced-project-link]]).

**Why:** 새 모델 등장 시 연구 질문 세우는 법을 묻는 흐름에서 나온 개인 연구 구상.

**How to apply:** 2026-10-25 기준 Jev×APO 직접 선행연구는 검색에서 못 찾음. 인접 연구: Decision Hijacking(2609.28613, Jev 점수 피드백 최적화가 새 호출로 잘 일반화 안 됨), LLM-as-Jev(2610.02076), JEV-as-a-Judge(2609.26550), JevOut(2609.30243). 공개 가중치 대안으로 Kev(재현성), JEV-9B(Jev 증류) 검토함.

2026-10-25 추가: 목표는 ACL 2027(ARR 1월 사이클, 비공식 보도상 2027-01-04 마감, 공식 사이트는 TBA). 논문 형태는 "새 방법 + 현상 분석"을 원함(단순 엔지니어링 탈피). 자원: H200, 시간 제한 없음. 핵심 후보 방향은 C(Jev 자체 질문/instructions 최적화) + A의 Goodhart 측면(점수 상승 vs 실제 개선 간격).

2026-10-26 결정: 태스크 모델=오픈 결정 모델 2개 이상(Kev=jaredpalmer/kev 컬렉션 중심, 후보 JEV-9B·Laya), TypeSafe Jev API는 마지막 소규모 재확인용(선택). 최적화기=gpt-oss-120b(H200, 추론 강도 고정) + 판단 시점 GPT API 소규모 확인 + 본 실험은 둘 다 보고. 코드 기반=ProTeGi 사본 `APO/jev-po/protegi`(Jev 어댑터·mock 구현, 서버 주소 옵션은 미구현), 두 번째 최적화기 계열=OPRO.

2026-10-26 첫 결과(Kev-27B, ethos, ProTeGi ll 채점, 4라운드, seed 3): liar는 원래 프롬프트가 다수 클래스 이하라 버림. ethos 후보당 예산 16/64/409 실험에서 선택 낙관(est(top)−train_ll(top))은 n16 ≈+0.07, n64 ≈+0.01~0.03, n409 ≈0으로 예산에 따라 줄었지만, 실제 테스트 ll·정확도 상승은 예산과 무관하게 비슷(라운드4 정확도 +0.03~0.04). 즉 착시는 추정에만 있고 결과를 해치지 않음 — ethos는 진짜 개선 후보가 많고 천장(0.93→0.97) 근처라 착시가 해로운 과제가 따로 필요. 결과 `jev-po/runs/gap-ethos-r4.txt`.
운영: Kev-27B와 gpt-oss-120b(vLLM 0.48)를 H200 하나에 같이 올리면 메모리가 빠듯함. Kev는 `scripts/serve_kev_capped.py`(상한 0.46)+`KEV_CUDA_GRAPHS=0`으로 띄워야 안정적이나 약 4배 느려짐.
2026-10-26 확신 대 판단 분해(`jev-po/scripts/calibration_decomp.py`, 결과 `runs/calib-ethos-r4.txt`): ethos 원래 프롬프트에서 Kev-27B는 과소확신(평균 확신 0.79, 정확도 0.925, ECE 0.137). 최적화 후 ll 상승의 대부분은 구분 능력(AUC 0.982→~0.999, refinement +0.10~0.14)이고 보정도 좋아짐(cal_loss 감소). "확률 피드백은 확신만 키운다" 가설은 ethos에서 지지되지 않음. 대신 문구가 Kev 확신·보정을 크게 바꾼다는 관찰(보정은 모델 고정 속성이 아님).

2026-10-27 H1 2차(라운드4 최상위 프롬프트, n409-s0): 원래 한 줄 프롬프트에선 진단 30개가 전부 "프롬프트가 모호하다"라 사람 판정이 성립하지 않아 라벨링 중단. 상세 프롬프트(오답 28/640)로 다시 뽑으니 진단 대부분이 글 특징(정신 질환 비하, 개인 대상 위협, 보호 집단 없는 욕설 등)을 짚음. Kev 판정: in-sample 0.68 vs 표본 밖 오답 0.47 vs 정답 0.26 (1차는 0.63/0.60/0.41). 단 진단이 원본 오답 문장을 그대로 인용해 in-sample이 부풀었을 수 있음. 사람 확인 페이지는 같은 링크(QqmyW3jjah8FRMTHDtJecW), db 컬렉션 labels_r4, "판단 불가" 버튼 추가. 결과 `jev-po/runs/h1-ethos-r4/`, `H1_PROMPT=r4`.
2026-10-28 H1 2차 라벨 검증: Claude가 100쌍을 대리 라벨(`runs/h1-ethos-r4/claude_labels.jsonl`), 사용자가 0–31번(32쌍) 직접 라벨. 사용자 대 Claude 일치 0.78, κ 0.56. 불일치 7건은 모두 오답 예시였고, 주로 사용자가 "미묘/암묵적" 조건어를 느슨하게 적용한 경우(글이 노골적 혐오여도 예). 같은 32쌍 기준으로 Kev는 사용자 대비 κ 0.38, AUC 0.72, Claude 대비 κ 0.54, AUC 0.85. 오답 예시만 보면 사용자 기준 Kev AUC는 0.43(n=19).
2026-10-28 H1 확장(`runs/h1-ethos-r4/expand/`, 240쌍 = in_sample 120 + 무작위 out_err 120, Claude 에이전트 3개 블라인드 라벨): 적용률 in_sample 0.82 vs out_err 0.65 (p=0.003). 진단이 글을 인용/지명한 쌍을 빼면 0.78 vs 0.65 (p=0.074), 진단별 차이 중앙값 0. Kev는 out_err를 0.44로 과소 판정해 격차를 두 배로 부풀림. 결론: ethos-r4에선 진단이 다른 오답의 약 2/3에 적용되어 H1 강한 형태(대부분 오답에 안 맞음)는 지지 안 됨. 오답이 28개뿐이고 주제가 겹치는 한계.
2026-10-28 방향 재검토: H1 접음. 선행 조사 노트 3개(`jev-po/notes/discriminative-prompt-optimization-lineage.md`, `decision-model-properties-and-papers.md`, `decision-model-apo-gap-map.md`). 핵심: ll 점수 블랙박스 프롬프트 탐색은 BBT(2022)부터 있음, 보정 목표 프롬프트 탐색은 부분적으로 있음, Jev용 GEPA 도구가 이미 공개(sutro-sh/jev-align 311★, Brier/margin 목적). 열린 빈자리 후보: 결정 모델의 프롬프트 최적화 이득이 노이즈·온도 보정·짧은 파인튜닝(Kev README가 "프롬프트보다 낫다"고 주장)을 이기는지 체계적 검증. 사용자 미결정.
