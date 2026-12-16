# APO 연구 기억 색인

[작업 규칙](AGENTS.md) · [실험 이력](EXPERIMENTS.md) · [진행 상황과 승인 여부](TODO.md)

제목을 누르면 해당 기록과 근거가 열린다. 표시 순서는 중요도와 무관하다. 제목 옆의 단계명은 실험을 구분한다.

## 연구 전제와 재현 조건

- [고정 정답 3쌍으로 OPRO·CriSPO와 대등한가?](memory/research-goal.md) · 연구 목표
- [정답 3쌍의 범위와 검증·test 사용 기준](memory/label-budget.md) · 사용자 결정
- [요약·판정·최적화 모델과 출발 지시문](memory/models.md) · 기본 설정
- [고정 3쌍·훈련 32개·검증 300개를 다시 쓰는 법](memory/samples.md) · 재현 절차

## 채택한 실험 방식

- [고정 3-shot에 요약만 출력하라는 지시를 붙인 이유](memory/summary-baseline.md) · 1단계 B
- [사건 단위로 한 번 분해하고 중복을 유지한 이유](memory/decomposition.md) · 2-1
- [중요도를 판정하는 Qwen에도 고정 3쌍을 보여 주는 이유](memory/judge-examples.md) · 2-A B

## 연구 질문과 발견

- [사실 확인과 요약에 남길 정보 선택을 구분한 이유](memory/information-selection.md) · 연구 가설
- [검증에서 C의 교체 권고 68건 중 12건만 채점할 수 있었던 이유](memory/swap-quality.md) · 2-B-1
- [Claude와 Qwen 모두 교체 권고보다 자체 진단 점수가 높았다](memory/optimizer-comparison.md) · 2-B-2 C·D
- [Oracle E의 정답 기반 교체 권고도 자체 진단 D를 앞서지 못했다](memory/oracle-feedback.md) · 2-B-2 E
- [E에서 참조 정보가 늘어도 20단어당 참조 정보가 줄어든 이유](memory/feedback-density.md) · 피드백 일반화 원인 분석

## 기록을 추가하거나 바꿀 때

- 같은 주제는 기존 파일을 갱신하고 판단이 바뀐 이유와 날짜를 남긴다.
- 별도 주제는 `memory/`에 주제명으로 파일을 만들고 이 색인에 제목 링크를 추가한다. 제목에 검색할 단어와 결정 또는 질문을 담는다.
- 각 기록에는 핵심 내용, 근거, 갱신일과 색인 링크를 둔다. 실험 전체 수치는 [실험 이력](EXPERIMENTS.md), 현재 승인 상태는 [진행 상황](TODO.md)에서 관리한다.
