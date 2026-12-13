# ProTeGi와 CriSPO 비평 모델 비교

작성일: 2026-11-01

**확인 범위**
- ProTeGi: arXiv 2305.03495 v2(2023-10-19)를 ar5iv HTML로 읽음. 2026-11-01 원문 확인. 발표처는 EMNLP 2023(저자 표기).
- CriSPO: arXiv 2410.02748. 공식 코드로 확인함(`experiments/summarization/crispo/critique_prompt.py`, `meta_prompt.py`). 논문 본문은 이번에 다시 읽지 않음.
- 기록 수 20개, 정답 예시 2개, 후보 3개는 이번 재현 실행의 설정값이다.

## 한눈에

두 방법 모두 "비평 → 고쳐 쓰기" 구조다. 다른 점은 세 가지다.

1. 비평 모델이 무엇을 보는가
2. 비평에 무엇을 쓰는가
3. 비평을 고쳐 쓰기에 어떻게 넘기는가

| | ProTeGi | CriSPO |
|---|---|---|
| 과제 | 분류(맞음/틀림) | 요약 같은 생성 과제(ROUGE) |
| 보는 것 | 틀린 예시만 | 예시 10개(입력, 출력, 정답) |
| 쓰는 것 | 틀린 이유 N개(진단) | 차원별 차이 + 문제 문구 + 처방 |
| 비평 사용 | 비평마다 현재 프롬프트를 고침 | 지난 프롬프트와 비평을 보고 새로 씀 |
| 후보 거르기 | 빔 서치와 밴딧 | 스텝마다 후보 3개, 최종은 dev로 고름 |

## 1. 무엇을 보나

**ProTeGi**
- 미니배치 64개에서 틀린 예시만 모아 4개씩 묶어 비평 모델에 넣는다.
- 분류 과제여서 무엇이 틀렸는지가 분명하다.

**CriSPO**
- 무작위 예시 10개를 넣는다. 각 예시에는 입력, 예측 요약, 정답 요약이 함께 들어간다.
- 생성 과제에는 맞고 틀림이 없어서 정답과 얼마나 다른지를 본다.
- 잘한 예시도 섞여 있으므로 전체적인 경향을 잡는다. 예: "출력이 정답보다 3~5배 길다"

## 2. 무엇을 쓰나

**ProTeGi: 진단만 한다**

원문 템플릿은 다음과 같다.

> "But this prompt gets the following examples wrong: {error_string} give {num_feedbacks} reasons why the prompt could have gotten these examples wrong."

- 이유만 쓰고, 어떻게 고칠지는 쓰지 않는다.
- 논문은 이 이유를 "gradient"라고 부른다. 숫자 기울기가 오차가 커지는 방향을 가리키듯, 프롬프트의 문제 방향을 가리킨다는 뜻이다.

**CriSPO: 진단과 처방을 함께 한다**

비평 프롬프트는 네 단계를 지시한다(공식 코드 원문).
1. "Come up with several dimensions to compare its predicted summaries and reference summaries, e.g., number of words, number of sentences, style, precision, recall, etc."
2. "List the difference predicted summaries and references on each dimension."
3. "Identify specific phrases in the instruction that could have gotten these predicted summaries different with references on each dimension."
4. "Suggest specific action items that are general to all examples and helpful to improve the instruction."

- 비교 차원은 비평 모델이 스스로 정한다. 고정 루브릭이나 점수는 없다.

## 3. 비평을 어떻게 쓰나

**ProTeGi**
- 별도의 편집 프롬프트가 비평 하나마다 현재 프롬프트의 수정본을 만든다.
- 논문 표현으로는 gradient의 "opposite semantic direction"으로 고친다.
- 후보가 많이 나오므로 빔 서치와 밴딧(UCB 등)으로 거른다.

**CriSPO**
- 비평을 기록에 쌓는다.
- 최적화 모델은 지난 프롬프트 최대 20개를 각각의 점수, 비평과 함께 받는다. 정답 예시 2개도 함께 받는다.
- 그다음 제안 → 초안 → 새 instruction 순서로 프롬프트를 처음부터 다시 쓴다.
- 여러 번의 비평을 비교하면서 쓸 수 있다.

## 정리 (해석)

- ProTeGi는 "틀린 이유를 짧게 여러 개 내고, 하나씩 고쳐 본다"에 가깝다.
- CriSPO는 "정답과 여러 측면에서 비교해 처방까지 내고, 그 기록을 쌓아 새로 쓴다"에 가깝다.
- 공통점: 두 방법의 비평 모델은 모두 실제 출력과 정답을 직접 본다.

## PoC와 비교하면 (해석)

- PoC의 RCA는 CriSPO처럼 진단과 처방을 함께 낸다.
- 하지만 PoC의 RCA는 출력 원문과 정답을 보지 않는다. judge의 점수와 코멘트만 본다.
- 그래서 "출력이 정답보다 3~5배 길다" 같은 비교는 PoC에서 나오기 어렵다. 재현 실험 첫 스텝에서 세 방법의 방향이 갈린 지점이 여기다.
  - CriSPO는 출력이 너무 길다고 진단해 출력이 57단어에서 16단어로 줄었다.
  - PoC는 누락을 줄이는 규칙을 더해 출력이 55단어에서 61단어로 늘었다.
