# APO 실험 이력

2026-12-16 기준 · [연구 배경과 판단](MEMORY.md) · [다음 논의](TODO.md) · [작업 규칙](AGENTS.md)

[기준선](#기존-후보와-1단계-기준선) · [정보 중요도](#2-a에서-무엇을-중요하게-판단했나) · [피드백과 Oracle 진단](#2-b에서-피드백이-실제로-도움이-됐나)

**조건 문자는 단계마다 의미가 다르다.** 1단계 후속 B는 요약 출력 형식, 2-A B는 판정자에게 주는 예시, 2-B의 B는 정보별 독립 채점이다.

별도 표시가 없으면 점수는 Llama 3.1 8B Instruct가 생성한 요약의 평균 ROUGE-1 F1이다. 이 서버에서는 시드 35와 같은 SAMSum 검증 대화 300개를 반복 사용했다. 검증 결과로 연구 방향을 정했고 최종 test는 열지 않았다.

## 기존 후보와 1단계 기준선

| 질문 | 관찰과 결정 | 근거 |
|---|---|---|
| 이전 실험의 길이 제한 때문에 좋은 후보를 놓쳤나? | 별도 dev 300개에서 4개 경로의 수정안 180개를 점검했다. H35 A3에서 길이만으로 탈락한 42개의 최고점은 .3749, 채택안은 .4012였다. 제한 완화의 근거는 약했다. | [분석](research_colabo/jiyul-poc-repro/analysis/dev_candidate_audit/분석.md) · [기존 채택 코드](research_colabo/jiyul-poc-repro/CriSPO/experiments/jiyul/hyp_h30.py) |
| 1단계에서 고정 예시를 직접 주면 어떤가? | 기본 .3663, 예시에서 뽑은 세 지침 .4241, 고정 3쌍 .4593, 입력별 무작위 .4423, 유사도 검색 .4550이었다. 검색과의 차이는 불확실하다. 입력마다 예시를 바꾸는 방식은 비교용으로만 쓴다. | [결과](research_colabo/jiyul-poc-repro/analysis/stage1_fixed3/결과.md) · [코드](research_colabo/jiyul-poc-repro/analysis/stage1_fixed3/run.py) |
| 원문을 다시 출력해야 하나? | 기존 A에서 원문 전체 재출력이 282건이었다. 요약만 출력하도록 한 **B를 기준선으로 채택**했다. 재출력 0건, 출력 토큰 75.8% 감소, 점수 .4542였다. A와의 점수 차이 구간은 0을 포함했다. | [결과](research_colabo/jiyul-poc-repro/analysis/stage1_echo/결과.md) · [코드](research_colabo/jiyul-poc-repro/analysis/stage1_echo/run.py) |

## 2-A에서 무엇을 중요하게 판단했나

- **분해 예비 실험**에서 같은 검증 대화 20개를 [발화 중심](research_colabo/jiyul-poc-repro/analysis/stage2a_pilot/decompose.py), [사건 중심 1회](research_colabo/jiyul-poc-repro/analysis/stage2a_event/decompose.py), [사건 중심 2회](research_colabo/jiyul-poc-repro/analysis/stage2a_twopass/decompose.py)로 나눴다. 정보 수는 각각 282·251·251개였다. 세 방식 모두 문답 10쌍을 합치지 못했고 2회 방식은 1회보다 토큰이 79% 더 들었다. [세 방식 비교](research_colabo/jiyul-poc-repro/analysis/stage2a_triple/비교결과.md)
- **2-1 중복 점검**에서 같은 20개의 중복 항목 31개를 제외해 봤다. 순위 계산이 가능한 13개 대화에서 일치율이 89.87%에서 91.11%로 변했다. 차이의 95% 구간이 −1.85~+4.17%p여서 **사건 중심 1회 분해와 중복 유지**를 택했다. [결과](research_colabo/jiyul-poc-repro/analysis/stage21_compare/결과.md) · [분석 코드](research_colabo/jiyul-poc-repro/analysis/stage21_compare/analyze.py)
- **2-A 전체 비교**에서 Qwen은 정보 4,014개를 채점했다. 참조에 있는 정보가 없는 정보보다 높은 순위에 놓인 정도를 247개 대화에서 계산했다. A 예시 없음 83.09%, **B 고정 3쌍 85.22%**, C 내용 지침 82.45%였다. B를 기본 판정 조건으로 채택했다. 이 지표는 요약 성능과 구분한다. [결과](research_colabo/jiyul-poc-repro/analysis/stage2a_full_analysis/결과.md) · [채점](research_colabo/jiyul-poc-repro/analysis/stage2a_full_qwen/importance.py) · [분석](research_colabo/jiyul-poc-repro/analysis/stage2a_full_analysis/analyze.py)

## 2-B에서 피드백이 실제로 도움이 됐나

### 2-B-1 · 검증 요약의 정보 선택

273개 대화에서 기존 요약에 담긴 정보와 빠진 정보를 2,400쌍으로 묶었다. 참조에도 있는 누락 정보 145개 중 A는 14개, B는 1개, C는 9개를 찾았다. 참조에 한쪽만 있는 834쌍 중 교체가 맞는 55쌍에서 B는 0쌍, C는 3쌍을 찾았다. C가 교체를 권한 68쌍 중 방향을 확인할 수 있던 12쌍만 보면 3건이 맞고 9건이 틀렸다. [결과](research_colabo/jiyul-poc-repro/analysis/stage2b1_analysis/결과.md) · [판정](research_colabo/jiyul-poc-repro/analysis/stage2b1_judge/run.py) · [분석](research_colabo/jiyul-poc-repro/analysis/stage2b1_analysis/analyze.py)

### 2-B-2 · 훈련 대화 32개로 공통 지시문 한 번 수정

같은 고정 예시 3쌍과 훈련 원문·기존 생성 요약 32쌍을 사용했다. 앞의 검증용 판정은 수정에 쓰지 않았다. 모델명은 지시문을 고친 모델이다. B는 수정이 없어 최초 비교를 진행한 Claude 열에 재실행 점수를 표시했다.

| 조건 | Claude Sonnet 4.6 | Qwen 27B | 해석 |
|---|---:|---:|---|
| A 누락 추가 | .3670 | 미실행 | 추가 권고 3건을 주자 요약이 평균 48.86단어로 길어졌다. |
| B 개별 중요도 | .4543 | 미실행 | 311쌍 중 권고가 없어 최적화기를 호출하지 않고 기준선을 재실행했다. |
| C 직접 비교 | .4636 | .4385 | 정보 제시 순서를 바꿔도 일치한 교체 권고 3건을 썼다. |
| D 자체 진단 | **.4891** | **.4647** | 외부 권고 없이 두 최적화기 모두 가장 높은 평균을 기록했다. |
| E 참조 기반 교체 | .4434 | .4541 | 추가 훈련 정답을 사용한 원인 진단이다. |
| `C_matched` 동일 대화 보조 비교 | .4018 | .3967 | E와 같은 세 대화에서 Qwen이 한 쌍씩 강제로 골랐다. |

**최적화기를 바꿔도** C−D는 Claude −.0254, Qwen −.0262로 비슷했다. 두 효과의 차이는 −.0008로 95% 구간 [−.0135, +.0120]이 0을 포함했다.

**Oracle E 진단에 한해 훈련 정답 32개를 추가로 열었다.** 기존 C의 훈련 권고 3건 중 삭제와 추가가 모두 참조에 맞는 사례는 0건이었다. 같은 대화에서 적절한 교체를 찾지 못해 다른 세 대화로 E를 구성했다. E는 두 모델에서 `C_matched`보다 높았지만 D를 넘지 못했다. Qwen의 E−D 구간에는 0이 포함됐다. E와 보조 비교는 고정 정답 3쌍만 쓰는 공식 성과에서 제외한다.

각 수정안은 한 번씩 생성했다. 대화 단위 신뢰구간은 지시문을 다시 만들 때의 변동을 반영하지 않는다. ROUGE만으로 사실성 향상도 판단할 수 없다.

| 상세 보고서 | 실행 코드 |
|---|---|
| [A·B·C 비교](research_colabo/jiyul-poc-repro/analysis/stage2b2_analysis/결과.md) | [지시문 수정과 평가](research_colabo/jiyul-poc-repro/analysis/stage2b2_edit/run.py) |
| [Claude D 추가](research_colabo/jiyul-poc-repro/analysis/stage2b2_d_analysis/결과.md) | [자체 진단](research_colabo/jiyul-poc-repro/analysis/stage2b2_d/run.py) |
| [Qwen과 Claude 비교](research_colabo/jiyul-poc-repro/analysis/stage2b2_qwen_analysis/결과.md) | [최적화기 교체](research_colabo/jiyul-poc-repro/analysis/stage2b2_qwen_cd/run.py) |
| [Oracle E와 동일 대화 비교](research_colabo/jiyul-poc-repro/analysis/stage2b2_oracle_e/결과.md) | [실행](research_colabo/jiyul-poc-repro/analysis/stage2b2_oracle_e/run.py) · [분석](research_colabo/jiyul-poc-repro/analysis/stage2b2_oracle_e/analyze.py) |

## 피드백 일반화 원인 분석 1단계

2026-12-16 · SAMSum 검증 300개에서 기존 기준선과 두 최적화기의 C·D·E 요약 2,100개를 비교했다. 기존 정보 4,014개와 검증용 참조 판정을 재사용했다. 새 훈련 정답이나 새 요약은 사용하지 않았다.

E는 D보다 참조 포함 정보가 Claude 72개, Qwen 53개 순증했고, 참조 미포함 정보는 각각 221개, 187개 순증했다. 평균 길이는 13.95단어와 8.99단어 늘었다. 길이가 비슷한 하위 집단에서는 정보 정밀도 격차가 줄었지만, 길이를 통제한 실험은 아니었다. [계획](research_colabo/jiyul-poc-repro/analysis/feedback_generalization/계획.md) · [결과](research_colabo/jiyul-poc-repro/analysis/feedback_generalization/결과.md) · [분석](research_colabo/jiyul-poc-repro/analysis/feedback_generalization/analyze.py)

## 이력 추가 방법

새 실험이 끝나면 날짜와 단계명을 적고 질문, 비교 조건, 사용한 정답 수, 표본과 지표, 결과, 한계 및 결정을 요약한다. 보고서와 코드에 상대 링크를 건다. 이전 판단이 바뀌면 기존 관찰을 남기고 후속 근거를 덧붙인다.
