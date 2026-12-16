# 고정 3쌍·훈련 32개·검증 300개를 다시 쓰는 법

[연구 기억 색인](../MEMORY.md) · 재현 절차 · 2026-12-16 갱신

**저장된 표본과 순서를 재사용한다.** 같은 시드로 다시 추출해도 후보 순서가 바뀌면 다른 예시가 뽑힐 수 있다.

| 표본 | 로컬에서 확인할 파일 |
|---|---|
| 고정 훈련 예시 3쌍 | 저장소 루트의 `experiment_data.tar.zst` 안에 있는 `H35_fixed3/examples.json` |
| 2-B-2 훈련 원문 32개와 기존 생성 요약 | `logs/stage2b2_edit/train/sample.json`, `logs/stage2b2_edit/train/summaries.json` |
| 검증 300개 순서 | `logs/stage1_echo/validation_ids.json` |

`logs/` 경로의 기준은 `research_colabo/jiyul-poc-repro/`다. 압축본과 로그는 Git에서 제외되므로 다른 환경에서는 기존 표본을 따로 확보한다.

[H35 추출 코드](../research_colabo/jiyul-poc-repro/CriSPO/experiments/jiyul/hyp_h35_stage0.py)는 후보 10,545개 중 시드 35로 3쌍을 뽑았다. 저장된 예시는 [`read_fixed_examples()`](../research_colabo/jiyul-poc-repro/analysis/stage21_importance/run.py)로 읽는다. [정답 사용 범위](label-budget.md)도 확인한다.
