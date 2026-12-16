# Claude와 Qwen 모두 교체 권고보다 자체 진단 점수가 높았다

[연구 기억 색인](../MEMORY.md) · 2-B-2 C·D · 2026-12-16 갱신

**자체 진단 D**는 고정 정답 3쌍과 훈련 원문·기존 생성 요약 32쌍을 보고 스스로 개선점을 찾는다. C는 여기에 Qwen의 교체 권고 3건을 받았다.

| 최적화기 | C 직접 비교 | D 자체 진단 |
|---|---:|---:|
| Claude Sonnet 4.6 | .4636 | **.4891** |
| Qwen 27B | .4385 | **.4647** |

[초기 비교](../research_colabo/jiyul-poc-repro/analysis/stage2b2_analysis/결과.md)에서는 C가 누락 추가 A와 개별 채점 B를 앞섰다. 이때 B는 교체 권고가 없어 기존 지시문을 유지했다.

[Claude D](../research_colabo/jiyul-poc-repro/analysis/stage2b2_d_analysis/결과.md)를 추가하고 [최적화기를 바꿔도](../research_colabo/jiyul-poc-repro/analysis/stage2b2_qwen_analysis/결과.md) D의 ROUGE-1이 높았다. Claude만 강해서 나타난 현상이라는 설명은 약해졌다. 각 조건의 수정안은 하나씩이다. D는 후속 비교 기준 후보이며 채택 여부는 [진행 상황](../TODO.md)에서 확인한다.
