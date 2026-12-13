---
name: poc-own-extensions-phase
description: 2026-11-03부터 지율 PoC 작업은 재현이 아니라 사용자 본인의 추가 실험(“X를 추가했더니 결과가 이렇더라”) 단계
metadata:
  type: project
---

2026-11-03부터 지율 PoC 작업은 재현에서 사용자 본인의 확장 실험으로 바뀌었다. 무언가를 PoC에 추가한 뒤 결과를 보는 형식이다. 첫 후보는 최적화 궤적(history) 주기다.

**Why:** 사용자가 "지금부터는 내가 실험해보는거야. 여기에 내가 무엇을 추가했더니 결과가 이렇더라~야"라고 말했다.

**How to apply:** 추가 기능마다 "지율이 원래 그렇게 했는지 확인 필요"로 막지 않는다. PoC(attempt 6 설정)를 baseline으로 두고, 한 번에 하나씩 바꾸는 ablation으로 설계한다. 2026-11-05부터 확장 실험은 50스텝으로 돌린다(사용자 결정. 100스텝 두 번에서 궤적 on은 20스텝 뒤 교체 없음, 궤적 off는 54스텝에 처음 dev가 초기를 넘음 → off와 비교할 땐 10.21의 1–50스텝 기록을 쓴다). 실험 흐름 요약 표 규칙([[experiment-flow-summary]])과 다중 시드 보류([[no-multiseed-runs-yet]])는 계속 지킨다. 관련: [[collaborator-jiyul-critic-apo]]
