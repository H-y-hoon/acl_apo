---
name: no-multiseed-runs-yet
description: 지율 PoC 재현은 지금 단계에서 다중 시드 평가를 돌리지 않는다
metadata:
  node_type: memory
  type: feedback
  originSessionId: 8c99df65-fedd-43a3-b7a4-83f1da084499
  modified: 2026-10-30T19:07:37.126Z
---

지율 PoC 재현 실험에서 시드 여러 개를 돌리는 평가는 하지 않는다 (2026-10-31 사용자 지시).

**Why:** 지금은 진단 단계라 다중 시드는 불필요하고 시간을 너무 많이 쓴다. 5시드 재실행에만 약 5시간이 걸렸다.

**How to apply:** 원인 확인은 시드 하나나 소규모 점검으로 한다. 예: 참조 요약 채점, 잡음 측정. 다중 시드는 사용자가 다시 요청할 때만 돌린다. 관련: [[collaborator-jiyul-critic-apo]]
