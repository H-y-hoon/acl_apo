---
name: iterate-on-bad-results
description: 나쁜 결과가 나오면 사전 기준에 묶여 멈추지 말고 분석해서 방법을 고쳐 다시 돌릴 것
metadata:
  node_type: memory
  type: feedback
  originSessionId: c99dcdb0-470e-430a-b03b-f782c9d9a7e9
  modified: 2026-12-08T17:55:40.176Z
---

실험 결과가 나쁘면 원인을 분석하고 방법을 고쳐 다시 돌린다. "결과를 본 뒤엔 못 바꾼다"는 식으로 사전 등록 원칙을 경직되게 적용하지 않는다.

**Why:** 2026-12-09 사용자가 "결과가 좋지 않으면 분석해서 메소드를 수정하는 게 연구"라며, 내가 결과 보기 전/후 변경을 따지며 수정을 주저한 것을 큰 실수로 지적했다.

**How to apply:** 고칠 때는 무엇을 왜 바꿨는지 버전별로 기록하고, 방법 수정은 train/dev 결과로 하고 test는 최종 비교에만 쓴다. 밤샘 작업에서도 나쁜 결과면 분석→수정→재실행까지 진행한다. 관련: [[experiment-flow-summary]]
