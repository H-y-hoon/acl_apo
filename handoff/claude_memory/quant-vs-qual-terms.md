---
name: quant-vs-qual-terms
description: "사용자 용어 — 정량 = 자동 지표(로그 스코어, ROUGE 등), 정성 = 루브릭 기반 LLM judge 점수(숫자여도 정성)"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 8c99df65-fedd-43a3-b7a4-83f1da084499
  modified: 2026-10-31T11:49:29.214Z
---

정량 점수는 자동으로 계산되는 지표(로그 스코어, ROUGE 같은 것)이고, 루브릭으로 LLM judge가 매긴 점수는 숫자로 나와도 정성 점수다 (2026-10-31 사용자 정정).

**Why:** 내가 지율 그림의 "정량: 평가 점수" 표기를 따라 judge의 0–100 점수를 정량이라고 불러서 사용자가 바로잡았다.

**How to apply:** judge 점수를 "정량"이라고 부르지 않는다. 지율 PoC 재현에서 judge 점수와 코멘트는 둘 다 정성 쪽이고, 그림의 정량 평가 자리는 구현에서 비어 있다고 본다. 관련: [[collaborator-jiyul-critic-apo]]
