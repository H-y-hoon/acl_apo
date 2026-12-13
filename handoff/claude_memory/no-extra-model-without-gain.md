---
name: no-extra-model-without-gain
description: 루프에 모델(nli 등)을 더 넣으려면 추가 이득이 확인돼야 함; MiniCheck nli는 12-12부터 루프에서 제외
metadata:
  node_type: memory
  type: feedback
  originSessionId: c99dcdb0-470e-430a-b03b-f782c9d9a7e9
  modified: 2026-12-12T08:44:09.453Z
---

2026-12-12 사용자 결정: nli 모델(MiniCheck)은 APO 루프에서 뺀다. "추가적인 이득이 있으면 모를까 모델 하나를 더 쓰는 건 불필요하다."

**Why:** H33 판독에서 nli 관문은 실제 오류가 아니라 조각 형식을 막았고, 요약 단위 오류 유무를 가르지 못했다(F33).

**How to apply:** 새 루프 설계에 별도 모델(검증기·분류기 등)을 넣을 때는 그것이 주는 추가 이득을 먼저 보여 줄 근거가 있어야 한다. 기본은 기존 모델(Qwen·Llama)만 쓴다. [[research-premise-label-free]] [[main-session-reviewer-role]]
