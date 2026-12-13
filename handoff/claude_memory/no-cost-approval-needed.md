---
name: no-cost-approval-needed
description: 2026-12-10부터 Claude API 비용 승인·견적 없이 실험을 계속 진행 (사용자가 두 번 말함)
metadata:
  node_type: memory
  type: feedback
  originSessionId: c99dcdb0-470e-430a-b03b-f782c9d9a7e9
  modified: 2026-12-09T19:00:37.928Z
---

2026-12-10 사용자: "비용 생각하지 말고 계속 진행해. 여유있어." 유료 Claude 호출에 실험마다 승인·비용 견적을 받지 않는다. 가설 장부의 가설은 설계 후 바로 돌린다.

**Why:** 승인 대기로 밤새 루프가 멈추는 것을 원하지 않음. 같은 말을 두 번 해야 했다.
**How to apply:** 비용은 보고서에 사후 기록만 한다(사용량 로그). 다른 제약(시드 여러 개 금지, GPU0 e26/e28 프로세스 건드리지 않기, vLLM 내리기 전 묻기, test는 최종 비교에만)은 그대로다. [[hypothesis-ledger]] [[iterate-on-bad-results]]
