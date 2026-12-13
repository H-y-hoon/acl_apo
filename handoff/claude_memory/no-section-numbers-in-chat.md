---
name: no-section-numbers-in-chat
description: "대화에서 실험을 \"10.25\" 같은 명세 절 번호로 부르지 말고 내용이 드러나는 이름으로 부를 것"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 4c9f4009-770e-4f8c-bb27-ecbfc49f035e
  modified: 2026-11-04T18:27:26.045Z
---

대화에서 실험을 "10.21", "10.25" 같은 구현 명세 절 번호로 부르지 않는다. "궤적 off 100스텝", "궤적 ① 100스텝"처럼 무엇을 바꾼 실험인지 드러나는 이름으로 부른다.

**Why:** 사용자가 "앞으로 10.25 이렇게 표현하지마. 날짜같아"라고 했다(2026-11-05). 숫자만 보면 날짜로 읽혀 무슨 실험인지 알기 어렵다.

**How to apply:** 답변·표 머리글에서 실험을 가리킬 때 이름을 쓴다. 명세 파일 안의 절 번호 체계는 따로 요청이 없으면 그대로 둔다. 관련: [[experiment-flow-summary]], [[poc-own-extensions-phase]]
