---
name: dont-overflag-obvious-defaults
description: "지율 재현에서 상식적으로 정해지는 것(태스크별 정량 지표 등)은 \"확인 필요\"로 묻지 말고 기본값으로 진행"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 8c99df65-fedd-43a3-b7a4-83f1da084499
  modified: 2026-10-31T14:55:45.096Z
---

자명하게 정해지는 사항을 "확인 필요"나 지율에게 물을 질문으로 올리지 않는다. 예를 들어 정량 지표는 태스크에 따라 다르고, 요약이면 ROUGE를 쓴다 (2026-10-31, 사용자 강한 지적: "적당히 좀 해, 왜 말도 안 되는 걸 묻고 있어").

**Why:** 그림에 없는 칸을 전부 열린 질문으로 나열하자, 사용자가 상식적인 것까지 묻는다며 짜증을 냈다.

**How to apply:** 연구 판단이 실제로 갈리는 것만 확인 필요로 남긴다. 예: judge가 정답을 보는지, 후보 선택 방식. 나머지는 합리적 기본값을 정해 진행하고, 무엇으로 정했는지 한 줄로 적는다. 2026-10-31 기준 확정 기본값은 구현 명세 10.13절에 있다. 관련: [[quant-vs-qual-terms]], [[collaborator-jiyul-critic-apo]]
