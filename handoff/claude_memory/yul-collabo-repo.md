---
name: yul-collabo-repo
description: "지율에게 넘기는 공개 저장소 H-y-hoon/yul_collabo — Claude Haiku 5.5 단일 모델, 푸시는 사용자가 직접"
metadata:
  node_type: memory
  type: project
  originSessionId: e59213dd-1be2-4146-826a-01b86e951e12
  modified: 2026-11-02T13:42:00.672Z
---

2026-11-02에 `research_colabo/yul_collabo/`(CriSPO 원본 git 기록 위에 PoC 코드)를 만들어 `git add`까지 해 뒀다. 원격은 https://github.com/H-y-hoon/yul_collabo.git (공개, 지율이 공개 동의한 전제)이고 `upstream`은 amazon-science/CriSPO.

정해진 것:
- 지율이 개인 노트북에서 Claude API로 돌린다. 키는 사용자가 개인 메시지로 건네고 `.env`로 읽는다.
- GPT는 넣지 않는다(사용자에게 OpenAI 키 없음). 모델은 CriSPO처럼 하나가 모든 역할: `claude-haiku-5-5`. vLLM(gpt-oss) 경로는 `--backend vllm`으로 남긴다.
- PoC의 다섯 설정(keep-current, judge+ROUGE, concise, line-limit, RCA 상위3·하위2)은 옵션이 아니라 기본 동작이다. 사용자 표현: "디버깅하며 추가한 기본 설정".
- 올리는 건 코드와 README만(구현 명세·결과 파일 제외).
- 커밋·푸시는 사용자가 직접 한다. 이 서버에는 GitHub 인증과 git 사용자 정보가 없다.

**Why:** 지율이 GPU 없이 재현·실험하도록 넘기는 용도.
**How to apply:** 사용자가 키를 `.env`에 넣고 5스텝 PoC를 직접 돌릴 때 등록 방법과 명령(`python -m experiments.jiyul.compare --method poc --steps 5`)을 알려 준다. 관련: [[collaborator-jiyul-critic-apo]], [[apo-workspace-and-coding-rules]]
