# 요약·판정·최적화 모델과 출발 지시문

[연구 기억 색인](../MEMORY.md) · 기본 설정 · 2026-12-16 갱신

| 역할 | 모델과 설정 |
|---|---|
| 요약 | Llama-3.1-8B-Instruct, 로컬 vLLM |
| 판정 | Qwen3.8-27B-FP8, 로컬 vLLM |
| 최적화 | Claude API의 Sonnet 4.6(`claude-sonnet-4-6`), 온도 1.0, thinking과 프롬프트 캐시 끔 |

[config.py](../research_colabo/jiyul-poc-repro/CriSPO/experiments/jiyul/config.py)의 `INITIAL_PROMPT`에서 출발한다. 데이터셋 작성 지침이나 정답을 보고 사람이 추론한 요약 요령은 비교군에만 넣는다.

[Qwen을 최적화기로 쓴 실험](optimizer-comparison.md)은 모델 의존성을 점검한 비교다. 추가 모델은 이득이 확인될 때만 쓴다.
