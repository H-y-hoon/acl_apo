"""저장된 표본과 판정 기록을 오프라인으로 검증한다. 모델을 실행하지 않는다."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "research_colabo/jiyul-poc-repro"
sys.path.insert(0, str(ROOT))

from analysis.feedback_generalization.analyze import load_data
from analysis.stage21_importance.run import read_fixed_examples


def main():
    train = ROOT / "logs/stage2b2_edit/train"
    samples = json.loads((train / "sample.json").read_bytes())["samples"]
    summaries = json.loads((train / "summaries.json").read_bytes())
    if len(samples) != 32 or len({row["id"] for row in samples}) != 32:
        raise ValueError("훈련 대화 32개를 확인하세요.")
    if list(summaries) != [f"{i:03d}" for i in range(1, 33)]:
        raise ValueError("훈련 요약 순서를 확인하세요.")
    read_fixed_examples()  # 시드, 후보 수, 예시 수, 중복 ID 검사
    load_data()  # 검증 ID 순서, 사건 수, 생성·판정·점수 파일 해시 검사
    print("OK · 고정 3쌍, 훈련 32개, 검증 300개, 사건 4,014개와 판정 기록")


if __name__ == "__main__":
    main()
