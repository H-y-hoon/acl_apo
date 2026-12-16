"""Extract only the existing optimizer recommendations and resulting instructions."""

import json
import os

from .inputs import LOGS, OUT, digest, freeze, oracle, read, require

REQUESTS = {
    "Claude C": ("stage2b2_edit", "C"), "Claude D": ("stage2b2_d", "D"),
    "Qwen C": ("stage2b2_qwen_cd", "C"), "Qwen D": ("stage2b2_qwen_cd", "D"),
    "Claude E": ("stage2b2_oracle_e/optimizer/Claude", "E"),
    "Qwen E": ("stage2b2_oracle_e/optimizer/Qwen", "E"),
}


def main():
    os.umask(0o077)
    OUT.mkdir(mode=0o700, exist_ok=True)
    evidence = {}
    expected = read(oracle.OUT / "artifact_hashes.json")
    for name, (folder, arm) in REQUESTS.items():
        folder = LOGS / folder
        request_path = folder / "optimizer/requests.json"
        instruction_path, key = (oracle.OUT / "instructions.json", name) if arm == "E" else (
            folder / "instructions.json", arm)
        seal = read(instruction_path.parent / "evaluation_inputs.json")
        require(digest(instruction_path) == seal["instructions_sha256"], "Instruction seal changed")
        request_sha = digest(request_path)
        if arm == "E":
            require(expected[str(request_path.relative_to(oracle.OUT))] == request_sha, "Oracle request seal changed")
        user = json.loads(read(request_path)[arm]["messages"][-1]["content"])
        rows = user["practice_records"]
        recs = {f"{i:03d}": row["recommendation"] for i, row in enumerate(rows, start=1) if "recommendation" in row}
        require(len(rows) == 32 and len(recs) == (0 if arm == "D" else 3)
                and all(set(row) == {"action", "include", "remove"} and row["action"] == "replace"
                        for row in recs.values()), "Recommendation fields or counts differ")
        evidence[name] = {
            "request_sha256": request_sha, "recommendations": recs,
            "instruction": read(instruction_path)[key], "instructions_sha256": digest(instruction_path),
        }
    for arm in "CDE":
        require(evidence[f"Claude {arm}"]["recommendations"] == evidence[f"Qwen {arm}"]["recommendations"],
                f"{arm} recommendation lists differ by optimizer")
    freeze(OUT / "feedback_audit.json", evidence)
    print("C와 E의 공통 교체 권고 각 3건과 C·D·E 지시문 6개를 확인했습니다.")


if __name__ == "__main__":
    main()
