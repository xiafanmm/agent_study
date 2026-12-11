"""Stage 2: Compare teacher vs student trajectories and filter clean SFT data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def summarize(label: str, rows: list[dict]) -> None:
    if not rows:
        print(f"[{label}] no records found.")
        return
    total = len(rows)
    finished = sum(1 for r in rows if r.get("finished"))
    zero_err = sum(1 for r in rows if r.get("tool_errors", 0) == 0)
    total_err = sum(r.get("tool_errors", 0) for r in rows)
    print(
        f"[{label}] total={total} | finished={finished}/{total} | "
        f"zero_tool_error={zero_err}/{total} | total_tool_errors={total_err}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", default="data/teacher_raw.jsonl")
    parser.add_argument("--student", default="data/student_raw.jsonl")
    parser.add_argument("--out", default="data/distilled.jsonl")
    args = parser.parse_args()

    teacher_rows = load_jsonl(Path(args.teacher))
    student_rows = load_jsonl(Path(args.student))

    summarize("teacher", teacher_rows)
    summarize("student", student_rows)

    clean = [
        {"messages": r["messages"]}
        for r in teacher_rows
        if r.get("finished") and r.get("tool_errors", 0) == 0
    ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in clean:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Exported {len(clean)} clean teacher trajectories to {out_path}")


if __name__ == "__main__":
    main()
