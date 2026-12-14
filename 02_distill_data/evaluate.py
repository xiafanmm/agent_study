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


def inspect_row(row: dict) -> dict:
    """Inspect a single trajectory for tool usage and runtime/output issues."""
    msgs = row.get("messages") or []
    search_calls = 0
    py_calls = 0
    py_no_stdout = 0
    py_runtime_err = 0

    for m in msgs:
        for tc in m.get("tool_calls") or []:
            fn_name = tc.get("function", {}).get("name")
            if fn_name == "search_web":
                search_calls += 1
            elif fn_name == "execute_python":
                py_calls += 1
        if m.get("role") == "tool":
            content = str(m.get("content", ""))
            if "no stdout" in content:
                py_no_stdout += 1
            if content.startswith("Error:") or content.startswith("Tool execution error:"):
                py_runtime_err += 1

    last_content = (msgs[-1].get("content") or "").strip() if msgs else ""
    empty_final = not last_content

    return {
        "search_calls": search_calls,
        "py_calls": py_calls,
        "py_no_stdout": py_no_stdout,
        "py_runtime_err": py_runtime_err,
        "empty_final": empty_final,
    }


def summarize(label: str, rows: list[dict]) -> None:
    if not rows:
        print(f"[{label}] no records found.")
        return
    total = len(rows)
    finished = sum(1 for r in rows if r.get("finished"))
    zero_err = sum(1 for r in rows if r.get("tool_errors", 0) == 0)
    total_err = sum(r.get("tool_errors", 0) for r in rows)

    details = [inspect_row(r) for r in rows]
    search_calls = sum(d["search_calls"] for d in details)
    py_calls = sum(d["py_calls"] for d in details)
    py_no_stdout = sum(d["py_no_stdout"] for d in details)
    py_runtime_err = sum(d["py_runtime_err"] for d in details)
    empty_final = sum(1 for d in details if d["empty_final"])

    print(
        f"[{label}] total={total} | finished={finished}/{total} | "
        f"zero_schema_err={zero_err}/{total} (schema_errs={total_err})"
    )
    print(
        f"  └─ search_calls={search_calls} | py_calls={py_calls} | "
        f"py_no_stdout={py_no_stdout} | py_runtime_err={py_runtime_err} | "
        f"empty_final={empty_final}"
    )


def is_clean_trajectory(row: dict) -> bool:
    if not row.get("finished") or row.get("tool_errors", 0) != 0:
        return False
    d = inspect_row(row)
    return not d["empty_final"] and d["py_no_stdout"] == 0 and d["py_runtime_err"] == 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", default="data/raw/teacher/trajectories.jsonl")
    parser.add_argument("--student", default="data/raw/student/trajectories.jsonl")
    parser.add_argument("--out", default="data/processed/distilled.jsonl")
    args = parser.parse_args()

    teacher_rows = load_jsonl(Path(args.teacher))
    student_rows = load_jsonl(Path(args.student))

    summarize("teacher", teacher_rows)
    summarize("student", student_rows)

    clean = [{"messages": r["messages"]} for r in teacher_rows if is_clean_trajectory(r)]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in clean:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\nExported {len(clean)} clean teacher trajectories to {out_path}")


if __name__ == "__main__":
    main()
