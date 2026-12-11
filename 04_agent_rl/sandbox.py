"""Stage 4: Millisecond-level local sandbox for Agent RL rollouts."""

from __future__ import annotations

import contextlib
import io
import re
from typing import Any

PYTHON_TAG_RE = re.compile(r"<python>(.*?)</python>", re.DOTALL)


def run_python_sandbox(code: str) -> str:
    """Fast local Python execution sandbox for arithmetic / logic rollouts."""
    stdout = io.StringIO()
    local_env: dict[str, Any] = {}
    try:
        with contextlib.redirect_stdout(stdout):
            exec(code.strip(), {"__builtins__": {"print": print, "range": range, "sum": sum, "len": len, "abs": abs, "round": round, "min": min, "max": max, "int": int, "float": float}}, local_env)
        out = stdout.getvalue().strip()
        return out if out else "(no output)"
    except Exception as exc:
        return f"Error: {type(exc).__name__}: {exc}"


def step_environment(completion: str) -> str | None:
    """If completion contains a <python>...</python> block, execute it and wrap in <output>."""
    matches = PYTHON_TAG_RE.findall(completion)
    if not matches:
        return None
    result = run_python_sandbox(matches[-1])
    return f"<output>{result}</output>"


if __name__ == "__main__":
    sample = "<think>Compute 17 * 23.</think><python>print(17 * 23)</python>"
    print("Sandbox test:", step_environment(sample))
