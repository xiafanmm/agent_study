"""Local tools and OpenAI function-calling schemas for Stage 1."""

from __future__ import annotations

import contextlib
import io
import json
from typing import Any

from ddgs import DDGS


def execute_python(code: str) -> str:
    """Execute a small Python snippet and return stdout or traceback."""
    stdout = io.StringIO()
    local_env: dict[str, Any] = {}
    try:
        with contextlib.redirect_stdout(stdout):
            exec(code, {"__builtins__": __builtins__}, local_env)
        output = stdout.getvalue().strip()
        return output if output else "(executed successfully, no stdout)"
    except Exception as exc:
        return f"Error: {type(exc).__name__}: {exc}"


def search_web(query: str, max_results: int = 5) -> str:
    """Search the web via DuckDuckGo and return compact JSON results."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        return json.dumps(results, ensure_ascii=False, indent=2)
    except Exception as exc:
        return f"Search error: {type(exc).__name__}: {exc}"


TOOL_REGISTRY = {
    "execute_python": execute_python,
    "search_web": search_web,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "execute_python",
            "description": "Execute Python code for math calculations or data processing. Always print the final result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to run."},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for up-to-date facts or numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "max_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
]
