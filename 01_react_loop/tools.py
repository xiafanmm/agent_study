"""Local tools and OpenAI function-calling schemas shared by Stage 1 & Stage 2."""

from __future__ import annotations

import contextlib
import io
import json
import os
import time
from typing import Any

import httpx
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


def _search_tavily(query: str, max_results: int, api_key: str) -> str:
    resp = httpx.post(
        "https://api.tavily.com/search",
        json={
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    data = resp.json()
    compact = [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": item.get("content", ""),
        }
        for item in data.get("results", [])
    ]
    return json.dumps(compact, ensure_ascii=False, indent=2)


def _search_ddgs(query: str, max_results: int, retries: int = 2) -> str:
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))
            return json.dumps(results, ensure_ascii=False, indent=2)
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(1.5)
    return f"Search error: {type(last_exc).__name__}: {last_exc}"


def search_web(query: str, max_results: int = 5) -> str:
    """Search the web via Tavily (if TAVILY_API_KEY is set), else fallback to DuckDuckGo."""
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key:
        try:
            return _search_tavily(query, max_results=max_results, api_key=tavily_key)
        except Exception as exc:
            return f"Tavily search error: {type(exc).__name__}: {exc}"
    return _search_ddgs(query, max_results=max_results)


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
