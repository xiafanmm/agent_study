"""Stage 2: Batch-collect trajectories via local Magpie gateway (pure httpx, no vendor SDK)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv
from tqdm import tqdm

# Reuse Stage 1 tools to keep the exact same trajectory schema across stages.
STAGE1_DIR = Path(__file__).resolve().parent.parent / "01_react_loop"
sys.path.insert(0, str(STAGE1_DIR))
from tools import TOOL_REGISTRY, TOOL_SCHEMAS  # noqa: E402

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to web search and a Python interpreter. "
    "Use tools whenever you need fresh facts or exact calculations."
)


def chat_completion(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
) -> dict:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": messages,
        "tools": TOOL_SCHEMAS,
    }
    resp = client.post(url, headers=headers, json=payload, timeout=120.0)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]


def run_one(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    question: str,
    max_steps: int = 8,
) -> dict:
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    tool_errors = 0
    finished = False

    for _ in range(max_steps):
        msg = chat_completion(client, base_url, api_key, model, messages)
        messages.append(msg)

        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            for tc in tool_calls:
                name = tc["function"]["name"]
                raw_args = tc["function"].get("arguments", "{}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    if name not in TOOL_REGISTRY:
                        raise KeyError(f"Unknown tool: {name}")
                    result = TOOL_REGISTRY[name](**args)
                except Exception as exc:
                    tool_errors += 1
                    result = f"Tool execution error: {type(exc).__name__}: {exc}"

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": name,
                        "content": str(result),
                    }
                )
        else:
            finished = True
            break

    return {
        "messages": messages,
        "finished": finished,
        "tool_errors": tool_errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["teacher", "student"], required=True)
    parser.add_argument("--questions", default="questions.jsonl")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-steps", type=int, default=8)
    args = parser.parse_args()

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")

    if args.mode == "teacher":
        base_url = os.getenv("MAGPIE_BASE_URL", "http://127.0.0.1:3425/v1")
        api_key = os.getenv("MAGPIE_API_KEY", "magpie")
        model = os.getenv("TEACHER_MODEL", "google/models/gemma-4-31b-it")
    else:
        base_url = os.getenv("STUDENT_BASE_URL", os.getenv("MAGPIE_BASE_URL", "http://127.0.0.1:11434/v1"))
        api_key = os.getenv("STUDENT_API_KEY", os.getenv("MAGPIE_API_KEY", "ollama"))
        model = os.getenv("STUDENT_MODEL", "qwen2.5:3b")

    rows = [
        json.loads(line)
        for line in Path(args.questions).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client() as client, out_path.open("w", encoding="utf-8") as f:
        for row in tqdm(rows, desc=f"{args.mode} ({model})"):
            record = run_one(client, base_url, api_key, model, row["question"], max_steps=args.max_steps)
            record["id"] = row["id"]
            record["question"] = row["question"]
            record["model"] = model
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} trajectories to {out_path}")


if __name__ == "__main__":
    main()
