"""Stage 2: Batch-collect trajectories via local Magpie gateway or Ollama (with 429 retry)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from tqdm import tqdm

# Reuse Stage 1 tools and shared traj2md renderer to keep schemas consistent.
ROOT_DIR = Path(__file__).resolve().parent.parent
STAGE1_DIR = ROOT_DIR / "01_react_loop"
for _p in (str(ROOT_DIR), str(STAGE1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from tools import TOOL_REGISTRY, TOOL_SCHEMAS  # noqa: E402
from utils.traj2md import convert_file  # noqa: E402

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
    max_retries: int = 6,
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

    for attempt in range(max_retries):
        resp = client.post(url, headers=headers, json=payload, timeout=180.0)
        if resp.status_code == 429 or resp.status_code >= 500:
            retry_after = resp.headers.get("Retry-After")
            wait_s = float(retry_after) if retry_after and retry_after.isdigit() else min(60, 10 * (2**attempt))
            tqdm.write(f"[retry {attempt + 1}/{max_retries}] HTTP {resp.status_code}, waiting {wait_s:.0f}s...")
            time.sleep(wait_s)
            continue
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]

    resp.raise_for_status()
    return {}


def run_one(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    question: str,
    max_steps: int = 8,
    step_delay: float = 0.0,
) -> dict:
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    tool_errors = 0
    finished = False

    for step in range(max_steps):
        if step > 0 and step_delay > 0:
            time.sleep(step_delay)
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
    parser.add_argument("--out", default=None, help="Output JSONL path (default: data/raw/<mode>/trajectories.jsonl)")
    parser.add_argument("--preview", default=None, help="Output Markdown preview path (default: data/previews/<mode>/trajectories.md)")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--delay", type=float, default=None, help="Seconds to pause between LLM calls (default: 3s for teacher, 0s for student)")
    parser.add_argument("--model", default=None, help="Optional model ID override")
    args = parser.parse_args()

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")

    if args.mode == "teacher":
        base_url = os.getenv("MAGPIE_BASE_URL", "http://127.0.0.1:3425/v1")
        api_key = os.getenv("MAGPIE_API_KEY", "magpie")
        model = args.model or os.getenv("TEACHER_MODEL", "google/models/gemma-4-31b-it")
        step_delay = args.delay if args.delay is not None else 3.0
    else:
        base_url = os.getenv("STUDENT_BASE_URL", os.getenv("MAGPIE_BASE_URL", "http://127.0.0.1:11434/v1"))
        api_key = os.getenv("STUDENT_API_KEY", os.getenv("MAGPIE_API_KEY", "ollama"))
        model = args.model or os.getenv("STUDENT_MODEL", "qwen2.5:3b")
        step_delay = args.delay if args.delay is not None else 0.0

    rows = [
        json.loads(line)
        for line in Path(args.questions).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    out_path = Path(args.out) if args.out else Path("data") / "raw" / args.mode / "trajectories.jsonl"
    preview_path = Path(args.preview) if args.preview else Path("data") / "previews" / args.mode / "trajectories.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client() as client, out_path.open("w", encoding="utf-8") as f:
        for i, row in enumerate(tqdm(rows, desc=f"{args.mode} ({model})")):
            if i > 0 and step_delay > 0:
                time.sleep(step_delay)
            record = run_one(
                client,
                base_url,
                api_key,
                model,
                row["question"],
                max_steps=args.max_steps,
                step_delay=step_delay,
            )
            record["id"] = row["id"]
            record["question"] = row["question"]
            record["model"] = model
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

    convert_file(out_path, dst=preview_path)
    print(f"Wrote {len(rows)} trajectories to {out_path}")
    print(f"Rendered Markdown preview to {preview_path}")


if __name__ == "__main__":
    main()
