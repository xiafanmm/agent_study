"""Stage 1: Minimal native ReAct loop via local Magpie gateway (pure httpx, no vendor SDK)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

from tools import TOOL_REGISTRY, TOOL_SCHEMAS

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
from utils.traj2md import save_trajectory_md  # noqa: E402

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


def run_agent(query: str, max_steps: int = 8) -> list[dict]:
    base_url = os.getenv("MAGPIE_BASE_URL", "http://127.0.0.1:3425/v1")
    api_key = os.getenv("MAGPIE_API_KEY", "magpie")
    model = os.getenv("TEACHER_MODEL", "google/models/gemma-4-31b-it")

    # messages: list[dict] = [
    #     {"role": "system", "content": SYSTEM_PROMPT},
    #     {"role": "user", "content": query},
    # ]

    # with httpx.Client() as client:
    #     for step in range(1, max_steps + 1):
    #         msg = chat_completion(client, base_url, api_key, model, messages)
    #         messages.append(msg)

    #         tool_calls = msg.get("tool_calls") or []
    #         if tool_calls:
    #             for tc in tool_calls:
    #                 name = tc["function"]["name"]
    #                 raw_args = tc["function"].get("arguments", "{}")
    #                 try:
    #                     args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    #                     result = TOOL_REGISTRY[name](**args)
    #                 except Exception as exc:
    #                     result = f"Tool execution error: {type(exc).__name__}: {exc}"

    #                 print(f"[step {step}] {name}({raw_args}) -> {str(result)[:160]}")
    #                 messages.append(
    #                     {
    #                         "role": "tool",
    #                         "tool_call_id": tc["id"],
    #                         "name": name,
    #                         "content": str(result),
    #                     }
    #                 )
    #         else:
    #             print(f"\n[final]\n{msg.get('content', '')}")
    #             break

    # return messages

    messages : list[dict] = [
        {"role" : "system", "content" : SYSTEM_PROMPT},
        {"role" : "user", "content" : query}
    ]


    with httpx.Client() as client:
        for step in range(1, max_steps + 1):
            msg = chat_completion(
                client=client,
                base_url= base_url,
                api_key=api_key,
                model=model,
                messages=messages,
            )
            messages.append(msg)

            tool_calls = msg.get("tool_calls") or []
            if tool_calls:
                for tc in tool_calls:
                    name = tc["function"]["name"]
                    raw_args = tc["function"].get("arguments", "{}")
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        result = TOOL_REGISTRY[name](**args)
                    except Exception as exc:
                        result = f"Tool execution error: {type(exc).__name__} : {exc}"

                    print(f"[step {step}] {name} ({raw_args}) -> {str(result)[:160]}")
                    messages.append(
                        {
                            "role" : "tool",
                            "tool_call_id" : tc['id'],
                            "name" : name,
                            "content" : str(result)
                        }
                    )
            else:
                print(f"\n[final]\n{msg.get('content', '')}")
                break
    return messages




def main() -> None:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    query = " ".join(sys.argv[1:]) or "计算 2^20 + 123456 的值，并用 Python 验证结果是否为质数。"

    messages = run_agent(query)
    out_path = Path(__file__).resolve().parent / "trajectories" / "trajectory.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(messages, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = save_trajectory_md(messages, out_path.with_suffix(".md"), title="Stage 1 Trajectory")
    print(f"\nSaved trajectory to {out_path} and {md_path}")


if __name__ == "__main__":
    main()
