"""Convert Agent trajectories (.json / .jsonl) from Stages 1-4 into readable Markdown."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

COLLAPSE_CHAR_LIMIT = 400
COLLAPSE_LINE_LIMIT = 8

RL_TAG_RE = re.compile(
    r"<(think|python|output|search|information|answer)>(.*?)</\1>",
    re.DOTALL,
)


def _format_collapsible(summary: str, body: str, lang: str = "") -> str:
    fence = f"```{lang}\n{body}\n```" if lang else body
    return f"<details>\n<summary>{summary}</summary>\n\n{fence}\n\n</details>\n"


def _maybe_collapse(label: str, text: str, lang: str = "") -> str:
    text = text.strip()
    if not text:
        return ""
    if len(text) > COLLAPSE_CHAR_LIMIT or text.count("\n") >= COLLAPSE_LINE_LIMIT:
        return _format_collapsible(f"{label}（共 {len(text)} 字，点击展开）", text, lang=lang)
    if lang:
        return f"```{lang}\n{text}\n```\n"
    return f"{text}\n"


def _render_tool_calls(tool_calls: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for tc in tool_calls:
        fn = tc.get("function", {})
        name = fn.get("name", "unknown_tool")
        raw_args = fn.get("arguments", "{}")
        lines.append(f"**Tool Call:** `{name}`\n")

        if isinstance(raw_args, dict):
            args: Any = raw_args
            parse_ok = True
        else:
            try:
                args = json.loads(raw_args)
                parse_ok = True
            except Exception:
                args = raw_args
                parse_ok = False

        if not parse_ok:
            lines.append("> ⚠️ Invalid JSON arguments\n")
            lines.append(f"```text\n{raw_args}\n```\n")
        elif isinstance(args, dict) and "code" in args and isinstance(args["code"], str):
            lines.append(f"```python\n{args['code'].rstrip()}\n```\n")
            extra = {k: v for k, v in args.items() if k != "code"}
            if extra:
                lines.append(f"```json\n{json.dumps(extra, ensure_ascii=False, indent=2)}\n```\n")
        else:
            lines.append(f"```json\n{json.dumps(args, ensure_ascii=False, indent=2)}\n```\n")
    return lines


def render_messages_md(messages: list[dict[str, Any]], title: str | None = None) -> str:
    """Render an OpenAI-style multi-turn messages list into clean Markdown."""
    lines: list[str] = []
    if title:
        lines.append(f"# {title}\n")

    for i, msg in enumerate(messages, 1):
        role = str(msg.get("role", "unknown")).upper()
        name = msg.get("name")
        heading = f"## {i}. {role}" + (f" (`{name}`)" if name else "")
        lines.append(f"{heading}\n")

        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        if reasoning:
            lines.append(_format_collapsible("Thinking / Reasoning（点击展开）", str(reasoning).strip()))

        content = msg.get("content")
        if content:
            text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, indent=2)
            if role == "TOOL":
                # Pretty-print JSON tool outputs (e.g. search_web) when possible.
                lang = "text"
                try:
                    parsed = json.loads(text)
                    text = json.dumps(parsed, ensure_ascii=False, indent=2)
                    lang = "json"
                except Exception:
                    pass
                lines.append(_maybe_collapse("Tool 输出", text, lang=lang))
            else:
                lines.append(f"{text.strip()}\n")

        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            lines.extend(_render_tool_calls(tool_calls))

    return "\n".join(lines).rstrip() + "\n"


def render_rl_rollout_md(record: dict[str, Any], index: int) -> str:
    """Render a Stage 4 RL rollout record (prompt + completion + optional reward)."""
    lines: list[str] = []
    reward = record.get("reward")
    header = f"## Rollout {index}" + (f" (reward: `{reward}`)" if reward is not None else "")
    lines.append(f"{header}\n")

    if record.get("prompt"):
        lines.append("### Prompt\n")
        lines.append(f"{str(record['prompt']).strip()}\n")

    completion = str(record.get("completion", "")).strip()
    if completion:
        lines.append("### Completion\n")
        matches = list(RL_TAG_RE.finditer(completion))
        if not matches:
            lines.append(f"{completion}\n")
        else:
            for m in matches:
                tag, body = m.group(1), m.group(2).strip()
                if tag == "think":
                    lines.append(_format_collapsible("`<think>`（点击展开）", body))
                elif tag == "python":
                    lines.append(f"**`<python>`**\n```python\n{body}\n```\n")
                elif tag == "output":
                    lines.append(_maybe_collapse("`<output>`", body, lang="text"))
                elif tag == "search":
                    lines.append(f"**`<search>`**: `{body}`\n")
                elif tag == "information":
                    lines.append(_maybe_collapse("`<information>`", body, lang="text"))
                elif tag == "answer":
                    lines.append(f"**`<answer>`**: {body}\n")

    if record.get("ground_truth") is not None:
        lines.append(f"**Ground Truth:** `{record['ground_truth']}`\n")

    return "\n".join(lines)


def save_trajectory_md(messages: list[dict[str, Any]], out_path: str | Path, title: str | None = None) -> Path:
    """Save a messages list directly to a Markdown file."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_messages_md(messages, title=title), encoding="utf-8")
    return path


def convert_file(src: Path, dst: Path | None = None, limit: int | None = None) -> Path:
    """Convert a .json or .jsonl trajectory file into a .md file."""
    out_path = dst if dst is not None else src.with_suffix(".md")
    text = src.read_text(encoding="utf-8").strip()

    if src.suffix == ".jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
        if limit is not None:
            records = records[:limit]

        sections: list[str] = [f"# {src.name} ({len(records)} items)\n"]
        for idx, rec in enumerate(records, 1):
            if isinstance(rec, dict) and "messages" in rec:
                meta_parts = []
                for key in ("id", "model", "finished", "tool_errors"):
                    if key in rec:
                        meta_parts.append(f"{key}=`{rec[key]}`")
                meta_str = " | ".join(meta_parts)
                sections.append(f"---\n\n# Item {idx}" + (f" ({meta_str})" if meta_str else "") + "\n")
                sections.append(render_messages_md(rec["messages"]))
            elif isinstance(rec, dict) and ("completion" in rec or "prompt" in rec):
                sections.append("---\n")
                sections.append(render_rl_rollout_md(rec, idx))
            else:
                sections.append(f"## Item {idx}\n```json\n{json.dumps(rec, ensure_ascii=False, indent=2)}\n```\n")
        content = "\n".join(sections)
    else:
        data = json.loads(text)
        if isinstance(data, list):
            content = render_messages_md(data, title=src.name)
        elif isinstance(data, dict) and "messages" in data:
            content = render_messages_md(data["messages"], title=src.name)
        elif isinstance(data, dict) and ("completion" in data or "prompt" in data):
            content = f"# {src.name}\n\n" + render_rl_rollout_md(data, 1)
        else:
            content = f"# {src.name}\n\n```json\n{json.dumps(data, ensure_ascii=False, indent=2)}\n```\n"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Agent trajectory .json/.jsonl to Markdown.")
    parser.add_argument("input", help="Path to trajectory .json or .jsonl file")
    parser.add_argument("-o", "--out", default=None, help="Output .md path (defaults to same name with .md)")
    parser.add_argument("--limit", type=int, default=None, help="Max items to render for .jsonl files")
    args = parser.parse_args()

    src = Path(args.input)
    dst = Path(args.out) if args.out else None
    out_path = convert_file(src, dst=dst, limit=args.limit)
    print(f"Rendered Markdown to {out_path}")


if __name__ == "__main__":
    main()
