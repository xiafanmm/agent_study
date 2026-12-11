"""Stage 4: Rule-based reward functions for GRPO."""

from __future__ import annotations

import re

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
TOOL_RE = re.compile(r"<(?:python|search)>.*?</(?:python|search)>", re.DOTALL)


def extract_answer(text: str) -> str | None:
    match = ANSWER_RE.search(text)
    return match.group(1).strip() if match else None


def accuracy_reward(completions: list[str], ground_truth: list[str], **kwargs) -> list[float]:
    """+1.0 if <answer> matches ground_truth exactly, else 0.0."""
    rewards: list[float] = []
    for text, truth in zip(completions, ground_truth):
        pred = extract_answer(text)
        rewards.append(1.0 if pred is not None and pred == str(truth).strip() else 0.0)
    return rewards


def format_and_loop_reward(completions: list[str], max_calls: int = 5, **kwargs) -> list[float]:
    """+0.2 for valid <answer> format; -0.5 penalty for excessive tool loops (> max_calls)."""
    rewards: list[float] = []
    for text in completions:
        score = 0.0
        if extract_answer(text) is not None:
            score += 0.2
        num_calls = len(TOOL_RE.findall(text))
        if num_calls > max_calls:
            score -= 0.5
        rewards.append(score)
    return rewards


if __name__ == "__main__":
    preds = [
        "<think>calc</think><python>print(42)</python><output>42</output><answer>42</answer>",
        "<python>1</python>" * 6 + "<answer>0</answer>",
    ]
    truths = ["42", "42"]
    print("accuracy_reward:", accuracy_reward(preds, truths))
    print("format_and_loop_reward:", format_and_loop_reward(preds))
