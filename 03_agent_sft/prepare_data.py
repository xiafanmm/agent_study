"""Stage 3: Merge local distilled trajectories with optional HF tool-calling data."""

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", default="../02_distill_data/data/processed/distilled.jsonl")
    parser.add_argument("--hf-dataset", default="", help="Optional HF dataset name, e.g. NousResearch/hermes-function-calling-v1")
    parser.add_argument("--hf-samples", type=int, default=2000)
    parser.add_argument("--out", default="data/train.jsonl")
    args = parser.parse_args()

    rows = load_jsonl(Path(args.local))
    print(f"Loaded {len(rows)} local distilled trajectories.")

    if args.hf_dataset:
        from datasets import load_dataset

        ds = load_dataset(args.hf_dataset, split="train")
        ds = ds.shuffle(seed=42).select(range(min(args.hf_samples, len(ds))))
        for item in ds:
            if "messages" in item:
                rows.append({"messages": item["messages"]})
        print(f"Total rows after mixing HF dataset: {len(rows)}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved SFT dataset to {out_path}")


if __name__ == "__main__":
    main()
