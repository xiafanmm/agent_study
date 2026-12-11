"""Stage 4: Minimal GRPO training skeleton using TRL GRPOTrainer."""

from __future__ import annotations

import argparse

from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from rewards import accuracy_reward, format_and_loop_reward

SYSTEM_PROMPT = (
    "Solve the math problem step by step. Put reasoning in <think>...</think>, "
    "optional Python code in <python>...</python>, and the final answer in <answer>...</answer>."
)


def build_toy_dataset() -> Dataset:
    """Tiny arithmetic dataset to verify the GRPO pipeline end-to-end."""
    samples = [
        {"prompt": f"{SYSTEM_PROMPT}\n\nQuestion: What is 17 * 23?", "ground_truth": "391"},
        {"prompt": f"{SYSTEM_PROMPT}\n\nQuestion: What is 125 + 378?", "ground_truth": "503"},
        {"prompt": f"{SYSTEM_PROMPT}\n\nQuestion: What is 144 / 12 + 19?", "ground_truth": "31"},
        {"prompt": f"{SYSTEM_PROMPT}\n\nQuestion: What is 2^10 - 24?", "ground_truth": "1000"},
    ]
    return Dataset.from_list(samples)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output-dir", default="outputs/qwen2.5-1.5b-grpo")
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()

    dataset = build_toy_dataset()

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    training_args = GRPOConfig(
        output_dir=args.output_dir,
        max_steps=args.steps,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_generations=4,
        max_completion_length=512,
        learning_rate=5e-6,
        bf16=True,
        logging_steps=1,
        report_to="wandb",
    )

    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=[accuracy_reward, format_and_loop_reward],
        args=training_args,
        train_dataset=dataset,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    print(f"Saved GRPO model to {args.output_dir}")


if __name__ == "__main__":
    main()
