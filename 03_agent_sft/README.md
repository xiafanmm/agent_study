# Stage 3: Agent SFT with Loss Masking (Day 8–11)

**核心目标：** 把通用 SFT 迁移到多轮 Agent 场景，重点掌握 **Loss Masking（损失掩码）**，教会 3B 小模型“守规矩”调用工具。

## 关键知识点：Loss Masking

多轮 Agent 轨迹包含 `system`、`user`、`assistant`（含思考与 `<tool_call>`）以及 `tool`（环境/搜索引擎返回）四种角色：
- **只对 `assistant` 输出算 Loss**
- **绝不对 `user` 和 `tool` 返回的内容算 Loss**（否则模型会去背诵搜索结果或代码输出）

## 动手任务

1. 合并第二阶段蒸馏出的 `../02_distill_data/data/distilled.jsonl` 与 HuggingFace 开源工具调用数据（如 `glaiveai/glaive-function-calling-v2` 或 `NousResearch/hermes-function-calling-v1` 抽样 2000 条）。
2. 在单张 24GB 显卡上对 `Qwen/Qwen2.5-3B-Instruct` 跑一次 LoRA SFT（可使用 `train_sft.py` 或 `configs/lora_sft.yaml` 配合 LLaMA-Factory）。
3. 将微调后的模型重新部署到 vLLM/Ollama，重测第二阶段的 50 道题，对比工具调用格式准确率。

## 快速运行

```bash
# 首次进入训练阶段，在根目录补装训练依赖
uv sync --extra train

cd 03_agent_sft

# 1. 准备并合并训练数据
uv run python prepare_data.py --local ../02_distill_data/data/processed/distilled.jsonl --out data/train.jsonl

# 2. 启动 TRL LoRA SFT
uv run python train_sft.py --data data/train.jsonl --output-dir outputs/qwen2.5-3b-agent-lora
```

## 过关标准

- [ ] 确认训练时只对 `assistant` token 计算 Loss（检查 labels 中非 assistant 部分为 `-100`）
- [ ] 完成 3B 模型的 LoRA 微调
- [ ] 重测第二阶段 50 道题，验证工具调用格式准确率明显提升
