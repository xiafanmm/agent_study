# Stage 4: Minimal Agent RL with Sandbox & GRPO (Day 12–16)

**核心目标：** 实战 Agentic RL，使用本地沙盒与规则奖励函数跑通 GRPO，让小模型靠试错学会多步工具调用与自我纠错。

## 首选开源练手仓库（二选一）

- **`PeterGriffinJin/Search-R1`**（推荐）：基于 `verl`，训练模型自主决定 `<search>...</search>`、读取 `<information>...</information>` 并输出 `<answer>...</answer>`。
- **`ZihanWang314/RAGEN`**：教学级多轮交互 Agent RL 代码库，Rollout 采样与 GRPO 更新拆解清晰。

## 重点修改与理解的两个模块

1. **环境交互循环（`sandbox.py`）**：使用毫秒级本地 Python 沙盒 / 本地模拟检索，避免 RL 高并发试错时公网 API 被限流。
2. **规则奖励函数（`rewards.py`）**：
   - 最终答案匹配标准答案：`+1.0`
   - 标签格式完全合法（`<think>` / `<python>` / `<answer>`）：`+0.2`
   - 无意义循环超过 5 次：`-0.5`

## 快速运行（极简 TRL GRPO 骨架）

```bash
# 如尚未安装训练依赖，先在根目录执行：
uv sync --extra train

cd 04_agent_rl

# 测试本地沙盒与奖励函数
uv run python sandbox.py
uv run python rewards.py

# 启动最小 GRPO 训练（建议在 24GB~40GB GPU 机器上运行）
uv run python train_grpo.py --model Qwen/Qwen2.5-1.5B-Instruct --output-dir outputs/qwen2.5-1.5b-grpo
```

## 过关标准

- [ ] 跑通本地沙盒 Rollout 与规则奖励计算
- [ ] 启动 GRPO 训练，并在 TensorBoard / WandB 上观察到 `reward_mean` 与 `response_length` 曲线稳步上升
