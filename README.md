# Agent Study (16-Day Hands-On Roadmap)

用 2~3 周沿着同一套 Trajectory 数据格式，从手写原生 ReAct 循环一路打穿到轨迹蒸馏、Agent SFT 和最小 Agent RL (GRPO)。

```text
01_react_loop (Day 1-3) ──▶ 02_distill_data (Day 4-7) ──▶ 03_agent_sft (Day 8-11) ──▶ 04_agent_rl (Day 12-16)
手搓原生 ReAct 循环          用强模型蒸馏轨迹数据          给小模型做 Agent SFT          跑通最小 Agent RL (GRPO)
```

## 项目目录

| 阶段 | 目录 | 天数 | 核心目标 |
| :--- | :--- | :--- | :--- |
| Stage 1 | `01_react_loop/` | Day 1–3 | 不使用框架，手搓 ReAct 循环 + 工具调用，搞懂 `trajectory.json` 底层结构 |
| Stage 2 | `02_distill_data/` | Day 4–7 | 用本地 3B 小模型对比旗舰模型，观察翻车点并收集第一批高质量轨迹数据 |
| Stage 3 | `03_agent_sft/` | Day 8–11 | 掌握多轮 Agent SFT 的 Loss Masking，用 LoRA 微调 3B 模型提升工具调用准确率 |
| Stage 4 | `04_agent_rl/` | Day 12–16 | 搭建本地沙盒 + 规则奖励函数，跑通最小 GRPO 训练并观察奖励与步数曲线 |

## 环境与包管理 (`uv`)

整个项目在根目录共享一个 `uv` 环境（[pyproject.toml](pyproject.toml)），按阶段分组安装依赖：

```bash
# 阶段一、二：只装轻量依赖（httpx / ddgs / dotenv / tqdm）
uv sync

# 阶段三、四：在同一个 .venv 中补装训练依赖（torch / transformers / trl / peft / wandb）
uv sync --extra train
```

在根目录或任意子目录下都可以直接 `uv run`，`uv` 会自动复用根目录的 `.venv`：

```bash
uv run python 01_react_loop/main.py

# 任意阶段把轨迹 (.json / .jsonl) 转成 Markdown 方便在 VS Code 中预览 (Cmd+Shift+V)
uv run traj2md 01_react_loop/trajectories/trajectory.json
uv run traj2md 02_distill_data/data/student_raw.jsonl --limit 5
```

复制 `.env.example` 为 `.env`，配置你的 Magpie 本地网关地址（`MAGPIE_BASE_URL`）、网关 Key（`MAGPIE_API_KEY`）与模型名即可，全程通过 `httpx` 直连本地网关，不依赖云端官方 SDK：

```bash
cp .env.example .env
```

## 速成三不原则

1. **跳过前端和花哨 UI**：全程在命令行 / Notebook 看纯文本 JSON 日志。
2. **跳过复杂的多框架对比**：吃透原生 API 循环后再按需看一眼 LangGraph 即可。
3. **Agent RL 先用本地模拟环境**：用本地检索或 Python 沙盒替代公网 API，毫秒级响应、避免限流。
