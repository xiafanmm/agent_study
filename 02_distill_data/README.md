# Stage 2: Small Model Failures & Trajectory Distillation (Day 4–7)

**核心目标：** 亲眼观察未经 Agent 微调的 3B 小模型在哪里翻车，并用旗舰模型攒出第一批高质量多轮工具调用轨迹数据。

## 动手任务

1. 用 Ollama 或 vLLM 拉起开源小模型（如 `Qwen2.5-3B-Instruct` 或 `Llama-3.2-3B-Instruct`）：
   ```bash
   ollama pull qwen2.5:3b
   ```
2. 扩充 `questions.jsonl` 到 50 道“连查带算”的复合题。
3. 分别通过 Magpie 本地网关调用强模型（Teacher）和本地 3B 小模型（Student）跑完 50 道题，对比翻车模式（JSON 少括号、参数名乱编、报错死循环等）。
4. 筛选出答对且格式规范的 Teacher 轨迹，保存为 `data/distilled.jsonl`，供第三阶段 SFT 使用。

## 快速运行

```bash
cd 02_distill_data

# 1. 用强模型采集轨迹
uv run python collect.py --mode teacher --out data/teacher_raw.jsonl

# 2. 用本地 3B 模型跑同一批题观察翻车
uv run python collect.py --mode student --out data/student_raw.jsonl

# 3. 统计工具调用错误率并筛选高质量轨迹
uv run python evaluate.py --teacher data/teacher_raw.jsonl --student data/student_raw.jsonl --out data/distilled.jsonl
```

## 过关标准

- [ ] 对比记录 3B 小模型的典型翻车案例
- [ ] 获得一份高质量多轮工具调用数据集 `data/distilled.jsonl`（40+ 条）
