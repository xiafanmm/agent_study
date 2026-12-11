# Stage 1: Native ReAct Loop (Day 1–3)

**核心目标：** 不使用任何 Agent 框架，也不依赖云端厂商 SDK，直接用 `httpx` 请求 Magpie 本地网关手搓 ReAct 循环，看清多轮对话与工具调用的底层 `trajectory.json` 结构。

## 动手任务

1. 挂载两个本地工具：
   - `execute_python(code)`：执行 Python 代码做数学计算或数据处理
   - `search_web(query)`：调用 DuckDuckGo / Tavily 搜索实时信息
2. 实现 `while step < max_steps:` 循环，并将每轮完整的 `messages` 保存为 `trajectories/trajectory.json`。
3. 打开生成的 JSON，理解 `system`、`user`、`assistant (tool_calls)`、`tool` 四种角色的交替排列方式。

## 快速运行

```bash
# 首次在根目录同步轻量依赖即可
uv sync
uv run python 01_react_loop/main.py "查询英伟达和苹果的最新市值，并用 Python 计算二者的差值和比例"
```

## 配套阅读

- `datawhalechina/Hello-Agents` 前三章
- `huggingface/smolagents` 核心循环源码（关注异常解析与重试机制）

## 过关标准

- [ ] 完整跑通 `while step < max_steps:` 工具调用循环
- [ ] 保存并读懂 `trajectories/trajectory.json` 的完整消息结构
