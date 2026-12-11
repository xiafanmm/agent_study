# Stage 4 Reading & Experiment Notes

## Search-R1 (`PeterGriffinJin/Search-R1`) Checklist
- [ ] 克隆仓库并通读 Rollout 代码：模型生成 `<search>...</search>` 时如何暂停生成、调用本地检索服务、注入 `<information>...</information>` 后继续生成
- [ ] 阅读 Reward 计算函数：如何解析 `<answer>` 并打分
- [ ] 观察 WandB 指标：`reward_mean`、`response_length`、检索调用次数

## RAGEN (`ZihanWang314/RAGEN`) Checklist
- [ ] 对比多轮环境交互的 Trajectory Rollout 与 GRPO Advantage 计算方式
- [ ] 记录单卡 / 多卡显存占用与吞吐量
