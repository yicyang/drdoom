---
description: 用 Doomsday 一句话下达 GPU 推理优化命令（例如：/doom 把 X 在 TP2、并发 16 下的 TPOT 降 15%）
argument-hint: <一句话优化目标>
---

用户想用 Doomsday（doom CLI）做一次 GPU 推理性能优化。用户的目标（原话）：

$ARGUMENTS

请按下面的步骤执行，不要跳步：
1. 环境：确认 `doom` 可用（不可用时执行 `export PATH=/root/workspace/doomsday/bin:$PATH`），`DOOM_HOME` 默认是 `/root/workspace/.doomsday`。
2. 读 `/root/workspace/doomsday/skills/doom-orchestrator/SKILL.md`，之后一直按它工作。
3. 运行 `doom prompt "<用户原话>" --dry-run`，把解析结果（指标、目标、workload、任务类型）和问题清单用简洁的中文告诉用户。原话里提到的仓库路径会被自动识别；没提到的，按问题清单问。
4. 用户确认后，去掉 `--dry-run`（必要时加 `--repo <路径>`、`--id <名字>`）创建任务。spec gate 的问题**一次问齐**，每题带推荐答案；用户答复后用 `doom decide "<摘要>" --gate spec --quote "<用户原话>" -t <task>` 记录。
5. 然后循环：`doom next -t <task> --json` → 按 action 执行 → 先处理输出末尾的“doom 提醒”。性能数字只来自 doom；遇到 gate 就停下来问用户。
6. 每关闭一个里程碑，用 ≤10 行向用户汇报。
