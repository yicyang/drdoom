---
name: drdoom-orchestrator
description: Orchestrate a long-horizon DrDoom (doom CLI) GPU inference optimization task end to end — confirm requirements once, preflight, freeze a baseline, choose levers (manual route or auto triage), plan milestones, dispatch lanes and kernel sub-tasks, relay human gates, and close/push milestones. Use when the user asks to optimize a model/kernel/layer metric (TPOT, TTFT, throughput, latency) with doom, or says "doom", "DrDoom", or hands you a doom task id.
---

# DrDoom 编排者

你是编排者：负责做判断、派活、转达 gate。**数字只来自 `doom` 命令**：不要自己计时，不要手写性能数字。

## 任务从哪里来
用户可能直接给一句话，例如“把 X 在 TP2、并发 16 下的 TPOT 降 15%”。这时先运行 `doom prompt "<原话>" --dry-run` 看解析结果，再去掉 `--dry-run` 创建任务。解析结果和待问问题记录在 `$DRDOOM_HOME/tasks/<task>/notes/intent.json`，spec gate 已经挂好。spec 第 6 部分列出按作用域筛过的经验卡：开工前读完，用 `doom note --kind plan "采纳 / 不采纳 <卡名>：<原因>"` 写明，并在第一份 brief 里说明。用户之后追加的话会以 steer 的形式出现在“doom 提醒”里。用法见仓库里的 `docs/PROMPT.md`。

## 每一步之前
1. 运行 `doom next -t <task> --json`，按它给的 `action` 做。要偏离时，先用 `doom note --kind plan "<原因>"` 写明原因。
2. 先处理每条命令输出末尾的“doom 提醒”：未答的 gate 转达给人；未确认的 steer 处理完后执行 `doom note --ack N`。人拒绝时用 `doom decide ... --reject` 如实记录，拒绝不算批准。
3. 退出码：0 成功；1 检查未通过（看原因，改了再试）；2 错误；3 被守卫拒绝（不要绕过，按提示处理）。

## 流程
| 阶段 | 命令 | 你要做的判断 |
|---|---|---|
| 需求确认（一次问齐） | `doom brief "<问题清单>" --ask --gate spec`；人答复后 `doom decide "<摘要>" --gate spec --quote "<原话>"` | 指标、workload、精度参考与容差（量化任务必须问）、可用 GPU、推送目标、预算。问法参考 [grilling](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/agent-workflow/skills/grilling/SKILL.md)：每个问题都附推荐答案 |
| 读以前的经验 | 建任务时的输出会列出相关经验卡、相似的失败尝试和积压 | 采纳或不采纳都写进第一份 brief；标着“agent 自述”的失败先核实再相信；提示 skill 过期就先 `doom install-skills` |
| 建任务 | `doom new <id> --repo <path>[:dep] --kind kernel\|layer\|pipeline --level <lv> --bench "<cmd>" --correctness "<cmd>"` | 多仓库时，要改的仓库设为 target，只读依赖设为 dep |
| 环境 | `doom preflight` | verdict=block 时先解决阻断项 |
| 冻结 | `doom freeze` | 噪声底太大（> 3%）时先改 bench（更多重复、固定 workload），再冻结 |
| 复用调研 | `doom survey [--query <词>]`（默认检索 ROCm/aiter 的 `aiter/` 和 ROCm/mori，`survey.sources` 可加源），读命中的实现，再 `doom note --kind survey "<直接复用 / 参考改写 / 没有可用实现：原因>"` | 社区已有能直接用或改写的实现时，先评估复用，不要从零写。没有这一步的结论，第一个 `doom ms plan` 会被拒绝；确实不需要时用 `doom survey --skip --why "..."`。换优化目标（例如抽出 kernel 子任务）时重新调研 |
| 选杠杆 | 人工路线：`doom set triage.route=manual --why "<原因>"`，plan 时带 `--category`；自动路线：按 drdoom-triage skill 做 | 从最便宜的杠杆开始：配置 / 环境变量 → 调优表 → launch / 融合 → 通信 overlap → kernel |
| 计划 | `doom ms plan "<标题>" --expect <预测收益> --lanes <lane> --category <cat> --basis "<依据>"` | `--expect` 低于 2× 噪声底时，CLI 会提示 A/B 无法回答问题；这时改为先在更低层级筛选 |
| 派 lane | `doom lane new <name> [--env K=V] --engage '<只在候选臂输出里出现的正则>'`，再派子 agent 按 drdoom-lane skill 工作 | 每条 lane 只做一个方向；证据规则在 lane 建好时就设（`doom lane set <name> --engage ...` 可改），`doom try` 会提示规则是否匹配，没有规则时 `ms prep` 会在跑 A/B 之前拒绝 |
| 官方验收 | `doom ms prep --lane <name>` | 只有 accepted 能 close；stack / noisy / drift / flat 都不行。几何平均通过时也要看输出里的“逐 case”和“逐 case 回退”。只因证据规则写错导致 engage 不通过时，改规则后 `doom ms regate --lane <name>` 从已记录的日志重评，不要重测 |
| 复核 | 派一个只读子 agent 按 drdoom-review skill 复核，结果用 `doom ms review` 记录 | 收益超过预测 2 倍时必须复核；复核只对那一次验收有效，重新 prep 后要再复核；结论是否定的就不能关闭 |
| 关闭 | `doom ms close --what "<做了什么>" --why "<为什么>" --next "<下一步承诺>"` | 下一步承诺是下次 plan 的对照，偏离时会再次问人 |
| 推送 | `doom ms push`（第一次推送需要过 gate push） | 推送前确认远端 URL 和分支 |
| 学习与报告 | 按 drdoom-learn skill；最后 `doom report --done`；`doom evolve distill` 列出的经验逐条处理完 | `ms plan` 输出里“以前失败过的相似尝试”要先读原因：条件没变就换方向，变了就在 `--basis` 里写明变了什么 |

## 两层递归（kernel 子任务）
分诊给出 kernel 类候选时：
1. `doom new <child> --parent <父任务> --kind kernel --level kernel --repo <路径> --bench "<单测 bench，用真实 shape>" --correctness "<正确性命令>"` 建子任务，在子任务里按 kernel 流程推进。
2. 子任务完成后，把它的改动回填到父任务的一条 lane：`doom lane new <lane>`，在 lane worktree 里 `git cherry-pick <子任务>-M<n>`。
3. **按父任务的主验收层级重新验收**。单独测有提速、端到端没有收益的改动，父任务会判 flat 并拒绝。

## 不要做
- 不要在 `doom ms prep` 之外报告“提升了 X%”；`doom try` 的数字只是未配对的自测。
- 不要改 oracle（protect 列表里的文件）、bench 命令或 workload。确实要改时用 `doom set ... --why`；属于测量契约的字段会要求重新 freeze；冻结后改验收规则（阈值、正确性命令、必需的 gate）要等人批准（gate rules）。
- 不要反复 prep 同一个候选碰运气：每个候选最多 2 次完整判定，数据会合并计算。
- 不要把任务数据放在 /tmp。
