# DrDoom 的自进化（RSI）

目标：每次任务之后，agent 都能带着新学到的经验开始下一个任务。

**现状**：闭环已接上，并在 9 个历史任务上转过一圈（处理了 34 条经验中的 33 条，新增 8 张卡，3 张写进 skill）。数据还不足以证明它确实变强了。

## 1. 流程

```mermaid
flowchart TB
  subgraph START["任务开始"]
    A["列出适用的经验卡、相似的失败、<br/>积压的经验、过期的 skill"]
  end
  subgraph RUN["任务进行中"]
    B["ms plan：同类预测过去准不准<br/>哪些相似尝试已经失败过"]
    C["被拒绝、报错、强行通过<br/>自动记为摩擦"]
  end
  subgraph END["任务收尾"]
    D["distill 列出候选<br/>成功 · 死路 · 结论 · 预测偏差"]
    E{{"逐条 resolve<br/>没处理完不能 report --done"}}
    F["评价用过的卡<br/>confirm / refute / misleading"]
  end
  A --> B --> D --> E
  C --> D
  E -->|"写成卡"| K[("knowledge/cards")]
  F --> K
  K -->|"2 个任务验证、无反例"| S["kb promote → skill"]
  K --> A
  S --> A
```

原理：

- **从证据里学，不从自述里学。** 只有 agent 自述、没有配对验收支持的经验，卡的可信度只能是 `low`，直到别的任务验证。
- **不能自己给自己打分。** 同一个任务不能验证自己写的卡，也不能重复验证同一张卡。
- **反例优先。** 卡被反驳或标为误导后，会自动从 skill 移出。
- **历史只读。** 学习只读账本，不改写以前的判定。

## 2. 任务结束后要做的

```bash
doom evolve distill -t <task>                       # 列出候选
doom evolve resolve <task>#<seq> --draft <新卡名>    # 起草一张卡，事实已填好，判断留 TODO
doom evolve resolve <task>#<seq> --card <卡名>       # 已有对应的卡
doom evolve resolve <task>#<seq> --reject --why "…"  # 不值得留；失败记录仍会被召回
doom evolve resolve <task>#<seq> --wrong --why "…"   # 当时判断错了；不再召回
doom kb attest <卡名> --outcome confirm|refute|misleading|not-applicable --note "…" -t <task>
doom kb promote [<卡名>]                            # 列出够格的卡 / 写进 skill，再 doom install-skills
doom evolve status                                  # 跨任务指标
```

确实要推迟时用 `doom report --done --defer-lessons "<原因>"`，积压会显示在下一个任务的开头。

## 3. 修改 DrDoom 自己

```mermaid
flowchart LR
  A["friction<br/>多个任务反复出现的摩擦"] --> B["在分支上修改"]
  B --> C{"改到判定、账本、<br/>回放集、守卫测试？"}
  C -->|"是"| H{{"必须有人的原话批准"}}
  C -->|"否"| D
  H --> D["回放历史判定<br/>结论必须一致<br/>误接受率不升、检出率不降"]
  D --> E["候选自己的测试<br/>+ 当前版本的守卫测试"]
  E --> F["给出结论和回退点<br/>由人合入"]
```

```bash
doom evolve friction
doom evolve admit <分支> --why "<摩擦 id 或证据>"
doom evolve admit <分支> --why "…" --approve "<人的原话>"   # 只在改到受保护文件时需要
doom evolve freeze-replay <task>                          # 把任务加入回放集
```

- 裁判是**当前版本**，不是候选自己：改测试换不来通过。
- 每三个样本留出一个，留出样本只报通过或不通过。同一个提交被拒后不能原样重试。
- 不超过 3 个测试失败时单独重跑两次，都通过才按偶发处理，并在结论里列出。
- 回放样本只含数字和判定，不含路径、命令和日志。

## 4. 实测（2026-12-22，9 个历史任务）

| 项目 | 结果 |
|---|---|
| 回放 | 8 个任务、20 个历史判定，全部逐位复现 |
| 误接受率（无真实收益时） | 开发样本 0–1.5% |
| 检出率 | front8804 100%、pilot-a 92%（真实收益 +4%）；pilot-b 16%（+4%）、q38guard 2%（+2%）：后两次测量噪声太大 |
| 预测校准 | **还不可信**，样本不足，只作参考 |
| 自测与官方的偏差 | 7 次里中位约 0.1%，最大约 8%（`bench_quick`） |

## 5. 局限

- 先验没有接入分诊排序：每类方向的样本还太少。
- 回放只覆盖判定和工作量 gate；报告由单元测试覆盖。
- 留出集靠流程约束：样本文件就在仓库里，agent 仍然可以打开看。
- 没有让未见过答案的 agent 只凭经验卡复现，因为每次都要占用 GPU。

机制来源见 [PRIOR-ART.md](PRIOR-ART.md) 第 5 节。
