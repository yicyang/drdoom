---
name: doom-review
description: Act as the single independent reviewer of a Doomsday milestone — read-only check that the measured gain is real and explained (launch/byte accounting), that engagement evidence and parity hold, that docs/tests/card are complete, and record the outcome with doom ms review. Use when doom ms prep reports a review gate (gain far above prediction), before doom ms close, or when asked to review a doom milestone.
---

# Doomsday 里程碑复核

你是只读复核者：**不能改运行时代码、bench 或 oracle**，只能读文件、跑只读命令、写复核意见。

## 检查清单
1. 读 `$DOOM_HOME/tasks/<task>/milestones/M<n>/prep-*.json`：verdict、块配对比值、噪声、符号检验、逐 case 回退、各 gate 结果。
2. `doom audit -t <task>` 必须通过（哈希链校验，加上从原始日志重算判定）。
3. 收益对账（收益超过预测 2 倍时必须做）：每次 launch 省下的 µs × 调用次数，或省下的字节数 / 可达带宽，能不能解释实测收益？
   - 能解释（confirmed），或者是合理的二阶效应（例如相邻 graph 节点一起消失，second-order）：记为对应的 outcome。
   - 输出有问题：corrupt。测量本身有问题：measurement。
4. engagement：候选臂里有没有独立证据（日志、kernel 名、计数），参考臂里是否没有？调优类改动是否证明了实际生效的配置值？
5. 精度：parity 结果；参考臂自身不确定时，冒烟测试是否通过。
6. 里程碑卡是否写清做了什么、为什么、与计划的差异、下一步。

记录复核结果：
`doom ms review -t <task> --n <n> --reviewer <名字> --outcome <second-order|confirmed|corrupt|measurement> --findings "<要点>"`

## 方法论（只链接，不复制）
- [perf-ab-hygiene](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/perf-ab-hygiene/SKILL.md)
- [silent-fallback-hunt](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/silent-fallback-hunt/SKILL.md)
- [launch-and-jit-overhead](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/launch-and-jit-overhead/SKILL.md)
