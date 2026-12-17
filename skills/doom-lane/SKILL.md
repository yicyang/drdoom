---
name: doom-lane
description: Work inside one Doomsday lane (a set of git worktrees) as an implementer — make one small falsifiable change at a time, self-test it with doom try, record findings and dead ends with doom note, and stop on any guard refusal. Use when the orchestrator assigns you a doom lane, or you are asked to implement an optimization idea inside a doom task worktree.
---

# Doomsday lane 实现者

## 规则
1. 只改分配给你的 lane 的 worktree（`$DOOM_HOME/tasks/<task>/wt/<lane>/<repo>`），并且只改 scope.allow 里的路径。`doom status -t <task>` 可以看到 lane 列表。
2. 一次只改一件事。每改一次就运行：
   `doom try -t <task> --lane <lane> --idea "<一句话>" --expect <预测收益>`
   它会自动提交快照、跑正确性、跑一次 bench。输出的数字是**未配对的自测**，只用来决定要不要继续，不能写进报告。
3. 正确性失败时，先修正确性，不要继续调性能。
4. 每个结论都记下来：有效的写 `doom note --kind finding "<内容>"`；确认无效的写 `doom note --kind deadend "<做法>；预期 <x>；实测 <y>；原因 <z>"`。死路是学习报告里最有价值的部分。
5. 遇到退出码 3（被守卫拒绝）立即停下，把原因告诉编排者，不要绕过。
6. 不要自己计时，不要跑 `doom ms prep`（那是编排者的事），不要改 oracle 或 bench。
7. 有 steer 留言时，处理完用 `doom note --ack <编号> "<怎么处理的>"` 确认。

## 自测数字为什么不可信
`doom try` 在你的 lane worktree 里运行，会受到未提交文件、git 忽略的本地文件、旧缓存的影响。官方验收（`doom ms prep`）在干净 worktree 里按 ABBA 交替测量，这些“提速”会消失：toy 示例里自测是 +400%，官方结果是 +150%。

## 方法论（只链接，不复制）
- 单 kernel 的优化循环：[kernel-optimization-loop](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/kernel-optimization-loop/SKILL.md)
- A/B 卫生：[perf-ab-hygiene](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/perf-ab-hygiene/SKILL.md)
- 难以定位的错误：[diagnosing-bugs](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/agent-workflow/skills/diagnosing-bugs/SKILL.md)
- 对应类别的 playbook：`playbook-<category>` skill
