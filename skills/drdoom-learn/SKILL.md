---
name: drdoom-learn
description: Produce DrDoom stage learning reports (LEARN-R<k>.md) and knowledge cards — write only the narrative sections using typed placeholders for every result number, pass doom learn --check, and distill at most three reusable cards checked by doom kb check. Use when a doom optimization round ends, when switching optimization category, or when the user asks what was learned from a doom task.
---

# DrDoom 学习报告与经验卡

## 学习报告
1. 在 `$DRDOOM_HOME/tasks/<task>/notes/learn-R<k>.md` 写叙述，共 7 节，结构见 `templates/LEARN.md`。
2. **结果数字一律用占位符**，例如 `{{M3:serving:c16:tpot_ms:r_inc}}`，由工具从事件日志渲染，并自动带上 verdict。可以直接写的数字只有标识符和配置常量（模型名、shape、chunk 数），以及后面带 `[来源]` 的外部数字。
3. 字数限制：第 1 节 ≤80 字，第 2–6 节每节 ≤400 字，每条死路 ≤150 字。
4. `doom learn -t <task> --round <k> --check` 通过后，再运行 `doom learn -t <task> --round <k>` 生成报告；表格和 SVG 图由工具生成。
5. 最重要的是第 4 节“死路”和第 5 节“预测 vs 实测”：写清我们对问题的理解错在哪里。

## 经验卡
- 每份学习报告最多沉淀 3 张卡：`doom kb new <name> --kind technique|dead-end|measurement|pitfall`。
- 卡片里只用相对数字（%、×），写明适用条件（gfx、框架、类别、规模）。
- `doom kb check` 检查长度、重复和绝对数字，并重新生成 `knowledge/INDEX.md`。
- 被多个任务验证过的规律，整理成给 claude-skills 的修改建议，由人提交 PR。

## 任务结束时：处理经验
1. `doom evolve distill -t <task>` 列出候选（成功和失败都有）。每条都要处理，否则 `doom report --done` 会拒绝：
   - 有相近的卡：把新证据并入那张卡；没有：`--draft <新卡名>` 起草，补完 TODO，再 `--card <卡名>`；
   - 单个参数点、会过期的快照、笔误：`--reject --why`。不要为了清空列表而写卡；
   - 事后发现当时判断错了：`--wrong --why`，否则它会继续误导后面的任务。
2. 标着“agent 自述”的候选没有配对验收支持，卡的 `confidence` 写 `low`。
3. 给 spec 推荐过的每张卡打分：`doom kb attest <卡> --outcome ... --note "<做了什么、测到什么>" -t <task>`。`confirm` 成立并验证；`refute` 结论不成立；`misleading` 内容没错但把这次任务带偏了；`not-applicable` 不该出现在这里。
4. 卡被标为误导时收窄 `applies` 或改写 summary，不要在正文末尾加警告。
5. `doom kb promote` 看有没有卡攒够 2 次独立验证；有就 `doom kb promote <卡名>` 写进 skill，再 `doom install-skills`。
6. `knowledge/` 和 `skills/` 的改动提交到仓库，否则换一台机器经验就丢了。

## 改进 DrDoom 自己
1. `doom evolve friction` 看反复出现的摩擦。先查日志确认是工具的问题，还是守卫拦得对（拦得对就改做法，不改工具）。
2. 在 `drdoom-self/<主题>` 分支上，先写一个能复现问题的失败测试，再改代码。
3. `doom evolve admit <分支> --why "<摩擦 id 或证据>"`。不要为了通过而改测试、回放样本或阈值。
4. 结论是 `needs_human` 时，把差异和理由交给人，拿到原话再用 `--approve`；不得自己填写批准。留出集未通过时换思路，不要反复试探。

## 方法论（只链接，不复制）
- [retro](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/agent-workflow/skills/retro/SKILL.md)
- [writing-for-agents](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/agent-workflow/skills/writing-for-agents/SKILL.md)
