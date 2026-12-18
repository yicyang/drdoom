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

## 方法论（只链接，不复制）
- [retro](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/agent-workflow/skills/retro/SKILL.md)
- [writing-for-agents](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/agent-workflow/skills/writing-for-agents/SKILL.md)
