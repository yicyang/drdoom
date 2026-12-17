# {{@title}}

> 由 `doom learn` 生成（第 {{@round}} 轮）。数字、表格和图由工具从 `events.jsonl` 计算；叙述段落来自 `{{@narrative_path}}`，
> 叙述中的实验结果一律通过占位符 `{{M<n>:<层级>:<case>:<指标>:<统计量>}}` 引用，由工具渲染并带上 verdict。

## 1. 一句话结论

{{@narrative:1}}

**关键数字**

{{@key_numbers}}

## 2. 问题画像：优化前时间花在哪里

{{@chart:breakdown}}

{{@narrative:2}}

## 3. 做了什么、为什么有效

{{@narrative:3}}

{{@chart:trajectory}}

{{@chart:ab}}

{{@chart:timeline}}

## 4. 试过但没用的（死路）

{{@deadends}}

{{@narrative:4}}

## 5. 预测 vs 实测

{{@milestones}}

{{@chart:scatter}}

{{@narrative:5}}

## 6. 可迁移的结论（适用条件：gfx、框架、阶段、并行布局、规模）

{{@narrative:6}}

## 7. 延伸阅读

{{@narrative:7}}

---

## 附：数字出处与检查

{{@footer}}
