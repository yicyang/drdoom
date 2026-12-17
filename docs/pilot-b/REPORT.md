# pilot-b 最终报告

> 任务 `pilot-b` · 状态 `done` · 层级 serving · 指标 median_tpot_ms（越小越好）· 完整版 · 生成于 2026-12-17T12:16:18+00:00
> 所有数字来自 `events.jsonl`；`try` 的自测数字不进报告，只用 `ms prep` 的官方验收。

**目标**：Qwen3.5-35B TP2 decode：验证 doom 管理的 serving 生命周期与 serving 级 gate

## 1. 最终数字

| 项目 | 数值 | 噪声 | 出处 |
|---|---|---|---|
| 目标 | +5.0% | — | 直接实测— |

## 2. 审计

✅ 通过：无问题（doom audit）

## 3. 全部里程碑

| 里程碑 | 标题 | 类别 | 预测 | 实测增量 | 判定 | 噪声 | 实测累计 | 状态 | 锚定 | 实测/预测 |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 | decode 上开启 SDMA AR overlap | comm-overlap | +5.0% | — | — | — | — | dropped | — | — |
| M2 | decode 上开启 SDMA AR overlap（重跑） | comm-overlap | +5.0% | +1.3% | ⚠️ noisy | ±3.9% | — | dropped | — | **偏差大** 0.27×预测 |

锚定等级：`local` = 链头只写进本地提交 trailer；`external` = 已推送到远端或拿到外部回执。

## 4. 死路

| 事件 | lane | 记录 |
|---|---|---|
| #17 | — | SDMA AR overlap 在 decode workload 上不触发（原型只对 EXTEND>=2048 生效），engage=fail、收益 flat |
| #22 | — | SDMA AR overlap 在 decode workload 上不触发（原型只对 EXTEND>=2048 生效），engage=fail、收益 flat |
| #39 | — | （重跑后）SDMA AR overlap 在 decode workload 上不触发（原型只对 EXTEND>=2048 生效），engage=fail、收益 flat |
| ms | — | M1 decode 上开启 SDMA AR overlap：dropped（） |
| ms | — | M2 decode 上开启 SDMA AR overlap（重跑）：dropped（） |

## 5. 决策（含代决）

| 事件 | gate | 决定 | 用户原话 | 方式 | 记录者 |
|---|---|---|---|---|---|
| #3 | spec | 按规划执行试点 B（验证 serving 级适配器与 gate） | 按推荐（规划阶段已确认 MVP-2 试点 B） | 用户决定 | cli |
| #4 | auto | 授权按默认值代决计划 gate | — | 按默认值代决；委托至 2026-12-17T17:11+00:00 | cli |


## 6. 学习报告索引

（还没有学习报告）

## 7. 验收明细

| verify | 类型 | 臂 | 判定 | r | 噪声 | 阈值 | 同向块 | 单元 ok/void | 逐 case 回退 |
|---|---|---|---|---|---|---|---|---|---|
| v20261217-113519-58ee | inc | P/C | ⚠️ noisy | +1.3% | ±3.9% | 7.7% | 2/4 (k_min 4) | 8/0 | — |

## 8. gate 结果

| 事件 | gate | 结果 | 级别 | verify | 详情 |
|---|---|---|---|---|---|
| #35 | correctness | unvalidated | serving | v20261217-113519-58ee | {'reason': 'no correctness command configured'} |
| #36 | parity | n/a | serving | v20261217-113519-58ee | {'cand_deterministic': False, 'first_divergence': {'cand': '#', 'prompt': 1, 'ref': 'n', 'token': 17}, 'hashes': {'cand_ |
| #37 | smoke | pass | serving | v20261217-113519-58ee | {'categories': {'chinese': {'failures': [], 'n': 6, 'passed': 6, 'result': 'pass'}, 'code': {'failures': [], 'n': 6, 'pa |
| #38 | engage | pass | serving | v20261217-113519-58ee | {'cand_hits': [2, 2, 2, 2], 'declared': False, 'ref_hits': [0, 0, 0, 0], 'required': 'observed'} |

## 9. 目标变动与偏离

（没有目标变动或偏离）

## 10. 用户 steer

（没有 steer）

## 11. 图

（没有可画的累计数据）
