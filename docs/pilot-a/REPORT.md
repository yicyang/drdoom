# pilot-a 最终报告

> 任务 `pilot-a` · 状态 `done` · 层级 serving · 指标 input_tok_s（越大越好）· 完整版 · 生成于 2026-12-17T10:24:58+00:00
> 所有数字来自 `events.jsonl`；`try` 的自测数字不进报告，只用 `ms prep` 的官方验收。

**目标**：复现 SDMA AR overlap：prefill-only 16x12K 吞吐，chunks=4 对关闭

## 1. 最终数字

| 项目 | 数值 | 噪声 | 出处 |
|---|---|---|---|
| 累计收益（增量连乘推算，非直接实测） | +24.0% | — | M1 |
| 目标 | +10.0% | — | 直接实测— |

## 2. 审计

✅ 通过：无问题（doom audit）

## 3. 全部里程碑

| 里程碑 | 标题 | 类别 | 预测 | 实测增量 | 判定 | 噪声 | 实测累计 | 状态 | 锚定 | 实测/预测 |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 | SDMA AR overlap chunks=4 | comm-overlap | +20.0% | +24.0% | accepted, strong | ±1.2% | — | closed | local | 1.20×预测 |
| M2 | chunks=8 对 chunks=4 | comm-overlap | +5.0% | -11.9% | regressed | ±1.7% | — | dropped | — | **偏差大** -2.38×预测 |

锚定等级：`local` = 链头只写进本地提交 trailer；`external` = 已推送到远端或拿到外部回执。

## 4. 死路

| 事件 | lane | 记录 |
|---|---|---|
| ms | — | M2 chunks=8 对 chunks=4：dropped（） |

## 5. 决策（含代决）

| 事件 | gate | 决定 | 用户原话 | 方式 | 记录者 |
|---|---|---|---|---|---|
| #3 | spec | 按用户在规划阶段的选择执行试点 A | pilot=qwen35_sdma_layer（复现已知答案以校验测量链） | 用户决定 | cli |
| #4 | auto | 授权按默认值代决计划 gate（试点 A 的计划已在 README 预先登记） | — | 按默认值代决；委托至 1797515967.1935246 | cli |


## 6. 学习报告索引

| 轮次 | 报告 | 时间 |
|---|---|---|
| R1 | [LEARN-R1.md](LEARN-R1.md) | 2026-12-17T10:24:51+00:00 |

## 7. 验收明细

| verify | 类型 | 臂 | 判定 | r | 噪声 | 阈值 | 同向块 | 单元 ok/void | 逐 case 回退 |
|---|---|---|---|---|---|---|---|---|---|
| v20261217-081726-fa6e | inc | P/C | accepted, strong | +24.0% | ±1.2% | 2.5% | 4/4 (k_min 4) | 8/0 | — |
| v20261217-085953-2f94 | inc | P/C | regressed | -6.1% | ±0.8% | 2.0% | 0/4 (k_min 4) | 8/0 | prefill16x12k/input_tok_s |
| v20261217-094158-28b8 | inc | P/C | regressed | -11.9% | ±1.7% | 3.4% | 0/4 (k_min 4) | 8/0 | prefill16x12k/input_tok_s |

## 8. gate 结果

| 事件 | gate | 结果 | 级别 | verify | 详情 |
|---|---|---|---|---|---|
| #30 | correctness | unvalidated | serving | v20261217-081726-fa6e | {'reason': 'no correctness command configured'} |
| #31 | parity | n/a | serving | v20261217-081726-fa6e | {'log': '/root/workspace/.doomsday/tasks/pilot-a/runs/p20261217-081727-af0c/stdout.log', 'na_ok': True, 'reason': 'basel |
| #32 | smoke | pass | serving | v20261217-081726-fa6e | {'log': '/root/workspace/.doomsday/tasks/pilot-a/runs/a20261217-082254-06ed/stdout.log', 'rc': 0, 'tail': '{"result": "p |
| #33 | engage | pass | serving | v20261217-081726-fa6e | {'cand_hits': [1, 1, 1, 1], 'declared': True, 'ref_hits': [0, 0, 0, 0], 'required': 'observed'} |
| #51 | correctness | unvalidated | serving | v20261217-085953-2f94 | {'reason': 'no correctness command configured'} |
| #52 | parity | n/a | serving | v20261217-085953-2f94 | {'log': '/root/workspace/.doomsday/tasks/pilot-a/runs/p20261217-085954-627d/stdout.log', 'na_ok': True, 'reason': 'basel |
| #53 | smoke | pass | serving | v20261217-085953-2f94 | {'log': '/root/workspace/.doomsday/tasks/pilot-a/runs/a20261217-090437-685f/stdout.log', 'rc': 0, 'tail': '{"result": "p |
| #54 | engage | fail | serving | v20261217-085953-2f94 | {'cand_hits': [1, 1, 1, 1], 'declared': True, 'reason': 'evidence also present in reference arm; patterns do not discrim |
| #70 | correctness | unvalidated | serving | v20261217-094158-28b8 | {'reason': 'no correctness command configured'} |
| #71 | parity | n/a | serving | v20261217-094158-28b8 | {'log': '/root/workspace/.doomsday/tasks/pilot-a/runs/p20261217-094158-3982/stdout.log', 'na_ok': True, 'reason': 'basel |
| #72 | smoke | pass | serving | v20261217-094158-28b8 | {'log': '/root/workspace/.doomsday/tasks/pilot-a/runs/a20261217-094652-11d4/stdout.log', 'rc': 0, 'tail': '{"result": "p |
| #73 | engage | fail | serving | v20261217-094158-28b8 | {'cand_hits': [1, 1, 1, 1], 'declared': True, 'reason': 'evidence also present in reference arm; patterns do not discrim |

## 9. 目标变动与偏离

| 事件 | 类型 | 内容 | 理由 |
|---|---|---|---|
| #37 | deviation | plan differs from promised next step | — |
| #57 | deviation | plan differs from promised next step | — |

## 10. 用户 steer

（没有 steer）

## 11. 图

（没有可画的累计数据）
