# gdn8804 最终报告

> 任务 `gdn8804` · 状态 `done` · 层级 kernel · 指标 latency_us（越小越好）· 完整版 · 生成于 2026-12-18T02:00:17+00:00
> 所有数字来自 `events.jsonl`；`try` 的自测数字不进报告，只用 `ms prep` 的官方验收。

**目标**：验证 /root/workspace/.doomsday/exp/aiter-8804 里 aiter PR#8804 的 GDN prefill front kernel（gfx942，MI308X）的加速：PR 声称 kernel 延迟降低 36%，对标 HIP conv split + l2norm（PR base 7a4c26b），只是实验，不推送

## 1. 最终数字

| 项目 | 数值 | 噪声 | 出处 |
|---|---|---|---|
| 累计收益（增量连乘推算，非直接实测） | +39.3% | — | M1 |
| 目标 | +56.2% | — | 尚无累计验收 |

## 2. 审计

✅ 通过：无问题（doom audit）

## 3. 全部里程碑

| 里程碑 | 标题 | 类别 | 预测 | 实测增量 | 判定 | 噪声 | 实测累计 | 状态 | 锚定 | 实测/预测 |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 | 采用 PR #8804：GDN prefill front 融合（conv+split+q/k L2 norm 一次 launch） |  | +39.0% | +39.3% | accepted, strong | ±0.4% | — | closed | local | 1.01×预测 |

锚定等级：`local` = 链头只写进本地提交 trailer；`external` = 已推送到远端或拿到外部回执。

## 4. 死路

（没有记录死路：用 `doom note --kind deadend` 记录）

## 5. 决策（含代决）

| 事件 | gate | 决定 | 用户原话 | 方式 | 记录者 |
|---|---|---|---|---|---|
| #4 | spec | 按推荐；bench 为 gdn8804-harness/bench_front.py（PR 的 8 个 shape，冷缓存 + GEMM 预热保持时钟），正确性为 split-qkv op test 全文件；engage 看 profiler 里的 gdn_prefill_front；不推送 | 按推荐，只是实验，不推送 | 用户决定 | cli |
| #22 | plan | 批准，跑官方验收 | 批准 | 用户决定 | cli |
| #37 | regress-M1 | 代决（实验）：接受。12000+300x1 回退已在 PR 中披露（每个 1-token 序列占一个整 WG/head），调用方可按 batch 形状回退到 HIP 路径；其他 7 个 case +31%~+57% | — | 按默认值代决 | cli |


## 6. 学习报告索引

| 轮次 | 报告 | 时间 |
|---|---|---|
| R1 | [LEARN-R1.md](LEARN-R1.md) | 2026-12-18T02:00:09+00:00 |

## 7. 验收明细

| verify | 类型 | 臂 | 判定 | r | 噪声 | 阈值 | 同向块 | 单元 ok/void | 逐 case 回退 |
|---|---|---|---|---|---|---|---|---|---|
| v20261218-015426-bf54 | inc | P/C | accepted, strong | +39.3% | ±0.4% | 2.0% | 4/4 (k_min 4) | 8/0 | tp2_12000+300x1/latency_us |

## 8. gate 结果

| 事件 | gate | 结果 | 级别 | verify | 详情 |
|---|---|---|---|---|---|
| #34 | correctness | pass | kernel | v20261218-015426-bf54 | {'log': '/root/workspace/.doomsday/tasks/gdn8804/runs/c20261218-015544-5a6a/stdout.log'} |
| #35 | parity | n/a | kernel | v20261218-015426-bf54 | {'na_ok': True, 'reason': 'kernel level uses correctness'} |
| #36 | engage | pass | kernel | v20261218-015426-bf54 | {'cand_hits': [8, 8, 8, 8], 'declared': True, 'ref_hits': [0, 0, 0, 0], 'required': 'observed'} |

## 9. 目标变动与偏离

| 事件 | 类型 | 内容 | 理由 |
|---|---|---|---|
| #5 | set（contract） | commands.bench:  → /root/workspace/.venv_flydsl055/bin/python /root/workspace/.doomsday/exp/gdn8804-harness/bench_front.py {wt:aiter-8804} | spec 答复 |
| #6 | set（contract） | commands.bench_quick:  → FRONT_CASES=tp2_1x12000,tp2_8x1000,tp2_12000+300x1,tp1_1x12000 /root/workspace/.venv_flydsl055/bin/python /root/workspace/.doomsday/exp/gdn8804-harness/bench_front.py {wt:aiter-8804} | spec 答复 |
| #8 | set（goalpost） | gates.engage.log_patterns: [] → ['path=gdn_prefill_front'] | spec 答复 |
| #9 | goalpost | gates.engage.log_patterns | spec 答复 |

## 10. 用户 steer

（没有 steer）

## 11. 图

（没有可画的累计数据）
