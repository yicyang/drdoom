# front8804 最终报告

> 任务 `front8804` · 状态 `done` · 层级 kernel · 指标 latency_us（越小越好）· 完整版 · 生成于 2026-12-18T03:28:28+00:00
> 所有数字来自 `events.jsonl`；`try` 的自测数字不进报告，只用 `ms prep` 的官方验收。

**目标**：在 /root/workspace/.doomsday/exp/aiter-8804 里继续优化 aiter PR#8804 的 GDN prefill front kernel（gfx942，MI308X），kernel 延迟再降 10%，对标 PR 当前版本 e10ec35，只是实验，不推送

## 1. 最终数字

| 项目 | 数值 | 噪声 | 出处 |
|---|---|---|---|
| 累计收益（直接实测，C 对 F） | +18.2% accepted, strong | ±0.1% | verify v20261218-030147-5446#cum（#131） |
| 累计收益（增量连乘推算，非直接实测） | +18.2% | — | M1×M2×M3 |
| 目标 | +11.1% | — | 直接实测：达到 |

逐 case（累计验收的单元中位数，F 臂 vs C 臂）：

| case/指标 | F | C | 比值（越大越好） | 备注 |
|---|---|---|---|---|
| tp1_1x12000/latency_us | 368.0 µs | 331.3 µs | +11.0% |  |
| tp1_8192+63x128/latency_us | 499.7 µs | 450.1 µs | +11.0% |  |
| tp2_12000+300x1/latency_us | 410.6 µs | 234.4 µs | +75.2% |  |
| tp2_12000+4384/latency_us | 258.4 µs | 234.1 µs | +10.4% |  |
| tp2_12000+64x1/latency_us | 240.2 µs | 199.5 µs | +20.4% |  |
| tp2_1x12000/latency_us | 192.1 µs | 174.5 µs | +10.1% |  |
| tp2_8192+63x128/latency_us | 259.2 µs | 236.5 µs | +9.6% |  |
| tp2_8x1000/latency_us | 135.5 µs | 123.0 µs | +10.1% |  |

## 2. 审计

✅ 通过：无问题（doom audit）

## 3. 全部里程碑

| 里程碑 | 标题 | 类别 | 预测 | 实测增量 | 判定 | 噪声 | 实测累计 | 状态 | 锚定 | 实测/预测 |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 | 短序列打包：8-token chunk 共享 workgroup |  | +7.5% | +7.7% | accepted, strong | ±0.1% | — | closed | local | 1.03×预测 |
| M2 | L2 norm 用硬件 rsqrt 代替 sqrt+除法 |  | +2.7% | +2.7% | accepted, strong | ±0.1% | +10.6% | closed | local | 0.99×预测 |
| M3 | conv 与平方和用 FMA（v_pk_fma_f32），rsqrt 用 v_rsq_f32 |  | +6.5% | +6.9% | accepted, strong | ±0.1% | +18.2% | closed | local | 1.05×预测 |
| M4 | bf16 舍入后用 v_perm_b32 打包 |  | +2.0% | +1.8% | flat, strong | ±0.1% | +20.4% | dropped | — | 0.91×预测 |

锚定等级：`local` = 链头只写进本地提交 trailer；`external` = 已推送到远端或拿到外部回执。

## 4. 死路

| 事件 | lane | 记录 |
|---|---|---|
| #168 | perm | waves_per_eu=4：VGPR 压到 128，但 VALU 增到 1510，慢 7–8% |
| ms | — | M4 bf16 舍入后用 v_perm_b32 打包：dropped（真实但低于门槛：+1.8%（噪声 ±0.10%，6/6 同向）< min_improve 2%；不事后降门槛，perm lane 保留，留待与下一项改动合并验收） |

## 5. 决策（含代决）

| 事件 | gate | 决定 | 用户原话 | 方式 | 记录者 |
|---|---|---|---|---|---|
| #4 | spec | 按推荐；bench 沿用 gdn8804-harness/bench_front.py（PR 的 8 个 shape，冷缓存+GEMM 保持时钟），正确性为 split-qkv op test 全文件；engage 每条 lane 单独指定；不推送 | 按推荐，只是实验，不推送 | 用户决定 | cli |
| #24 | plan | 批准，跑官方验收 | 批准 | 用户决定 | cli |
| #109 | plan | 代决：M3 与 M2 承诺的下一步一致，只是措辞不同（偏离检测误报，已改为词元重叠判断）；批准验收 | — | 按默认值代决 | cli |


## 6. 学习报告索引

| 轮次 | 报告 | 时间 |
|---|---|---|
| R1 | [LEARN-R1.md](LEARN-R1.md) | 2026-12-18T03:27:50+00:00 |

## 7. 验收明细

| verify | 类型 | 臂 | 判定 | r | 噪声 | 阈值 | 同向块 | 单元 ok/void | 逐 case 回退 |
|---|---|---|---|---|---|---|---|---|---|
| v20261218-022319-be5c | inc | P/C | accepted, strong | +7.7% | ±0.1% | 2.0% | 4/4 (k_min 4) | 8/0 | — |
| v20261218-022956-c57d | inc | P/C | accepted, strong | +2.7% | ±0.1% | 2.0% | 6/6 (k_min 5) | 12/0 | — |
| v20261218-022956-c57d#cum | cum | F/C | accepted, strong | +10.6% | ±0.1% | 2.0% | 6/6 (k_min 5) | 12/0 | — |
| v20261218-024622-bbb6 | inc | P/C | accepted, strong | +2.7% | ±0.1% | 2.0% | 12/12 (k_min 9) | 24/0 | — |
| v20261218-024622-bbb6#cum | cum | F/C | accepted, strong | +10.6% | ±0.1% | 2.0% | 6/6 (k_min 5) | 12/0 | — |
| v20261218-030147-5446 | inc | P/C | accepted, strong | +6.9% | ±0.1% | 2.0% | 6/6 (k_min 5) | 12/0 | — |
| v20261218-030147-5446#cum | cum | F/C | accepted, strong | +18.2% | ±0.1% | 2.0% | 6/6 (k_min 5) | 12/0 | — |
| v20261218-031757-d4d9 | inc | P/C | flat, strong | +1.8% | ±0.1% | 2.0% | 6/6 (k_min 5) | 12/0 | — |
| v20261218-031757-d4d9#cum | cum | F/C | accepted, strong | +20.4% | ±0.1% | 2.0% | 6/6 (k_min 5) | 12/0 | — |

## 8. gate 结果

| 事件 | gate | 结果 | 级别 | verify | 详情 |
|---|---|---|---|---|---|
| #36 | correctness | pass | kernel | v20261218-022319-be5c | {'log': '/root/workspace/.doomsday/tasks/front8804/runs/c20261218-022441-f14b/stdout.log'} |
| #37 | parity | n/a | kernel | v20261218-022319-be5c | {'na_ok': True, 'reason': 'kernel level uses correctness'} |
| #38 | engage | pass | kernel | v20261218-022319-be5c | {'cand_hits': [2, 2, 2, 2], 'declared': True, 'ref_hits': [0, 0, 0, 0], 'required': 'observed'} |
| #66 | correctness | pass | kernel | v20261218-022956-c57d | {'log': '/root/workspace/.doomsday/tasks/front8804/runs/c20261218-023340-2163/stdout.log'} |
| #67 | parity | n/a | kernel | v20261218-022956-c57d | {'na_ok': True, 'reason': 'kernel level uses correctness'} |
| #68 | engage | unvalidated | kernel | v20261218-022956-c57d | {'declared': True, 'reason': 'no evidence patterns configured (gates.engage.log_patterns)', 'required': 'observed'} |
| #97 | correctness | pass | kernel | v20261218-024622-bbb6 | {'log': '/root/workspace/.doomsday/tasks/front8804/runs/c20261218-024926-d1d9/stdout.log'} |
| #98 | parity | n/a | kernel | v20261218-024622-bbb6 | {'na_ok': True, 'reason': 'kernel level uses correctness'} |
| #99 | engage | unvalidated | kernel | v20261218-024622-bbb6 | {'declared': True, 'reason': 'no evidence patterns configured (gates.engage.log_patterns)', 'required': 'observed'} |
| #101 | engage | pass | kernel | v20261218-024622-bbb6 | {'cand_hits': [3, 3, 3, 3, 3, 3], 'declared': True, 'patterns': ['ISA kernel=gdn_prefill_front\\S* .*v_div_scale_f32=0 ' |
| #132 | correctness | pass | kernel | v20261218-030147-5446 | {'log': '/root/workspace/.doomsday/tasks/front8804/runs/c20261218-030653-d55d/stdout.log'} |
| #133 | parity | n/a | kernel | v20261218-030147-5446 | {'na_ok': True, 'reason': 'kernel level uses correctness'} |
| #134 | engage | pass | kernel | v20261218-030147-5446 | {'cand_hits': [3, 3, 3, 3, 3, 3], 'declared': True, 'ref_hits': [0, 0, 0, 0, 0, 0], 'required': 'observed'} |
| #163 | correctness | pass | kernel | v20261218-031757-d4d9 | {'log': '/root/workspace/.doomsday/tasks/front8804/runs/c20261218-032028-46b0/stdout.log'} |
| #164 | parity | n/a | kernel | v20261218-031757-d4d9 | {'na_ok': True, 'reason': 'kernel level uses correctness'} |
| #165 | engage | pass | kernel | v20261218-031757-d4d9 | {'cand_hits': [1, 1, 1, 1, 1, 1], 'declared': True, 'ref_hits': [0, 0, 0, 0, 0, 0], 'required': 'observed'} |

## 9. 目标变动与偏离

| 事件 | 类型 | 内容 | 理由 |
|---|---|---|---|
| #5 | set（contract） | commands.bench:  → /root/workspace/.venv_flydsl055/bin/python /root/workspace/.doomsday/exp/gdn8804-harness/bench_front.py {wt:aiter-8804} | spec 答复（经验卡 memset-evictor-downclocks-gfx、bench-quick-must-be-case-subset 已采纳） |
| #6 | set（contract） | commands.bench_quick:  → FRONT_CASES=tp2_8x1000,tp2_12000+64x1,tp2_12000+300x1,tp1_1x12000 /root/workspace/.venv_flydsl055/bin/python /root/workspace/.doomsday/exp/gdn8804-harness/bench_front.py {wt:aiter-8804} | spec 答复（经验卡 memset-evictor-downclocks-gfx、bench-quick-must-be-case-subset 已采纳） |
| #108 | deviation | plan differs from promised next step | — |

## 10. 用户 steer

（没有 steer）

## 11. 图

![性能轨迹](REPORT-trajectory.svg)
