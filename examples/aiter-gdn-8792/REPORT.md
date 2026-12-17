# gdn8792 最终报告

> 任务 `gdn8792` · 状态 `done` · 层级 kernel · 指标 latency_us（越小越好）· 完整版 · 生成于 2026-12-17T14:02:00+00:00
> 所有数字来自 `events.jsonl`；`try` 的自测数字不进报告，只用 `ms prep` 的官方验收。

**目标**：进一步优化 /root/workspace/.doomsday/exp/aiter-8792 里 aiter PR#8792 的 fused GDN decode / MTP verify kernel（gfx942，MI308X），kernel 延迟再降 5%，对标 PR 当前版本 f8ed2d4，不推送

## 1. 最终数字

| 项目 | 数值 | 噪声 | 出处 |
|---|---|---|---|
| 目标 | +5.3% | — | 尚无累计验收 |

## 2. 审计

✅ 通过：无问题（doom audit）

## 3. 全部里程碑

| 里程碑 | 标题 | 类别 | 预测 | 实测增量 | 判定 | 噪声 | 实测累计 | 状态 | 锚定 | 实测/预测 |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 | decode 也关闭 SLP 向量化 | launch | +0.6% | +0.4% | flat | ±0.3% | — | dropped | — | 0.64×预测 |

锚定等级：`local` = 链头只写进本地提交 trailer；`external` = 已推送到远端或拿到外部回执。

## 4. 死路

| 事件 | lane | 记录 |
|---|---|---|
| #74 | policy | state cache policy：load/store/intermediate 各种 nt/默认/sc 组合都不优于 PR 的 nt+nt（load 不用 nt 慢 9%，decode store 不用 nt 慢 3%，verify 中间态 store 用默认策略约 -1%）；确认 PR 作者的选择 |
| #75 | wtk16 | warp_threads_k 8->16（K_ITERS 2，V_ITERS 8）：自测 -5% |
| #76 | splitv | 把一个 (request, v-head) 拆给 2/4 个 WG：所有 shape 都更慢（vs=2 -15~-27%，vs=4 更差），重复的 q/k 工作和每 WG 固定开销占主导；正确性 43/43 通过，假设被证伪 |
| #77 | occupancy | waves_per_eu=4 强制 4 waves/SIMD：溢出，慢 20-35% |
| ms | — | M1 decode 也关闭 SLP 向量化：dropped |

## 5. 决策（含代决）

| 事件 | gate | 决定 | 用户原话 | 方式 | 记录者 |
|---|---|---|---|---|---|
| #4 | spec | 按推荐；bench 用 gdn-harness/bench_gdn.py（PR 的 12 个 Qwen3.8 shape，冷缓存），正确性用 PR 自带的 gdn_fused pytest；不推送 | 按推荐，不推送 | 用户决定 | cli |
| #55 | plan | 批准，作为实验跑一次官方验收 | 批准 | 用户决定 | cli |


## 6. 学习报告索引

| 轮次 | 报告 | 时间 |
|---|---|---|
| R1 | [LEARN-R1.md](LEARN-R1.md) | 2026-12-17T13:58:28+00:00 |

## 7. 验收明细

| verify | 类型 | 臂 | 判定 | r | 噪声 | 阈值 | 同向块 | 单元 ok/void | 逐 case 回退 |
|---|---|---|---|---|---|---|---|---|---|
| v20261217-134848-5203 | inc | P/C | flat | +0.4% | ±0.3% | 2.0% | 4/4 (k_min 4) | 8/1 | — |

## 8. gate 结果

| 事件 | gate | 结果 | 级别 | verify | 详情 |
|---|---|---|---|---|---|
| #70 | correctness | pass | kernel | v20261217-134848-5203 | {'log': '/root/workspace/.doomsday/tasks/gdn8792/runs/c20261217-135008-c429/stdout.log'} |
| #71 | parity | n/a | kernel | v20261217-134848-5203 | {'na_ok': True, 'reason': 'kernel level uses correctness'} |
| #72 | engage | unvalidated | kernel | v20261217-134848-5203 | {'declared': True, 'reason': 'no evidence patterns configured (gates.engage.log_patterns)', 'required': 'observed'} |

## 9. 目标变动与偏离

| 事件 | 类型 | 内容 | 理由 |
|---|---|---|---|
| #5 | set（contract） | commands.bench:  → /root/workspace/.venv_flydsl055/bin/python /root/workspace/.doomsday/exp/gdn-harness/bench_gdn.py {wt:aiter-8792} | spec 答复：PR 的 12 个 shape 冷缓存 bench + PR 自带 gdn_fused pytest |
| #6 | set（contract） | commands.bench_quick:  → GDN_N=30 /root/workspace/.venv_flydsl055/bin/python /root/workspace/.doomsday/exp/gdn-harness/bench_gdn.py {wt:aiter-8792} | spec 答复：PR 的 12 个 shape 冷缓存 bench + PR 自带 gdn_fused pytest |
| #32 | set（contract） | commands.bench_quick: GDN_N=30 /root/workspace/.venv_flydsl055/bin/python /root/workspace/.doomsday/exp/gdn-harness/bench_gdn.py {wt:aiter-8792} → GDN_CASES=dec_tp2_b8,dec_tp4_b12,dec_tp2_b32,ver_tp2_b12,ver_tp2_b32,ver_tp4_b8 /root/workspace/.venv_flydsl055/bin/python /root/workspace/.doomsday/exp/gdn-harness/bench_gdn.py {wt:aiter-8792} | bench 加 clock-ramp warm-up（N=30 时出现 DVFS 双峰）；quick 改为同方法 case 子集 |

## 10. 用户 steer

（没有 steer）

## 11. 图

（没有可画的累计数据）
