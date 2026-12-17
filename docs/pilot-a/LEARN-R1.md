# pilot-a 第 1 轮学习报告

> 由 `doom learn` 生成（第 1 轮）。数字、表格和图由工具从 `events.jsonl` 计算；叙述段落来自 `notes/learn-R1.md`，
> 叙述中的实验结果一律通过占位符 `{{M<n>:<层级>:<case>:<指标>:<统计量>}}` 引用，由工具渲染并带上 verdict。

## 1. 一句话结论

SDMA 分块 AR overlap 在 doom 的测量链下复现：chunks=4 对关闭 +24.0%（accepted, strong），达到预先登记的“已复现”阈值。

**关键数字**

| 项目 | 数值 | 出处 |
|---|---|---|
| 冻结基线 prefill16x12k/input_tok_s | 37845 s | freeze #11 |
| 基线噪声底 | ±0.7% | freeze #11 |
| 累计收益（增量连乘推算） | +24.0% | M1 |
| 本轮关闭的里程碑 | 1 | M1 |
| 本轮尝试（try，自测数字不进报告） | 0 | 0 次失败 |
| 本轮死路 | 1 | note --kind deadend / ms drop |

## 2. 问题画像：优化前时间花在哪里

> 图缺失：没有带互斥时间分区（partition）的 signals.json

TP2 的 12K prefill 中 all-reduce 占 GPU 时间 27.8% [qwen35_35b_tp2_ar_overlap/summary.md]，xGMI 已打满，带宽层面没有余量，只能靠和计算重叠把通信藏起来。

## 3. 做了什么、为什么有效

只用 env 杠杆切换两臂：o_proj / out_proj 按行分块，每块算完就用 SDMA 推给对端，对端到达一块就做 add+RMSNorm 并启动这块的 MoE。通信由拷贝引擎完成，不占 CU，所以能和 gemm / MoE 真正重叠。

![性能轨迹（* = 增量连乘推算）](LEARN-R1-trajectory.svg)

![M1 增量验收 A/B 分布](LEARN-R1-ab-M1.svg)

![M2 增量验收 A/B 分布](LEARN-R1-ab-M2.svg)

> 图缺失：没有 profile/timeline-R1.json（代表性 step 的分 stream 时间线）

## 4. 试过但没用的（死路）

| 事件 | lane | 记录 |
|---|---|---|
| ms | — | M2 chunks=8 对 chunks=4：dropped（） |

块数不是越多越好：chunks=2 重叠不够，chunks=8 的每块固定开销（信号、等待、启动）超过了多重叠出来的部分。两者都被 doom 判为 regressed。

## 5. 预测 vs 实测

| 里程碑 | 标题 | 类别 | 预测 | 实测增量 | 判定 | 噪声 | 实测累计 | 状态 | 锚定 | 实测/预测 |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 | SDMA AR overlap chunks=4 | comm-overlap | +20.0% | +24.0% | accepted, strong | ±1.2% | — | closed | local | 1.20×预测 |
| M2 | chunks=8 对 chunks=4 | comm-overlap | +5.0% | -11.9% | regressed | ±1.7% | — | dropped | — | **偏差大** -2.38×预测 |

![预测 vs 实测](LEARN-R1-scatter.svg)

预测按历史数据给出，实测略高于预测，偏差不大，没有触发复核。排序检验的两个差值都超过判定阈值，结论可判定（各块方向一致）。

## 6. 可迁移的结论（适用条件：gfx、框架、阶段、并行布局、规模）

适用条件：gfx942、TP2、eager EXTEND、单批 token 数较大（prefill 为主）。块数存在最优点，需要在目标形状上扫描；decode 小批量下收益未验证。参考臂自身在批量 greedy 下不确定，逐字节 parity 不可用，必须用精度冒烟兜底。

## 7. 延伸阅读

playbook-comm-overlap；经验卡 sdma-ar-overlap-chunked-prefill；claude-skills fused-kernel-stage-overlap。

---

## 附：数字出处与检查

- 叙述文件：`notes/learn-R1.md`
- 占位符全部解析成功。
- `doom learn --check`：通过。
- 占位符只保证数字有出处，不保证选对了数字（累计/增量、workload）；见下方复核结论。

### 复核 agent 结论

（尚未复核：独立 reviewer agent 核对因果叙述后写入 `notes/learn-R1-review.md`）
