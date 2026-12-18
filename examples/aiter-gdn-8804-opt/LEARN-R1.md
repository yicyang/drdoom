# front8804 第 1 轮学习报告

> 由 `doom learn` 生成（第 1 轮）。数字、表格和图由工具从 `events.jsonl` 计算；叙述段落来自 `notes/learn-R1.md`，
> 叙述中的实验结果一律通过占位符 `{{M<n>:<层级>:<case>:<指标>:<统计量>}}` 引用，由工具渲染并带上 verdict。

## 1. 一句话结论

在 PR #8804 之上三个里程碑累计 +18.2%（accepted, strong）：短序列打包、rsqrt、FMA；短序列 batch 收益最大。

**关键数字**

| 项目 | 数值 | 出处 |
|---|---|---|
| 冻结基线 tp1_1x12000/latency_us | 368.3 µs | freeze #74 |
| 冻结基线 tp1_8192+63x128/latency_us | 499.9 µs | freeze #74 |
| 冻结基线 tp2_12000+300x1/latency_us | 410.5 µs | freeze #74 |
| 冻结基线 tp2_12000+4384/latency_us | 258.0 µs | freeze #74 |
| 冻结基线 tp2_12000+64x1/latency_us | 240.2 µs | freeze #74 |
| 冻结基线 tp2_1x12000/latency_us | 192.2 µs | freeze #74 |
| 冻结基线 tp2_8192+63x128/latency_us | 259.1 µs | freeze #74 |
| 冻结基线 tp2_8x1000/latency_us | 135.3 µs | freeze #74 |
| 基线噪声底 | ±0.1% | freeze #74 |
| 累计收益（直接实测） | +18.2%（accepted, strong）噪声 ±0.1% | verify v20261218-030147-5446#cum |
| 累计收益（增量连乘推算） | +18.2% | M1×M2×M3 |
| 本轮关闭的里程碑 | 3 | M1, M2, M3 |
| 本轮尝试（try，自测数字不进报告） | 5 | 0 次失败 |
| 本轮死路 | 2 | note --kind deadend / ms drop |

## 2. 问题画像：优化前时间花在哪里

> 图缺失：没有带互斥时间分区（partition）的 signals.json

PR 版本的 kernel 受 VALU 限制。三处浪费：1-token 序列独占一个 256 线程 workgroup，15/16 的 token 组空转；L2 norm 的 `1/sqrt` 编译成精确的 sqrt 加除法序列；conv 的乘加没有合成 FMA，被向量化成单独的打包乘和打包加。

## 3. 做了什么、为什么有效

- M1 短序列打包（+7.7%（accepted, strong））：每个 token 组从 8-token chunk 网格各取一项，短序列共享 workgroup；只在能省至少四分之一 workgroup 时启用，长序列走原来的网格。大量 1-token 序列的 case 收益 +62.0%（逐 case），从比 HIP 旧路径慢变成更快。
- M2 rsqrt（+2.7%（accepted, strong））：去掉每个 token 的除法序列，ISA 指纹里 `v_div_scale_f32` 清零。
- M3 FMA（+6.9%（accepted, strong））：conv 的 4 个 tap 和平方和显式用 FMA，编译成打包 FMA；`v_rsq_f32` 直接用硬件指令。

![性能轨迹（* = 增量连乘推算）](LEARN-R1-trajectory.svg)

![M1 增量验收 A/B 分布](LEARN-R1-ab-M1.svg)

![M2 增量验收 A/B 分布](LEARN-R1-ab-M2.svg)

![M3 增量验收 A/B 分布](LEARN-R1-ab-M3.svg)

![M4 增量验收 A/B 分布](LEARN-R1-ab-M4.svg)

> 图缺失：没有 profile/timeline-R1.json（代表性 step 的分 stream 时间线）

## 4. 试过但没用的（死路）

| 事件 | lane | 记录 |
|---|---|---|
| #168 | perm | waves_per_eu=4：VGPR 压到 128，但 VALU 增到 1510，慢 7–8% |
| ms | — | M4 bf16 舍入后用 v_perm_b32 打包：dropped（真实但低于门槛：+1.8%（噪声 ±0.10%，6/6 同向）< min_improve 2%；不事后降门槛，perm lane 保留，留待与下一项改动合并验收） |

- `waves_per_eu=4` 把 VGPR 压到占用率边界以内，但指令数反而增加，整体变慢。
- `v_perm_b32` 打包（+1.8%（flat, strong））：指令减少、结果一致且远高于噪声，但低于门槛（+2.0%（判定阈值））；撤回，留待和下一项改动合并。

## 5. 预测 vs 实测

| 里程碑 | 标题 | 类别 | 预测 | 实测增量 | 判定 | 噪声 | 实测累计 | 状态 | 锚定 | 实测/预测 |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 | 短序列打包：8-token chunk 共享 workgroup |  | +7.5% | +7.7% | accepted, strong | ±0.1% | — | closed | local | 1.03×预测 |
| M2 | L2 norm 用硬件 rsqrt 代替 sqrt+除法 |  | +2.7% | +2.7% | accepted, strong | ±0.1% | +10.6% | closed | local | 0.99×预测 |
| M3 | conv 与平方和用 FMA（v_pk_fma_f32），rsqrt 用 v_rsq_f32 |  | +6.5% | +6.9% | accepted, strong | ±0.1% | +18.2% | closed | local | 1.05×预测 |
| M4 | bf16 舍入后用 v_perm_b32 打包 |  | +2.0% | +1.8% | flat, strong | ±0.1% | +20.4% | dropped | — | 0.91×预测 |

![预测 vs 实测](LEARN-R1-scatter.svg)

M1 预测 +7.5%（预测），实测 +7.7%（accepted, strong）；M2 预测 +2.7%（预测），实测 +2.7%（accepted, strong）；M3 预测 +6.5%（预测），实测 +6.9%（accepted, strong）。三次都由自测直接给出预测，误差很小，说明 bench 方法稳定。

## 6. 可迁移的结论（适用条件：gfx、框架、阶段、并行布局、规模）

- FlyDSL 不会自动把 `a + b * c` 合成 FMA；VALU 密集的 kernel 要显式写 `fx.math.fma`，并用 ISA 直方图确认。
- 每个 workgroup 的工作量由序列长度决定时，短序列多的 batch 要打包，而不是拆分（与 `split-workgroup-when-fixed-cost-dominates` 方向相反、原因相同：固定开销）。
- kernel 内部的改动用 ISA 指纹做 engagement 证据；指纹要带完整指令直方图，否则新 lane 可能找不到可匹配的指令。
- 指令数下降不一定换来时间下降：VALU 降到一定程度后，kernel 不再完全受 VALU 限制。

## 7. 延伸阅读

- aiter PR #8804：https://github.com/ROCm/aiter/pull/8804

---

## 附：数字出处与检查

- 叙述文件：`notes/learn-R1.md`
- 占位符全部解析成功。
- `doom learn --check`：通过。
- 占位符只保证数字有出处，不保证选对了数字（累计/增量、workload）；见下方复核结论。

### 复核 agent 结论

（尚未复核：独立 reviewer agent 核对因果叙述后写入 `notes/learn-R1-review.md`）
