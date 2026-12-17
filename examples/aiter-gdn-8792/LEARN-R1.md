# gdn8792 第 1 轮学习报告

> 由 `doom learn` 生成（第 1 轮）。数字、表格和图由工具从 `events.jsonl` 计算；叙述段落来自 `notes/learn-R1.md`，
> 叙述中的实验结果一律通过占位符 `{{M<n>:<层级>:<case>:<指标>:<统计量>}}` 引用，由工具渲染并带上 verdict。

## 1. 一句话结论

PR 的 fused kernel 已接近这台卡的实际上限；五个方向里只有 decode 关 SLP 有一致但很小的收益（+0.4%（flat）），低于门槛，没有里程碑。

**关键数字**

| 项目 | 数值 | 出处 |
|---|---|---|
| 冻结基线 dec_tp2_b12/latency_us | 29.60 µs | freeze #37 |
| 冻结基线 dec_tp2_b32/latency_us | 54.26 µs | freeze #37 |
| 冻结基线 dec_tp2_b8/latency_us | 21.34 µs | freeze #37 |
| 冻结基线 dec_tp4_b12/latency_us | 16.30 µs | freeze #37 |
| 冻结基线 dec_tp4_b32/latency_us | 32.76 µs | freeze #37 |
| 冻结基线 dec_tp4_b8/latency_us | 15.58 µs | freeze #37 |
| 冻结基线 ver_tp2_b12/latency_us | 61.00 µs | freeze #37 |
| 冻结基线 ver_tp2_b32/latency_us | 131.4 µs | freeze #37 |
| 基线噪声底 | ±0.3% | freeze #37 |
| 本轮关闭的里程碑 | 0 | — |
| 本轮尝试（try，自测数字不进报告） | 15 | 0 次失败 |
| 本轮死路 | 5 | note --kind deadend / ms drop |

## 2. 问题画像：优化前时间花在哪里

> 图缺失：没有带互斥时间分区（partition）的 signals.json

大 batch 的 decode 和 verify 已接近 HBM 拷贝带宽，小 batch 只到一半左右。小 batch 的瓶颈不是并行度，而是每个 workgroup 的固定串行开销：conv、q/k L2 norm、DPP 规约、barrier 和到达计数器。

## 3. 做了什么、为什么有效

M1 给 decode 也关闭 SLP 向量化（verify 在 PR 里已经关闭）。官方验收里配对块全部同向（4/4 块同向（k_min=4）），但幅度低于门槛（+2.0%（判定阈值）），判 flat 并撤回。没有核对 ISA，不对机制下结论。

> 图缺失：还没有关闭的里程碑

![M1 增量验收 A/B 分布](LEARN-R1-ab-M1.svg)

> 图缺失：没有 profile/timeline-R1.json（代表性 step 的分 stream 时间线）

## 4. 试过但没用的（死路）

| 事件 | lane | 记录 |
|---|---|---|
| #74 | policy | state cache policy：load/store/intermediate 各种 nt/默认/sc 组合都不优于 PR 的 nt+nt（load 不用 nt 慢 9%，decode store 不用 nt 慢 3%，verify 中间态 store 用默认策略约 -1%）；确认 PR 作者的选择 |
| #75 | wtk16 | warp_threads_k 8->16（K_ITERS 2，V_ITERS 8）：自测 -5% |
| #76 | splitv | 把一个 (request, v-head) 拆给 2/4 个 WG：所有 shape 都更慢（vs=2 -15~-27%，vs=4 更差），重复的 q/k 工作和每 WG 固定开销占主导；正确性 43/43 通过，假设被证伪 |
| #77 | occupancy | waves_per_eu=4 强制 4 waves/SIMD：溢出，慢 20-35% |
| ms | — | M1 decode 也关闭 SLP 向量化：dropped（） |

- 状态的 cache policy：PR 选的 nt 读加 nt 写在所有组合里最好，确认了作者的选择。
- warp_threads_k 改为 16：每个 lane 的 k 片段变短、规约多一级，整体变慢。
- 把一个 (request, v-head) 拆给多个 workgroup：所有 shape 都变慢；重复的 q/k 工作和固定开销翻倍，证伪了“小 batch 并行度不足”的假设。
- waves_per_eu 强制 4 waves：寄存器溢出，明显变慢。

## 5. 预测 vs 实测

| 里程碑 | 标题 | 类别 | 预测 | 实测增量 | 判定 | 噪声 | 实测累计 | 状态 | 锚定 | 实测/预测 |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 | decode 也关闭 SLP 向量化 | launch | +0.6% | +0.4% | flat | ±0.3% | — | dropped | — | 0.64×预测 |

![预测 vs 实测](LEARN-R1-scatter.svg)

M1 预测 +0.6%（预测），实测 +0.4%（flat），方向对、幅度偏低。

## 6. 可迁移的结论（适用条件：gfx、框架、阶段、并行布局、规模）

- 短 kernel 的 bench 要先按计时循环的方式预热（含 flush），否则 GPU 时钟没爬升，同一份代码会测出两组相差很远的数。
- try 的快速自测必须与冻结基线同方法（只取 case 子集），不能减少每个 case 的采样数。
- 每个 WG 固定开销占主导时，拆分 workgroup 只会放大开销；更值得试的是反方向：一个 WG 处理共享同一 k-head 的几个 v-head，摊薄 q/k 工作并去掉跨 WG 计数器（代价是小 batch 的 WG 更少）。

## 7. 延伸阅读

- aiter PR #8792：https://github.com/ROCm/aiter/pull/8792

---

## 附：数字出处与检查

- 叙述文件：`notes/learn-R1.md`
- 占位符全部解析成功。
- `doom learn --check`：通过。
- 占位符只保证数字有出处，不保证选对了数字（累计/增量、workload）；见下方复核结论。

### 复核 agent 结论

（尚未复核：独立 reviewer agent 核对因果叙述后写入 `notes/learn-R1-review.md`）
