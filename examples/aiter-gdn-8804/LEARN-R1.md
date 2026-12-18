# gdn8804 第 1 轮学习报告

> 由 `doom learn` 生成（第 1 轮）。数字、表格和图由工具从 `events.jsonl` 计算；叙述段落来自 `notes/learn-R1.md`，
> 叙述中的实验结果一律通过占位符 `{{M<n>:<层级>:<case>:<指标>:<统计量>}}` 引用，由工具渲染并带上 verdict。

## 1. 一句话结论

PR #8804 的 prefill front 融合经 doom 配对验收确认有效（+39.3%（accepted, strong）），只有大量 1-token 序列的 batch 变慢（-12.1%（逐 case 回退））。

**关键数字**

| 项目 | 数值 | 出处 |
|---|---|---|
| 冻结基线 tp1_1x12000/latency_us | 559.6 µs | freeze #15 |
| 冻结基线 tp1_8192+63x128/latency_us | 754.5 µs | freeze #15 |
| 冻结基线 tp2_12000+300x1/latency_us | 352.5 µs | freeze #15 |
| 冻结基线 tp2_12000+4384/latency_us | 402.0 µs | freeze #15 |
| 冻结基线 tp2_12000+64x1/latency_us | 310.7 µs | freeze #15 |
| 冻结基线 tp2_1x12000/latency_us | 304.7 µs | freeze #15 |
| 冻结基线 tp2_8192+63x128/latency_us | 397.8 µs | freeze #15 |
| 冻结基线 tp2_8x1000/latency_us | 191.3 µs | freeze #15 |
| 基线噪声底 | ±0.1% | freeze #15 |
| 累计收益（增量连乘推算） | +39.3% | M1 |
| 本轮关闭的里程碑 | 1 | M1 |
| 本轮尝试（try，自测数字不进报告） | 1 | 0 次失败 |
| 本轮死路 | 0 | note --kind deadend / ms drop |

## 2. 问题画像：优化前时间花在哪里

> 图缺失：没有带互斥时间分区（partition）的 signals.json

旧路径是三次 launch：HIP conv split 把 conv 输出写回 HBM，两次 l2norm 再把 q、k 读回来。融合后 conv 输出留在寄存器里，L2 norm 用 DPP 行规约完成。新 kernel 主要受 VALU 限制，所以对 GPU 频率很敏感。

## 3. 做了什么、为什么有效

M1 直接采用 PR head。单序列和长序列为主的 case 收益最大（如 +55.7%（逐 case）、+53.0%（逐 case）），来自省掉的那次 HBM 往返。大量 1-token 序列时，每个序列每个 head 都要占一个 workgroup，固定开销压过了省下的访存。

![性能轨迹（* = 增量连乘推算）](LEARN-R1-trajectory.svg)

![M1 增量验收 A/B 分布](LEARN-R1-ab-M1.svg)

> 图缺失：没有 profile/timeline-R1.json（代表性 step 的分 stream 时间线）

## 4. 试过但没用的（死路）

（没有记录死路：用 `doom note --kind deadend` 记录）

- 先按 PR 的复现方法（每次调用前写 512 MB 清缓存）测：同一份代码同一个地址，时间在两档之间随机跳。追查后发现不是地址布局，而是 GPU 的电源管理看到以访存为主的负载就把频率降到约 1.1 GHz。改为清缓存后先跑一个 GEMM（模型里 in_proj 就在它前面），频率稳定在约 1.7 GHz，测量变成单峰。

## 5. 预测 vs 实测

| 里程碑 | 标题 | 类别 | 预测 | 实测增量 | 判定 | 噪声 | 实测累计 | 状态 | 锚定 | 实测/预测 |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 | 采用 PR #8804：GDN prefill front 融合（conv+split+q/k L2 norm 一次 launch） |  | +39.0% | +39.3% | accepted, strong | ±0.4% | — | closed | local | 1.01×预测 |

![预测 vs 实测](LEARN-R1-scatter.svg)

预测按 PR 表格取 +39.0%（预测），实测 +39.3%（accepted, strong），基本吻合。逐 case 看，PR 写的“慢 7%” [PR #8804] 在这里更大，因为旧路径在高频下也更快。

## 6. 可迁移的结论（适用条件：gfx、框架、阶段、并行布局、规模）

- 冷缓存 bench 不要只用 memset 清缓存：它会让 MI308X 降频，受 VALU 限制的 kernel 会随机落进慢档。清缓存后跑一个计算密集的算子，并用 spin kernel 的耗时反推频率、写进输出。
- 看到“和地址有关的两档时间”时，先排除时钟状态，再查地址映射。PR 里 TP4 被排除的理由（时间取决于地址布局）值得用这个方法重测。
- 几何平均通过时也要看逐 case 回退；doom 会单独挂 gate 让人决定。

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
