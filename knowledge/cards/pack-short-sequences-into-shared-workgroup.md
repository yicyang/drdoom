---
name: pack-short-sequences-into-shared-workgroup
kind: technique
summary: varlen kernel 按 (head, 128-token chunk) 分 workgroup 时，1-token 序列让 15/16 的 token 组空转；改为每个 token 组取 8-token chunk 网格的一项，短序列共享 workgroup
applies:
  gfx: [gfx942]
  framework: aiter
  category: kernel
  regime: GDN / conv 类 prefill kernel，batch 里有大量很短的序列（例如 MTP、续写的 1-token 请求）
confidence: medium
confirms: 1
last_seen: 2026-12-18
evidence:
  - front8804:M1：几何平均 +7.7%（strong），12000+300×1 的 case +62%，长序列 case 不变
source: doom 实验 front8804（在 aiter PR #8804 之上继续优化），MI308X，2026-12
---
**做法**：metadata 里通常已经有 8-token 块的网格（`get_chunk_grid(8)`：每块的序列号和块号）。workgroup 的 16 个 token 组各取一项，序列号、起点、长度、槽位都按 lane 读（向量 load，不再是标量 load）；最终 conv state 由“块号为 0”的那组线程写。

**为什么有效**：workgroup 数从“每个序列至少一个”变成“按 token 数计”。

**注意**：
- 长序列不打包（启用条件按 host 侧长度估算），避免向量 load 带来的少量开销。
- 写一个“打包 vs 不打包逐位相等”的测试，覆盖长度 < 3、padding 槽、读写分离槽，并做负对照确认测试能抓到错误。
- 和 `split-workgroup-when-fixed-cost-dominates` 方向相反、原因相同：都是每个 workgroup 的固定开销。
