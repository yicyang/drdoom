---
name: split-workgroup-when-fixed-cost-dominates
kind: pitfall
summary: 小 batch 的 kernel 只到带宽一半时，不要先假设是并行度不足而把一个工作单元拆给多个 WG；每 WG 的固定串行开销占主导时，拆分只会放大开销
applies:
  gfx: [gfx942]
  framework: aiter
  category: kernel
  regime: 每个 WG 有较重的前置工作（conv、norm、规约、barrier、原子计数），小 batch decode
confidence: low
confirms: 1
last_seen: 2026-12-17
evidence:
  - gdn8792#73：小 batch 只到带宽约一半，受每个 WG 的固定串行开销限制
  - gdn8792#76（lane splitv，自测）：(request, v-head) 拆给 2 / 4 个 WG，所有 shape 慢 15% 到 27% 以上，正确性全过
source: doom 实验 gdn8792（aiter PR #8792 的 fused GDN decode），MI308X，2026-12
---
**现象**：小 batch 只有约 0.5× 的 HBM 带宽，看起来像 WG 太少。

**实际**：拆分后每个 WG 都要重复 q/k 的 conv、L2 norm 和规约，固定开销翻倍，WG 增加带来的并行收益抵不过。

**先做什么**：
- 估算每个 WG 的固定串行部分占比，再决定方向。
- 固定开销大时试反方向：一个 WG 处理共享同一前置工作的多个单元（例如共享 k-head 的几个 v-head），摊薄固定开销。
