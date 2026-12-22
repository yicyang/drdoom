---
name: fuse-producer-with-norm-to-skip-memory-roundtrip
kind: technique
summary: 前一个 kernel 写回 HBM、紧接着的 split 和 L2 norm 又读回时，把它们融合成一次 launch，在寄存器里完成规约，几何平均快约 39%
applies:
  gfx: [gfx942]
  framework: aiter
  category: kernel
  regime: GDN prefill front 一类的短链路（conv → split → q/k L2 norm），中间结果只被下一步使用一次
confidence: medium
confirms: 1
last_seen: 2026-12-22
evidence:
  - gdn8804#38（M1）：官方配对验收 +39.3%，7 个 case 快 31-57%，但大量 1-token 序列的 case 慢 12%
source: gdn8804（验证 aiter PR #8804），2026-12
---
**做法**：conv 的输出不再写回 HBM；q、k 的 L2 norm 用 DPP 规约在寄存器里完成，最后只写一次最终结果。

**为什么有效**：省掉中间张量的一次写和两次读，也省掉两次额外的 launch。

**注意**：
- 融合后每个 workgroup 的固定开销变大，大量极短序列会变慢。要一起处理，见 pack-short-sequences-into-shared-workgroup。
- 验收必须逐 case 看，几何平均会盖住这类回退。
- 中间结果被多处使用、或融合后 VGPR 溢出时不适用。

**怎么验证**：kernel trace 里原来的几个 kernel 名消失、只剩融合后的一个；再做配对 A/B。
