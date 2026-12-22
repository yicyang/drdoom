---
name: tune-gemm-tables-by-bucket-not-by-power-of-two
kind: pitfall
summary: prefill 的 M 是任意值，GEMM 调优表只按 2 的幂取键，会让落在键之间的 M 用错配置，最多慢 49%；应按桶选优并在随机 M 上复测
applies:
  gfx: [gfx942]
  framework: aiter
  category: tuning
  regime: M 随请求长度变化的 prefill GEMM，表按 padding 后的 M 查找
confidence: low
confirms: 1
last_seen: 2026-12-22
evidence:
  - q38#87：按 2 的幂取键在非键 M 上最多回退 49%；改为每桶取 3 个 M 点选优后，随机 M 上快 15-47%，480 个点中有 4 个回退超过 5%
source: q38（Qwen3.8 TP2 prefill bf16 GEMM），2026-12
---
**现象**：在 M 等于 2 的幂时测出的最优 kernel，换成实际请求长度后反而明显变慢。

**原因**：tile 划分在非整除的 M 上会多出一整排不满的 tile，最优配置随 M 跳变。

**做法**：
- 每个桶取几个代表点（两端和中间），选整体最好的配置，不只看上边界。
- 桶内没有稳定胜者时，写回默认实现，不要硬选一个。
- 调完用随机 M 复测，统计回退超过阈值的点数，而不是只看平均提升。

**提醒**：kernel 级收益是否传到端到端，另见 kernel-table-gain-below-end-to-end-resolution。

**证据强度**：kernel 级计时，没有配对验收。
