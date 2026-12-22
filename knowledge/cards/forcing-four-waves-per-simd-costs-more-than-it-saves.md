---
name: forcing-four-waves-per-simd-costs-more-than-it-saves
kind: dead-end
summary: 用 waves_per_eu=4 强行压低 VGPR 来换占用率，在已经接近 VGPR 上限的 kernel 上会变慢：要么溢出，要么多出 VALU 指令
applies:
  gfx: [gfx942]
  framework: any
  category: kernel
  regime: 单线程寄存器用量本来就高（约 130 个以上 VGPR）、VALU 或 workgroup 固定开销占主导的 kernel
confidence: medium
confirms: 2
last_seen: 2026-12-22
failure: falsified
retest_when: [kernel 重写后，自然编译出的 VGPR 已经低于四个 wave 的上限, 编译器（LLVM / FlyDSL）的寄存器分配或溢出策略变化, 换到每个 SIMD 的 VGPR 预算不同的架构]
evidence:
  - gdn8792#77：强制四个 wave 后溢出，慢 20-35%（自测）
  - front8804#168：VGPR 压到 128，但 VALU 指令变多，慢 7-8%（自测）
source: gdn8792 与 front8804（aiter GDN decode / prefill front），2026-12
promoted: playbook-kernel
---
**现象**：看到 VGPR 用量偏高、占用率偏低，就想用 `waves_per_eu` 强制四个 wave。两个不同的 GDN kernel 都变慢。

**原因**：上限只是约束，不会减少真正需要的活跃值。编译器只能把值溢出到 scratch，或者重新计算，两种都比少一个 wave 更贵。

**做法**：
- 先降低真实寄存器压力（缩小 tile、拆开生命周期长的值），让编译器自然落到四个 wave 以内，而不是用属性强制。
- 改动后同时看 `doom hw isa` 的 VGPR、scratch 和 VALU 计数：VGPR 降了但 scratch 或 VALU 上升，就不用再测。

**证据强度**：两个独立任务的自测都变慢，但都没有做配对验收。
