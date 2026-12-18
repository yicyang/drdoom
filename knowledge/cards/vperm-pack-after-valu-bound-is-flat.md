---
name: vperm-pack-after-valu-bound-is-flat
kind: dead-end
summary: kernel 不再完全受 VALU 限制后，再减少打包指令（v_perm_b32 合并 bf16 舍入打包）只换来低于门槛的收益；先换瓶颈分析（访存 / 延迟）再继续抠指令
applies:
  gfx: [gfx942]
  framework: flydsl
  category: kernel
  regime: 短 kernel 在连续几轮减少 VALU 指令之后，耗时不再随指令数按比例下降
confidence: low
confirms: 1
last_seen: 2026-12-18
failure: falsified
retest_when:
  - FlyDSL 或编译器版本变化（打包指令的生成方式改变）
  - kernel 重新变成 VALU 受限（例如每线程负责的 token 数或分块方式变了）
  - 换到 gfx950 等打包 / 转换指令吞吐不同的架构
evidence:
  - front8804:M4（已撤回）
source: front8804（在 aiter PR #8804 之上继续优化 GDN prefill front），2026-12
---
**症状**：前三个里程碑都在减少 VALU 指令，每一轮的耗时降幅都和指令降幅相当；第四轮用 `v_perm_b32` 合并 bf16 舍入后的打包，VALU 指令又少了约 5%，VGPR 也减少，但官方验收只有约 +1.8%（6/6 同向，真实但低于 2% 门槛）。

**原因**：此时 kernel 已不再完全受 VALU 限制，剩下的时间主要在访存和延迟上（例如每 8 个 token 要多读 3 行 halo），继续削减指令的边际收益迅速变小。

**做法**：
- 指令数下降但耗时不按比例下降时，停下来重新分析瓶颈，改看访存量、halo 重读和延迟隐藏。
- 想保留这类小收益时，撤回计划后和下一个改动合并验收，或在计划阶段事先下调门槛并记录原因。

**怎么验证**：`doom hw isa` 对比 VALU 指令直方图与配对 A/B 的收益比例；两者不再同比下降即说明瓶颈已转移。
