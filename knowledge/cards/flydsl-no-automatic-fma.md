---
name: flydsl-no-automatic-fma
kind: pitfall
summary: FlyDSL 不会把 `acc + a * b` 自动合成 FMA，SLP 会把它向量化成 v_pk_mul_f32 + v_pk_add_f32；VALU 密集的 kernel 显式写 fx.math.fma，并用 doom hw isa 确认 v_pk_fma_f32 出现
applies:
  gfx: [gfx942]
  framework: aiter
  category: kernel
  regime: FlyDSL 写的 VALU 密集 kernel（conv、norm、逐元素激活）
confidence: medium
confirms: 1
last_seen: 2026-12-18
evidence:
  - front8804:M3：conv 4 个 tap 与平方和改 fx.math.fma，VALU 约 -11%，+6.9%（strong）
source: doom 实验 front8804，FlyDSL 0.5.5，MI308X，2026-12
---
**现象**：ISA 直方图里有大量 `v_pk_mul_f32` 和 `v_pk_add_f32`，几乎没有 `v_pk_fma_f32` / `v_fma_f32`。

**原因**：MLIR 里的 mulf + addf 没有 contract 标志，LLVM 不会合并。

**做法**：
- 累加循环第一个 tap 用乘法，其余用 `fx.math.fma(x, w, acc)`。
- 数值上乘积不再单独舍入（更精确），跑完整正确性测试确认容差。
- 同类问题：`1 / sqrt(x)` 会编成精确 sqrt + 除法序列，需要快速版本时直接用 `rocdl.rsq`（v_rsq_f32）。
