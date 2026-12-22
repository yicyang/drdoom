---
name: kernel-table-gain-below-end-to-end-resolution
kind: dead-end
summary: 单个 kernel 快 15-47% 不代表端到端能测出来：先用“占比 × 提速”估端到端收益，低于噪声的两倍就不要单独立项做 serving 验收
applies:
  gfx: [gfx942]
  framework: sglang
  category: tuning
  regime: serving 级噪声约 1-2%，而被调优的 GEMM 只占一小部分时间
confidence: medium
confirms: 1
last_seen: 2026-12-22
failure: falsified
retest_when:
  - 这些 GEMM 在总时间里的占比明显变大（换模型、换层数或去掉更大的瓶颈之后）
  - 能把端到端噪声压到预期收益的一半以下（固定卡对、更多块）
  - 和其他改动合并后一起验收
evidence:
  - q38#161：bf16 prefill GEMM 分桶调优表，kernel 级快 15-47%；4 块验收 +2.4% 但符号不一致，加到 8 块后为 +0.1%
source: q38（Qwen3.8 TP2 serving），2026-12
---
**经过**：第一次 4 块验收得到 +2.4%（stack），看起来有希望；按规则重新登记、加块之后降到 +0.1%，低于这台机器能分辨的范围。

**教训**：
- 立项前先算：该 kernel 占端到端时间的比例 × (1 − 1/提速)。结果低于噪声的两倍，就留在 kernel 级验收，或攒到下一个改动里一起测。
- 少量块得到的“接近门槛”往往会随样本增加而回落，不要据此排后续计划。
- 不同卡对之间本身就差约 1%，比较必须在同一卡对上交替进行。
