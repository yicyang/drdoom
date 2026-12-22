---
name: splitting-moe-to-hide-comm-rereads-weights
kind: dead-end
summary: 为了掩盖 reduce-scatter 把整段 MoE 拆成两半，每半都要重读全部专家权重，重读开销抵消了藏起来的传输时间，没有净收益
applies:
  gfx: [gfx942]
  framework: sglang
  category: comm-overlap
  regime: TP2、每层激活大部分专家的 prefill；拆分维度是 token 或目的块，而不是专家
confidence: low
confirms: 1
last_seen: 2026-12-22
failure: falsified
retest_when:
  - 权重重读可以避免（按专家拆分，或权重能留在缓存里）
  - batch 大到计算远多于权重读取
  - 互联变慢，待掩盖的传输时间明显变长
evidence:
  - q38#157：同一卡对上 开 / 关 / 开 三次结果没有可分辨的差别（非正式验收）
source: q38（Qwen3.8 TP2 serving），2026-12
---
**想法**：先算要发给对端的那一半并推送，再算本端的一半，用后者掩盖传输。

**为什么没用**：
- MoE 的主要成本之一是读专家权重。拆成两半，权重读两遍，还多出一份 launch 固定开销。
- SDMA 传输和计算同时进行时会争 HBM 带宽，计算本身变慢。

**做法**：拆分前先问“每一份是否都要重新读同一批大数据”。all-reduce 前的 o_proj 可以分块（见 sdma-ar-overlap-chunked-prefill），因为按行切分的成本小；读权重占主导的阶段不行。
