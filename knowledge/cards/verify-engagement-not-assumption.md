---
name: verify-engagement-not-assumption
kind: pitfall
summary: 不要凭“这个优化只对 prefill / 大 batch 生效”的推断判断它在某个 workload 上不触发；decode 型 workload 的 prefill 批也会命中，用日志证据说话
applies:
  gfx: [gfx942]
  framework: sglang
  category: comm-overlap
  regime: serving 级、并发 ≥ 16、ISL ≈ 1K 的 decode 型 workload
confidence: medium
confirms: 1
last_seen: 2026-12-17
evidence:
  - pilot-b#24：主指标噪声超限，判定 noisy，没有结论
  - doom 试点 B（pilot-b）：engage 候选臂每个生命周期都有命中、参考臂为零
source: doom 试点 B，Qwen3.5-35B-A3B-FP8 TP2，MI308X
---
**现象**：原型只对 token 数 ≥ 2048 的 EXTEND batch 生效，我们据此预期它在 1K 输入、256 输出的 decode 型 workload 上是空操作。

**实际**：并发 16 时 prefill 会把十几条 1K 请求拼成一个 EXTEND batch，超过阈值，优化路径在每个生命周期里都被触发；只是它影响的是 TTFT，不是 TPOT。

**教训**：
- “会不会触发”要用工具采集的证据（日志命中、kernel 名、计数）判断，不能靠对 workload 形状的推断。
- 主指标没变化时，先看次要指标（TTFT、吞吐）是否在动，再决定是不是死路。
- 本次主指标的噪声超过上限，判定为 noisy；要得到结论，需要更安静的机器或更多块，而不是重测到碰上好数。
