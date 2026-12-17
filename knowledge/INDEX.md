# 经验卡索引

> 由 `doom kb check` 自动生成，不要手改。共 2 张。

## technique（做法）

- [sdma-ar-overlap-chunked-prefill](cards/sdma-ar-overlap-chunked-prefill.md) — TP2 prefill 的 all-reduce 是最大单项且 xGMI 已打满时，把 o_proj/out_proj 分块并用 SDMA 推给对端、逐块 add+norm+MoE 流水，比压缩通信（FP8 QR）收益更大且数值无损（gfx942 · sglang · comm-overlap · TP2 eager EXTEND prefill，batch token 数 ≥ 2048，chunks=4；confidence high，confirms 2）

## pitfall（陷阱）

- [verify-engagement-not-assumption](cards/verify-engagement-not-assumption.md) — 不要凭“这个优化只对 prefill / 大 batch 生效”的推断判断它在某个 workload 上不触发；decode 型 workload 的 prefill 批也会命中，用日志证据说话（gfx942 · sglang · comm-overlap · serving 级、并发 ≥ 16、ISL ≈ 1K 的 decode 型 workload；confidence medium，confirms 1）
