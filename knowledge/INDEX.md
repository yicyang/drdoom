# 经验卡索引

> 由 `doom kb check` 自动生成，不要手改。共 1 张。

## technique（做法）

- [sdma-ar-overlap-chunked-prefill](cards/sdma-ar-overlap-chunked-prefill.md) — TP2 prefill 的 all-reduce 是最大单项且 xGMI 已打满时，把 o_proj/out_proj 分块并用 SDMA 推给对端、逐块 add+norm+MoE 流水，比压缩通信（FP8 QR）收益更大且数值无损（gfx942 · sglang · comm-overlap · TP2 eager EXTEND prefill，batch token 数 ≥ 2048，chunks=4；confidence medium，confirms 1）
