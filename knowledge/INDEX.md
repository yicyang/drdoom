# 经验卡索引

> 由 `doom kb check` 自动生成，不要手改。共 5 张。

## technique（做法）

- [sdma-ar-overlap-chunked-prefill](cards/sdma-ar-overlap-chunked-prefill.md) — TP2 prefill 的 all-reduce 是最大单项且 xGMI 已打满时，把 o_proj/out_proj 分块并用 SDMA 推给对端、逐块 add+norm+MoE 流水，比压缩通信（FP8 QR）收益更大且数值无损（gfx942 · sglang · comm-overlap · TP2 eager EXTEND prefill，batch token 数 ≥ 2048，chunks=4；confidence high，confirms 2）

## pitfall（陷阱）

- [bench-quick-must-be-case-subset](cards/bench-quick-must-be-case-subset.md) — try --quick 的自测比值是拿 bench_quick 对冻结基线算的；bench_quick 只能取 case 子集，采样数、预热、清缓存必须和 bench 一样，否则自测会给出虚假的大收益（gfx942 · any · measurement · 几十 µs 量级的短 kernel，任何 doom kernel / layer 任务；confidence high，confirms 1）
- [memset-evictor-downclocks-gfx](cards/memset-evictor-downclocks-gfx.md) — 冷缓存 bench 只用大块 memset 清缓存时，MI308X 会按“访存为主”降 GFX 频率，VALU 密集的 kernel 随机慢约 1.5×；清缓存后跑一个 GEMM 再计时（gfx942 · aiter · measurement · kernel 级冷缓存 bench（每次调用前写数百 MB），被测 kernel 受 VALU 限制；confidence high，confirms 2）
- [split-workgroup-when-fixed-cost-dominates](cards/split-workgroup-when-fixed-cost-dominates.md) — 小 batch 的 kernel 只到带宽一半时，不要先假设是并行度不足而把一个工作单元拆给多个 WG；每 WG 的固定串行开销占主导时，拆分只会放大开销（gfx942 · aiter · kernel · 每个 WG 有较重的前置工作（conv、norm、规约、barrier、原子计数），小 batch decode；confidence medium，confirms 1）
- [verify-engagement-not-assumption](cards/verify-engagement-not-assumption.md) — 不要凭“这个优化只对 prefill / 大 batch 生效”的推断判断它在某个 workload 上不触发；decode 型 workload 的 prefill 批也会命中，用日志证据说话（gfx942 · sglang · comm-overlap · serving 级、并发 ≥ 16、ISL ≈ 1K 的 decode 型 workload；confidence medium，confirms 1）
