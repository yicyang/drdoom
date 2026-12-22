---
name: sdma-ar-overlap-chunked-prefill
kind: technique
summary: TP2 prefill 的 all-reduce 是最大单项且 xGMI 已打满时，把 o_proj/out_proj 分块并用 SDMA 推给对端、逐块 add+norm+MoE 流水，比压缩通信（FP8 QR）收益更大且数值无损
applies:
  gfx: [gfx942]
  framework: sglang
  category: comm-overlap
  regime: TP2 eager EXTEND prefill，batch token 数 ≥ 2048，chunks=4
confidence: high
confirms: 2
last_seen: 2026-12-17
evidence:
  - qwen35_35b_tp2_ar_overlap/summary.md §1-§5（第 5、6 轮交错 E2E，n=2）
  - sglang_sdma 分支 qwen35-sdma-ar-overlap @ e7095ae815
  - doom 试点 A（pilot-a，M1 accepted strong；chunks=2/8 对 4 均 regressed）
source: Qwen3.5-35B-A3B-FP8 TP2 SDMA AR overlap 评估，2026-11-27
promoted: playbook-comm-overlap
---
**场景**：TP2 prefill profile 里 all-reduce 是最大单项（约占 GPU 时间 28%，高于 MoE / GEMM），
RCCL 已接近 xGMI 带宽上限——通信没法再变快，只能藏到计算后面。

**做法**（Qwen3.5 版 PR#89 思路，不需要序列并行）：
- o_proj / out_proj 按行切 N 块，每算完一块就用 SDMA（mori `put_ptr` + 分块 writer）推给对端，不占 CU。
- 对端某块一到，就按固定顺序算 `rank0 + rank1`（两边逐位一致），再做这一块的 add+RMSNorm 和 MoE（不再做 AR）；
  MoE 输出同样分块推送，下一层继续逐块流水。
- 只对 token 数 ≥ 2048 的 eager EXTEND batch 生效；开关 `SGLANG_QWEN35_SDMA_AR=1`、`SGLANG_QWEN35_SDMA_AR_CHUNKS=4`。
- chunk 数要扫：只测 prefill 吞吐时 4 块最好（相对基线 +21%），2 块 +15%，8 块 +8%。
- doom 复现（交替生命周期 ABBA，各块方向一致）：4 块对关闭 +24%；2 块、8 块对 4 块分别 −6%、−12%。

**效果**（相对基线，每个配置每轮新起 server、交错运行，n=2）：
- E2E QPS +11~15%，TTFT −9~16%，TPOT 约 −10%。
- gsm8k 与基线的差在标准误以内；prompt logprob 差异与基线自身重复跑的差异同量级。

**对比**：
- 单独 FP8 QuickReduce：QPS +5~7.5%，TPOT 只降 3~4%——通信变快了但仍在关键路径上。
- SDMA 改 fp8 传输：QPS 只有 +8.5~12%，低于 bf16 SDMA，量化 / 反量化 kernel 要占 CU。
- SDMA(bf16) 再叠 FP8 QR：与 SDMA 单独持平（QR 只处理不走 SDMA 的少量小 batch）。

**怎么验证**：
- 先在 prefill-only 层级扫 chunk 数，再做 serving 级交替生命周期 A/B（AB BA …）。
- engagement 用框架日志命中（候选臂出现、参考臂不出现），不能只信 bench 自报。
- 批量 greedy 下基线自身就不确定（试点 A 中 8 条里 5 条分叉），parity 判 n/a，必须用 accuracy 冒烟兜底。
