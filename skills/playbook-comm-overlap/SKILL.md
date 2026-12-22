---
name: playbook-comm-overlap
description: DrDoom playbook for hiding exposed collective communication (all-reduce, reduce-scatter, all-gather, all-to-all) behind compute in tensor/expert-parallel inference on AMD GPUs — chunked SDMA all-reduce pipelined with add+RMSNorm and MoE, AR+norm fusion, work-group specialization, two-batch overlap. Use when doom triage reports exposed_comm above 10% of a step next to independent compute, or the orchestrator plans a comm-overlap milestone.
---

# Playbook：通信 overlap

## 适用信号
- `signals.exposed_comm` 中 AR / RS / AG / A2A 未被遮盖的部分 > 10% step，且同一层内有可以重叠的计算（规则 R3）。
- 多卡（TP / EP）。单卡没有这个问题。

## 可选做法（从便宜到贵）
1. 换通信后端或调参数（custom all-reduce、quick reduce），属于配置杠杆，用 env lane 测。
2. AR + RMSNorm 融合，减少一次 launch 和一次读写。
3. **分 chunk 的 SDMA all-reduce 流水**：把 o_proj / out_proj 的输出按行切成 N 块，每算完一块就用 SDMA 推给对端；对端一块到达就做 add+RMSNorm 并启动这一块的 MoE。经验卡 `sdma-ar-overlap-chunked-prefill`：TP2 prefill 下 4 块最优，2 块和 8 块都更差。只对 eager EXTEND、大 token 数有效。
4. kernel 内 WG 特化（一部分 WG 做通信，一部分做计算），见 myflow 的经验 “TP comm hidden in down WG specialization”。
5. two-batch overlap（两个 micro-batch 交替计算和通信）。

## 上限
`min(exposed_comm, 可重叠的计算) − fork/join 代价`。**fork/join 代价必须在层内实测**：按 trace 空档估计会高估约 3 倍。

## 必须通过的 gate
- 多卡结果逐位一致（固定求和顺序），或在冻结的容差内（parity 命令）。
- engagement：候选路径的日志或 kernel 名（例如试点 A 的 `first pipelined`）在候选臂出现、在参考臂不出现。
- 多卡任务串行调度：同一组卡上不能同时跑两个多卡任务（会死锁）。

## 常见的假提速
- 量化传输（FP8）省了带宽，但量化 kernel 抢 CU：用户实测 SDMA+FP8 比单 SDMA 更差。
- 第二条 stream 抢 CU，生产者变慢；trace 上“重叠了”不等于端到端变快。
- 邻卡负载会降低本卡频率：doom 的机器门禁会把这类单元判为 void。
- 只在 prefill 的大 batch 上有效，decode 上可能没有收益：逐阶段、逐并发看结果。

## 方法论（只链接，不复制）
- [fused-kernel-stage-overlap](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/fused-kernel-stage-overlap/SKILL.md)（kernel 内 stage overlap 和跨 GPU 传输）
- [multi-rank-trace-capture](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/multi-rank-trace-capture/SKILL.md)
- [gpu-work-placement-and-persistent-queues](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/gpu-work-placement-and-persistent-queues/SKILL.md)
- 缺口：claude-skills 里还没有框架级（层间）通信 overlap 的方法论 skill，这里只记录 gate 和坑。

## 已验证经验（由 doom kb promote 维护，不要手改）
- ★★★ `sdma-ar-overlap-chunked-prefill`：TP2 prefill 的 all-reduce 是最大单项且 xGMI 已打满时，把 o_proj/out_proj 分块并用 SDMA 推给对端、逐块 add+norm+MoE 流水，比压缩通信（FP8 QR）收益更大且数值无损（适用：gfx942 · sglang · comm-overlap · TP2 eager EXTEND prefill，batch token 数 ≥ 2048，chunks=4；验证 2 次；详见 knowledge/cards/sdma-ar-overlap-chunked-prefill.md）
