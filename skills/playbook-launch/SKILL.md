---
name: playbook-launch
description: Doomsday playbook for launch-bound inference steps — CUDA/HIP graph coverage, kernel fusion of short chains, removing implicit syncs and validation launches, JIT out of the serving window — measured at step/serving level with proof that the per-step kernel count actually dropped. Use when doom triage reports GPU idle above 20% or a dispatch floor above 25% of a step, or decode TPOT is dominated by many tiny kernels.
---

# Playbook：launch 开销与融合

## 适用信号
- 规则 R1：`idle_frac > 0.20`，或 `dispatch floor > 25% step`（floor = 单个最便宜 kernel 的时长 × 每步 kernel 数，属于估计值）。
- decode 阶段、小 batch、MoE 模型最常见。

## 可选做法
1. 先确认 graph 真的在用：graph 捕获失败会静默退回 eager（SGLang 日志 `Capture cuda graph failed:`）。
2. 扩大 graph 覆盖：cuda-graph bs 列表、捕获更多阶段。
3. 融合相邻的小 kernel（elementwise + norm + quant）。
4. 去掉隐式同步和校验用的 launch。
5. 把 JIT 编译挪出服务窗口（预编译、预热）。

## 上限
`floor_per_kernel × 可去掉的 kernel 数 / step`，属于估计值。claude-skills 的例子里，一次融合的最大收益只有 ITL 的 0.3–0.6%，所以先算上限再动手。

## 必须通过的 gate
- 输出一致（parity）。
- 证据：融合后每步 kernel 数确实下降（用 profile 比较，engagement 正则匹配新 kernel 名）。
- graph 状态：候选臂不能出现 graph 捕获失败的日志。

## 常见的假提速
- graph 捕获失败后走 eager，A/B 两臂都变了，比较失去意义。
- graph 捕获的 workspace 被释放导致指针失效（myflow 经验）。
- kernel 边界本身是最便宜的全局同步，硬融合可能更慢。

## 方法论（只链接，不复制）
- [launch-and-jit-overhead](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/launch-and-jit-overhead/SKILL.md)
- [gpu-decode-bottleneck-triage](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/gpu-decode-bottleneck-triage/SKILL.md)
- [gemm-epilogue-fusion-and-split](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/gemm-epilogue-fusion-and-split/SKILL.md)
