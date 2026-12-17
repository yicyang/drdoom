---
name: playbook-kernel
description: Doomsday playbook for rewriting or tuning a single GPU kernel (FlyDSL, Triton, HIP/asm) inside a kernel-kind task or a kernel sub-task extracted from a pipeline — sentinel-filled correctness, device-timeline timing, ISA and resource budget, ATT-guided low-level tuning, then backfill to the parent and re-verify end to end. Use when doom triage flags a hotspot far from roofline (ratio > 2) or the orchestrator extracts a kernel sub-task with doom extract.
---

# Playbook：kernel 重写 / 调优

## 适用信号
- 规则 R6：`roofline ratio > 2` 且 `pct_gpu_time ≥ 5%`。上限 = `pct × (1 − 1/attainable)`。
- 已经贴近 roofline 的热点不要在这里硬磨，改走“少搬字节”的路线（融合、换排布、量化）。

## 流程
1. 父任务 `doom extract` 出子任务：真实 shape 加参考 I/O，冻结后不可改。
2. 子任务里按 kernel 流程：`doom freeze` → lane → `doom try` → `doom ms prep`（同卡、三臂 Williams 设计）。
3. 每个子里程碑输出可以回填的 patch。
4. 父任务用 overlay lane 回填，并按**父任务的主验收层级**重新验收。kernel 单独测快，不等于端到端变快：GEAK 的 `fused_moe` 单独测快 1.047×，端到端反而慢 0.064%。

## 必须通过的 gate
- correctness：输出缓冲预填 sentinel，并覆盖边界 shape。
- engagement：新 kernel 名出现在 rocprofv3 kernel trace 里，或者有一次性日志 banner。
- 子任务 → 父任务回填后：父任务的 parity 和 engagement。

## 常见的假提速
- 旧 .pyc、未提交的本地文件、JIT 缓存残留（doom 每个单元前都会清理 pycache，并为每条 lane 隔离缓存）。
- 新 kernel 根本没被调用（dispatch 条件、shape bucket 不匹配）。
- FlyDSL / LLVM 的 ISA 有不确定性：重构前后用 `FLYDSL_DUMP_IR` 比较 ISA。

## 方法论（只链接，不复制）
- [kernel-optimization-loop](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/kernel-optimization-loop/SKILL.md)
- [gpu-kernel-resource-budget](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/gpu-kernel-resource-budget/SKILL.md)
- [att-guided-lowlevel-tuning](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/att-guided-lowlevel-tuning/SKILL.md)、[rocprofv3-att-flydsl](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/rocm-inference-runbooks/skills/rocprofv3-att-flydsl/SKILL.md)（ATT 采集需要 `doom run --machine-exclusive`，并过 gate pmc）
- [flydsl-kernel-dev](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/rocm-inference-runbooks/skills/flydsl-kernel-dev/SKILL.md)、[bit-exact-kernel-speedup](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/bit-exact-kernel-speedup/SKILL.md)、[gpu-kernel-dataflow-patterns](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/gpu-kernel-dataflow-patterns/SKILL.md)
