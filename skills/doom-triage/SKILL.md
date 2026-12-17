---
name: doom-triage
description: Run Doomsday automatic triage — capture formal (graph-on, per-phase, multi-rank) and mapping (graph-off) profiles, compute signals with doom analyze (idle, dispatch floor, per-call/exclusive, roofline, exposed comm, rank skew, dispatch audit), rank optimization categories with doom triage, and present triage.md at the plan gate. Use when a doom pipeline/layer task is on the auto route and needs to decide which lever to pull first, or after a milestone when the bottleneck may have moved.
---

# Doomsday 自动分诊

## 步骤
1. **采集**：正式 profile（graph on、多 rank、prefill 和 decode 分开采），加一份映射 profile（graph off，只用来把 kernel 对应到源码）。采集方法见 [sglang-torch-profiler](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/rocm-inference-runbooks/skills/sglang-torch-profiler/SKILL.md)、[rocprofv3-rocpd-trace](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/rocm-inference-runbooks/skills/rocprofv3-rocpd-trace/SKILL.md)、[multi-rank-trace-capture](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/multi-rank-trace-capture/SKILL.md)。`SGLANG_TORCH_PROFILER_DIR` 要指到任务目录，不要用 /tmp。同一生命周期里再测一次不开 profiler 的指标，得到膨胀系数。
2. **登记**：`doom profile -t <task> --trace <rank0.trace.json.gz> --trace <rank1.trace.json.gz> --kind formal --inflation <traced/untraced>`
3. **分析**：`doom analyze -t <task>`，得到 `triage/signals-*.json` 和 `triage/profile_topN.json`。
4. **分诊**：`doom triage -t <task> [--sweep <serving 扫描结果.json>]`，得到 `triage/triage.md`。
5. 把 triage.md 的要点用 `doom brief "<要点>" --ask --gate plan` 交给人批准。所有可证明的上限加起来仍低于目标时，doom 会自动挂起 gate ceiling，问人要不要调整目标。

## 读 triage.md
- 两种排序（按 %GPU、按预期收益）不一致时，说明热点已经贴近 roofline，或者收益在别处（launch、通信）。
- 标为 `unresolvable` 的候选：预期收益低于 2× 噪声底，要先在更低的层级筛选。
- 上限分为 bound / estimate / unknown；只有 bound 能用来否定目标。
- 分诊只是先验，不能剔除候选。每个里程碑之后都要重新分诊（瓶颈会转移）。
- signals 里的 limitations 要原样转告人（例如 rank skew 缺少共享时钟的证据，结果是 unknown）。

## 方法论（只链接，不复制）
- [gpu-decode-bottleneck-triage](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/gpu-decode-bottleneck-triage/SKILL.md)
