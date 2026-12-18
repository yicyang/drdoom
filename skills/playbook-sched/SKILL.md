---
name: playbook-sched
description: DrDoom playbook for serving scheduler configuration (chunked prefill size, max running requests, CUDA graph batch sizes, radix/prefix cache policy) — sweep concurrency on drdoom-managed server lifecycles with frozen request files, report per-GPU throughput versus interactivity, and accept only per-metric, per-concurrency wins. Use when the serving concurrency knee is early, TTFT jitters, or doom triage suggests scheduler tuning (rule R7).
---

# Playbook：服务调度配置

## 适用信号
- 规则 R7：serving 扫描显示并发拐点过早、TTFT 抖动、Pareto 前沿有差距。
- 用 `doom triage --sweep <扫描结果.json>` 提供扫描数据。

## 做法
1. 先确认设备归属（preflight），server 就绪靠轮询日志判断（doom serving 适配器负责）。
2. 每个配置一条 env / 参数 lane：`chunked-prefill-size`、`max-running-requests`、cuda graph bs。启动参数要按当前 SGLang 版本探测（例如 1.0 删除了 `--disable-cuda-graph`、`--enable-dp-attention`，dry-run 会拒绝）。
3. 主验收层级是 serving：交替生命周期 A/B（默认 4 块，8 个生命周期），所有生命周期使用同一个冻结的请求文件。
4. 报告逐并发、逐指标（TTFT / TPOT / 吞吐 / 每 GPU 吞吐）的结果；主指标决定 verdict，次要指标回退会触发 gate。

## 必须通过的 gate
- 冒烟测试（4 类 prompt）；参考臂自身不确定时，parity 判 n/a，冒烟测试变为必需。
- workload 固定：长度精确、prefix cache 策略写进 spec、prompt 数 = k × 并发。

## 常见的假提速
- 并发数 < DP 时有 padding。
- prefix cache 命中让结果偏离（除非 workload 本来就要测它）。
- JIT / autotune 落进测量窗口（用户 48K 案例：首轮多花 33 s）：doom 判为 jit_in_window。
- TPOT 降了，但某个并发档的 TTFT 变差（用户 GDN 案例）。

## 方法论（只链接，不复制）
- [serving-benchmark-sweep](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/serving-benchmark-sweep/SKILL.md)
- [amd-serving-bench](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/rocm-inference-runbooks/skills/amd-serving-bench/SKILL.md)
- [speculative-draft-loop-overhead](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/speculative-draft-loop-overhead/SKILL.md)（投机解码相关时参考）
