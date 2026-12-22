---
name: coalesce-prefill-by-running-ratio
kind: technique
summary: decode 频繁被零散 prefill 打断时，按“等待数 / 运行数”达到比例再合批 prefill，并限制最多延后的轮数，可换吞吐，代价是 TTFT 上升
applies:
  gfx: [gfx942]
  framework: sglang
  category: sched
  regime: 固定并发、共享前缀较多、吞吐优先的 serving（并发约 14，长输入短输出）
confidence: low
confirms: 1
last_seen: 2026-12-22
evidence:
  - q38#109（M1）：与 GEMM 调优、量化 kernel、去除 host 同步打包验收，合计 +7.9%；没有单独验收合批
  - q38#265：延后轮数从不合批扫到 64，吞吐在 16 轮附近最高，TTFT 随轮数单调变差（单次测量）
source: q38（Qwen3.8 TP2 serving），2026-12
---
**做法**：等待请求数达到运行请求数的一定比例才启动 prefill，同时设最多延后多少轮，避免低负载时请求饿死。

**为什么有效**：每次 prefill 都会打断全部 decode。合批后打断次数变少，单次 prefill 的利用率也更高。

**调参经验**：
- 比例本身不敏感（同卡对上三个取值没有差别）；延后轮数上限才是吞吐与 TTFT 的取舍旋钮。
- 有 TTFT 约束时，先定上限再看吞吐，不要只报吞吐。

**证据强度**：+7.9% 是一组改动合计，不能都归给合批。单独的贡献只有非配对筛选，需要下一个任务单独验收。
