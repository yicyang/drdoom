---
name: bench-quick-must-be-case-subset
kind: pitfall
summary: try --quick 的自测比值是拿 bench_quick 对冻结基线算的；bench_quick 只能取 case 子集，采样数、预热、清缓存必须和 bench 一样，否则自测会给出虚假的大收益
applies:
  gfx: [gfx942]
  framework: any
  category: measurement
  regime: 几十 µs 量级的短 kernel，任何 doom kernel / layer 任务
confidence: medium
confirms: 1
last_seen: 2026-12-17
evidence:
  - gdn8792：bench_quick 用 30 次采样、基线用 100 次，自测显示 +16% / +23%，同卡交替的配对测量实际为 -1%
source: doom 实验 gdn8792（aiter PR #8792），MI308X，2026-12
---
**现象**：`doom try --quick` 报出两位数的收益，官方验收却是 flat 甚至变慢。

**原因**：采样数少、预热短时，GPU 频率还没爬升，部分 case 落在低频；这些数和高频下冻结的基线一比，就成了“收益”或“回退”。

**做法**：
- `bench_quick` 写成 `GDN_CASES=<子集> <同一个 bench>`，不改每个 case 的测法。
- 预热循环和计时循环完全一致（含清缓存和 sleep）。
- 自测只用来筛方向；数字以 `ms prep` 的配对验收为准。
