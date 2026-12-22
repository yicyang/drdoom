---
name: non-temporal-policy-for-streamed-state
kind: measurement
summary: 只读一次、只写一次的大块状态（如 GDN state），load 和 store 都用 non-temporal 缓存策略最好；其他组合慢 1-9%
applies:
  gfx: [gfx942]
  framework: aiter
  category: kernel
  regime: 每次调用流过整块状态、几乎没有缓存复用的 kernel；大 batch 已接近 HBM 带宽
confidence: low
confirms: 1
last_seen: 2026-12-22
evidence:
  - gdn8792#74：load 不用 nt 慢 9%，decode store 不用 nt 慢 3%，verify 中间态 store 用默认策略约慢 1%（自测）
source: gdn8792（aiter PR #8792 的 fused GDN decode / verify），2026-12
---
**结论**：对 load、store、中间态 store 的默认 / nt / 组合策略逐一试过，没有一种优于全部用 nt。

**什么条件下成立**：状态大于缓存且每次只经过一遍。数据会在同一次调用里重复使用时（例如小表、halo 行）不适用。

**怎么用**：
- 新写流式读写状态的 kernel 时，直接从 nt 开始，不必再扫一遍。
- 要扫时必须用和基线相同的采样方法。这次最初用 `bench_quick` 扫，看到了 +16% 到 +23% 的假收益（见 bench-quick-must-be-case-subset）。

**证据强度**：同卡自测，没有配对验收。
