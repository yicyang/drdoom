---
name: memset-evictor-downclocks-gfx
kind: pitfall
summary: 冷缓存 bench 只用大块 memset 清缓存时，MI308X 会按“访存为主”降 GFX 频率，VALU 密集的 kernel 随机慢约 1.5×；清缓存后跑一个 GEMM 再计时
applies:
  gfx: [gfx942]
  framework: aiter
  category: measurement
  regime: kernel 级冷缓存 bench（每次调用前写数百 MB），被测 kernel 受 VALU 限制
confidence: high
confirms: 3
last_seen: 2026-12-18
evidence:
  - gdn8804 冻结与 M1 验收前的排查：memset 循环下 spin kernel 反推频率降约 37%，换成 memset+GEMM 后 12 次测量全部单峰
  - front8804：开工前按卡采纳 memset+GEMM，freeze 噪声底 ±0.06%–0.07%，3 次验收噪声 ≤ ±0.13%
  - gdn8792：N=30 时同一份代码出现两组相差约 25% 的数（同一现象的较轻表现）
source: doom 实验 gdn8792 / gdn8804（aiter PR #8792、#8804），MI308X，2026-12
---
**现象**：同一份代码、同一个地址连续测两次，时间在两档之间跳，慢档约 1.5×。很容易误判成“和缓冲区地址布局有关”（PR #8804 原文就是这样解释的）。

**原因**：只有 memset 的循环让电源管理把 GFX 频率降约 35%（不是功耗墙，功耗离上限还远），状态切换有滞后，所以进程内随机。受访存限制的旧实现受影响小，受 VALU 限制的新 kernel 受影响大，A/B 结论会被放大或缩小。

**做法**：
- 清缓存后先跑一个计算密集的算子（模型里前面通常就是 in_proj GEMM），再计时。
- 计时循环里固定 `torch.cuda._sleep(N)`，用它的耗时反推频率，`DD_INFO` 打出来，A/B 两臂一起看。
- 看到“两档时间”先排除时钟状态，再查地址映射。

**怎么验证**：同一 case 连续测 6 次，频率和时间都应单峰。
