---
name: prewarm-each-arms-jit-cache-before-measuring
kind: pitfall
summary: 每条 lane 的 JIT 缓存是隔离的，新臂第一次跑会在测量窗口内编译，单元作废重来；冻结和验收前，先用完整 workload 把每个臂各预热一遍
applies:
  gfx: [gfx942]
  framework: any
  category: measurement
  regime: 用 aiter / FlyDSL / Triton 等运行时编译的 serving 或 step 级 bench，单个单元要跑好几分钟
confidence: medium
confirms: 2
last_seen: 2026-12-22
evidence: [q38：7 个单元因测量窗口内出现新编译产物而作废，参考臂和候选臂都有, q38c14：基线冻结的第一个单元因同样原因作废]
source: 摩擦记录 jit_in_window（doom evolve friction），2026-12
promoted: drdoom-measure
---
**现象**：`doom freeze` 或 `ms prep` 的单元状态是 void，原因 `jit_in_window`。

**原因**：缓存按臂隔离，候选改了 kernel 就会产生新的编译键；workload 里的长度组合没在预热阶段出现过，也会触发编译。

**做法**：
- 在 bench 脚本里，正式计时前用同一份 workload 完整跑一遍，不要只发几条短请求。
- 用“计时窗口内编译缓存是否新增文件”自检，有新增就打印出来，让 doom 作废这个单元。
- 判作废是对的，不要放宽 `jit_patterns` 来绕过：带编译的单元会把参考臂或候选臂测慢。
