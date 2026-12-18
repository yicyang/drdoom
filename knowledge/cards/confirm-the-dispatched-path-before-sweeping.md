---
name: confirm-the-dispatched-path-before-sweeping
kind: pitfall
summary: 按 shape/M 分桶调参或改默认配置前，先确认改动真的被执行：冻结的默认值、命中复制出的旧路径、未重编译的二进制都会让参数扫描“全部持平”
applies:
  gfx: [gfx942, gfx950]
  framework: any
  category: measurement
  regime: 调优表、launch 配置、环境变量开关、JIT 缓存的 kernel
confidence: medium
confirms: 2
last_seen: 2026-12-18
evidence:
  - GEAK learned 卡 delete-the-satellite-dispatches-once-both-moe-gemms-sit-at-t-moe-grouped-gemm-gfx950-both.md（命中复制的旧路径，扫描持平）
  - GEAK learned 卡 force-the-rebuild-pair-the-blocks-dump-the-registers-before--method-gfx950-n-a.md（旧二进制残留导致幻觉收益）
  - GEAK learned 卡 a-b-protocol-and-oracle-confounds-on-a-power-capped-gpu-method-gfx950-n-a.md（冻结默认值让环境变量开关全部失效）
  - doom pilot-b：engagement 证据推翻了“只在 prefill 生效”的假设（见 verify-engagement-not-assumption）
source: GEAK（AMD-AGI/GEAK，Apache-2.0）learned 卡与 doom 试点 B，2026-08 到 2026-12
---
**现象**：一组参数怎么调都是约 1.00×，后来发现实际执行的根本不是改过的那条路径。

**常见原因**：默认值在编译期被冻结，运行时环境变量读不到；分桶表命中了复制出来的旧路径；JIT 或缓存没有重新编译。

**做法**：
- 先打印实际选中的 kernel 名 / 配置，或用 `doom hw isa` 看编译产物里有没有改动带来的指令。
- 用 doom 的 engagement gate 把它固定下来：路径类改动用 `--engage <只在新路径出现的正则>`，调优类改动用 `gates.engage.level=value` 加 `gates.engage.values`。
- 合入时检查目标代码树确实变了，而不只是“diff 存在、重测结果不错”。
