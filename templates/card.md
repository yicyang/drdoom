---
name: <kebab-case，与文件名一致>
kind: technique
summary: 一句话结论（≤140 字符，写成可以直接用的判断）
applies:
  gfx: [gfx942]
  framework: sglang
  category: comm-overlap
  regime: 适用阶段 / 并行布局 / 规模，例 TP2 prefill
confidence: low
confirms: 1
last_seen: 2026-01-01
evidence:
  - <任务 id>:M<n>（或 #<事件 seq>）
source: <来源任务与日期>
---
**场景**：什么时候会遇到（profile 里看到什么信号）。

**做法 / 结论**（technique / measurement）或 **症状 → 原因 → 解决**（pitfall / dead-end）：
- …

**效果**：只写相对数字（%、×、占峰值 %），并写明对照组和样本数。

**怎么验证**：一条命令或一个判据（engagement 证据 / A/B 设计）。

<!-- 规则：正文 ≤40 行；只用相对数字，带 µs / ms / GB/s / TFLOPS 的绝对数字会被 doom kb check 拒绝；
     同主题先 doom kb search，更新旧卡（confirms +1、last_seen）而不是新建。
     kind: dead-end 的卡另需 failure: repairable|falsified（工程失败可修 / 配对 A/B 证伪）和
     retest_when: [什么变化后值得重测，如 ROCm / aiter / FlyDSL 版本、gfx]。 -->
