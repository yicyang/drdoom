---
name: keep-operand-entropy-in-controls
kind: pitfall
summary: 功耗墙下 GPU 的耗时随数据变化：上界 oracle 或对照实验把操作数换成常数图样，二进制不变也会测出假收益；只改被测因素，数值分布保持和真实输入一致
applies:
  gfx: [gfx950]
  framework: any
  category: measurement
  regime: 功耗受限的 Instinct 卡（MI355X 实测；MI308X 同为功耗受限型号，未验证）
confidence: low
confirms: 1
last_seen: 2026-12-18
evidence:
  - GEAK kernel_workflow/knowledge/learned/a-b-protocol-and-oracle-confounds-on-a-power-capped-gpu-method-gfx950-n-a.md
source: GEAK（AMD-AGI/GEAK，Apache-2.0）learned 卡，fused_moe_kernel_gptq_awq 优化任务，2026-08
---
**现象**：把权重填成常数图样的上界 oracle，在同一份二进制上快了约 17%；另一个压缩读取窗口的流量探针测到的是 cache 热点（慢约 2.4×），而不是流量。

**原因**：功耗墙下时钟跟能耗走，而翻转能耗和数据有关；改变访问窗口又改变了 cache 行为。

**做法**：
- oracle 只改被测的一个因素（跳过的计算、地址），操作数的值和地址分布保持不变。
- 每批放一个重复的对照（DrDoom：`verify.aa_control=true`），两个对照之间的差异应该远小于要分辨的收益。
- 把“能耗 / 寄存器”之类的前提先用计数器或 ISA 核实，再投入一轮优化。

**在 doom 里**：MI308X 上还没有复现过；遇到上界 oracle 的结果明显好于预期时，先换成真实分布的输入重测。
