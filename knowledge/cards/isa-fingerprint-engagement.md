---
name: isa-fingerprint-engagement
kind: technique
summary: kernel 内部的改动（kernel 名不变）没有只在候选臂出现的日志；让 bench 打印被运行 kernel 的 ISA 指纹（完整指令直方图），lane 的 --engage 匹配改动增减的指令
applies:
  gfx: [gfx942]
  framework: any
  category: measurement
  regime: kernel 级 doom 任务，改动在同一个 kernel 内（指令选择、舍入、打包、寄存器预算）
confidence: medium
confirms: 1
last_seen: 2026-12-18
evidence:
  - front8804:M2：v_div_scale_f32 16→0 作证据（regate 后 engage=pass）
  - front8804:M3：v_pk_fma_f32=[1-9] 作证据，验收时直接通过
source: doom 实验 front8804，MI308X，2026-12
---
**做法**：
- bench 跑完后取实际运行的编译产物（FlyDSL：launcher 的 `_cf._keepalive._ir_text`），用 `drdoom.recon.hw.isa.fingerprint_bytes(...)` 和 `isa.lines(...)` 打印 `ISA kernel=<名字> ... <指令>=<条数>`。
- 每条 lane 建好时就设 `--engage`，例如 `v_pk_fma_f32=[1-9]`；`doom try` 会提示是否匹配。
- 指纹必须是完整直方图：只打印固定几种指令时，后来的 lane 可能找不到可匹配的指令，而改 bench 要重新冻结。
- 证据规则写错时，改规则后 `doom ms regate` 从已记录的日志重评，不重测。
