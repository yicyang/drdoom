# 试点 A 结果：Qwen3.5-35B-A3B-FP8 TP2 SDMA AR overlap 复现

> 2026-12-17，8× MI308X（gfx942）开发机，ROCm 7.14。任务 `pilot-a`，模板在 `examples/moe-layer-tp/`。
> 目的：用一个**已知答案**校验 doom 的测量链（prompt v2 §10 试点 A）。所有数字由 doom 产生，可用 `doom audit` 复核。

## 结论
- **测量链有效**：freeze 噪声底 ±0.67%（4 个基线生命周期）；验收未出现 void / noisy；`doom audit` 通过。
- **复现成立**：chunks=4 对关闭 **+24.0%**，accepted、strong（4/4 块同向，噪声 ±1.24%）。历史记录是 +21%（n=2）。按预先登记的标准（`r ≥ 1.10`）判为“已复现”。
- **排序成立**：chunks=2 对 chunks=4 为 **−6.1%**（regressed，0/4 块），chunks=8 对 chunks=4 为 **−11.9%**（regressed，0/4 块）。历史记录分别约 −5% 和 −11%。两个差值都超过判定阈值，排序 4 > 2 > 8 可以判定。

| 比较 | doom 判定 | r | 噪声 | 同向块 | 历史记录 |
|---|---|---|---|---|---|
| chunks=4 对关闭（M1） | accepted, strong | +24.0% | ±1.24% | 4/4 | +21% |
| chunks=2 对 chunks=4 | regressed | −6.1% | ±0.77% | 0/4 | 约 −5% |
| chunks=8 对 chunks=4 | regressed | −11.9% | ±1.70% | 0/4 | 约 −11% |

单个生命周期：16×12K、输出长度 1，丢弃 1 个 warmup seed，计时 3 个 seed。生命周期约 4.5 分钟，一次完整验收（8 个生命周期 + parity + 冒烟）约 50 分钟。

## gate
- **engagement**：候选臂的 server 日志出现 `first pipelined`（bench 打印 `[pilot] SDMA_PIPELINED`），参考臂没有，判 pass。排序检验的两臂都开着 SDMA，证据无法区分两臂，doom 正确地判为 engage=fail；排序检验本来就不是用来 close 的。
- **parity**：参考臂（SDMA 关闭）自己连跑两次批量 greedy，8 条里有 5 条分叉（FP8 + 批量 prefill 本身就不确定），parity 判 n/a（`baseline_nondeterministic`）。
- **accuracy 冒烟**：4 类 24 条 prompt 在候选臂上全部通过（parity 为 n/a 时，冒烟是必需的 gate）。

## 试点暴露并已修复的 doom 问题
| 问题 | 修复 |
|---|---|
| 时钟规则把 serving 生命周期里正常的低频阶段（启动、graph 捕获、bench 间隙）判为限频，导致单元被判 void | 只用利用率 ≥ 50% 的样本，阈值 20% |
| 参考臂自身不确定时，parity 只能判 unvalidated，里程碑关不上 | parity 退出码 3 表示 n/a，此时冒烟变为必需；新增 `commands.accuracy` 钩子 |
| 外部生命周期的 bench 无法运行 doom 的冒烟 | parity 通过时冒烟视为满足；否则由 `commands.accuracy` 提供 |
| 冒烟误报：`H₂O` 不匹配 `H2O`；正确的 `2×2×…` 被判乱码；Qwen3.5 把输出预算全用在 thinking 上，content 为空 | 上下标数字归一化；答案正确时放宽重复检测；关闭 thinking 并回退到 reasoning_content |
| gate 命令（parity、accuracy）被算进测量契约，改了就要重新冻结 | 契约只包含 bench、bench_quick、canary、setup |
| 被 drop 的计划编号被重复使用，报告里两次排序检验都叫 M2 | 被 drop 的计划保留自己的编号（本次运行之后生效） |
| 已安装的 SGLang 1.0 没有 `sglang.bench_serving` | 客户端改用原型自带的 sglang（`PYTHONPATH`） |

## 硬件校准（`doom hw calibrate`，MI308X，空闲卡）
拷贝带宽约 2.24 TB/s，BF16 GEMM（4096³）约 211 TFLOPS，空 kernel 约 6 µs（从 host 计时）。已写入 `$DRDOOM_HOME/hw_calibration.json`；MI308X 表项的状态从 uncalibrated 变为 calibrated。

## 原始产物
- `docs/pilot-a/LEARN-R1.md`、`docs/pilot-a/REPORT.md` 和 SVG 图：由 doom 生成，是运行时的副本。报告里的“M2”对应 chunks=8 那次检验；chunks=2 那次见 REPORT.md 第 7 节的验收明细。
- 任务目录：`/root/workspace/.drdoom/tasks/pilot-a/`（events.jsonl、runs/、telemetry/）。
