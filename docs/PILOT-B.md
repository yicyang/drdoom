# 试点 B 结果：doom 管理的 serving 生命周期（Qwen3.5-35B TP2 decode）

> 2026-12-17，MI308X，任务 `pilot-b`，模板 `examples/moe-layer-tp/task.pilot-b.json`。
> 目的：在真实模型上验证 MVP-2 的 serving 级链路。doom 自己负责启停 SGLang 并判定就绪，workload 冻结，所有 serving gate 在真实 server 上运行。

## 结论
- **serving 适配器在真实模型上可用**：dry-run 用 `--help` 探测 flag，日志出现就绪行、`/health_generate` 可用后判 READY，跑 warmup 和计时 bench，按进程组停止，再从宿主机侧确认显存已释放。每个生命周期约 5 分钟。
- **freeze**：4 个基线生命周期，噪声底 ±2.11%，基线 TPOT 约 7.6–8.0 ms（1024 输入 / 256 输出，64 条请求，并发 16）。
- **杠杆的判定是 `noisy`**：TPOT 中位数只变了 +1.3%（2/4 块同向）；一个参考臂单元偏高到 8.2 ms，把噪声推到 ±3.85%，超过 serving 上限 2.5%。doom 拒绝给出结论，这是对的；要得到结论，需要更安静的机器或更多块，而不是反复重测。
- **次要指标**：TTFT 约 +4.9%，吞吐约 +2%，但噪声都在 2.6–3.9%，同样不能下结论。
- **engagement 推翻了我们的假设**：我们原以为 SDMA overlap 在 decode 型 workload 上是空操作，但候选臂每个生命周期都有 `first pipelined` 命中（参考臂为零）。并发 16 时 prefill 批超过 2048 token，优化路径确实被触发了。新的经验卡：`knowledge/cards/verify-engagement-not-assumption.md`。

## 真实 server 上的 gate
| gate | 结果 | 说明 |
|---|---|---|
| parity（四哈希） | n/a | 参考臂自己连跑两次就不一致（连续批处理下 greedy 也不确定），自动降级 |
| 4 类冒烟 | pass（24/24） | parity 为 n/a 时它是必需的 |
| engagement | pass | 候选臂每个单元 2 次命中，参考臂 0 次 |
| correctness | unvalidated（可选） | serving 级可选 |

## 试点 B 暴露并已修复的问题
| 问题 | 修复 |
|---|---|
| 部分卡被其他租户占用时，`lease.acquire` 永远拿不到租约（`pick_idle` 在“不是所有卡都空闲”时返回空列表）；单元测试的预期把这个 bug 固化了 | 直接过滤出空闲卡；改正测试预期 |
| serving 单元没有记录时长，freeze 崩溃 | 记录生命周期时长；freeze 容忍缺少时长的单元 |
| serving 质量 gate 把 `base_url` 属性当成方法调用 | 改为属性访问；新增端到端测试 `tests/test_serving_flow.py`（fake server 跑完 freeze → prep → 四哈希 parity / 冒烟 → audit） |
| 审计只认识 cmd 单元的 `stdout.log`，把 serving 单元报为“日志缺失” | serving 单元改为校验 server 日志的哈希 |

## 与分诊的关系
分诊用的是真实的 decode trace（`qwen35_35b_tp2_ar_overlap/traces_5k100`，双 rank）：R1 launch-bound（dispatch floor 估计约 44%）和 R3 暴露的 all-reduce（约 14%）排在前两位，信号、两种排序、上限标签和 limitations 都正常输出（见 README 的演示和 `doom triage` 输出）。本试点从 R3 选了最便宜的通信杠杆，结果是“已触发但对 TPOT 无可判定的收益”。
