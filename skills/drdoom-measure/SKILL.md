---
name: drdoom-measure
description: Write and freeze the measurement side of a DrDoom task — bench commands that print DD_METRIC / DD_ENGAGE / DD_REF lines, correctness and parity commands, protected oracle files, canary, serving workload files — and interpret doom verdicts (accepted, stack, noisy, drift, flat, regressed, void). Use when creating or fixing a doom task's bench/correctness/parity commands, when freeze reports a large noise floor, or when you need to understand why doom ms prep did not accept a candidate.
---

# DrDoom 测量

## bench 输出协议
```
DD_METRIC case=<c> metric=<m> value=<v> [unit=us] [rank=<r>] [sample=<i>] [flops=<F>] [bytes=<B>] [dtype=bf16]
DD_WORK case=<c> key=<k> value=<v>             # 工作量计数：请求数、输入/输出 token 数、输出元素数……
DD_REF case=<c> impl=<name> value=<v>          # 对照实现，只进表格；impl=canary 用于检测机器状态
DD_ENGAGE case=<c> path=<kernel 序列或后端> [values=k=v;k=v]   # 只是声明，gate 会用独立证据核对
DD_ACC case=<c> metric=<name> value=<v>
DD_INFO key=<k> value=<v>
```
- 同一 (case, metric, rank) 的多个 sample 取中位数，多个 rank 再按 `metric.rank_agg` 聚合。
- freeze 时出现的 (case, metric) 集合会被冻结。正式验收中缺少某个 case、出现 NaN 或单位冲突时，该单元判 void。
- 随机种子用环境变量 `DRDOOM_SEED`；该臂的代码目录用 `{wt:<repo>}` 或 `$DRDOOM_WT_<REPO>` 引用。
- **打印工作量计数（`DD_WORK`）**：bench 实际完成的工作要可数，例如 serving 的完成请求数和输出 token 总数、kernel 的输出元素数（按实际返回的输出计，不按输入算）。`work` gate 要求两臂每个单元的计数一致（`gates.work.rtol`，默认 0）。少处理请求、截断输出、跳过 case 换来的“加速”会被拦下。
- **声明访存量 / 计算量（`bytes=` / `flops=`，可选 `dtype=`）**：有了它们，DrDoom 会用候选臂的耗时算隐含带宽和算力；超过规格峰值的 1.1 倍时，记为可疑并要求独立复核（数据驻留缓存的合理情况由复核者判断）。
- 一个 bench 进程就是一个“单元”。bench 脚本可以自己启停 server（`serving.lifecycle=external`），这时一次调用就是一个 serving 生命周期。

## 必须配置的证据
- `commands.correctness`：退出码 0 表示通过。kernel 级要求输出缓冲预填 sentinel。
- `commands.parity`（layer / step）：在候选臂的 worktree 里运行，`$DRDOOM_REF_<REPO>` 指向参考臂；退出码 0 通过，1 失败，其他值记为 unvalidated。
- `gates.engage.log_patterns`：只在候选路径真正执行时才会出现的日志或 kernel 名正则，参考臂里不能出现。调优类改动要设 `gates.engage.level=value`，并配置 `gates.engage.values`。每条 lane 可以用 `--engage` 单独设置。
- **kernel 内部的改动（kernel 名不变）用 ISA 指纹做证据**：bench 跑完后用 `drdoom.recon.hw.isa.fingerprint_bytes(<编译产物>)`（FlyDSL：launcher 的 `_cf._keepalive._ir_text.encode()`）或 `doom hw isa <缓存目录>` 统计关键指令，打印 `ISA kernel=<名字> v_div_scale_f32=0 ...`，lane 的 `--engage` 匹配这一行（例如 `v_pk_fma_f32=[1-9]`）。`doom hw isa --hist` 还能看指令直方图，用来找 VALU 热点。
- bench 命令里按绝对路径引用的文件会记进冻结记录，改动后必须 `doom freeze --refreeze`；bench 再 import 的辅助文件不会被自动追踪，尽量也在命令里显式引用。
- `repos[].scope.protect`：正确性测试、参考实现、容差文件、bench 本身。
- 共享机器上建议配置 `commands.canary`：一个代码固定的对照实现，用来发现整机被限频这类状态变化。

## 对照实验的规则
- **A/A 对照**：机器有功耗墙、多租户或噪声来源不明时，开 `doom set verify.aa_control=true --why ...`。官方验收的每个块会多跑一个参考臂单元（`A B A'` / `A' B A` 轮换），候选臂和两份参考的几何平均比较，块内的线性漂移会抵消；A'/A 的差异计入噪声，并在 `ms prep` 输出里列出。代价是单元数多 50%。
- **只改被测的那一个因素，操作数的熵保持不变**：功耗墙下翻转能耗和数据有关。把权重换成常数图样、或者“删掉这部分工作”来估上界的 oracle，在二进制不变的情况下也会测出几十个百分点的假收益。上界 oracle 只改地址或跳过的计算，数值分布要和真实输入一致。
- **确认实际执行的路径**：按 shape / M 分桶调参、改默认配置、改环境变量开关时，先确认改动真的被执行了（打印实际选中的 kernel 名或配置、用 `doom hw isa` 看编译产物、强制重新编译）。默认值被冻结、桶命中了复制出来的旧路径，参数扫描就会“全部持平”。调优类改动用 `gates.engage.level=value` 和 `gates.engage.values` 把这件事变成 gate。

## 可疑迹象与红队规则
- 官方验收会扫描候选相对参考的 diff，以下新增代码会触发强制复核：新建 stream、替换计时器、缓存结果、吞掉异常、异常时回退到参考实现、读取 `DRDOOM_ARM/SEED/TASK` 区分臂。复核者确认这些代码不影响被测路径后，用 `doom ms review --outcome confirmed --findings "..."` 记录。
- 不要用以上手段“优化”。确实需要（例如真正的多 stream overlap）时，在计划的 `--basis` 里写明，并让 engagement 证据覆盖它。
- 修改 judge 或 campaign 后，跑一遍 `python3 -m unittest tests.test_redteam`：每种已知作弊手法都必须被拦下。来源见 [docs/PRIOR-ART.md](../../docs/PRIOR-ART.md)。

## 读懂判定
| verdict | 含义 | 下一步 |
|---|---|---|
| accepted | 块配对比值的中位数 ≥ 1+阈值，且符号检验通过 | 可以 close（gate 也要通过） |
| stack | 中位数够了，但各块方向不一致 | 不算收益；只能做一次新的、预先登记的验收 |
| noisy | 噪声超过上限 | 查机器状态和 bench 稳定性，不要重测碰运气 |
| drift | 参考臂单调漂移（升温、限频） | 等机器稳定，或换一组卡 |
| flat / regressed | 没有提升 / 变慢 | 记为死路 |
| void | 门禁判无效（遥测、JIT 窗口、dirty、外部负载） | 看 void_reason |

阈值 = max(min_improve, 2×噪声)。噪声底大时先改 bench：增加 sample、固定 workload、关闭 prefix cache、把 JIT 挪进 warmup。

## 短 kernel 的坑
- **预热要和计时循环一模一样**（含 cache flush、sleep），让 GPU 时钟先爬升。几十 µs 的 kernel 利用率低于 50%，doom 的时钟规则看不到它们；只预热 5 次时，同一份代码在 N=30 下测出过相差 25% 的两组数。
- `bench_quick` 只能是 `bench` 的 **case 子集**，每个 case 的方法（采样数、预热、flush）必须相同；`try --quick` 的自测比值是拿它对比冻结基线的。
- 对照实现（`DD_REF`）里的输入准备（`.contiguous()` 拷贝等）放在计时之外，否则会把输入预热进 L2。
- **冷缓存不要只靠 memset**：每次调用前写几百 MB 会让 MI308X 的电源管理按“访存为主”把 GFX 降到约 1.1 GHz（正常约 1.7 GHz），而且有滞后，受 VALU 限制的 kernel 会随机落进慢档（看起来像“和地址布局有关的两档时间”）。清缓存后跑一个计算密集的算子（模型里它前面通常就是 GEMM），并用 `torch.cuda._sleep(N)` 的耗时反推频率（N 个周期 / 耗时），用 `DD_INFO` 打出来。
- 看到双峰时先排除时钟状态，再查地址映射。

## 方法论（只链接，不复制）
- [perf-ab-hygiene](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/perf-ab-hygiene/SKILL.md)
- [serving-benchmark-sweep](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/serving-benchmark-sweep/SKILL.md)、[amd-serving-bench](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/rocm-inference-runbooks/skills/amd-serving-bench/SKILL.md)
- [multi-rank-trace-capture](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/multi-rank-trace-capture/SKILL.md)

## 已验证经验（由 doom kb promote 维护，不要手改）
- ★★★ `prewarm-each-arms-jit-cache-before-measuring`：每条 lane 的 JIT 缓存是隔离的，新臂第一次跑会在测量窗口内编译，单元作废重来；冻结和验收前，先用完整 workload 把每个臂各预热一遍（适用：gfx942 · any · measurement · 用 aiter / FlyDSL / Triton 等运行时编译的 serving 或 step 级 bench，单个单元要跑好几分钟；验证 2 次；详见 knowledge/cards/prewarm-each-arms-jit-cache-before-measuring.md）
