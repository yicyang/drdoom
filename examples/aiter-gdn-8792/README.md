# 实例：用 doom 继续优化 aiter PR #8792 的 fused GDN decode / MTP verify kernel

这是一次完整的 doom 实验（MI308X，FlyDSL 0.5.5，**不推送**）。对象是 [ROCm/aiter#8792](https://github.com/ROCm/aiter/pull/8792)：它在 gfx942 上把 causal conv1d update 和 gated delta rule 递推融合成一个 FlyDSL kernel（decode 和 MTP verify 共用）。目标是在 PR 版本（`f8ed2d4`）的基础上再降 5% 的 kernel 延迟。

结论先说：**没有找到达到门槛的改进**。五个方向里四个是死路，一个（decode 关 SLP）官方验收 flat（+0.4%，噪声 ±0.25%，4/4 同向）。PR 的 kernel 在大 batch 已接近 HBM 带宽。这次实验同时暴露并修正了 doom 自身的 6 个问题（见文末）。

文件：

- [bench_gdn.py](bench_gdn.py)：PR 的 12 个 Qwen3.8 shape（decode / verify T=4，TP2 / TP4，batch 8 / 12 / 32），冷缓存（每次调用前写 512 MB 清 L2 / MALL），profiler 取 kernel 设备时间中位数，打印 `DD_METRIC` / `DD_ENGAGE`，`GDN_REF=1` 时另测 PR 之前的两 kernel 路径（`DD_REF`）
- [correctness.sh](correctness.sh)：PR 自带的 `gdn_fused` pytest（43 个 case）
- [REPORT.md](REPORT.md)、[LEARN-R1.md](LEARN-R1.md)：doom 生成的最终报告和学习报告
- [lane-splitv.diff](lane-splitv.diff)、[lane-occupancy-noslp.diff](lane-occupancy-noslp.diff)：两条 lane 的改动

## 1. 一句话开始

```bash
doom prompt "进一步优化 /root/workspace/.drdoom/exp/aiter-8792 里 aiter PR#8792 的 fused GDN decode / MTP verify kernel（gfx942，MI308X），kernel 延迟再降 5%，对标 PR 当前版本 f8ed2d4，不推送" --id gdn8792
```

doom 解析出：kind=kernel，指标 latency_us 越小越好，目标 +5.3%（延迟 −5%），对照“PR 当前版本 f8ed2d4”，推送目标“不推送”（`git.push=never`，之后 `ms push` 会被拒绝）。需求确认里只剩 bench 和正确性命令两个问题。

## 2. 需求确认、bench、冻结

```bash
doom decide "按推荐；bench 用 gdn-harness/bench_gdn.py，正确性用 PR 自带的 gdn_fused pytest；不推送" --gate spec --quote "按推荐，不推送" -t gdn8792
doom set -t gdn8792 --why "spec 答复" \
  "commands.bench=<venv>/python bench_gdn.py {wt:aiter-8792}" \
  "commands.bench_quick=GDN_CASES=dec_tp2_b8,dec_tp4_b12,dec_tp2_b32,ver_tp2_b12,ver_tp2_b32,ver_tp4_b8 <venv>/python bench_gdn.py {wt:aiter-8792}" \
  "commands.correctness=bash correctness.sh {wt:aiter-8792}"
doom preflight -t gdn8792 && doom freeze -t gdn8792
```

bench 先单独核对过：融合 kernel 的数字与 PR 表格一致（如 ver TP2 B32 132.4 µs，PR 132.7 µs），`DD_REF` 的两 kernel 路径也与 PR 的 before 列一致（decode TP2 B8 31.9 → 22.1 µs）。冻结：4 个单元，噪声底 ±0.31%。

roofline（拷贝带宽约 2.24 TB/s，每个 workgroup 读写 64 KB 状态）：dec / ver TP2 B32 已到带宽的 84–85%；dec TP2 B8（192 个 WG）约 50%。

## 3. 五条 lane

| lane            | 改动                                                                                                                                              | 结果                                                                                                                         |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| policy          | 状态 load / store / verify 中间态 store 的 cache policy（nt、默认、sc 组合）                                                                      | 都不优于 PR 的 nt+nt；load 不用 nt 慢 9%。确认作者的选择                                                                     |
| wtk16           | `warp_threads_k` 8 → 16                                                                                                                        | 自测 −5%                                                                                                                    |
| splitv          | 一个 (request, v-head) 拆给 2 / 4 个 WG（新增 `v_split` 编译参数；v 通道只由所属 WG 写 conv state / window，计数器按 `RATIO*v_split` 计到达） | 正确性 43/43 通过，但所有 shape 都更慢（vs=2 慢 15–27%）。“小 batch 并行度不足”的假设被证伪：瓶颈是每个 WG 的固定串行开销 |
| occupancy (wpe) | `waves_per_eu=4`                                                                                                                                | 溢出，慢 20–35%                                                                                                             |
| occupancy (SLP) | decode 也关闭 SLP 向量化                                                                                                                          | 见下                                                                                                                         |

```bash
doom lane new splitv -t gdn8792
# 在 lane 的 worktree 里改代码，然后：
doom try -t gdn8792 --lane splitv --quick --idea "..." --expect 0.03
doom note -t gdn8792 --kind deadend --lane splitv "..."
```

## 4. 官方验收

```bash
doom ms plan "decode 也关闭 SLP 向量化" --expect 0.006 --lanes occupancy -t gdn8792
doom decide "批准" --gate plan --quote "批准" -t gdn8792
doom ms prep --lane occupancy -t gdn8792
# M1 官方验收：flat r=+0.4% 噪声 ±0.25% 阈值 2.00% 符号 4/4(k_min 4)
doom ms drop --why "真实但低于 min_improve" -t gdn8792
doom learn -t gdn8792 && doom report -t gdn8792 --done && doom audit -t gdn8792
```

ABBA 配对 4 块全部同向，说明这 +0.4% 多半是真的；但低于 2% 的门槛，doom 不接受为里程碑。

## 5. 这次实验发现并修正的 doom 问题

1. **自测数字被测量方法误导**：最初的 `bench_quick` 用 `GDN_N=30`，`try --quick` 拿它和 N=100 的冻结基线比，自测显示 +16% / +23%；同 GPU 交替的配对测量其实是 −1%。修正：`bench_quick` 只能是 case 子集；`try` 记录用的是哪个 bench、哪张卡，用 `bench_quick` 时给出警告；drdoom-measure skill 补了这条规则。
2. **短 kernel 的时钟没爬升**：只预热 5 次时，同一份代码在 N=30 下出现 106 / 133 µs 双峰（DVFS）。kernel 利用率低于 50%，doom 的时钟规则看不到。修正：bench 的预热与计时循环完全一致（含 flush）；写进 skill。
3. **“不推送”没被识别**：原来只会留下 `git.push=ask`，而目标仓库的 origin 是 GitHub。修正：识别“不推送 / 不要 push / 只在本地”等说法，设 `git.push=never`，`ms push` 直接拒绝。
4. **对标对象被截断**：“对标 PR 当前版本 f8ed2d4”只解析出“PR”。修正：允许空格，截到下一个分句符。
5. **`doom config -t <task>` 静默写进了全局配置**：修正为拒绝非全局键，并提示用 `doom set`。
6. **计划预期低于门槛时没有提醒**：修正为 `ms plan` 在 `expect < min_improve` 时警告“最好的判定也只能是 flat”；`ms drop` 支持 `--why`，报告里不再出现空括号。

## 6. 下一步（如果继续）

小 batch 受每个 WG 的固定开销限制，更值得试的是反方向：一个 WG 处理共享同一 k-head 的几个 v-head（q/k 的 conv 和 L2 norm 只算一次，也不再需要跨 WG 的到达计数器），代价是小 batch 的 WG 更少。这需要在 WG 内对状态做软件流水，工作量明显更大。
