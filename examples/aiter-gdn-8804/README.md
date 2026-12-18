# 实例：用 doom 验证 aiter PR #8804（GDN prefill front 融合）

对象是 [ROCm/aiter#8804](https://github.com/ROCm/aiter/pull/8804)：在 gfx942 上把 HIP causal conv split 和 q、k 的两次 l2norm 合成一个 FlyDSL kernel。PR 声称比旧路径快 36–40%。环境：MI308X、FlyDSL 0.5.5，只做实验，**不推送**。

**结论**：PR 的收益成立。doom 配对验收几何平均 **+39.3%（accepted，strong）**，噪声 ±0.35%，4/4 块同向，正确性 gate 和 engagement gate 都通过。8 个 case 里 7 个延迟降 24–37%；大量 1-token 序列的 case 慢 14%（PR 写的是 7%）。另外，PR 把“耗时分两档”归因于地址布局，实际原因是 GPU 降频（见第 3 节）。

文件：
- [bench_front.py](bench_front.py)：两条臂共用的 bench。有 `flydsl_gdn_prefill_front` 就测新 kernel，否则测旧路径；用 PR 的 8 个 shape，冷缓存后先跑 GEMM 维持频率，并用 `DD_INFO` 打出每个布局的耗时和频率。
- [correctness.sh](correctness.sh)：split-qkv op test 全文件。base 上 58 个，PR 上加 32 个新用例。
- [REPORT.md](REPORT.md)、[LEARN-R1.md](LEARN-R1.md)：doom 生成的最终报告和学习报告。

## 1. 过程

```bash
doom prompt "验证 /root/workspace/.doomsday/exp/aiter-8804 里 aiter PR#8804 的 GDN prefill front kernel（gfx942，MI308X）的加速：PR 声称 kernel 延迟降低 36%，对标 HIP conv split + l2norm（PR base 7a4c26b），只是实验，不推送" --id gdn8804
doom decide "按推荐；…；不推送" --gate spec --quote "按推荐，只是实验，不推送" -t gdn8804
doom set -t gdn8804 --why "spec 答复" "commands.bench=…/bench_front.py {wt:aiter-8804}" \
    "commands.correctness=bash …/correctness.sh {wt:aiter-8804}" 'gates.engage.log_patterns=["path=gdn_prefill_front"]'
git -C <repo> checkout -B pr-base 7a4c26b          # 冻结 PR 的 base
doom freeze -t gdn8804                              # 噪声底 ±0.06%
doom lane new pr -t gdn8804 && git -C <lane wt> reset --hard e10ec35   # lane = PR head
doom try -t gdn8804 --lane pr --idea "PR #8804 head" --expect 0.56
doom ms plan "采用 PR #8804" --expect 0.39 --lanes pr -t gdn8804 && doom decide "批准" --gate plan ...
doom ms prep --lane pr -t gdn8804                   # accepted +39.3% strong；逐 case 回退 1 个
doom decide "代决（实验）：接受…" --gate regress-M1 --default -t gdn8804
doom ms close ... && doom ms push                   # push 被拒绝（git.push=never）
doom learn && doom report --done && doom audit      # 审计通过
```

旧路径的 HIP 模块（`module_causal_conv1d_fwd_split_qkv`）需要 JIT 编译。我们先编一次，把 `.so` 放在 harness 目录里，bench 和正确性脚本会把它链接进每个 worktree，所以计时窗口里不会发生编译。

## 2. 逐 case 结果（单位 µs）

| case | base（冻结） | PR（base / r） | doom 实测 | PR 表格 |
|---|---|---|---|---|
| tp2_1x12000 | 304.7 | 193.5 | -37% | 323.1 → 195.3（-40%） |
| tp2_12000+4384 | 402.0 | 258.2 | -36% | 439.5 → 263.3（-40%） |
| tp2_8x1000 | 191.3 | 131.6 | -31% | 223.1 → 137.6（-38%） |
| tp2_8192+63x128 | 397.8 | 258.8 | -35% | 437.1 → 264.4（-40%） |
| tp2_12000+64x1 | 310.7 | 236.5 | -24% | 337.9 → 242.6（-28%） |
| tp2_12000+300x1 | 352.5 | 401.0 | **+14%** | 383.3 → 409.0（+7%） |
| tp1_1x12000 | 559.6 | 365.8 | -35% | 599.5 → 375.9（-37%） |
| tp1_8192+63x128 | 754.5 | 496.7 | -34% | 787.4 → 507.7（-36%） |

新 kernel 的绝对时间和 PR 表格一致，差距在 2% 以内。旧路径在我们的测法下更快，因为 GPU 频率保持在高位，所以每个 case 的收益比 PR 少 2–7 个百分点，1-token 那个 case 的回退也更大。

## 3. 关键发现：两档时间来自降频，不是地址布局

按 PR 的复现方法（每次调用前写 512 MB 清缓存）测时，同一 case 会在两档之间跳。例如 TP2 8×1000 有时是 136 µs，有时是 203 µs。PR 也提到过这个现象，并把它归因为“时间取决于 qkvz / 输出的地址布局”，TP4 也因此被排除。

我们逐步排除了这个解释：
1. 对同一组输入、同一个地址连续测两次，结果是 137 µs，接着又是 203 µs。所以快慢跟着时间变，不跟着地址变。
2. 用 `torch.cuda._sleep(20000)` 的耗时反推 GPU 频率：快档约 1680 MHz，慢档约 1045 MHz。慢档时连清缓存本身也从 151 µs 慢到 241 µs。
3. amd-smi 显示，只跑 memset 的循环里 GPU 频率约 1135 MHz、功耗约 450 W；只跑新 kernel 时是 1825 MHz、550 W。所以这不是功耗墙，而是电源管理把“访存为主”的负载降了频，状态切换还有滞后。
4. 清缓存后先跑一个 4096³ 的 GEMM，频率稳定在约 1685 MHz，12 次测量全部是 135 µs。

影响：
- 新 kernel 受 VALU 限制，对频率很敏感；旧路径受访存限制，几乎不受影响。所以按 memset 方法测出的 A/B 会随机偏向某一边。
- PR 排除 TP4 的理由（“时间取决于地址布局”）值得用 memset + GEMM 的方法重新测一遍。

## 4. 这次修正的 doom 问题

1. `ms prep` 现在会显示逐 case 比值和回退。这次几何平均是 accepted，但 1-token case 变慢的信息之前只藏在事件里。
2. 学习报告里，单个 case 的占位符以前会借用整体判定，渲染出“-12.1%（accepted, strong）”。现在任务有多个 case 时标“逐 case”或“逐 case 回退”。
3. serve 页面遇到逐 case 回退列表会抛 TypeError，已修复。
4. `ms plan` 被拒绝时，提示现在会列出真实原因（以前一律写成“低于噪声底”）。
5. doom-measure skill 补了“清缓存导致降频”的规则，并新增经验卡 `memset-evictor-downclocks-gfx`。

## 5. 下一步

- 1-token 序列的回退：每个序列每个 head 要占一个整 workgroup。可以把多个短序列打包进同一个 workgroup，或者由调用方在“短序列占多数”时回退到 HIP 路径。
- 用 memset + GEMM 的方法重测 TP4，确认能不能放开 probe。
