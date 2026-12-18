# 实例：用 doom 在 aiter PR #8804 之上继续优化 GDN prefill front

基线是 [ROCm/aiter#8804](https://github.com/ROCm/aiter/pull/8804) 的 head（e10ec35）。环境：MI308X，FlyDSL 0.5.5，只做实验、不推送。这次实验有两个目的：继续把 kernel 做快，同时找出并修掉 doomsday 自己的问题。

## 结论

- 3 个里程碑全部 accepted（strong）。相对 PR head，**直接累计验收 +18.2%（strong）**，超过 +11.1% 的目标（延迟降 10%）。
- 8 个 case 全部变快：长序列 case 延迟降 9–10%，短序列 case 降 17–43%。
- 原来唯一比 HIP 旧路径慢的 case（12000+300×1），现在比旧路径快 34%。
- 正确性：PR 原有的 90 个测试，加新增的 24 个“打包与不打包逐位相等”测试，共 114 个，全部通过。新测试做过负对照：故意改坏后 24 个全部失败。
- 一共发现并修复了 doomsday 的 12 个问题（见第 4 节），测试从 187 个增加到 195 个。

| case | HIP 旧路径 | PR head | 本次 M3 | 相对 PR | 相对 HIP 旧路径 |
|---|---|---|---|---|---|
| tp2_1x12000 | 304.7 | 192.2 | 174.6 | -9% | -43% |
| tp2_12000+4384 | 402.0 | 258.0 | 233.8 | -9% | -42% |
| tp2_8x1000 | 191.3 | 135.3 | 122.9 | -9% | -36% |
| tp2_8192+63x128 | 397.8 | 259.1 | 236.4 | -9% | -41% |
| tp2_12000+64x1 | 310.7 | 240.2 | 199.5 | -17% | -36% |
| tp2_12000+300x1 | 352.5 | 410.5 | 234.3 | **-43%** | **-34%** |
| tp1_1x12000 | 559.6 | 368.3 | 331.7 | -10% | -41% |
| tp1_8192+63x128 | 754.5 | 499.9 | 450.5 | -10% | -40% |

单位都是 µs，冷缓存（清缓存后先跑一个 GEMM，让 GPU 频率稳定）。“相对 PR”一列来自 doom 三臂验收里 F 对 C 的逐 case 中位数，“HIP 旧路径”一列来自 gdn8804 任务的冻结值。

## 1. 里程碑

| 里程碑 | 改动 | 官方验收 | 机制（ISA 指纹） |
|---|---|---|---|
| M1 | 短序列打包：每个 16-lane token 组取 8-token chunk 网格的一项，多个短序列共享一个 workgroup；按 host 侧长度估算，能省至少 25% 的 workgroup 时才启用 | +7.7%，strong；300×1 的 case +62%，长序列 case 不变 | 新 kernel `_pk`，VGPR 154 |
| M2 | L2 norm 用 rsqrt(afn) 代替精确 sqrt 加除法 | +2.7%，strong，8 个 case 全部 +2.2–3.2% | `v_div_scale_f32` 16→0，VALU 1942→1734 |
| M3 | conv 的 4 个 tap 和平方和显式用 FMA；rsqrt 直接用 `v_rsq_f32` | +6.9%，strong，8 个 case 全部 +5.6–7.7% | `v_pk_fma_f32` 0→96，VALU 1734→1536，VGPR 148→146 |
| M4（撤回） | bf16 舍入后用 `v_perm_b32` 打包 | flat：+1.8%，噪声 ±0.10%，6/6 同向，低于 2% 门槛 | VALU 1536→1454，VGPR 146→138 |
| 死路 | `waves_per_eu=4` | 自测 -7% 到 -8% | VGPR 128，但 VALU 增到 1510 |

最终改动见 [front8804-M1-M3.diff](front8804-M1-M3.diff)，撤回的 M4 见 [perm-dropped-M4.diff](perm-dropped-M4.diff)。报告：[REPORT.md](REPORT.md)、[LEARN-R1.md](LEARN-R1.md)。

## 2. 怎么跑的

```bash
doom prompt "在 /root/workspace/.doomsday/exp/aiter-8804 里继续优化 aiter PR#8804 的 GDN prefill front kernel（gfx942，MI308X），kernel 延迟再降 10%，对标 PR 当前版本 e10ec35，只是实验，不推送" --id front8804
doom kb search ...                     # 开工前检索经验卡（这一步现在已经并入 spec 第 6 部分）
doom decide ... --gate spec && doom set ... && doom freeze           # 基线 = PR head，噪声底 ±0.07%
doom lane new pack --engage 'gdn_prefill_front\S*_pk'               # 证据：只有打包路径才有 _pk kernel
doom try --lane pack --quick ...       # 自测 +16.6%（快速子集）
doom ms plan ... && doom ms prep --lane pack && doom ms close ...    # M1
doom lane new rsq2 --base latest ...   # M2：kernel 名不变，用 ISA 指纹作证据
doom lane new fma --base latest --engage 'ISA kernel=gdn_prefill_front\S* .*v_pk_fma_f32=[1-9]'   # M3
doom ms drop --why "真实但低于门槛..." # M4
doom learn && doom report --done && doom audit
```

bench 沿用 gdn8804 那次的 [bench_front.py](bench_front.py)，这次加了 ISA 指纹：跑完后从 launcher 的编译产物里取出 code object，打印每个 kernel 的指令统计。[isa_stats.py](isa_stats.py) 是实验时的初版，后来并入了 doom，成为 `doom hw isa` 和 `doom.hw.isa`。

## 3. 关于 kernel 本身的发现

- PR 版本受 VALU 限制，三处浪费都能从 ISA 直方图看出来：
  1. 1-token 序列独占一个 workgroup，15/16 的线程空转；
  2. `1/sqrt` 被编成精确 sqrt 加除法序列；
  3. FlyDSL 不会把 `acc + a*b` 合成 FMA，SLP 把它向量化成打包乘加打包加。
- 指令数继续下降之后（M4），耗时已经不再按比例下降，kernel 不再完全受 VALU 限制。下一步可以分析访存和延迟，例如每 8 个 token 要多读 3 行 halo，或者调整每个线程负责的 token 数，同时保持 128-token 的 metadata 约定。

## 4. 这次发现并修复的 doomsday 问题

| # | 问题 | 怎么暴露的 | 修复 |
|---|---|---|---|
| 1 | 测量契约只哈希命令字符串，命令引用的 bench 脚本改了也察觉不到 | 改 bench 后重新冻结，契约哈希没变 | freeze 时记录命令里按绝对路径引用的文件的 sha256，改动后拒绝，要求重新冻结（旧冻结记录跳过检查） |
| 2 | `doom lane set --engage` 被静默忽略 | 设了规则，gate 仍说“没有证据规则” | `lane_set` 支持 `engage`，并写进事件 |
| 3 | kernel 内部改动（kernel 名不变）没有任何取证手段 | M2（rsqrt）验收被 engage=unvalidated 卡住 | 新增 `doom hw isa` 和 `doom.hw.isa`：从 code object、FlyDSL 缓存或 MLIR 里提取 ISA，输出指令直方图和 VGPR |
| 4 | gate 失败后受重测上限限制，没法补证据 | M2 已用满 2 次判定 | 新增 `doom ms regate`：从已记录的单元日志重评 engage，先核对 sha256，不重测、不改判定 |
| 5 | 没有证据规则也照样跑完 10 分钟的验收，最后才被 gate 拦下 | M2 第一次验收 | prep 开跑前按 gate 要求矩阵检查，不满足就直接拒绝并给出做法 |
| 6 | `try` 不用 lane 级的证据规则，也不报告是否匹配 | rsq2 自测时没有任何提示 | `try` 会应用 lane 的规则，输出 `engage_hits`，没匹配到时给出警告 |
| 7 | spec 不列相关经验卡（RSI P1） | 开工前只能手动 `kb search` | spec 增加第 6 部分“相关经验”：按卡片的 `applies`（架构、类别、框架）过滤，pitfall 排前，记 `kb.suggested` 事件 |
| 8 | 偏离检测只做子串匹配，措辞不同就被误判为偏离 | M3 被挂了偏离 gate | 改为词元重叠系数 ≥ 0.6 |
| 9 | `ms prep` 不显示逐 case 回退；多 case 时占位符借用整体判定；serve 页面遇到回退列表会崩 | gdn8804 那次 | 已修（上一轮） |
| 10 | 指纹只输出固定的几种指令，新 lane 找不到可匹配的指令 | M4（`v_perm_b32` 不在列表里） | `doom hw isa` 默认输出完整直方图 |
| 11 | “真实但低于门槛”的 flat 没有下一步建议 | M4：+1.8%，6/6 同向，噪声 ±0.10% | prep 和 `doom next` 给出两条正路：撤回后合并验收，或者事前记一次球门变动 |
| 12 | 报告把**已撤回计划**的累计验收当成任务累计（显示 +20.4%，实际是 +18.2%） | M4 撤回后生成报告 | 累计数字只取已关闭里程碑对应的验收 |

skill 也同步更新了：编排 skill 增加“读 spec 第 6 部分”“lane 建好就设证据规则”“用 regate 补证据”；measure skill 增加“kernel 内部改动用 ISA 指纹取证”“命令引用的文件会进契约”。新增 3 张经验卡：`pack-short-sequences-into-shared-workgroup`、`flydsl-no-automatic-fma`、`isa-fingerprint-engagement`；`memset-evictor-downclocks-gfx` 的确认次数加一。
