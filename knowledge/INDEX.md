# 经验卡索引

> 由 `doom kb check` 自动生成，不要手改。共 19 张（另有 0 张已作废）。

## technique（做法）

- ★★ [coalesce-prefill-by-running-ratio](cards/coalesce-prefill-by-running-ratio.md) — decode 频繁被零散 prefill 打断时，按“等待数 / 运行数”达到比例再合批 prefill，并限制最多延后的轮数，可换吞吐，代价是 TTFT 上升（gfx942 · sglang · sched · 固定并发、共享前缀较多、吞吐优先的 serving（并发约 14，长输入短输出）；confirms 1）
- ★★ [fuse-producer-with-norm-to-skip-memory-roundtrip](cards/fuse-producer-with-norm-to-skip-memory-roundtrip.md) — 前一个 kernel 写回 HBM、紧接着的 split 和 L2 norm 又读回时，把它们融合成一次 launch，在寄存器里完成规约，几何平均快约 39%（gfx942 · aiter · kernel · GDN prefill front 一类的短链路（conv → split → q/k L2 norm），中间结果只被下一步使用一次；confirms 1）
- ★★ [isa-fingerprint-engagement](cards/isa-fingerprint-engagement.md) — kernel 内部的改动（kernel 名不变）没有只在候选臂出现的日志；让 bench 打印被运行 kernel 的 ISA 指纹（完整指令直方图），lane 的 --engage 匹配改动增减的指令（gfx942 · any · measurement · kernel 级 doom 任务，改动在同一个 kernel 内（指令选择、舍入、打包、寄存器预算）；confirms 1）
- ★★ [pack-short-sequences-into-shared-workgroup](cards/pack-short-sequences-into-shared-workgroup.md) — varlen kernel 按 (head, 128-token chunk) 分 workgroup 时，1-token 序列让 15/16 的 token 组空转；改为每个 token 组取 8-token chunk 网格的一项，短序列共享 workgroup（gfx942 · aiter · kernel · GDN / conv 类 prefill kernel，batch 里有大量很短的序列（例如 MTP、续写的 1-token 请求）；confirms 1）
- ★★★ [sdma-ar-overlap-chunked-prefill](cards/sdma-ar-overlap-chunked-prefill.md) — TP2 prefill 的 all-reduce 是最大单项且 xGMI 已打满时，把 o_proj/out_proj 分块并用 SDMA 推给对端、逐块 add+norm+MoE 流水，比压缩通信（FP8 QR）收益更大且数值无损（gfx942 · sglang · comm-overlap · TP2 eager EXTEND prefill，batch token 数 ≥ 2048，chunks=4；confirms 2）

## dead-end（死路）

- ★★★ [forcing-four-waves-per-simd-costs-more-than-it-saves](cards/forcing-four-waves-per-simd-costs-more-than-it-saves.md) — 用 waves_per_eu=4 强行压低 VGPR 来换占用率，在已经接近 VGPR 上限的 kernel 上会变慢：要么溢出，要么多出 VALU 指令（gfx942 · any · kernel · 单线程寄存器用量本来就高（约 130 个以上 VGPR）、VALU 或 workgroup 固定开销占主导的 kernel；confirms 2）
- ★★ [kernel-table-gain-below-end-to-end-resolution](cards/kernel-table-gain-below-end-to-end-resolution.md) — 单个 kernel 快 15-47% 不代表端到端能测出来：先用“占比 × 提速”估端到端收益，低于噪声的两倍就不要单独立项做 serving 验收（gfx942 · sglang · tuning · serving 级噪声约 1-2%，而被调优的 GEMM 只占一小部分时间；confirms 1）
- ★★ [splitting-moe-to-hide-comm-rereads-weights](cards/splitting-moe-to-hide-comm-rereads-weights.md) — 为了掩盖 reduce-scatter 把整段 MoE 拆成两半，每半都要重读全部专家权重，重读开销抵消了藏起来的传输时间，没有净收益（gfx942 · sglang · comm-overlap · TP2、每层激活大部分专家的 prefill；拆分维度是 token 或目的块，而不是专家；confirms 1）
- ★★ [vperm-pack-after-valu-bound-is-flat](cards/vperm-pack-after-valu-bound-is-flat.md) — kernel 不再完全受 VALU 限制后，再减少打包指令（v_perm_b32 合并 bf16 舍入打包）只换来低于门槛的收益；先换瓶颈分析（访存 / 延迟）再继续抠指令（gfx942 · flydsl · kernel · 短 kernel 在连续几轮减少 VALU 指令之后，耗时不再随指令数按比例下降；confirms 1）

## measurement（测量）

- ★★ [non-temporal-policy-for-streamed-state](cards/non-temporal-policy-for-streamed-state.md) — 只读一次、只写一次的大块状态（如 GDN state），load 和 store 都用 non-temporal 缓存策略最好；其他组合慢 1-9%（gfx942 · aiter · kernel · 每次调用流过整块状态、几乎没有缓存复用的 kernel；大 batch 已接近 HBM 带宽；confirms 1）

## pitfall（陷阱）

- ★★ [bench-quick-must-be-case-subset](cards/bench-quick-must-be-case-subset.md) — try --quick 的自测比值是拿 bench_quick 对冻结基线算的；bench_quick 只能取 case 子集，采样数、预热、清缓存必须和 bench 一样，否则自测会给出虚假的大收益（gfx942 · any · measurement · 几十 µs 量级的短 kernel，任何 doom kernel / layer 任务；confirms 1）
- ★★★ [confirm-the-dispatched-path-before-sweeping](cards/confirm-the-dispatched-path-before-sweeping.md) — 按 shape/M 分桶调参或改默认配置前，先确认改动真的被执行：冻结的默认值、命中复制出的旧路径、未重编译的二进制都会让参数扫描“全部持平”（gfx942/gfx950 · any · measurement · 调优表、launch 配置、环境变量开关、JIT 缓存的 kernel；confirms 2）
- ★★ [flydsl-no-automatic-fma](cards/flydsl-no-automatic-fma.md) — FlyDSL 不会把 `acc + a * b` 自动合成 FMA，SLP 会把它向量化成 v_pk_mul_f32 + v_pk_add_f32；VALU 密集的 kernel 显式写 fx.math.fma，并用 doom hw isa 确认 v_pk_fma_f32 出现（gfx942 · aiter · kernel · FlyDSL 写的 VALU 密集 kernel（conv、norm、逐元素激活）；confirms 1）
- ★★ [keep-operand-entropy-in-controls](cards/keep-operand-entropy-in-controls.md) — 功耗墙下 GPU 的耗时随数据变化：上界 oracle 或对照实验把操作数换成常数图样，二进制不变也会测出假收益；只改被测因素，数值分布保持和真实输入一致（gfx950 · any · measurement · 功耗受限的 Instinct 卡（MI355X 实测；MI308X 同为功耗受限型号，未验证）；confirms 1）
- ★★★ [memset-evictor-downclocks-gfx](cards/memset-evictor-downclocks-gfx.md) — 冷缓存 bench 只用大块 memset 清缓存时，MI308X 会按“访存为主”降 GFX 频率，VALU 密集的 kernel 随机慢约 1.5×；清缓存后跑一个 GEMM 再计时（gfx942 · aiter · measurement · kernel 级冷缓存 bench（每次调用前写数百 MB），被测 kernel 受 VALU 限制；confirms 3）
- ★★★ [prewarm-each-arms-jit-cache-before-measuring](cards/prewarm-each-arms-jit-cache-before-measuring.md) — 每条 lane 的 JIT 缓存是隔离的，新臂第一次跑会在测量窗口内编译，单元作废重来；冻结和验收前，先用完整 workload 把每个臂各预热一遍（gfx942 · any · measurement · 用 aiter / FlyDSL / Triton 等运行时编译的 serving 或 step 级 bench，单个单元要跑好几分钟；confirms 2）
- ★★ [split-workgroup-when-fixed-cost-dominates](cards/split-workgroup-when-fixed-cost-dominates.md) — 小 batch 的 kernel 只到带宽一半时，不要先假设是并行度不足而把一个工作单元拆给多个 WG；每 WG 的固定串行开销占主导时，拆分只会放大开销（gfx942 · aiter · kernel · 每个 WG 有较重的前置工作（conv、norm、规约、barrier、原子计数），小 batch decode；confirms 1）
- ★★ [tune-gemm-tables-by-bucket-not-by-power-of-two](cards/tune-gemm-tables-by-bucket-not-by-power-of-two.md) — prefill 的 M 是任意值，GEMM 调优表只按 2 的幂取键，会让落在键之间的 M 用错配置，最多慢 49%；应按桶选优并在随机 M 上复测（gfx942 · aiter · tuning · M 随请求长度变化的 prefill GEMM，表按 padding 后的 M 查找；confirms 1）
- ★★ [verify-engagement-not-assumption](cards/verify-engagement-not-assumption.md) — 不要凭“这个优化只对 prefill / 大 batch 生效”的推断判断它在某个 workload 上不触发；decode 型 workload 的 prefill 批也会命中，用日志证据说话（gfx942 · sglang · comm-overlap · serving 级、并发 ≥ 16、ISL ≈ 1K 的 decode 型 workload；confirms 1）
