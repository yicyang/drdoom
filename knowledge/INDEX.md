# 经验卡索引

> 由 `doom kb check` 自动生成，不要手改。共 11 张（另有 0 张已作废）。

## technique（做法）

- ★★ [isa-fingerprint-engagement](cards/isa-fingerprint-engagement.md) — kernel 内部的改动（kernel 名不变）没有只在候选臂出现的日志；让 bench 打印被运行 kernel 的 ISA 指纹（完整指令直方图），lane 的 --engage 匹配改动增减的指令（gfx942 · any · measurement · kernel 级 doom 任务，改动在同一个 kernel 内（指令选择、舍入、打包、寄存器预算）；confirms 1）
- ★★ [pack-short-sequences-into-shared-workgroup](cards/pack-short-sequences-into-shared-workgroup.md) — varlen kernel 按 (head, 128-token chunk) 分 workgroup 时，1-token 序列让 15/16 的 token 组空转；改为每个 token 组取 8-token chunk 网格的一项，短序列共享 workgroup（gfx942 · aiter · kernel · GDN / conv 类 prefill kernel，batch 里有大量很短的序列（例如 MTP、续写的 1-token 请求）；confirms 1）
- ★★★ [sdma-ar-overlap-chunked-prefill](cards/sdma-ar-overlap-chunked-prefill.md) — TP2 prefill 的 all-reduce 是最大单项且 xGMI 已打满时，把 o_proj/out_proj 分块并用 SDMA 推给对端、逐块 add+norm+MoE 流水，比压缩通信（FP8 QR）收益更大且数值无损（gfx942 · sglang · comm-overlap · TP2 eager EXTEND prefill，batch token 数 ≥ 2048，chunks=4；confirms 2）

## dead-end（死路）

- ★★ [vperm-pack-after-valu-bound-is-flat](cards/vperm-pack-after-valu-bound-is-flat.md) — kernel 不再完全受 VALU 限制后，再减少打包指令（v_perm_b32 合并 bf16 舍入打包）只换来低于门槛的收益；先换瓶颈分析（访存 / 延迟）再继续抠指令（gfx942 · flydsl · kernel · 短 kernel 在连续几轮减少 VALU 指令之后，耗时不再随指令数按比例下降；confirms 1）

## pitfall（陷阱）

- ★★ [bench-quick-must-be-case-subset](cards/bench-quick-must-be-case-subset.md) — try --quick 的自测比值是拿 bench_quick 对冻结基线算的；bench_quick 只能取 case 子集，采样数、预热、清缓存必须和 bench 一样，否则自测会给出虚假的大收益（gfx942 · any · measurement · 几十 µs 量级的短 kernel，任何 doom kernel / layer 任务；confirms 1）
- ★★★ [confirm-the-dispatched-path-before-sweeping](cards/confirm-the-dispatched-path-before-sweeping.md) — 按 shape/M 分桶调参或改默认配置前，先确认改动真的被执行：冻结的默认值、命中复制出的旧路径、未重编译的二进制都会让参数扫描“全部持平”（gfx942/gfx950 · any · measurement · 调优表、launch 配置、环境变量开关、JIT 缓存的 kernel；confirms 2）
- ★★ [flydsl-no-automatic-fma](cards/flydsl-no-automatic-fma.md) — FlyDSL 不会把 `acc + a * b` 自动合成 FMA，SLP 会把它向量化成 v_pk_mul_f32 + v_pk_add_f32；VALU 密集的 kernel 显式写 fx.math.fma，并用 doom hw isa 确认 v_pk_fma_f32 出现（gfx942 · aiter · kernel · FlyDSL 写的 VALU 密集 kernel（conv、norm、逐元素激活）；confirms 1）
- ★★ [keep-operand-entropy-in-controls](cards/keep-operand-entropy-in-controls.md) — 功耗墙下 GPU 的耗时随数据变化：上界 oracle 或对照实验把操作数换成常数图样，二进制不变也会测出假收益；只改被测因素，数值分布保持和真实输入一致（gfx950 · any · measurement · 功耗受限的 Instinct 卡（MI355X 实测；MI308X 同为功耗受限型号，未验证）；confirms 1）
- ★★★ [memset-evictor-downclocks-gfx](cards/memset-evictor-downclocks-gfx.md) — 冷缓存 bench 只用大块 memset 清缓存时，MI308X 会按“访存为主”降 GFX 频率，VALU 密集的 kernel 随机慢约 1.5×；清缓存后跑一个 GEMM 再计时（gfx942 · aiter · measurement · kernel 级冷缓存 bench（每次调用前写数百 MB），被测 kernel 受 VALU 限制；confirms 3）
- ★★ [split-workgroup-when-fixed-cost-dominates](cards/split-workgroup-when-fixed-cost-dominates.md) — 小 batch 的 kernel 只到带宽一半时，不要先假设是并行度不足而把一个工作单元拆给多个 WG；每 WG 的固定串行开销占主导时，拆分只会放大开销（gfx942 · aiter · kernel · 每个 WG 有较重的前置工作（conv、norm、规约、barrier、原子计数），小 batch decode；confirms 1）
- ★★ [verify-engagement-not-assumption](cards/verify-engagement-not-assumption.md) — 不要凭“这个优化只对 prefill / 大 batch 生效”的推断判断它在某个 workload 上不触发；decode 型 workload 的 prefill 批也会命中，用日志证据说话（gfx942 · sglang · comm-overlap · serving 级、并发 ≥ 16、ISL ≈ 1K 的 decode 型 workload；confirms 1）
