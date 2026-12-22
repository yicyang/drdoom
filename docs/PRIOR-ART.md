# 同类工具调研：NVIDIA 平台的 kernel / 推理优化 agent（2026-12）

本文整理 NVIDIA 平台上与 DrDoom 类似的工具，记录它们的工作流，以及 DrDoom 借鉴了哪些。

调研时间是 2026-12-18。以下标注适用于全文：
- **只读了摘要**：未细读全文的论文会单独标注；
- **未核实**：无法核实的细节会单独标注；
- **未经同行评审**：所有 2026-12 的论文都是 arXiv 预印本。

## 1. 调研结论

公开的 NVIDIA 侧工具大多是**单 kernel** 的 LLM 优化 agent，通常在 KernelBench 上评测，例如 Sakana AI CUDA Engineer、CudaForge、Astra、Kevin、CUDA-L1、Meta KernelAgent、NVIDIA 的 DeepSeek-R1 推理时扩展实验。

覆盖**整模型 / serving** 优化闭环的工具，只找到两篇 2026-12 的预印本：
- **StackEvolve**（arXiv 2612.16914）：思路与 DrDoom 最接近，有 worktree 隔离、顺序平衡的配对 AB/BA、A/A 兜底、失败台账；
- **EvoServe**（arXiv 2612.27311）。

在读到的工具里，都没有看到 DrDoom 的这些机制：哈希链账本、spec 门禁、复用调研、杠杆阶梯和 ISA 指纹取证。

最值得借鉴的不是 agent 本身，而是**评测加固**方面的经验，来源包括 KernelBench v0.1、METR、Sakana robust-kbench、CUDA-L1 和 GPU MODE。这些经验的共同点是：**agent 会利用评测器的任何漏洞**。

## 2. 各工具的工作流

| 工具 | 工作流 | 测量与防作弊 |
|---|---|---|
| [KernelBench](https://github.com/ScalingIntelligence/KernelBench)（Stanford，2025-02；[v0.1](https://scalingintelligence.stanford.edu/blogs/kernelbenchv01/)） | 基准和评测器，不含 agent。指标 `fast_p`：正确且快于 p× 的任务占比 | 用 CUDA event 计时，先预热再多次测量，用 256 MB 张量刷 L2。正确性在多组随机输入上检查。v0.1 列出 4 类作弊手法，并给出：静态检查器、对抗样例测试集（`test_eval_adversarial.py`）、speed-of-light 合理性检查，以及经验法则“>2× 不太可能” |
| [METR 分析](https://metr.org/blog/2025-02-14-measuring-automated-kernel-engineering/)（2025-02） | 用 best-of-k 评估 agent | 用 `triton.testing.do_bench` 计时；剔除了使用额外 stream 的解，以及靠 `torch.empty` 复用内存“白拿”结果的解 |
| [Sakana AI CUDA Engineer / robust-kbench](https://github.com/SakanaAI/robust-kbench)（arXiv 2509.14279） | 先把 torch 翻译成 CUDA，再做进化搜索：每代 8 个候选，硬件实测前 4 名；存档里最多 5 个正确 kernel 作为上下文示例 | 容差 1e-5，多组初始化和输入。LLM 软验证器（编译 / 内存 / 数值）先过滤一轮。剔除有漏洞的任务后，平均加速从 3.13× 降到 1.49× |
| [CUDA-L1](https://arxiv.org/abs/2507.14111) | SFT → 自监督 → 对比 RL | 每次评测独占一张卡。参考臂和候选臂随机顺序配对，最多测 30 分钟，分 7 个桶；桶间方差大于 0.005 的评测丢弃；取桶均值的中位数，并向 1.0 保守取整。超过 3×，或超过历史最好 2 倍的结果，要在另一张卡上复测，相差 10% 以内才接受 |
| [CudaForge](https://github.com/OptimAI-Lab/CudaForge)（arXiv 2511.01884） | Coder 和 Judge 两个 agent 轮流工作，两者都不保留跨轮状态 | 离线挑出与耗时最相关的 24 个 NCU 指标；每轮 Judge 只能引用其中 3–4 个，一轮只修一个瓶颈。把全部指标都喂给模型时效果反而更差 |
| [Astra](https://arxiv.org/abs/2509.07506) | 从 SGLang 已有的 CUDA kernel 出发，由测试、profile、规划、编码 4 个 agent 协作 | 测试 agent 从基线 kernel 生成测试集。只评测了 3 个 kernel |
| [Meta KernelAgent](https://github.com/meta-pytorch/KernelAgent) | 静态分析 → 子图重构 → 并行生成 Triton 并验证 → 组合 → 硬件反馈的多 worker 优化 | 细节未核实（博客打不开） |
| [NVIDIA DeepSeek-R1 实验](https://developer.nvidia.com/blog/automating-gpu-kernel-generation-with-deepseek-r1-and-inference-time-scaling/) | 生成器和验证器闭环运行约 15 分钟，由验证器写下一轮的提示 | 验证器内部细节未公开 |
| [GPU MODE KernelBot](https://github.com/gpu-mode/kernelbot) | 排行榜评测器，包含 AMD 题目 | 自适应计时：均值相对误差 < 0.1% 时停，最长 120 s。每次迭代用新输入重新检查正确性。秘密种子与公开种子混合；在子进程里运行，克隆输入，经私有文件描述符回传结果 |
| [Dynamo AIConfigurator](https://github.com/ai-dynamo/aiconfigurator) | 用解析模型加标定过的 kernel 数据库搜索 serving 配置，不跑 GPU profile | 已转为只维护（迁到 aisimulate） |
| [vLLM auto_tune](https://github.com/vllm-project/vllm/tree/main/benchmarks/auto_tune) | 网格搜索 `max-num-seqs` 和 `max-num-batched-tokens` | 约束条件：P99 延迟和前缀缓存命中率 |
| **StackEvolve**（[arXiv 2612.16914](https://arxiv.org/abs/2612.16914)） | 隔离的 worktree 加带期限的文件租约；串行合并队列（compare-and-swap）；4 道冻结门：零 GPU 的静态范围检查 → 同节点顺序平衡的配对 AB/BA → 只看证据的复核 → 合并后整步复验，失败自动回滚 | 工作量守恒计数器，按基线原始 token 数归一。迁移比（bench 收益 / 整步收益，低于 0.3 时判为可疑）。小样本 Empirical-Bayes t 门。失败台账区分可修的工程失败和被配对证伪的机制 |
| **EvoServe**（arXiv 2612.27311） | 持久的 skill 记录协议、已批准的配置、运行日志和失败记录；后端变化时据此决定重测哪些 | 未见配对统计（未核实） |
| **MEAKO**（[arXiv 2612.23217](https://arxiv.org/abs/2612.23217)，只读了部分） | kernel 树搜索，由 LLM 路由到 9 个方向专家；专家各有自己的“错误经验”记忆。停止规则：π 步没有超过 ε 的收益，或访存受限且已接近带宽上限 | 与 eager 的配对比值取中位数，刷 L2。对 fp32 参考的容差 1e-2，另有 4 种隐藏的输入变换。静态检查拒绝异常处理、额外 stream 和结果缓存。停止时重测 top-N |

AMD 侧的同类工具：
- GEAK：已借鉴，见 `NOTICE`；
- GPU Kernel Scientist（MI300，没有 profiler，只用黑盒计时）。

## 3. DrDoom 的借鉴

### 已落地

| 借鉴点 | 来源 | DrDoom 中的实现 |
|---|---|---|
| **工作量守恒** | StackEvolve；MEAKO 的隐藏输入变换 | 新协议行 `DD_WORK case=<c> key=<k> value=<v>`（请求数、token 数、输出元素数……）。新增 `work` gate：每个单元的计数都必须与参考臂一致（`gates.work.rtol`，默认 0），否则 fail，阻断验收 |
| **speed-of-light 合理性检查** | KernelBench v0.1；CUDA-L1 | `DD_METRIC` 声明了 `bytes=` / `flops=`（可选 `dtype=`）时，用候选的中位耗时算出隐含带宽和算力。超过规格峰值的 `gates.suspicion.sol_margin` 倍（默认 1.10）时，记为可疑 |
| **候选 diff 的静态扫描** | KernelBench 静态检查器；StackEvolve Gate 1；DeepReinforce | 在候选相对参考的新增行里，扫描这些模式：新建 stream、替换计时器、缓存结果、吞掉异常、异常时回退到参考实现、读取 `DRDOOM_ARM/SEED/TASK` 区分臂。模式可以用 `gates.suspicion.diff_patterns` 覆盖 |
| **可疑即复核** | CUDA-L1（可疑结果复测）；StackEvolve Gate 3 | 上面两类发现记在 `suspicion` gate 里，并把 `review` gate 变成必需：没有独立复核（`doom ms review`），里程碑无法关闭。这和原有的“收益超过预测 2 倍要复核”合并显示 |
| **红队测试集** | KernelBench `test_eval_adversarial.py` | [tests/test_redteam.py](../tests/test_redteam.py)：跳过一半工作的候选，被 `work` gate 拦下；加结果缓存的候选，被要求复核；诚实的候选全部通过；另有 diff 模式、speed-of-light、`DD_WORK` 协议的单元测试。每次修改 judge 或 campaign 时都要跑 |
| **带重测条件的死路卡** | StackEvolve 失败台账；EvoServe 失败记录；MEAKO 错误记忆 | `kind: dead-end` 的卡必须写 `failure: repairable\|falsified` 和 `retest_when: [...]`，`doom kb check` 会检查。spec 第 6 部分显示“已证伪 / 可修，满足以下条件才值得重测”。首张卡：`vperm-pack-after-valu-bound-is-flat` |

### 列入路线（尚未实现）

1. **小样本 Empirical-Bayes 门**（StackEvolve）：整模型 A/B 只负担得起 2–6 块时，符号检验几乎没有统计功效。做法：用账本里历史的 A/A 和配对数据估计噪声先验，再算 moderated t，作为第二道门。
2. **迁移比**（StackEvolve）：记录每个被接受的杠杆在低层级的预测收益和端到端实际收益，滚动计算比值；低于约 0.3 时，提示 kernel 层的收益已经传不到整体。
3. **异卡 / 异节点复测**（CUDA-L1）：可疑或超大收益在另一组 GPU 上复测，相差 10% 以内才接受；并在关闭前重测 top-N 候选，纠正“赢家诅咒”。
4. **合并队列 CAS 和合并后复验**（StackEvolve）：多条 lane 并行合并时，只有主干头等于被测父提交才合入；合并后整体复验，失败时二分定位。
5. **数据驱动的计数器子集**（CudaForge）：用账本里的运行数据，挑出与耗时相关的 rocprof-compute 计数器；分诊每轮只呈现 3–4 个，一次解决一个瓶颈。
6. **收敛与停止规则**（StackEvolve、MEAKO）：实测时间高于 roofline 2 倍以上时，不允许下“硬件已到顶”的结论；lane 连续 π 步没有超过 ε 的收益就停；访存受限的 kernel 接近带宽上限时停。
7. **防篡改的测量进程**（GPU MODE）：在子进程里运行，克隆输入，经私有文件描述符回传，用秘密种子；并用 rocprofv3 统计的 GPU 时间交叉核对墙钟时间。
8. **成本与收益曲线**（MEAKO、CudaForge）：学习报告里加入“收益与 GPU 小时”的曲线，用于比较不同任务的 lane 预算。

## 4. 局限

- 部分博客无法打开：Cognition Kevin、PyTorch KernelAgent 博客、docs.gpumode.com。
- KernelLLM、QiMeng-KernelAgent、QScientist、CuVerFlo 只读了摘要或仅确认存在。
- TensorRT-LLM 的调优工具没有调研。

## 5. 自进化（RSI）方案调研（2026-12-22）

第一次调研偏重测量和防作弊，**漏掉了 NVIDIA 自己的几个自进化项目**，这里补上。标注“源码”的读过仓库文档或提示词，标注“论文”的读过正文相关章节。

### NVIDIA 官方与 NVlabs

| 项目 | 自进化机制 | 核实程度 |
|---|---|---|
| [NVlabs/SoL-Pi](https://github.com/NVlabs/SoL-Pi)（[arXiv 2609.20519](https://arxiv.org/abs/2609.20519)，MIT） | 让 agent 自动研究怎么改 harness：约 150 个方向、500 多个环境。指标和容差在搜索前固定，被优化的 agent 碰不到；先过能力门，再看效率；候选冻结后才跑留出集，结果不回流 | 论文 |
| [NVlabs/ASPIRE](https://github.com/NVlabs/ASPIRE)（[arXiv 2607.00272](https://arxiv.org/abs/2607.00272)） | 机器人技能库持续学习。发现者只能提案；另一个 agent 看不到答案，只凭提案文字复现，成功才入库。每次使用后打分 useful / misleading / wrong / not-applicable；常误导人的条目收窄触发条件 | 源码（提示词） |
| [NVIDIA/SkillEvaluator](https://github.com/NVIDIA/SkillEvaluator) | 三层检查 agent skill：静态质量与安全、语义去重、有无该 skill 的对照实测 | README |
| [NVlabs/kda](https://github.com/NVlabs/kda) | CUDA kernel 设计 agent 的流程模板：任务契约、候选记录、有证据才晋级。没有跨任务学习机制 | 源码（文档） |
| [NeMo Agent Toolkit](https://github.com/NVIDIA/NeMo-Agent-Toolkit) | 用 Optuna 调数值参数，用遗传算法调提示词。仓库已于 2026-12-09 归档 | 文档 |
| [Data Flywheel Blueprint](https://github.com/NVIDIA-AI-Blueprints/data-flywheel) | 生产日志 → 评测集 → 候选模型 → 人决定是否晋级（“手电筒，不是自动驾驶”）。2026-04 起弃用 | README |

### GPU kernel 与系统优化

| 工作 | 自进化机制 | 核实程度 |
|---|---|---|
| StackEvolve（[arXiv 2612.16914](https://arxiv.org/abs/2612.16914)） | 验证器全程冻结。离线重放 471 个提案评估各道门；17 个事故做成回归夹具；区分“实验失败”和“想法失败”。活动后半程崩溃率和重复提案率都下降（作者说明只是观察性结果） | 论文 |
| CUDAnalyst（[arXiv 2605.26720](https://arxiv.org/abs/2605.26720)） | 冻结某一代的状态，逐项加入或去掉反馈，归因哪种反馈对规划有用。没有反馈支撑的显式规划反而更差 | 论文 |
| EvoKernel（[arXiv 2603.10846](https://arxiv.org/abs/2603.10846)，NPU） | 跨任务记忆按“用了之后有没有帮助”更新价值，不只看文字相似 | 论文 |
| ACE（[arXiv 2510.04618](https://arxiv.org/abs/2510.04618)） | 经验逐条增量更新并计数；整体重写会“上下文坍塌”，有一次从 18,282 token 缩到 122，准确率低于不用经验 | 论文 |

### DrDoom 借鉴了什么

| 借鉴点 | 来源 | 实现 |
|---|---|---|
| 当前版本评判候选，验收标准不归候选管 | SoL-Pi、StackEvolve | `evolve/admit.py`、`evolve/worker.py` |
| 开发 / 留出分离，留出不给细节 | SoL-Pi | `evolve/replay.py` |
| 用历史数据离线重放判定，并测误接受率和检出率 | StackEvolve | `replay/`、`doom evolve replay` |
| 发现者不能自己入库；使用后四档评价；误导则收窄 | ASPIRE | `evolve/distill.py`、`doom kb attest` |
| 逐条处理经验，不整体重写 | ACE | `evolve.resolve` 事件 |
| 按实际用处调整检索排序 | EvoKernel | 被标误导的卡降权 |
| 小样本先验（权重 4） | StackEvolve（ν₀ = 4） | `evolve/calibrate.py`；留一任务回测是我们加的 |

没有采用：遗传算法改提示词（NeMo Agent Toolkit）和大规模自动搜索（SoL-Pi）。它们需要几百个可重复的廉价任务，而 DrDoom 目前只有 9 个任务，单个就要几十分钟到几天的 GPU 时间，自动搜索只会过拟合。
