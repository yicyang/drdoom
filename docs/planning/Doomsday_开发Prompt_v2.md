# Doomsday 开发 Prompt（v2 定稿）

> 用法：在开发设备上（装有 ROCm 和 AMD Instinct GPU 的 Linux 机器；当前开发机是 8× MI308X、ROCm 7.14、Python 3.10）打开 Claude Code 或 Copilot CLI，把「===== PROMPT 开始 =====」到「===== PROMPT 结束 =====」之间的全部内容作为第一条消息发给 agent。
>
> v2 相对初稿（`Doomday_开发Prompt.md`）的修改和理由见同目录的 `Doomsday_Review.md`。v2 已吸收参考项目调研结论和用户已拍板的决定（见 §12.2），agent 不需要重复问这些问题。

===== PROMPT 开始 =====

# 任务：从零开发 Doomsday —— 长时程 GPU 推理性能优化 harness（单 kernel + 整模型 pipeline）

你是这个项目的主开发者和架构师。我们要从零开发一个新工具 **Doomsday**（CLI 命令 `doom`，Python 包名 `doom`，仓库目录 `doomsday/`）。

**工作分两步，顺序不能乱：**
1. **先深度规划，不写实现代码。** 读完本文档、同目录的 `Doomsday_Review.md`（前期审阅结论，含已核实的事实和出处）和第 2 节的参考项目，做完 §12.3 列出的可行性 spike，产出深度规划文档交给我审阅（要求见第 12 节）。本文档的架构、规则和阶段划分已经过一轮审阅，但仍不是定稿：你发现错误或遗漏时要指出并修正。
2. **我批准规划后再开始实现。** 按批准的阶段顺序推进，每个阶段都要有可运行的测试，全部通过后再进入下一阶段。

## 0. 工作约定（必须遵守）

- **语言**：和我对话、写文档、写提交信息用中文；代码、标识符、命令、代码注释用英文。
- **仓库**：在当前工作目录下新建 `doomsday/` 并 `git init`。**推送到任何远端之前先问我**要推到哪个 URL 和分支。
- **依赖**：核心 CLI 只用 Python 标准库（Python ≥ 3.8，开发机是 3.10，两个版本都要在 CI 脚本里跑测试），不依赖 numpy、pandas、requests、flask 等。可选依赖（如 TraceLens、torch 等，只能出现在适配器、交叉校验测试和 `examples/` 里）缺失时必须**降级并给出提示**，不能报错退出。但“降级”只适用于辅助分析：任务必需的验收证据拿不到时，gate 判 `unvalidated` 并阻断接受，**不能当作通过**（§6.7）。被测仓库里的 bench / 正确性脚本可以用 torch，它们不属于 doom 核心。
- **版权**：
  - myflow 仓库**没有 LICENSE**：只能借鉴设计思路，**不得复制它的代码或大段文字**（包括 skill 正文、模板正文、经验卡正文）。
  - GEAK 是 Apache-2.0：可以引用代码片段，但要在文件头注明出处、commit 和许可证，并在仓库根目录 `NOTICE` 里登记。
  - claude-skills 是我的私有仓库：可以引用和链接，但**不要把方法论复制进新仓库**（见 §2.0）。其中 `plugins/agent-workflow` 是 MIT（Matt Pocock）。
  - TraceLens 是 MIT；mattpocock/skills 是 MIT。
- **数据目录**：任务数据默认放在 `/root/workspace/.doomsday/`，可用环境变量 `DOOM_HOME` 覆盖。原因：开发机在容器里，`/root` 是 overlay，换容器就丢；`/root/workspace` 是持久卷。**不要放在 /tmp**，部分 agent 沙箱禁止写 /tmp，而且 SGLang 的 profiler 默认往 /tmp 写（`SGLANG_TORCH_PROFILER_DIR`），必须显式改到任务目录。
- **运行时**：同时支持 Claude Code 和 GitHub Copilot（CLI / VS Code）。skill 写法与运行时无关；派子 agent、后台运行、自动续跑、skill 安装路径这类差异放在 `doom/runtime/` 适配层，具体差异先用 spike 实测（§12.3 S7），不要凭印象写。
- **测试**：每个阶段都在 `tests/` 里写测试，用 `python -m unittest` 跑（只用标准库），`doom selftest` 调用同一套测试。需要 GPU 的功能都要提供一个 CPU 上可跑的假实现（fake adapter、fake server、fake amd-smi、合成 trace）。标记为 `@gpu` 的少量冒烟测试只在 `DOOM_TEST_GPU=1` 时运行。
- **规划优先**：我批准第 12 节的规划文档之前，不要创建 `doomsday/` 仓库，也不要写实现代码。规划阶段可以写只用来验证可行性的小脚本，放在 `planning/spikes/` 下，每个脚本对应 §12.3 的一个 spike，规划文档要写明它验证了什么、结论是什么。参考仓库克隆到 `planning/refs/`（加进 `.gitignore`，不提交）。
- **进度汇报**：实现阶段每完成一个阶段，用 ≤10 行告诉我做了什么、测试结果、下一步，然后直接继续，不用等我批准。遇到设计上有多种合理选择且会显著影响实现时，再停下来问我。如果实现中发现规划有错，先更新规划文档并告诉我改了什么，再继续。
- **提交**：每个阶段至少一个提交，提交信息写清做了什么、为什么。

## 1. 背景、目标与非目标

开源工具 myflow 解决的问题是：AI agent 长时间优化**单个 GPU kernel** 时，让性能数字可信、流程不跑偏、人只在少数几个点介入。Doomsday 在此基础上再做三件事：

1. **覆盖模型 pipeline 级优化**。除单 kernel 优化外，还包括通信 overlap、调优表 / 静默回退、launch 开销与融合、服务调度配置；第二批再加入量化、任务并行 / 多 stream、并行布局（TP / DP / EP）、投机解码（分批理由见 §10）。
2. **自动判断该做哪类优化**。用户只说“把 X 模型在 Y 配置下的 TPOT 降 15%”，工具就通过 profile 和分诊决定从哪类优化开始，并给出依据和收益上限估计。分诊结论只是先验，最终以实测为准。
3. **阶段性成果后生成给人读的学习与总结报告**。不只给数字，还要讲清瓶颈是什么、做了什么、为什么有效或无效、哪些结论能迁移到别的模型或硬件。

目标环境：
- **框架**：第一批支持 SGLang，ATOM 作为 SGLang 外部模型插件（`SGLANG_EXTERNAL_MODEL_PACKAGE=atom.plugin.sglang.models`）走同一个适配器；第二批支持 vLLM 和 ATOM 原生 server。算子库：aiter / FlyDSL / pyhip。
- **指标层级**：kernel、layer、step、serving 四级都要支持。第一批做 kernel、layer、serving；step 适配器放到 MVP-2（见 §10）。
- **硬件**：第一批在 MI308X（gfx942，每卡 80 CU）上校准并验证；MI300X（gfx942）和 MI355X（gfx950）先只录入规格书数值，标为 `uncalibrated`。设备峰值和可达带宽按卡型做成表，每项都标注来源（`spec | measured | inferred`），并能用 `doom hw calibrate` 微基准实测校准。

**非目标**（v1 明确不做）：训练；多节点（跨机）网络优化；自动修改模型结构或权重本身（量化校准数据集的生成除外，且放在第二批）；替代 profiler（只解析它们的输出）；完全无人值守地合并到上游（推送和 PR 永远要人批准）；在 NVIDIA 上验证（解析器尽量不绑定厂商，但不测试）。

## 2. 参考项目（规划前必须读）

**获取方式**：开发机上没有 `gh`，GitHub REST API 未认证时会被限流。统一用 `git clone --depth 1 https://github.com/<owner>/<repo>.git planning/refs/<owner>_<repo>`（私有仓库 claude-skills 用我已配置的凭据），读本地文件。克隆失败或拿到空仓库（例如 TraceLens 默认分支克隆出空 master 的情况）时，改用 `--branch main` 或 raw.githubusercontent.com 读 README，并在规划文档里写明哪些内容没读到，不要猜。规划文档里所有引用都要带 commit（下面是审阅时用的 commit，你克隆到的更新版本有差异时以新版为准，并注明差异）。

### 2.0 必读：三个核心参考

| 项目 | 审阅时 commit | 重点读 | 借鉴什么 |
|---|---|---|---|
| **myflow** https://github.com/luocheng25/myflow（无 LICENSE） | `d4ad18f` | `README.md`、`docs/DESIGN.md`、`docs/DESIGN-v2-milestones.md`（v1 → v2 的教训）、`skills/*/SKILL.md`、`skills/myflow-kernel-opt/compute-bound.md`、`templates/`（task.example.json、SPEC.md、ENTRY.md、KERNELS.md、lane_brief.md、card.md、TEACHBACK.md）、`knowledge/INDEX.md` 和 `knowledge/cards/`（尤其 fork-join-cost-measure-in-layer、cross-stream-overlap-mi308x、tp-comm-hidden-in-down-wg-specialization、pmc-perturbs-all-gpus、shared-host-gpu-clock-cap-regime、interleaved-bench-preceding-arm-artifact、unpaired-vs-abba-gap、stale-pyc-same-second、graph-captured-workspace-regrow-frees-pointer-table、merge-default-before-dispatch-silently-disables-paths、agent-sandbox-no-tmp）、`examples/toy/demo.sh` | 见 2.1。**只借鉴设计，不复制代码和文字** |
| **GEAK** https://github.com/AMD-AGI/GEAK（Apache-2.0） | `e0dbe58` | `README.md`、`e2e_workflow/README.md`、`e2e_workflow/PLAN.md`、`e2e_workflow/roles/`（system_architect、e2e_integrator、profiler、config_tuner、kernel_extractor、tuning_specialist、director）、`e2e_workflow/knowledge/`（e2e_optimization、preflight、profile_parse、shape_capture、backend_playbook、sglang_internals、tuning_skillset_integration、`analysis_skills/roofline/`（含 `peaks.md`）、`kernel_extraction_skills/`、`learned/`，**尤其 `learned/method-e2e-ab-harness.md`、`learned/method-verify-engagement.md`、`learned/method-cudagraph-safe-integration.md`**）、`e2e_workflow/scripts/`（parse_profile.py、capture_shapes.py、overlay_setup.py、bench_e2e.sh、gsm8k_eval.py、gpu_lock_set.py）、`kernel_workflow/`、`evo/README.md`、`perf_knowledge/hardware/` | 见 2.2 |
| **claude-skills** https://github.com/yicyang/claude-skills（私有） | `fa4daa4` | `README.md`、`CONTRIBUTING.md`、`scripts/check_skills.py`、`scripts/check_upstream.py`；`plugins/perf-engineering/skills/` 全部 19 个 SKILL.md；`plugins/rocm-inference-runbooks/skills/` 全部 6 个（含 `scripts/`）；`plugins/agent-workflow/skills/`（grilling、handoff、retro、writing-for-agents、diagnosing-bugs） | 各阶段的方法论依据、skill 写法与校验方式。**Doomsday 的 skill 只写“什么时候调用哪个方法论 skill”和 `doom` 命令，链接带 commit，不复制方法论** |

### 2.0b 扩展参考（规划时按需查阅）

| 类别 | 项目 | 为什么要看 |
|---|---|---|
| agent skill 来源 | https://github.com/zovonoir/agent_skills（审阅时 `b94cc1d`） | claude-skills 很多方法论的原始来源：`rocm-optiq-trace`、`sglang-torch-profiler-analysis`、`sglang-amd-bench`、`inferencex-local-vllm-bench`、`flydsl-kernel-perf-tuning`、`atom-accuracy-check`、`aiter-bf16-gemm-tuning`；有具体脚本可参考 profile 解析和 serving 生命周期 |
| agent skill 来源 | https://github.com/mattpocock/skills（MIT，`0cf239c`） | grilling、handoff、retro 的原始写法；参考规划阶段怎么追问需求、续跑时怎么交接 |
| 算子库 | https://github.com/ROCm/aiter（本地 `/root/workspace/aiter`） | 调优表 `aiter/configs/*tuned*.csv` 与 `AITER_CONFIG_*` 覆盖（`aiter/jit/core.py`，**import 时读入**，改表必须换新进程）、`AITER_LOG_MORE` / `AITER_LOG_TUNED_CONFIG`、custom / quick all-reduce（`aiter/ops/custom_all_reduce.py`、`quick_all_reduce.py`）、MoE；dispatch audit 和 engagement proof 要能识别它的路径 |
| 算子库 | https://github.com/luocheng25/aiter | compute-bound kernel 参考写法：[gemm2_8x1.py](https://github.com/luocheng25/aiter/blob/luocheng/moe-a8w4-roofline/aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/gemm2_8x1.py) |
| 算子库 | https://github.com/apinge/aiter | GDN prefill 逐位一致优化（PR #18），claude-skills `bit-exact-kernel-speedup` 的来源 |
| kernel DSL | https://github.com/ROCm/FlyDSL（本地 `/root/workspace/FlyDSL`） | 编译缓存 `~/.flydsl/cache`（`FLYDSL_RUNTIME_CACHE_DIR`、`FLYDSL_RUNTIME_ENABLE_CACHE=0`）、IR / ISA dump（`FLYDSL_DUMP_IR`、`FLYDSL_DUMP_DIR`，ISA 等价守卫要用）、autotune 缓存 `~/.flydsl/autotune`；见 `python/flydsl/utils/env.py` |
| kernel DSL 教程 | https://github.com/tingqli/gfx942-flydsl-tutorials（本地同名目录） | `flydsl/roofline_101/README.md` 的硬件表（MI300X / MI350X）和实测带宽上限；ATT 用法 |
| 算子库 | https://github.com/luocheng25/pyhip | myflow 的试点仓库，看真实的里程碑提交和入口文档长什么样（审阅时没找到 `kernels.md`，找到的话注明路径） |
| 推理框架 | https://github.com/sgl-project/sglang（本地 `/root/workspace/sglang`） | 见 §6.3 已核实的事实；**SGLang 1.0 删掉了 `--disable-cuda-graph`、`--enable-dp-attention`**（`python/sglang/srt/server_args.py`），适配器必须按版本探测 flag |
| 推理框架 | https://github.com/vllm-project/vllm | 第二批的 serving 适配器（审阅时 docs.vllm.ai 返回 403，需要在规划时重新核实 `vllm bench serve`、`/start_profile`、`VLLM_TORCH_PROFILER_DIR`、`/health`） |
| 推理框架 | https://github.com/ROCm/ATOM（本地 `/root/workspace/ATOM`） | 作为 SGLang 插件运行：`atom/plugin/sglang/`；插件真正生效的证据是日志行 `[atom] ATOM model class`（见 claude-skills `atom-sglang-plugin`） |
| 通信 | https://github.com/ROCm/mori | SDMA（`put_ptr`、`SdmaAllGather`）、MORI-CCL / CCO / EP；comm-overlap playbook 的参考。注意：**mori 的 GEMM / AG / AR 融合原语在 gfx942 上不可用**（用户 `sp_sdma_flydsl` handoff 实测），SDMA `put_ptr` 可用 |
| profiler | https://github.com/ROCm/rocprofiler-sdk | rocprofv3 输出：CSV（列按表头解析，不假设列序）、JSON / Perfetto、rocpd（SQLite，标准库 `sqlite3` 可读，视图随版本变化）；`--kernel-trace`、`--pmc`、`--att`；多进程输出命名。格式随版本变，必须做 spike（S2） |
| trace 分析 | https://github.com/AMD-AGI/TraceLens（MIT，Python ≥ 3.10，依赖 pandas 等） | 能力与 Doomsday 分析器高度重叠（层级拆分、roofline、集合通信 / skew、diff）。**已决定：不作为核心依赖，只作为可选交叉校验**（见 §4.2 末尾） |

### 2.0c 用户以往的优化工作（本地，规划时必读，用作证据和 fixture 来源）

| 路径 | 内容 | 对 Doomsday 的意义 |
|---|---|---|
| `/root/workspace/qwen35_35b_tp2_ar_overlap/summary.md`、`summary_e2e_sdma.md`、`prefill_bench.sh`、原型 `sglang_sdma/`（提交 `e7095ae815`） | Qwen3.5-35B-A3B-FP8 TP2 MI308X（GPU 2、3）：mori SDMA `put_ptr` 分 4 个 chunk，固定顺序求和，每个 chunk 一到就做 add+RMSNorm 并启动 MoE；**只对 TP2 eager EXTEND、token ≥ 2048 生效**，开关是 `SGLANG_QWEN35_SDMA_AR=1` / `SGLANG_QWEN35_SDMA_AR_CHUNKS`，生效证据是 server 日志里的 `first pipelined`。prefill-only（16×12K，输出长度 1，每个生命周期 4 个 seed）吞吐：基线 37.9K tok/s，2 / 4 / 8 chunk 分别为 43.7K / 46.0K（+21%）/ 41.1K；e2e 12K/500 QPS +11–15%，TPOT −10%（n=2）；FP8 QuickReduce 只有 +5–7.5%；SDMA+FP8 反而更差（量化 kernel 抢 CU） | **第一个试点的已知答案**（§10 试点 A），也是 comm-overlap playbook 的第一张经验卡 |
| `/root/workspace/qwen35_35b_tp2_gdn/summary.md` | GDN 切换到 aiter 后端：QPS +2.3–3.9%，TPOT −3.6~−5.3%，但 c8 TTFT 慢了 1.3% | 一个改动在不同 serving 指标上方向可能相反：报告必须给出逐指标、逐并发的表 |
| `/root/workspace/qwen38_48k_bench/summary.md` | 48K/2K：PR 在 c16 收益 1.5%，正好等于 run-to-run 噪声（±1.5%）；首轮 autotune 多花 33 s，导致那次数据作废 | 噪声底和“预测低于噪声底”提示的真实例子；JIT 窗口检测（§6.5） |
| `/root/workspace/report/`（qwen38-trace-summary、aiter_tuning 手册） | trace 对比报告格式；aiter 调优时 watchdog 误杀长时间 JIT 编译、留下陈旧的 build lock | 报告的写法；调优表 playbook 的坑 |
| `/root/workspace/sp_sdma_flydsl_handoff.tar.gz`（`sp_sdma_flydsl/HANDOFF.md`） | FP8 GEMM+SDMA RS 融合原型；有一次结果被同机其他租户污染（CPU load 178），不能用 | 共享机器门禁（§6.5）的真实动机 |
| trace 文件：`report/qwen38-traces-20261104/`（TP0/TP1，各 36–38 MB `.trace.json.gz`）、`qwen35_35b_tp2_ar_overlap/traces_5k100/`（各约 7.9 MB）、`qwen38_48k_bench/profile_cmp/`（124–136 MB）、`gdn_optimization/results/e2e_final/`（27–62 MB） | 真实的多 rank torch profiler trace | spike S1（解析规模）和裁剪后的真实 fixture 的来源（§11 测试策略） |

### 2.0d 阅读要求
- 规划文档里要有一张“参考项目 → 借鉴点 → 落到 Doomsday 的哪个模块”的对照表，每个借鉴点附上具体文件链接（带 commit）。`Doomsday_Review.md` 里已有初版对照表，你在此基础上核实和补全。
- 发现某个参考项目已经提供了我们打算自己写的能力时，明确比较“复用 vs 自己写”的取舍。已决定的取舍见 `Doomsday_Review.md` §4，你只需核实，有新证据时再提出异议。

### 2.1 从 myflow 借鉴的机制（只借鉴设计）
- **数字只由工具产生**：自测数字（`try`，未配对）和官方数字（`ms prep`：干净 worktree、换随机种子、同卡交替测量）始终分开标注。myflow 实测过两者的差距：未配对 4.295× 对 ABBA 4.463×，相差约 4%（`knowledge/cards/unpaired-vs-abba-gap.md`），所以 5% 以下的结论只信 ABBA。
- **冻结 oracle**：正确性测试、bench、容差文件记录 blob 哈希，被改动就判 `oracle_modified`。测量契约（命令、范围、环境、仓库 base）的哈希变了，就要求重新冻结；目标、预算这类“球门”改动单独记录为 `goalpost` 事件。
- **事件日志用哈希链**（每行带上一行原文的 SHA-256 前缀），报告里的所有数字都从原始运行日志重算（审计）。注意：哈希链只能**事后发现**篡改，防不住整链重写。见 §6.6 的外部锚定。
- **lane**：每个优化方向一条分支加独立 git worktree，有自己的缓存目录和 TMPDIR。**Doomsday 的 lane 是一组 worktree**（多仓库任务，见 §5.1）。
- **里程碑**：一个主题对应一个提交加 tag 并推送，提交信息写清做了什么、为什么、与计划的差异、覆盖、性能、下一步。**性能里程碑必须比上一个里程碑快**（myflow v2 的教训：只和冻结基线比，会把以前的收益记到一个空改动头上；冻结基线保留为防作弊的累计锚点）。新算子先做功能性 M0（bootstrap）。多条 lane 合并后**必须重新测量**，不能把各 lane 的收益相加。可以撤回最近一个里程碑。
- **gate 只在少数点问人**：需求确认（一次问齐）、第一次计划、偏离上次承诺的计划、有 case 变慢超过阈值、覆盖远端。可以授权一段时间内按默认值代决，代决事项单独列出。
- **防卡死**：命令超时后先 SIGTERM 整个进程组，15 s 后 SIGKILL；单条 lane 连续失败上限、连续无提升上限；尝试次数和时长预算；性能上限估计低于目标时先问人。
- **活性判断看证据，不看 agent 自述**：`stale`、`spin`、`no_record`、`await_user`、`no_report`、`run_lost`（定义和默认阈值见 §8.3）。
- **GPU 租约**用 flock，进程死了锁自动释放。计时独占一张卡，正确性测试共享。多卡作业一次租 N 张（按编号升序加锁），全有或全无。PMC 等影响全机的操作整机独占（myflow 实测 PMC 会把**所有卡**的时钟钉在约 1.4 GHz，见 `pmc-perturbs-all-gpus.md`）。**flock 只能协调 doom 自己的进程**，共享机器上的其他租户要靠 §6.5 的门禁发现。
- 网页看板、给 agent 留言（steer，必须 `note --ack` 确认）、经验卡和生成的索引、自动续跑（revive）、告警推到 webhook（watch / notify）。
- myflow v2 把 close 时的复核从 3 个 agent 简化成 1 个（`DESIGN-v2-milestones.md`），Doomsday 沿用 1 个复核 agent。

### 2.2 从 GEAK 借鉴的机制
- **系统层 + kernel 层两层**：系统层递归调用一个不改动的 kernel 层，kernel 层输出 patch 和逐 case 数字，系统层再按端到端指标验收一次。kernel 单独测出的提速不等于端到端收益：`fused_moe` 占 26.45% GPU 时间、已到 roofline 的 88%，单独测快 1.047×，端到端反而慢 0.064%（`e2e_workflow/README.md`）。
- **preflight**：生成 `env_report.json`，后续各阶段都按它路由。GEAK 的字段：backend、backend_version、model、model_arch_class、model_dtype、gfx、device_target、device_name、physical_cu_count、gpu_ids、trace_sources、available_backends、absent_backends{probe, remedy, mandated_by}、port、limitations、verdict（ok | degrade | block）、blockers（`knowledge/preflight.md`）。Doomsday 在此基础上加上环境指纹（§5.3）。
- **标准化 Top-N profile**（`knowledge/profile_parse.md` 的 `profile_topN.json` 字段），按 Amdahl 定律估收益：`expected_e2e_gain = pct_gpu_time × (1 − 1/attainable_speedup)`。**按 %GPU 和按预期收益两种排序都列出来**，两者不一致本身就是有用的信号。估计只是先验，**不能用来剔除候选**：GEAK 记录过一个已到 roofline 的 decode MoE，整文件重写后端到端 +26.9%，收益来自 roofline 模型看不到的 launch 开销（`knowledge/backend_playbook.md`）。
- **从最便宜的杠杆开始**：先调配置 / 环境变量 / 后端，再做调优表，最后才改 kernel。
- **已经贴近 roofline 的热点不丢弃，改走“少搬字节”的路线**：融合相邻算子、量化、换数据排布（`analysis_skills/roofline/SKILL.md`）。
- **可撤回的 overlay 回填**：改动以 overlay / patch 的形式叠加，不直接改用户的源码树。Python 级用 `sitecustomize.py` + manifest（模块替换、符号重绑定、捕获 hook）；包目录里的数据文件（例如调优表）只靠 PYTHONPATH 覆盖不了，需要 deploy bundle 加可逆部署（`knowledge/sglang_internals.md`、`knowledge/tuning_skillset_integration.md`）。
- **A/B 的硬规则**（`learned/method-e2e-ab-harness.md`，Doomsday 吸收进 §6.4，并改写成明确的算法）：参考臂必须和候选臂在**同一个会话里重新测量**（一个 22 小时前的旧基线让真实的 +15.72% 被记成 +0.86%）；单臂内部离散度超过约 5% 就判作废；中位数领先但证据不足的只能算假设（`stack`），不能当成已到手的收益（GEAK 用“分布不重叠”区分，Doomsday 改用块配对的符号检验，不重叠只作为附加标签）；**候选的 Amdahl 上限小于机器实测离散度时，这个 A/B 没法回答问题，不要做**；用控制臂检测漂移；固定端口（GEAK 遇到的 SGLang 版本会把 `port + 10000` 当作 gRPC 端口；本地 SGLang（`28053272d9`）里 gRPC 默认关闭，由独立的 `grpc_port` 控制。所以端口约束要按版本探测，不能写死）。
- **engagement proof 要到“值”的层面**（`learned/method-verify-engagement.md`）：只证明新模块被加载不够，还要从**运行中的 server** 日志读出实际执行的启动参数 / 调优值。GEAK 实测过：调优表的行都正确，但 wrapper 忽略了选择，结果比什么都不做慢 85.7%，而所有 gate 都通过了；还有一次 tile 参数被运行时分支改写，表面上“已生效”，实际是 32×32。
- **输出一致性先测基线自身是否确定**：同一个 warm server 上，参考臂内部先比两次（四个哈希），基线自己都不确定时（连续批处理下很常见），逐字节一致性 gate 不可用，要明确降级为精度 gate 并在结论里写明。
- 收益超出预测太多时触发一次独立复核；用“每次 launch 省下的 µs × 层数”对账，区分“二阶收益”和“输出损坏”。GEAK 的实现是：只对“精度 gate 放行”（输出不是逐字节一致）的接受触发，阈值是 `实测 > 估计 × (1 + margin)`，margin 默认 2.0，即 3×（`e2e_workflow.js` 的 `IMPLAUSIBLE_SPEEDUP_MARGIN`）。Doomsday 采用初稿的 2×，并对所有接受都生效（复核成本低，误报只多花一次复核）。
- 每次运行结束后更新经验库（backend playbook、learned 卡片的格式：key / type / confidence / confirms / effect / last_seen）。
- **不照搬**：GEAK 用确定性 JS 编排、角色很多。Doomsday 改为“CLI 状态机 + 守卫”，编排交给 agent。

## 3. 总体架构

```
用户一句话目标
   │
   ▼
spec gate（一次问齐：指标、workload、精度参考与容差、推送目标、预算、可用 GPU）
   │
   ▼
系统层（kind=pipeline 或 layer）
  preflight → env_report.json + 环境指纹
  → freeze：冻结基线（主验收层级的指标 + 噪声底；oracle / 契约哈希）
  → profile：正式 profile（graph on、多 rank、一个窗口只含一个阶段）+ 映射 profile（graph off）+ profiler 膨胀系数
  → analyze：标准化 Top-N + signals.json
  → triage：类别 × 预期收益 × 把握 × 成本 → 杠杆阶梯 → triage.md → plan gate
  → 里程碑循环：每个杠杆是一条 lane，或一个 kernel 子任务
       lane：try（自测）→ 低层级筛选 → ms prep（干净 worktree + ABBA / 交替生命周期 A/B）→ gate（engage / parity / accuracy）
       → ms review（1 个复核 agent）→ ms close（提交 + tag + 推送）
  → 重新 profile（瓶颈会转移）→ 重新分诊 → 下一轮
  → learn（阶段学习报告）→ report（最终报告 + 审计）
   │ 递归：doom extract → doom new --parent <id> --kind kernel
   ▼
kernel 层（kind=kernel，myflow 式）
  抽取真实 shape + 参考 I/O → 冻结 → lane / try → 同卡 ABBA → 复核 → 里程碑 → 输出可回填的 patch
  → 父任务以 overlay lane 回填 → 父任务按自己的主验收层级重新验收
横向共用：事件日志、守卫、看板、报告、经验卡、GPU 租约、机器状态门禁
```

- **`kind` 和 `level` 是两回事**：`kind ∈ {kernel, layer, pipeline}` 是任务类型，决定用哪些阶段、playbook 和 gate；`level ∈ {kernel, layer, step, serving}` 是测量层级。每个任务有一个**主验收层级** `metric.level`，可选若干**筛选层级** `metric.screen_levels`（“低层级先筛、高层级确认”：候选先在便宜的层级过筛，只有通过的才进入主层级验收）。
- 所有任务共用一套机制（freeze / lane / try / prep / ms / report），区别只在 `kind` 和 `level`，由它们决定用哪个测量适配器、哪些验收 gate（§6.7 的适用矩阵）和 playbook。
- 确定的事由 CLI 做（计时、解析、判定、记录、拒绝），需要判断的事由 agent 做。
- **状态机**（每个 kind 一张转移表，写在 `doom/core.py`，规划文档里给出完整表格）：
  - pipeline / layer：`spec → preflight → freeze → profile → analyze → triage → plan → loop{lane…, ms…} → reprofile → … → learn → report → done`
  - pipeline / layer 的**人工路线**（MVP-1 唯一可用的路线，MVP-2 之后仍然保留）：`spec → preflight → freeze → plan(--category <cat>) → loop → … → report → done`。由人在 spec 或 plan gate 里指定优化类别，跳过 profile / analyze / triage，并记录事件 `triage_skipped`（含原因）。
  - kernel：`spec → freeze → survey → plan → loop → report → done`（与 myflow 相同）
  - 任意状态都可以进入 `await_user`（gate 未答）或 `stopped`（steer --stop），回答后回到原状态。
- **`doom next <task>`**：根据状态机、未处理的提醒和守卫，输出机器可读的“下一步必须做什么”（JSON：`{state, action, cmd, why, blocking_reminders[]}`）和原因。agent 可以偏离，但偏离会被守卫标出来（事件 `deviation`）。

## 4. 自动分诊（核心卖点）

### 4.1 输入
- 用户目标：指标（TPOT / TTFT / 吞吐 / 层时延）、workload（ISL / OSL / 并发 / batch）、硬件、框架。
- `doom preflight` 生成的 `env_report.json`（GEAK 字段 + Doomsday 扩展）：GPU 型号与 ISA、CU 数、ROCm 版本、框架和版本、可用后端（aiter / triton / hipBLASLt / ck / FlyDSL）、模型结构（从 config.json 读 MoE / MLA / GQA / 线性注意力、expert 数、head 数、层数、dtype / 量化方式）、当前并行布局、关键环境变量（`SGLANG_USE_AITER` 等；注意 HIP 上 `SGLANG_USE_AITER` 默认是 0）、ATOM 插件是否生效。
- 两份 profile：一份**正式 profile**（graph on、多 rank、一个窗口只含一个阶段，prefill 和 decode 分开采）；一份**映射 profile**（graph off，只用来把 kernel 对应到源码和 Python 调用栈）。两者按（kernel 名，归一化后的 shape）关联；关联不上的标 `unmatched` 并在报告里计数，**所有数字只取自正式 profile**。
- **profiler 膨胀系数**：每次正式 profile 都在同一 server 生命周期里测一次“无 profiler 的同 workload 指标”，记录 `inflation = traced_step_us / untraced_step_us`。claude-skills `gpu-decode-bottleneck-triage` 记录过 profiler 开销可达步长的约 25%。**inflation 只用来诊断，不用来缩放事件时长**：profiler 的开销通常是逐 launch 的固定开销或 CPU 间隙，不会让所有 kernel 等比例变慢，所以不能用一个标量修正。分析器以占比为主；凡是基于 trace 的绝对 µs 估计，都要标成“trace 估计”，绝对收益一律以没有 profiler 的测量为准。claude-skills `perf-ab-hygiene` 还区分了“attach 但不采集”和“正在采集”两种开销，profile 适配器在采集窗口关闭后，要再做一次不采集的复测作为对照。
- profile 采集方法遵循 claude-skills `multi-rank-trace-capture` 和 `sglang-torch-profiler` / `rocprofv3-rocpd-trace`（Doomsday 的 skill 只链接它们）。SGLang 已核实的接口见 §6.3。

### 4.2 分析器（`doom analyze`，输出 `profile_topN.json` 和 `signals.json`）

**统一事件模型**（`doom/profile/model.py`）：所有解析器先转成 `TraceEvent{rank, device, stream, ts_us, dur_us, name, cat, corr_id, args, phase, step_id}`，`cat ∈ {kernel, memcpy, comm, cpu_op, runtime, marker}`；原始记录保留引用以便审计。解析器先做自检（字段存在、时间单位、事件数、rank 数），不通过就降级（只输出能算的信号），并把降级原因写进 `signals.json.limitations[]`。

**步长切分**：优先用 marker（SGLang `profile_by_stage`、用户给的 step marker 正则）；没有 marker 时按 GPU 空闲间隙切分，并标 `step_inferred=true`。所有分析器都输出逐步的中位数和 p90。

**第一批分析器**（每个都要给出公式、输出字段、置信度和 limitations）：

| 分析器 | 算法 | 主要输出 |
|---|---|---|
| idle | 每张卡把 kernel / memcpy / comm 区间合并（区间并集，不重复计算多 stream），`busy = |∪区间| / step_span`；按 (device, stream) 找最大空档及空档前的 kernel | `idle_frac`、`top_gaps[]` |
| dispatch floor | `floor_per_kernel` 取 `doom hw calibrate` 实测的空 kernel 时长（有校准值时，source=measured），否则取各 kernel 名中位时长的最小值（source=inferred）；`floor_frac = floor_per_kernel × n_kernels_per_step / step_us`。这是只有融合才能去掉的部分 | `floor_frac`、`n_kernels_per_step`、`floor_per_kernel_us`、来源 |
| per-call / exclusive | 每个 kernel 名：调用次数、总时间、每次调用中位数 / p90；多 stream 时 `exclusive = 自身区间 − 同卡其他 stream 活动区间的并集`，`hidden = total − exclusive` | Top-N 表（GEAK 字段 + `exclusive_ms`、`hidden_ms`） |
| roofline ratio | 需要 flops / bytes：kernel 级来自 `DD_METRIC` 的 flops= / bytes=；pipeline 级来自 record_shapes 加已知算子类（GEMM：flops=2MNK，bytes=(MK+KN+MN)×dtype；attention / MoE 的公式在规划文档里给全）；算不出来就写 `unknown`，**不要编**。`t_roof = max(flops / peak_flops[dtype], bytes / achievable_bw)`，`ratio = measured / t_roof`，`attainable = max(1, ratio × eff)`，`eff` 默认 0.8（推断值，按 MI308X 微基准校准） | `ratio`、`attainable`、`expected_e2e_gain`、`bound=memory\|compute\|unknown` |
| exposed comm | 通信 kernel 按名称正则表分类为 AR / RS / AG / A2A（rccl、custom_all_reduce、cross_device_reduce、quick_reduce、mori、sdma 等，正则表可配置）；`exposed = comm 区间 − 同卡非通信计算区间的并集`；按类别输出占 step 的比例。SDMA 拷贝在 trace 里可能显示为 memcpy 或拷贝引擎队列，要单独标出 | `exposed_comm_frac{AR,RS,AG,A2A}`、`raw_comm_frac` |
| rank skew | 先确认各 rank 处在同一个时钟域：同一主机、同一次采集（例如合并后的 rocpd，或带同一主机时钟元数据的 torch trace），并把证据记录下来。然后锚定到同一时间原点，**不修改时间戳**。**拿不出共享时钟的证据时，跨 rank skew 输出 `unknown`**：用集合通信本身来对齐，会把真实的到达差也对掉。集合通信实例的匹配键是（阶段，step_id，通信组，组内序号），不能只靠名称和出现次序。每个实例算各 rank 进入时间的 `max − min`；最后到达的 rank 在其他 rank 上表现为“等待” | `skew_frac`、`last_rank_hist`、`wait_vs_work`、`clock_evidence` |
| dispatch audit | 热点算子实际选中的后端：kernel 名映射到后端（正则表：aiter asm、ck、triton、hipBLASLt `Cijk_`、FlyDSL、torch native），对照 preflight 的可用后端和调优表；调优表是否命中的证据来自 `AITER_LOG_TUNED_CONFIG` 等日志、untuned shape 列表（claude-skills `multi-backend-tuning-campaign/scripts/parse_untuned_shapes.py` 的思路）。三态：`hit \| miss \| unknown`，没有证据时写 unknown | 每个热点算子：`backend_observed`、`backend_expected`、`tuned_row`、`evidence` |

**第二批分析器**（MVP-2 之后；原因见 `Doomsday_Review.md`）：
- serial chain：同 stream 生产者–消费者链 vs 独立分支。**只能根据显式的依赖证据**（correlation / 父子关系 / 用户提供的模块图）构造；只凭时间相邻不能断定因果。证据不足时输出 `unknown`。
- precision map：各层权重、激活、KV 的 dtype 和对应 kernel 的时间占比。kernel 名只是线索，不能证明实际算术精度；dtype 以 record_shapes 和模型 config 为准。
- serving knee：并发扫描的吞吐 / TTFT / TPOT 曲线、拐点、DP padding；每个点要有重复和不确定度。

**上限的语义**：每个上限 / 收益估计都带标签 `bound`（可证明的上界，例如“这类 kernel 的全部时间”）、`estimate`（启发式点估计，例如 dispatch floor × kernel 数、exposed comm）、`unknown`。统一用“主指标的相对改善”表示（延迟类为时间减少比例 g，吞吐类换算为 `1/(1−g) − 1`）。基于 trace 的 `%GPU time` 在多 stream 下不等于端到端关键路径占比，相关估计一律是 `estimate`。不同候选的收益可能重叠，不能直接相加。

**复用 vs 自写（已决定）**：核心事件模型和分析器自己用标准库写。claude-skills `sglang-torch-profiler/scripts/`（标准库，约 4.7k 行）和 TraceLens（可选依赖）只用于交叉校验：`tests/crosscheck/` 在它们可用时，对同一份 trace 比较 Top-N 和通信占比，差异超过 5% 的要解释。原因：Doomsday 需要稳定的信号字段和降级行为；TraceLens 依赖 pandas、API 未验证；claude-skills 的脚本面向人读的表格，不输出这些信号。

### 4.3 规则：信号 → 优化类别（`doom triage` 写 `triage.md`，在 plan gate 时给人批准）

每条规则都标注阈值来源：`[myflow]`、`[GEAK]`、`[CS]`（claude-skills）、`[user]`（用户实测）、`[inferred]`（推断，必须写明怎么校准）。

| # | 信号 | 推断 | 类别 | 上限估计 | 阈值来源 |
|---|---|---|---|---|---|
| R1 | `idle_frac > 0.20`，或 `floor_frac > 0.25` | launch-bound | launch / graph / 融合 | `floor_per_kernel × 可去掉的 kernel 数 / step` | idle 20% [CS gpu-decode-bottleneck-triage]；floor 25% [CS perf-ab-hygiene 例：约 1.9 µs/kernel、占 traced step 约 25%]；基于 trace，属于 `estimate` |
| R2 | 实际后端不是 playbook 推荐的后端，或调优表 `miss` | 选错了实现 | 调优表 / 静默回退 | Σ(与最优后端的差 × 占比)；差值来自 backend playbook 或现场微基准，没有数据时标 `unknown` 但不剔除 | [GEAK backend_playbook]、[CS silent-fallback-hunt] |
| R3 | `exposed_comm_frac > 0.10`，且同一层内有可重叠的计算 | 通信没藏住 | 通信 overlap（AR + Norm 融合、chunk 化 SDMA、WG 特化、two-batch overlap） | `min(exposed_comm, 可重叠计算) − fork/join 代价`；fork/join 代价**必须在层内实测校准**（trace 空档估计会高估约 3 倍：12–15 µs 对 4–5 µs [myflow fork-join 卡]）；第二条 stream 会让生产者变慢 12–21% [myflow cross-stream 卡] | 10% [inferred；用户 Qwen3.5 案例中 AR 占 GPU 时间 27.8%] |
| R4 | `skew_frac > 0.10` 且与 payload 大小不成比例 | 负载不均 | 并行布局 / EP 负载均衡（第二批） | 最慢 rank − 平均 rank | [inferred] |
| R5 | memory-bound 且 `ratio < 1.25` | 只能少搬字节 | 融合相邻算子 / 换排布（第一批）；量化（第二批） | 省下的字节比例 × 占比 | [GEAK roofline] |
| R6 | `ratio > 2` 且 `pct_gpu_time ≥ 5%` | kernel 写得不好 | kernel 子任务（递归） | `pct × (1 − 1/attainable)` | [GEAK Amdahl]；5% [inferred] |
| R7 | serving 并发拐点早、TTFT 抖动（第一批只用 serving sweep 的结果判断，不需要 serving knee 分析器） | 调度问题 | 调度配置（chunked prefill、max running requests、graph bs） | 扫描结果的 Pareto 差距 | [CS serving-benchmark-sweep] |
| R8 | （第二批）compute-bound 且精度有余量 | 换低精度算力 | 量化（FP8 / MXFP4） | 峰值算力比 × 占比 − 量化开销 | [inferred] |
| R9 | （第二批）开了投机解码但 TPOT 没降 | draft 循环固定开销大 | 投机解码开销 | 每次迭代固定开销 / TPOT | [CS speculative-draft-loop-overhead] |
| R10 | （第二批）同一 stream 上有已证实独立的分支串行执行 | 可以并行 | 任务并行 / 多 stream | 短分支时长 − 争抢 CU 的代价 | [inferred] |

补充规则：
- **打分**：`score = expected_gain × confidence / cost`。`confidence ∈ [0,1]` 来自规则先验（规划文档给出每条的初值）和历史“预测 vs 实测”；`cost` 是杠杆阶梯层级的估计工时（规划文档给表）。
- **杠杆阶梯**：配置 / 环境变量 / 后端（tier 0）→ 调优表（tier 1）→ launch / graph / 融合（tier 2）→ 通信 overlap（tier 3）→ 任务并行（tier 4）→ 量化（tier 5）→ kernel 重写（tier 6）。排序算法：先按 tier 升序，同 tier 内按 score 降序；如果高 tier 候选的 score ≥ 3 × 所有更低 tier 候选的最高 score，就提到最前（3× 是推断值，用历史数据校准）。`triage.md` 同时列出“按 %GPU 排序”和“按预期收益排序”两张表，两者不一致时写出原因。
- **可判定性检查**：每个候选的 `expected_gain` 都和主验收层级的噪声底比较。`expected_gain < 2 × noise` 的候选标 `unresolvable`：仍然列出、不剔除，但计划里要么先在更低层级筛选，要么说明怎么获得更安静的测量条件（GEAK `method-e2e-ab-harness`）。
- 分诊结论只是先验，不能把候选剔除，最后以实测为准。**只有 `bound` 类上限**的并集（按互斥的时间分区计算，不是简单相加）低于目标时，才自动挂起 gate 问人要不要调整目标；`estimate` 类的合计低于目标时，只在 `triage.md` 里写软警告。
- 每个里程碑之后重新 profile、重新分诊。
- 规则写在 `doom/triage/rules.py`，配套文档在 `knowledge/triage/`。新增一类优化 = 加一条规则 + 一个 playbook + 一个上限公式 + 一份 fixture 测试。
- 每轮记录“预测收益 vs 实测收益”（事件 `ms.close` 里的 `expect` 和 `measured`）。第一批只记录和展示；第二批再根据这些记录自动校准各规则的 confidence（例如 Beta 后验，命中定义为 `measured ≥ 0.5 × expect`）。

## 5. 任务模型与各类别 playbook

### 5.1 多仓库任务与 lane
pipeline 级优化几乎总是同时改框架和算子库（例如 sglang + aiter + FlyDSL），所以 v1 就支持多仓库：
- `task.json` 的 `repos: [{name, path, base, role: "target"|"dep", scope: {allow:[], protect:[]}}]`。`target` 是允许修改的仓库；`dep` 只记录 commit 和哈希，任何改动都判 `dirty_run`。单仓库任务就是只有一项的列表，兼容 myflow 式写法 `repo` / `base`。
- **lane = 一组 worktree**：每个 target 仓库一个 worktree（同名分支 `doom/<task>/<lane>`），再加 lane 私有的缓存目录。冻结、oracle 哈希、源码哈希、dirty 检查都对每个仓库分别做。
- 里程碑：每个 target 仓库各一个提交，共用一个 tag `<task>-M<n>`。**推送是可恢复的分阶段发布，不是原子操作**：先写发布 manifest（各仓库的提交、tag、远端），再逐个推送并持久化每个远端的完成状态；中途失败时 `ms push` 可以幂等续推。永远不自动删除或强推远端引用，撤销远端引用需要人工批准，并先核对远端当前引用。
- **lane 缓存隔离**（每条 lane 自动设置，写进 lane 的 `env.sh`）：`TMPDIR`、`TRITON_CACHE_DIR`、`FLYDSL_RUNTIME_CACHE_DIR`、`FLYDSL_DUMP_DIR`、`FLYDSL_AUTOTUNE_CACHE_DIR`、aiter JIT 构建目录（随 worktree；有全局目录时用环境变量重定向，规划时核实变量名）、`PYTHONPYCACHEPREFIX`，以及 `PYTHONDONTWRITEBYTECODE=1`。autotune 产物属于臂的制品身份（§5.3），要进入哈希和审计。**aiter 的调优表和 `AITER_CONFIG_*` 在 import 时读取**，改表后必须换新进程，不允许“热加载”式的 A/B。

### 5.2 overlay 回填类型
`doom overlay apply|drop|status`，每个 overlay 有 manifest（类型、目标、哈希、回滚方法）。
| 类型 | 用途 | 机制 |
|---|---|---|
| `env` | 配置 / 环境变量 / 后端切换 | 只改 lane 的环境，不动文件 |
| `pymod` | Python 级替换或重绑定、shape 捕获 hook | `sitecustomize.py` + manifest，放在 overlay 目录，通过 `PYTHONPATH` 生效；参考 GEAK `scripts/overlay_setup.py`（Apache-2.0，可以引用，要注明出处；GEAK 记录过懒加载变体只实现了一部分 manifest 类型，导致静默失效，所以所有类型都要移植并测试） |
| `file-deploy` | 包目录里的数据文件（调优表 CSV、MoE config JSON） | **优先不原地部署**：能用环境变量指定路径的（例如 aiter 的 `AITER_CONFIG_*`）就把文件放在 lane 私有目录，再用 `env` 指过去。必须原地部署时：按实际文件路径加跨任务的全局锁 → 写恢复日志 → 原子替换 → 记录哈希；`drop` 时先核对当前哈希，再恢复；doom 启动时检查有没有未完成的恢复日志 |
| `worktree` | 框架 / 算子库源码改动（含 C++/HIP、需要 JIT 重建的改动） | 用 lane worktree 替换 `PYTHONPATH` / editable 安装路径；JIT 产物放在 lane 缓存目录。不同 lane 不能共享同一个 editable 安装（spike S8 确定接线方式） |

**两臂确实不同的检查**（`assert_legs_differ`，计时前执行）：GEAK 记录过 overlay 静默失效、实际测的是基线对基线。按 overlay 类型逐项比较两臂：源码和数据文件比较实际加载的文件哈希（从运行中的进程解析模块路径）；`env` 比较进程的实际环境（`/proc/<pid>/environ`）中声明的那几个变量；运行时参数比较 server 实际生效的参数。**所有声明的差异都不存在时才拒绝**，文件相同本身不能判定为“基线对基线”。

### 5.3 测量契约、制品身份与获准变化因素
环境信息分成三类，作用不同：
1. **不变量契约**（freeze 时冻结；任何一项变了，旧基线就不能再比较，必须重新 freeze，不能用 `doom set` 绕过）：ROCm / 驱动 / torch / triton 版本、GPU 型号与固件、dep 仓库的 commit、主机名、容器镜像 digest（能拿到时）、bench / 正确性 / 容差文件的哈希、workload 定义（含 serving 请求文件的哈希）、各 target 仓库的基线 commit、GPU 物理身份（同一组卡）。
2. **每臂的制品身份**（每个单元都记录，不要求相同）：每个 target 仓库的 commit 和 diff 哈希、overlay manifest 哈希、声明的环境变量的实际值、autotune / JIT 产物的哈希。制品身份也是采样上限的计数键（§6.4）。
3. **获准变化因素**（lane 里声明）：这条 lane 允许改哪些 target 仓库、哪些环境变量 / 配置项。两臂之间出现未声明的差异时，判 `undeclared_change`（void）。
`doom set --why` 只能改“球门”类字段（目标、预算、gate 策略），并记 `goalpost` 事件；不能改不变量契约。

### 5.4 playbook 与验收 gate
每个类别对应一个 skill：`skills/playbook-<cat>/SKILL.md`。内容包括：适用信号、可选做法（附经验卡链接）、上限公式、必须通过的 gate、常见的“假提速”、对应的 claude-skills 方法论链接（带 commit）。

| 类别 | 批次 | 测量层级（筛选 → 主验收） | 除性能外必须通过的 gate | 特有的坑 | 方法论（claude-skills） |
|---|---|---|---|---|---|
| kernel | 1 | kernel 微基准 → 回填后看 layer / step / serving | 正确性（输出缓冲预填 sentinel）+ engagement | 旧 .pyc、未提交的本地文件、新 kernel 没被调用、ISA 不确定性 | kernel-optimization-loop、gpu-kernel-resource-budget、att-guided-lowlevel-tuning、flydsl-kernel-dev、rocprofv3-att-flydsl、bit-exact-kernel-speedup |
| launch / 融合 | 1 | layer / step（graph replay）→ serving | 输出一致 + 证明每步 kernel 数确实下降 | graph 捕获失败后静默走 eager（SGLang 日志 `Capture cuda graph failed:`）；graph 捕获的 workspace 被释放导致指针失效 | launch-and-jit-overhead、gemm-epilogue-fusion-and-split |
| 调优表 / 静默回退 | 1 | kernel → serving | **值级** engagement：从运行中的 server 读出实际使用的配置值；新进程；表的覆盖与 toolchain 绑定 | 派生缓存没清、import 时读表；wrapper 忽略选择（−85.7%）；shape 被 padding 后 key 对不上 | silent-fallback-hunt、autotune-artifact-hygiene、multi-backend-tuning-campaign、atom-sglang-plugin |
| 通信 overlap | 1 | layer（多卡）→ serving | 多卡结果逐位一致或在容差内；不能死锁（多卡任务串行调度，见 §6.5）；**fork/join 代价在层内实测** | 按 trace 空档估 fork/join 会高估约 3 倍；邻卡负载会降本卡频率；第二条 stream 抢 CU；量化传输的 kernel 也抢 CU（用户实测 SDMA+FP8 比单 SDMA 差） | fused-kernel-stage-overlap、multi-rank-trace-capture、gpu-work-placement-and-persistent-queues（**缺框架级 overlap 方法论**，见 §10 P8） |
| 调度配置 | 1 | serving 扫描 | 先确认设备归属；server 就绪靠轮询日志判断；报告每 GPU 吞吐 vs 交互性 | 并发数 < DP 时有 padding；prefix cache 让结果偏离；JIT 落进测量窗口 | serving-benchmark-sweep、amd-serving-bench |
| 量化 | 2 | layer → step → serving | 精度 gate（§6.7）+ 逐层误差报告 | 逐字节一致太严、只测一类太松；参考实现的量化点要和实际派发语义一致 | （**缺方法论**，需先补 claude-skills） |
| 任务并行 / 多 stream | 2 | layer → step | 输出一致；stream 之间的依赖正确 | trace 里“重叠了”不等于“可以重叠” | launch-and-jit-overhead（部分）；**缺方法论** |
| 并行布局 | 2 | serving 扫描 | 设备归属；每 GPU 吞吐 vs 交互性 | 并发 < DP 时有 padding；dummy 权重的适用范围 | serving-benchmark-sweep（部分）；**EP 负载均衡缺方法论** |
| 投机解码 | 2 | serving（真实权重） | accept length 不下降 | dummy 权重下结果没有意义 | speculative-draft-loop-overhead |

标“缺方法论”的类别，Doomsday 不自己写方法论；在 P8 里列为“给 claude-skills 的补充建议”，在这些 skill 补上之前，对应的 playbook 只写 gate、坑和 `doom` 命令。

## 6. 测量与验收（所有层级通用）

### 6.1 统一输出协议
bench 向 stdout 打印以下几种行（每行一条记录，`key=value` 以空格分隔，值里有空格时用双引号括起来，支持 `\"` 转义；规划文档给出 EBNF）。不认识的 key 原样保留。
- `DD_METRIC case=<c> metric=<m> value=<v> [unit=us] [rank=<r>] [sample=<i>] [flops=<F>] [bytes=<B>] [level=kernel|layer|step|serving]`。`metric` 省略时取 task 的 `metric.name`。
- `DD_REF case=<c> impl=<name> value=<v> [...]`：对照实现，只进表格，不进指标。用来测机器状态的固定对照实现（canary）是 `impl=canary`（§6.5）。
- `DD_ENGAGE case=<c> path=<声明执行的 kernel 序列或后端> [values=<k=v;k=v>]`：**这只是 bench 的自我声明**，engagement gate 会用工具自己采集的证据核对它（§6.7）。
- `DD_ACC case=<c> metric=<name> value=<v>`：精度。
- `DD_INFO key=<k> value=<v>`：任意附加信息（如 accept length），进入表格，不参与判定。

**主键与聚合顺序**：记录的主键是 `(case, metric, rank)`。一个单元内：同一主键的多个 `sample` 取中位数 → 多 rank 按 `metric.rank_agg` 聚合（延迟类默认 max，吞吐类默认 sum，可配置）→ 得到这个单元的 `(case, metric)` 值。跨单元和跨 case 的聚合见 §6.4。
**冻结**：freeze 时记录必需的 `(case, metric)` 集合和单位。正式验收中出现缺失 case、同一主键的单位冲突、NaN / Inf、非数值，或格式错误的 `DD_*` 行时，这个单元判 `protocol_error`（void），不会静默丢弃。`try` 的自测只给警告。

### 6.2 适配器（`doom/adapters/`）
- `cmd.py`（MVP-1）：kernel / layer / step 三个层级共用。运行任务的 bench 命令（一次调用 = 一个单元），解析 `DD_*` 输出；支持 `gpu.count=N` 的多卡租约（全有或全无）。graph replay、跨卡同步这类细节由任务的 bench 脚本负责，doom 只负责隔离、计时边界、门禁和记录。**一个 bench 脚本可以在内部自己启停 server**（试点 A 就是这样，见 §10）：这时一次调用就是一个 serving 生命周期，§6.4 的算法照样适用，只是生命周期的就绪判定和设备释放检查不由 doom 管理（报告中标注 `lifecycle=external`）。
- `serving/base.py` + `serving/sglang.py`（MVP-2）：由 doom 管理 server 生命周期（ATOM 插件模式走同一个适配器，只多一个“插件生效”检查）；`serving/vllm.py`、`serving/atom.py` 放第二批。

serving 生命周期（`serving/base.py` 实现；具体框架只提供命令模板、就绪 / 失败模式和 flag 表）：
1. **dry-run**：先用 `<launcher> --help` 探测当前版本支持的 flag，校验启动命令里每个 flag 都存在（SGLang 1.0 删除了 `--disable-cuda-graph`、`--enable-dp-attention`，旧 flag 会直接报错）；校验端口是否空闲（实际监听的端口按版本和启动模式探测，例如是否开启 gRPC）、模型路径、设备是否空闲。
2. **启动**：日志写到任务目录的文件里；进程放进新的进程组。
3. **就绪判断**：轮询日志，判定 READY / CRASHED / HUNG / TIMEOUT。READY = 日志出现就绪行，且 `/health_generate` 返回 200；CRASHED = 进程退出，或日志命中错误模式；HUNG = 在 `stall_s`（默认 300 s [CS serving-benchmark-sweep]）内**所有进展信号都停了**：日志没有新输出、server 进程组的 CPU 时间不增长、GPU 利用率为 0、JIT / 编译缓存目录没有变化。只看日志会把长时间 JIT 编译误判为卡死（用户 aiter 调优手册记录过 watchdog 误杀编译）。TIMEOUT = 超过 `startup_s`（默认 1800 s [CS]）。**出错不静默重启**，记录事件并交给 agent。
4. **跑客户端**：workload 在 freeze 时冻结：用固定种子生成**请求文件**（每条请求的输入 token 和输出长度），记录哈希，两臂使用同一个文件（相同 ISL / OSL 的不同输入会改变 MoE 路由，所以只固定长度不够）。长度精确（`random-range-ratio=1.0`）；默认关闭 prefix cache（如果 workload 本身要测 prefix 命中，例如用户的 48K 案例，就在 spec 里写明冷 / 热缓存策略，并规定每次计时 bench 前的缓存状态）；prompt 数 = k × 并发（k 写进报告，默认 4，推断值）；chat template 参数两边一致。warmup 次数在 freeze 时校准：从多次 warmup 中找到指标稳定所需的次数（上限 `serving.max_warmup`，默认 3），之后固定。
5. **停止**：按确切 PID 停止进程组（SIGTERM → `stop_s` 超时 → SIGKILL）；**在宿主机侧确认设备已释放**（用 amd-smi 查看进程和显存，最长等待可配置）。没释放就把设备标记为 `tainted`，后续租约不再分配它，直到确认释放。
- **超时分层**：`startup_s`、`bench_s`（单次 bench）、`stop_s` 分别设置；整个验收的预算见 §6.4“预算检查”。`doom run` 的通用 `timeout_s` 不用于验收事务。
- 生命周期计数：每次启动（包括失败的启动、freeze、warmup、复核）都计入 `serving.max_lifecycles`。

### 6.3 SGLang 已核实的事实（本地 `/root/workspace/sglang`，规划时按当前版本复核）
- 就绪日志行：`The server is fired up and ready to roll!`（`python/sglang/srt/entrypoints/http_server.py`）；健康检查 `/health`、`/health_generate`（启动 / 关闭期间返回 503）。
- profiler：`/start_profile`、`/stop_profile`；请求参数 `output_dir`、`num_steps`、`activities`（CPU / GPU / MEM / RPD）、`profile_by_stage`、`record_shapes`（`managers/io_struct.py` 的 `ProfileReq`）；默认目录来自 `SGLANG_TORCH_PROFILER_DIR`（默认 /tmp，必须改）；每个 rank 输出文件名带 `TP-<rank>`。
- serving bench：`python/sglang/benchmark/serving.py`（random 数据集参数、`max-concurrency`、JSONL 输出，含 `median_tpot_ms` 等字段）。
- graph 捕获失败：`Capture cuda graph failed:`（`model_executor/runner/decode_cuda_graph_runner.py`）；不同 runner 的回退行为不一样，engagement gate 要检查实际 graph 状态，不能只搜一条日志。
- `SGLANG_USE_AITER` 在 HIP 上默认是 0；attention 后端单独配置，开了 aiter 环境变量不代表 attention 也走 aiter。
- 大 trace 导出时 worker 可能 OOM，只留下半截 raw json（用户 ATOM capture-trace skill 的记录）：profile 适配器要校验每个 rank 的文件都完整（gzip 可读、JSON 可解析、事件数 > 0）。

### 6.4 验收协议（所有层级共用一套算法）
**实验单元**：一次独立的测量单元。kernel / layer / step 是一次 bench 进程调用；serving 是一个完整的 server 生命周期（启动 → warmup → 计时 bench → 停止）。同一单元内的多次计时 bench 不是独立样本，只用来求这个单元的中位数。

**臂**：
- 增量验收（每个里程碑都做）：A = P（上一个已接受的里程碑；第一个里程碑之前就是冻结基线 F），B = C（候选）。这样落实“必须比上一里程碑快”，空改动拿不到历史收益。
- 累计验收：C 对 F。单元便宜（单元时长中位数 < `verify.cheap_unit_s`，默认 60 s）时，每次增量验收都作为第三臂一起测；单元昂贵（serving / step）时，每 `verify.cum_every` 个里程碑（默认 3）以及 `report --done` 时单独做一次 F 对 C。报告区分“直接实测的累计收益”和“由增量比值连乘推算的累计收益”，后者标为推算值并给出区间。

**单元顺序（预先确定，不能事后改）**：
- 两臂：块 k 的顺序为 `k` 为奇数时 AB、偶数时 BA，即 `AB BA AB BA …`。默认 `verify.blocks=4`（共 8 个单元），必须是偶数，这样对线性漂移是平衡的。
- 三臂（F, P, C）：Williams 设计，6 个块依次为 `FPC, PCF, CFP, CPF, PFC, FCP`，每个臂前面接每个其他臂的次数相同，可以平衡前一臂残留效应（myflow 记录过 TP2 下约 5% 的前一臂残留）。默认 `verify.blocks=6`（共 18 个单元），必须是 6 的倍数。
- 同一块内所有臂使用同一个种子 `DOOM_SEED = base_seed + k`（serving 使用同一个冻结的请求文件，§6.2）；不同块的种子不同。
- 每个单元都是新进程（或新的 server 生命周期），不复用进程。

**统计量**（指标先统一成“越大越好”：延迟类取倒数）：
- 块配对比值：`r_k = B_k / A_k`（三臂时分别求 C/P 和 C/F）。对多 case，先按 case 求 `r_k`，再按 `metric.aggregate`（默认 geomean，可带 `metric.weights`）聚合成块级比值。
- 效应估计：`r = median_k(r_k)`。
- 噪声：每个臂各单元值的相对半极差 `(max − min) / (2 × median)`，取各臂中的最大值作为 `noise`。freeze 时至少测 `freeze.units`（默认 4）个基线单元，得到任务的噪声底 `noise_floor`。
- 方向一致性（符号检验）：`n_pos = #{k : r_k > 1}`。要求 `n_pos ≥ k_min(n)`，其中 `k_min` 是单侧符号检验 p ≤ 0.11 时的最小值：n=4 → 4，n=6 → 5，n=8 → 7，n=10 → 8，n=12 → 9（规划文档给出公式和完整的表）。
- 阈值：`thr = max(metric.min_improve, 2 × noise)`。

**判定**（按顺序检查，第一条命中即为结论）：
1. `void`：任一单元被门禁判为无效（§6.5，例如 `regime_shift`、`jit_in_window`、`gpu_busy`、`protocol_error`）。数据留档，不参与判定，自动补测，补测计入上限（见下面“采样上限”）。
2. `noisy`：`noise > verify.max_noise`（半极差，默认 0.03 [myflow]；serving 默认 0.025，即全极差约 5%，对应 GEAK“单臂离散度超过约 5% 就作废”的经验 [GEAK method-e2e-ab-harness]，规划时用试点 A 的 A/A 数据确认）。
3. `drift`：参考臂 A 按时间顺序排列的值 `a_1..a_m`，`|a_m − a_1| / median(a) > thr` 并且 A 与 B 在时间上的趋势同向。结论为 inconclusive，不能接受；可以追加块（计入上限）。
4. `accepted`：`r ≥ 1 + thr`，且方向一致性满足。另外，如果两臂的单元值分布完全不重叠（B 的最差值优于 A 的最好值），额外标 `strong`，只作为附加证据，不是必要条件。
5. `stack`：`r ≥ 1 + thr`，但方向一致性不满足。**这是假设，不是收益**：不能用它 close 性能里程碑，不能把它当成下一轮的参考臂，也不能计入累计收益。要晋升，只能通过一次新的、预先登记的同层级验收（计入上限）。trace（例如逐 launch µs）只能用来解释机制，**不能改变 verdict**。
6. `regressed`：`r ≤ 1 − max(0.01, 2 × noise)`。
7. `flat`：其余情况。
- 逐 case 回退：任一 case 的 `r_case ≤ 1 − max(verify.max_case_regress, 2 × case_noise)` 时，单独列出并触发 gate。`max_case_regress` 默认 0.03（初稿值；myflow 默认 0.02）。serving 对每个并发档、每个指标（TTFT / TPOT / 吞吐 / 每 GPU 吞吐）都做同样的检查：主指标决定 verdict，次要指标回退触发 gate（用户 GDN 案例：TPOT 降了，c8 TTFT 却变差）。

**采样上限（防止“反复重测直到碰上一个好数”）**：
- 计数键 = （候选制品身份（§5.3），契约版本，比较的臂）。换 lane 名或重新 `ms prep`，只要制品身份相同，就算同一个键。
- 每个键最多 `verify.max_verdicts`（默认 2）次完整判定，第二次的用途是独立复现；`stack` 的追加验收算一次完整判定。`void` 单元的自动补测最多 `verify.max_void_retries`（默认 8，与 myflow `regime_retries` 一致），每次间隔 `regime_wait_s`。
- **最终结论使用该键下所有有效单元的合并数据**，不能只取最后一次。所有单元（包括 void）都写进事件日志，并出现在报告的分布点图里。

**预算检查**：`ms prep` 开始前，根据单元时长估计总耗时（单元数 × 单元中位时长 + 补测余量）。超过剩余预算时直接拒绝（退出码 3），并给出估计值。
**可判定性**：计划时必须写 `--expect`（预测收益）。`expect < 2 × noise_floor` 时，CLI 提示“这个 A/B 无法回答问题”，要求 `--force` 加理由，或改为先在更低层级筛选（GEAK `method-e2e-ab-harness`）。
**独立复核**：实测收益 > `verify.review_ratio`（默认 2.0）× 预测时，自动触发一次独立复核（GEAK 是 3× 且只针对精度 gate 放行的接受，见 §2.2）。复核 agent 必须用“每次 launch 省下的 µs × 次数”对账，并检查输出一致或精度，判定是“二阶收益”还是“输出损坏”；复核需要的额外测量计入同一个计数键。
**warm A/B**（第二批）：只用于真的能在同一 server 生命周期内切换的改动（例如通过 HTTP 接口切换的调度参数）。单元 = 同一 server 上的一次计时 bench，算法同上；每臂至少 5 个单元（GEAK 建议 5–7 个）。

### 6.5 机器状态门禁（共享机器，必须在 MVP-1 就做好）
开发机是共享的 8 卡机器（审阅时看到 16 个其他进程），历史上出过其他租户把数据污染到不能用的情况。flock 只能协调 doom 自己的进程，所以：
- **GPU 身份**：租约和锁用物理身份（PCI BDF / UUID，来自 amd-smi）作为键，不用可见编号；在单元开始前，把 `HIP_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` 的可见编号映射到物理身份并记录下来。这样不同容器里编号不同的同一张卡，锁也能对上（前提是锁目录是共享的）。
- **计时前后对整机所有 GPU 拍快照，计时期间持续采样**：后台采样器以 `machine.sample_hz`（默认 1 Hz）记录所有 GPU 的功耗、gfx 时钟、利用率、显存（`amd-smi metric --json`），每 10 s 记录一次进程列表（`amd-smi process --json`），同时记录主机的 `/proc/loadavg`、可用内存。amd-smi 不可用时用 rocm-smi；都不可用时标 `telemetry=unknown`，**未知不能当作空闲**：正式验收要求遥测可用，否则单元判 `unvalidated`（§6.7）。
- **污染规则**（任一条命中，单元判 `void` 并说明原因；阈值是推断值，用试点 A 校准）：计时期间租用的卡上出现非 doom 进程；租用的卡在超过 10% 的采样点上 gfx 时钟低于 freeze 中位数的 90%；邻卡（同一 xGMI 组）利用率在超过 10% 的采样点上 > `gpu.max_use`；主机 1 分钟负载 > 0.8 × CPU 核数；可用内存 < 10%；客户端请求出错（serving）。
- **租约门禁**：目标卡上有非 doom 进程、利用率 > `gpu.max_use`（默认 5% [myflow]）或显存占用 > `gpu.max_vram`（默认 20 GB [myflow]），就拒绝开始计时（`gpu_busy`），最长等待 `gpu.wait_s`（默认 3600 s）。多卡作业里任何一张卡不空闲就整体等待。看板上要显示等待原因。
- **canary**：一个代码固定的对照实现（例如固定 shape 的拷贝和 GEMM，作为 `DD_REF impl=canary` 由 doom 自己运行），freeze 时记录它的时长。每个块的开始和结束都跑一次，偏离超过 `verify.max_regime`（默认 0.02 [myflow]）时，这个块的单元判 `regime_shift`（void），等待 `regime_wait_s`（默认 300 s）后补测（补测次数受 §6.4 的上限约束）。myflow 实测过共享主机的时钟被限到约 78%，导致 15–22% 的变慢，持续几十分钟。
- **PMC / ATT**：doom 的“整机独占”只能保证没有其他 doom 作业，并且观察不到外部进程。因为不能保证宿主机上其他容器不在运行，PMC / ATT 采集还要过一个 `pmc` gate：按配置自动放行，或者由人确认。myflow 实测 PMC 会把所有卡的时钟钉在约 1.4 GHz。
- **JIT 窗口检测**：计时窗口里出现编译日志（Triton / FlyDSL / aiter 构建的日志模式，由适配器提供正则表），或 JIT / autotune 缓存目录有新文件，就判 `jit_in_window`（void）。用户 48K 案例里，首轮 autotune 多花了 33 s。
- **多卡任务串行调度**：两个多卡任务共享任何一张卡时不能同时运行（myflow 记录过 spin 同步的作业因共享 GPU 而死锁）。
- **跨容器**：锁目录默认 `$DOOM_HOME/locks`。多个容器共享 GPU 但不共享这个目录时，flock 互相看不见，只能靠上面的外部进程检测；容器内能不能看到其他容器的进程，由 spike S3 确认。`lease.dir` 可配置，便于以后放到共享挂载上。

### 6.6 防谎报
**威胁模型**：防的是 agent 的无心之失和“走捷径”（改 oracle、挑数、用旧数字、本地未提交的改动），不防有意、全面地伪造所有本地文件。
- oracle 和测量契约的哈希；事件哈希链；报告数字从原始日志重算（`doom audit`）。
- **证据清单**：每个单元的原始日志、`DD_*` 输出、遥测文件和 trace 的哈希都写进该单元的事件里。这样哈希链覆盖证据本身，而不只是汇总值。
- **锚定等级**：每次 `ms close` 把当前链头写进提交信息的 trailer（`Doom-Chain: <seq>:<hash>`）。这只是 `local` 锚，因为同一个 agent 也能重写本地 git。只有推送到远端（MVP-1）或通过 notify 发到外部并拿到回执（MVP-3）之后，才标为 `external`。报告里写明每个里程碑的锚定等级。
- 运行结束时，任何 target 仓库的范围内有未提交改动，判 `dirty_run`（无效）；dep 仓库有任何改动也判 `dirty_run`。
- 每次运行前清掉范围内的 `__pycache__`，并设置 `PYTHONDONTWRITEBYTECODE=1`（myflow 记录过：同一秒、同样大小的源码修改，会用到旧的 .pyc）。
- 被测源码的哈希在运行开始和结束时必须一致。
- `try` 的自测数字和 `ms prep` 的官方数字在所有输出里都分开标注，报告只用官方数字。

### 6.7 验收 gate
**gate 结果只有四种**：`pass`、`fail`、`unvalidated`（必需的证据拿不到）、`n/a`（这个 gate 对当前层级不适用）。**`unvalidated` 不是 `pass`**：任何必需 gate 为 `unvalidated` 时，都不能接受性能里程碑。可选依赖缺失只能让辅助分析跳过，不能让必需 gate 被跳过。

**各层级的 gate 适用矩阵**（必需 = R，可选 = O，不适用 = —；规划文档可以细化，但不能把 R 降为 O）：
| gate | kernel | layer | step | serving |
|---|---|---|---|---|
| correctness（任务的正确性命令） | R | R | R | O |
| engagement | R（observed） | R（observed） | R（observed） | R（observed；调优类为 value） |
| parity（任务定义的数值 / 输出一致性） | — | R | R | R（四哈希） |
| accuracy 冒烟（4 类 prompt） | — | — | O | R |
| gsm8k | — | — | — | 量化任务 R，其他 O |
| review（收益超预测） | 触发时 R | 触发时 R | 触发时 R | 触发时 R |

- **correctness**：任务的正确性命令；kernel 级要求输出缓冲预填 sentinel（claude-skills `kernel-optimization-loop`）。
- **engagement**（三级证据，按 playbook 要求的级别判定）：
  1. `declared`：bench 打印的 `DD_ENGAGE`，只是声明。
  2. `observed`：工具自己采集的证据。可以是短窗口 `rocprofv3 --kernel-trace` 里出现期望的 kernel 名（正则），也可以是框架日志命中期望的行，并且候选臂出现、参考臂不出现（例如试点 A 的 `first pipelined`、ATOM 的 `[atom] ATOM model class`），还可以是 overlay 计数 wrapper 报告的调用次数 > 0。
  3. `value`：从运行中的进程读出实际生效的配置值（调优表选中的 tile、launch 参数、运行时分支依据的量），与期望值逐项比对。调优表和常数调优类改动**必须达到 value 级**（MVP-2，随 `playbook-tuning` 一起实现）。
  graph 路径要证明 engagement 发生在捕获区域内，而不只是模块注入时。期望路径没有执行时判 `fail`（`not_engaged`）。
- **parity**：kernel / layer / step 用任务定义的数值比较（容差冻结在 oracle 里）。serving 用 greedy、固定种子、`ignore_eos`、固定一组 prompt：先对参考臂测两次哈希，再对候选臂测两次（共四个哈希）。参考臂自己就不确定时，parity 判 `n/a`，原因写 `baseline_nondeterministic`，**同时 accuracy 冒烟从 O 升为 R**，结论里写明。除了逐字节对比，还提供 token 级匹配率和首个分歧位置。
- **accuracy**：
  - **4 类 prompt 冒烟测试**：数学、代码、中文、多步推理，每类至少 5 条。出现乱码（不可打印字符比例、重复 n-gram 比例超过阈值）、截断、空输出、答案错误（有标准答案的题）都判失败。思路参考 agent_skills / claude-skills 的 `atom-accuracy-check` / `atom-sglang-plugin`，prompt 集自己写。
  - **gsm8k**：5-shot、greedy、固定种子、200 题，`cand_em ≥ base_em − 0.01` 才通过（GEAK `README.md` 和 `scripts/gsm8k_eval.py` 的协议）。容差写死在任务冻结的 oracle 里，改动即判 `oracle_modified`。题目数据缺失时判 `unvalidated`。
- **review**：收益超过预测太多时的独立复核（§6.4）。

## 7. 给人读的报告（重点）

| 报告 | 生成时机 | 读者 | 内容 | 批次 |
|---|---|---|---|---|
| 里程碑卡（即提交信息） | 每次 `doom ms close` | 看 GitHub 的人 | 做了什么 / 为什么 / 与计划的差异 / ≤20 行伪代码 diff / 性能（官方数字、噪声、判定）/ 覆盖 / 下一步 / `Doom-Chain` trailer | 1 |
| 分诊报告 `triage.md` | 每次分诊 | 决策者 | 瓶颈画像、两种排序、杠杆阶梯、各项上限、unresolvable 候选、limitations | 2 |
| 最终报告 `REPORT.md` | `doom report` | 所有人 | 最终数字 + 审计结果、全部里程碑、死路、决策（含代决）、学习报告索引 | 1（简版）/ 3（完整） |
| 入口设计文档 | 每个里程碑由复核 agent 更新 | tech lead，10 分钟读完 | 是什么 → 用法 → 设计 → 性能与精度 → 测试覆盖 → 风险，正文 ≤150 行 | 3 |
| **阶段学习报告** `LEARN-R<k>.md` | 每轮结束、切换优化类别、或手动 `doom learn` | 想学习的工程师 | 见下 | 3 |

**阶段学习报告的结构**（模板 `templates/LEARN.md`）：
1. 一句话结论 + 关键数字。
2. 问题画像：优化前时间花在哪里，用通俗语言说清是哪种瓶颈。
3. 做了什么、为什么有效：每个有效改动讲清原理，配一张前后对比图。
4. 试过但没用的（死路）：做法、预期、实测、原因。这是最有学习价值的部分。
5. 预测 vs 实测：每个里程碑的 `--expect` 和实测值放在一起，偏差大的要写“我们对它的理解错在哪”。
6. 可迁移的结论：换模型、换硬件后哪些还成立，写明适用条件（gfx、框架、阶段、并行布局、规模）。
7. 延伸阅读：相关经验卡和 claude-skills 方法论的链接（带 commit）。

生成规则：
- **数字和图由工具从事件日志生成；agent 只写叙述段落**。叙述里的**实验结果数值**（收益、时长、占比、噪声等）必须用带类型的占位符引用，由工具渲染，例如 `{{M3:serving:c16:tpot_ms:r_inc}}`。占位符包含任务、里程碑或轮次、层级、case、指标、统计量，渲染时自动带上单位和 verdict（例如 `+10.4%（accepted, strong）`）；引用 `stack` 或 `void` 的值时，渲染结果会醒目标注。允许出现的非结果数字：标识符和配置常量（模型名、版本、shape、chunk 数、并发档），以及带 `[来源]` 的外部数字（例如引用 GEAK 的 +26.9%）。`doom learn --check` 报错的情况：代码片段和引用之外出现的百分号、倍数、带单位的数值，以及中文数字加单位。这个机制保证数字有出处，但**不能保证选对了数字**（例如把累计收益当增量收益，或引用了另一个 workload 的数），所以复核 agent 还要检查数字的选择、语义和因果解释。
- 叙述的字数上限：第 1 节 ≤80 字，第 2–6 节每节 ≤400 字，每条死路 ≤150 字。
- **SVG 图**（`doom/report/svg.py`，用标准库手写，不依赖 matplotlib）：① 各轮时间分解堆叠条形图（来源：每轮 `signals.json` 中**互斥**的时间分区：计算 / 暴露的通信 / 空闲等；不互斥的信号，例如 dispatch floor 和 roofline 上限，单独画，不能叠在一起）；② 性能轨迹图（各里程碑官方数字 + 噪声带）；③ A/B 分布点图（每个生命周期 / 每轮一个点，能直观看出 `accepted` 和 `stack` 的区别）；④ overlap 前后的时间线示意（来源：正式 profile 的一个代表性 step，每个 stream 一行）；⑤ 预测 vs 实测散点图。
- 由一个独立的 reviewer agent 核对因果叙述，结果写进报告末尾。
- 可选“听讲测试”（teachback）放第二批：让一个只读子 agent 读完报告后答题，判断读者能不能看懂（myflow `templates/TEACHBACK.md` 的思路，题目自己写）。
- 输出 Markdown 和静态 HTML，看板里可以直接浏览。

**知识回流**：
- 每份学习报告沉淀 ≤3 张经验卡（`knowledge/cards/*.md`）。frontmatter：`name`、`kind`（technique | dead-end | measurement | pitfall）、`summary`（≤140 字符）、`applies`（结构化：gfx、framework、category、regime）、`confidence`、`confirms`（被多少个任务验证过）、`last_seen`、`evidence`（任务 id + 里程碑 / 事件 seq）、`source`。正文 ≤40 行，只用相对数字。
- `doom kb check` 重新生成 `knowledge/INDEX.md`，并检查长度、重复（name 相同或 summary 的词集合相似度 > 0.8）、绝对数字（带 µs / ms / GB/s / TFLOPS 等单位的数值，比例和倍数除外）。
- 第一张卡来自用户的 Qwen3.5 SDMA AR overlap 案例（试点 A 复现后写）。
- `doom kb promote`（第二批）：把 `confirms ≥ 2` 的规律整理成给 claude-skills 的修改建议（PR 草稿，人工批准）。

## 8. CLI

### 8.1 命令（标注批次：1 = MVP-1，2 = MVP-2，3 = MVP-3，L = 第二批以后）

| 谁用 | 命令 |
|---|---|
| 人 | `status [task] [M3\|A7] [--lane L]`(1)、`serve`（网页看板）(3)、`steer <task> "…" [--stop]`(1)、`watch` / `notify`(3)、`revive start\|stop\|status <task>`(3) |
| 编排者 | `new <id> --repo R[,R2…] --goal G --target X [--kind kernel\|layer\|pipeline] [--level …] [--parent P]`(1)、`set key=value --why`(1)、`preflight`(1)、`profile`(2)、`analyze`(2)、`triage`(2)、`next`(1 简版 / 2 完整)、`brief "…" [--ask] [--gate K]`(1)、`decide "…" --gate K --quote "<原话>" [--default] [--delegate H]`(1)、`freeze`(1)、`ms plan\|bootstrap\|prep\|review\|close\|push\|drop\|revoke`(1)、`extract`(3)、`overlay apply\|drop\|status`(1：env / file-deploy / worktree；3：pymod)、`await`(1)、`learn [--check]`(3)、`report [--done]`(1 简版)、`audit`(1) |
| 实现者 | `lane new\|set\|list`(1)、`try --lane L --idea "…" --expect X [--no-bench] [--quick]`(1)、`run -- <cmd> [--machine-exclusive] [--gpus N]`(1)、`note "…" [--kind finding\|deadend\|survey\|plan\|summary\|lesson] [--ack N]`(1) |
| 设置 | `hw show\|calibrate`(2)、`lease status\|release --stale`(1)、`kb search\|new\|check`(3)、`kb promote`(L)、`config`(1)、`install-skills [--user\|--project R] [--runtime claude\|copilot\|both]`(1)、`selftest`(1) |

### 8.2 退出码与提醒
退出码：0 成功 · 1 检查未通过 · 2 错误 · 3 被守卫拒绝（预算用尽、问题未答、已停止、停滞、收尾条件未满足、门禁失败）。每条命令的输出末尾附上“doom 提醒”（守卫预警、未确认的 steer、待办），agent 必须先处理提醒再继续。所有命令都支持 `--json`，输出机器可读结果（skill 里让 agent 优先用 `--json`）。

### 8.3 守卫与活性（默认值来自 myflow，规划时可以调整，但要写明理由）
- 预算：`max_attempts=40`、`max_hours=24`、`max_no_improve=10`、`max_fail_streak=4`；`timeout_s=1800` 只用于 `try` / `run` 的单条命令。验收事务用 §6.2 的分层超时（`startup_s` / `bench_s` / `stop_s`）和 §6.4 的预算检查。serving 任务另有 `serving.max_lifecycles`（默认 60，推断值；计数规则见 §6.2）。
- 活性：`heartbeat_min=30`、`spin_min=120`、`report_min=60`。
  - `await_user`：已转达 gate，agent 超过 heartbeat 没有动作。
  - `no_record`：超过 heartbeat 没调用 doom，但 worktree / 文档的修改时间显示在干活。
  - `stale`：没调用 doom，也没有文件变化（1× heartbeat 预警，3× 严重）。
  - `spin`：最近在调用 doom，但超过 `spin_min` 没有进展事件，也没有文件变化。
  - `no_report`：有进展但超过 `report_min` 没汇报。
  - `run_lost`：有一个运行超过 `timeout + 300 s` 还没结束记录。
- revive（第三批）：每 5 分钟检查一次；任务未完成、未停止、没有待答问题、没有运行中的 `doom run`，且 60 分钟没有活动时，用 `claude -p` 或 `copilot -p` 续跑；每天最多 6 次，连续 2 次续跑都没有进展就停止并通知（myflow 默认值）。续跑时给新会话的交接内容按 claude-skills `handoff` 的结构，由 `doom status --handoff` 生成。

## 9. 仓库结构

```
doomsday/
├── bin/doom                     CLI 入口（python3 -m doom）
├── NOTICE                       引用的 Apache-2.0 代码（GEAK）出处登记
├── doom/
│   ├── cli.py core.py events.py 命令分发、任务与状态机、事件哈希链、配置（$DOOM_HOME/config.json；环境变量前缀 DOOM_）
│   ├── schema.py                task.json 校验（标准库手写，未知字段告警不报错）
│   ├── guard.py                 守卫与活性
│   ├── lease.py machine.py      GPU 租约；amd-smi / rocm-smi 快照、canary、门禁
│   ├── gitops.py ms.py          多仓库 worktree / lane / 里程碑 / 推送 / 撤回
│   ├── runner.py verify.py      运行、超时、§6.4 的统一验收算法（两臂 / 三臂块设计、符号检验、采样上限）、噪声、预测检查
│   ├── protocol.py              DD_* 行解析
│   ├── hw/                      table.py（卡型表，带来源）calibrate.py
│   ├── profile/                 model.py torch_trace.py rocprof_csv.py rocprof_json.py rocpd.py steps.py
│   ├── triage/                  analyzers.py rules.py ladder.py ceiling.py
│   ├── adapters/                cmd.py（kernel / layer / step）serving/{base,sglang}.py（vllm.py、atom.py 第二批）
│   ├── gates/                   correctness.py engage.py parity.py accuracy.py review.py
│   ├── overlay.py extract.py    overlay 类型；kernel 子任务抽取
│   ├── report/                  card.py entry.py learn.py final.py svg.py audit.py html.py
│   ├── serve.py notify.py revive.py kb.py
│   └── runtime/                 claude_code.py copilot.py
├── skills/
│   ├── doom-orchestrator/ doom-triage/ doom-lane/ doom-review/ doom-measure/ doom-learn/
│   └── playbook-{kernel,launch,tuning,comm-overlap,sched}/   （第二批：quant,task-parallel,layout,specdec）
├── knowledge/ cards/ triage/ INDEX.md
├── templates/ SPEC.md task.kernel.json task.layer.json task.pipeline.json LEARN.md ENTRY.md card.md lane_brief.md
├── examples/ toy-kernel/ toy-pipeline/ moe-layer-tp/（试点 A 模板）
├── scripts/check_skills.py
├── .claude-plugin/              Claude Code 插件清单（plugin.json / marketplace.json）
├── docs/DESIGN.md
└── tests/ fixtures/{traces,amdsmi,servers,repos}/ crosscheck/
```

任务数据目录：`$DOOM_HOME/tasks/<id>/`（默认 `/root/workspace/.doomsday/tasks/<id>/`），包含 task.json、SPEC.md、events.jsonl、.events.head、STATUS.md、dashboard.html、env_report.json、runs/、lanes/、wt/<lane>/<repo>/、milestones/、notes/、tools/、profile/、triage/、overlay/、reports/、cache/<lane>/。
**trace 保留策略**：profile 目录有配额（默认每任务 20 GB，可配置）；超过时只保留每轮的正式 profile 和 `signals.json`，旧的映射 profile 只留摘要。

## 10. 实施阶段（规划时细化；每个阶段的完成标准都要有测试覆盖）

**原则**：先把“数字可信”做扎实，用一个已知答案的真实试点验证测量链，再做自动分诊。初稿把 profile / 分诊放在测量适配器之前，但第一个试点（通信 overlap）根本用不到分诊，却离不开多卡测量和门禁；分诊没有可信的验收也没有意义。

**规模预估**：粗估核心约 15–17k 行（MVP-1 约 6.5k、MVP-2 约 5k、MVP-3 约 4.5k），测试另计约 6k 行。初稿估的 6–10k 偏低（myflow 只做单 kernel 就有约 8.6k 行）。**这只是粗估，不是交付承诺**：规划文档里要按模块给出你自己的估计。MVP-1 先按试点 A 的需要打通一条纵向闭环（P0 → P1 → P2 → P3a → P4a），试点用不到的通用能力推迟，之后再根据实际代码量重估。

### MVP-1：可信测量 + 试点 A（类别由人指定，走 §3 的人工路线，不经过自动分诊）

| 阶段 | 内容 | 完成标准 |
|---|---|---|
| **P0 骨架** | 仓库、CLI 框架（argparse 子命令、`--json`）、task.json schema（kind / level / screen_levels / metric / repos / commands / scope / gpu / lease / budget / verify / serving / gates / git / doc / tests / perf / triage / hw）、事件哈希链、配置、`DOOM_HOME`、`selftest` | `doom new` 能建单仓库和多仓库任务；改动事件日志后 `doom audit` 失败；单元测试通过 |
| **P1 可信执行** | freeze（每仓库基线 commit、oracle 哈希、不变量契约、freeze 单元得到噪声底）；多仓库 lane worktree 与缓存隔离；`try`（快照提交 → 正确性 → bench → 解析 → 记录）；GPU 租约（物理身份、单卡 / 多卡全有或全无 / 整机独占 / 陈旧锁清理）；超时杀进程组；`dirty_run`；守卫与活性 | 用 toy 仓库（CPU）跑通；改 oracle 被识破；依赖 git 忽略的本地文件带来的“提速”在干净 worktree 里复现不了；dep 仓库被改判 `dirty_run`；两个进程抢同一组卡时全有或全无 |
| **P2 里程碑与 git** | `ms plan / bootstrap / prep / review / close / push / drop / revoke`；人工路线的状态机；多仓库提交 + 统一 tag + 分阶段推送到本地 bare remote；spec / plan / 偏离承诺 gate；delegate / steer / `note --ack`；里程碑卡；`report` 简版；`Doom-Chain` trailer | toy 演示能走完 M1 并推送到本地 bare remote；没有提升的里程碑被拒绝；比基线快但不比上一里程碑快的也被拒绝；推送中途失败后能续推 |
| **P3a 测量与门禁** | `DD_*` 协议（主键、冻结的 case 集合、`protocol_error`）；`cmd` 适配器（多卡）；§6.4 的统一验收算法（两臂 / 三臂、符号检验、void / noisy / drift / stack、采样上限、预算检查、可判定性）；`machine.py`（物理身份、持续采样、污染规则、canary、JIT 窗口） | 合成数据上能正确给出 accepted / stack / noisy / drift / regressed / flat；超过采样上限后拒绝；fake amd-smi 的场景（空闲 / 目标卡外部进程 / 邻卡负载 / 时钟被限 / 计时中途出现外部进程 / 不可用）都判定正确；`jit_in_window` 被识别；预测低于噪声底时给出提示 |
| **P4a 验收 gate** | gate 框架（四种结果、适用矩阵、`unvalidated` 阻断）；correctness；engagement 的 declared / observed（日志模式、rocprofv3 短窗口 kernel 名、计数 wrapper）；按类型的 `assert_legs_differ`；任务定义的 parity；收益超预测时的复核触发 | 用例覆盖：路径没被执行时被拒；声明了但 observed 里没有的被拒；env overlay 两臂文件相同但环境不同时**不会**被误拒；必需证据缺失时判 `unvalidated` 并阻断；收益不合理时触发复核 |
| **P8a 最小 skills** | `doom-orchestrator`、`doom-lane`、`doom-review`、`doom-measure` 和 `playbook-comm-overlap` 草稿；`scripts/check_skills.py`；`install-skills` | check_skills 通过；两种运行时都能发现这些 skill（按 spike S7 的结论） |
| **试点 A** | 复现用户的 Qwen3.5-35B-A3B-FP8 TP2 SDMA AR overlap。repo = `/root/workspace/qwen35_35b_tp2_ar_overlap/sglang_sdma`（提交 `e7095ae815`，作为 dep 固定）；kind=pipeline，人工路线，类别 comm-overlap；level=serving，`lifecycle=external`；bench = 包装 `prefill_bench.sh` 的脚本：一次调用 = 一个 server 生命周期，16×12K、输出长度 1 的 prefill-only 吞吐，第 1 个 seed 作 warmup，后 3 个计时，打印 `DD_METRIC`；臂只用 `env` overlay 区分：`SGLANG_QWEN35_SDMA_AR=0` 对 `=1`，`SGLANG_QWEN35_SDMA_AR_CHUNKS ∈ {2,4,8}` 各一条 lane；engagement = server 日志 `first pipelined`（候选臂 ≥1、参考臂 0）；parity = 原有的 `greedy_probe.py` / `logprob_probe.py`（S5 确认用法和容差） | **预先登记，不能事后改**：① 测量链：freeze 的 A/A 噪声 ≤ 3%（半极差）；chunks=4 对关闭的验收不是 void / noisy，且两次完整判定结论一致。② 复现：chunks=4 的 `r ≥ 1.10`（历史值 +21% 的一半）判“已复现”；`1 + thr ≤ r < 1.10` 判“部分复现”，写一张说明差异的卡；`r < 1 + thr` 判“未复现”，此时先停下诊断（工具、环境、还是原型），诊断清楚之前不进入 MVP-2。③ 排序：只有历史差值（4 对 2 约 5%、4 对 8 约 12%）> 2 × noise_floor 时才检验对应的一对，否则结论写“无法区分”，这也是预先接受的结果。④ engagement 和 parity 通过。⑤ 写出第一张经验卡和一份简版报告。**退出条件**：S5 发现原型在当前环境（ROCm 7.14 / mori）跑不起来，且修复超过 1 天时，改用 S5 推荐的备选试点，并先问我 |

说明：试点 A 用的是 eager EXTEND 路径（原型只对 TP2 eager EXTEND、token 数 ≥ 2048 的 batch 生效），不是 graph replay 的 layer 基准。所以它验证的是“serving 级 env 杠杆 + 外部生命周期”这条测量链，layer 级多卡 bench 留给 MVP-2 之后的新 overlap 任务。

### MVP-2：profile + 自动分诊 + serving 验收

| 阶段 | 内容 | 完成标准 |
|---|---|---|
| **P5 profile 与分析器** | 统一事件模型；解析 torch profiler chrome trace（`.json` / `.json.gz`，按 spike S1 结论决定是否流式解析）、rocprofv3 CSV / JSON / rocpd；步长切分；第一批 7 个分析器；profiler 膨胀系数；交叉校验测试（可选依赖可用时） | `tests/fixtures/traces/` 里的合成 trace（单 rank；双 rank 起点错开；多 stream；通信未遮盖；launch-bound；memory-bound 贴近 roofline；文件截断 / 损坏）逐个断言各信号的数值；2 份裁剪后的真实 trace 能跑通且结果与 claude-skills 脚本交叉校验的差异 <5% 或有解释 |
| **P6 自动分诊** | 第一批规则 R1–R3、R5–R7、上限公式、杠杆阶梯排序、两种排序、unresolvable 标记、`triage.md`、`doom next` 完整版、上限低于目标时挂起 gate | 每份 fixture 都分到预期类别并排出预期顺序；§12.4 的 3 个场景演算结果与实现一致；生成的 `triage.md` 能读 |
| **P3b serving** | `serving/base.py` + `sglang.py`（含 ATOM 插件检查）：flag 探测、dry-run、doom 管理的生命周期、就绪判定（多信号 HUNG）、宿主机侧设备释放检查、请求文件冻结、warmup 校准；serving 的四哈希 parity 和 4 类冒烟；engagement 的 value 级（随 `playbook-tuning`）；`hw calibrate` | fake server 脚本的结局（READY / CRASHED / 长时间 JIT 但不是 HUNG / 真正 HUNG / TIMEOUT / 设备未释放 / 端口冲突 / 旧 flag 被拒）都判定正确；参考臂自身不确定时 parity 判 n/a，冒烟升为必需 |
| **P4b 精度** | gsm8k 适配器（通过 server HTTP 用 urllib 调用，不依赖 requests；题目数据缺失时降级提示） | 模拟 server 上的通过 / 失败判定正确；容差被改动时判 `oracle_modified` |
| **试点 B** | 整模型 decode 任务（step + serving），例如 Qwen3.5-35B TP2 decode：preflight → profile → 分诊 → 至少一个 tier 0 / 1 杠杆走完 serving 验收 | 分诊输出有依据、有上限；至少一个里程碑通过 serving 交替生命周期验收，或者以有记录的死路结束 |

### MVP-3：递归、完整报告、运维、知识

| 阶段 | 内容 | 完成标准 |
|---|---|---|
| **P7 两层递归** | 父子任务；`doom extract`（用 pymod overlay 捕获真实 shape 和参考 I/O，参考 GEAK `scripts/capture_shapes.py`）生成不可变的单测任务；子任务 patch 以 overlay lane 回到父任务；父任务按主验收层级再验收 | toy-pipeline：父任务分诊出一个 kernel → 抽成子任务 → 子任务提速 → 回填 → 父任务验收通过；另做一个“单独测有提速、端到端无收益”的反例，父任务要拒绝它 |
| **P9 报告** | 入口文档、LEARN 报告（叙述占位符 + 裸数字检查 + 5 类 SVG）、REPORT 完整版和审计、HTML | toy 任务能生成全部报告；叙述里写裸数字时 `learn --check` 失败；改动原始日志后审计失败 |
| **P8b skills** | 其余核心 skill 和第一批 playbook（kernel、launch、tuning、sched） | check_skills 通过 |
| **P10 运维** | `serve` 看板、`watch` / `notify`（json / slack / feishu / wecom / ntfy；webhook 密钥只放配置文件）、`revive` | 看板能渲染 toy 任务；notify 有 dry-run；revive 的判定逻辑有单元测试 |
| **P11 知识回流** | 经验卡、索引、`kb check`；规则预测 vs 实测的记录展示 | `kb check` 能抓出超长卡片、重复卡片、绝对数字 |
| **P12 示例** | `examples/toy-pipeline/demo.sh`：纯 CPU、约 1 分钟，模拟完整两层流程（分诊 → 配置杠杆 → 通信 overlap lane → kernel 子任务 → 回填 → 学习报告）；`examples/moe-layer-tp/`：由试点 A 整理的真实模板 | 在没有 GPU 的机器上 demo 能跑通；真实模板写清楚要填哪些字段 |

### 第二批（MVP-3 之后再规划）
分析器 serial chain / precision map / serving knee；规则 R4、R8–R10 和对应 playbook（量化、任务并行、并行布局、投机解码）；warm A/B 协议 (c)；vLLM 与 ATOM 原生 server 适配器；MI300X / MI355X 校准；teachback；`kb promote`；规则置信度自动校准。**放到第二批的原因**：缺少可信的依赖证据（serial chain）、缺方法论（量化、并行布局、任务并行）、或第一批试点用不到。

**可以并行开发的部分**：P0 完成后，P5 的解析器和分析器（纯数据处理）可以和 P1–P2 并行；skill 草稿可以随时写；P10 看板在 P2 之后就能开始。

## 11. 测试策略与风险

### 11.1 测试策略（规划文档里展开到每个阶段的测试清单）
- **toy 仓库**（CPU）：用可控耗时的 Python 实现模拟 kernel；包含三个陷阱：git 忽略的本地文件带来的“提速”、修改 oracle、修改 dep 仓库。
- **fake amd-smi**：一组 JSON 场景（空闲、目标卡外部进程、邻卡负载、时钟被限、命令不可用），通过 `DOOM_AMDSMI_CMD` 注入。
- **fake server**：一个可配置结局的脚本（READY / CRASHED / HUNG / TIMEOUT / 不释放设备 / 端口冲突 / 拒绝旧 flag），模拟 SGLang 的日志行和 `/health_generate`。
- **trace fixture**：合成 trace 由 `tests/fixtures/traces/make_*.py` 生成（可复现、几 KB）；真实 trace 从 §2.0c 的文件裁剪出几个 step（每个 ≤2 MB gz），裁剪脚本和来源记录在 `tests/fixtures/traces/README.md`。
- **交叉校验**（`tests/crosscheck/`，可选依赖缺失时 skip）：claude-skills sglang-torch-profiler 脚本、TraceLens。
- **GPU 冒烟**（`DOOM_TEST_GPU=1`）：canary、`hw calibrate`、rocprofv3 短窗口 engagement。

### 11.2 风险（规划文档里扩展成完整的风险登记表）
- 代码量大，严格按阶段推进，不要一次铺开。
- serving 验收很慢（默认 4 块 = 8 个生命周期；试点 A 的单个生命周期约十几分钟，一次完整验收约 2 小时，S5 会实测）：采用“低层级先筛、高层级确认”，并用可判定性检查避免花钱买噪声。
- 共享机器：其他租户的负载和限频会让测量失效；门禁会让任务长时间等待，需要在看板上显示等待原因。
- 容器内的 amd-smi 可能看不到其他容器的进程（spike S3 验证）；看不到时只能依赖 canary 和遥测。
- rocprofv3 / torch profiler / SGLang 的格式和 flag 会随版本变化：解析器先自检，出问题就降级，并在报告里写明。
- 大 trace 的解析内存和时间（spike S1）。
- 量化类任务的精度参考和容差，必须在 spec gate 里一次问清。
- 多仓库 worktree：aiter 有子模块，worktree 创建成本高、JIT 产物大（spike S8）。需要给 worktree、JIT 缓存和 trace 设硬预算和清理条件；被清理的原始证据要在事件里留哈希和“已清理”标记，审计时显示 `evidence_pruned`，而不是失败。
- 试点 A 的原型基于较旧的 SGLang 分支，可能在当前环境里跑不起来（spike S5，退出条件见 §10）。
- 采样上限和门禁太严时，任务会一直卡在 void / noisy：看板和 `doom next` 要给出原因，并建议调整（例如换一组更安静的卡、改到夜间运行），而不是自动放宽阈值。
- 推断的阈值（R3、R4、R6、污染规则、`eff`、阶梯提前的 3×、k=4）在试点后都可能需要重新校准；每次修改阈值都是一次契约变更，要记录。

## 12. 第一步：深度规划（现在就做，不写实现代码）

### 12.1 做法
1. **调研**：读完 §2 的必读项目、`Doomsday_Review.md` 和 §2.0c 的本地材料。可以派只读子 agent 并行调研不同仓库，但每个子 agent 都要带回具体文件路径和关键结论，由你汇总。审阅时已核实的事实不用重复调研，只需抽查。
2. **做 spike**（§12.3），把结论写进规划文档。
3. **追问需求**：§12.2 已拍板的不要再问。把你发现的**新**歧义、矛盾、缺失一次性列出来问我，每个问题都附上推荐答案和理由，我可以直接回“按推荐”。不要一个一个问。
4. **写规划文档**：在当前目录写 `planning/PLAN.md`（中文），必要时拆出附录 `planning/*.md`。
5. **自我审查**：写完后派一个独立的子 agent 扮演挑剔的评审，专门找设计漏洞、过度设计、遗漏的风险；你根据评审意见修改，并在文档末尾附上“评审意见与处理”。
6. **交给我审阅**：用 ≤20 行总结规划要点和需要我拍板的决定，然后**停下来等我批准**。

### 12.2 已拍板的决定（不要再问）
- 项目名 Doomsday，CLI `doom`，包名 `doom`，仓库目录 `doomsday/`；数据目录 `/root/workspace/.doomsday`（`DOOM_HOME` 可覆盖）。
- 阶段顺序：测量优先（MVP-1 → 试点 A → MVP-2 → 试点 B → MVP-3）。
- v1 支持多仓库任务（lane = 一组 worktree）。
- 第一批框架：SGLang（ATOM 作为插件走同一适配器）；vLLM 和 ATOM 原生 server 放第二批。
- 硬件：MI308X 先校准验证；MI300X、MI355X 先只录入规格书数值，标 `uncalibrated`。
- trace 分析：自写标准库事件模型和分析器；claude-skills 脚本和 TraceLens 只做交叉校验。
- 第一个试点：复现 Qwen3.5-35B TP2 SDMA AR overlap（serving 级 prefill-only 吞吐、env 杠杆、外部生命周期），验证测量链；完成标准见 §10。
- 精度：4 类 prompt 冒烟测试常开；量化任务必须过 gsm8k（5-shot、greedy、200 题、容差 0.01）。

### 12.3 必做的可行性 spike（放在 `planning/spikes/`，每个写明验证了什么、结论、对设计的影响）
| # | 验证什么 | 怎么做 |
|---|---|---|
| S1 | 标准库处理大 trace 的完整链路：内存和耗时 | 对 `report/qwen38-traces-20261104/` 的双 rank（各 36 MB gz）和 `qwen38_48k_bench/profile_cmp/` 的一个（约 130 MB gz）跑完整链路：加载 → 转成统一事件模型 → 排序 → 区间并集 → idle / exposed comm 原型计算。记录各步骤的峰值 RSS 和耗时。超过 4 GB 或 120 s 时，设计流式解析 `traceEvents` 数组或按时间窗口裁剪 |
| S2 | rocprofv3（ROCm 7.14）的输出格式 | 对一个很小的 torch / HIP 程序跑 `--kernel-trace --output-format csv,json,rocpd`；记录 CSV 列名、rocpd 的表 / 视图、多进程时的文件命名；用标准库 `sqlite3` 读 rocpd |
| S3 | amd-smi 在容器里的能力 | `amd-smi metric --json`、`amd-smi process --json` 的字段；能否看到其他容器的进程；时钟 / 功耗字段名；rocm-smi 的后备方案 |
| S4 | SGLang 生命周期（本地版本） | `--help` 能否用来探测 flag；就绪行、`/health_generate`；profile 文件命名；停止后显存释放的时间；端口约束。能起小模型就起，不能起就只做静态核实 |
| S5 | 试点 A 的可行性 | 原型在 `qwen35_35b_tp2_ar_overlap/sglang_sdma`（提交 `e7095ae815`），测量脚本是 `prefill_bench.sh` / `serve.sh` / `stop.sh`。确认在当前环境（ROCm 7.14、mori、模型路径、GPU 空闲情况）下能跑通；测出单个生命周期的耗时，并据此算出一次完整验收的耗时；确认 `first pipelined` 日志和 `greedy_probe.py` / `logprob_probe.py` 的用法与容差；把包装脚本改成打印 `DD_METRIC`。跑不通时给出备选试点（例如同目录下 GDN 的 aiter 后端切换，env 级杠杆，但收益接近噪声），并估计修复成本 |
| S6 | MI308X 微基准 | 用 torch 测：流式拷贝的可达带宽、bf16 / fp8 GEMM 的可达算力、空 kernel 的 launch 时长；和规格书数值对比，作为 `hw/table.py` 的初值（记录 source=measured） |
| S7 | 两种运行时的差异 | Claude Code 和 Copilot CLI：skill 的发现路径（用户级、项目级、插件）、frontmatter 要求、派子 agent 的方式、非交互模式（`claude -p` / `copilot -p`）和续跑（resume）、权限 / 工具白名单参数；结论写成对照表 |
| S8 | 多仓库 worktree 的成本和接线 | 对 sglang、aiter（含子模块）各建一个 worktree：耗时、磁盘占用、JIT 产物大小；按“F / P / C 三臂 × 3 条 lane”估算总磁盘和首次构建耗时；怎么让 server 使用 worktree 里的代码（PYTHONPATH 还是 editable 安装），同时不影响其他 lane；aiter JIT 产物放在哪里 |

### 12.4 规划文档必须包含
1. **目标与非目标**（在 §1 的基础上细化）。
2. **参考项目对照表**：参考项目 → 借鉴点 → Doomsday 模块，附带 commit 的文件链接；“复用 vs 自己写”的取舍（核实 `Doomsday_Review.md` §4）。
3. **对本 prompt 的修正**：你认为哪些设计不对、不必要或缺失，以及原因。
4. **架构**：模块划分、模块依赖、数据流图（文本图即可）、两层递归的完整时序（从用户一句话到最终报告）。
5. **数据模型**：task.json 的完整 schema（每个字段的类型、默认值、含义、是否属于测量契约）；事件类型清单和各自的字段；任务目录布局；状态机（每个 kind 的状态和转移条件，表格形式）。
6. **CLI 规格**：每条命令的参数、行为、输出（含 `--json` 结构）、退出码、会触发的守卫。
7. **自动分诊规格**：每个分析器的输入、算法、输出字段；每条规则的触发条件、阈值和来源；每类优化的上限公式；杠杆阶梯的排序算法。至少用 3 个场景演算一遍：① **用户的真实数据**：Qwen3.5-35B TP2、12K prefill、AR 占 GPU 时间 27.8%（`qwen35_35b_tp2_ar_overlap/summary.md`）；② decode 阶段 launch-bound 的 MoE 模型；③ memory-bound 且已贴近 roofline 的热点（参考 GEAK 的 fused_moe 反例）。
8. **测量与验收规格**：统一输出协议的语法（含 EBNF）、每个适配器的流程、§6.4 统一验收算法的细化（块顺序、单元定义、配对方式、统计量、符号检验表、判定阈值、采样上限、预算估计）、机器状态门禁、各 gate 的判定规则；对每个默认值说明来源。
9. **报告规格**：每种报告的章节结构、哪些部分由工具生成、哪些由 agent 写、字数限制、占位符语法、SVG 图的种类和数据来源。附一份 `LEARN-R1.md` 的**样例**，以试点 A 为题材（已知数据用真实值并注明来源，缺的部分可以虚构但要合理，并标为虚构）。
10. **skill 清单**：每个 skill 的 name、description（含 “Use when …”）、正文大纲、引用的 claude-skills 方法论（带 commit）；“缺方法论”的类别给 claude-skills 的补充建议。
11. **两种运行时的适配方案**：以 spike S7 的结论为准。
12. **测试策略**：每个阶段的测试清单；没有 GPU 时用哪些 fake / fixture；trace fixture 怎么构造和裁剪。
13. **实施阶段与里程碑**：在 §10 的基础上细化到每个阶段的模块、命令、完成标准、预估代码量；标出可以并行开发的部分；说明 MVP 的边界。
14. **风险登记表**：风险、可能性、影响、缓解措施、触发后的应对。
15. **待我决定的问题**：每个都附推荐答案。

### 12.5 规划质量要求
- 具体到可以直接照着实现：避免“支持 X”“考虑 Y”这类空话，要写清怎么做、阈值是多少、数据从哪来。
- 每个阈值和规则都标注来源：来自哪个参考项目的哪个文件，或者是你的推断（推断要标明，并说明之后如何用实测校准）。
- 宁可砍掉范围也不要写不清楚：拿不准的功能放到“第二批”，并说明原因。

我批准规划后，再从 P0 开始按批准的顺序实现，每个阶段完成后简要汇报并继续。

===== PROMPT 结束 =====
