# Doomsday 开发 Prompt 审阅报告

> 审阅对象：`Doomday_开发Prompt.md`（初稿）。产出：`Doomsday_开发Prompt_v2.md`（定稿）。审阅日期：2026-12-17。
> 本文说明 v2 改了什么、为什么改、依据在哪里，同时作为规划 agent 的输入（v2 §12.1 要求它先读本文）。

## 0. 摘要

- **结论**：初稿方向正确，吸收 myflow 的“可信数字”和 GEAK 的“两层 + 分诊”是合理的组合。但它**范围过大、阶段顺序不服务第一个试点**，并且漏掉了几处会直接让数字失真的现实问题：共享机器、serving 需要重启、调优表值级生效、大 trace、框架 flag 漂移。
- **最重要的 8 处修正**：
  1. 按 MVP-1/2/3 加“第二批”切分范围，代码量粗估为 15–17k 行。
  2. 改为测量优先，第一个试点**复现用户已知答案**的 SDMA AR overlap，完成标准预先登记。
  3. 多仓库任务，lane 是一组 worktree。
  4. 所有层级共用一套验收算法：以“单元”（一次进程，或一个 server 生命周期）为样本，采用平衡的块设计，用块配对比值的中位数加符号检验判定；`stack`、漂移、采样上限都有明确定义。
  5. engagement 分三级证据，调优类改动必须达到“值级”。
  6. 共享机器门禁：外部进程检测、canary、JIT 窗口检测、重测上限。
  7. 叙述里禁止裸数字，所有数字通过占位符引用工具算出的值。
  8. 每个阈值标注来源。
- **已拍板的决定**见 §6；交给规划 agent 的遗留问题见 §7。

## 1. 审阅范围与方法

| 来源 | commit | 读取方式 | 覆盖 |
|---|---|---|---|
| [myflow](https://github.com/luocheng25/myflow) | `d4ad18f3280ee9e1b7565c824a3e3bb461f541e8` | git clone | README、DESIGN、DESIGN-v2、全部 skill、模板、知识卡（46 张）、代码（只提取机制和阈值，约 8.6k 行） |
| [GEAK](https://github.com/AMD-AGI/GEAK) | `e0dbe580e9096ec7f9cb785ec4e74922417fc94c` | git clone | e2e_workflow（README、PLAN、roles、knowledge、learned、scripts、e2e_workflow.js 的关键常量）、kernel_workflow、evo、perf_knowledge 硬件表 |
| [claude-skills](https://github.com/yicyang/claude-skills)（私有） | `fa4daa4b9c36bef23b0aae2f49250835194c70a9` | git clone（凭据可用） | 25 个 skill 的 frontmatter、关键 skill 正文、check_skills.py、check_upstream.py |
| [agent_skills](https://github.com/zovonoir/agent_skills) | `b94cc1d6e2e79632598acb3ca1d5d0e28ea9ffc4` | git clone | 12 个 skill |
| [mattpocock/skills](https://github.com/mattpocock/skills) | `0cf239c83ccd814b53e8d526dd7bef0e9a49aca3` | git clone | grilling / handoff / retro |
| [TraceLens](https://github.com/AMD-AGI/TraceLens) | — | **克隆得到空 master**；只读到 README | MIT、Python ≥ 3.10、依赖 pandas；能力声明。API 和实现**未核实** |
| rocprofiler-sdk 文档、mori / pyhip README | — | web | 输出格式只读到概要；pyhip 的 `kernels.md` **没找到** |
| vLLM 文档 | — | web 返回 **403** | **未核实**，已在 v2 里标为规划时重新核实 |
| 本地 sglang / aiter / FlyDSL / ATOM / gfx942-flydsl-tutorials | 本地工作区 | 文件读取 | 就绪行、profiler 接口、flag 变更、缓存目录、调优表读取时机、硬件表 |
| 用户以往工作 | 本地工作区 | 文件读取 | `qwen35_35b_tp2_ar_overlap`、`qwen35_35b_tp2_gdn`、`qwen38_48k_bench`、`report/`、`sp_sdma_flydsl_handoff.tar.gz` 等 |

**开发机现状**（直接探测）：8× AMD Instinct MI308X（gfx942，每卡 80 CU），ROCm 7.14，Python 3.10.12，`rocprofv3` 和 `claude` CLI 可用；**没有 `gh`**，GitHub REST API 未认证时被限流（git clone 和 raw 可用）；审阅时 GPU 上有 16 个其他进程，说明是**共享机器**；`/root` 是容器 overlay（不持久），`/root/workspace` 是持久卷（`Claude_config_in_docker/CLAUDE-SETUP.md`）。

## 2. 用户以往工作中的关键证据

| 证据 | 来源 | 对设计的影响 |
|---|---|---|
| SDMA AR overlap（Qwen3.5-35B-A3B-FP8，TP2，MI308X）：AR 占 GPU 时间 27.8%；4 chunk 的 prefill-only 吞吐 +21%（2 chunk 约 +15%，8 chunk 约 +8%）；e2e QPS +11–15%，TPOT −10%，但只有 n=2 | `qwen35_35b_tp2_ar_overlap/summary.md`、`summary_e2e_sdma.md` | 试点 A 有**已知答案**，可以用来验证 Doomsday 测量链本身；分诊场景 ① 用这份真实数据演算 |
| SDMA + FP8 传输比单 SDMA 差（量化 kernel 抢 CU）；FP8 QuickReduce 只有 +5–7.5% | 同上 | comm-overlap playbook 的坑：“省带宽的手段本身也占计算资源” |
| GDN 切到 aiter：TPOT 改善，但 c8 TTFT 慢了 1.3% | `qwen35_35b_tp2_gdn/summary.md` | serving 判定必须逐指标、逐并发列出，次要指标回退也要触发 gate |
| 48K/2K：PR 在 c16 收益 1.5%，等于 run-to-run 噪声 ±1.5%；首轮 autotune 多花 33 s，那次数据作废 | `qwen38_48k_bench/summary.md` | 可判定性检查（预测 < 2× 噪声）；JIT 窗口检测 |
| 一次 tile 扫描被同机其他租户污染（CPU load 178） | `sp_sdma_flydsl/HANDOFF.md`（tar 内） | 共享机器门禁 |
| mori 的 GEMM / AG / AR 融合原语在 gfx942 上不可用，SDMA `put_ptr` 可用 | 同上 | comm-overlap playbook 的适用条件 |
| aiter 调优时 watchdog 误杀长时间 JIT 编译、留下陈旧的 build lock | `report/aiter_tuning/aiter_tuning_手册.md` | 调优表 playbook 的坑；租约 / 锁要能清理陈旧状态 |
| 大 trace 导出时 worker OOM，只留下半截 raw json | `gdn_optimization/ATOM/.claude/skills/capture-trace/SKILL.md` | profile 适配器校验每个 rank 的文件是否完整 |
| 现有 A/B 做法：每个配置重启 server、交替运行，但 n=2 | 以上各 summary | serving 默认用“交替生命周期 A/B”，并提高样本数 |
| 真实 trace：TP0/TP1 各 36–38 MB、7.9 MB、124–136 MB、27–62 MB 的 `.trace.json.gz` | `report/qwen38-traces-20261104/` 等 | spike S1（解析规模）；裁剪成真实 fixture |

## 3. 参考项目 → 借鉴点 → Doomsday 模块

链接前缀：
- MF = `https://github.com/luocheng25/myflow/blob/d4ad18f3280ee9e1b7565c824a3e3bb461f541e8/`
- GK = `https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/`
- CS = `https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/`
- AS = `https://github.com/zovonoir/agent_skills/blob/b94cc1d6e2e79632598acb3ca1d5d0e28ea9ffc4/`

| 参考 | 借鉴点 | 文件 | Doomsday 模块 | 方式 |
|---|---|---|---|---|
| myflow | 任务契约默认值（metric / gpu / budget / verify） | [templates/task.example.json](https://github.com/luocheng25/myflow/blob/d4ad18f3280ee9e1b7565c824a3e3bb461f541e8/templates/task.example.json)、[myflow/core.py](https://github.com/luocheng25/myflow/blob/d4ad18f3280ee9e1b7565c824a3e3bb461f541e8/myflow/core.py) | `doom/schema.py`、`core.py` | 只借鉴设计 |
| myflow | 事件哈希链与审计 | [myflow/core.py](https://github.com/luocheng25/myflow/blob/d4ad18f3280ee9e1b7565c824a3e3bb461f541e8/myflow/core.py)、[README.md](https://github.com/luocheng25/myflow/blob/d4ad18f3280ee9e1b7565c824a3e3bb461f541e8/README.md) | `events.py`、`report/audit.py` | 只借鉴设计；另加外部锚定 |
| myflow | ABBA、噪声、regime、超时杀进程组、pyc、dirty_run | [myflow/runner.py](https://github.com/luocheng25/myflow/blob/d4ad18f3280ee9e1b7565c824a3e3bb461f541e8/myflow/runner.py)、[docs/DESIGN.md](https://github.com/luocheng25/myflow/blob/d4ad18f3280ee9e1b7565c824a3e3bb461f541e8/docs/DESIGN.md) | `runner.py`、`verify.py`、`machine.py` | 只借鉴设计；扩展为三方 ABBA |
| myflow | 里程碑生命周期、“比上一里程碑快”、bootstrap、单复核 | [docs/DESIGN-v2-milestones.md](https://github.com/luocheng25/myflow/blob/d4ad18f3280ee9e1b7565c824a3e3bb461f541e8/docs/DESIGN-v2-milestones.md) | `ms.py`、`gitops.py` | 只借鉴设计；扩展为多仓库 |
| myflow | 守卫与活性、revive | [myflow/guard.py](https://github.com/luocheng25/myflow/blob/d4ad18f3280ee9e1b7565c824a3e3bb461f541e8/myflow/guard.py)、[myflow/revive.py](https://github.com/luocheng25/myflow/blob/d4ad18f3280ee9e1b7565c824a3e3bb461f541e8/myflow/revive.py) | `guard.py`、`revive.py` | 只借鉴设计 |
| myflow | GPU 租约（flock、全有或全无、整机独占） | [docs/DESIGN.md](https://github.com/luocheng25/myflow/blob/d4ad18f3280ee9e1b7565c824a3e3bb461f541e8/docs/DESIGN.md) | `lease.py` | 只借鉴设计；加外部进程门禁 |
| myflow | skill 分工（orchestrator / lane / bench / review / learn） | [skills/](https://github.com/luocheng25/myflow/tree/d4ad18f3280ee9e1b7565c824a3e3bb461f541e8/skills) | `skills/doom-*` | 只借鉴结构，正文自写 |
| myflow | 经验卡 frontmatter 与 `kb check` | [templates/card.md](https://github.com/luocheng25/myflow/blob/d4ad18f3280ee9e1b7565c824a3e3bb461f541e8/templates/card.md)、[knowledge/INDEX.md](https://github.com/luocheng25/myflow/blob/d4ad18f3280ee9e1b7565c824a3e3bb461f541e8/knowledge/INDEX.md) | `kb.py` | 只借鉴设计；加 GEAK 的 `confirms` / `last_seen` |
| myflow | 测量教训：fork/join 高估约 3×、跨 stream 让生产者慢 12–21%、PMC 影响全机、限频 regime、前一臂残留影响约 5%、未配对对 ABBA 相差约 4%、旧 pyc、spin 作业共享 GPU 死锁 | [knowledge/cards/](https://github.com/luocheng25/myflow/tree/d4ad18f3280ee9e1b7565c824a3e3bb461f541e8/knowledge/cards) | §4.3 R3、§6.5、playbook-comm-overlap | 引用结论（相对数字），不复制正文 |
| GEAK | 两层递归、阶段划分、角色职责 | [e2e_workflow/README.md](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/README.md)、[e2e_workflow/PLAN.md](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/PLAN.md)、[roles/](https://github.com/AMD-AGI/GEAK/tree/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/roles) | 状态机、`extract.py`、`doom-orchestrator` | 设计；角色合并为 CLI 状态 + 少量 skill |
| GEAK | `env_report.json` 字段与路由 | [knowledge/preflight.md](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/knowledge/preflight.md) | `preflight`（`core.py`） | 字段兼容，加环境指纹 |
| GEAK | Top-N 字段、Amdahl、两种排序 | [knowledge/profile_parse.md](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/knowledge/profile_parse.md)、[scripts/parse_profile.py](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/scripts/parse_profile.py) | `profile/`、`triage/analyzers.py` | 字段兼容；代码自写（需要统一事件模型） |
| GEAK | roofline 分析与“少搬字节”路线；硬件峰值表 | [analysis_skills/roofline/SKILL.md](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/knowledge/analysis_skills/roofline/SKILL.md)、[roofline/peaks.md](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/knowledge/analysis_skills/roofline/peaks.md)、[perf_knowledge/hardware/cdna4_mi350/peak_tables.md](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/perf_knowledge/hardware/cdna4_mi350/peak_tables.md) | `triage/ceiling.py`、`hw/table.py` | 公式引用；MI300X / MI355X 规格值标 spec 并注明出处；**MI308X 无表，需实测** |
| GEAK | A/B 硬规则：同会话重测参考臂、单臂离散度 > 5% 作废、非重叠判定、`stack` 不计入、漂移控制臂、可判定性、固定端口 | [learned/method-e2e-ab-harness.md](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/knowledge/learned/method-e2e-ab-harness.md) | `verify.py`（serving A/B） | 规则吸收进 v2 §6.4 |
| GEAK | 值级 engagement、`assert_legs_differ`、graph 区域内的 engagement | [learned/method-verify-engagement.md](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/knowledge/learned/method-verify-engagement.md)、[learned/method-cudagraph-safe-integration.md](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/knowledge/learned/method-cudagraph-safe-integration.md) | `gates/engage.py`、`overlay.py` | 规则吸收进 v2 §5.2、§6.7 |
| GEAK | overlay（sitecustomize + manifest）、数据文件的 deploy bundle | [knowledge/sglang_internals.md](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/knowledge/sglang_internals.md)、[knowledge/tuning_skillset_integration.md](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/knowledge/tuning_skillset_integration.md)、[scripts/overlay_setup.py](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/scripts/overlay_setup.py) | `overlay.py` | **可引用代码**（Apache-2.0，需在文件头和 NOTICE 里注明） |
| GEAK | shape 捕获与不可变单测任务 | [knowledge/shape_capture.md](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/knowledge/shape_capture.md)、[scripts/capture_shapes.py](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/scripts/capture_shapes.py)、[kernel_extraction_skills/](https://github.com/AMD-AGI/GEAK/tree/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/knowledge/kernel_extraction_skills) | `extract.py` | 可引用代码（Apache-2.0） |
| GEAK | gsm8k 精度 gate 协议（5-shot、greedy、200 题、容差 0.01） | [e2e_workflow/README.md](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/README.md)、[scripts/gsm8k_eval.py](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/scripts/gsm8k_eval.py) | `gates/accuracy.py` | 协议引用；客户端用 urllib 自写，或引用并注明出处 |
| GEAK | backend playbook 与 learned 卡格式 | [knowledge/backend_playbook.md](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/knowledge/backend_playbook.md)、[learned/README.md](https://github.com/AMD-AGI/GEAK/blob/e0dbe580e9096ec7f9cb785ec4e74922417fc94c/e2e_workflow/knowledge/learned/README.md) | `kb.py`、`playbook-tuning` | 设计 |
| claude-skills | skill 写法与校验（name = 目录名，description ≥ 200 字符且含 "Use when"，正文行数限制，upstream 追踪） | [CONTRIBUTING.md](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/CONTRIBUTING.md)、[scripts/check_skills.py](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/scripts/check_skills.py)、[scripts/check_upstream.py](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/scripts/check_upstream.py) | `scripts/check_skills.py` | 规则对齐（Doomsday 的 skill 正文较短，下限另定） |
| claude-skills | 分诊方法：idle > ~20% 饥饿、< ~5% 饱和；dispatch floor；可达带宽；profiler 开销约 25% | [gpu-decode-bottleneck-triage](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/gpu-decode-bottleneck-triage/SKILL.md) | `triage/rules.py` R1、`doom-triage` | 阈值引用；skill 只链接 |
| claude-skills | A/B 卫生：先测噪声底、先预测、两次独立复现、丢弃首轮、限频（1770 → 1260 MHz 导致 +9.2%） | [perf-ab-hygiene](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/perf-ab-hygiene/SKILL.md) | `verify.py`、`doom-measure` | 方法论链接 |
| claude-skills | serving 扫描生命周期（设备归属、log 轮询、宿主机侧释放、prompt = k × 并发；stall 5 分钟、启动 30 分钟） | [serving-benchmark-sweep](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/serving-benchmark-sweep/SKILL.md)、[amd-serving-bench](https://github.com/yicyang/claude-skills/tree/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/rocm-inference-runbooks/skills/amd-serving-bench) | `adapters/serving/base.py` | 阈值引用；脚本思路参考（serve / wait_for_server / stop / verify_stop） |
| claude-skills | 静默回退、调优表卫生、多后端调优 | [silent-fallback-hunt](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/silent-fallback-hunt/SKILL.md)、[autotune-artifact-hygiene](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/autotune-artifact-hygiene/SKILL.md)、[multi-backend-tuning-campaign](https://github.com/yicyang/claude-skills/tree/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/multi-backend-tuning-campaign) | dispatch audit、`playbook-tuning` | 链接 |
| claude-skills | 多 rank 采集与对齐（锚定同一时间原点、不改时间戳） | [multi-rank-trace-capture](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/multi-rank-trace-capture/SKILL.md)、[rocprofv3-rocpd-trace](https://github.com/yicyang/claude-skills/tree/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/rocm-inference-runbooks/skills/rocprofv3-rocpd-trace) | rank skew 分析器、`profile` | 链接；算法自写 |
| claude-skills | SGLang torch profiler 采集与分析脚本（标准库，约 4.7k 行） | [sglang-torch-profiler](https://github.com/yicyang/claude-skills/tree/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/rocm-inference-runbooks/skills/sglang-torch-profiler) | `tests/crosscheck/` | 只做交叉校验 |
| claude-skills | launch / JIT、融合 stage overlap、投机解码、资源预算、ATT、FlyDSL | 对应 SKILL.md | 各 playbook | 链接 |
| claude-skills | grilling（spec gate 的追问方式）、handoff（revive 的交接内容）、retro、writing-for-agents（skill 写法） | [agent-workflow/skills/](https://github.com/yicyang/claude-skills/tree/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/agent-workflow/skills) | `doom-orchestrator`、`status --handoff` | 链接（MIT） |
| agent_skills | ATOM 4 类精度冒烟测试、插件生效证据 | [skills/atom-accuracy-check/SKILL.md](https://github.com/zovonoir/agent_skills/blob/b94cc1d6e2e79632598acb3ca1d5d0e28ea9ffc4/skills/atom-accuracy-check/SKILL.md) | `gates/accuracy.py` | 思路参考，prompt 集自写 |
| agent_skills | graph-off 映射 trace 与 graph-on 正式 trace 的区分 | [skills/sglang-torch-profiler-analysis/SKILL.md](https://github.com/zovonoir/agent_skills/blob/b94cc1d6e2e79632598acb3ca1d5d0e28ea9ffc4/skills/sglang-torch-profiler-analysis/SKILL.md) | `profile` | 设计 |
| 本地 sglang | 就绪行、`/health_generate`、`ProfileReq`、`TP-<rank>` 命名、flag 删除、graph 失败日志 | `python/sglang/srt/entrypoints/http_server.py`、`managers/io_struct.py`、`server_args.py`、`model_executor/runner/decode_cuda_graph_runner.py` | `adapters/serving/sglang.py` | 事实（按版本探测） |
| 本地 aiter / FlyDSL | 调优表 import 时读取；`AITER_LOG_TUNED_CONFIG`；FlyDSL 缓存与 dump 变量 | `aiter/jit/core.py`、`FlyDSL/python/flydsl/utils/env.py` | lane 缓存隔离、engagement | 事实 |
| gfx942-flydsl-tutorials | MI300X / MI350X 规格表与实测上限 | `flydsl/roofline_101/README.md` | `hw/table.py` | 事实（标 spec / measured） |

## 4. 复用 vs 自己写

| 能力 | 候选 | 决定 | 理由 |
|---|---|---|---|
| trace 解析与分析器 | TraceLens（MIT）、GEAK `parse_profile.py`（Apache-2.0）、claude-skills `sglang-torch-profiler/scripts`（标准库） | **自写**，以上三者只做交叉校验（用户已确认） | 核心必须是标准库；Doomsday 需要稳定的 `signals.json` 字段和降级行为；TraceLens 依赖 pandas 且 API 未核实；GEAK 的解析器只输出 Top-N，不输出 idle / exposed comm / skew；claude-skills 脚本面向人读的表格 |
| overlay | GEAK `overlay_setup.py` | **引用代码**（Apache-2.0，注明出处） | 成熟，已处理 TP rendezvous 和懒加载问题；GEAK 还记录了“懒加载变体漏掉 manifest 类型”的坑，引用时要把所有类型都移植 |
| shape 捕获 | GEAK `capture_shapes.py` | 引用代码（第三批 P7） | 同上 |
| gsm8k 评测 | GEAK `gsm8k_eval.py` | 协议照搬，客户端用 urllib 自写，或引用并注明出处 | 小，依赖要可控 |
| serving 生命周期 | claude-skills `amd-serving-bench/scripts`、agent_skills `sglang-amd-bench` | **自写**（Python 标准库），借鉴其判定逻辑 | 原脚本是 bash 加特定环境；Doomsday 需要事件记录和 fake server 测试 |
| GPU 锁 | myflow 设计、GEAK `gpu_lock_set.py` | 自写 flock 方案 | myflow 不能复制代码；需要和机器状态门禁集成 |
| skill 校验 | claude-skills `check_skills.py` | 自写同类脚本，规则对齐 | 私有仓库的代码不直接复制；Doomsday 的 skill 正文较短，行数下限不同 |
| 硬件表 | GEAK `peaks.md`、tutorials 表 | 引用数值（标 spec 和出处）+ 自己的 MI308X 实测 | 没有任何参考给出 MI308X 的表 |

## 5. 对初稿的修正清单

每条格式：**问题 → v2 的修正**（v2 中的位置）。理由与来源。

1. **范围过大，代码量低估** → 按 MVP-1/2/3 加“第二批”切分；重估为核心 15–17k 行加测试约 6k 行（v2 §10）。myflow 只做单 kernel 就有约 8.6k 行；初稿在此基础上再加 10 个分析器、9 个 playbook、3 个框架适配器、两层递归、报告和 SVG。初稿 §11 说“宁可砍掉范围也不要写不清楚”，v2 照此执行。
2. **阶段顺序不服务第一个试点** → 改为测量优先：P0 → P1 → P2 → P3a → P4a → P8a → 试点 A → P5 → P6 → P3b → P4b → 试点 B → MVP-3（v2 §10）。初稿把 P5 / P6（分诊）放在 P3（测量）之前，但第一个试点“MoE 层 TP 通信 overlap”由人指定类别，用不到分诊，却离不开多卡测量和门禁。
3. **试点没有已知答案** → 试点 A 改为复现用户已有的 SDMA AR overlap（原型 `sglang_sdma` 的提交 `e7095ae815`，serving 级 prefill-only 吞吐，env 杠杆，bench 脚本自己管理 server 生命周期），并预先登记完成标准和退出条件（v2 §10）。用已知答案校准工具是最便宜的验收方式（用户已确认）。评审指出原型只在 eager EXTEND 下生效，不是 graph replay 的 layer 基准，所以没有按最初设想做“layer 级复现”。
4. **单仓库模型不适合 pipeline** → `repos[]` 加角色；lane 是一组 worktree；多仓库提交共用一个 tag；dep 仓库被改判 `dirty_run`（v2 §5.1）。用户以往的优化都同时涉及 sglang 和 aiter / mori / FlyDSL。
5. **“warm server 交替 A/B”在多数情况下不可行** → serving 默认把一个 server 生命周期当作一个单元，按 `AB BA AB BA` 排列（4 块，8 个生命周期）；warm A/B 只用于真正能热切换的改动，放第二批（v2 §6.4）。换环境变量、换调优表（aiter 在 import 时读表）、换代码都要重启进程。
6. **A/B 判定过于简单** → 吸收 GEAK 的经验，并把它们写成明确的算法：单臂全极差超过约 5% 判 `noisy`；`accepted` 要求效应超过阈值，**并且**通过块配对的符号检验；只有中位数领先的判 `stack`，`stack` 不能 close 里程碑，trace 证据也不能改变 verdict；参考臂与候选臂在同一会话里交替测量；漂移用参考臂首尾差定义；可判定性检查（v2 §6.4、§4.3）。GEAK 的“分布不重叠”降级为附加标签 `strong`，原因是样本只有 4 个时它太严，而且样本越多越难通过。来源：GEAK `learned/method-e2e-ab-harness.md`（一个 22 小时前的旧基线让真实的 +15.72% 被记成 +0.86%；一个 `stack` 在下一次 reprofile 时被证伪）。
7. **三方交替的具体做法未定义** → 两臂用 `AB BA …`（对线性漂移平衡）；三臂用 6 块的 Williams 设计（对前一臂残留效应平衡）。增量验收 A = 上一里程碑，累计验收 C 对 F：单元便宜时作为第三臂一起测，单元昂贵时每 3 个里程碑测一次（v2 §6.4）。
8. **engagement 只有 bench 自报** → 三级证据：declared / observed / value；调优类改动必须达到 value 级；按 overlay 类型做 `assert_legs_differ`（v2 §6.7、§5.2）。来源：GEAK `method-verify-engagement.md`（模块已加载但 tile 被运行时分支改成 32×32；overlay 懒加载变体导致两臂都是基线）以及 README 里的 −85.7% 案例。
9. **输出一致性没考虑基线自身不确定** → 四哈希协议；参考臂自身不确定时，降级为精度 gate 并写明原因（v2 §6.7）。GEAK 记录过连续批处理下参考臂自己和自己比，12 条只有 2 条逐字节一致。
10. **共享机器没有被当作一等问题** → 外部进程 / 邻卡检测、canary regime、JIT 窗口检测、重测上限、跨容器锁的限制、设备 `tainted` 状态（v2 §6.5、§6.2）。开发机审阅时有 16 个外部进程；用户的 handoff 里有一次数据因为其他租户污染而作废；myflow 记录过限频到约 78% 导致 15–22% 的变慢。
11. **profiler 的现实问题** → 正式 / 映射 profile 按（名称，shape）关联，关联不上的标 `unmatched`；profiler 膨胀系数；每个 rank 的文件完整性校验；大 trace spike；rocpd 用标准库 sqlite3 读取（v2 §4.1、§6.3、§12.3）。
12. **框架 flag 漂移** → 用 `--help` 探测和 dry-run 校验，不硬编码 flag（v2 §6.2）。本地 SGLang 1.0 已删除 `--disable-cuda-graph`、`--enable-dp-attention`。
13. **缓存隔离不全** → lane 的 env.sh 覆盖 TMPDIR、Triton、FlyDSL、aiter JIT 目录和 pyc 前缀；aiter 改表必须换新进程（v2 §5.1）。
14. **overlay 类型不清** → 分为 env / pymod / file-deploy / worktree 四类，各有回滚方法（v2 §5.2）。GEAK 指出包目录里的数据文件靠 PYTHONPATH 覆盖不了。
15. **哈希链的局限没说明** → 写明威胁模型；证据文件的哈希写进事件；锚定分 local（提交 trailer）和 external（推送到远端或 notify 拿到回执）两级（v2 §2.1、§6.6）。
16. **分析器的可信度参差不齐** → 第一批 7 个；serial chain（只凭时间相邻无法断定因果）、precision map（kernel 名不能证明精度）、serving knee 放第二批；所有分析器都有 `unknown` 状态和 limitations（v2 §4.2）。
17. **阈值没有来源** → 每条规则标 `[myflow] / [GEAK] / [CS] / [user] / [inferred]`；推断值写明校准方法（v2 §4.3）。
18. **杠杆阶梯和打分怎么结合没定义** → 先按 tier 排，同 tier 按 score 排；高 tier 的 score ≥ 3× 时提前（推断值）（v2 §4.3）。
19. **复核倍数** → 采用初稿的 2×，对所有接受都生效；说明 GEAK 是 3× 且只针对精度放行的接受（v2 §2.2、§6.4）。审阅时核对了 `e2e_workflow.js` 的 `IMPLAUSIBLE_SPEEDUP_MARGIN` 用法：`> ceil × (1 + 2.0)`。
20. **报告叙述与数据可能不一致** → 叙述禁止裸数字，通过占位符引用（v2 §7）。把“复核 agent 核对数字”这件事变成机制，复核 agent 只需检查因果。
21. **硬件表** → 每项标 `spec | measured | inferred`；MI308X 先实测（`doom hw calibrate`）；没有任何参考有 MI308X 的表（v2 §1、§12.3 S6）。
22. **数据目录** → `/root/workspace/.doomsday`，`DOOM_HOME` 可覆盖（v2 §0）。`/root` 是容器 overlay。
23. **运行时差异靠猜** → 改为 spike S7 实测，结论写成对照表（v2 §0、§12.3）。
24. **缺少方法论的类别** → 明确列出量化、任务并行、并行布局 / EP 均衡、框架级通信 overlap 在 claude-skills 里没有对应的方法论 skill；Doomsday 不自己写方法论，在 P8 里给出补充建议（v2 §5.4）。
25. **初稿里的若干具体问题**：
    - `kind` 和 `level` 混用 → 区分任务类型和测量层级，并加入主验收层级 / 筛选层级（v2 §3）。
    - 统一输出协议没有转义规则 → 补上引号和转义，加 `DD_INFO`（v2 §6.1）。
    - “变慢超过 3%”与 myflow 默认 2% 不一致 → 采用初稿的 3%，并注明 myflow 的值（v2 §6.4）。
    - teachback 和 `kb promote` 放第二批。
    - 补充非目标（v2 §1）。

## 6. 已拍板的决定（用户 2026-12-17 确认）

| 问题 | 决定 |
|---|---|
| 项目名 / CLI | Doomsday / `doom` |
| 数据目录 | `/root/workspace/.doomsday`（`DOOM_HOME` 可覆盖） |
| 阶段顺序 | 测量优先：MVP-1 → 试点 A → MVP-2 → 试点 B → MVP-3 |
| 多仓库 | v1 支持，lane = 一组 worktree |
| 第一批框架 | SGLang（含 ATOM 插件模式）；vLLM 和 ATOM 原生 server 放第二批 |
| 硬件 | MI308X 先校准；MI300X / MI355X 只录规格值，标 uncalibrated |
| trace 分析 | 自写；claude-skills 脚本和 TraceLens 只做交叉校验 |
| 第一个试点 | 复现 Qwen3.5-35B TP2 SDMA AR overlap（评审后改为 serving 级 prefill-only、env 杠杆，原因见 §5 第 3 条） |
| 精度 gate | 4 类 prompt 冒烟测试常开；量化任务必须过 gsm8k（5-shot、greedy、200 题、容差 0.01） |
| 交付物 | 修订后的 prompt v2 + 本审阅报告 |

## 7. 留给规划阶段的问题（v2 §12 会让规划 agent 处理）

1. **试点 A 能否在当前环境跑通**：原型已找到（`qwen35_35b_tp2_ar_overlap/sglang_sdma`，提交 `e7095ae815`，分支 qwen35-sdma-ar-overlap），测量脚本是 `prefill_bench.sh`。但它基于较旧的 SGLang，能否在 ROCm 7.14 / 当前 mori 上运行要由 spike S5 确认；跑不通时按 v2 §10 的退出条件处理。
2. **容器内能否看到其他租户的 GPU 进程**（spike S3）：看不到的话，外部进程检测只能依赖利用率、显存和 canary。
3. **serving 验收的时间成本**：默认 4 块 = 8 个生命周期，试点 A 的单个生命周期约十几分钟，一次完整验收约 2 小时，每个计数键最多 2 次完整判定。规划时要用 S5 的实测值确认 `verify.blocks` 的默认值，以及 `ms prep` 的预算估计。
4. **vLLM 文档没核实**（403），放第二批时要重新确认。
5. **TraceLens 的 API 没核实**，交叉校验测试要先做可用性探测。
6. **Copilot CLI 的 skill 发现路径和 `-p` 语义**以 spike S7 为准，审阅时没有验证。
7. **推断的阈值**（R3 的 10%、R4 的 10%、R6 的 5%、`eff=0.8`、阶梯提前的 3×、k=4）需要在试点 A / B 之后用实测校准。

## 8. 评审意见与处理

v2 初稿写完后，由一个独立的评审 agent 审阅两份文档，给出 25 条意见（13 条 high、12 条 medium）。审阅时先核实了两条事实性意见：试点 A 原型的位置和执行模式（属实），SGLang 的 gRPC 端口（属实）。其余意见逐条处理如下，**全部采纳或部分采纳，没有驳回**。

| # | 意见（摘要） | 级别 | 处理 | v2 位置 |
|---|---|---|---|---|
| 1 | 试点 A 的已知答案来自 serving 级 prefill-only、eager EXTEND，不是 layer 基准；“差异要能解释”不可证伪；原型其实有提交号 | high | 采纳。试点 A 改为 serving 级、env 杠杆、外部生命周期；预先登记 ①–⑤ 的完成标准、“已复现 / 部分复现 / 未复现”的阈值、无法区分时的处理和退出条件 | §2.0c、§10 试点 A、S5 |
| 2 | 三方 ABBA 的序列和配对不明确，不能平衡残留效应 | high | 采纳。两臂用 `AB BA …`；三臂用 6 块 Williams 设计；同一块内共用种子；每个单元都是新进程 | §6.4 |
| 3 | serving 每臂只有 4 个生命周期，“完全不重叠”太严、样本越多越难过；半极差 5% 等于全极差 10% | high | 采纳。以单元为样本，主判据改为块配对比值中位数 + 单侧符号检验（给出 k_min 表）；不重叠降为附加标签 `strong`；serving 的 `max_noise` 改为半极差 0.025（全极差约 5%） | §6.4 |
| 4 | 漂移检查没有统计量 | high | 采纳。定义为参考臂首尾差 / 中位数 > thr，且两臂趋势同向时判 `drift`；块设计本身对线性漂移是平衡的 | §6.4 |
| 5 | `stack` 可以借 trace 证据“洗成收益” | high | 采纳。trace 只能解释机制，不能改变 verdict；`stack` 只能通过新的同层级验收晋升，之前不能 close 里程碑、不能当参考臂、不能计入累计 | §6.4 |
| 6 | 重测上限冲突，可以换 lane 重新抽样 | high | 采纳。计数键 = 制品身份 + 契约版本 + 比较臂；每个键最多 2 次完整判定，void 补测最多 8 次；最终结论用该键下所有有效单元的合并数据 | §6.4 |
| 7 | serving 没有落实“比上一里程碑快” | high | 采纳。增量验收 A = 上一里程碑；累计验收 C 对 F 定期做；区分实测累计和推算累计 | §6.4 |
| 8 | 输出协议缺 metric / rank 主键，错误处理不明 | high | 采纳。主键 `(case, metric, rank)`，规定聚合顺序；冻结必需的 case 集合；缺失、NaN、单位冲突判 `protocol_error` | §6.1 |
| 9 | 环境指纹把本该变化的因素也冻结了 | high | 采纳。分成不变量契约 / 每臂制品身份 / 获准变化因素三类；`set` 不能改不变量 | §5.3 |
| 10 | `assert_legs_differ` 会误拒 env 类优化 | high | 采纳。按 overlay 类型比较（文件哈希 / 进程实际环境 / 运行时参数），所有声明的差异都不存在时才拒绝 | §5.2 |
| 11 | MVP-1 没有可走通的状态路径；P4a 依赖 serving 适配器；R4 归属错误 | high | 采纳。增加“人工路线”状态机；gate 适用矩阵按层级区分；serving 专属 gate 移到 P3b；P6 改为 R1–R3、R5–R7 | §3、§6.7、§10 |
| 12 | 可选依赖缺失导致必需 gate 被降级成通过 | high | 采纳。gate 结果增加 `unvalidated`，必需 gate 为 `unvalidated` 时阻断接受 | §0、§6.7 |
| 13 | 跨容器 GPU 编号不一致；整机独占不等于没有其他租户 | high | 采纳。锁以 PCI BDF / UUID 为键；PMC / ATT 另设 `pmc` gate | §6.5 |
| 14 | 只有前后快照，看不到计时中途的污染；缺少 CPU 指标 | medium | 采纳。计时期间 1 Hz 持续采样 GPU 和主机指标，定义污染规则；遥测不可用时判 `unvalidated` | §6.5 |
| 15 | `file-deploy` 和 editable 安装破坏 lane 隔离 | medium | 采纳。优先用 `AITER_CONFIG_*` 这类环境变量指向 lane 私有文件；原地部署时加全局锁、恢复日志和原子替换 | §5.2 |
| 16 | 只固定长度不等于固定 workload；漏了 `FLYDSL_AUTOTUNE_CACHE_DIR` | medium | 采纳。freeze 时生成并哈希请求文件；warmup 次数校准；缓存冷 / 热策略写进 spec；补上该变量（已在本地 FlyDSL 核实） | §5.1、§6.2 |
| 17 | 用一个 inflation 标量缩放所有 kernel 不对 | medium | 采纳。inflation 只用于诊断，不缩放事件时长；绝对收益以无 profiler 的测量为准 | §4.1 |
| 18 | 用集合通信对齐会消掉真实的 skew | medium | 采纳。没有共享时钟的证据时 skew 输出 `unknown`；匹配键用（阶段，step，通信组，序号） | §4.2 |
| 19 | 上限多为启发式，不能当硬 gate；堆叠图不互斥 | medium | 采纳。上限分为 `bound` / `estimate` / `unknown`，只有 `bound` 触发硬 gate；堆叠图只画互斥的分区 | §4.2、§4.3、§7 |
| 20 | 多仓库推送不可能是原子操作 | medium | 采纳。改为带 manifest 的可恢复分阶段发布，支持幂等续推，不自动删除远端引用 | §5.1 |
| 21 | 提交 trailer 不是外部锚 | medium | 采纳。写明威胁模型；锚定分 local / external 两级；证据文件的哈希写进事件 | §6.6 |
| 22 | 占位符不能保证叙述选对了数字；禁止所有数字会误伤标识符 | medium | 采纳。只限制实验结果数值；占位符带类型并在渲染时带上 verdict；复核 agent 仍要检查数字的选择和语义 | §7 |
| 23 | 超时和生命周期预算没有覆盖整个验收事务；只看日志判 HUNG 会误杀 JIT | medium | 采纳。超时分层（启动 / 单次 bench / 停止）；验收前做预算估计；HUNG 改为多信号判定；明确生命周期的计数规则 | §6.2、§6.4、§8.3 |
| 24 | `port + 10000` 不是当前 SGLang 的事实 | medium | 采纳。改为“按版本探测”，并注明本地 SGLang 的提交号 | §2.2、§6.2 |
| 25 | 代码量估算缺少依据；S1 / S8 的测量范围太窄；trace 配额与证据保留冲突 | medium | 部分采纳。代码量注明是粗估，MVP-1 先打通试点 A 的纵向闭环再重估；S1 改为测完整分析链，S8 改为按三臂 × 多 lane 估算；被清理的证据保留哈希，审计时显示 `evidence_pruned` | §10、§11.2、S1、S8 |

**评审后仍然存在的不确定性**：符号检验的 p ≤ 0.11、污染规则的阈值、`verify.blocks` 的默认值都是推断值，需要用试点 A 的数据校准。试点 A 能否在当前环境跑通由 S5 决定。
