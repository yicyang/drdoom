# DrDoom（`doom`）

面向 AMD Instinct 的**长时程 GPU 推理性能优化 harness**，同时覆盖单 kernel 和整模型 pipeline（SGLang / ATOM、aiter / FlyDSL、MI300X / MI308X / MI355X）。用一句话告诉 AI agent（Claude Code 或 GitHub Copilot）要优化什么，它在 doom 的约束下长时间自主推进：

- **数字可信**：只有工具产生的数字算数。官方验收在干净 worktree 里交替测量，用块配对比值加符号检验判定。事件日志用哈希链保护，报告里的数字都能从原始日志重算。
- **不跑偏**：状态机、守卫和活性判断只看证据，不看 agent 自述。人只在少数几个点介入：需求、计划、偏离承诺、回退。
- **知道先做什么**：解析 profile，计算空闲、launch 开销、roofline、暴露的通信、rank 偏差等信号，按“先便宜后昂贵”的杠杆阶梯给出候选和收益上限。
- **能学到东西**：生成阶段学习报告和最终报告（数字和 SVG 图由工具生成，agent 只写叙述），并沉淀经验卡。

核心只用 Python 标准库（≥ 3.8）。真实 GPU 试点结果见 [docs/PILOT-A.md](docs/PILOT-A.md)（SDMA all-reduce overlap 复现，+24.0%）和 [docs/PILOT-B.md](docs/PILOT-B.md)。

---

## 1. 安装（一次）

```bash
git clone https://github.com/yicyang/doomsday.git /root/workspace/drdoom
cat >> ~/.bashrc <<'EOF'
export PATH=/root/workspace/drdoom/bin:$PATH
export DRDOOM_HOME=/root/workspace/.drdoom      # 任务数据；放在持久卷上，不要用 /tmp
EOF
source ~/.bashrc

doom selftest                                   # 约 1 分钟，约 180 个测试
doom install-skills --runtime both              # 把 skill 和 /drdoom 命令装给 Claude Code / Copilot
doom install-skills --runtime both --project /root/workspace/sglang   # 可选：装到项目里（Copilot Chat 的 /drdoom 需要这一步）
doom hw calibrate --device <空闲卡编号>          # 可选：实测本机的带宽、算力和空 kernel 时长
```

- 容器里的 `/root` 不持久：换容器后要重新执行 `doom install-skills`。`DRDOOM_HOME` 在持久卷上，任务数据不会丢。
- 想先看看效果：`bash examples/toy-pipeline/demo.sh` 是纯 CPU 的完整演示，约 15 秒。
- 想看真实 kernel 任务怎么走完一遍（包括失败的方向和 flat 判定）：[examples/aiter-gdn-8792](examples/aiter-gdn-8792/README.md)。
- 想用 doom 验证别人 PR 里的性能结论（base 对 head 的配对 A/B）：[examples/aiter-gdn-8804](examples/aiter-gdn-8804/README.md)。
- 想看多里程碑的 kernel 优化，以及 kernel 内部改动怎么用 ISA 指纹取证：[examples/aiter-gdn-8804-opt](examples/aiter-gdn-8804-opt/README.md)。

---

## 2. 怎么用（以一个 serving 优化任务为例）

### 第 1 步：用一句话开始，说清做什么、对标什么、推到哪里

在 Claude Code 或 Copilot 的对话框里输入：

```
/drdoom 把 Qwen3.5-35B 在 TP2、ISL 1024/OSL 256、并发 16 下的 TPOT 降 15%，模型 /models/Qwen3.5-35B-A3B-PTPC-FP8，
      改 /root/workspace/sglang，对标当前版本，推送到 github.com/yicyang/sglang 的 drdoom/q35-tpot 分支
```

只是实验、不想推送时，把最后一句换成“不推送”，里程碑只打本地 tag。

- **不用 `/drdoom` 也可以**，直接说“用 doom 把……降 15%”。agent 会读 `drdoom-orchestrator` skill，然后替你运行 `doom prompt`。**对话框里不需要手打 `doom prompt`。**
- 一句话里能写的内容：指标（TPOT / TTFT / 吞吐 / step 时间 / kernel 延迟）、目标（“降 15%”“提升 20%”“1.2x”）、模型和路径、TP/DP/EP、ISL/OSL、并发、decode/prefill、框架、GPU 型号、要改的仓库路径、杠杆提示（“通信 overlap”“调优表”“量化”……）、对标对象、推送目标。完整的写法表见 [docs/PROMPT.md](docs/PROMPT.md)。
- 没写到的信息不要紧，第 2 步会一次问齐。

### 第 2 步：需求确认（唯一一次必答）

agent 把 doom 解析出的理解和问题一次性交给你，分五部分：

1. **理解与假设**：任务类型、测量层级、路线（自动分诊，或者按你提示的类别直接做）、仓库、workload；
2. **待回答的问题**：每题都附推荐答案；
3. **性能目标与对照来源**：指标、方向、目标；对标什么；
4. **精度参考**：kernel / layer 级用与参考实现对比的正确性测试；serving 级用输出一致性，基线自身不确定时降级为 4 类 prompt 冒烟；量化任务另加 gsm8k；
5. **推送目标**：URL 和分支。

你在对话框里回答，或者只说“按推荐”。agent 会用 `doom decide --gate spec --quote "<你的原话>"` 记下来。**批准需求就同时批准了推送目标**，之后推送不再单独问。

### 第 3 步：准备与冻结基线

agent 依次执行：
- `doom preflight`：生成环境报告（GPU、ROCm、框架版本、可用后端、模型结构），作为环境指纹；
- `doom freeze`：在干净 worktree 上把基线测若干次，记录逐 case 数字和**噪声底**，并冻结 oracle（正确性测试、bench、容差）和测量契约。之后改动 bench 或 workload 都会被发现。

### 第 4 步：选方向（自动分诊，或按你的提示）

- **自动路线**：采集 profile（graph on、按阶段、多 rank）后运行 `doom analyze` 和 `doom triage`，生成 `triage.md`：瓶颈画像、按 %GPU 和按预期收益的两种排序、杠杆阶梯、各候选的收益上限（标明是可证明的上界还是估计）。
- **人工路线**：一句话里已经指明类别（例如“通信 overlap”），就跳过分诊直接做。

### 第 5 步：一轮轮里程碑

每一轮四步：
1. **计划**（`doom ms plan`）：写清预测收益、依据和上限。第一次计划、偏离上次承诺的计划会问你；和承诺一致的只通知。预测收益低于 2 倍噪声底时，doom 会提示“这个 A/B 回答不了问题”。
2. **并行实现**：每个方向一条 lane（一组独立 worktree，缓存目录各自隔离）。子 agent 用 `doom try` 提交尝试，得到的只是**自测数字**（未配对，不进报告）。
3. **官方验收**（`doom ms prep`）：在干净 worktree 里换随机种子，在同一组卡上按预先登记的顺序交替测量：上一里程碑对候选（ABBA），单元便宜时再加冻结基线（三臂 Williams 设计）。判定只有一种情况能通过：
   - `accepted`：块配对比值的中位数超过阈值，且各块方向一致；
   - `stack`（只是假设）、`noisy`、`drift`、`flat`、`regressed`、`void`：都不能关闭里程碑。
   同时必须通过验收 gate：新路径真的执行了（独立采集的日志 / kernel 名证据）、输出一致或精度冒烟、正确性。收益超过预测 2 倍时，还要派一个独立复核 agent。
4. **收尾**（`doom ms close` + `doom ms push`）：提交 + tag + 推送。提交信息就是里程碑卡：做了什么、为什么、与计划的差异、性能、gate、下一步承诺。

**性能里程碑必须比上一个里程碑快**。只在自测里变快的改动（例如靠未提交的文件、本地缓存）会在干净 worktree 里被识破。每个里程碑后重新 profile、重新分诊，因为瓶颈会转移。

### 第 6 步：kernel 子任务（需要时）

分诊指向某个离 roofline 很远的热点 kernel 时，agent 用 `doom extract` 抽出一个独立的 kernel 子任务（真实 shape + 参考 I/O），在子任务里优化。完成后把改动回填到父任务的 lane，**按父任务的层级（serving / step）重新验收**：单独测快、端到端没收益的改动会被拒绝。

### 第 7 步：报告

- 每轮结束：`doom learn` 生成阶段学习报告 `LEARN-R<k>.md`。内容包括一句话结论、瓶颈画像、有效改动和原理、**死路**、预测 vs 实测、可迁移结论，加上 5 类 SVG 图。叙述里的结果数字必须用占位符引用工具算出的值，`doom learn --check` 会检查。
- 结束：`doom report --done` 生成最终报告（最终数字、审计结果、全部里程碑、死路、决策）；`doom audit` 从原始日志重算所有判定。
- 经验卡：`knowledge/cards/`，`doom kb check` 检查并更新索引。

---

## 3. 过程中你看什么

| 想知道 | 看哪里 |
|---|---|
| 现在在做什么、下一步是什么 | `doom status -t <task>`、`doom next -t <task>` |
| 有哪些问题等你回答 | `doom await -t <task>` |
| 网页看板（任务、里程碑、A/B 分布图、待答问题，可以直接留言） | `doom serve`，打开 http://127.0.0.1:8765（VS Code Remote 要在 Ports 面板转发端口） |
| 每个里程碑改了什么、为什么 | 仓库里的 tag `<task>-M<n>`，提交信息就是里程碑卡；任务目录下的 `milestones/M<n>/CARD.md` |
| 分诊结论 | `$DRDOOM_HOME/tasks/<task>/triage/triage.md` |
| 报告 | `$DRDOOM_HOME/tasks/<task>/reports/`（Markdown + HTML + SVG） |
| GPU 被谁占着、为什么在等 | `doom lease status`；看板上的等待原因 |

agent 是否在推进，由证据判断（“doom 提醒”和看板都会显示）：

| 信号 | 含义 |
|---|---|
| `stale` | 什么活动都没有（可能卡住或退出了） |
| `spin` | 还在调用 doom，但没有进展，文件也没动（原地打转） |
| `no_record` | 文件在改，但没有记录 |
| `await_user` | 在等你答复 |
| `no_report` | 有进展，但超过 60 分钟没向你汇报 |
| `run_lost` | 某个命令超时后一直没结束 |

## 4. 过程中你做什么（只在需要时）

| 情况 | 你说 / 做 | doom 里的记录 |
|---|---|---|
| agent 问你问题 | 在对话框里回答 | `doom decide --gate <key> "…" --quote "<原话>"` |
| 补充要求、纠正方向 | 直接告诉 agent，或在终端 `doom prompt -t <task> "…"` | 记为 steer，agent 必须 `doom note --ack N` 确认后才能继续 |
| 叫停 | `doom steer <task> "收尾" --stop` | 不再开始新的尝试，agent 收尾 |
| 已推送的里程碑做错了 | 告诉 agent | `doom ms revoke` 撤回最近一个里程碑；覆盖远端前会问你 |
| 一段时间不在，让它按推荐继续 | “接下来 6 小时按推荐决定” | `doom decide --gate auto --default --delegate 6`，代决的事项会单独列在报告里 |
| agent 停了（会话结束、断线） | `doom revive start <task>` | 60 分钟无活动时自动续跑，每天最多 6 次，连续 2 次没进展就停 |
| 想让它在后台跑，不占对话框 | `doom prompt -t <task> "继续" --run` | 后台启动 Claude Code / Copilot；日志在 `notes/agent-*.log` |

---

## 5. 在终端里手动用（可选）

所有事情都可以不经过 agent 直接用命令完成。下面是一个完整流程：

```bash
export DRDOOM_TASK=q35-tpot
doom prompt "把 Qwen3.5-35B 在 TP2、ISL 1024/OSL 256、并发 16 下的 TPOT 降 15%，模型 /models/X，推送到 github.com/me/sglang 的 drdoom/q35 分支" \
     --repo /root/workspace/sglang --id q35-tpot      # 加 --dry-run 只看解析结果
doom decide "按推荐" --gate spec --quote "按推荐"
doom preflight && doom freeze
doom profile --trace TP-0.trace.json.gz --trace TP-1.trace.json.gz && doom analyze && doom triage
doom lane new graph --env SOME_FLAG=1 --engage '<只在新路径出现的日志正则>'
doom ms plan "开启 X" --expect 0.08 --lanes graph
doom try --lane graph --idea "开启 X" --expect 0.08      # 自测
doom ms prep --lane graph                                # 官方验收
doom ms close --what "…" --why "…" --next "<下一步承诺>"
doom ms push
doom learn && doom report --done && doom audit
```

也可以从模板建任务：`doom new <id> --from-json templates/task.pipeline.json`（另有 `task.kernel.json`、`task.layer.json`）。

### 常用命令

| 类别 | 命令 |
|---|---|
| 开始 | `prompt "<一句话>"`、`new`、`set key=value --why`、`preflight`、`freeze` |
| 分诊 | `profile --trace …`、`analyze`、`triage`、`hw show/calibrate` |
| 实现 | `lane new/set/list`、`try`、`run -- <cmd>`、`note`、`overlay apply/drop/status` |
| 里程碑 | `ms plan/bootstrap/prep/review/close/push/drop/revoke`、`extract`（kernel 子任务） |
| 与人交互 | `brief [--ask --gate K]`、`decide`、`await`、`steer`、`resume` |
| 查看 | `status`、`next`、`serve`、`lease status`、`audit` |
| 报告与知识 | `learn [--check]`、`report [--done]`、`kb search/new/check` |
| 运维 | `watch`、`notify`、`revive start/stop/status/check`、`install-skills`、`selftest`、`config` |

每条命令都支持 `--json`。退出码：0 成功 · 1 检查未通过 · 2 错误 · 3 被守卫拒绝（预算用尽、问题未答、已停止、门禁失败等）。每条命令的输出末尾都附有“doom 提醒”。

### bench 怎么写

bench 命令向 stdout 打印协议行，doom 只认这些行：
```
DD_METRIC case=<c> metric=<m> value=<v> [unit=us] [rank=<r>] [sample=<i>]
DD_REF case=<c> impl=<对照实现> value=<v>          # 对标对象的数字，只进表格；impl=canary 用于检测机器状态
DD_ENGAGE case=<c> path=<声明执行的路径>           # 只是声明，gate 还会用独立证据核对
```
随机种子用环境变量 `DRDOOM_SEED`，臂的代码目录用 `{wt:<repo>}` 或 `$DRDOOM_WT_<REPO>` 引用。serving 级任务可以由 doom 管理 server 生命周期（`serving.launch` 加 bench 命令），也可以由 bench 脚本自己启停 server（`serving.lifecycle=external`）。详见 `skills/drdoom-measure/SKILL.md` 和 `examples/moe-layer-tp/`。

---

## 6. 在 Claude Code / Copilot 里的差别

| | Claude Code | Copilot（VS Code Chat / Copilot CLI） |
|---|---|---|
| `/drdoom` 命令 | `~/.claude/commands/drdoom.md`（用户级）或项目 `.claude/commands/` | 项目 `.github/prompts/drdoom.prompt.md`（用 `--project` 安装） |
| skill 位置 | `~/.claude/skills/` | `~/.copilot/skills/`，项目级为 `.github/skills/` |
| 直接执行命令 | 对话框里以 `!` 开头，例如 `!doom status` | 请 agent 代为执行，或用终端 |
| 后台运行 | `doom prompt -t <task> "继续" --run --runtime claude` | `… --run --runtime copilot` |

后台运行时，Claude 默认使用 `--permission-mode acceptEdits` 并禁止 `git push`。想让它不停下来请求执行权限，可以在 `$DRDOOM_HOME/config.json` 的 `revive.claude_flags` 里加上 `--allowedTools "Bash(doom:*)"` 之类的规则。Copilot 的 skill 路径和命令参数尚未实测，不生效时直接告诉 agent“先读 /root/workspace/drdoom/skills/drdoom-orchestrator/SKILL.md”。

---

## 7. 目录

| 路径 | 内容 |
|---|---|
| `drdoom/` | CLI 与核心：`core` 状态机、`events` 哈希链、`verify` 验收算法、`ms` 里程碑、`lease` GPU 租约、`machine` 遥测与污染规则、`gates/`、`adapters/`（cmd、serving/SGLang）、`profile/`、`triage/`、`hw/`、`report/`、`intent`（一句话解析）、`kb`、`serve`、`notify`、`revive`、`runtime/` |
| `skills/` | 6 个核心 skill（orchestrator、lane、measure、review、triage、learn）和 5 个 playbook（kernel、launch、tuning、comm-overlap、sched）；方法论只链接 claude-skills（固定到 commit） |
| `commands/` | Claude Code 的 `/drdoom` 斜杠命令；Copilot 的 prompt 文件在 `templates/copilot/` |
| `templates/` | task.kernel / layer / pipeline.json，SPEC、LEARN、ENTRY、card、lane_brief |
| `knowledge/` | 经验卡与索引 |
| `examples/` | `toy-kernel`、`toy-pipeline`（CPU 演示）、`moe-layer-tp`（真实试点 A / B 模板）、`aiter-gdn-8792`（kernel 任务完整实例：继续优化 aiter PR #8792）、`aiter-gdn-8804`（用 doom 验证 aiter PR #8804 的加速）、`aiter-gdn-8804-opt`（在 PR #8804 之上继续优化 +18.2%，并修掉 doom 自身 12 个问题） |
| `docs/` | [PROMPT.md](docs/PROMPT.md)（一句话命令的写法）、[DESIGN.md](docs/DESIGN.md)（接口与实现修正）、[PILOT-A.md](docs/PILOT-A.md) / [PILOT-B.md](docs/PILOT-B.md)（真实 GPU 试点）、[RSI.md](docs/RSI.md)（自进化现状评估与规划）、`planning/`（规划文档） |
| `tests/` | 单元测试与端到端测试 |

## 8. 已知限制（v0.1）

- 未实现：serial chain / precision map / serving knee 分析器，量化 / 任务并行 / 并行布局 / 投机解码 playbook，warm A/B，vLLM 与 ATOM 原生 server 适配器（目前需要在 spec 里给出完整启动命令，或用外部生命周期），teachback，`kb promote`。
- 硬件表：MI308X 需要在本机运行一次 `doom hw calibrate`；MI300X / MI355X 是规格书数值。
- 容器里的 amd-smi 能看到其他容器的进程，但无法对应到本容器的 PID，所以卡是否被占用按显存和利用率阈值判断。
- Copilot 的 skill 路径和后台运行参数尚未实测。

## 9. 版权与致谢

设计借鉴 myflow（只借鉴设计，不含代码和原文）、GEAK（Apache-2.0，公式和协议注明出处）、claude-skills（方法论只链接）。详见 `NOTICE`。
