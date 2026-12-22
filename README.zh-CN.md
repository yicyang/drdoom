<p align="center">
  <img src="docs/assets/logo.jpg" alt="DrDoom" width="760">
</p>
<p align="center">
  <img src="docs/assets/banner.svg" alt="Kneel, latency. Doom has arrived." width="900">
</p>
<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

> [!WARNING]
> **实验性项目。** DrDoom 是个人研究原型，不是 AMD 官方产品，也不适合直接用于生产环境。
> - 命令、配置和数据格式随时可能变化，不另行通知。
> - 只在少量任务上试过，而且只用过 MI308X。文中的收益只对应当时的负载和机器，采用前请自己重新测量。
> - 自进化（`doom evolve`）处于早期阶段，现有数据还不足以证明它会越用越强。
> - 它会让 AI agent 修改代码、执行命令。请在隔离环境里使用，合入前逐一审查改动。

# DrDoom（命令 `doom`）

> **“拉特维尼亚的君主不需要 profiler 的同意。Doom 只需要证据。”**
>
> 此乃 **维克多·冯·杜姆（Victor von Doom）**，拉特维尼亚之主，科学与秘术的双料至尊。
> Doom 的铁甲之下是 MI300X 的 304 个 CU，Doom 的斗篷之上流淌着 HBM3 的 5.3 TB/s。
>
> Doom 从不乞求认可——Doom 只陈述事实，而事实都写在哈希链里。
> 凡夫俗子跑一次 bench 便高呼“快了 30%”；Doom 会让参考臂与自身对决（A/A），在预先登记的顺序里交替测量，以符号检验宣判，再从原始日志重算一遍。
> 任何不能复现的加速，在 Doom 面前都只是噪声。
>
> **里德·理查兹**会从零写一个 kernel，然后为它的优雅沾沾自喜；
> Doom 出手之前，先巡视 aiter 与 mori 的领土——轮子若已存在，便将其征服，而非重铸。
>
> Doom 的每一次失败，都是别人的 bench 写错了；但即便如此，Doom 也会把这条死路刻入账本，让后来者不再重蹈。
> 经验卡在 Doom 的审视下要么获得星辰（★），要么被永久放逐。
>
> 瓶颈会逃，Doom 会追；roofline 尚有余量，Doom 绝不收兵。
> 里程碑是 Doom 的战旗，噪声底是 Doom 的护盾，`doom audit` 是 Doom 的法庭——在这里，判决从不上诉。
>
> 本项目曾名 *Doomsday*。末日不是一天，而是每一个慢 kernel 的结局。
>
> **—— 跪下吧，延迟。Doom 已降临。**

<sub>人设致敬漫威角色 Doctor Doom，本项目与漫威无关。</sub>

面向 AMD Instinct 的**长时程 GPU 推理性能优化 harness**，覆盖从单 kernel 到整模型 serving 的各个层级（SGLang / ATOM、aiter / FlyDSL、MI300X / MI308X / MI355X）。AI agent（Claude Code 或 GitHub Copilot）在 DrDoom 的约束下长时间自主优化，每一步都在**证据账本**里留下可重算的证据：

- **先找再写**：动手之前先检索 ROCm/aiter、ROCm/mori 等社区仓库，能直接用或改写的实现优先复用。
- **知道先做什么**：解析 profile，计算空闲、launch 开销、roofline、暴露的通信、rank 偏差等信号，按“先便宜后昂贵”的杠杆阶梯给出候选和收益上限，并附上相关的历史经验卡。
- **数字可信**：只有工具测出的数字算数。官方验收在干净 worktree 里按预登记顺序交替测量，用块配对比值和符号检验判定，可加 A/A 对照；新路径是否真的执行，靠独立采集的日志或 ISA 指纹证明。事件日志有哈希链保护，所有判定都能从原始日志重算。
- **不跑偏**：状态机、守卫和活性判断只看证据，不看 agent 的自述。人只在需求、计划、偏离承诺、回退这几个点介入。
- **越用越强**：任务的经验（成功和失败）没处理完就不能收尾，下一个任务一开始就能看到；经验卡带 ★ 信任等级，每次任务都会验证或反驳已有的卡，经两个任务验证的卡会写进 agent 的 skill；每个新计划都会看到同类预测过去准不准、哪些相似尝试已经失败过；DrDoom 自身的改动，要先由当前版本在历史任务上回放评判，才能合入。

核心只用 Python 标准库（≥ 3.8）。真实 GPU 上的结果见 [docs/PILOT-A.md](docs/PILOT-A.md)（SDMA all-reduce overlap 复现，+24.0%）、[docs/PILOT-B.md](docs/PILOT-B.md) 和 [examples/aiter-gdn-8804-opt](examples/aiter-gdn-8804-opt/README.md)（在 aiter PR #8804 之上继续优化 +18.2%）。

---

## 架构

DrDoom 由一本证据账本和四个平面组成，再加上 campaign（指挥）和 cockpit（驾驶舱）。依赖只能向下，由 `tests/test_architecture.py` 检查。细节见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

```mermaid
flowchart TB
  AGENT["Claude Code / Copilot<br/>drdoom-* skills + playbooks"]
  HUMAN["人"]

  subgraph COCKPIT["cockpit 驾驶舱"]
    CLI["cli<br/>doom 命令 · --json · 退出码 · 提醒"]
    INTAKE["intent<br/>一句话 → spec 草案"]
    OPS["serve 看板 · notify<br/>revive · runtime"]
  end

  CAMP["campaign 指挥<br/>freeze · lane · try · ms plan / prep / close / push"]

  COMMUNITY[("社区实现<br/>ROCm/aiter · ROCm/mori")]
  KB[("knowledge/<br/>经验卡 ★ 等级")]
  GPU["GPU 与目标仓库<br/>MI300X / MI308X / MI355X"]

  RECON["recon 侦察<br/>survey · preflight<br/>profile · triage<br/>hw / isa · kb"]
  LAB["lab 实验<br/>gitops worktree · lease<br/>machine · runner<br/>overlay · adapters"]
  JUDGE["judge 裁决<br/>verify：块配对 · A/A<br/>符号检验 · 采样上限<br/>gates · audit"]
  SHIP["ship 交付<br/>里程碑卡 · learn<br/>final · entry<br/>svg / html"]

  LEDGER[("ledger 证据账本<br/>events.jsonl 哈希链 · task.json 契约 · DD_* 协议 · evidence · guard")]

  AGENT --> CLI
  HUMAN --> CLI
  HUMAN --> OPS
  CLI --> CAMP
  COMMUNITY -.->|"复用调研"| RECON
  KB -.->|"检索 / attest"| RECON
  CAMP --> RECON
  CAMP --> LAB
  CAMP --> JUDGE
  CAMP --> SHIP
  GPU -.->|"lease + worktree"| LAB
  RECON --> LEDGER
  LAB --> LEDGER
  JUDGE --> LEDGER
  SHIP --> LEDGER
```

| 平面 | 回答的问题 | 主要内容 |
|---|---|---|
| **ledger** 证据账本 | 发生过什么？哪些数字算数？ | 任务状态机、哈希链事件、测量契约、DD_* 协议、engagement 证据、守卫 |
| **recon** 侦察 | 该试什么？社区里是否已经有现成实现？ | 复用调研、环境指纹、profile 与分诊、roofline 与 ISA 指纹、经验卡 |
| **lab** 实验 | 在哪里、用什么跑？ | 多仓库 worktree、GPU 租约、机器遥测与污染规则、overlay、cmd / serving 适配器 |
| **judge** 裁决 | 结果算不算数？ | 块配对验收、A/A 对照、正确性 / engagement / parity / 精度 / 复核 gate、审计 |
| **ship** 交付 | 交付什么、学到什么？ | 里程碑卡（即提交信息）、学习报告、最终报告、SVG / HTML |

## 工作流程

```mermaid
flowchart TD
  START["一句话任务<br/>/drdoom 或 doom prompt"] --> SPEC{{"需求确认 gate<br/>doom decide --gate spec"}}
  SPEC --> PRE["环境指纹<br/>doom preflight"]
  PRE --> FREEZE["冻结基线、oracle、噪声底<br/>doom freeze"]
  FREEZE --> SURVEY["复用调研<br/>doom survey → doom note --kind survey"]
  SURVEY --> ROUTE{{"选方向"}}
  ROUTE -->|"自动"| TRIAGE["profile → analyze → triage<br/>杠杆阶梯 · 收益上限 · 相关经验卡"]
  ROUTE -->|"人工指定类别"| PLAN
  TRIAGE --> PLAN["里程碑计划<br/>doom ms plan：预测 · 依据 · 上限"]
  TRIAGE -.->|"热点 kernel"| CHILD["kernel 子任务<br/>doom extract，走同一流程"]
  CHILD -.->|"回填，按父层级重验"| LANES
  PLAN --> LANES["并行 lane 实验<br/>doom lane new · doom try（自测，不进报告）"]
  LANES --> PREP{{"官方验收 doom ms prep<br/>配对 A/B（可加 A/A）+ gates"}}
  PREP -->|"accepted"| CLOSE["里程碑卡 + tag + 推送<br/>doom ms close / push"]
  PREP -->|"flat · noisy · drift · regressed"| DEAD["记录死路<br/>doom note --kind deadend · doom ms drop"]
  DEAD --> PLAN
  CLOSE --> LEARN["阶段学习与经验卡<br/>doom learn · doom kb attest"]
  LEARN --> DONE{{"达到目标或预算用尽？"}}
  DONE -->|"否：瓶颈已转移，重新 profile"| TRIAGE
  DONE -->|"是"| REPORT["最终报告 + 审计<br/>doom report --done · doom audit"]
```

---

## 1. 安装（一次）

```bash
git clone https://github.com/yicyang/drdoom.git /root/workspace/drdoom
cat >> ~/.bashrc <<'EOF'
export PATH=/root/workspace/drdoom/bin:$PATH
export DRDOOM_HOME=/root/workspace/.drdoom      # 任务数据；放在持久卷上，不要用 /tmp
EOF
source ~/.bashrc

doom selftest                                   # 约 1 分钟，约 200 个测试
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

## 2. 一个任务怎么走

下面以一个 serving 优化任务为例；kernel 任务的流程相同，只是测量层级更低。

### 2.1 发起：一句话任务

在 Claude Code 或 Copilot 的对话框里输入：

```
/drdoom 把 Qwen3.5-35B 在 TP2、ISL 1024/OSL 256、并发 16 下的 TPOT 降 15%，模型 /models/Qwen3.5-35B-A3B-PTPC-FP8，
      改 /root/workspace/sglang，对标当前版本，推送到 github.com/yicyang/sglang 的 drdoom/q35-tpot 分支
```

- **不用 `/drdoom` 也可以**：直接说“用 doom 把……降 15%”，agent 会读 `drdoom-orchestrator` skill 并替你运行 `doom prompt`。对话框里不需要手打 `doom prompt`。
- 一句话里可以写：
  - 指标：TPOT / TTFT / 吞吐 / step 时间 / kernel 延迟；
  - 目标：“降 15%”“提升 20%”“1.2x”；
  - workload：模型和路径、TP/DP/EP、ISL/OSL、并发、decode/prefill、框架、GPU 型号；
  - 改哪个仓库、杠杆提示（“通信 overlap”“调优表”“量化”……）、对照基线、交付方式。

  只做实验时写“不推送”，里程碑只打本地 tag。完整写法见 [docs/PROMPT.md](docs/PROMPT.md)。
- 没写到的信息不要紧，需求确认时会一次问齐。

### 2.2 需求确认（spec gate）

agent 把 DrDoom 解析出的理解和问题一次性交给你，分六部分：
1. 理解与假设：任务类型、测量层级、路线、仓库、workload；
2. 待回答的问题，每题都附推荐答案；
3. 性能目标与对照来源；
4. 精度参考：
   - kernel / layer 级：与参考实现对比的正确性测试；
   - serving 级：输出一致性；基线自身不确定时，降级为 4 类 prompt 冒烟；
   - 量化任务：另加 gsm8k；
5. 推送目标；
6. 相关经验卡（带 ★ 等级）。

你在对话框里回答，或者只说“按推荐”。agent 用 `doom decide --gate spec --quote "<你的原话>"` 记录。批准需求就同时批准了推送目标，之后推送不再单独问。

### 2.3 侦察（recon）

- `doom preflight`：生成环境报告，内容包括 GPU、ROCm、框架版本、可用后端、模型结构，作为环境指纹。
- `doom freeze`：在干净 worktree 上把基线测若干次，记录逐 case 数字和**噪声底**，并冻结 oracle（正确性测试、bench、容差）和测量契约。之后 bench 或 workload 的任何改动都会被发现。
- `doom survey`：在 ROCm/aiter 的 `aiter/`、ROCm/mori 等社区仓库里检索能直接用或改写的实现，生成 `reports/SURVEY.md`。
  - agent 读完命中的实现后，用 `doom note --kind survey "<直接复用 / 参考改写 / 没有可用实现：原因>"` 记录结论。
  - **没有结论时，第一个里程碑无法计划**；确实不需要调研时，用 `doom survey --skip --why "..."` 说明原因。
  - 检索源可以用 `survey.sources` 或 `--source name=URL[@subdir]` 增加。
- 选方向：
  - **自动路线**：采集 profile（graph on、按阶段、多 rank）后，运行 `doom analyze` 和 `doom triage` 生成 `triage.md`，内容包括瓶颈画像、按 %GPU 和按预期收益的两种排序、杠杆阶梯，以及各候选的收益上限（标明是可证明的上界还是估计）。
  - **人工路线**：一句话里已经指明类别时，跳过分诊直接做。

### 2.4 实验（lab）

- `doom ms plan`：写清预测收益、依据和上限。
  - 第一次计划和偏离上次承诺的计划会问你；与承诺一致的只发通知。
  - 预测收益低于 2 倍噪声底时，DrDoom 会提示“这个 A/B 回答不了问题”。
- 每个方向一条 lane：一组独立 worktree，缓存目录各自隔离；建 lane 时就要写好 engagement 证据规则（`--engage`）。
- 子 agent 用 `doom try` 提交尝试，得到的只是**自测数字**：没有配对，不进报告。

### 2.5 裁决（judge）

`doom ms prep` 在干净 worktree 里换随机种子，在同一组卡上按预先登记的顺序交替测量：
- 默认对比上一里程碑和候选（ABBA）；
- 单元便宜时加入冻结基线，用三臂 Williams 设计；
- 开启 `verify.aa_control` 时，参考臂在每块里出现两次，两次之间的差异并入噪声底。

判定结果中只有一种能关闭里程碑：
- `accepted`：块配对比值的中位数超过阈值，且各块方向一致；
- `stack`（只是假设）、`noisy`、`drift`、`flat`、`regressed`、`void`：都不能关闭里程碑。

同时必须通过以下 gate：
- engagement：新路径真的执行了。证据是独立采集的日志、kernel 名或 ISA 指纹（`doom hw isa`）；证据规则写错时，用 `doom ms regate` 从已记录的日志重评，不用重测。
- 输出一致或精度冒烟；
- 正确性。
- 工作量守恒：bench 打印了 `DD_WORK` 计数（完成的请求数、输出 token 数、输出元素数）时，两臂的工作量必须完全一致；靠少处理请求、截断输出换来的“加速”判为 fail。

**默认怀疑。** 出现以下任一情况时，必须派一个独立的复核 agent：
- 收益超过预测 2 倍；
- 指标声明的 `bytes=` / `flops=` 隐含的带宽或算力超过规格峰值的 1.1 倍（speed-of-light 检查）；
- 候选 diff 里出现已知的作弊模式：新建 stream、替换计时器、缓存结果、吞掉异常、异常时悄悄回退到参考实现、读取当前是哪个臂。

`tests/test_redteam.py` 里的红队测试集保证这些防线有效。思路来自 KernelBench、CUDA-L1、StackEvolve 等工具，见 [docs/PRIOR-ART.md](docs/PRIOR-ART.md)。

**每个性能里程碑都必须比上一个快。** 只在自测里变快的改动（例如依赖未提交的文件或本地缓存）会在干净 worktree 里被识破。

### 2.6 交付与沉淀（ship）

- `doom ms close` + `doom ms push`：提交 + tag + 推送。提交信息就是里程碑卡：做了什么、为什么、与计划的差异、性能、gate、下一步承诺。
- 每个里程碑之后重新 profile、重新分诊，因为瓶颈会转移。
- 每轮结束时，`doom learn` 生成阶段学习报告 `LEARN-R<k>.md`：
  - 内容：一句话结论、瓶颈画像、有效改动和原理、**死路**、预测 vs 实测、可迁移结论，外加 5 类 SVG 图；
  - 叙述中的结果数字必须用占位符引用工具算出的值，`doom learn --check` 会检查。
- 结束时：
  - `doom report --done` 生成最终报告；
  - `doom audit` 从原始日志重算所有判定。
- 经验卡在 `knowledge/cards/`：
  - `doom kb attest <card> --outcome confirm|refute` 记录这次任务验证或反驳了哪张卡；
  - `doom kb retract` 作废错误的卡；
  - `doom evolve distill` 列出这次任务里还没处理的经验，`doom evolve status` 看跨任务指标，见 [docs/RSI.md](docs/RSI.md) 第 7 节；
  - `doom kb check` 检查并更新索引。

### 2.7 kernel 子任务（需要时）

分诊指向某个离 roofline 很远的热点 kernel 时，agent 用 `doom extract` 抽出一个独立的 kernel 子任务（真实 shape + 参考 I/O），子任务里同样先做复用调研再优化。完成后把改动回填到父任务的 lane，**按父任务的层级（serving / step）重新验收**：单独测快、端到端没收益的改动会被拒绝。

---

## 3. 观察与干预

### 看什么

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

### 做什么（只在需要时）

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

## 4. 在终端里手动用（可选）

所有事情都可以不经过 agent 直接用命令完成。下面是一个完整流程：

```bash
export DRDOOM_TASK=q35-tpot
doom prompt "把 Qwen3.5-35B 在 TP2、ISL 1024/OSL 256、并发 16 下的 TPOT 降 15%，模型 /models/X，推送到 github.com/me/sglang 的 drdoom/q35 分支" \
     --repo /root/workspace/sglang --id q35-tpot      # 加 --dry-run 只看解析结果
doom decide "按推荐" --gate spec --quote "按推荐"
doom preflight && doom freeze
doom survey --query <算子名> <关键词>   # 读命中的实现后：
doom note --kind survey "参考 aiter/... 改写 / 没有可用实现：原因"
doom profile --trace TP-0.trace.json.gz --trace TP-1.trace.json.gz && doom analyze && doom triage
doom lane new graph --env SOME_FLAG=1 --engage '<只在新路径出现的日志正则>'
doom ms plan "开启 X" --expect 0.08 --lanes graph
doom try --lane graph --idea "开启 X" --expect 0.08      # 自测
doom screen --rounds 2 --variant base: --variant x:SOME_FLAG=1 -- bash bench.sh   # 同一 lease 交错筛选（诊断）
doom screen --metric qps_per_gpu --direction max --require "mean_tpot_ms<=21" \
  --variant c14:CONC=14 --variant c18:CONC=18 -- bash bench.sh                    # 带约束的参数扫描
doom ms prep --lane graph                                # 官方验收
doom ms close --what "…" --why "…" --next "<下一步承诺>"
doom ms push
doom learn && doom report --done && doom audit
```

`doom run` 会把租到的 GPU（序号和物理 ID）写进 `runs/<id>/meta.json`，`--on 2,3` 可以指定卡。`doom screen` 在**同一个 lease** 上按轮次交错（ABBA）运行多个环境变体，按主指标中位数比较，并用 `--require` 选出满足约束的最优变体；它消除了卡对差异（本机约 2%），适合在配对 A/B 之前筛 1–2% 的杠杆，但不能替代 `doom ms prep`。每完成一个单元就更新 `runs/<screen_id>.json`，中断后已完成的单元仍保留（`complete: false`）。doom 启动的每条命令都带有 `DRDOOM_RUN_TOKEN` 环境变量；命令结束、超时或被中断时，带这个标记的进程都会被清理，包括 `setsid` 拉起的 server，所以不会有进程在 lease 释放后还占着卡。

也可以从模板建任务：`doom new <id> --from-json templates/task.pipeline.json`（另有 `task.kernel.json`、`task.layer.json`）。

### 常用命令（按平面）

| 平面 | 命令 |
|---|---|
| 驾驶舱 | `prompt "<一句话>"`、`brief [--ask --gate K]`、`decide`、`await`、`steer`、`resume`、`status`、`next`、`serve`、`watch`、`notify`、`revive start/stop/status/check`、`install-skills`、`selftest`、`config` |
| 账本 | `new`、`set key=value --why`、`note`、`audit` |
| 侦察 | `preflight`、`survey [--query …] [--skip --why]`、`profile --trace …`、`analyze`、`triage`、`hw show/calibrate/isa`、`kb search/new/check/attest/retract/promote` |
| 进化 | `evolve status/recall/friction/distill/resolve`、`evolve freeze-replay/replay/admit`（DrDoom 自身的改动） |
| 实验 | `freeze`、`lane new/set/list`、`try`、`run -- <cmd>`、`overlay apply/drop/status`、`lease status`、`extract`（kernel 子任务） |
| 裁决与交付 | `ms plan/bootstrap/prep/regate/review/close/push/drop/revoke`、`learn [--check]`、`report [--done]` |

每条命令都支持 `--json`。退出码：0 成功 · 1 检查未通过 · 2 错误 · 3 被守卫拒绝（预算用尽、问题未答、已停止、门禁失败等）。每条命令的输出末尾都附有“doom 提醒”。

### bench 怎么写

bench 命令向 stdout 打印协议行，doom 只认这些行：
```
DD_METRIC case=<c> metric=<m> value=<v> [unit=us] [rank=<r>] [sample=<i>]
DD_REF case=<c> impl=<对照实现> value=<v>          # 对标对象的数字，只进表格；impl=canary 用于检测机器状态
DD_ENGAGE case=<c> path=<声明执行的路径>           # 只是声明，gate 还会用独立证据核对
DD_WORK case=<c> key=<k> value=<v>                 # 实际完成的工作量（请求、token、元素），两臂必须一致
```
随机种子用环境变量 `DRDOOM_SEED`，臂的代码目录用 `{wt:<repo>}` 或 `$DRDOOM_WT_<REPO>` 引用。serving 级任务可以由 doom 管理 server 生命周期（`serving.launch` 加 bench 命令），也可以由 bench 脚本自己启停 server（`serving.lifecycle=external`）。详见 `skills/drdoom-measure/SKILL.md` 和 `examples/moe-layer-tp/`。

---

## 5. 在 Claude Code / Copilot 里的差别

| | Claude Code | Copilot（VS Code Chat / Copilot CLI） |
|---|---|---|
| `/drdoom` 命令 | `~/.claude/commands/drdoom.md`（用户级）或项目 `.claude/commands/` | 项目 `.github/prompts/drdoom.prompt.md`（用 `--project` 安装） |
| skill 位置 | `~/.claude/skills/` | `~/.copilot/skills/`，项目级为 `.github/skills/` |
| 直接执行命令 | 对话框里以 `!` 开头，例如 `!doom status` | 请 agent 代为执行，或用终端 |
| 后台运行 | `doom prompt -t <task> "继续" --run --runtime claude` | `… --run --runtime copilot` |

后台运行时，Claude 默认使用 `--permission-mode acceptEdits` 并禁止 `git push`。想让它不停下来请求执行权限，可以在 `$DRDOOM_HOME/config.json` 的 `revive.claude_flags` 里加上 `--allowedTools "Bash(doom:*)"` 之类的规则。Copilot 的 skill 路径和命令参数尚未实测，不生效时直接告诉 agent“先读 /root/workspace/drdoom/skills/drdoom-orchestrator/SKILL.md”。

---

## 6. 目录

| 路径 | 内容 |
|---|---|
| `drdoom/ledger/` | 证据账本：`core` 任务与状态机、`events` 哈希链、`schema` 契约、`config`、`protocol` DD_* 解析、`evidence` engagement 证据、`guard` 守卫 |
| `drdoom/recon/` | 侦察：`survey` 复用调研、`preflight`、`profile/`、`triage/`、`hw/`（硬件表、标定、ISA 指纹）、`kb` 经验卡 |
| `drdoom/lab/` | 实验：`gitops`、`lease` GPU 租约、`machine` 遥测与污染规则、`runner`、`overlay`、`adapters/`（cmd、serving/SGLang） |
| `drdoom/judge/` | 裁决：`verify` 验收算法、`gates/`、`audit` |
| `drdoom/ship/` | 交付：里程碑卡、学习报告、最终报告、入口文档、SVG / HTML |
| `drdoom/evolve/` | 进化：跨任务学习（校准、提炼、摩擦）和 DrDoom 自身改动的准入；冻结样本在 `replay/` |
| `drdoom/campaign.py` | 指挥：freeze、lane、try、里程碑生命周期 |
| `drdoom/cockpit/` | 驾驶舱：`cli`、`intent` 一句话解析、`serve` 看板、`notify`、`revive`、`runtime/` |
| `skills/` | 6 个核心 skill（drdoom-orchestrator、lane、measure、review、triage、learn）和 5 个 playbook（kernel、launch、tuning、comm-overlap、sched）；方法论只链接 claude-skills（固定到 commit） |
| `commands/` | Claude Code 的 `/drdoom` 斜杠命令；Copilot 的 prompt 文件在 `templates/copilot/` |
| `templates/` | task.kernel / layer / pipeline.json，SPEC、LEARN、ENTRY、card、lane_brief |
| `knowledge/` | 经验卡（带 ★ 信任等级）与索引 |
| `examples/` | `toy-kernel`、`toy-pipeline`（CPU 演示）、`moe-layer-tp`（真实试点 A / B 模板）、`aiter-gdn-8792`（kernel 任务完整实例：继续优化 aiter PR #8792）、`aiter-gdn-8804`（验证 aiter PR #8804 的加速）、`aiter-gdn-8804-opt`（在 PR #8804 之上继续优化 +18.2%，并修掉工具自身 12 个问题） |
| `docs/` | [ARCHITECTURE.md](docs/ARCHITECTURE.md)（架构与路线）、[PRIOR-ART.md](docs/PRIOR-ART.md)（NVIDIA 侧同类工具调研与借鉴）、[PROMPT.md](docs/PROMPT.md)（一句话任务的写法）、[DESIGN.md](docs/DESIGN.md)（接口契约与实现修正）、[PILOT-A.md](docs/PILOT-A.md) / [PILOT-B.md](docs/PILOT-B.md)（真实 GPU 试点）、[RSI.md](docs/RSI.md)（自进化规划）、`planning/`（规划文档） |
| `tests/` | 单元测试、端到端测试、架构依赖测试 |

## 7. 已知限制（v0.1）

- 未实现：serial chain / precision map / serving knee 分析器，量化 / 任务并行 / 并行布局 / 投机解码 playbook，warm A/B，vLLM 与 ATOM 原生 server 适配器（目前需要在 spec 里给出完整启动命令，或用外部生命周期），teachback，按平面组织的命令组（见 [ARCHITECTURE.md](docs/ARCHITECTURE.md) 后续路线）。
- 硬件表：MI308X 需要在本机运行一次 `doom hw calibrate`；MI300X / MI355X 是规格书数值。
- 容器里的 amd-smi 能看到其他容器的进程，但无法对应到本容器的 PID，所以卡是否被占用按显存和利用率阈值判断。
- Copilot 的 skill 路径和后台运行参数尚未实测。
- 复用调研是关键词检索（路径和内容命中排序），是否能复用仍由 agent 读代码判断。

## 8. 版权与致谢

早期设计借鉴 myflow（只借鉴设计，不含代码和原文；两者的区别见 [ARCHITECTURE.md](docs/ARCHITECTURE.md) 第 5 节）、GEAK（Apache-2.0，公式和协议注明出处）、claude-skills（方法论只链接）。详见 `NOTICE`。
