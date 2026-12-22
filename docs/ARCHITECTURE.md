# DrDoom 架构

DrDoom 的核心是一本**证据账本**：所有判断（是否变快、新路径是否执行、结论是否可信）都只从账本里的原始证据推出。围绕账本有四个平面：侦察、实验、裁决、交付；另有一个跨任务的进化平面（evolve），把历史变成下一个任务的参考，并把关工具自身的改动。另有两个角色：指挥（campaign）负责把任务依次带过这四个平面，驾驶舱（cockpit）负责与人和 agent 交互。

## 1. 架构图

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

## 2. 平面与职责

| 平面 | 目录 | 回答的问题 | 主要模块 |
|---|---|---|---|
| ledger 证据账本 | `drdoom/ledger/` | 发生过什么？哪些数字算数？ | `core` 任务与状态机，`events` 哈希链，`schema` 契约，`protocol` DD_* 行，`evidence` engagement 证据，`guard` 预算 / 活性 / 待答 gate |
| recon 侦察 | `drdoom/recon/` | 该试什么？社区里是否已经有现成实现？ | `survey` 复用调研，`preflight` 环境指纹，`profile/` + `triage/` 瓶颈画像与杠杆阶梯，`hw/` roofline 与 ISA 指纹，`kb` 经验卡 |
| lab 实验 | `drdoom/lab/` | 在哪里、用什么跑？ | `gitops` 多仓库 worktree，`lease` GPU 租约，`machine` 遥测与污染规则，`runner`，`overlay`，`adapters/`（cmd、serving） |
| judge 裁决 | `drdoom/judge/` | 结果算不算数？ | `verify` 预登记的块设计、A/A 对照、符号检验、采样上限；`gates/` 正确性 / engagement / parity / 精度 / 工作量守恒 / 复核；`suspicion` speed-of-light 检查与候选 diff 扫描；`audit` 从原始日志重算 |
| ship 交付 | `drdoom/ship/` | 交付什么、学到什么？ | 里程碑卡（即提交信息），阶段学习报告，最终报告，入口文档，SVG / HTML |
| evolve 进化 | `drdoom/evolve/` | 跨任务学到了什么？工具自己的改动能不能进？ | `history` / `calibrate` 历史与校准，`distill` 提炼候选，`friction` 摩擦，`replay` 回放集，`admit` 准入，`metrics` 指标。只读各任务账本，不改判定（见 [RSI.md](RSI.md) 第 7 节） |
| campaign 指挥 | `drdoom/campaign.py` | 下一步做什么？ | 把一个任务依次带过各平面：freeze → lane / try → ms plan → prep → close → push |
| cockpit 驾驶舱 | `drdoom/cockpit/` | 人和 agent 怎么参与？ | `cli`，`intent` 一句话解析，`serve` 看板，`notify`，`revive`，`runtime` 安装 skill 与斜杠命令 |

**依赖只能向下**：
- ledger 不依赖任何平面；
- lab 和 judge 只依赖 ledger；
- recon 可以用 lab（拉取社区仓库、硬件标定）；
- ship 可以读 judge（审计结果）；
- campaign 不依赖 cockpit。

[tests/test_architecture.py](../tests/test_architecture.py) 会检查这条规则，违反时测试失败。

## 3. 一个任务的证据闭环

```mermaid
flowchart LR
  R["侦察<br/>复用调研 · profile · 分诊"] --> H["假设<br/>ms plan：预测 · 依据 · 上限"]
  H --> E["实验<br/>lane 并行 · try 自测"]
  E --> J["裁决<br/>配对 A/B · A/A · gates"]
  J -->|"accepted"| S["交付<br/>里程碑卡 · tag · push"]
  J -->|"flat / noisy / regressed"| D["死路<br/>记录原因"]
  D --> H
  S --> L["沉淀<br/>learn · kb attest / retract"]
  L --> R
```

每一圈都在账本里留下证据：调研结论（`survey`）、计划（`ms.plan`）、自测（`try`）、单元与判定（`unit`、`verify`、`gate`）、里程碑（`ms.close`）、知识更新（`kb.attest`）。报告、看板和审计都只是账本的投影。

## 4. 设计原则

1. **证据优先于叙述**：agent 的自述不算数。数字来自工具，engagement 来自独立采集的日志或 ISA 指纹，判定可以从原始日志重算。
2. **先找再写**：每个优化目标都先检索社区实现（aiter、mori 等），能复用就不重写。没有调研结论时，第一个里程碑无法计划。
3. **默认怀疑**：两臂的工作量必须守恒；超过硬件峰值、或代码里出现计时 / 缓存 / 回退等可疑模式的收益，必须经过独立复核；红队测试集保证已知作弊手法都会被拦下（来源见 [PRIOR-ART.md](PRIOR-ART.md)）。
4. **对照要可信**：判定使用预登记的交替顺序、块配对比值和符号检验。可选 A/A 对照，把参考臂与自身的差异并入噪声底。保持操作数熵，并先确认实际派发的路径。
5. **在交付层级验收**：kernel 子任务的改动回填后，按父任务的层级（step / serving）重新验收。单独测快但端到端没有收益的改动会被拒绝。
6. **知识有信任等级**：经验卡按 confirms / contradicts 计算 ★ 等级，`high` 至少需要 2 次独立验证；被反驳的卡可以作废，不再被检索。死路卡写明是工程失败还是被证伪，以及满足什么条件才值得重测。
7. **核心零依赖**：只用 Python 标准库；torch、amd-smi、rocprof 都是可选证据源，缺失时降级。

## 5. 与 myflow 的关系

DrDoom 最初借鉴了 myflow 的流程设计（myflow 没有许可证，只借鉴设计，不含代码和原文）。两者的定位不同：

| | myflow | DrDoom |
|---|---|---|
| 关注点 | 按里程碑开发 / 优化单个 kernel 或新算子，交付物是面向 tech lead 的入口文档和测试覆盖表 | 跨 kernel / layer / step / serving 层级的推理性能优化，交付物是可审计的性能证据 |
| 结构 | 单层模块 | 证据账本 + 侦察 / 实验 / 裁决 / 交付平面，依赖方向由测试保证 |
| 方向从哪来 | agent 自行判断 | 复用调研 + profile 信号 + 杠杆阶梯 + 收益上限 + 历史经验卡 |
| 判定 | 自测加复核 | 预登记块设计、符号检验、A/A 对照、漂移检测、采样上限、engagement 证据 |
| 运行环境 | 单任务的 worktree | GPU 租约、机器遥测与污染规则、serving 生命周期、kernel 子任务递归 |
| 知识 | 经验卡 | 带信任等级的经验卡、spec 中的相关卡、复用调研报告 |

本次重构已完成：
- 改名为 DrDoom；
- 包按平面重组，加入依赖规则测试；
- 新增复用调研、A/A 对照和知识信任等级；
- README 改为围绕证据闭环组织。

### 后续路线

以下改动会改变对外接口，所以单独排期，每一项都要保证现有能力不退化：

1. **按平面组织的命令组**：增加 `doom recon survey|profile|triage`、`doom lab lane|try|run`、`doom judge verify|regate|audit`、`doom ship close|push|learn|report`。现有命令保留为别名，skill 和文档逐步迁移。
2. **活性信号改用证据语义**：例如 `stale` / `spin` / `no_record` 改为“无证据 / 只有调用没有证据 / 有改动没有证据”，看板按证据缺口展示。
3. **每个平面开放插件点**：survey 源（`survey.sources`，已支持）、serving 适配器（vLLM、ATOM 原生）、gate、profile 解析器，各自注册，不改 campaign。
4. **账本作为唯一接口**：看板、报告和外部工具只读账本投影（已基本做到），并补上账本 schema 版本号和迁移工具。
5. **借鉴 NVIDIA 侧工具的后续项**：小样本 Empirical-Bayes 门、迁移比、异卡复测与 top-N 重测、合并队列 CAS、数据驱动的计数器子集、收敛与停止规则、防篡改的测量进程、成本与收益曲线。详见 [PRIOR-ART.md](PRIOR-ART.md) 第 3 节。
