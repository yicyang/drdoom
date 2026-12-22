<p align="center">
  <img src="docs/assets/logo.jpg" alt="DrDoom" width="760">
</p>
<p align="center">
  <img src="docs/assets/banner.svg" alt="Kneel, latency. Doom has arrived." width="900">
</p>
<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

> **“拉特维尼亚的君主不需要 profiler 的同意。Doom 只需要证据。”**
>
> 凡夫俗子跑一次 bench 便高呼“快了 30%”；Doom 会让参考臂与自身对决，以符号检验宣判，再从原始日志重算一遍。
> 里德·理查兹会从零写一个 kernel；Doom 先巡视 aiter 与 mori，轮子若已存在，便将其征服。
> Doom 若失败，也会把这条死路刻入账本，让后来者不再重蹈。
>
> **—— 跪下吧，延迟。Doom 已降临。**

<sub>人设致敬漫威角色 Doctor Doom，本项目与漫威无关。</sub>

**DrDoom**（命令 `doom`）让 AI agent 在 AMD Instinct 上长时间自主优化 GPU 推理，从单个 kernel 到整模型 serving，同时不自欺。agent 负责写代码，DrDoom 负责测量、裁决和记忆。

> [!WARNING]
> **实验性项目。** 个人研究原型，不是 AMD 官方产品，不适合用于生产环境。
> - 命令和数据格式随时可能变化，不另行通知。
> - 只在少量任务上试过，而且只用过 MI308X。文中的数字采用前请重新测量。
> - 现有数据还不足以证明自进化会让它越用越强。
> - agent 会修改代码、执行命令。请在隔离环境里使用，合入前逐一审查改动。

## 一个任务怎么走

```mermaid
flowchart TD
  A["一句话<br/>/drdoom 把 TPOT 降 15% ……"] --> B{{"你确认一次需求"}}
  B --> C["冻结<br/>基线 · bench · 噪声底"]
  C --> D["复用调研<br/>aiter / mori 里有没有现成的？"]
  D --> E["分诊<br/>profile → 瓶颈 → 先试便宜的杠杆"]
  E --> F["计划<br/>预测收益 + 以前相似的失败"]
  F --> G["lane<br/>agent 在各自的 worktree 里尝试"]
  G --> H{{"官方配对 A/B<br/>+ gate"}}
  H -->|"accepted"| I["里程碑<br/>tag · 卡片 · 推送"]
  H -->|"其他结论"| J["死路<br/>记录原因"]
  J --> F
  I --> K{"达到目标<br/>或预算用完？"}
  K -->|"否：瓶颈已转移"| E
  K -->|"是"| L["处理经验<br/>报告 · 审计"]
```

只有需求、第一个计划、偏离承诺和回退会来问你，其余自动进行。

## 数字为什么可信

```mermaid
flowchart LR
  P["参考臂<br/>上一个里程碑"] --> R["交替测量<br/>同一批 GPU · 干净 worktree<br/>预先登记的顺序"]
  C["候选臂"] --> R
  R --> V["判定<br/>块配对比值 · 符号检验<br/>必须超过噪声底"]
  V --> G["gate"]
  G --> G1["新代码确实执行了"]
  G --> G2["输出仍然正确"]
  G --> G3["两臂做的工作一样多"]
  G --> G4["好得不像真的？<br/>独立复核"]
  G1 & G2 & G3 & G4 --> OK["accepted"]
  OK --> AU["哈希链账本<br/>doom audit 从原始日志<br/>重算判定"]
```

只有 `doom` 测出的数字算数。agent 自测的数字（`doom try`）不会当作结果汇报。

## 怎么从任务里学习

```mermaid
flowchart LR
  T["任务 N<br/>成功 · 死路 · 预测偏差"] --> S{{"经验逐条处理完<br/>任务才能结束"}}
  S -->|"值得留"| K["经验卡 ★"]
  S -->|"不值得 / 错了"| X["拒绝并写明原因"]
  K -->|"2 个任务验证过"| SK["写进 agent 的 skill"]
  K -->|"被反驳"| W["撤下"]
  K --> N["任务 N+1 一开始就看到<br/>经验卡 · 相似失败 ·<br/>过去的预测偏差"]
  SK --> N
  N --> T
  T -.->|"反复出现的摩擦"| Q["修改 DrDoom 自身"]
  Q --> AD{{"doom evolve admit<br/>当前版本用历史判定<br/>回放检验新版本"}}
  AD -->|"动到裁决规则"| H["需要你批准"]
  AD -->|"判定一致且测试通过"| M["可以合入"]
```

任何改动都不会自动合入。细节见 [docs/RSI.md](docs/RSI.md)。

## 快速开始

```bash
git clone https://github.com/yicyang/drdoom.git && cd drdoom
export PATH=$PWD/bin:$PATH
export DRDOOM_HOME=/持久目录/.drdoom              # 任务数据，不要放 /tmp
doom install-skills                             # Copilot Chat 里用 /drdoom 要加 --project <仓库>
bash examples/toy-pipeline/demo.sh              # 纯 CPU 走完整个流程，约 15 秒
```

然后在 Claude Code 或 Copilot 里说：

```
/drdoom 把 Qwen3.5-35B 在 TP2、ISL 1024/OSL 256、并发 16 下的 TPOT 降 15%，模型 /models/Qwen3.5-35B，
        改 /root/workspace/sglang，推送到 github.com/me/sglang 的 drdoom/q35 分支
```

没说清的会一次问齐。写法见 [docs/PROMPT.md](docs/PROMPT.md)。

| 你想 | 怎么做 |
|---|---|
| 看进度和下一步 | `doom status`、`doom next` |
| 回答问题 | 在对话框里回复，agent 会记下原话 |
| 调整方向 | 告诉 agent，或 `doom prompt -t <task> "……"` |
| 叫停 | `doom steer <task> "收尾" --stop` |
| 换个会话继续 | `doom status --handoff` 输出新 agent 需要的全部信息 |
| 看结果 | `$DRDOOM_HOME/tasks/<task>/reports/` |

全部命令见 `doom --help`。退出码：0 成功，1 检查未通过，2 错误，3 被守卫拒绝。

## 架构

```mermaid
flowchart TB
  U["你 + agent"] --> CK["cockpit 驾驶舱<br/>命令 · 一句话解析"]
  CK --> CA["campaign 指挥<br/>带任务走过各平面"]
  CA --> RE["recon 侦察<br/>该试什么"]
  CA --> LA["lab 实验<br/>在哪里跑"]
  CA --> JU["judge 裁决<br/>算不算数"]
  CA --> SH["ship 交付<br/>卡片 · 报告"]
  CK --> EV["evolve 进化<br/>跨任务学习"]
  RE & LA & JU & SH & EV --> LE[("ledger 账本<br/>哈希链证据")]
```

依赖只能向下，由测试检查。模块约定见 [docs/DESIGN.md](docs/DESIGN.md)。

## 战绩

| 任务 | 结果 |
|---|---|
| MoE serving 里的 SDMA all-reduce overlap（[试点 A](docs/PILOT-A.md)） | **+24.0%** |
| 验证 aiter PR #8804 的说法（[示例](examples/aiter-gdn-8804/README.md)） | 确认 **+39.3%**；所谓“两档 placement”其实是 GPU 降频 |
| 在 PR #8804 之上继续优化（[示例](examples/aiter-gdn-8804-opt/README.md)） | 三个里程碑，**+18.2%** |
| 改进 aiter PR #8792（[示例](examples/aiter-gdn-8792/README.md)） | 没有方向通过，如实记录 |

## 局限

- 只内置 SGLang 的服务启动；vLLM、ATOM 需要给出完整启动命令。
- MI300X、MI355X 的峰值来自规格书；MI308X 需要先跑一次 `doom hw calibrate`。
- Copilot 的 skill 路径还没有实测。

来源与致谢见 [NOTICE](NOTICE) 和 [docs/PRIOR-ART.md](docs/PRIOR-ART.md)。
