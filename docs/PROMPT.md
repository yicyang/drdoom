# 用一句话下达优化命令：`doom prompt` 使用说明

## 0. 在对话框里怎么用（Claude Code / Copilot）

**对话框里不需要输入 `doom prompt`**。`doom prompt` 是终端命令，由 agent 替你执行。对话框里有两种写法：

**写法一：`/drdoom` 斜杠命令（推荐）**。先在终端执行一次：
```bash
export PATH=/root/workspace/drdoom/bin:$PATH
doom install-skills --runtime both                                 # Claude Code：装 skill 和 /drdoom 命令（用户级）
doom install-skills --runtime both --project /root/workspace/sglang # Copilot（VS Code）：在项目里生成 .github/prompts/drdoom.prompt.md
```
然后在对话框里输入：
```
/drdoom 把 Qwen3.5-35B 在 TP2、ISL 1024/OSL 256、并发 16 下的 TPOT 降 15%，模型 /models/Qwen3.5-35B-A3B-PTPC-FP8，改 /root/workspace/sglang
```
agent 会先展示解析结果和问题清单，你在对话框里回答即可，比如“按推荐”，或逐条回答。之后 agent 会按 doom 的流程推进，遇到需要你决定的事会停下来问。

**写法二：直接说话**。不用斜杠命令也可以，在对话框里写：
```
用 doom 把 Qwen3.5-35B 在 TP2、并发 16 下的 TPOT 降 15%。先读 /root/workspace/drdoom/skills/drdoom-orchestrator/SKILL.md
```

**想自己在对话框里执行命令**：Claude Code 里在行首加 `!` 可以直接执行 shell 命令，例如 `!doom status`。Copilot Chat 里请 agent 代为执行，或者在 VS Code 的终端里执行。

> Copilot 的 prompt 文件（`.github/prompts/drdoom.prompt.md`，在 VS Code Copilot Chat 里输入 `/drdoom` 调用）和 skill 路径尚未实测（spike S7）。不生效时用写法二。

下面几节是终端里的用法，供想手动操作的人参考。

## 0.1 终端用法概览

`doom prompt` 把一句自然语言的优化目标变成一个 doom 任务：

1. 解析出指标、目标、模型、并行布局、workload、框架、GPU、阶段、任务类型、杠杆提示和仓库路径。解析用的是确定的规则，不依赖大模型，结果可以复现，也能用 `--dry-run` 先预览。
2. 创建任务草稿（task.json），把“理解到的内容 + 还缺的信息（每项带推荐答案）”作为**一个** spec gate 一次问齐。
3. 可选：`--run` 启动 Claude Code 或 Copilot CLI 的非交互会话，让 agent 按 `drdoom-orchestrator` skill 推进整个优化。

## 1. 最快上手

```bash
export DRDOOM_HOME=/root/workspace/.drdoom          # 任务数据目录（默认值；不要用 /tmp）
export PATH=/root/workspace/drdoom/bin:$PATH

# 先预览解析结果，不创建任务
doom prompt "把 Qwen3.5-35B 在 TP2、ISL 1024/OSL 256、并发 16 下的 TPOT 降 15%，模型 /models/Qwen3.5-35B-A3B-PTPC-FP8" --dry-run

# 确认无误后创建任务，并指定要修改的仓库
doom prompt "把 Qwen3.5-35B 在 TP2、ISL 1024/OSL 256、并发 16 下的 TPOT 降 15%，模型 /models/Qwen3.5-35B-A3B-PTPC-FP8" \
    --repo /root/workspace/sglang --repo /root/workspace/aiter --id q35-tpot

# 回答 spec gate（一次答齐；没提到的问题按推荐答案处理）
doom decide "按推荐；推送到 git@github.com:me/sglang.git 的 drdoom/q35 分支" --gate spec --quote "<你的原话>" -t q35-tpot

# 交给 agent 推进（后台运行，日志写在任务目录的 notes/agent-*.log）
doom prompt -t q35-tpot "开始优化" --run
```

如果推荐答案都可以接受，可以一步完成：

```bash
doom prompt "优化 /root/workspace/aiter 里的 rmsnorm kernel，延迟降低 30%" --yes --run
```

## 2. 一句话里可以写什么

| 想表达的 | 写法示例 | 解析结果 |
|---|---|---|
| 指标 | TPOT、TTFT、ITL、吞吐 / throughput / tok/s、QPS、step 时间、层延迟、延迟 / latency | `median_tpot_ms`、`median_ttft_ms`、`median_itl_ms`、`output_throughput`、`request_throughput`、`step_us`、`layer_us`、`latency_us` |
| 目标 | “降 15%” / “降低 15%”、“提升 20%”、“快 10%”、“1.2x” / “1.2 倍” | 统一成“越大越好”的比值：时间降 15% 记为 1/(1−0.15) ≈ 1.176；提升 20% 记为 1.2 |
| 并行布局 | TP2、DP4、EP8、“8 卡” | `workload.tp/dp/ep`、`gpu.count` |
| workload | “ISL 1024/OSL 256”、“输入 12K 输出 500”、“1024/256”、“并发 16”、“c16”、“batch 32” | `workload.isl/osl/concurrency/batch` |
| 模型 | Qwen3.5-35B、DeepSeek-V3、Llama-…，或路径 `/models/...` | `workload.model`、`workload.model_path` |
| 阶段 | decode / 解码、prefill / 预填充 / extend | `workload.phase` |
| 框架 | sglang、vllm、atom | `serving.framework`（第一批只内置 SGLang 的启动和 bench 命令） |
| GPU | MI300X、MI308X、MI355X | `hw.gpu`（选硬件表） |
| 任务类型 | 提到 kernel / 算子 → kernel 任务；提到层 / layer → layer 任务；其他 → pipeline 任务（有并发、TPOT、TTFT、吞吐时为 serving 级，否则为 step 级） | `kind`、`metric.level` |
| 杠杆提示 | 通信 / all-reduce / overlap / SDMA、调优表 / 回退、量化 / FP8 / MXFP4、graph / launch / 融合、调度 / chunked prefill、投机解码 / MTP | `category`，路线设为 manual（直接走指定类别，跳过自动分诊） |
| 仓库 | 句子里出现的 git 仓库绝对路径，或 `--repo` 参数 | `repos`（role=target） |
| 对标什么 | “对标 aiter_ptpc”、“对标 PR 当前版本 f8ed2d4”、“相比 v0.4” | `metric.reference`（截到下一个逗号 / 句号） |
| 推到哪里 | “推送到 github.com/me/sglang 的 drdoom/q35 分支”；“不推送” / “不要 push” / “只在本地” | `git.url` + `git.branch`（批准 spec 即批准推送）；或 `git.push=never`（`ms push` 直接拒绝） |

没有提到杠杆提示时，pipeline 任务走**自动分诊路线**：profile → analyze → triage，由工具决定先做哪一类优化。

## 3. spec gate：一次问齐

`doom prompt` 只会挂一个 spec gate，内容包括：

- **原话**和**理解**：kind / level / 指标 / 目标 / 路线 / workload；
- **问题清单**：每题都附推荐答案，标“可选”的可以不答。常见问题：
  - 要修改哪些仓库（target）、哪些只读（dep）；
  - 模型权重路径，以及没写的 ISL / OSL / 并发；
  - kernel / layer / step 任务的 bench 命令和正确性命令（也可以交给 agent，按 `drdoom-measure` skill 编写）；
  - 用几张卡；
  - 量化任务的精度参考和容差（默认 gsm8k 5-shot greedy 200 题、容差 0.01，外加 4 类冒烟）；
  - engagement 证据、推送目标（可选）。
- **相关经验**（第 6 部分）：从 `knowledge/cards/` 按作用域（架构、优化类别、框架）筛出的经验卡，pitfall 排前。agent 开工前读完，并在第一份 brief 里说明采纳了哪些。

回答方式：

```bash
doom await -t <task>                                         # 查看未回答的问题
doom decide "<答复摘要>" --gate spec --quote "<你的原话>" -t <task>
doom set workload.model_path=/models/X --why "spec 答复" -t <task>   # 需要改字段时
```

在 spec 被回答（或 `--yes`）之前，`doom next` 只会返回 `await_user`，agent 不会开始优化。

## 4. 交给 agent：`--run`

```bash
doom prompt -t <task> "开始优化" --run                        # 后台运行，自动选择运行时
doom prompt -t <task> "开始优化" --run --runtime copilot      # 指定 Copilot CLI
doom prompt -t <task> "开始优化" --run --foreground           # 在当前终端运行
doom prompt -t <task> "开始优化" --run --dry-run              # 只打印将要执行的命令
```

- 运行时：`--runtime auto` 依次看配置里的 `runtime`、PATH 上的 `claude`、`copilot`。命令行参数可以在 `$DRDOOM_HOME/config.json` 的 `revive.claude_flags` / `revive.copilot_flags` 里覆盖。默认 Claude 使用 `--permission-mode acceptEdits` 并禁止 `git push`；Copilot 的参数还没有实测（spike S7）。
- agent 收到的提示词要求它：先读 `skills/drdoom-orchestrator/SKILL.md`；每一步先运行 `doom next`；数字只来自 doom；遇到未答的 gate 就 `doom brief` 加 `doom await` 后退出，不替你回答。
- 建议先装 skill：`doom install-skills --runtime both`。
- 启动记录在事件 `agent.launch` 里。进度用 `doom status -t <task>` 或看板 `doom serve` 查看；长时间无人推进时可以用 `doom revive start <task>` 自动续跑。

## 5. 中途追加指令

对已有任务再写一句话，会作为 **steer** 留言，agent 必须用 `doom note --ack <编号>` 确认后才能继续尝试：

```bash
doom prompt -t q35-tpot "先别动 MoE，优先看 decode 的 all-reduce overlap"          # 只留言
doom prompt -t q35-tpot "chunked prefill 改成 16K 再试一次" --run                   # 留言并拉起 agent
doom steer q35-tpot "收尾，不要再开新 lane" --stop                                 # 叫停
```

## 6. 例子

| 一句话 | 结果 |
|---|---|
| `把 Qwen3.5-35B 在 TP2、ISL 1024/OSL 256、并发 16 下的 TPOT 降 15%，模型 /models/...` | pipeline / serving / `median_tpot_ms`，目标 1.176；生成 SGLang 启动命令和 bench 命令；走自动分诊 |
| `优化 /root/workspace/aiter 里的 rmsnorm kernel，延迟降低 30%` | kernel / kernel / `latency_us`，目标 1.43；仓库取自句子；需要 bench 和正确性命令 |
| `MI355X 8卡 vllm 上 DeepSeek-V3 prefill 吞吐提升 20%，考虑 FP8 量化` | pipeline / serving / `output_throughput`，目标 1.2；类别 quant（gsm8k gate 必需）；要求提供 vLLM 启动命令 |
| `decode 的 all-reduce 没藏住，想做通信 overlap，TP4，step 时间快 10%` | pipeline / step / `step_us`；类别 comm-overlap，走人工路线 |

## 7. 注意事项

- 解析结果只是草稿。spec gate 就是用来纠正它的：解析错了直接在答复里改，或者用 `doom set ... --why` 修改。
- 目标会被统一成“越大越好”的比值，所以“TPOT 降 15%”对应的目标是 +17.6%，不是 +15%。
- 冻结之后，测量契约字段（bench 命令、workload、指标、仓库等）就不能随意修改，改了需要 `doom freeze --refreeze`。
- 第一批只内置 SGLang 的启动和 bench 命令；vLLM / ATOM 原生 server 需要在 spec 里给出完整命令。
