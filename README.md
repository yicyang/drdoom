# Doomsday（`doom`）

面向 AMD Instinct 的**长时程 GPU 推理性能优化 harness**，同时覆盖单 kernel 和整模型 pipeline。让 AI agent（Claude Code / GitHub Copilot）长时间自主优化时：

- **数字可信**：只有工具产生的数字算数。官方验收在干净 worktree 里，按预先登记的平衡块设计交替测量（两臂 ABBA / 三臂 Williams），用块配对比值的中位数加符号检验判定。事件哈希链加上从原始日志重算判定，保证可审计。
- **流程不跑偏**：状态机、守卫和活性判断只看证据，人只在少数 gate 介入（需求、计划、偏离承诺、回退、推送）。
- **知道先做什么**：解析 profile（torch profiler / rocprofv3 / rocpd），计算 idle、dispatch floor、roofline、暴露的通信、rank skew 等信号，再按杠杆阶梯给出候选和收益上限。
- **能学到东西**：生成阶段学习报告（工具出数字和 SVG 图，agent 只写叙述，叙述里的结果数字必须用占位符引用），沉淀经验卡。

核心只用 Python 标准库（≥ 3.8）。需要 GPU 的部分都有 CPU 上可跑的假实现，用于测试。

## 快速开始（CPU，约 15 秒）

```bash
git clone <this repo> doomsday && cd doomsday
python3 -m unittest discover -s tests -t .      # 或 bin/doom selftest
bash examples/toy-pipeline/demo.sh              # 两层流程完整演示
```

演示内容：分诊 → 配置杠杆（graph）→ 通信 overlap lane → 抽出 kernel 子任务并优化 → 回填到父任务并按 step 级重新验收 → 反例（kernel 单独测快 2×、端到端 flat，被拒绝）→ 学习报告 + 最终报告 + 审计。

## 一句话下达优化命令

**在 Claude Code / Copilot 的对话框里**：先执行一次 `doom install-skills --runtime both`，然后在对话框输入
`/doom 把 Qwen3.5-35B 在 TP2、并发 16 下的 TPOT 降 15%`。也可以直接说“用 doom 把……降 15%”。

**在终端里**：

```bash
doom prompt "把 Qwen3.5-35B 在 TP2、ISL 1024/OSL 256、并发 16 下的 TPOT 降 15%，模型 /models/Qwen3.5-35B-A3B-PTPC-FP8" \
    --repo /root/workspace/sglang --dry-run                  # 先看解析结果
doom prompt "<同一句话>" --repo /root/workspace/sglang --id q35   # 创建任务，挂一个 spec gate（问题都附推荐答案）
doom decide "按推荐" --gate spec --quote "按推荐" -t q35
doom prompt -t q35 "开始优化" --run                           # 后台启动 Claude Code / Copilot，按 doom skill 推进
doom prompt -t q35 "先别动 MoE，优先看 all-reduce overlap"     # 中途追加指令（steer，agent 必须确认）
```

完整说明见 [docs/PROMPT.md](docs/PROMPT.md)。

## 典型用法（真实任务，逐条命令）

```bash
export DOOM_HOME=/root/workspace/.doomsday       # 默认值；不要放 /tmp
doom new mytask --from-json templates/task.pipeline.json
doom brief "<一次问齐的需求>" --ask --gate spec   # 人答复后：doom decide --gate spec --quote "<原话>"
doom preflight && doom freeze
doom profile --trace TP-0.trace.json.gz --trace TP-1.trace.json.gz && doom analyze && doom triage
doom lane new graph --env SOME_FLAG=1 --engage '<候选路径的证据正则>'
doom ms plan "<标题>" --expect 0.08 --lanes graph
doom try --lane graph --idea "..." --expect 0.08     # 自测（未配对，不进报告）
doom ms prep --lane graph                            # 官方验收
doom ms close --what ... --why ... --next "<下一步承诺>"
doom ms push                                         # 第一次需要 gate push
doom learn && doom report --done && doom audit
```

agent 的用法写在 `skills/` 里：`doom install-skills --runtime both`（Claude Code 装到 `~/.claude/skills`，Copilot 装到 `~/.copilot/skills`；Copilot 的路径待 spike S7 确认）。

## 目录

| 路径 | 内容 |
|---|---|
| `doom/` | CLI 与核心：`core` 状态机 / `events` 哈希链 / `verify` 验收算法 / `ms` 里程碑 / `lease` GPU 租约 / `machine` 遥测与污染规则 / `gates/` / `adapters/`（cmd、serving/SGLang）/ `profile/` / `triage/` / `hw/` / `report/` / `kb` / `serve` / `notify` / `revive` / `runtime/` |
| `skills/` | 6 个核心 skill（orchestrator、lane、measure、review、triage、learn）和 5 个第一批 playbook（kernel、launch、tuning、comm-overlap、sched）；方法论只链接 claude-skills（固定到 commit） |
| `templates/` | task.kernel / layer / pipeline.json，SPEC、LEARN、ENTRY、card、lane_brief |
| `knowledge/` | 经验卡与生成的 INDEX（`doom kb check`） |
| `examples/` | `toy-kernel`、`toy-pipeline`（CPU 演示）、`moe-layer-tp`（试点 A：SDMA AR overlap 复现模板） |
| `docs/PROMPT.md` | `doom prompt` 使用说明（一句话下达优化命令） |
| `docs/DESIGN.md` | 模块接口、事件类型、实现时对规划的修正 |
| `docs/PILOT-A.md`、`docs/PILOT-B.md` | 真实 GPU 试点的结果和它们暴露的问题 |
| `tests/` | 约 170 个单元测试与端到端测试（`python3 -m unittest discover -s tests -t .`） |

## 退出码
0 成功 · 1 检查未通过 · 2 错误 · 3 被守卫拒绝。所有命令都支持 `--json`，输出末尾附“doom 提醒”。

## 已知限制（v0.1）
- 第二批功能未实现：serial chain / precision map / serving knee 分析器，量化 / 任务并行 / 并行布局 / 投机解码 playbook，warm A/B，vLLM 与 ATOM 原生 server 适配器，teachback，`kb promote`。
- MI300X / MI355X 的硬件表是规格书数值；MI308X 需要在每台机器上运行一次 `doom hw calibrate`（结果写入 `$DOOM_HOME`）。
- 真实 GPU 试点 A（SDMA AR overlap 复现：+24.0%，排序 4>2>8）和试点 B（doom 管理的 serving 生命周期，decode TPOT）都已完成，见 `docs/PILOT-A.md`、`docs/PILOT-B.md`。
- 容器里的 amd-smi 能看到其他容器的进程（宿主 PID，名称为 N/A），但无法对应到本容器的 PID，所以占用判断用显存和利用率阈值。
- Copilot CLI 的 skill 路径和 `-p` 参数未经实测（runtime/copilot.py 从配置读取）。

## 版权与致谢
设计借鉴 myflow（只借鉴设计）、GEAK（Apache-2.0，公式和协议注明出处）、claude-skills（方法论只链接）。详见 `NOTICE`。
