# DrDoom 设计说明（实现契约）

本文件是各模块之间的接口约定。

设计原则：

1. **证据优先于叙述**：agent 的自述不算数；判定可以从原始日志重算。
2. **先找再写**：没有复用调研结论时，第一个里程碑无法计划。
3. **默认怀疑**：工作量必须守恒；好得可疑的收益必须独立复核。
4. **在交付层级验收**：kernel 子任务的改动回填后，按父任务的层级重新验收。
5. **知识有信任等级**：经验卡靠独立任务验证升级，被反驳就撤下。
6. **核心零依赖**：torch、amd-smi、rocprof 都是可选证据源，缺失时降级。

## 1. 分层（平面）

```
drdoom/
  ledger/   core（Task / 目录 / 状态机） events（哈希链） schema（默认值 / 校验 / 契约） config（$DRDOOM_HOME）
            protocol（DD_* 解析） evidence（engagement 证据采集） guard（提醒、活性、预算、待答 gate）
  recon/    survey（社区实现复用调研） kb（经验卡、信任等级） preflight（环境指纹）
            profile/（model torch_trace rocprof load steps） triage/（analyzers rules ladder render） hw/（table calibrate isa）
  lab/      gitops（多仓库 worktree / 快照 / tag / 推送） lease（GPU 租约） machine（遥测 / canary / 污染规则）
            runner（进程组 / 超时 / 环境） arms（两臂身份） adapters/（cmd；serving/{base,sglang}）
  judge/    verify（块设计、A/A 对照、符号检验、采样上限） gates/（correctness engage parity accuracy review） audit（重算判定）
  ship/     card（里程碑卡） learn final svg html（报告）
  evolve/   history calibrate distill friction replay（worker） admit metrics（跨任务学习与自改准入）
  campaign.py  指挥：freeze、lane、try、里程碑 plan / prep / regate / close / push
  cockpit/  cli（命令分发、--json、退出码、提醒） intent（一句话解析） handoff（会话交接） runtime（安装 skill） evolve_cli
  util.py   标准库小工具（叶子模块）
```

依赖只能向下：ledger 不依赖任何平面；lab、judge 只依赖 ledger；recon 可用 lab（拉取社区仓库、跑 calibrate）；ship 可读 judge（审计结果）；evolve 可读 recon（经验卡）和 judge；campaign 不依赖 cockpit。`tests/test_architecture.py` 检查这条规则。

规则：核心只用标准库（Python ≥ 3.8，`from __future__ import annotations`）；可选依赖只出现在 `tests/crosscheck/` 和 `hw/calibrate.py`（torch），缺失时降级。

## 2. 任务目录

`$DRDOOM_HOME/tasks/<id>/`：`task.json`、`events.jsonl`、`.events.head`、`STATUS.md`、`env_report.json`、
`runs/<run-id>/{cmd.txt,stdout.log,meta.json}`、`lanes/<lane>.json`、`wt/<lane>/<repo>/`、`milestones/M<n>/`、
`notes/`、`profile/`、`triage/`、`reports/`、`cache/<lane>/`、`telemetry/`。

## 3. 事件类型（events.jsonl 的 `kind`）

| kind | data 字段 |
|---|---|
| `task.new` | kind, level, repos, parent, warnings |
| `state` | from, to, why, forced |
| `set` | key, old, new, class(contract/goalpost/other), why |
| `preflight` | env_report（见 §5）, fingerprint_hash |
| `freeze` | baseline{repo: commit}, contract_hash, oracle{repo:{path: hash}}, invariant_hash, noise_floor, units, values{case/metric: v}, required_keys, rules{values, files}（验收规则；之后改动要过 gate rules） |
| `lane.new` | lane, repos{name: worktree}, base{name: commit}, allowed{repos, env} |
| `try` | lane, idea, expect, commits{repo: sha}, status(ok/fail/refused), correctness, metrics{"case/metric": v}, run_id |
| `run` | run_id, cmd, rc, timed_out, log, duration_s |
| `unit` | verify_id, arm(F/P/C/A/B), block, idx, status(ok/void), void_reason, values{"case/metric": v}, artifact, evidence{file: hash}, duration_s, work{"case/key": v}, intensity{"case/metric": {...}} |
| `verify` | verify_id, key, arms, kind(inc/cum), verdict, r, noise, thr, n_blocks, n_pos, k_min, strong, per_case{...}, regress_cases[], units_ok, units_void, settings（判定时的配置，审计按它重算） |
| `gate` | gate（correctness / engage / parity / smoke / gsm8k / work / suspicion / review）, result(pass/fail/unvalidated/n/a), level, detail, verify_id；suspicion 的 detail.findings 非空时 review 变为必需 |
| `ms.plan` | n, title, category, expect, basis, ceiling, lanes, deviation, prior（历史校准，可为空）, recall[]（相似的失败尝试） |
| `ms.prep` | n, lane, candidate{repo: sha}, verify_ids |
| `ms.review` | n, reviewer, findings, outcome, verify_id（只对这次验收有效） |
| `ms.close` | n, tag, commits{repo: sha}, expect, measured_inc, measured_cum, verdict, chain{seq,hash}, anchor(local/external) |
| `ms.push` / `ms.drop` / `ms.revoke` | n, repos{repo: status} |
| `brief` / `decide` | text, gate, ask / quote, default, delegate_until, approved（`--reject` 时为 false） |
| `steer` / `note` / `ack` | text, stop / kind, ack |
| `profile` / `analyze` / `triage` | paths, signals_path, candidates_path, gate_below_target |
| `learn` / `report` | round, path |
| `deviation` / `goalpost` | what, why |
| `survey` | terms, sources[{name, url, subdir, commit, status}], hits[{source, file, url, terms}], report；或 skipped, why |
| `kb.attest` / `kb.retract` | card, outcome(confirm/refute/misleading/not-applicable), confirms, contradicts / retracted |
| `kb.suggested` | step（new / spec / plan）, cards[] |
| `evolve.resolve` | id（<task>#<seq>）, as（card:<name> / rejected / wrong）, why, refs |
| `evolve.defer` | open（未处理条数）, why |

报告和审计都只从这些事件和 `runs/` 里的原始日志取数。

## 4. 统一输出协议（protocol.py）

```
DD_METRIC case=<c> metric=<m> value=<v> [unit=..] [rank=..] [sample=..] [flops=..] [bytes=..] [level=..]
DD_REF case=<c> impl=<name> value=<v>
DD_ENGAGE case=<c> path=<..> [values=k=v;k=v]
DD_ACC case=<c> metric=<m> value=<v>
DD_INFO key=<k> value=<v>
DD_WORK case=<c> key=<k> value=<v>
```
`protocol.parse(text) -> ParseResult(metrics, refs, engages, accs, infos, errors)`；
`protocol.unit_values(result, default_metric, rank_agg) -> {"case/metric": float}`；
`protocol.unit_work(result) -> {"case/key": total}`（工作量守恒，`work` gate）；
`protocol.unit_intensity(result, default_metric) -> {"case/metric": {flops, bytes, unit, dtype}}`（speed-of-light 检查，`judge/suspicion.py`）。

## 5. 机器状态（machine.py）

`snapshot() -> {"source": "amd-smi"|"rocm-smi"|"unknown", "ok": bool, "gpus": [{"index", "bdf", "uuid", "util", "vram_gb", "gfx_mhz", "power_w", "pids": []}], "host": {"load1", "ncpu", "mem_avail_frac"}}`；
`DRDOOM_AMDSMI_CMD` 可指向 fake（测试用，输出与 `amd-smi metric --json` / `process --json` 同形的 JSON）。

## 6. 验收算法（verify.py）

见 prompt v2 §6.4。`order(arms, blocks) -> [(block, arm)]`；`decide(units, arms, cfg) -> Verdict`。

## 7. serving 单元（adapters/serving）

`ServingAdapter.unit(env, workload) -> {"status": "ok"|"void", "void_reason", "values": {"case/metric": v}, "log": path, "lifecycle": {...}}`，与 `cmd` 适配器的单元结果同形，因此 verify.py 不区分层级。

## 8. profile / triage

`profile.load.load_any(paths) -> Trace(events, ranks, meta, limitations)`；
`triage.analyzers.analyze(trace, hw) -> signals`（`signals.json`）；
`triage.rules.evaluate(signals, ctx) -> candidates`；`triage.ladder.rank(candidates) -> {"by_ladder", "by_pct_gpu", "by_gain"}`；
`triage.render.triage_md(...)`。

## 9. 实现时对规划（prompt v2）的修正

| 规划中的设计 | 实现中发现的问题 | 现在的做法 |
|---|---|---|
| drift：`|a_m − a_1| / median(a) > thr` | 参考臂首尾差不会超过它自身的极差，而 thr ≥ 2×噪声，所以这个条件永远不会触发 | 参考臂在时间上**单调**变化，`|drift| > max(min_improve, noise)`，且候选臂同向；drift 在 noisy 之前判定（漂移本身会抬高噪声） |
| `stack` | 噪声用半极差、阈值取 2×噪声时，一个方向相反的块通常会把阈值抬过中位数，所以 `stack` 只有在参考臂与候选臂反向波动时才会出现 | 保留，测试覆盖这种情况；论证见 tests/test_verify.py |
| 臂的制品身份 | 用 worktree 路径作身份时，每次验收都不一样，`assert_legs_differ` 和采样上限都会失效 | 身份 = 各仓库 commit + 声明的环境变量值 + 环境变量所指文件的哈希 |
| 一个 verify_id 同时记录 inc 和 cum | 报告视图会用后一个覆盖前一个 | cum 用 `<vid>#cum`，`units_from=<vid>` 指回共享的单元 |
| 事件里 `arms` 用 dict | 事件按 canonical JSON 写入（键排序），参考臂 / 候选臂的顺序丢失 | `arms=[ref, cand]` 用 list，设计字母放在 `design` |
| amd-smi 进程表判占用 | 容器内能看到其他容器的进程（宿主 PID、名称 N/A），每个进程在每张卡上都显示约 2 MB，单个进程的显存数值甚至可能大于整卡用量 | 占用只看整卡利用率和显存；进程表只作参考 |
| engagement 正则是任务级 | 多条 lane 杠杆不同，证据也不同 | `doom lane new --engage <regex>`，按 lane 覆盖 |
| sampler 频率 1 Hz | `amd-smi metric -u -c -p -m --json` 耗时约 0.4 s | 默认 2 s 采样一次 |
| serving 级 smoke 必需 | bench 自己管理 server（`lifecycle=external`）时，doom 无法运行 4 类冒烟测试，里程碑永远关不上 | parity 通过（输出与参考臂一致）时，smoke 视为满足；parity 为 n/a 时 smoke 仍是必需 |
