# Doomsday 设计说明（实现契约）

本文件是各模块之间的接口约定；完整的需求与理由见仓库外的 `Doomsday_开发Prompt_v2.md` / `Doomsday_Review.md`（规划仓库 `yicyang/doomsday-plan`）。

## 1. 分层

```
cli.py ── 命令分发、--json、退出码、提醒
  ├─ core.py      Task / 任务目录 / 状态机        events.py  哈希链
  ├─ schema.py    task.json 默认值 / 校验 / 契约   config.py  $DOOM_HOME
  ├─ guard.py     提醒、活性、预算
  ├─ gitops.py    多仓库 worktree / 快照 / tag / 分阶段推送
  ├─ lease.py     GPU 租约（flock，物理身份）       machine.py 遥测 / canary / 污染规则
  ├─ runner.py    进程组 / 超时 / pyc / 环境        protocol.py DD_* 解析
  ├─ verify.py    统一验收算法（块设计、符号检验、采样上限）
  ├─ ms.py        里程碑生命周期                     overlay.py env / file-deploy / worktree / pymod
  ├─ gates/       correctness engage parity accuracy review
  ├─ adapters/    cmd.py；serving/{base,sglang}.py
  ├─ profile/     model torch_trace rocprof load steps
  ├─ triage/      analyzers rules ladder render
  ├─ hw/          table calibrate
  ├─ report/      card learn final entry svg html audit
  └─ kb.py serve.py notify.py revive.py runtime/
```

规则：核心只用标准库（Python ≥ 3.8，`from __future__ import annotations`）；可选依赖只出现在 `tests/crosscheck/` 和 `hw/calibrate.py`（torch），缺失时降级。

## 2. 任务目录

`$DOOM_HOME/tasks/<id>/`：`task.json`、`events.jsonl`、`.events.head`、`STATUS.md`、`env_report.json`、
`runs/<run-id>/{cmd.txt,stdout.log,meta.json}`、`lanes/<lane>.json`、`wt/<lane>/<repo>/`、`milestones/M<n>/`、
`notes/`、`profile/`、`triage/`、`overlay/<name>/manifest.json`、`reports/`、`cache/<lane>/`、`telemetry/`。

## 3. 事件类型（events.jsonl 的 `kind`）

| kind | data 字段 |
|---|---|
| `task.new` | kind, level, repos, parent, warnings |
| `state` | from, to, why, forced |
| `set` | key, old, new, class(contract/goalpost/other), why |
| `preflight` | env_report（见 §5）, fingerprint_hash |
| `freeze` | baseline{repo: commit}, contract_hash, oracle{repo:{path: hash}}, invariant_hash, noise_floor, units, values{case/metric: v}, required_keys |
| `lane.new` | lane, repos{name: worktree}, base{name: commit}, allowed{repos, env} |
| `try` | lane, idea, expect, commits{repo: sha}, status(ok/fail/refused), correctness, metrics{"case/metric": v}, run_id |
| `run` | run_id, cmd, rc, timed_out, log, duration_s |
| `unit` | verify_id, arm(F/P/C/A/B), block, idx, status(ok/void), void_reason, values{"case/metric": v}, artifact, evidence{file: hash}, duration_s |
| `verify` | verify_id, key, arms, kind(inc/cum), verdict, r, noise, thr, n_blocks, n_pos, k_min, strong, per_case{...}, regress_cases[], units_ok, units_void |
| `gate` | gate, result(pass/fail/unvalidated/n/a), level, detail, verify_id |
| `ms.plan` | n, title, category, expect, basis, ceiling, lanes, deviation |
| `ms.prep` | n, lane, candidate{repo: sha}, verify_ids |
| `ms.review` | n, reviewer, findings |
| `ms.close` | n, tag, commits{repo: sha}, expect, measured_inc, measured_cum, verdict, chain{seq,hash}, anchor(local/external) |
| `ms.push` / `ms.drop` / `ms.revoke` | n, repos{repo: status} |
| `brief` / `decide` | text, gate, ask / quote, default, delegate_until |
| `steer` / `note` / `ack` | text, stop / kind, ack |
| `overlay.apply` / `overlay.drop` | name, type, manifest_hash |
| `profile` / `analyze` / `triage` | paths, signals_path, candidates_path, gate_below_target |
| `learn` / `report` | round, path |
| `deviation` / `goalpost` | what, why |

报告、审计、看板都只从这些事件和 `runs/` 里的原始日志取数。

## 4. 统一输出协议（protocol.py）

```
DD_METRIC case=<c> metric=<m> value=<v> [unit=..] [rank=..] [sample=..] [flops=..] [bytes=..] [level=..]
DD_REF case=<c> impl=<name> value=<v>
DD_ENGAGE case=<c> path=<..> [values=k=v;k=v]
DD_ACC case=<c> metric=<m> value=<v>
DD_INFO key=<k> value=<v>
```
`protocol.parse(text) -> ParseResult(metrics, refs, engages, accs, infos, errors)`；
`protocol.unit_values(result, default_metric, rank_agg) -> {"case/metric": float}`。

## 5. 机器状态（machine.py）

`snapshot() -> {"source": "amd-smi"|"rocm-smi"|"unknown", "ok": bool, "gpus": [{"index", "bdf", "uuid", "util", "vram_gb", "gfx_mhz", "power_w", "pids": []}], "host": {"load1", "ncpu", "mem_avail_frac"}}`；
`DOOM_AMDSMI_CMD` 可指向 fake（测试用，输出与 `amd-smi metric --json` / `process --json` 同形的 JSON）。

## 6. 验收算法（verify.py）

见 prompt v2 §6.4。`order(arms, blocks) -> [(block, arm)]`；`decide(units, arms, cfg) -> Verdict`。

## 7. serving 单元（adapters/serving）

`ServingAdapter.unit(env, workload) -> {"status": "ok"|"void", "void_reason", "values": {"case/metric": v}, "log": path, "lifecycle": {...}}`，与 `cmd` 适配器的单元结果同形，因此 verify.py 不区分层级。

## 8. profile / triage

`profile.load.load_any(paths) -> Trace(events, ranks, meta, limitations)`；
`triage.analyzers.analyze(trace, hw) -> signals`（`signals.json`）；
`triage.rules.evaluate(signals, ctx) -> candidates`；`triage.ladder.rank(candidates) -> {"by_ladder", "by_pct_gpu", "by_gain"}`；
`triage.render.triage_md(...)`。
