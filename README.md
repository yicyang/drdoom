<p align="center">
  <img src="docs/assets/logo.jpg" alt="DrDoom" width="760">
</p>
<p align="center">
  <img src="docs/assets/banner.svg" alt="Kneel, latency. Doom has arrived." width="900">
</p>

<p align="center">
  <img alt="Status: experimental" src="https://img.shields.io/badge/status-experimental-d9822b?style=for-the-badge&labelColor=101a12">
  <img alt="Python 3.8+" src="https://img.shields.io/badge/python-3.8%2B-0b0f0c?style=for-the-badge&logo=python&logoColor=39ff88&labelColor=101a12">
  <img alt="stdlib only" src="https://img.shields.io/badge/deps-stdlib_only-0b0f0c?style=for-the-badge&labelColor=101a12&color=1f6f3f">
  <img alt="AMD Instinct" src="https://img.shields.io/badge/AMD_Instinct-MI300X%20%7C%20MI308X%20%7C%20MI355X-0b0f0c?style=for-the-badge&logo=amd&logoColor=39ff88&labelColor=101a12">
  <img alt="ROCm" src="https://img.shields.io/badge/ROCm-aiter%20%7C%20FlyDSL%20%7C%20SGLang-0b0f0c?style=for-the-badge&labelColor=101a12&color=1f6f3f">
  <br>
  <img alt="Agents" src="https://img.shields.io/badge/agents-Claude_Code%20%7C%20Copilot-0b0f0c?style=for-the-badge&labelColor=101a12&color=1f6f3f">
  <img alt="Tests" src="https://img.shields.io/badge/tests-200%2B_passing-39ff88?style=for-the-badge&labelColor=101a12">
  <img alt="Verdicts" src="https://img.shields.io/badge/verdicts-recomputable-39ff88?style=for-the-badge&labelColor=101a12">
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#architecture">Architecture</a> ·
  <a href="#workflow">Workflow</a> ·
  <a href="#1-install-once">Install</a> ·
  <a href="#2-walking-through-a-task">Walkthrough</a> ·
  <a href="#4-using-it-from-the-terminal-optional">Commands</a> ·
  <a href="#6-layout">Layout</a>
</p>

> [!WARNING]
> **Experimental project.** DrDoom is a personal research prototype, not an official AMD product, and not ready for production use.
> - Commands, configuration and data formats can change without notice.
> - It has been tried on a small number of tasks, on MI308X only. The gains reported here belong to those workloads and machines; measure again before relying on them.
> - Self-improvement (`doom evolve`) is at an early stage: there is not yet enough data to show that DrDoom gets better over time.
> - It lets AI agents change code and run commands. Use it in an isolated environment, and review every change before merging.

---

> **"The monarch of Latveria does not ask a profiler for permission. Doom asks only for evidence."**
>
> This is **Victor von Doom**: sovereign of Latveria, master of both science and sorcery.
> Beneath Doom's armor beat the 304 compute units of an MI300X; through Doom's cloak flow 5.3 TB/s of HBM3.
>
> Doom does not beg for approval. Doom states facts, and every fact is written into a hash chain.
> Lesser minds run a bench once and proclaim "30% faster!" Doom makes the reference duel itself (A/A), interleaves the arms in a pre-registered order, passes sentence with a sign test, and then recomputes the whole verdict from the raw logs.
> Before Doom, any speed-up that cannot be reproduced is merely noise.
>
> **Reed Richards** would write a kernel from scratch and admire its elegance.
> Before Doom strikes, Doom surveys the territories of aiter and mori. If the wheel already exists, Doom conquers it instead of forging another.
>
> When Doom fails, someone else's bench was wrong. Even so, Doom carves that dead end into the ledger so that no one walks it again.
> Under Doom's gaze, every knowledge card either earns its stars (★) or is banished forever.
>
> Bottlenecks flee; Doom pursues. While the roofline has headroom left, Doom does not retreat.
> Milestones are Doom's banners, the noise floor is Doom's shield, and `doom audit` is Doom's tribunal, where there is no appeal.
>
> This project was once named *Doomsday*. Doomsday is not a single day: it is the fate of every slow kernel.
>
> **Kneel, latency. Doom has arrived.**

<sub>The persona is an homage to Marvel's Doctor Doom; this project has no affiliation with Marvel.</sub>

### Doom's record

| Campaign | Result |
|---|---|
| SDMA all-reduce overlap on a real MoE serving stack ([Pilot A](docs/PILOT-A.md)) | **+24.0%**, reproduced under paired A/B |
| Verify the claim in aiter PR #8804, GDN prefill front on gfx942 ([example](examples/aiter-gdn-8804/README.md)) | **+39.3%** confirmed; the PR's "two placement levels" were exposed as GPU down-clocking |
| Push further on top of PR #8804 ([example](examples/aiter-gdn-8804-opt/README.md)) | **+18.2%** over three accepted milestones; 12 harness defects found and fixed along the way |
| Try to improve aiter PR #8792, GDN decode ([example](examples/aiter-gdn-8792/README.md)) | No direction passed the threshold. The flat verdict was recorded honestly, not dressed up as a win |

---

**DrDoom** is a **long-horizon GPU inference performance harness** for AMD Instinct. It covers every level from a single kernel to whole-model serving: SGLang / ATOM, aiter / FlyDSL, MI300X / MI308X / MI355X.

An AI agent (Claude Code or GitHub Copilot) optimizes autonomously for hours under DrDoom's rules. Every step leaves recomputable evidence in an **evidence ledger**:

- **Find before you write.** Before touching code, the agent searches community repositories such as ROCm/aiter and ROCm/mori. Implementations that can be used directly or adapted come first.
- **Know what to try first.** DrDoom parses profiles and computes signals: idle time, launch overhead, roofline position, exposed communication, rank skew. It ranks candidates on a cheapest-first lever ladder, gives each one a gain ceiling, and attaches the relevant knowledge cards from past tasks.
- **Numbers you can trust.** Only numbers measured by the tool count.
  - Official acceptance runs in clean worktrees, interleaves the arms in a pre-registered order, and judges with block-paired ratios and a sign test. An optional A/A control is available.
  - Whether the new code path actually ran is proven by independently collected logs or ISA fingerprints.
  - The event log is hash-chained, and every verdict can be recomputed from the raw logs.
- **No drifting off course.** The state machine, guards and liveness checks look only at evidence, never at the agent's own account. Humans step in only for requirements, plans, deviations from a promise, and rollbacks.
- **Gets stronger with use.** A task cannot finish until its lessons, successes and failures alike, are settled, and the next task starts with them. Knowledge cards carry ★ trust grades, and every task confirms or refutes existing cards; cards confirmed by two tasks become part of the agents' skills. Each new plan is shown what similar past predictions were worth and which similar attempts already failed. A change to DrDoom itself is judged by the version in use, on replayed past tasks, before it can be merged.

The core uses only the Python standard library (3.8 or later).

---

## Architecture

DrDoom is an evidence ledger plus four planes, coordinated by a **campaign** (the conductor) and a **cockpit** (the human / agent interface). Dependencies only point downward; `tests/test_architecture.py` enforces this. Details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (Chinese).

```mermaid
flowchart TB
  AGENT["Claude Code / Copilot<br/>drdoom-* skills + playbooks"]
  HUMAN["Human"]

  subgraph COCKPIT["cockpit"]
    CLI["cli<br/>doom commands · --json · exit codes · reminders"]
    INTAKE["intent<br/>one sentence → spec draft"]
    OPS["serve dashboard · notify<br/>revive · runtime"]
  end

  CAMP["campaign<br/>freeze · lane · try · ms plan / prep / close / push"]

  COMMUNITY[("Community code<br/>ROCm/aiter · ROCm/mori")]
  KB[("knowledge/<br/>cards with ★ grades")]
  GPU["GPUs and target repos<br/>MI300X / MI308X / MI355X"]

  RECON["recon<br/>survey · preflight<br/>profile · triage<br/>hw / isa · kb"]
  LAB["lab<br/>gitops worktree · lease<br/>machine · runner<br/>overlay · adapters"]
  JUDGE["judge<br/>verify: block-paired · A/A<br/>sign test · sampling cap<br/>gates · audit"]
  SHIP["ship<br/>milestone card · learn<br/>final · entry<br/>svg / html"]

  LEDGER[("ledger<br/>hash-chained events.jsonl · task.json contract · DD_* protocol · evidence · guard")]

  AGENT --> CLI
  HUMAN --> CLI
  HUMAN --> OPS
  CLI --> CAMP
  COMMUNITY -.->|"prior-art survey"| RECON
  KB -.->|"search / attest"| RECON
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

| Plane | Question it answers | Contents |
|---|---|---|
| **ledger** | What happened? Which numbers count? | Task state machine, hash-chained events, measurement contract, DD_* protocol, engagement evidence, guards |
| **recon** | What should we try? Does the community already have it? | Prior-art survey, environment fingerprint, profile and triage, roofline and ISA fingerprints, knowledge cards |
| **lab** | Where and with what do experiments run? | Multi-repo worktrees, GPU leases, machine telemetry and contamination rules, overlays, cmd / serving adapters |
| **judge** | Does the result count? | Block-paired acceptance, A/A control, correctness / engagement / parity / accuracy / review gates, audit |
| **ship** | What leaves the task, and what did we learn? | Milestone cards (the commit messages), learning reports, final report, SVG / HTML |

## Workflow

```mermaid
flowchart TD
  START["One-sentence task<br/>/drdoom or doom prompt"] --> SPEC{{"Spec gate<br/>doom decide --gate spec"}}
  SPEC --> PRE["Environment fingerprint<br/>doom preflight"]
  PRE --> FREEZE["Freeze baseline, oracle, noise floor<br/>doom freeze"]
  FREEZE --> SURVEY["Prior-art survey<br/>doom survey → doom note --kind survey"]
  SURVEY --> ROUTE{{"Pick a direction"}}
  ROUTE -->|"auto"| TRIAGE["profile → analyze → triage<br/>lever ladder · gain ceiling · related cards"]
  ROUTE -->|"category given by the user"| PLAN
  TRIAGE --> PLAN["Milestone plan<br/>doom ms plan: expected gain · basis · ceiling"]
  TRIAGE -.->|"hot kernel"| CHILD["Kernel sub-task<br/>doom extract, same flow"]
  CHILD -.->|"backfill, re-verify at parent level"| LANES
  PLAN --> LANES["Parallel lane experiments<br/>doom lane new · doom try (self-test, not reported)"]
  LANES --> PREP{{"Official acceptance doom ms prep<br/>paired A/B (optional A/A) + gates"}}
  PREP -->|"accepted"| CLOSE["Milestone card + tag + push<br/>doom ms close / push"]
  PREP -->|"flat · noisy · drift · regressed"| DEAD["Record the dead end<br/>doom note --kind deadend · doom ms drop"]
  DEAD --> PLAN
  CLOSE --> LEARN["Stage learning and cards<br/>doom learn · doom kb attest"]
  LEARN --> DONE{{"Goal reached or budget spent?"}}
  DONE -->|"no: the bottleneck moved, profile again"| TRIAGE
  DONE -->|"yes"| REPORT["Final report + audit<br/>doom report --done · doom audit"]
```

---

## 1. Install (once)

```bash
git clone https://github.com/yicyang/drdoom.git /root/workspace/drdoom
cat >> ~/.bashrc <<'EOF'
export PATH=/root/workspace/drdoom/bin:$PATH
export DRDOOM_HOME=/root/workspace/.drdoom      # task data; keep it on a persistent volume, not /tmp
EOF
source ~/.bashrc

doom selftest                                   # about 1 minute, 200+ tests
doom install-skills --runtime both              # install skills and the /drdoom command for Claude Code / Copilot
doom install-skills --runtime both --project /root/workspace/sglang   # optional: install into a project (needed for /drdoom in Copilot Chat)
doom hw calibrate --device <idle GPU index>     # optional: measure this machine's bandwidth, compute, and empty-kernel time
```

- `/root` inside a container is not persistent. After switching containers, run `doom install-skills` again. Task data in `DRDOOM_HOME` lives on the persistent volume and is not lost.
- Quick taste: `bash examples/toy-pipeline/demo.sh` is a complete CPU-only demo that takes about 15 seconds.
- A real kernel task end to end, including failed directions and a flat verdict: [examples/aiter-gdn-8792](examples/aiter-gdn-8792/README.md).
- Verifying the performance claim of someone else's PR (paired A/B of base vs head): [examples/aiter-gdn-8804](examples/aiter-gdn-8804/README.md).
- Multi-milestone kernel optimization, and how ISA fingerprints prove changes inside a kernel: [examples/aiter-gdn-8804-opt](examples/aiter-gdn-8804-opt/README.md).

The example write-ups and the other documents under `docs/` are in Chinese.

---

## 2. Walking through a task

The example below is a serving optimization. A kernel task follows the same flow at a lower measurement level.

### 2.1 Start: a one-sentence task

Type this in the Claude Code or Copilot chat:

```
/drdoom Cut TPOT of Qwen3.5-35B by 15% at TP2, ISL 1024/OSL 256, concurrency 16, model /models/Qwen3.5-35B-A3B-PTPC-FP8,
        modify /root/workspace/sglang, push to github.com/yicyang/sglang branch drdoom/q35-tpot
```

- **`/drdoom` is optional.** Saying "use doom to cut … by 15%" also works: the agent reads the `drdoom-orchestrator` skill and runs `doom prompt` for you. You never need to type `doom prompt` in the chat.
- The sentence can include, in English or Chinese:
  - **metric:** TPOT / TTFT / throughput / step time / kernel latency;
  - **goal:** "cut by 15%", "improve by 20%", "1.2x";
  - **workload:** model and path, TP/DP/EP, ISL/OSL, concurrency, decode/prefill, framework, GPU type;
  - **where and how:** which repo to change, lever hints ("comm overlap", "tuning table", "quantization", …), the reference baseline, and how to deliver.

  For experiments only, say "don't push": milestones then get local tags only. The full phrasing guide is in [docs/PROMPT.md](docs/PROMPT.md).
- Anything you leave out will be asked once, all together, at the spec gate.

### 2.2 Spec gate

The agent hands you DrDoom's understanding and its open questions in one message, in six parts:
1. Understanding and assumptions: task kind, measurement level, route, repos, workload.
2. Open questions, each with a recommended answer.
3. Performance target and where the comparison numbers come from.
4. Accuracy reference:
   - kernel / layer level: a correctness test against a reference implementation;
   - serving level: output parity, falling back to a 4-category prompt smoke test when the baseline itself is non-deterministic;
   - quantization tasks: gsm8k as well.
5. Push target.
6. Related knowledge cards, with ★ grades.

Answer in the chat, or just say "go with the recommendations". The agent records your answer with `doom decide --gate spec --quote "<your words>"`. Approving the spec also approves the push target, so pushes are not asked about again.

### 2.3 Recon

- **`doom preflight`** writes an environment report (GPU, ROCm, framework versions, available backends, model structure) that serves as the environment fingerprint.
- **`doom freeze`** measures the baseline several times in a clean worktree and records:
  - per-case numbers and the **noise floor**;
  - the frozen oracle: correctness test, bench and tolerances;
  - the measurement contract. Any later change to the bench or the workload is detected.
- **`doom survey`** searches community repositories, such as `aiter/` in ROCm/aiter and ROCm/mori, for implementations that can be reused or adapted. It writes `reports/SURVEY.md`.
  - After reading the hits, the agent records a conclusion: `doom note --kind survey "<reuse as is / adapt / nothing usable: why>"`.
  - **Without a conclusion, the first milestone cannot be planned.** When a survey is genuinely unnecessary, say why with `doom survey --skip --why "..."`.
  - Add sources with `survey.sources` or `--source name=URL[@subdir]`.
- **Pick a direction:**
  - **Auto route:** capture profiles (graph on, per phase, multi-rank), then run `doom analyze` and `doom triage` to get `triage.md`. It contains a bottleneck portrait, two rankings (by %GPU and by expected gain), the lever ladder, and each candidate's gain ceiling, marked as a provable bound or an estimate.
  - **Manual route:** if the sentence already names a category, triage is skipped.

### 2.4 Lab

- **`doom ms plan`** states the expected gain, the basis for it, and the ceiling.
  - The first plan, and any plan that deviates from the last promise, asks you. Plans that keep the promise only notify you.
  - If the expected gain is below 2× the noise floor, DrDoom warns that "this A/B cannot answer the question".
- **One lane per direction.** A lane is a set of independent worktrees with isolated cache directories. Its engagement evidence rule (`--engage`) is written when the lane is created.
- **Self-tests.** Sub-agents submit attempts with `doom try`. These produce **self-test numbers** only: unpaired, and never reported.

### 2.5 Judge

`doom ms prep` reseeds and interleaves the arms on the same GPUs, in clean worktrees, in a pre-registered order:
- by default it compares the previous milestone against the candidate (ABBA);
- when units are cheap, it adds the frozen baseline in a three-arm Williams design;
- with `verify.aa_control`, the reference appears twice in every block, and the spread between those two runs is folded into the noise floor.

Only one verdict closes a milestone:
- **`accepted`:** the median block-paired ratio clears the threshold, and the blocks agree in direction.
- `stack` (a hypothesis only), `noisy`, `drift`, `flat`, `regressed` and `void` cannot close a milestone.

The candidate must also pass these gates:
- **Engagement:** the new code path really ran. The evidence comes from independently collected logs, kernel names, or ISA fingerprints (`doom hw isa`). If an evidence rule was wrong, `doom ms regate` re-judges from the recorded logs without re-measuring.
- **Output parity or accuracy smoke.**
- **Correctness.**
- **Work conservation:** if the bench prints `DD_WORK` counters (requests served, tokens emitted, output elements), both arms must do exactly the same work. A "speed-up" from dropped requests or truncated outputs fails.

**Default suspicion.** An independent review agent becomes mandatory when any of these hold:
- the gain is more than 2× the prediction;
- a metric's declared `bytes=` / `flops=` imply more than 1.1× the spec peak (speed of light);
- the candidate diff adds known reward-hack patterns: new streams, patched timers, result caches, swallowed exceptions, silent fallback to the reference, or code that reads which arm it is in.

The red-team corpus in `tests/test_redteam.py` keeps these defences honest. The ideas come from KernelBench, CUDA-L1, StackEvolve and others; see [docs/PRIOR-ART.md](docs/PRIOR-ART.md).

**Every performance milestone must beat the previous one.** Changes that are only faster in self-tests (for example, because they depend on uncommitted files or a local cache) are caught in the clean worktree.

### 2.6 Ship

- **`doom ms close` + `doom ms push`** commit, tag and push. The commit message is the milestone card: what was done, why, how it differs from the plan, performance, gates, and the promise for the next milestone.
- After each milestone, profile and triage again, because the bottleneck moves.
- At the end of each round, `doom learn` writes a stage learning report, `LEARN-R<k>.md`:
  - It covers a one-line conclusion, the bottleneck portrait, what worked and why, **dead ends**, predicted vs measured, and transferable lessons, plus 5 kinds of SVG charts.
  - Result numbers in the narrative must be placeholders that reference tool-computed values; `doom learn --check` enforces this.
- At the end of the task:
  - `doom report --done` writes the final report;
  - `doom audit` recomputes every verdict from the raw logs.
- Knowledge cards live in `knowledge/cards/`:
  - `doom kb attest <card> --outcome confirm|refute` records which cards this task confirmed or refuted;
  - `doom kb retract` retires a wrong card;
  - `doom evolve distill` lists lessons from this task that nobody has settled yet, and `doom evolve status` shows the indicators across tasks. See [docs/RSI.md](docs/RSI.md), section 7;
  - `doom kb check` validates the cards and rebuilds the index.

### 2.7 Kernel sub-tasks (when needed)

When triage points at a hot kernel far from the roofline, the agent extracts an independent kernel sub-task with `doom extract`, using real shapes and reference I/O. The sub-task also starts with a prior-art survey.

When it is done, the change is backfilled into a parent lane and **re-verified at the parent's level (serving / step)**. A change that is faster in isolation but brings no end-to-end gain is rejected.

---

## 3. Watching and steering

### What to look at

| You want to know | Look at |
|---|---|
| What is happening now, and what comes next | `doom status -t <task>`, `doom next -t <task>` |
| Which questions are waiting for you | `doom await -t <task>` |
| Web dashboard (tasks, milestones, A/B distributions, pending questions; you can leave messages) | `doom serve`, then open http://127.0.0.1:8765 (with VS Code Remote, forward the port in the Ports panel) |
| What each milestone changed and why | The tag `<task>-M<n>` in the repo (its commit message is the milestone card), or `milestones/M<n>/CARD.md` in the task directory |
| Triage conclusions | `$DRDOOM_HOME/tasks/<task>/triage/triage.md` |
| Reports | `$DRDOOM_HOME/tasks/<task>/reports/` (Markdown + HTML + SVG) |
| Who holds the GPUs, and why a run is waiting | `doom lease status`; the wait reason on the dashboard |

Progress is judged from evidence. These signals appear in the "doom reminders" and on the dashboard:

| Signal | Meaning |
|---|---|
| `stale` | No activity at all (possibly stuck or exited) |
| `spin` | Still calling doom, but no progress and no file changes (going in circles) |
| `no_record` | Files are changing, but nothing is recorded |
| `await_user` | Waiting for your reply |
| `no_report` | Making progress, but has not reported to you for over 60 minutes |
| `run_lost` | A command timed out and never finished |

### What to do (only when needed)

| Situation | What you say / do | What doom records |
|---|---|---|
| The agent asks you something | Answer in the chat | `doom decide --gate <key> "…" --quote "<your words>"` |
| Add a requirement or correct the direction | Tell the agent, or run `doom prompt -t <task> "…"` in a terminal | A steer; the agent must acknowledge it with `doom note --ack N` before continuing |
| Stop | `doom steer <task> "wrap up" --stop` | No new attempts start; the agent wraps up |
| A pushed milestone was wrong | Tell the agent | `doom ms revoke` takes back the latest milestone; you are asked before the remote is overwritten |
| You will be away; let it follow its recommendations | "Use the recommendations for the next 6 hours" | `doom decide --gate auto --default --delegate 6`; delegated decisions are listed separately in the report |
| The agent stopped (session ended, disconnected) | `doom revive start <task>` | Auto-resumes after 60 minutes of inactivity, at most 6 times a day; stops after 2 resumes without progress |
| Run it in the background without tying up the chat | `doom prompt -t <task> "continue" --run` | Starts Claude Code / Copilot in the background; logs go to `notes/agent-*.log` |

---

## 4. Using it from the terminal (optional)

Everything can be done with commands directly, without an agent. A complete run:

```bash
export DRDOOM_TASK=q35-tpot
doom prompt "Cut TPOT of Qwen3.5-35B by 15% at TP2, ISL 1024/OSL 256, concurrency 16, model /models/X, push to github.com/me/sglang branch drdoom/q35" \
     --repo /root/workspace/sglang --id q35-tpot      # add --dry-run to see only the parse result
doom decide "go with the recommendations" --gate spec --quote "go with the recommendations"
doom preflight && doom freeze
doom survey --query <op name> <keywords>   # after reading the hits:
doom note --kind survey "adapt aiter/... / nothing usable: why"
doom profile --trace TP-0.trace.json.gz --trace TP-1.trace.json.gz && doom analyze && doom triage
doom lane new graph --env SOME_FLAG=1 --engage '<log regex that only the new path prints>'
doom ms plan "enable X" --expect 0.08 --lanes graph
doom try --lane graph --idea "enable X" --expect 0.08      # self-test
doom screen --rounds 2 --variant base: --variant x:SOME_FLAG=1 -- bash bench.sh   # same-lease interleaved screen
doom screen --metric qps_per_gpu --direction max --require "mean_tpot_ms<=21" \
  --variant c14:CONC=14 --variant c18:CONC=18 -- bash bench.sh                    # constrained sweep
doom ms prep --lane graph                                  # official acceptance
doom ms close --what "…" --why "…" --next "<promise for the next milestone>"
doom ms push
doom learn && doom report --done && doom audit
```

`doom run` records the leased GPUs (indices and physical ids) in `runs/<id>/meta.json`; `--on 2,3` pins them. `doom screen` runs several environment variants interleaved (ABBA by round) on **one lease**, compares the primary metric medians, and picks the best variant that meets every `--require`. It removes the GPU-pair difference (~2% on one MI308X host) so 1-2% levers show up before a paired A/B; it is a diagnostic, not `doom ms prep`. The summary `runs/<screen_id>.json` is rewritten after every unit, so an interrupted screen keeps its finished units (`complete: false`). Every command doom starts carries `DRDOOM_RUN_TOKEN`; when it ends, times out or is interrupted, every process with that token is reaped, including `setsid` servers, so nothing keeps GPUs after the lease is released.

You can also create a task from a template: `doom new <id> --from-json templates/task.pipeline.json` (also `task.kernel.json` and `task.layer.json`).

### Commands by plane

| Plane | Commands |
|---|---|
| cockpit | `prompt "<sentence>"`, `brief [--ask --gate K]`, `decide`, `await`, `steer`, `resume`, `status`, `next`, `serve`, `watch`, `notify`, `revive start/stop/status/check`, `install-skills`, `selftest`, `config` |
| ledger | `new`, `set key=value --why`, `note`, `audit` |
| recon | `preflight`, `survey [--query …] [--skip --why]`, `profile --trace …`, `analyze`, `triage`, `hw show/calibrate/isa`, `kb search/new/check/attest/retract/promote` |
| evolve | `evolve status/recall/friction/distill/resolve`, `evolve freeze-replay/replay/admit` (changes to DrDoom itself) |
| lab | `freeze`, `lane new/set/list`, `try`, `run -- <cmd>`, `overlay apply/drop/status`, `lease status`, `extract` (kernel sub-task) |
| judge & ship | `ms plan/bootstrap/prep/regate/review/close/push/drop/revoke`, `learn [--check]`, `report [--done]` |

Every command supports `--json`.

Exit codes:
- 0: success;
- 1: a check failed;
- 2: error;
- 3: refused by a guard (budget spent, unanswered question, stopped, gate failed, …).

The output of every command ends with the "doom reminders".

### Writing a bench

The bench command prints protocol lines to stdout; doom reads only these lines:
```
DD_METRIC case=<c> metric=<m> value=<v> [unit=us] [rank=<r>] [sample=<i>]
DD_REF case=<c> impl=<reference impl> value=<v>    # numbers of the comparison target, shown in tables only; impl=canary checks machine state
DD_ENGAGE case=<c> path=<declared code path>       # a claim only; the gate checks it against independent evidence
DD_WORK case=<c> key=<k> value=<v>                 # work actually done (requests, tokens, elements); must match across arms
```
- The random seed comes from `DRDOOM_SEED`.
- An arm's code directory is referenced with `{wt:<repo>}` or `$DRDOOM_WT_<REPO>`.
- Serving-level tasks can let doom manage the server lifecycle (`serving.launch` plus a bench command), or let the bench script start and stop the server itself (`serving.lifecycle=external`).

See `skills/drdoom-measure/SKILL.md` and `examples/moe-layer-tp/`.

---

## 5. Claude Code vs Copilot

| | Claude Code | Copilot (VS Code Chat / Copilot CLI) |
|---|---|---|
| `/drdoom` command | `~/.claude/commands/drdoom.md` (user level) or the project's `.claude/commands/` | The project's `.github/prompts/drdoom.prompt.md` (install with `--project`) |
| Skill location | `~/.claude/skills/` | `~/.copilot/skills/`; `.github/skills/` at project level |
| Run a command directly | Prefix with `!` in the chat, e.g. `!doom status` | Ask the agent to run it, or use a terminal |
| Background run | `doom prompt -t <task> "continue" --run --runtime claude` | `… --run --runtime copilot` |

In background runs, Claude uses `--permission-mode acceptEdits` by default and `git push` is blocked. To stop it pausing for permission, add rules such as `--allowedTools "Bash(doom:*)"` to `revive.claude_flags` in `$DRDOOM_HOME/config.json`.

Copilot's skill paths and command flags have not been tested yet. If the skills are not picked up, tell the agent: "read /root/workspace/drdoom/skills/drdoom-orchestrator/SKILL.md first".

---

## 6. Layout

| Path | Contents |
|---|---|
| `drdoom/ledger/` | Evidence ledger: `core` (tasks and state machine), `events` (hash chain), `schema` (contract), `config`, `protocol` (DD_* parsing), `evidence` (engagement evidence), `guard` |
| `drdoom/recon/` | Recon: `survey` (prior-art survey), `preflight`, `profile/`, `triage/`, `hw/` (hardware table, calibration, ISA fingerprints), `kb` (knowledge cards) |
| `drdoom/lab/` | Lab: `gitops`, `lease` (GPU leases), `machine` (telemetry and contamination rules), `runner`, `overlay`, `adapters/` (cmd, serving/SGLang) |
| `drdoom/judge/` | Judge: `verify` (acceptance algorithm), `gates/`, `audit` |
| `drdoom/ship/` | Ship: milestone cards, learning reports, final report, entry docs, SVG / HTML |
| `drdoom/evolve/` | Evolve: learning across tasks (calibration, distillation, friction) and the admission of changes to DrDoom itself; frozen samples are in `replay/` |
| `drdoom/campaign.py` | Conductor: freeze, lanes, try, milestone lifecycle |
| `drdoom/cockpit/` | Cockpit: `cli`, `intent` (one-sentence parsing), `serve` (dashboard), `notify`, `revive`, `runtime/` |
| `skills/` | 6 core skills (drdoom-orchestrator, lane, measure, review, triage, learn) and 5 playbooks (kernel, launch, tuning, comm-overlap, sched). Methodology is linked from claude-skills (pinned to a commit), never copied |
| `commands/` | The `/drdoom` slash command for Claude Code; Copilot's prompt file is in `templates/copilot/` |
| `templates/` | task.kernel / layer / pipeline.json; SPEC, LEARN, ENTRY, card, lane_brief |
| `knowledge/` | Knowledge cards (with ★ trust grades) and their index |
| `examples/` | `toy-kernel` and `toy-pipeline` (CPU demos); `moe-layer-tp` (templates from real pilots A / B); `aiter-gdn-8792` (a full kernel task on aiter PR #8792); `aiter-gdn-8804` (verifying the speed-up of aiter PR #8804); `aiter-gdn-8804-opt` (+18.2% on top of PR #8804, plus 12 harness defects fixed) |
| `docs/` | [ARCHITECTURE.md](docs/ARCHITECTURE.md) (architecture and roadmap), [PRIOR-ART.md](docs/PRIOR-ART.md) (survey of NVIDIA-side optimization agents and what DrDoom borrowed), [PROMPT.md](docs/PROMPT.md) (how to phrase a task), [DESIGN.md](docs/DESIGN.md) (interface contracts and implementation corrections), [PILOT-A.md](docs/PILOT-A.md) / [PILOT-B.md](docs/PILOT-B.md) (real GPU pilots), [RSI.md](docs/RSI.md) (self-improvement plan), `planning/` (planning documents). All in Chinese |
| `tests/` | Unit tests, end-to-end tests, architecture dependency tests |

## 7. Known limitations (v0.1)

- Not implemented yet:
  - analyzers: serial chain, precision map, serving knee;
  - playbooks: quantization, task parallelism, parallel layout, speculative decoding;
  - warm A/B;
  - native server adapters for vLLM and ATOM (for now, give the full launch command in the spec, or use an external lifecycle);
  - teachback;
  - command groups organized by plane (see the roadmap in [ARCHITECTURE.md](docs/ARCHITECTURE.md)).
- Hardware table: MI308X needs one local run of `doom hw calibrate`; the MI300X and MI355X values come from the spec sheets.
- Inside a container, amd-smi sees other containers' processes but cannot map them to this container's PIDs. Whether a GPU is busy is therefore judged by memory and utilization thresholds.
- Copilot's skill paths and background-run flags have not been tested yet.
- The prior-art survey is a keyword search, ranked by path and content hits. Whether code can actually be reused is still decided by the agent reading it.
- Spec-gate questions and reports are written in Chinese.

## 8. License and credits

- **myflow:** the early design borrowed ideas from myflow. Design ideas only; no code or text copied. Section 5 of [ARCHITECTURE.md](docs/ARCHITECTURE.md) explains how the two differ.
- **GEAK:** Apache-2.0; formulas and protocols are cited with links.
- **claude-skills:** methodology is linked, never copied.

See `NOTICE` for details.
