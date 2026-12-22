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
  <img alt="Agents" src="https://img.shields.io/badge/agents-Claude_Code%20%7C%20Copilot-0b0f0c?style=for-the-badge&labelColor=101a12&color=1f6f3f">
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a>
</p>

> **"The monarch of Latveria does not ask a profiler for permission. Doom asks only for evidence."**
>
> Lesser minds run a bench once and proclaim "30% faster!" Doom makes the reference duel itself, passes sentence with a sign test, and recomputes the verdict from the raw logs.
> Reed Richards would write a kernel from scratch. Doom surveys aiter and mori first; if the wheel exists, Doom conquers it.
> When Doom fails, the dead end is carved into the ledger so that no one walks it again.
>
> **Kneel, latency. Doom has arrived.**

<sub>The persona is an homage to Marvel's Doctor Doom; this project has no affiliation with Marvel.</sub>

**DrDoom** (command: `doom`) lets an AI agent optimize GPU inference on AMD Instinct for hours, from a single kernel to whole-model serving, without fooling itself. The agent writes the code; DrDoom measures, judges and remembers.

> [!WARNING]
> **Experimental project.** A personal research prototype, not an official AMD product, not for production.
> - Commands and data formats can change without notice.
> - Tried on a few tasks, on MI308X only. Measure again before relying on any number here.
> - There is not yet enough data to show that self-improvement makes it better over time.
> - Agents change code and run commands. Use an isolated environment and review every change before merging.

## How a task runs

```mermaid
flowchart TD
  A["One sentence<br/>/drdoom cut TPOT by 15% ..."] --> B{{"You confirm the spec once"}}
  B --> C["Freeze<br/>baseline · bench · noise floor"]
  C --> D["Survey<br/>does aiter / mori already have it?"]
  D --> E["Triage<br/>profile → bottleneck → cheapest lever first"]
  E --> F["Plan<br/>predicted gain + similar past failures"]
  F --> G["Lanes<br/>agents try ideas in separate worktrees"]
  G --> H{{"Official paired A/B<br/>+ gates"}}
  H -->|"accepted"| I["Milestone<br/>tag · card · push"]
  H -->|"anything else"| J["Dead end<br/>reason recorded"]
  J --> F
  I --> K{"Goal met or<br/>budget spent?"}
  K -->|"no: the bottleneck moved"| E
  K -->|"yes"| L["Settle lessons<br/>report · audit"]
```

You are asked about the spec, the first plan, broken promises and rollbacks. Everything else runs on its own.

## Why the numbers can be trusted

```mermaid
flowchart LR
  P["Reference<br/>last milestone"] --> R["Interleaved runs<br/>same GPUs · clean worktrees<br/>pre-registered order"]
  C["Candidate"] --> R
  R --> V["Verdict<br/>block-paired ratio · sign test<br/>must beat the noise floor"]
  V --> G["Gates"]
  G --> G1["the new code really ran"]
  G --> G2["output still correct"]
  G --> G3["same amount of work done"]
  G --> G4["too good to be true?<br/>independent review"]
  G1 & G2 & G3 & G4 --> OK["accepted"]
  OK --> AU["Hash-chained ledger<br/>doom audit recomputes it<br/>from the raw logs"]
```

Only numbers measured by `doom` count. The agent's own timings (`doom try`) are never reported as results.

## How it learns

```mermaid
flowchart LR
  T["Task N<br/>wins · dead ends · mispredictions"] --> S{{"Settle every lesson<br/>before the task can finish"}}
  S -->|"worth keeping"| K["Knowledge card ★"]
  S -->|"not worth it / wrong"| X["Rejected, with a reason"]
  K -->|"confirmed by 2 tasks"| SK["Written into<br/>the agents' skills"]
  K -->|"refuted"| W["Withdrawn"]
  K --> N["Task N+1 starts with<br/>cards · similar failures ·<br/>past prediction errors"]
  SK --> N
  N --> T
  T -.->|"recurring friction"| Q["Change to DrDoom itself"]
  Q --> AD{{"doom evolve admit<br/>the current version replays past<br/>verdicts on the new one"}}
  AD -->|"judging rules touched"| H["Needs your approval"]
  AD -->|"same verdicts, tests pass"| M["Ready to merge"]
```

Nothing is merged automatically. Details: [docs/RSI.md](docs/RSI.md) (Chinese).

## Quick start

```bash
git clone https://github.com/yicyang/drdoom.git && cd drdoom
export PATH=$PWD/bin:$PATH
export DRDOOM_HOME=/persistent/path/.drdoom     # task data; not /tmp
doom install-skills                             # add --project <repo> for /drdoom in Copilot Chat
bash examples/toy-pipeline/demo.sh              # the whole flow on CPU, about 15 seconds
```

Then, in Claude Code or Copilot:

```
/drdoom Cut TPOT of Qwen3.5-35B by 15% at TP2, ISL 1024/OSL 256, concurrency 16,
        model /models/Qwen3.5-35B, modify /root/workspace/sglang, push to github.com/me/sglang branch drdoom/q35
```

Anything you leave out is asked once. How to phrase a task: [docs/PROMPT.md](docs/PROMPT.md) (Chinese).

| You want to | Do |
|---|---|
| See progress and what comes next | `doom status`, `doom next` |
| Answer a question | reply in the chat; the agent records your words |
| Change direction | tell the agent, or `doom prompt -t <task> "..."` |
| Stop | `doom steer <task> "wrap up" --stop` |
| Continue in a new session | `doom status --handoff` prints everything a fresh agent needs |
| Read the results | `$DRDOOM_HOME/tasks/<task>/reports/` |

`doom --help` lists every command. Exit codes: 0 ok, 1 check failed, 2 error, 3 refused by a guard.

## Architecture

```mermaid
flowchart TB
  U["You + agent"] --> CK["cockpit<br/>commands · one-sentence intake"]
  CK --> CA["campaign<br/>walks a task through the planes"]
  CA --> RE["recon<br/>what to try"]
  CA --> LA["lab<br/>where it runs"]
  CA --> JU["judge<br/>does it count"]
  CA --> SH["ship<br/>cards · reports"]
  CK --> EV["evolve<br/>learning across tasks"]
  RE & LA & JU & SH & EV --> LE[("ledger<br/>hash-chained evidence")]
```

Dependencies only point downward, and a test enforces it. Module contracts: [docs/DESIGN.md](docs/DESIGN.md) (Chinese).

## Record

| Campaign | Result |
|---|---|
| SDMA all-reduce overlap in a MoE serving stack ([Pilot A](docs/PILOT-A.md)) | **+24.0%** |
| Checking the claim of aiter PR #8804 ([example](examples/aiter-gdn-8804/README.md)) | **+39.3%** confirmed; two "placement levels" were really GPU down-clocking |
| Going further on top of PR #8804 ([example](examples/aiter-gdn-8804-opt/README.md)) | **+18.2%** in three milestones |
| Improving aiter PR #8792 ([example](examples/aiter-gdn-8792/README.md)) | nothing passed, and it is recorded that way |

## Limits

- Server start-up is built in for SGLang only; for vLLM or ATOM, give the full launch command.
- MI300X and MI355X peaks come from spec sheets; MI308X needs `doom hw calibrate` once.
- Copilot's skill paths have not been tested yet.
- Questions, reports and most documents are in Chinese.

Credits: see [NOTICE](NOTICE) and [docs/PRIOR-ART.md](docs/PRIOR-ART.md).
