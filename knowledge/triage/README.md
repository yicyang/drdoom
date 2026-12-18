# knowledge/triage：分诊规则的经验依据

这里放 `doom triage` 规则（`drdoom/recon/triage/rules.py`）背后的经验依据：每条“信号 → 优化类别”的映射为什么成立、
在哪些条件下成立、被哪些任务验证过。规则代码只引用这里的条目 id，不在代码里写长篇理由。

## 约定

- 一条依据一个文件：`<signal>-to-<category>.md`，例如 `exposed-comm-to-comm-overlap.md`。
- frontmatter 与经验卡相同（`name`、`kind: measurement`、`summary`、`applies`、`confidence`、`confirms`、
  `last_seen`、`evidence`、`source`），`doom kb check` 的规则同样适用：正文 ≤40 行、只用相对数字（%、×）。
- 正文写：信号的定义（来自 `signals.json` 的哪个字段、是否与其他信号互斥）、触发阈值及其来源、
  对应的 playbook、已知反例（规则会误判的情况）。
- 阈值改动必须同时更新这里的依据和 `evidence`（任务 id + 里程碑 / 事件 seq），否则复核 agent 会退回。

## 与经验卡的区别

经验卡（`knowledge/cards/`）回答“这个做法在什么条件下有效”；这里回答“看到这个信号时，为什么先试这类做法”。
一条经验卡被 ≥2 个任务确认后（`confirms ≥ 2`），可以提炼成这里的规则依据。
