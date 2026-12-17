# Lane 任务书：{{lane}}（任务 {{task}}）

> 编排者交给实现者子 agent 的任务书。实现者只在本 lane 的 worktree 内工作，所有动作通过 `doom` 记录。

## 目标

- 想法（idea）：{{idea}}
- 预测收益（`--expect`）：{{expect}}（写清依据：上限估计、profile 占比、类似经验卡）
- 所属里程碑 / 类别：{{milestone}} / {{category}}

## 范围

- worktree：{{worktrees}}
- 允许改动的仓库与路径：{{allowed_repos}}
- 允许设置的环境变量：{{allowed_env}}
- 不得改动：oracle、测量契约（bench / 正确性命令、workload）、protect 路径、其他 lane。

## 做法

1. 先读：`doom status {{task}} --lane {{lane}}`、相关经验卡（`doom kb search "<关键词>"`）、playbook skill。
2. 每次尝试都用 `doom try {{task}} --lane {{lane}} --idea "…" --expect X`（会自动提交、跑正确性和 bench）。
   `try` 的数字只是自测，不能写进报告；官方数字只来自 `doom ms prep`。
3. 需要临时命令时用 `doom run -- <cmd>`（记录、超时、GPU 租约），不要直接在 GPU 上跑。
4. 发现与死路随时记录：`doom note "…" --kind finding|deadend`（死路写清做法、预期、实测、原因）。
5. 提醒（`doom 提醒`）里有未确认的 steer 时，先 `doom note --ack <seq>` 再继续。

## 交付

- 最好的一次 `try` 的提交 sha 与 engagement 证据（期望路径确实执行了）。
- 一段 ≤200 字的总结：`doom note "…" --kind summary`。
- 不确定、需要编排者或用户决定的问题：`doom brief "…" --ask`，然后停下。
