# {{title}}：任务规格（spec gate）

> 由编排者在 spec 阶段填写，经用户确认（`doom decide --gate spec --quote "<原话>"`）后才能 freeze。
> 确认后改动这里的测量契约项需要 `doom set … --why` 并重新 freeze。

## 1. 目标

- 一句话目标：
- 目标收益（相对冻结基线，方向已统一为“越大越好”）：`metric.target = `
- 为什么值得做（profile / 用户诉求 / 上限估计）：

## 2. 测量契约（freeze 后不可改）

| 项目 | 取值 |
|---|---|
| 层级 `metric.level` | kernel / layer / step / serving |
| 主指标 `metric.name` / 方向 | |
| 聚合 `metric.aggregate` / 权重 | |
| workload（case、shape、并发档、请求文件） | |
| bench 命令 / serving launch | |
| 正确性命令 / parity / accuracy 要求 | |
| GPU 数与环境变量 | |

## 3. 仓库与范围

| 仓库 | 角色（target / dep） | base | 允许改动 | 保护（不得改动） |
|---|---|---|---|---|
| | | | | |

## 4. 获准变化因素与约束

- 允许改变：
- 不允许改变（数值、精度、接口、依赖版本）：
- 机器约束（共享 GPU、最大占用、可用时段）：

## 5. 完成标准与退出条件

- 完成：
- 提前退出（预算 / 无进展 / 证明不可行）：
- 每个里程碑必须通过的 gate（按层级矩阵，见 `doom status`）：

## 6. 已知背景与参考

- 用户以往的相关工作 / 经验卡（`doom kb search …`）：
- 相关 PR / 上游讨论：

## 7. 待用户确认的问题

- [ ] 
