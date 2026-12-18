# 试点 A 模板：Qwen3.5-35B TP2 SDMA AR overlap 复现

对应 prompt v2 §10「试点 A」。目的是用一个**已知答案**校验 doom 的测量链，而不是做新的优化。

## 要填的字段
| 字段 | 说明 |
|---|---|
| `repos[0].path` | 原型 `sglang_sdma`（提交 `e7095ae815`），作为 dep 固定；被改动即判 dirty_run |
| `env.PILOT_ROOT` / `PILOT_MODEL` / `PILOT_DATASET` | 原始脚本目录、模型路径、ShareGPT 数据集路径 |
| `gpu.count=2` | doom 按空闲情况选两张卡，通过 `HIP_VISIBLE_DEVICES` → `BENCH_GPUS` 传给启动脚本；需要固定卡时设 `gpu.ids` |
| `serving.lifecycle=external` | bench 脚本自己启停 server：一次调用就是一个生命周期 |
| `gates.engage.log_patterns` | 候选臂必须出现 `[pilot] SDMA_PIPELINED`（来自 server 日志 `first pipelined`），参考臂不能出现 |
| `commands.parity` | `parity_greedy.sh`：SDMA 开 / 关各起一次 server，各跑两次 greedy probe；参考臂自身不确定时退出码 2（unvalidated） |

## 流程（人工路线）
```bash
export DRDOOM_TASK=pilot-a
doom new pilot-a --from-json examples/moe-layer-tp/task.json
doom brief "<一次问齐>" --ask --gate spec   # 人答复后 doom decide --gate spec --quote ...
doom preflight && doom freeze               # 4 个基线生命周期 → 噪声底
for c in 2 4 8; do doom lane new sdma$c --env SGLANG_QWEN35_SDMA_AR=1 --env SGLANG_QWEN35_SDMA_AR_CHUNKS=$c; done
doom ms plan "SDMA AR overlap chunks=4" --expect 0.2 --lanes sdma4 --category comm-overlap
doom ms prep --lane sdma4                   # 8 个生命周期（AB BA AB BA），约 2 小时
```

## 预先登记的完成标准（不能事后改）
1. 测量链：freeze 的 A/A 噪声 ≤ 3%（半极差）；chunks=4 对关闭不是 void / noisy；两次完整判定结论一致。
2. 复现：`r ≥ 1.10` 记为“已复现”（历史 +21% 的一半）；`1+thr ≤ r < 1.10` 记为“部分复现”，要写一张解释卡；`r < 1+thr` 记为“未复现”，先诊断再进入 MVP-2。
3. 排序：只有历史差值（4 对 2 约 5%、4 对 8 约 12%）> 2 × 噪声底时，才检验对应的一对；否则结论写“无法区分”。
4. engagement 和 parity 通过。
5. 写第一张经验卡（`knowledge/cards/sdma-ar-overlap-chunked-prefill.md` 已有初版）和一份简版报告。

**退出条件**：原型在当前环境（ROCm 7.14 / mori）跑不起来、修复超过 1 天时，换备选试点（同目录下的 GDN aiter 后端切换，env 杠杆），并先问人。
