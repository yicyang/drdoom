---
name: playbook-tuning
description: Doomsday playbook for tuned-config tables and silent fallbacks (aiter tuned CSVs, MoE config JSONs, hipBLASLt/CK selection, ATOM plugin) — find missing rows and wrong backends with dispatch audit, deploy tables through lane-private env overrides, and prove value-level engagement from the live process. Use when doom triage reports a hot op on a non-preferred backend or a tuned-table miss (rule R2), or when a plugin/backend claims to be active but the speedup does not show.
---

# Playbook：调优表与静默回退

## 适用信号
- 规则 R2：dispatch audit 显示热点算子没走推荐后端，或调优表 `miss`。
- 插件（ATOM）或后端（aiter）声称已启用，但 profile 里看不到对应的 kernel。

## 做法
1. 用 dispatch audit 找缺失的行和静默回退；`AITER_LOG_TUNED_CONFIG=1`、`AITER_LOG_MORE=1` 可以帮助取证。
2. 生成调优行：按运行时真实的查找 key 调（注意 padding 后的 shape、graph 捕获的 bs）。
3. **部署**：优先用 `AITER_CONFIG_*` 这类环境变量，把表指向 lane 私有的文件：
   `doom overlay apply tuned --type file-deploy --file new.csv:@AITER_CONFIG_GEMM_BF16 --lane <lane>`
   不要原地改 site-packages。必须原地改时用 `--in-place`，doom 会加全局锁、写恢复日志、原子替换。
4. aiter 在 **import 时**读表：改表后必须换新进程测，不允许热加载。

## 必须通过的 gate
- **值级 engagement**（`gates.engage.level=value`）：从运行中的进程读出实际选中的配置（tile、kernel 名、后端），与期望值逐项比对。GEAK 实测过：调优行都正确，但 wrapper 忽略了选择，结果比什么都不做慢 85.7%，而其他 gate 全都通过了。
- 新进程、清空派生缓存。
- 表与 toolchain 绑定：ROCm 或 aiter 版本变了，表要重新验证（属于不变量契约）。

## 常见的假提速
- 派生缓存没清，新行被忽略；测出来“没变化”或者测到旧的结果。
- shape 被 padding 后查找 key 对不上。
- 运行时分支改写了 tile 参数（表面“已生效”，实际是另一组参数）。

## 方法论（只链接，不复制）
- [silent-fallback-hunt](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/silent-fallback-hunt/SKILL.md)
- [autotune-artifact-hygiene](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/autotune-artifact-hygiene/SKILL.md)
- [multi-backend-tuning-campaign](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/perf-engineering/skills/multi-backend-tuning-campaign/SKILL.md)
- [atom-sglang-plugin](https://github.com/yicyang/claude-skills/blob/fa4daa4b9c36bef23b0aae2f49250835194c70a9/plugins/rocm-inference-runbooks/skills/atom-sglang-plugin/SKILL.md)
