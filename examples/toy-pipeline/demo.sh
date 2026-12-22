#!/usr/bin/env bash
# DrDoom two-level demo on CPU (~1 minute, no GPU needed).
#   triage -> config lever (graph) -> comm-overlap lane -> kernel sub-task -> backfill -> re-verify
#   -> negative example (isolated kernel speedup, no end-to-end gain) -> learning report
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
WORK="${DEMO_WORK:-$HERE/.demo}"
rm -rf "$WORK"; mkdir -p "$WORK"
export DRDOOM_HOME="$WORK/home" DRDOOM_NO_TELEMETRY=1
DOOM="$ROOT/bin/doom"
REPO="$WORK/toypipe"
step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

step "0. toy pipeline repo + task (kind=pipeline, level=step, auto route)"
python3 "$HERE/make_repo.py" "$REPO" >/dev/null
cat > "$WORK/task.json" <<EOF
{"repos": [{"path": "$REPO", "role": "target",
            "scope": {"allow": ["kernel.py", "kernel_b.py", "model.py"],
                      "protect": ["tests/ref.py", "tests/test_kernel.py", "bench.py", "parity.py"]}}],
 "commands": {"bench": "python3 bench.py", "correctness": "python3 tests/test_kernel.py",
              "parity": "python3 parity.py"},
 "metric": {"name": "step_us", "direction": "min", "level": "step", "target": 1.6},
 "gates": {"spec": "ask", "plan": "notify"},
 "git": {"push": "auto"}}
EOF
$DOOM new pipe --from-json "$WORK/task.json" --kind pipeline --level step --goal "decode step 提速 60%"
export DRDOOM_TASK=pipe
$DOOM brief "需求确认：toy decode step，目标 1.6x，精度=parity 逐位一致" --ask --gate spec >/dev/null
$DOOM decide "按推荐" --gate spec --quote "按推荐" >/dev/null
$DOOM preflight >/dev/null || true
$DOOM freeze
$DOOM survey --skip --why "toy repo, no community counterpart" >/dev/null

step "1. profile -> analyze -> triage"
(cd "$REPO" && python3 profile.py "$WORK/trace0.json" >/dev/null)
$DOOM profile --trace "$WORK/trace0.json" --copy >/dev/null
$DOOM analyze >/dev/null
$DOOM triage | sed -n '1,40p'

step "2. M1: config lever (graph mode env) on its own lane"
$DOOM lane new graph --env PIPE_GRAPH=1 --engage 'graph=on' >/dev/null
$DOOM ms plan "开启 graph 模式" --expect 0.2 --lanes graph --category launch --basis "R1 launch-bound" >/dev/null
$DOOM ms prep --lane graph | tail -4
$DOOM ms close --what "PIPE_GRAPH=1" --why "80 个小 kernel 的 launch 开销" --next "M2: 通信 overlap" >/dev/null

step "3. M2: comm-overlap lane (code change: chunked all-reduce overlapped with gemm)"
$DOOM lane new overlap --engage 'overlap=chunk' >/dev/null
sed -i 's/^OVERLAP = "none"/OVERLAP = "chunk"/' "$DRDOOM_HOME/tasks/pipe/wt/overlap/toypipe/model.py"
$DOOM try --lane overlap --idea "chunked AR overlap" --expect 0.3 | tail -1
$DOOM ms plan "M2: 通信 overlap" --expect 0.35 --lanes overlap --category comm-overlap >/dev/null
$DOOM ms prep --lane overlap | tail -4
$DOOM ms close --what "AR 分块与 gemm 重叠" --why "AR 暴露约 28%" --next "M3: rmsnorm kernel 子任务" >/dev/null

step "4. kernel sub-task: extract rmsnorm, optimize it in the child task"
$DOOM new pipe-rms --parent pipe --kind kernel --metric latency_us --bench "python3 kbench.py rmsnorm" \
      --correctness "python3 tests/test_kernel.py" --gpus 0 >/dev/null
export DRDOOM_TASK=pipe-rms
$DOOM freeze >/dev/null
$DOOM survey --skip --why "toy kernel" >/dev/null
$DOOM lane new fast --engage 'impl=fast' >/dev/null
sed -i 's/^DEFAULT_IMPL = "naive"/DEFAULT_IMPL = "fast"/' "$DRDOOM_HOME/tasks/pipe-rms/wt/fast/toypipe/kernel.py"
$DOOM try --lane fast --idea "single-pass rmsnorm" --expect 1.0 | tail -1
$DOOM ms plan "rmsnorm 单遍实现" --expect 1.2 --lanes fast >/dev/null
$DOOM ms prep --lane fast | tail -3
$DOOM ms close --what "单遍平方和 + 乘倒数" --why "朴素实现每元素 5 次操作" --terminal >/dev/null

step "5. backfill the child patch into a parent lane and re-verify at the parent level (step)"
export DRDOOM_TASK=pipe
$DOOM lane new rms --engage 'rms=fast' >/dev/null
git -C "$DRDOOM_HOME/tasks/pipe/wt/rms/toypipe" cherry-pick pipe-rms-M1 >/dev/null
$DOOM ms plan "M3: 回填 rmsnorm 子任务" --expect 0.2 --lanes rms --category kernel >/dev/null
$DOOM ms prep --lane rms | tail -4
$DOOM ms close --what "回填 pipe-rms M1" --why "rmsnorm 占 step 约 37%" --next "M4: kernel_b 子任务" >/dev/null

step "6. negative example: kernel_b is 2x faster in isolation, but it is hidden behind the all-reduce"
$DOOM new pipe-kb --parent pipe --kind kernel --metric latency_us --bench "python3 kbench.py kb" \
      --correctness "python3 tests/test_kernel.py" --gpus 0 >/dev/null
export DRDOOM_TASK=pipe-kb
$DOOM freeze >/dev/null
$DOOM survey --skip --why "toy kernel" >/dev/null
$DOOM lane new fast --engage 'impl=fast' >/dev/null
sed -i 's/^DEFAULT_IMPL = "naive"/DEFAULT_IMPL = "fast"/' "$DRDOOM_HOME/tasks/pipe-kb/wt/fast/toypipe/kernel_b.py"
$DOOM try --lane fast --idea "kernel_b fast path" --expect 0.8 | tail -1
$DOOM ms plan "kernel_b 提速" --expect 0.8 --lanes fast >/dev/null
$DOOM ms prep --lane fast | tail -2
$DOOM ms close --what "kernel_b fast" --why "isolated 2x" --terminal >/dev/null
export DRDOOM_TASK=pipe
$DOOM lane new kb --engage 'kb=fast' >/dev/null
git -C "$DRDOOM_HOME/tasks/pipe/wt/kb/toypipe" cherry-pick pipe-kb-M1 >/dev/null
$DOOM ms plan "M4: 回填 kernel_b" --expect 0.05 --lanes kb --category kernel --force >/dev/null || true
if $DOOM ms prep --lane kb | tail -3; then echo "UNEXPECTED: accepted"; exit 1; fi
$DOOM note "kernel_b 单独测快 2x，但它和 AR 并行、不在关键路径上，端到端 flat" --kind deadend >/dev/null
$DOOM ms drop >/dev/null

step "7. learning report + final report + audit"
mkdir -p "$DRDOOM_HOME/tasks/pipe/notes"
cat > "$DRDOOM_HOME/tasks/pipe/notes/learn-R1.md" <<'EOF'
## 1. 一句话结论
三个里程碑叠加后 decode step 达到目标，累计 {{R1:step:decode:step_us:r_cum}}。

## 2. 问题画像：优化前时间花在哪里
优化前 step 由三部分组成：大量小 kernel 的 launch 间隙、暴露的 all-reduce、以及朴素 rmsnorm。

## 3. 做了什么、为什么有效
graph 模式去掉 launch 间隙（M1 {{M1:step:decode:step_us:r_inc}}）；AR 分块后藏到 gemm 后面（M2 {{M2:step:decode:step_us:r_inc}}）；rmsnorm 子任务回填（M3 {{M3:step:decode:step_us:r_inc}}）。

## 4. 试过但没用的（死路）
kernel_b 单独测更快，但它和 AR 并行、不在关键路径上，端到端没有收益。

## 5. 预测 vs 实测
M1 的预测接近实测；M2 实测略高于预测，因为分块后连带隐藏了 kernel_b。

## 6. 可迁移的结论
先看关键路径再选 kernel：不在关键路径上的 kernel 单独提速没有意义。

## 7. 延伸阅读
见 playbook-comm-overlap 与 playbook-kernel。
EOF
$DOOM learn --round 1 --check
$DOOM learn --round 1
$DOOM evolve distill | head -8
$DOOM report --done --defer-lessons "toy demo: nothing to keep"
$DOOM audit
$DOOM status
echo
echo "demo OK — reports in $DRDOOM_HOME/tasks/pipe/reports/"
