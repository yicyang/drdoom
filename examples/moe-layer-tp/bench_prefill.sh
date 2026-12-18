#!/usr/bin/env bash
# Pilot A bench: ONE invocation = ONE server lifecycle (serving.lifecycle=external).
# Reproduces prefill_bench.sh of qwen35_35b_tp2_ar_overlap and prints the doom protocol.
# Arms differ only by env (env overlay / lane env): SGLANG_QWEN35_SDMA_AR=0|1, SGLANG_QWEN35_SDMA_AR_CHUNKS.
set -u
ROOT=${PILOT_ROOT:-/root/workspace/qwen35_35b_tp2_ar_overlap}
SD=${SGLANG_QWEN35_SDMA_AR:-0}
CH=${SGLANG_QWEN35_SDMA_AR_CHUNKS:-4}
TAG="doom_${DRDOOM_ARM:-x}_${DRDOOM_SEED:-1}_$$"
MODEL=${PILOT_MODEL:-/models/Qwen3.5-35B-A3B-PTPC-FP8/}
DS=${PILOT_DATASET:-/root/workspace/qwen4ci/benchmark_datasets/ShareGPT_V3_unfiltered_cleaned_split.json}
export BENCH_GPUS=${HIP_VISIBLE_DEVICES:-2,3}   # doom lease -> launcher
cd "$ROOT"
SGLANG_QWEN35_SDMA_AR_CHUNKS=$CH ./serve.sh "$TAG" "$SD" >/dev/null || { echo "server failed"; ./stop.sh >/dev/null; exit 4; }
trap './stop.sh >/dev/null' EXIT
for s in 1 2 3 4; do
  PYTHONPATH="$ROOT/sglang_sdma/python" python3 -m sglang.bench_serving --backend sglang --model "$MODEL" --dataset-name random --dataset-path "$DS" \
    --random-input-len 12000 --random-output-len 1 --random-range-ratio 1.0 --num-prompts 16 --max-concurrency 16 \
    --port 7090 --seed $((DRDOOM_SEED * 10 + s)) --warmup-requests 0 > "logs/pf_${TAG}_$s.log" 2>&1 || exit 5
  tput=$(grep -E "Input token throughput" "logs/pf_${TAG}_$s.log" | awk -F: '{gsub(/ /,"",$2); print $2}')
  [ "$s" = 1 ] && { echo "[pilot] warmup seed discarded: $tput"; continue; }
  echo "DD_METRIC case=prefill16x12k metric=input_tok_s value=$tput unit=tok/s sample=$s"
done
n=$(grep -c "first pipelined" "logs/server_$TAG.log" || true)
echo "[pilot] first_pipelined_lines=$n chunks=$CH sdma=$SD"
[ "${n:-0}" -gt 0 ] && echo "[pilot] SDMA_PIPELINED"
echo "DD_ENGAGE case=prefill16x12k path=sdma_ar=$SD"
