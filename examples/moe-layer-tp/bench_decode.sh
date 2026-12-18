#!/usr/bin/env bash
# Decode-heavy serving bench for pilot B (frozen workload: 1024 in / 256 out, 64 prompts, c=16, exact lengths).
ROOT=${PILOT_ROOT:-/root/workspace/qwen35_35b_tp2_ar_overlap}
PYTHONPATH="$ROOT/sglang_sdma/python" exec python3 -m sglang.bench_serving --backend sglang \
  --model "${PILOT_MODEL:-/models/Qwen3.5-35B-A3B-PTPC-FP8/}" --dataset-name random \
  --dataset-path "${PILOT_DATASET:-/root/workspace/qwen4ci/benchmark_datasets/ShareGPT_V3_unfiltered_cleaned_split.json}" \
  --random-input-len 1024 --random-output-len 256 --random-range-ratio 1.0 --num-prompts 64 --max-concurrency 16 \
  --port 7090 --seed "${DRDOOM_SEED:-1}" --warmup-requests 0
