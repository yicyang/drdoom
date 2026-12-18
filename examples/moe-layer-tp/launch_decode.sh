#!/usr/bin/env bash
# drdoom-managed launcher for the Qwen3.5-35B TP2 server (pilot B). Server output goes to stdout so the
# doom serving adapter can watch the ready line; extra flags (including --help for flag probing) pass through.
ROOT=${PILOT_ROOT:-/root/workspace/qwen35_35b_tp2_ar_overlap}
export BENCH_GPUS=${HIP_VISIBLE_DEVICES:-2,3}
export PYTHONPATH="$ROOT/sglang_sdma/python${PYTHONPATH:+:$PYTHONPATH}"
export LOG_FILE=/dev/stdout PORT=${PORT:-7090}
exec bash "$ROOT/launch_tp2_mori.sh" --linear-attn-decode-backend aiter "$@"
