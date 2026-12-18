#!/bin/bash
# Correctness gate for aiter PR #8804 arms: the whole split-qkv op test file
# (existing HIP/Triton/FlyDSL split-conv cases on the base; plus the 32 gdn_prefill_front cases on the PR).
set -eo pipefail
WT=${1:?aiter worktree}
HERE=$(cd "$(dirname "$0")" && pwd)
for so in /opt/aiter/aiter/jit/*.so "$HERE"/*.so; do
  [ -e "$WT/aiter/jit/$(basename "$so")" ] || ln -s "$so" "$WT/aiter/jit/"
done
cd "$WT"
PYTHONPATH="$WT" /root/workspace/.venv_flydsl055/bin/python -m pytest -q -x -p no:cacheprovider \
  op_tests/test_causal_conv1d_prefill_split_qkv.py -k "not benchmark" 2>&1 | tail -6
