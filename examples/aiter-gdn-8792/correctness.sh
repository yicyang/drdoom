#!/bin/bash
# Correctness gate for aiter PR #8792 lanes: the PR's own gdn_fused pytest cases.
set -eo pipefail
WT=${1:?aiter worktree}
for so in /opt/aiter/aiter/jit/*.so; do
  [ -e "$WT/aiter/jit/$(basename "$so")" ] || ln -s "$so" "$WT/aiter/jit/"
done
cd "$WT"
PYTHONPATH="$WT" /root/workspace/.venv_flydsl055/bin/python -m pytest -q -x -p no:cacheprovider \
  op_tests/test_flydsl_linear_attention.py -k "gdn_fused" 2>&1 | tail -15
