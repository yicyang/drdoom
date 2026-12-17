#!/usr/bin/env bash
# Accuracy smoke for pilot A (doom 4-category smoke: math / code / Chinese / reasoning) on the candidate arm.
# Used when greedy parity is unavailable because the reference arm is itself nondeterministic.
# exit 0 pass, 1 fail, 2 could not run (=> unvalidated).
set -u
ROOT=${PILOT_ROOT:-/root/workspace/qwen35_35b_tp2_ar_overlap}
DOOMSDAY=${DOOMSDAY_ROOT:-/root/workspace/doomsday}
export BENCH_GPUS=${HIP_VISIBLE_DEVICES:-2,3}
cd "$ROOT"
SGLANG_QWEN35_SDMA_AR_CHUNKS=${SGLANG_QWEN35_SDMA_AR_CHUNKS:-4} ./serve.sh "doom_acc_$$" "${SGLANG_QWEN35_SDMA_AR:-1}" >/dev/null \
  || { ./stop.sh >/dev/null; exit 2; }
trap './stop.sh >/dev/null' EXIT
python3 - "$DOOMSDAY" <<'PY'
import json, sys
sys.path.insert(0, sys.argv[1])
from doom.gates import accuracy
r = accuracy.smoke("http://127.0.0.1:7090", max_tokens=1024)
print(json.dumps({"result": r["result"], "n_fail": r["detail"].get("n_fail"), "n": r["detail"].get("n")}))
for cat, v in (r["detail"].get("categories") or {}).items():
    print(cat, json.dumps(v, ensure_ascii=False)[:300])
sys.exit({"pass": 0, "fail": 1}.get(r["result"], 2))
PY
