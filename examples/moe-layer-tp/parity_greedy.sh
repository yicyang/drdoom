#!/usr/bin/env bash
# Parity for pilot A: greedy outputs with SDMA on must equal SDMA off (fixed-order sum => bit-exact).
# exit 0 pass, 1 mismatch, 3 reference itself nondeterministic (=> n/a, accuracy smoke required),
# 2 could not run (=> unvalidated). Runs two lifecycles; needs the leased GPUs.
set -u
ROOT=${PILOT_ROOT:-/root/workspace/qwen35_35b_tp2_ar_overlap}
export BENCH_GPUS=${HIP_VISIBLE_DEVICES:-2,3}
cd "$ROOT"
out=$(mktemp -d "$ROOT/parity.XXXX")
for sd in 0 1; do
  SGLANG_QWEN35_SDMA_AR_CHUNKS=${SGLANG_QWEN35_SDMA_AR_CHUNKS:-4} ./serve.sh "drdoom_parity_${sd}_$$" $sd >/dev/null || { ./stop.sh >/dev/null; exit 2; }
  python3 greedy_probe.py "$out/sd$sd.a.json" >/dev/null && python3 greedy_probe.py "$out/sd$sd.b.json" >/dev/null || { ./stop.sh >/dev/null; exit 2; }
  ./stop.sh >/dev/null
done
python3 - "$out" <<'PY'
import json, sys
d = sys.argv[1]
t = {k: [r["text"] for r in json.load(open("%s/%s.json" % (d, k)))] for k in ("sd0.a", "sd0.b", "sd1.a", "sd1.b")}
if t["sd0.a"] != t["sd0.b"]:
    print("reference itself is nondeterministic -> parity unavailable"); sys.exit(3)
same = sum(a == b for a, b in zip(t["sd0.a"], t["sd1.a"]))
print("greedy match %d/%d" % (same, len(t["sd0.a"])))
sys.exit(0 if same == len(t["sd0.a"]) and t["sd1.a"] == t["sd1.b"] else 1)
PY
