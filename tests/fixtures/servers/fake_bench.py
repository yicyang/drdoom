#!/usr/bin/env python3
"""Tiny fake bench client: hits the fake server once, prints DD_METRIC (or SGLang-style) lines.

Throughput scales with env FAKE_SPEED (default 1.0).
Usage: fake_bench.py --port P [--host H] [--case C] [--format dd|sglang] [--fail]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--case", default="fake")
    ap.add_argument("--format", default="dd", choices=["dd", "sglang"])
    ap.add_argument("--fail", action="store_true")
    a = ap.parse_args()
    if a.fail:
        print("bench failed", file=sys.stderr)
        sys.exit(3)
    req = urllib.request.Request(
        "http://%s:%d/generate" % (a.host, a.port),
        data=json.dumps({"text": "hello", "sampling_params": {"max_new_tokens": 8}}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        json.loads(r.read())
    speed = float(os.environ.get("FAKE_SPEED", "1.0"))
    thr = 1000.0 * speed
    tpot = 10.0 / speed
    if a.format == "dd":
        print("DD_METRIC case=%s metric=output_throughput value=%.3f unit=tok/s" % (a.case, thr))
        print("DD_METRIC case=%s metric=median_tpot_ms value=%.3f unit=ms" % (a.case, tpot))
    else:
        print("{:<40} {:<10.2f}".format("Request throughput (req/s):", speed))
        print("{:<40} {:<10.2f}".format("Input token throughput (tok/s):", 2 * thr))
        print("{:<40} {:<10.2f}".format("Output token throughput (tok/s):", thr))
        print("{:<40} {:<10.2f}".format("Peak output token throughput (tok/s):", 9 * thr))
        print("{:<40} {:<10.2f}".format("Median TTFT (ms):", 50.0 / speed))
        print("{:<40} {:<10.2f}".format("Median TPOT (ms):", tpot))


if __name__ == "__main__":
    main()
