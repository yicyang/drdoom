#!/usr/bin/env python3
"""Fake SGLang-like server for doom serving tests (stdlib only).

Env:
  FAKE_MODE     ready | crash | hang | slow_jit | timeout | no_release | old_flag
  FAKE_JIT_S    slow_jit: seconds of busy CPU before ready (default 2)
  FAKE_JIT_QUIET=1  slow_jit: print nothing during the busy phase
  FAKE_JIT_ON_REQUEST=1  print a JIT build line on the first generation request
  FAKE_NONDET=1 nondeterministic completions;  FAKE_GARBLED=1 garbled completions
  FAKE_ANSWERS  JSON file {prompt_substring: answer}; the substring found last in the
                prompt wins (so few-shot prompts are answered for the final question). An answer
                may be {"text": ..., "tokens": [[token, logprob, [[alt, logprob], ...]], ...]}:
                chat requests with logprobs then get those per-token top log-probs
Removed SGLang 1.0 flags (--disable-cuda-graph, --enable-dp-attention) are rejected
like the real launcher does (in every mode, `old_flag` included); --help omits them.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

FLAGS = ["--model-path", "--host", "--port", "--tp-size", "--mem-fraction-static",
         "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph", "--attn-dp-size",
         "--attention-backend", "--trust-remote-code", "--disable-radix-cache"]
REMOVED = ["--disable-cuda-graph", "--enable-dp-attention"]
WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron "
         "pi rho sigma tau upsilon phi chi psi omega").split()
READY_LINE = "The server is fired up and ready to roll!"

STATE = {"ready": False, "jit_printed": False}
ANSWERS = {}


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def parse_args(argv):
    if "--help" in argv or "-h" in argv:
        print("usage: fake_server.py [options]\n\noptions:")
        for f in FLAGS:
            print("  %s VALUE" % f)
        sys.exit(0)
    opts = {"--host": "127.0.0.1", "--port": "30000"}
    i = 0
    while i < len(argv):
        a = argv[i]
        name = a.split("=", 1)[0]
        if name in REMOVED:
            print("fake_server.py: error: %s was removed in SGLang 1.0" % name, file=sys.stderr)
            sys.exit(2)
        if a.startswith("--"):
            if "=" in a:
                opts[name] = a.split("=", 1)[1]
            elif i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                opts[name] = argv[i + 1]
                i += 1
            else:
                opts[name] = True
        i += 1
    return opts


def complete(prompt, max_tokens, seed):
    """Return (text, finish_reason, token_ids)."""
    if os.environ.get("FAKE_JIT_ON_REQUEST") == "1" and not STATE["jit_printed"]:
        STATE["jit_printed"] = True
        log("[aiter] start build [module_fake_gemm] under /fake/jit/build")
    if os.environ.get("FAKE_GARBLED") == "1":
        text = ("\x00\ufffd\x07 " + "the the the the ") * max(2, max_tokens // 4)
        return text, "length", list(range(max_tokens))
    best, pos = None, -1
    for key, ans in ANSWERS.items():
        p = prompt.rfind(key)
        if p > pos:
            best, pos = ans, p
    if best is not None:
        if isinstance(best, dict):
            STATE["tokens"] = best.get("tokens")
            best = best["text"]
        return best, "stop", [ord(c) % 1000 for c in best]
    salt = os.urandom(8).hex() if os.environ.get("FAKE_NONDET") == "1" else ""
    h = hashlib.sha256(("%s|%s|%s" % (prompt, seed, salt)).encode()).digest()
    ids = [h[i % len(h)] * (i + 1) % 997 for i in range(max_tokens)]
    text = " ".join(WORDS[t % len(WORDS)] for t in ids)
    return text, "length", ids


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep the server log quiet
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/health", "/health_generate"):
            self._send(200 if STATE["ready"] else 503, {"ok": STATE["ready"]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self._send(400, {"error": "bad json"})
        if self.path == "/generate":
            sp = req.get("sampling_params") or {}
            text, fr, ids = complete(str(req.get("text", "")), int(sp.get("max_new_tokens", 16)),
                                     sp.get("seed"))
            return self._send(200, {"text": text, "output_ids": ids,
                                    "meta_info": {"finish_reason": {"type": fr},
                                                  "completion_tokens": len(ids)}})
        if self.path == "/v1/completions":
            prompts = req.get("prompt", "")
            prompts = prompts if isinstance(prompts, list) else [prompts]
            choices = []
            for i, p in enumerate(prompts):
                text, fr, ids = complete(str(p), int(req.get("max_tokens", 16)), req.get("seed"))
                choices.append({"index": i, "text": text, "finish_reason": fr, "token_ids": ids})
            return self._send(200, {"object": "text_completion", "choices": choices})
        if self.path == "/v1/chat/completions":
            msgs = req.get("messages") or []
            prompt = "\n".join(str(m.get("content", "")) for m in msgs)
            STATE["tokens"] = None
            text, fr, ids = complete(prompt, int(req.get("max_tokens", 16)), req.get("seed"))
            choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": fr}
            if req.get("logprobs") and STATE.get("tokens"):
                choice["logprobs"] = {"content": [
                    {"token": t, "logprob": lp, "top_logprobs": [{"token": a, "logprob": alp} for a, alp in top]}
                    for t, lp, top in STATE["tokens"]]}
            return self._send(200, {"object": "chat.completion", "choices": [choice]})
        self._send(404, {"error": "not found"})


def main():
    global ANSWERS
    opts = parse_args(sys.argv[1:])
    mode = os.environ.get("FAKE_MODE", "ready")
    host, port = str(opts["--host"]), int(opts["--port"])
    if os.environ.get("FAKE_ANSWERS"):
        with open(os.environ["FAKE_ANSWERS"], encoding="utf-8") as f:
            ANSWERS = json.load(f)
    log("fake server starting mode=%s port=%d" % (mode, port))
    log("Load weight begin.")
    if mode == "crash":
        print("Traceback (most recent call last):", flush=True)
        print('  File "fake_server.py", line 1, in <module>', flush=True)
        print("RuntimeError: HIP error: invalid device function", flush=True)
        sys.exit(1)
    if mode == "hang":
        log("Init torch distributed begin.")
        while True:
            time.sleep(3600)
    if mode == "timeout":
        while True:  # keeps making progress forever, never ready
            log("still loading shards ...")
            time.sleep(0.1)
    if mode == "slow_jit":
        quiet = os.environ.get("FAKE_JIT_QUIET") == "1"
        log("[aiter] start build [module_moe_sorting] under /fake/jit/build")
        log("Compiling triton kernels ...")
        end = time.time() + float(os.environ.get("FAKE_JIT_S", "2"))
        x, last = 0, time.time()
        while time.time() < end:  # busy CPU like a compiler would
            x = (x * 31 + 7) % 1000003
            if not quiet and time.time() - last > 0.5:
                last = time.time()
                log("Compiling ...")
        log("finish build [module_moe_sorting]")
    if mode == "no_release":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        # A child in the same process group that also ignores SIGTERM.
        subprocess.Popen([sys.executable, "-c",
                          "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                          "time.sleep(3600)"])
    srv = HTTPServer((host, port), Handler)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.5}, daemon=True).start()
    log("Load weight end.")
    STATE["ready"] = True
    log(READY_LINE)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
