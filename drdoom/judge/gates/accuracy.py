"""Accuracy gates for serving: 4-category prompt smoke and gsm8k EM (prompt v2 §6.7).

GateResult shape: {"gate", "result": pass|fail|unvalidated|n/a, "detail"}.
``unvalidated`` (evidence could not be obtained, e.g. missing gsm8k data) is never a pass.
"""
from __future__ import annotations

import json
import os
import random
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Union

from drdoom import util

PROMPTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts_smoke.json")
THRESHOLDS = {"nonprint_ratio": 0.05, "repeat4_ratio": 0.3, "min_ngrams": 10}
GSM8K_ENV = "DRDOOM_GSM8K_PATH"

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_TOKEN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]|[^\s\u3040-\u30ff\u3400-\u9fff]+")
_THINK = re.compile(r"<think>.*?</think>", re.S)
_MARKERS = re.compile(r"(?:####|answer is|answer:|答案是|答案：|答案:|\\boxed\{)\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)",
                      re.I)


def gate(name: str, result: str, detail: Dict[str, Any]) -> Dict[str, Any]:
    assert result in ("pass", "fail", "unvalidated", "n/a")
    return {"gate": name, "result": result, "detail": detail}


def load_prompts(path: Optional[str] = None) -> Dict[str, Any]:
    with open(path or PROMPTS_PATH, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------- checks
def garble_stats(text: str) -> Dict[str, float]:
    chars = [c for c in text if c not in "\n\r\t"]
    bad = sum(1 for c in chars if c == "\ufffd" or not c.isprintable())
    toks = _TOKEN.findall(text)
    grams = [tuple(toks[i:i + 4]) for i in range(len(toks) - 3)]
    rep = (1.0 - len(set(grams)) / len(grams)) if grams else 0.0
    return {"nonprint_ratio": (bad / len(chars)) if chars else 0.0, "repeat4_ratio": rep,
            "n_ngrams": len(grams)}


_SUBSUP = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789")


def normalize_text(text: str) -> str:
    """Unicode sub/superscript digits -> ASCII (e.g. "H₂O" -> "H2O")."""
    return text.translate(_SUBSUP)


def _norm_num(s: str) -> Optional[float]:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def extract_numbers(text: str) -> List[float]:
    return [v for v in (_norm_num(m) for m in _NUM.findall(text)) if v is not None]


def final_text(text: str) -> str:
    """Drop <think> blocks so answers are read from the final response."""
    t = _THINK.sub("", text)
    if "</think>" in t:
        t = t.split("</think>")[-1]
    return t


def answer_ok(text: str, expected: Any) -> bool:
    """Numbers: marked answer (####, 'answer is', \\boxed) or the last number must equal
    ``expected``; strings: case-insensitive whole-word (CJK: substring) match."""
    if isinstance(expected, (list, tuple)):
        return any(answer_ok(text, e) for e in expected)
    t = normalize_text(final_text(text))
    exp = normalize_text(str(expected).strip())
    ev = _norm_num(exp) if _NUM.fullmatch(exp) else None
    if ev is not None:
        cands = [_norm_num(m) for m in _MARKERS.findall(t)]
        nums = extract_numbers(t)
        if nums:
            cands.append(nums[-1])
        return any(c is not None and abs(c - ev) < 1e-6 * max(1.0, abs(ev)) for c in cands)
    if re.search(r"[^\x00-\x7f]", exp):
        return exp in t
    return re.search(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(exp), t, re.I) is not None


def _finish(fr: Any) -> Optional[str]:
    if isinstance(fr, dict):
        fr = fr.get("type")
    return str(fr) if fr is not None else None


def check_output(text: Optional[str], finish_reason: Any = None, item: Optional[Dict[str, Any]] = None,
                 thresholds: Optional[Dict[str, float]] = None) -> List[str]:
    """Failure reasons for one output (empty list = ok)."""
    th = dict(THRESHOLDS, **(thresholds or {}))
    item = item or {}
    if text is None:
        return ["missing"]
    reasons = []
    if not text.strip():
        return ["empty"]
    if _finish(finish_reason) == "length" and not item.get("allow_truncation"):
        reasons.append("truncated")
    st = garble_stats(text)
    if st["nonprint_ratio"] > th["nonprint_ratio"]:
        reasons.append("garbled_nonprintable(%.3f)" % st["nonprint_ratio"])
    correct = None if item.get("expected") is None else answer_ok(text, item["expected"])
    # Correct answers may legitimately repeat (e.g. "2 x 2 x 2 ..."); only flag them when extreme.
    rep_limit = th["repeat4_ratio"] if not correct else max(th["repeat4_ratio"], 0.8)
    if st["n_ngrams"] >= th["min_ngrams"] and st["repeat4_ratio"] > rep_limit:
        reasons.append("garbled_repetition(%.3f)" % st["repeat4_ratio"])
    if correct is False:
        reasons.append("wrong_answer(expected %s)" % item["expected"])
    for s in item.get("must_contain") or []:
        if s not in final_text(text):
            reasons.append("missing_content(%s)" % s)
    return reasons


# ---------------------------------------------------------------------- HTTP
def _post(url: str, body: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def query(base_url: str, prompt: str, max_tokens: int = 1024, endpoint: str = "chat", seed: int = 0,
          timeout: float = 300.0, model: Optional[str] = None, stop: Optional[List[str]] = None
          ) -> Dict[str, Any]:
    """Greedy single request -> {"text", "finish_reason"}."""
    body: Dict[str, Any] = {"max_tokens": max_tokens, "temperature": 0, "top_p": 1.0, "seed": seed}
    if model:
        body["model"] = model
    if stop:
        body["stop"] = stop
    if endpoint == "chat":
        body["messages"] = [{"role": "user", "content": prompt}]
        # Reasoning models (e.g. Qwen3.5) can spend the whole budget thinking; ask for a direct answer.
        body["chat_template_kwargs"] = {"enable_thinking": False}
        resp = _post(base_url.rstrip("/") + "/v1/chat/completions", body, timeout)
        ch = (resp.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        text = msg.get("content") or msg.get("reasoning_content") or ""
        return {"text": text, "finish_reason": ch.get("finish_reason")}
    body["prompt"] = prompt
    resp = _post(base_url.rstrip("/") + "/v1/completions", body, timeout)
    ch = (resp.get("choices") or [{}])[0]
    return {"text": ch.get("text") or "", "finish_reason": ch.get("finish_reason")}


# ---------------------------------------------------------------------- smoke
Outputs = Union[Dict[str, Any], Sequence[Any]]


def smoke(source: Union[str, Outputs], prompts: Optional[Dict[str, Any]] = None,
          max_tokens: Optional[int] = None, seed: int = 0, timeout: float = 300.0,
          endpoint: str = "chat", model: Optional[str] = None,
          thresholds: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """4-category smoke.  ``source`` = server base URL, or outputs keyed by prompt id
    (str or {"text", "finish_reason"}), or a list in prompt-file order."""
    pset = prompts or load_prompts()
    cats: Dict[str, List[Dict[str, Any]]] = pset["categories"]
    mt = int(max_tokens or pset.get("max_tokens") or 1024)
    items = [(c, it) for c, lst in cats.items() for it in lst]
    outs: Dict[str, Any] = {}
    if isinstance(source, str):
        for _, it in items:
            try:
                outs[it["id"]] = query(source, it["prompt"], int(it.get("max_tokens") or mt), endpoint,
                                       seed, timeout, model)
            except (urllib.error.URLError, OSError, ValueError) as e:
                return gate("accuracy_smoke", "unvalidated",
                            {"reason": "server_unreachable", "error": str(e)[:200], "prompt": it["id"]})
    elif isinstance(source, dict):
        outs = dict(source)
    else:
        outs = {it["id"]: o for (_, it), o in zip(items, source)}
    per: Dict[str, Any] = {}
    n_fail = 0
    for cat, lst in cats.items():
        fails = []
        for it in lst:
            o = outs.get(it["id"])
            text = o.get("text") if isinstance(o, dict) else o
            fr = o.get("finish_reason") if isinstance(o, dict) else None
            reasons = check_output(text, fr, it, thresholds)
            if reasons:
                fails.append({"id": it["id"], "reasons": reasons, "excerpt": (text or "")[:120]})
        n_fail += len(fails)
        per[cat] = {"n": len(lst), "passed": len(lst) - len(fails),
                    "result": "fail" if fails else "pass", "failures": fails}
    result = "fail" if n_fail else "pass"
    return gate("accuracy_smoke", result, {"categories": per, "n_fail": n_fail, "n": len(items),
                                           "prompts_hash": util.hash_obj(cats)})


# ---------------------------------------------------------------------- gsm8k
def load_gsm8k(path: str) -> List[Dict[str, str]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                obj = json.loads(line)
                if "question" in obj and "answer" in obj:
                    rows.append({"question": obj["question"], "answer": obj["answer"]})
    return rows


def gsm8k_target(answer: str) -> Optional[float]:
    """Gold answer after '####' (gsm8k format)."""
    tail = answer.split("####")[-1]
    nums = extract_numbers(tail)
    return nums[0] if nums else None


def gsm8k_pred(text: str) -> Optional[float]:
    t = final_text(text)
    if "####" in t:
        nums = extract_numbers(t.split("####", 1)[1])
        if nums:
            return nums[0]
    m = re.findall(r"answer is\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", t, re.I)
    if m:
        return _norm_num(m[-1])
    nums = extract_numbers(t)
    return nums[-1] if nums else None


def gsm8k(base_url: str, n: int = 200, shots: int = 5, seed: int = 0, data_path: Optional[str] = None,
          max_tokens: int = 256, timeout: float = 300.0, model: Optional[str] = None,
          train_path: Optional[str] = None) -> Dict[str, Any]:
    """5-shot greedy EM over ``n`` questions; exemplars from ``train_path`` or held out of the data.

    Returns {"status": ok|unvalidated, "em", "n", "correct", "reason", "data_hash", ...}.
    """
    path = data_path or os.environ.get(GSM8K_ENV)
    out: Dict[str, Any] = {"status": "unvalidated", "em": None, "n": 0, "correct": 0, "shots": shots,
                           "seed": seed, "data_path": path}
    if not path or not os.path.isfile(path):
        out["reason"] = "dataset_missing"
        return out
    rows = load_gsm8k(path)
    out["data_hash"] = util.sha256_file(path)
    if train_path and os.path.isfile(train_path):
        exemplars = load_gsm8k(train_path)[:shots]
        questions = rows[:n]
    else:
        idx = list(range(len(rows)))
        random.Random(seed).shuffle(idx)
        exemplars = [rows[i] for i in idx[:shots]]
        questions = [rows[i] for i in idx[shots:shots + n]]
    if len(questions) < n or len(exemplars) < shots:
        out["reason"] = "dataset_too_small (%d questions, %d shots)" % (len(questions), len(exemplars))
        return out
    prefix = "".join("Question: %s\nAnswer: %s\n\n" % (e["question"], e["answer"]) for e in exemplars)
    correct = 0
    for q in questions:
        try:
            r = query(base_url, prefix + "Question: %s\nAnswer:" % q["question"], max_tokens,
                      "completions", seed, timeout, model, stop=["Question:", "\n\n\n"])
        except (urllib.error.URLError, OSError, ValueError) as e:
            out["reason"] = "server_unreachable: %s" % str(e)[:200]
            return out
        gold, pred = gsm8k_target(q["answer"]), gsm8k_pred(r["text"])
        if gold is not None and pred is not None and abs(gold - pred) < 1e-6:
            correct += 1
    out.update(status="ok", em=correct / len(questions), n=len(questions), correct=correct, reason=None)
    return out


def gate_gsm8k(base_em: Any, cand_em: Any, tol: float = 0.01) -> Dict[str, Any]:
    """pass iff cand_em >= base_em - tol.  Accepts floats or ``gsm8k()`` results."""
    def em(x: Any) -> Optional[float]:
        if isinstance(x, dict):
            return x.get("em") if x.get("status") == "ok" else None
        return float(x) if isinstance(x, (int, float)) else None

    b, c = em(base_em), em(cand_em)
    detail: Dict[str, Any] = {"base_em": b, "cand_em": c, "tol": tol}
    if b is None or c is None:
        reasons = [x.get("reason") for x in (base_em, cand_em) if isinstance(x, dict) and x.get("reason")]
        detail["reason"] = "; ".join(r for r in reasons if r) or "em_missing"
        return gate("gsm8k", "unvalidated", detail)
    detail["delta"] = round(c - b, 6)
    return gate("gsm8k", "pass" if c >= b - tol else "fail", detail)
