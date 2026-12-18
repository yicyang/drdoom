"""Serving parity gate: four hashes (ref x2, cand x2) of greedy outputs (prompt v2 §6.7).

If the reference arm is not deterministic with itself, parity is ``n/a`` with reason
``baseline_nondeterministic`` and the accuracy smoke gate becomes required.
"""
from __future__ import annotations

import json
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence

from drdoom import util

DEFAULT_PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "1, 1, 2, 3, 5, 8, 13,",
    "人工智能的发展历史可以追溯到",
    "Explain step by step why the sky is blue.",
    "Once upon a time, in a small village,",
    "The derivative of x^3 + 2x is",
    "SELECT name FROM users WHERE",
]


def _text(o: Any) -> str:
    if isinstance(o, dict):
        return str(o.get("text", ""))
    return str(o)


def _tokens(o: Any) -> List[Any]:
    """Token ids when the server returned them, else whitespace tokens of the text."""
    if isinstance(o, dict):
        for k in ("token_ids", "output_ids"):
            if isinstance(o.get(k), list):
                return list(o[k])
    return _text(o).split()


def outputs_hash(outputs: Sequence[Any]) -> str:
    return util.hash_obj([_text(o) for o in outputs])


def compare(ref: Sequence[Any], cand: Sequence[Any]) -> Dict[str, Any]:
    """Token-level match rate (position-wise) and the first divergence."""
    total = match = 0
    first: Optional[Dict[str, Any]] = None
    for i in range(max(len(ref), len(cand))):
        r = _tokens(ref[i]) if i < len(ref) else []
        c = _tokens(cand[i]) if i < len(cand) else []
        n = max(len(r), len(c))
        total += n
        for j in range(n):
            if j < len(r) and j < len(c) and r[j] == c[j]:
                match += 1
            elif first is None:
                first = {"prompt": i, "token": j,
                         "ref": r[j] if j < len(r) else None, "cand": c[j] if j < len(c) else None}
    return {"token_match_rate": (match / total) if total else 1.0, "first_divergence": first}


def parity(ref_outputs_1: Sequence[Any], ref_outputs_2: Sequence[Any],
           cand_outputs_1: Sequence[Any], cand_outputs_2: Sequence[Any]) -> Dict[str, Any]:
    """GateResult {gate, result: pass|fail|n/a, detail}."""
    h = {"ref_1": outputs_hash(ref_outputs_1), "ref_2": outputs_hash(ref_outputs_2),
         "cand_1": outputs_hash(cand_outputs_1), "cand_2": outputs_hash(cand_outputs_2)}
    ref_det = h["ref_1"] == h["ref_2"]
    cand_det = h["cand_1"] == h["cand_2"]
    cmp = compare(ref_outputs_1, cand_outputs_1)
    detail: Dict[str, Any] = {"hashes": h, "ref_deterministic": ref_det, "cand_deterministic": cand_det,
                              "token_match_rate": round(cmp["token_match_rate"], 6),
                              "first_divergence": cmp["first_divergence"],
                              "n_prompts": len(ref_outputs_1)}
    if not ref_det:
        detail.update(reason="baseline_nondeterministic", smoke_required=True)
        return {"gate": "parity", "result": "n/a", "detail": detail}
    if h["cand_1"] == h["ref_1"] and h["cand_2"] == h["ref_1"]:
        return {"gate": "parity", "result": "pass", "detail": detail}
    detail["reason"] = "candidate_nondeterministic" if not cand_det else "outputs_differ"
    return {"gate": "parity", "result": "fail", "detail": detail}


def collect(base_url: str, prompts: Optional[Sequence[str]] = None, seed: int = 0,
            max_tokens: int = 64, timeout: float = 120.0, model: Optional[str] = None
            ) -> List[Dict[str, Any]]:
    """Greedy, fixed-seed, ignore_eos completions via /v1/completions (one request per prompt)."""
    out = []
    for p in prompts or DEFAULT_PROMPTS:
        body: Dict[str, Any] = {"prompt": p, "max_tokens": max_tokens, "temperature": 0,
                                "top_p": 1.0, "seed": seed, "ignore_eos": True}
        if model:
            body["model"] = model
        req = urllib.request.Request(base_url.rstrip("/") + "/v1/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            ch = (json.loads(r.read()).get("choices") or [{}])[0]
        rec = {"text": ch.get("text", ""), "finish_reason": ch.get("finish_reason")}
        for k in ("token_ids", "output_ids"):
            if isinstance(ch.get(k), list):
                rec["token_ids"] = ch[k]
        out.append(rec)
    return out


def four_hash(collect_ref: Callable[[], Sequence[Any]],
              collect_cand: Callable[[], Sequence[Any]]) -> Dict[str, Any]:
    """Run each arm's collector twice (ref, ref, cand, cand) and apply ``parity``."""
    r1 = collect_ref()
    r2 = collect_ref()
    c1 = collect_cand()
    c2 = collect_cand()
    return parity(r1, r2, c1, c2)
