"""Distillation: turn a finished task's ledger into candidate knowledge that someone must accept or reject.

Candidates are derived from events, never stored: the only state is the ``evolve.resolve`` event that
settles one, so nothing is lost by a rewrite and nothing enters ``knowledge/`` by itself (ASPIRE: the agent
that discovers an entry does not promote it; ACE: itemized updates, no wholesale rewriting)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from drdoom.evolve import history
from drdoom.recon import kb

SAME = 0.5     # token overlap above which two candidates of one task are the same lesson
RELATED = 0.3  # share of the candidate's tokens found in a card: update that card instead of adding one
TODO = "TODO"
NOTE_KINDS = {"deadend": "dead-end", "lesson": "pitfall", "finding": "measurement"}


def _overlap(a: str, b: str) -> float:
    ta, tb = kb.tokens(a), kb.tokens(b)
    return len(ta & tb) / float(min(len(ta), len(tb))) if ta and tb else 0.0


def _cited(cards: List[Dict[str, Any]], task: str, refs: List[str]) -> Optional[str]:
    """A card that already cites this evidence (``task:M4``, ``task#168``)."""
    for c in cards:
        text = " ".join(str(x) for x in (c["meta"].get("evidence") or []))
        for r in refs:
            i = text.find(task + r)
            if i >= 0 and not text[i + len(task + r):i + len(task + r) + 1].isdigit():
                return c["file"]
    return None


def candidates(h: Dict[str, Any], cards: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every candidate of one task with its status: open, or how it was settled."""
    evs = h["events"]
    settled = {e["data"].get("id"): e["data"] for e in evs if e["kind"] == "evolve.resolve"}
    raw: List[Dict[str, Any]] = []
    for o in history.outcomes(h):
        refs = ["#%d" % o["seq"], ":M%s" % o["n"]]
        if o["dropped"] and not o["closed"]:
            falsified = o["verdict"] in ("flat", "regressed")
            raw.append({"seq": o["seq"], "kind": "dead-end", "grade": "paired" if o["verdict"] in history.DECIDED else "self-reported",
                        "failure": "falsified" if falsified else "repairable", "refs": refs,
                        "text": "%s：%s%s" % (o["title"], "官方验收 %s %+.1f%%" % (o["verdict"], o["gain"] * 100)
                                             if o["gain"] is not None else "未得到官方结论",
                                             "；" + o["why"] if o["why"] else "")})
        elif history.usable(o) and abs(o["gain"] - o["expect"]) > max(0.5 * o["expect"], o["thr"] or 0.0):
            raw.append({"seq": o["seq"], "kind": "measurement", "grade": "paired", "refs": refs,
                        "text": "%s：预测 %+.1f%%，实测 %+.1f%%，偏差的原因是什么？" % (
                            o["title"], o["expect"] * 100, o["gain"] * 100)})
    revoked = {e["data"].get("n") for e in evs if e["kind"] == "ms.revoke"}
    for e in evs:
        d = e["data"]
        if e["kind"] == "ms.close" and d.get("n") not in revoked and d.get("what"):
            # what worked is as much a lesson as what did not
            gain = d.get("measured_inc")
            raw.append({"seq": e["seq"], "kind": "technique", "grade": "paired" if gain else "self-reported",
                        "refs": ["#%d" % e["seq"], ":M%s" % d.get("n")],
                        "text": "%s%s；原因：%s" % (d["what"], "（官方验收 %+.1f%%）" % ((gain - 1) * 100) if gain else "",
                                                 d.get("why") or "未写")})
    for e in evs:
        kind = NOTE_KINDS.get(e["data"].get("kind")) if e["kind"] == "note" else None
        if kind:
            # the agent's own account: worth writing down, not worth trusting until a paired result backs it
            raw.append({"seq": e["seq"], "kind": kind, "grade": "self-reported", "refs": ["#%d" % e["seq"]],
                        "text": e["data"].get("text") or ""})
    out: List[Dict[str, Any]] = []
    for c in raw:
        twin = next((x for x in out if x["kind"] == c["kind"] and _overlap(x["text"], c["text"]) >= SAME), None)
        if twin:
            twin["refs"] += c["refs"]
            continue
        out.append(c)
    live = [c for c in cards if c["meta"].get("lifecycle") != "retracted"]
    for c in out:
        c["id"] = "%s#%d" % (h["id"], c["seq"])
        done = settled.get(c["id"])
        cited = None if done else _cited(live, h["id"], c["refs"])
        c["status"] = done["as"] if done else ("card:" + cited if cited else "open")
        best = max(((_overlap(c["text"], "%s %s" % (k["meta"].get("name", "").replace("-", " "),
                                                   k["meta"].get("summary", ""))), k["file"]) for k in live),
                   default=(0.0, None))
        c["related_card"] = best[1] if best[0] >= RELATED else None
    return out


def ungraded_cards(h: Dict[str, Any]) -> List[str]:
    """Cards the spec suggested that this task never graded (attest): did they help or mislead?"""
    seen: List[str] = []
    for e in h["events"]:
        if e["kind"] == "kb.suggested":
            seen += [c for c in e["data"].get("cards") or [] if c not in seen]
    graded = {e["data"].get("card") for e in h["events"] if e["kind"] == "kb.attest"}
    return [c for c in seen if c not in graded]


def pending(h: Dict[str, Any], cards: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [c for c in candidates(h, cards) if c["status"] == "open"]


def draft(c: Dict[str, Any], h: Dict[str, Any], name: str, gfx: str = "", root: Optional[str] = None) -> str:
    """Write a low-confidence card from a candidate. The facts are filled in; the judgement (when it holds,
    why) is left as ``TODO`` lines, and a card with a TODO cannot settle the candidate."""
    cfg = h["cfg"]
    level = cfg["metric"]["level"]
    fw = str((cfg.get("serving") or {}).get("framework") or "") if level == "serving" else ""
    cat = next((o["category"] for o in history.outcomes(h) if (o["seq"] == c["seq"] or ":M%s" % o["n"] in c["refs"])
                and o["category"]), None)
    path = kb.new(name, kind=c["kind"], root=root, confidence="low",
                  summary=TODO + "：一句话结论（≤140 字符，只用相对数字）",
                  applies={"gfx": [gfx or TODO], "framework": fw or "any",
                           "category": cat or cfg.get("category") or ("kernel" if level in ("kernel", "layer") else TODO),
                           "regime": TODO},
                  source="%s，%s" % (h["id"], (h["events"][0].get("t") or "")[:10]), evidence=[c["id"]],
                  body="**依据**（%s）：%s\n\n**什么条件下成立 / 为什么**：%s\n\n**怎么验证**：%s\n" % (
                      "官方配对验收" if c["grade"] == "paired" else "agent 自述，未经配对验收", c["text"], TODO, TODO))
    if c["kind"] == "dead-end":
        card = kb.load_card(path)
        meta = dict(card["meta"], failure=c.get("failure") or "repairable", retest_when=[TODO])
        kb.rewrite(path, meta, card["body"])
    return path
