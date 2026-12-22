"""``doom evolve``: what DrDoom learned across tasks, and how a change to itself gets in."""
from __future__ import annotations

import os
from typing import Any, Dict, List

from drdoom import util
from drdoom.ledger import config
from drdoom.ledger.core import CheckFailed, DrDoomError, Refused, Task


def _dirs(hist: List[Dict[str, Any]]) -> Dict[str, str]:
    return {h["id"]: os.path.join(config.tasks_dir(), h["id"]) for h in hist}


def _pct(x: Any) -> str:
    return "-" if x is None else "%.1f%%" % (x * 100)


def status(a, out) -> None:
    from drdoom.evolve import admit, history, metrics
    from drdoom.recon import kb

    hist, bad = history.load()
    s = metrics.summary(hist, _dirs(hist), kb.load_cards())
    s["unreadable"] = bad
    s["admissions"] = [{k: r[k] for k in ("t", "candidate", "verdict", "why")} for r in admit.history()[-5:]]
    lines = ["%d 个任务（按时间）：" % len(hist), "",
             "| 任务 | 层级 | 首个结论 h | 立项 | 关闭 | 撤回 | 盲测预测误差 | 摩擦 | 问人 | 待提炼 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in s["tasks"]:
        lines.append("| %s | %s | %s | %d | %d | %d | %s | %d | %d | %d |" % (
            r["task"], r["level"], "-" if r["first_verdict_h"] is None else r["first_verdict_h"], r["plans"], r["closed"],
            r["revoked"], _pct(r["blind_error"]), r["friction"], r["asked"], r["open_lessons"]))
    bt, rv = s["backtest"], s["revoked"]
    lines += ["", "撤回的里程碑：%d/%d（90%% 区间上限 %.0f%%）" % (rv["k"], rv["n"], rv["hi"] * 100),
              "预测校准回测（留一任务，%d 次）：原预测误差 %s，修正后 %s → %s" % (
                  bt["n"], _pct(bt["mae_raw"]), _pct(bt["mae_calibrated"]),
                  "可用于提醒" if bt["trusted"] else "暂不可信，只作参考")]
    lp = s["loop"]
    lines += ["闭环：经验已处理 %d/%d 条；推荐过的经验卡已评价 %d/%d 张次；%d 张卡已进入 skill" % (
        lp["settled"], lp["lessons"], lp["graded"], lp["suggested"], lp["promoted"])]
    names = {"first_verdict_h": "首个结论（小时）", "blind_error": "盲测预测误差", "friction": "摩擦次数", "asked": "问人次数"}
    for k, t in s["trends"].items():
        lines.append("%s：%s" % (names[k], "前半 %.3g → 后半 %.3g（%d 个任务，任务难度不同，只作线索）" % (
            t["first"], t["second"], t["n"]) if "first" in t else "样本不足（%d 个任务），不给趋势" % t["n"]))
    if bad:
        lines.append("无法读取：" + ", ".join(bad))
    out.emit(s, "\n".join(lines))


def recall(a, out) -> None:
    from drdoom.evolve import history

    if not a.args:
        raise DrDoomError('usage: doom evolve recall "<what you are about to try>"')
    hits = history.recall(" ".join(a.args), history.load()[0], limit=a.limit or 5)
    out.emit({"hits": hits}, recall_text(hits) or "没有相似的失败记录")


def recall_text(hits: List[Dict[str, Any]]) -> str:
    if not hits:
        return ""
    return "以前失败过的相似尝试（先看原因，条件变了才值得重试）：\n" + "\n".join(
        "- %s#%s（%s）：%s" % (h["task"], h["seq"], "官方验收" if h["grade"] == "paired" else "agent 自述，先核实",
                            h["text"][:160]) for h in hits)


def show_friction(a, out) -> None:
    from drdoom.evolve import friction, history

    hist, _ = history.load()
    dirs = _dirs(hist)
    cl = friction.clusters({h["id"]: friction.of_task(h, dirs[h["id"]]) for h in hist if not a.task or h["id"] == a.task})
    lines = ["| id | 次数 | 任务 | 摩擦 | 例子 |", "|---|---:|---|---|---|"]
    lines += ["| %s%s | %d | %s | %s | %s |" % (c["id"], " **反复**" if c["recurring"] else "", c["count"],
                                              ", ".join(c["tasks"]), c["sig"].replace("|", "\\|"),
                                              c["example"][:90].replace("|", "\\|").replace("\n", " ")) for c in cl]
    lines += ["", "“反复”出现在 2 个以上任务里：值得改工具。先把事故写成一个会失败的测试，再改，再 doom evolve admit。"]
    out.emit({"clusters": cl}, "\n".join(lines) if cl else "没有摩擦记录")


def distill(a, out) -> None:
    from drdoom.evolve import distill as D
    from drdoom.evolve import history
    from drdoom.recon import kb

    tid = a.task or os.environ.get("DRDOOM_TASK")
    hist = [h for h in history.load()[0] if not tid or h["id"] == tid]
    if tid and not hist:
        raise DrDoomError("no such task: %s" % tid)
    cards = kb.load_cards()
    res = {h["id"]: {"candidates": D.pending(h, cards), "ungraded_cards": D.ungraded_cards(h)} for h in hist}
    lines = []
    for t, r in res.items():
        for c in r["candidates"]:
            lines.append("- `%s` [%s，%s] %s%s" % (
                c["id"], c["kind"], "有配对验收" if c["grade"] == "paired" else "agent 自述，confidence 只能是 low",
                c["text"][:200], "\n  相近的卡：%s（优先更新它）" % c["related_card"] if c["related_card"] else ""))
        for c in r["ungraded_cards"]:
            lines.append("- 经验卡 %s 推荐给了 %s，还没有评价：doom kb attest %s --outcome "
                         "confirm|refute|misleading|not-applicable --note ... -t %s" % (c, t, c, t))
    lines += ["", "逐条处理（<id> 如上）：",
              "  doom evolve resolve <id> --draft <新卡名>        起草一张卡，补完 TODO 后再 --card",
              "  doom evolve resolve <id> --card <卡名>           这条经验已写进该卡（卡的 evidence 要引用任务）",
              "  doom evolve resolve <id> --reject --why <原因>   不值得留",
              "  doom evolve resolve <id> --wrong --why <原因>    当时的判断是错的，以后不再提醒"] if lines else []
    out.emit({"tasks": res}, "\n".join(lines) or "没有待提炼的经验")


def resolve(a, out) -> None:
    from drdoom.evolve import distill as D
    from drdoom.evolve import history
    from drdoom.recon import kb

    if len(a.args) != 1 or "#" not in a.args[0] or sum(map(bool, (a.card, a.reject, a.wrong, a.draft))) != 1:
        raise DrDoomError("usage: doom evolve resolve <task>#<seq> --draft <name> | --card <name> | "
                          "--reject --why <reason> | --wrong --why <reason>")
    cid = a.args[0]
    tid = cid.rsplit("#", 1)[0]
    h = next((h for h in history.load()[0] if h["id"] == tid), None)
    cards = kb.load_cards()
    c = next((c for c in D.candidates(h, cards) if c["id"] == cid), None) if h else None
    if not c:
        raise DrDoomError("no candidate %s (doom evolve distill)" % cid)
    if c["status"] != "open":
        raise Refused("%s is already settled: %s" % (cid, c["status"]))
    if a.draft:
        from drdoom.recon.hw import table

        rep = util.read_json(os.path.join(config.tasks_dir(), tid, "env_report.json"), {}) or {}
        gfx = rep.get("gfx") or (table.lookup(rep.get("device_name")) or {}).get("gfx") or ""
        try:
            path = D.draft(c, h, a.draft, gfx=gfx)
        except (ValueError, FileExistsError) as e:
            raise Refused("cannot draft %s: %s" % (a.draft, e))
        out.emit({"draft": path}, "已起草 %s：补完 TODO，再运行 doom evolve resolve %s --card %s" % (path, cid, a.draft))
        return
    if a.reject or a.wrong:
        if not a.why.strip():
            raise Refused("--%s needs --why" % ("reject" if a.reject else "wrong"))
        data = {"id": cid, "as": "rejected" if a.reject else "wrong", "why": a.why, "refs": c["refs"]}
    else:
        card = next((k for k in cards if k["file"] == a.card), None)
        if not card:
            raise Refused("no card %s: write it first (doom kb new %s --kind %s)" % (a.card, a.card, c["kind"]))
        if D.TODO in util.read_text(card["path"]):
            raise Refused("card %s still has %s lines: fill them in first" % (a.card, D.TODO))
        viol = kb.check_card(card)
        if viol:
            raise Refused("card %s does not pass kb check: %s" % (a.card, viol[0]["msg"]))
        if tid not in " ".join(str(x) for x in card["meta"].get("evidence") or []):
            raise Refused("card %s does not cite this task in evidence (add %s)" % (a.card, cid))
        if c["grade"] == "self-reported" and card["meta"].get("confidence") != "low" and card["meta"].get("confirms", 0) < 2:
            raise Refused("%s rests on the agent's own account only: confidence must stay low until another "
                          "task confirms it" % cid)
        data = {"id": cid, "as": "card:" + a.card, "why": a.why, "refs": c["refs"]}
        kb.write_index_file()
    Task(tid).events.append("evolve.resolve", data)
    out.emit(data, "%s → %s" % (cid, data["as"]))


def freeze_replay(a, out) -> None:
    from drdoom.evolve import history, replay

    hist = {h["id"]: h for h in history.load()[0]}
    ids = a.args or ([a.task] if a.task else [])
    if not ids:
        raise DrDoomError("usage: doom evolve freeze-replay <task> [<task> ...]")
    missing = [i for i in ids if i not in hist]
    if missing:
        raise DrDoomError("no such task: %s" % ", ".join(missing))
    done, skipped = [], []
    for tid in replay.freeze_order(ids):
        s = replay.build(hist[tid])
        if s is None:
            skipped.append(tid)
            continue
        done.append({"task": tid, "path": replay.write(s, accept=a.accept), "split": s["split"], "cases": len(s["cases"]),
                     "power": s["power"]})
    out.emit({"frozen": done, "skipped": skipped}, "\n".join(
        ["- %s（%s）：%d 个判定 → %s" % (d["task"], "留出" if d["split"] == "heldout" else "开发", d["cases"], d["path"])
         for d in done] + ["- %s：没有可回放的判定或噪声样本，跳过" % t for t in skipped]))


def do_replay(a, out) -> None:
    from drdoom.evolve import replay

    corpus = replay.load()
    if not corpus:
        raise DrDoomError("no replay samples (doom evolve freeze-replay <task>)")
    dev = [s for s in corpus if s["split"] == "dev"]
    res = replay.run_judge(util.REPO_ROOT, dev)
    diffs = replay.compare(dev, res)
    lines = ["回放 %d 个开发样本、%d 个判定；另有 %d 个留出样本只在 admit 时使用。" % (
        len(dev), sum(len(s["cases"]) for s in dev), len(corpus) - len(dev)), "",
        "| 样本 | 误接受率（无收益） | 检出率（真实收益） |", "|---|---:|---:|"]
    lines += ["| %s | %.1f%% | %+.0f%% 时 %.0f%% |" % (t, p["null"] * 100, p["effect"] * 100, p["hit"] * 100)
              for t, p in sorted(res["power"].items())]
    lines += ["", "与基准一致" if not diffs else "与基准不同：\n" + "\n".join(
        "- %s：%s" % (d["task"], d["detail"]) for d in diffs)]
    out.emit({"diffs": diffs, "power": res["power"]}, "\n".join(lines))
    if diffs:
        raise CheckFailed("replay differs from the frozen reference")


def do_admit(a, out) -> None:
    from drdoom.evolve import admit

    if len(a.args) != 1:
        raise DrDoomError("usage: doom evolve admit <branch or commit> --why <friction id / evidence>")
    r = admit.admit(a.args[0], base=a.base, why=a.why, approve=a.approve, skip_tests=a.skip_tests)
    text = {"admitted": "可以合入", "rejected": "拒绝", "needs_human": "检查全部通过，但改到了受保护文件，需要人批准",
            "incomplete": "未跑测试，不能作为合入依据"}[r["verdict"]]
    lines = ["%s → %s：%s" % (r["base"][:10], r["candidate"][:10], text)]
    lines += ["- " + x for x in r["reasons"]]
    flaky = [x for k in ("tests", "guards") for x in (r.get(k) or {}).get("flaky", [])]
    if flaky:
        lines.append("偶发失败、单独重跑两次都通过的测试（建议修稳）：" + ", ".join(flaky))
    if r["protected"]:
        lines.append("受保护文件：" + ", ".join(r["protected"]))
    if r.get("accepted_differences"):
        lines.append("人已批准的判定变化：" + "；".join(r["accepted_differences"]))
    if r["verdict"] == "needs_human":
        lines.append('人同意后：doom evolve admit %s --why "..." --approve "<原话>"' % a.args[0])
    if r["verdict"] == "admitted":
        lines.append("回退点：%s" % r["base"])
    out.emit(r, "\n".join(lines))
    if r["verdict"] != "admitted":
        raise CheckFailed("not admitted: %s" % r["verdict"])


ACTIONS = {"status": status, "recall": recall, "friction": show_friction, "distill": distill, "resolve": resolve,
           "freeze-replay": freeze_replay, "replay": do_replay, "admit": do_admit}


def cmd_evolve(a, out) -> None:
    ACTIONS[a.action](a, out)


def register(add) -> None:
    s = add("evolve", cmd_evolve, "learning across tasks; replay and admission of changes to DrDoom itself")
    s.add_argument("action", choices=tuple(ACTIONS))
    s.add_argument("args", nargs="*", help="recall: text; resolve: <task>#<seq>; freeze-replay: tasks; admit: revision")
    s.add_argument("--limit", type=int)
    s.add_argument("--card", help="resolve: the card that now holds this lesson")
    s.add_argument("--draft", default="", help="resolve: write a card draft from the lesson")
    s.add_argument("--wrong", action="store_true", help="resolve: the lesson was mistaken; stop recalling it (needs --why)")
    s.add_argument("--reject", action="store_true", help="resolve: not worth keeping (needs --why)")
    s.add_argument("--why", default="", help="resolve / admit: reason or evidence")
    s.add_argument("--accept", action="store_true", help="freeze-replay: replace an existing reference")
    s.add_argument("--base", default="HEAD", help="admit: the version in use")
    s.add_argument("--approve", default="", help="admit: the human's own words, for changes to protected files")
    s.add_argument("--skip-tests", action="store_true", help="admit: scope and replay only (never admits)")
