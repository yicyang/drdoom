"""doom command line interface. Exit codes: 0 ok, 1 check failed, 2 error, 3 refused by a guard."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from typing import Any, Dict, List, Optional

from drdoom import __version__, util
from drdoom.ledger import config, core, guard, schema
from drdoom.ledger.core import CheckFailed, DrDoomError, Refused, Task

# --------------------------------------------------------------------------- output


class Out:
    def __init__(self, as_json: bool):
        self.as_json = as_json
        self.payload: Dict[str, Any] = {}

    def emit(self, obj: Any, text: Optional[str] = None) -> None:
        if self.as_json:
            self.payload = obj if isinstance(obj, dict) else {"result": obj}
        else:
            print(text if text is not None else _human(obj))


def _human(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    return json.dumps(obj, indent=2, ensure_ascii=False, default=str)


def _task(args) -> Task:
    tid = getattr(args, "task_pos", None) or getattr(args, "task", None) or os.environ.get("DRDOOM_TASK")
    if not tid:
        ts = core.list_tasks()
        if len(ts) == 1:
            tid = ts[0]
        else:
            raise DrDoomError("which task? pass -t <id> or set DRDOOM_TASK (tasks: %s)" % ", ".join(ts[:10]))
    return Task(tid)


def _kv(items: Optional[List[str]]) -> Dict[str, str]:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise DrDoomError("expected KEY=VALUE, got %r" % it)
        k, v = it.split("=", 1)
        out[k] = v
    return out


def _ratio(s: Optional[str]) -> Optional[float]:
    """'15%' -> 0.15 ; '0.15' -> 0.15 ; '1.15x' -> 0.15."""
    if s is None:
        return None
    s = str(s).strip()
    if s.endswith("%"):
        return float(s[:-1]) / 100.0
    if s.lower().endswith("x"):
        return float(s[:-1]) - 1.0
    return float(s)


# --------------------------------------------------------------------------- commands


def cmd_new(a, out: Out) -> None:
    cfg: Dict[str, Any] = util.read_json(a.from_json, {}) if a.from_json else {}
    repos = list(cfg.get("repos", []))
    for spec in a.repo or []:
        for part in spec.split(","):
            path, _, role = part.partition(":")
            repos.append({"path": os.path.abspath(path), "role": role or "target"})
    if repos:
        cfg["repos"] = repos
    if a.goal:
        cfg["goal"] = a.goal
    cfg["kind"] = a.kind or cfg.get("kind", "kernel")
    m = cfg.setdefault("metric", {})
    if a.level:
        m["level"] = a.level
    elif "level" not in m:
        m["level"] = {"kernel": "kernel", "layer": "layer", "pipeline": "serving"}[cfg["kind"]]
    if a.target:
        m["target"] = 1.0 + _ratio(a.target)
    if a.metric:
        m["name"] = a.metric
    if a.direction:
        m["direction"] = a.direction
    c = cfg.setdefault("commands", {})
    for k in ("bench", "correctness", "parity", "canary"):
        if getattr(a, k):
            c[k] = getattr(a, k)
    if a.gpus is not None:
        cfg.setdefault("gpu", {})["count"] = a.gpus
    if a.category:
        cfg["category"] = a.category
    if a.route:
        cfg.setdefault("triage", {})["route"] = a.route
    if a.parent:
        cfg["parent"] = a.parent
    t = Task.create(a.id, cfg)
    util.write_text(t.path("SPEC.md"), _spec_md(t))
    learned = _learned(t, t.cfg.get("goal") or "", "new")
    out.emit({"created": t.id, "dir": t.dir, "state": t.state(), "learned": learned},
             "已创建任务 %s（%s）。下一步：确认 spec（doom brief --ask --gate spec），然后 %s" % (
                 t.id, t.dir, "doom freeze" if t.kind == "kernel" else "doom preflight")
             + _learned_text(learned))


def _learned(t: Optional[Task], text: str, step: str, intent: Optional[Dict[str, Any]] = None,
             cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """What earlier tasks have to say to this one: applicable cards, similar failures, unsettled lessons.
    Every way of starting a task comes through here, so none starts from zero."""
    from drdoom.cockpit import intent as intent_mod
    from drdoom.cockpit import runtime
    from drdoom.evolve import distill, history
    from drdoom.recon import kb

    cfg = cfg or (t.cfg if t else {})
    it = dict(intent or intent_mod.parse(text or "-"))
    if cfg.get("category") and cfg["category"] not in (it.get("category_hints") or []):
        it["category_hints"] = list(it.get("category_hints") or []) + [cfg["category"]]
    if t and not it.get("gpu_type"):
        it["gpu_type"] = (cfg.get("hw") or {}).get("gpu") or _env_gpu(t) or None
    shown = {c for e in (t.events.filter("kb.suggested") if t else []) for c in e["data"].get("cards") or []}
    cards = [c for c in intent_mod.related_cards(it, cfg) if c["name"] not in shown] if text else []
    hist, _ = history.load(exclude=(t.id,) if t else ())
    loaded = kb.load_cards()
    backlog = {h["id"]: len(distill.pending(h, loaded)) for h in hist}
    if t and cards:
        t.events.append("kb.suggested", {"step": step, "cards": [c["name"] for c in cards]})
    return {"cards": cards, "recall": history.recall(text, hist, min_score=0.15),
            "backlog": {k: v for k, v in backlog.items() if v},
            "stale_skills": runtime.stale_skills(os.path.join(util.REPO_ROOT, "skills"))}


def _learned_text(d: Dict[str, Any], cards: bool = True) -> str:
    from drdoom.cockpit import intent as intent_mod
    from drdoom.cockpit.evolve_cli import recall_text

    out = ""
    if cards and d["cards"]:
        out += "\n相关经验（开工前读，结束时逐张评价：doom kb attest）：\n" + "\n".join(intent_mod.card_lines(d["cards"]))
    if d["recall"]:
        out += "\n" + recall_text(d["recall"])
    if d["backlog"]:
        out += "\n以前的任务还有 %d 条经验没有处理（%s）：doom evolve distill -t <task>" % (
            sum(d["backlog"].values()), "、".join("%s %d" % kv for kv in sorted(d["backlog"].items())))
    if d["stale_skills"]:
        out += "\n已安装的 skill 不是最新版（%s）：doom install-skills --runtime %s" % (
            "、".join(d["stale_skills"]), d["stale_skills"][0] if len(d["stale_skills"]) == 1 else "both")
    return out


def _spec_md(t: Task) -> str:
    tpl = os.path.join(util.REPO_ROOT, "templates", "SPEC.md")
    body = util.read_text(tpl, "# SPEC\n")
    c = t.cfg
    return body.replace("{{id}}", t.id).replace("{{goal}}", c.get("goal", "")) + \
        "\n<!-- generated from task.json -->\n```json\n" + json.dumps(
            {k: c[k] for k in ("kind", "metric", "repos", "commands", "gpu")}, indent=2, ensure_ascii=False) + "\n```\n"


def cmd_set(a, out: Out) -> None:
    t = _task(a)
    changes = []
    for item in a.pairs:
        k, _, v = item.partition("=")
        old = util.get_path(t.cfg, k)
        new = util.parse_value(v)
        cls = schema.classify_key(k)
        if cls == "contract" and t.events.last("freeze") and not a.refreeze_ok:
            raise Refused("%s is part of the frozen measurement contract; changing it requires a re-freeze "
                          "(pass --refreeze-ok and then doom freeze --refreeze)" % k)
        if not a.why:
            raise DrDoomError("--why is required")
        try:
            util.set_path(t.cfg, k, new)
        except ValueError as e:
            raise DrDoomError("cannot set %s: %s" % (k, e))
        changes.append({"key": k, "old": old, "new": new, "class": cls})
    errs, warns = schema.validate(t.cfg)
    if errs:
        raise DrDoomError("invalid after set: " + "; ".join(errs))
    t.save()
    for ch in changes:
        t.events.append("set", dict(ch, why=a.why))
        if ch["class"] == "goalpost":
            t.events.append("goalpost", {"what": ch["key"], "why": a.why, "old": ch["old"], "new": ch["new"]})
    out.emit({"changed": changes, "warnings": warns})


def cmd_config(a, out: Out) -> None:
    if a.pairs:
        for item in a.pairs:
            k, _, v = item.partition("=")
            if k.split(".")[0] not in config.CONFIG_DEFAULTS:
                raise Refused("%s is not a global setting (%s); task fields use: doom set %s=... -t <task>"
                              % (k, ", ".join(sorted(config.CONFIG_DEFAULTS)), k))
            config.save_key(k, util.parse_value(v))
    out.emit({"home": config.home(), "config": config.load()})


def cmd_preflight(a, out: Out) -> None:
    from drdoom.recon import preflight

    rep = preflight.run(_task(a))
    out.emit(rep, "preflight：%s；GPU %s %s；ROCm %s；后端 %s；限制 %s；阻断 %s" % (
        rep["verdict"], rep["device_name"], rep["gfx"], rep["rocm"], rep["available_backends"],
        rep["limitations"], rep["blockers"]))
    if rep["verdict"] == "block":
        raise CheckFailed("preflight blocked: %s" % rep["blockers"])


def cmd_freeze(a, out: Out) -> None:
    from drdoom import campaign as ms

    t = _task(a)
    d = ms.freeze(t, refreeze=a.refreeze, units=a.units)
    out.emit(d, "已冻结：基线 %s；噪声底 ±%.2f%%（%d 个单元）；契约 %s" % (
        d["baseline"], d["noise_floor"] * 100, d["units"], d["contract_hash"]))


def cmd_lane(a, out: Out) -> None:
    from drdoom import campaign as ms

    t = _task(a)
    if a.action == "new":
        info = ms.lane_new(t, a.name, repos=a.repos.split(",") if a.repos else None, env=_kv(a.env),
                           allowed_env=a.allow_env, overlays=a.overlay, base=a.base, engage=a.engage)
        out.emit(info, "lane %s：worktree %s" % (a.name, info["repos"]))
    elif a.action == "set":
        out.emit(ms.lane_set(t, a.name, env=_kv(a.env) if a.env else None,
                             overlays=a.overlay if a.overlay else None, allowed_env=a.allow_env,
                             engage=a.engage))
    else:
        out.emit({"lanes": ms.lanes(t)})


def cmd_try(a, out: Out) -> None:
    from drdoom import campaign as ms

    t = _task(a)
    d = ms.try_(t, a.lane, a.idea, _ratio(a.expect), no_bench=a.no_bench, quick=a.quick)
    sr = d.get("self_r")
    out.emit(d, "try [%s] %s：%s；自测（未配对，非官方，%s，GPU %s）%s%s" % (
        a.lane, a.idea, d["status"], d.get("bench", "-"), d.get("gpus"),
        util.fmt_pct(sr) if sr else d.get("void_reason") or "",
        "\n警告：%s" % d["warning"] if d.get("warning") else "")
        + ("\n证据：%s" % d["engage_warning"] if d.get("engage_warning") else ""))
    if d["status"] != "ok":
        raise CheckFailed("try failed: %s" % (d.get("void_reason") or d.get("correctness")))


def cmd_run(a, out: Out) -> None:
    from drdoom.lab import lease, runner

    t = _task(a)
    cmd = " ".join(shlex.quote(x) for x in a.cmd) if len(a.cmd) > 1 else (a.cmd[0] if a.cmd else "")
    if not cmd:
        raise DrDoomError("usage: doom run -- <cmd>")
    if a.machine_exclusive:
        pend = t.events.last("decide", pred=lambda e: e["data"].get("gate") == "pmc")
        if not pend and not config.load().get("pmc_auto_approve"):
            if not any(g["data"].get("gate") == "pmc" for g in guard.pending_gates(t)):
                t.events.append("brief", {"text": "整机独占的 PMC/ATT 采集需要确认（gate pmc）", "ask": True,
                                          "gate": "pmc"})
            raise Refused("machine-exclusive (PMC/ATT) runs need approval (gate pmc)")
    pinned = _parse_gpu_list(a.on)
    n = len(pinned) if pinned else (a.gpus if a.gpus is not None else t.cfg["gpu"]["count"])

    def go(ls):
        env = runner.build_env(extra=ls.env() if ls else {})
        gpus = _lease_gpus(ls)
        if gpus and not a.json:
            sys.stdout.write("[doom] lease gpus=%s phys=%s\n" % (
                ",".join(map(str, gpus["indices"])), ",".join(gpus["phys"])))
        return runner.record_run(t, cmd, a.cwd, env, a.timeout or t.cfg["budget"]["timeout_s"], lane=a.lane,
                                 gpus=gpus)

    if n > 0 or a.machine_exclusive:
        with lease.acquire(n, exclusive=True, machine_exclusive=a.machine_exclusive, gpus=pinned or None,
                           gpu_cfg=t.cfg["gpu"], owner=t.id) as ls:
            res = go(ls)
    else:
        res = go(None)
    if not a.json:
        sys.stdout.write(res.output)
    out.emit(dict(res.to_dict(), run_id=getattr(res, "run_id", None), gpus=getattr(res, "gpus", None)), "")
    if not res.ok:
        raise CheckFailed("command failed: rc=%s timed_out=%s" % (res.rc, res.timed_out))


def _parse_gpu_list(spec: Optional[str]) -> List[int]:
    if not spec:
        return []
    try:
        ids = [int(x) for x in spec.split(",") if x.strip()]
    except ValueError:
        raise DrDoomError("--on takes GPU indices like 2,3, got %r" % spec)
    if len(set(ids)) != len(ids) or any(i < 0 for i in ids):
        raise DrDoomError("--on: GPU indices must be distinct and non-negative, got %r" % spec)
    return ids


def _lease_gpus(ls) -> Optional[Dict[str, Any]]:
    if ls is None or not getattr(ls, "indices", None):
        return None
    return {"indices": list(ls.indices), "phys": list(ls.phys)}


def cmd_screen(a, out: Out) -> None:
    """Run one command once per variant per round on a single lease, interleaved, and summarize."""
    from drdoom.lab import lease, runner, screen

    t = _task(a)
    cmd = " ".join(shlex.quote(x) for x in a.cmd) if len(a.cmd) > 1 else (a.cmd[0] if a.cmd else "")
    if not cmd:
        raise DrDoomError("usage: doom screen --variant NAME:K=V,... [--variant ...] -- <cmd>")
    try:
        variants = [screen.parse_variant(v) for v in a.variant or []]
        for r in a.require or []:
            screen.parse_require(r)
    except ValueError as e:
        raise DrDoomError(str(e))
    names = [n for n, _ in variants]
    if len(variants) < 2 or len(set(names)) != len(names):
        raise DrDoomError("screen needs at least two variants with distinct names")
    if a.rounds < 1:
        raise DrDoomError("--rounds must be >= 1")
    metric = a.metric or t.cfg.get("metric", {}).get("name")
    if not metric:
        raise DrDoomError("--metric is required (the task has no metric.name)")
    task_metric = t.cfg.get("metric", {})
    direction = a.direction
    if direction is None:
        if metric != task_metric.get("name"):
            raise DrDoomError("--direction max|min is required when --metric (%s) is not the task metric (%s)"
                              % (metric, task_metric.get("name")))
        direction = task_metric.get("direction", "max")
    envs = dict(variants)
    pinned = _parse_gpu_list(a.on)
    n = len(pinned) if pinned else (a.gpus if a.gpus is not None else t.cfg["gpu"]["count"])
    timeout = a.timeout or t.cfg["budget"]["timeout_s"]
    units: List[Dict[str, Any]] = []
    sid = runner.new_run_id("s")
    plan = screen.schedule(names, a.rounds)
    gpus = None

    def write_summary(complete: bool) -> Dict[str, Any]:
        # Rewritten after every unit: an interrupted screen keeps its finished units.
        s = screen.summarize(units, names, metric, direction, a.require)
        s.update(screen_id=sid, gpus=gpus, rounds=a.rounds, cmd=cmd, units=units, complete=complete,
                 planned_units=len(plan), envs={k: v for k, v in variants})
        util.write_json(t.path("runs", sid + ".json"), s)
        return s

    complete = False
    try:
        with lease.acquire(n, exclusive=True, gpus=pinned or None, gpu_cfg=t.cfg["gpu"], owner=t.id) as ls:
            gpus = _lease_gpus(ls)
            for rnd, name in plan:
                env = runner.build_env(extra=dict(ls.env(), **envs[name]))
                res = runner.record_run(t, cmd, a.cwd, env, timeout, lane=a.lane, tag="screen", gpus=gpus,
                                        extra_meta={"screen": sid, "variant": name, "round": rnd,
                                                    "variant_env": envs[name]})
                vals = screen.unit_values(res.output)
                units.append({"variant": name, "round": rnd, "ok": res.ok, "run_id": res.run_id,
                              "values": vals})
                write_summary(False)
                if not a.json:
                    sys.stdout.write("[doom] screen %s round %d %s: rc=%s %s=%s\n" % (
                        sid, rnd, name, res.rc, metric, vals.get(metric)))
                    sys.stdout.flush()
        complete = True
    finally:
        summary = write_summary(complete)
        if not complete:
            t.events.append("screen", {"screen_id": sid, "metric": metric, "best": None, "gpus": gpus,
                                       "interrupted": True, "units_done": len(units),
                                       "planned_units": len(plan)}, lane=a.lane)
    t.events.append("screen", {"screen_id": sid, "metric": metric, "best": summary["best"], "gpus": gpus,
                               "medians": {k: v["median"] for k, v in summary["variants"].items()}},
                    lane=a.lane)
    out.emit(summary, screen.render(summary))


def cmd_note(a, out: Out) -> None:
    t = _task(a)
    d = {"text": a.text, "kind": a.kind}
    if a.ack:
        d["ack"] = a.ack
        t.events.append("ack", {"steer": a.ack})
    ev = t.events.append("note", d, lane=a.lane)
    out.emit({"seq": ev["seq"]}, "已记录 note #%d" % ev["seq"])


def cmd_brief(a, out: Out) -> None:
    t = _task(a)
    if a.ask and not a.gate:
        raise DrDoomError("--ask needs --gate KEY")
    dl = guard.delegation(t)
    ev = t.events.append("brief", {"text": a.text, "ask": bool(a.ask) and not dl, "gate": a.gate,
                                   "delegated": bool(dl and a.ask)})
    if dl and a.ask:
        t.events.append("decide", {"text": "代决（授权期内按推荐/默认值）", "gate": a.gate, "default": True,
                                   "delegated": True})
    try:
        from drdoom.cockpit import notify

        notify.send("[%s] %s" % (t.id, a.text), config.load().get("notify", {}))
    except Exception:
        pass
    out.emit({"seq": ev["seq"], "delegated": bool(dl and a.ask)})


def cmd_decide(a, out: Out) -> None:
    t = _task(a)
    if not a.quote and not a.default and not a.delegate:
        raise DrDoomError("decide needs the user's words (--quote) or --default / --delegate")
    d: Dict[str, Any] = {"text": a.text, "gate": a.gate, "quote": a.quote, "default": a.default}
    if a.delegate:
        d["delegate_until"] = time.time() + float(a.delegate) * 3600
    ev = t.events.append("decide", d)
    if a.gate == "spec" and t.state() == "spec" and t.kind != "kernel":
        pass
    out.emit({"seq": ev["seq"]})


def cmd_steer(a, out: Out) -> None:
    t = Task(a.task_pos)
    ev = t.events.append("steer", {"text": a.text, "stop": a.stop}, by="user")
    out.emit({"seq": ev["seq"]}, "已留言 #%d%s" % (ev["seq"], "（停止）" if a.stop else ""))


def cmd_resume(a, out: Out) -> None:
    t = _task(a)
    t.events.append("resume", {"why": a.why}, by="user")
    out.emit({"resumed": t.id})


def cmd_await(a, out: Out) -> None:
    t = _task(a)
    pg = guard.pending_gates(t)
    out.emit({"pending": [g["data"] for g in pg]})
    if pg:
        raise Refused("waiting for user on gate(s): %s" % ", ".join(str(g["data"].get("gate")) for g in pg))


def cmd_ms(a, out: Out) -> None:
    from drdoom import campaign as ms

    t = _task(a)
    act = a.ms_action
    if act in ("plan", "bootstrap"):
        d = ms.plan(t, a.title, _ratio(a.expect), category=a.category, lanes_=a.lanes.split(",") if a.lanes else None,
                    basis=a.basis or "", ceiling=_ratio(a.ceiling), bootstrap=act == "bootstrap", force=a.force)
        txt = "已计划 M%d：%s" % (d["n"], a.title)
        if d.get("warnings"):
            txt += "\n警告：" + "；".join(d["warnings"])
        if d.get("gate"):
            txt += "\n计划需要人批准（gate plan）：用 doom brief 转达，答复后 doom decide --gate plan --quote ..."
        from drdoom.cockpit import intent as intent_mod
        from drdoom.cockpit.evolve_cli import recall_text
        from drdoom.evolve import calibrate

        found = _learned(t, "%s %s" % (a.title, a.category or ""), "plan")["cards"]
        d["cards"] = [c["name"] for c in found]
        card_txt = "相关经验卡：\n" + "\n".join(intent_mod.card_lines(found)) if found else ""
        for extra in (calibrate.prior_text(d.get("prior") or {}), recall_text(d.get("recall") or []), card_txt):
            txt += "\n" + extra if extra else ""
        out.emit(d, txt)
    elif act == "prep":
        d = ms.prep(t, a.lane, force=a.force)
        inc = d["inc"]
        out.emit(d, "M%d 官方验收：%s r=%s 噪声 ±%.2f%% 阈值 %.2f%% 符号 %s/%s(k_min %s)%s\nGates：%s\n阻断：%s" % (
            d["n"], inc.get("verdict"), util.fmt_pct(inc.get("r")), (inc.get("noise") or 0) * 100,
            (inc.get("thr") or 0) * 100, inc.get("n_pos"), inc.get("n_blocks"), inc.get("k_min"),
            " strong" if inc.get("strong") else "",
            ", ".join("%s=%s" % (g["gate"], g["result"]) for g in d["gates"]),
            ", ".join("%s=%s" % (g["gate"], g["result"]) for g in d["blocking"]) or "无"))
        pc = inc.get("per_case") or {}
        if len(pc) > 1 and not a.json:
            print("逐 case：" + "，".join("%s %s" % (k.split("/")[0], util.fmt_pct(v.get("r")))
                                         for k, v in sorted(pc.items()) if v.get("r") is not None))
        aa = inc.get("aa")
        if aa and not a.json:
            print("A/A 对照（%d 块）：参考臂与其副本相差中位 %+.2f%%，离散 %.2f%%，最大 %.2f%%（已计入噪声）" % (
                aa["n"], aa["bias"] * 100, aa["spread"] * 100, aa["max_abs"] * 100))
        if inc.get("regress_cases"):
            print("逐 case 回退（close 前需要人决定，gate regress-M%d）：%s" % (d["n"], "，".join(
                "%s %s" % (c["key"].split("/")[0], util.fmt_pct(c["r"])) for c in inc["regress_cases"])))
        from drdoom.judge import verify as verify_mod

        if verify_mod.real_but_small(inc) and not a.json:
            print("提示：" + verify_mod.SMALL_GAIN_HINT)
        sus = next((g for g in d["gates"] if g["gate"] == "suspicion"), None)
        if sus and sus["detail"].get("findings") and not a.json:
            print("可疑迹象（需要独立复核，doom ms review）：")
            for f in sus["detail"]["findings"][:8]:
                if f["kind"] in ("bandwidth", "compute"):
                    print("- %s：%s 隐含 %.3g/s，超过规格峰值 %.3g/s 的 %.2f 倍（数据可能驻留缓存，或工作被跳过）" % (
                        f["kind"], f["key"], f["achieved"], f["peak"], f["ratio"]))
                else:
                    print("- %s：%s:%s `%s`" % (f["kind"], f.get("repo", ""), f["file"], f["line"]))
        wk = next((g for g in d["gates"] if g["gate"] == "work"), None)
        if wk and wk["result"] == "fail" and not a.json:
            print("工作量不守恒：" + "；".join("%s %s 期望 %s 实际 %s" % (m["arm"], m["key"], m["want"], m["got"])
                                           for m in wk["detail"].get("mismatches", [])[:5]))
        if inc.get("verdict") != "accepted":
            raise CheckFailed("milestone not acceptable: verdict %s" % inc.get("verdict"))
        if d["blocking"]:
            raise CheckFailed("verdict accepted but gates block: %s" % ", ".join(
                "%s=%s" % (g["gate"], g["result"]) for g in d["blocking"]))
    elif act == "regate":
        d = ms.regate(t, a.lane, a.n, accuracy=a.accuracy)
        out.emit(d, "M%d gate 重评（单元日志不重测；--accuracy 重跑 accuracy 命令）：%s\n阻断：%s" % (
            d["n"], ", ".join("%s=%s" % (g["gate"], g["result"]) for g in d["gates"]),
            ", ".join("%s=%s" % (g["gate"], g["result"]) for g in d["blocking"]) or "无"))
    elif act == "review":
        out.emit(ms.review(t, a.n, a.reviewer, a.findings or "", a.outcome))
    elif act == "close":
        d = ms.close(t, a.n, a.what, a.why, a.next, terminal=a.terminal, tests=a.tests or "",
                     diff_summary=util.read_text(a.diff_file) if a.diff_file else "")
        out.emit(d, "M%d 已关闭，tag %s（锚定：local；推送后为 external）" % (d["n"], d["tag"]))
    elif act == "push":
        out.emit(ms.push(t, a.n))
    elif act == "drop":
        out.emit(ms.drop(t, a.n, why=getattr(a, "why", "") or ""))
    elif act == "revoke":
        out.emit(ms.revoke(t, remote_ok=a.remote_ok))


def cmd_overlay(a, out: Out) -> None:
    from drdoom.lab import overlay

    t = _task(a)
    if a.action == "apply":
        spec: Dict[str, Any] = {}
        if a.type == "env":
            spec["env"] = _kv(a.env)
        elif a.type == "file-deploy":
            files = []
            for f in a.file or []:
                src, _, rest = f.partition(":")
                target, _, envvar = rest.partition("@")
                files.append({"src": os.path.abspath(src), "target": target, "env_var": envvar or None})
            spec = {"files": files, "in_place": a.in_place}
        elif a.type == "pymod":
            spec = util.read_json(a.spec, {}) if a.spec else {}
        elif a.type == "worktree":
            spec = {"repos": _kv(a.env)}
        m = overlay.create(t, a.name, a.type, spec, lane=a.lane)
        if m.get("in_place"):
            overlay.deploy(t, a.name)
        out.emit(m)
    elif a.action == "drop":
        out.emit(overlay.drop(t, a.name))
    else:
        out.emit({"overlays": overlay.list_overlays(t), "journal": overlay.pending_journal(t)})


def cmd_status(a, out: Out) -> None:
    if not (getattr(a, "task_pos", None) or a.task or os.environ.get("DRDOOM_TASK")) and len(core.list_tasks()) != 1:
        rows = []
        for tid in core.list_tasks():
            t = Task(tid)
            rows.append({"task": tid, "state": t.state(), "liveness": guard.liveness(t)["status"]})
        out.emit({"tasks": rows}, "\n".join("%-28s %-10s %s" % (r["task"], r["state"], r["liveness"]) for r in rows)
                 or "（没有任务）")
        return
    t = _task(a)

    st = status_dict(t)
    if a.handoff:
        try:
            from drdoom.cockpit import revive

            out.emit({"handoff": revive.handoff_text(t)}, revive.handoff_text(t))
            return
        except Exception:
            pass
    util.write_text(t.path("STATUS.md"), _status_md(t, st))
    out.emit(st, _status_md(t, st))


def status_dict(t: Task) -> Dict[str, Any]:
    from drdoom import campaign as ms

    try:
        fr = ms.frozen(t)
    except Refused:
        fr = None
    return {"task": t.id, "kind": t.kind, "state": t.state(), "route": t.route,
            "goal": t.cfg.get("goal"), "frozen": bool(fr),
            "noise_floor": fr.get("noise_floor") if fr else None,
            "milestones": [{k: m.get(k) for k in ("n", "title", "measured_inc", "verdict", "tag", "anchor")}
                           for m in ms.milestones(t)],
            "plan": ms.current_plan(t), "lanes": [l["lane"] for l in ms.lanes(t)],
            "pending_gates": [g["data"] for g in guard.pending_gates(t)],
            "liveness": guard.liveness(t), "budget": guard.budget(t)}


def _status_md(t: Task, st: Dict[str, Any]) -> str:
    lines = ["# %s — %s" % (t.id, st["state"]), "", "目标：%s" % (st["goal"] or ""),
             "噪声底：%s" % ("±%.2f%%" % (st["noise_floor"] * 100) if st["noise_floor"] is not None else "未冻结"),
             "活性：%s；预算：%s" % (st["liveness"]["status"], st["budget"]), "", "## 里程碑"]
    for m in st["milestones"]:
        lines.append("- M%s %s：%s（%s，%s）" % (m["n"], m["title"], util.fmt_pct(m["measured_inc"]),
                                             m["verdict"], m["anchor"]))
    if st["plan"]:
        lines.append("- 计划中 M%s：%s（预期 %s）" % (st["plan"]["n"], st["plan"]["title"], st["plan"].get("expect")))
    if st["pending_gates"]:
        lines += ["", "## 待人回答"] + ["- [%s] %s" % (g.get("gate"), g.get("text")) for g in st["pending_gates"]]
    return "\n".join(lines) + "\n"


def cmd_next(a, out: Out) -> None:
    t = _task(a)
    out.emit(next_action(t))


def next_action(t: Task) -> Dict[str, Any]:
    from drdoom import campaign as ms

    st = t.state()
    rem = guard.reminders(t)
    pend = guard.pending_gates(t)
    blocking = [r for r in rem if "gate" in r or "steer" in r]

    def act(action: str, cmd: str, why: str) -> Dict[str, Any]:
        return {"state": st, "action": action, "cmd": cmd, "why": why, "blocking_reminders": blocking}

    must_settle = (t.cfg.get("evolve") or {}).get("settle_lessons", True)
    lessons = _open_lessons(t) if must_settle and (st == "done" or t.stopped() or _finished(t)) else 0
    if lessons:
        return act("settle_lessons", "doom evolve distill -t %s" % t.id,
                   "%d lesson(s) of this task are not settled: write a card, reject, or grade the cards used" % lessons)
    if st == "done":
        return act("done", "", "nothing left to do")
    if t.stopped():
        return act("wrap_up", "doom report --done", "task stopped by user")
    if _finished(t):
        return act("wrap_up", "doom learn && doom report --done", "last milestone was closed as terminal")
    if pend:
        return act("await_user", "doom await", "unanswered gate(s): %s" % [g["data"].get("gate") for g in pend])
    if not t.events.last("decide", pred=lambda e: e["data"].get("gate") == "spec") and t.cfg["gates"]["spec"] == "ask":
        return act("spec_gate", 'doom brief "<一次问齐的需求>" --ask --gate spec', "spec not confirmed")
    if not t.cfg["commands"].get("bench") and not t.events.last("freeze"):
        return act("write_bench", 'doom set commands.bench="<cmd>" --why "..."',
                   "no bench command yet: write one that prints DD_METRIC lines (skill drdoom-measure)")
    if st == "spec":
        return act("preflight" if t.kind != "kernel" else "freeze",
                   "doom preflight" if t.kind != "kernel" else "doom freeze", "start")
    if st == "preflight":
        return act("freeze", "doom freeze", "baseline not frozen")
    if t.events.last("freeze") and not ms.milestones(t) and (t.cfg.get("survey") or {}).get("required", True):
        from drdoom.recon import survey as survey_mod

        sv = survey_mod.status(t)
        if not sv["done"]:
            return act("survey", 'doom survey [--query <terms>]; then doom note --kind survey "..."', sv["reason"])
    if st in ("freeze", "reprofile") and t.route == "auto" and t.kind != "kernel":
        return act("profile", "doom profile --trace <files> && doom analyze && doom triage", "auto route: profile next")
    if st == "profile":
        return act("analyze", "doom analyze", "profile captured")
    if st == "analyze":
        return act("triage", "doom triage", "signals ready")
    pl = ms.current_plan(t)
    if not pl:
        return act("plan", 'doom ms plan "<title>" --expect <gain> --lanes <lane>', "no open milestone plan")
    if not ms.lanes(t):
        return act("lane", "doom lane new <name>", "no lane yet")
    prep = ms.last_prep(t, pl["n"])
    if not prep:
        return act("try_or_prep", "doom try --lane <L> --idea ... ; then doom ms prep --lane <L>",
                   "M%d planned, not verified" % pl["n"])
    if prep["inc"].get("verdict") != "accepted":
        from drdoom.judge import verify as verify_mod

        if verify_mod.real_but_small(prep["inc"]):
            return act("combine_or_drop", 'doom ms drop --why "..."  # keep the lane, stack it with the next change',
                       verify_mod.SMALL_GAIN_HINT)
        return act("iterate", "doom try --lane <L> ...", "last verdict %s" % prep["inc"].get("verdict"))
    if any(g["gate"] == "review" for g in prep["gates"]):
        return act("review", "doom ms review --n %d --outcome ..." % pl["n"], "gain far above prediction")
    return act("close", 'doom ms close --what ... --why ... --next "..."', "M%d accepted" % pl["n"])


def _finished(t: Task) -> bool:
    from drdoom import campaign as ms

    m = ms.milestones(t)
    return bool(m and m[-1].get("terminal")) and not ms.current_plan(t)


def cmd_audit(a, out: Out) -> None:
    from drdoom.judge import audit

    t = _task(a)
    ok, problems = audit.audit(t)
    out.emit({"ok": ok, "problems": problems}, "审计%s%s" % ("通过" if ok else "失败：\n- ", "\n- ".join(problems)))
    if not ok:
        raise CheckFailed("audit failed")


def cmd_report(a, out: Out) -> None:
    from drdoom.judge import audit

    t = _task(a)
    try:
        from drdoom.ship import final
    except ImportError as e:
        raise DrDoomError("report module unavailable: %s" % e)
    n = _open_lessons(t) if a.done and (t.cfg.get("evolve") or {}).get("settle_lessons", True) else 0
    if n and not a.defer_lessons:
        raise Refused("%d lesson(s) of this task are not settled, so the next task would start without them: "
                      "doom evolve distill -t %s, then resolve each; or --defer-lessons \"<why>\"" % (n, t.id))
    if n:
        t.events.append("evolve.defer", {"open": n, "why": a.defer_lessons})
    if a.done and t.state() != "done":
        t.advance("report", "final report", force=True)
        t.advance("done", "report --done", force=True)
    path = final.write(t, done=a.done, audit_fn=audit.audit)
    t.events.append("report", {"path": path, "done": a.done})
    out.emit({"path": path, "open_lessons": _open_lessons(t)}, "报告：%s%s" % (path, _lessons_text(t)))


def _open_lessons(t: Task) -> int:
    from drdoom.evolve import distill
    from drdoom.recon import kb

    h = {"id": t.id, "cfg": t.cfg, "events": t.events.read()}
    return len(distill.pending(h, kb.load_cards())) + len(distill.ungraded_cards(h))


def _lessons_text(t: Task) -> str:
    n = _open_lessons(t)
    return "\n还有 %d 条经验没有处理：doom evolve distill -t %s" % (n, t.id) if n else ""


def cmd_learn(a, out: Out) -> None:
    from drdoom.ship import learn

    t = _task(a)
    if a.check:
        p = a.file or learn.narrative_path(t, a.round)
        viol = learn.check_file(p)
        out.emit({"violations": viol}, "叙述检查：%s" % ("通过" if not viol else "\n- " + "\n- ".join(map(str, viol))))
        if viol:
            raise CheckFailed("narrative violations")
        return
    path = learn.write(t, round_k=a.round)
    t.events.append("learn", {"round": a.round, "path": path})
    out.emit({"path": path, "open_lessons": _open_lessons(t)}, "学习报告：%s%s" % (path, _lessons_text(t)))


def cmd_profile(a, out: Out) -> None:
    import shutil

    t = _task(a)
    d = t.mkdir("profile", time.strftime("%Y%m%d-%H%M%S"))
    kept = []
    for p in a.trace or []:
        dst = os.path.join(d, os.path.basename(p))
        if a.copy:
            shutil.copy2(p, dst)
        else:
            os.symlink(os.path.abspath(p), dst)
        kept.append({"path": dst, "hash": util.sha256_file(p), "bytes": os.path.getsize(p)})
    data = {"dir": d, "traces": kept, "kind": a.kind, "inflation": a.inflation}
    t.events.append("profile", data)
    if t.state() in ("freeze", "reprofile", "loop"):
        try:
            t.advance("profile" if t.state() == "freeze" else "reprofile", "profile captured")
        except Refused:
            pass
    out.emit(data)


def cmd_analyze(a, out: Out) -> None:
    from drdoom.recon.hw import table as hwt
    from drdoom.recon.profile import load as pload
    from drdoom.recon.triage import analyzers

    t = _task(a)
    paths = a.trace
    if not paths:
        ev = t.events.last("profile")
        if not ev:
            raise DrDoomError("no profile registered (doom profile --trace ...)")
        paths = [x["path"] for x in ev["data"]["traces"]]
    trace = pload.load_any(paths)
    rep = util.read_json(t.path("env_report.json"), {}) or {}
    hw = hwt.lookup(a.gpu or t.cfg.get("hw", {}).get("gpu") or _env_gpu(t), cu=rep.get("physical_cu_count"))
    sig = analyzers.analyze(trace, hw=hw)
    p = t.path("triage", "signals-%s.json" % time.strftime("%Y%m%d-%H%M%S"))
    util.write_json(p, sig)
    topn = sig.get("per_call") or sig.get("topN")
    if topn:
        util.write_json(t.path("triage", "profile_topN.json"), topn)
    tl = _timeline(trace, sig)
    if tl:
        k = len(t.events.filter("learn")) + 1
        util.write_json(t.path("profile", "timeline-R%d.json" % k), {"step": tl})
    t.events.append("analyze", {"signals_path": p, "traces": paths, "limitations": sig.get("limitations", [])})
    if t.state() in ("profile", "reprofile"):
        try:
            t.advance("analyze", "signals computed")
        except Refused:
            pass
    out.emit({"signals_path": p, "limitations": sig.get("limitations", [])})


def _timeline(trace, sig: Dict[str, Any], max_per_stream: int = 400) -> List[Dict[str, Any]]:
    """Rows per stream of a representative (median-length) step on the lowest rank, for the LEARN chart."""
    phase = sig.get("phase")
    evs = [e for e in trace.events if e.cat in ("kernel", "memcpy", "comm") and e.step_id is not None
           and (phase in (None, "all") or e.phase == phase)]
    if not evs:
        return []
    rank = min(e.rank for e in evs)
    by_step: Dict[Any, List[Any]] = {}
    for e in evs:
        if e.rank == rank:
            by_step.setdefault(e.step_id, []).append(e)
    spans = sorted((max(x.ts_us + x.dur_us for x in v) - min(x.ts_us for x in v), k) for k, v in by_step.items())
    sid = spans[len(spans) // 2][1]
    step = by_step[sid]
    t0 = min(e.ts_us for e in step)
    rows: Dict[str, List[Any]] = {}
    for e in sorted(step, key=lambda e: e.ts_us):
        r = rows.setdefault("stream %s" % e.stream, [])
        if len(r) < max_per_stream:
            r.append([round(e.ts_us - t0, 3), round(e.dur_us, 3), e.name[:60], e.cat])
    return [{"stream": k, "intervals": v} for k, v in sorted(rows.items())]


def _env_gpu(t: Task) -> str:
    rep = util.read_json(t.path("env_report.json"), {}) or {}
    name = rep.get("device_name")
    return name if isinstance(name, str) else (rep.get("gfx") if isinstance(rep.get("gfx"), str) else "")


def cmd_triage(a, out: Out) -> None:
    from drdoom.recon.triage import ladder, render, rules

    t = _task(a)
    ev = t.events.last("analyze")
    if not ev:
        raise DrDoomError("run doom analyze first")
    sig = util.read_json(ev["data"]["signals_path"])
    try:
        from drdoom import campaign as ms

        nf = ms.frozen(t).get("noise_floor") or 0.0
    except Refused:
        nf = 0.0
    ctx = {"noise_floor": nf, "target_gain": t.cfg["metric"]["target"] - 1.0,
           "serving_sweep": util.read_json(a.sweep, None) if a.sweep else None}
    cands = rules.evaluate(sig, ctx)
    rank = ladder.rank(cands, target_gain=ctx["target_gain"])
    md = render.triage_md(sig, cands, rank, ctx)
    byid = {c.get("id"): c for c in cands}
    top = [byid.get(i, {}).get("category", i) for i in (rank.get("by_ladder") or [])[:5]]
    p = t.path("triage", "triage.md")
    util.write_text(p, md)
    cp = t.path("triage", "candidates.json")
    util.write_json(cp, {"candidates": cands, "ranking": rank})
    below = bool((rank.get("gate") or {}).get("hard_gate"))
    t.events.append("triage", {"path": p, "candidates_path": cp, "gate_below_target": below, "top": top,
                               "soft_warning": bool((rank.get("gate") or {}).get("soft_warning"))})
    if below:
        t.events.append("brief", {"text": "所有可证明的收益上限之和低于目标，是否调整目标？（gate ceiling）",
                                  "ask": True, "gate": "ceiling"})
    if t.state() == "analyze":
        try:
            t.advance("triage", "triage done")
        except Refused:
            pass
    out.emit({"triage_md": p, "top": top, "gate_below_target": below}, md)


def _accepts_ctx(fn) -> bool:
    import inspect

    try:
        return len(inspect.signature(fn).parameters) >= 2
    except (TypeError, ValueError):
        return False


def cmd_extract(a, out: Out) -> None:
    """Create an immutable child kernel task from captured shapes / reference I/O."""
    parent = _task(a)
    cfg = {"goal": a.goal or "kernel sub-task of %s" % parent.id, "kind": "kernel", "parent": parent.id,
           "metric": {"level": "kernel", "name": a.metric or "latency_us", "direction": "min",
                      "target": parent.cfg["metric"]["target"]},
           "repos": [{"path": os.path.abspath(p), "role": "target"} for p in (a.repo or [])] or
           [dict(r) for r in parent.cfg["repos"] if r["role"] == "target"],
           "commands": {"bench": a.bench, "correctness": a.correctness or ""},
           "gpu": {"count": a.gpus if a.gpus is not None else 1},
           "gates": {"spec": "notify", "plan": "notify",
                     "engage": {"level": "observed", "log_patterns": a.engage or []}}}
    if a.shapes:
        cfg["workload"] = {"shapes_file": os.path.abspath(a.shapes), "shapes_hash": util.sha256_file(a.shapes)}
    child = Task.create(a.child, cfg)
    parent.events.append("extract", {"child": child.id, "shapes": cfg.get("workload"), "bench": a.bench})
    learned = _learned(child, child.cfg.get("goal") or a.child, "extract")
    out.emit({"child": child.id, "dir": child.dir, "learned": learned},
             "已抽出子任务 %s；子任务完成后，在父任务里 doom lane new <lane>，把子任务的提交（tag %s-M<n>）"
             " cherry-pick 进该 lane 的 worktree，再按父任务的主验收层级重新验收" % (child.id, child.id) + _learned_text(learned))


def cmd_prompt(a, out: Out) -> None:
    """One-sentence optimization request -> draft task + one spec gate (+ optional agent launch)."""
    from drdoom.cockpit import intent as intent_mod
    from drdoom.cockpit import runtime as rt

    text = " ".join(a.text).strip()
    if not text:
        raise DrDoomError('usage: doom prompt "<一句话优化目标>"')
    skills_dir = os.path.join(util.REPO_ROOT, "skills")
    existing = a.task
    result: Dict[str, Any] = {}
    if existing:
        # follow-up instruction for an existing task: recorded as a steer the agent must acknowledge
        t = Task(existing)
        ev = t.events.append("steer", {"text": text, "stop": False, "via": "prompt"}, by="user")
        result.update(task=t.id, follow_up=True, steer_seq=ev["seq"])
        prompt_text = intent_mod.orchestrator_prompt(t.id, text, skills_dir, follow_up=True)
        txt = "已把追加指令记为 steer #%d（agent 必须 note --ack）" % ev["seq"]
    else:
        it = intent_mod.parse(text)
        cfg, qs = intent_mod.draft_config(it, a.repo)
        tid = a.id or intent_mod.task_id(it)
        learned = _learned(None, text, "spec", intent=it, cfg=cfg)
        related = learned["cards"]
        spec = intent_mod.spec_text(it, cfg, qs, related) + _learned_text(learned, cards=False)
        result.update(related=[h["name"] for h in related])
        result.update(task=tid, intent={k: v for k, v in it.items() if k != "evidence"},
                      evidence=it.get("evidence"), questions=qs, config=cfg)
        if a.dry_run and not a.run:
            out.emit(result, spec + "\n\n（--dry-run：没有创建任务）")
            return
        if a.dry_run:
            t = None
        else:
            t = Task.create(tid, cfg)
            util.write_json(t.path("notes", "intent.json"), result)
            util.write_text(t.path("SPEC.md"), _spec_md(t) + "\n## doom prompt 解析\n\n" + spec + "\n")
            t.events.append("intent", {"text": text, "parsed": result["intent"], "questions": qs})
            if related:
                t.events.append("kb.suggested", {"step": "spec", "cards": result["related"]})
            t.events.append("brief", {"text": spec, "ask": True, "gate": "spec"})
            if a.yes:
                t.events.append("decide", {"text": "用户用 --yes 接受全部推荐答案", "gate": "spec",
                                           "quote": text, "default": True})
        prompt_text = intent_mod.orchestrator_prompt(tid, text, skills_dir)
        txt = spec + ("\n\n已创建任务 %s；%s" % (tid, "已按推荐答案确认 spec（--yes）" if a.yes else
                                                 "请回答上面的问题：doom decide \"<答复>\" --gate spec --quote \"<原话>\" -t %s"
                                                 % tid) if not a.dry_run else "")
    if a.run:
        runtime = rt.resolve(a.runtime, config.load())
        cmd = rt.command(runtime, prompt_text, config.load(), model=a.model)
        result.update(runtime=runtime, agent_cmd=cmd)
        if a.dry_run:
            txt += "\n\n将启动（--dry-run 未执行）：%s" % " ".join(shlex.quote(c) for c in cmd)
        else:
            from drdoom.cockpit import revive

            t = Task(result["task"])
            log = t.path("notes", "agent-%s.log" % time.strftime("%Y%m%d-%H%M%S"))
            env_cwd = a.cwd or (t.cfg["repos"][0]["path"] if t.cfg["repos"] else t.dir)
            os.environ["DRDOOM_TASK"] = t.id
            if a.foreground:
                import subprocess

                rc = subprocess.call(cmd, cwd=env_cwd)
                result.update(agent_rc=rc)
                txt += "\n\nagent 已退出（rc=%s）" % rc
            else:
                info = revive.default_runner(cmd, env_cwd, log)
                result.update(agent_pid=info.get("pid"), agent_log=log)
                txt += "\n\n已在后台启动 %s agent（pid %s），日志：%s\n查看进度：doom status -t %s；看板：doom serve" % (
                    runtime, info.get("pid"), log, t.id)
            t.events.append("agent.launch", {"runtime": runtime, "cmd": cmd[:2] + ["<prompt>"] + cmd[3:],
                                             "pid": result.get("agent_pid"), "log": result.get("agent_log"),
                                             "foreground": bool(a.foreground)})
    out.emit(result, txt)


def cmd_hw(a, out: Out) -> None:
    from drdoom.recon.hw import table as hwt

    if a.action == "calibrate":
        from drdoom.recon.hw import calibrate

        res = calibrate.run(device_index=a.device, quick=not a.full)
        if res.get("ok"):
            name = hwt.canonical_name(res.get("device_name"), res.get("cu")) or res.get("device_name")
            res["saved_to"] = hwt.save_calibration(name, res)
            res["saved_as"] = name
        out.emit(res)
    elif a.action == "isa":
        from drdoom.recon.hw import isa

        if not a.paths:
            raise DrDoomError("doom hw isa <code object | FlyDSL cache dir | ...> [--kernel <substr>]")
        seen = isa.fingerprint(a.paths, a.kernel or "")
        text = "\n".join(isa.lines(seen)) or "（没有找到 AMDGPU code object）"
        if a.hist:
            for name, st in sorted(seen.items()):
                top = sorted(st.get("hist", {}).items(), key=lambda kv: -kv[1])[:24]
                text += "\n%s: %s" % (name, " ".join("%s:%d" % kv for kv in top))
        out.emit({"kernels": seen}, text)
    else:
        out.emit(hwt.lookup(a.gpu) if a.gpu else hwt.GPUS)


def cmd_lease(a, out: Out) -> None:
    from drdoom.lab import lease

    if a.action == "release":
        out.emit({"dropped": lease.release_stale()})
    else:
        out.emit(lease.status())


def cmd_survey(a, out: Out) -> None:
    from drdoom.recon import survey

    t = _task(a)
    if a.skip:
        if not a.why:
            raise Refused("--skip needs --why (e.g. the target is new code with no community counterpart)")
        t.events.append("survey", {"skipped": True, "why": a.why})
        out.emit({"skipped": True, "why": a.why}, "复用调研已跳过：%s" % a.why)
        return
    try:
        sources = [survey.parse_source(s) for s in a.source] if a.source else None
    except ValueError as e:
        raise Refused(str(e))
    try:
        t.advance("survey", "doom survey")
    except Refused:
        pass
    d = survey.run(t, query=a.query or None, sources=sources, refresh=a.refresh, limit=a.limit)
    lines = ["复用调研（检索词：%s）：%s" % (", ".join(d["terms"]) or "无", d["report"])]
    for r in d["rows"]:
        lines.append("- %s %s：%s" % (r["name"], (r["commit"] or "")[:10] or r["status"],
                                      "；".join("%s（%s）" % (h["file"], ",".join(h["terms"])) for h in r["hits"][:5])
                                      or "没有命中"))
    lines.append('下一步：读命中的实现，用 doom note --kind survey "<直接复用 / 参考改写 / 没有可用实现：原因>" 记录结论')
    out.emit({k: v for k, v in d.items() if k != "rows"}, "\n".join(lines))


def cmd_kb(a, out: Out) -> None:
    from drdoom.recon import kb

    root = a.dir or kb.kb_root()
    if a.action == "check":
        viol = kb.check(root)
        out.emit({"violations": viol}, "kb check：%s" % ("通过" if not viol else "\n- " + "\n- ".join(map(str, viol))))
        if viol:
            raise CheckFailed("kb check failed")
    elif a.action == "search":
        out.emit({"hits": kb.search(root, " ".join(a.query))})
    elif a.action == "new":
        out.emit({"path": kb.new(root, a.query[0] if a.query else "new-card", kind=a.kind or "technique")})
    elif a.action in ("attest", "retract"):
        if not a.query:
            raise DrDoomError("doom kb %s <card> ..." % a.action)
        try:
            if a.action == "attest":
                if not a.outcome:
                    raise ValueError("--outcome confirm|refute|misleading|not-applicable is required")
                res = kb.attest(root, a.query[0], a.outcome, a.note, task=a.task or os.environ.get("DRDOOM_TASK", ""))
            else:
                res = kb.retract(root, a.query[0], a.why)
        except (ValueError, FileNotFoundError) as e:
            raise Refused(str(e))
        tid = a.task or os.environ.get("DRDOOM_TASK")
        if tid:
            Task(tid).events.append("kb." + a.action, res)
        kb.write_index_file(root)
        res["skills_changed"] = kb.sync_skills(root)
        out.emit(res, "%s %s：%s" % (a.action, res["card"], res.get("retracted") or
                                      "%s，现在 %s" % (res["outcome"], "★" * res["stars"] or "已作废")))
    else:
        if not a.query:
            ok = [c for c in kb.load_cards(root) if not kb.promotable(c["meta"])]
            out.emit({"eligible": [{"card": c["file"], "skill": c["meta"].get("promoted")} for c in ok]}, "\n".join(
                "- %s：%s" % (c["file"], "已在 " + c["meta"]["promoted"] if c["meta"].get("promoted") else "可以进 skill")
                for c in ok) or "没有够格的卡（需要 2 次独立验证、没有反例）")
            return
        try:
            res = kb.promote(root, a.query[0], a.skill)
        except (ValueError, FileNotFoundError) as e:
            raise Refused(str(e))
        kb.write_index_file(root)
        out.emit(res, "%s 已进入 %s。让 agent 用上新版 skill：doom install-skills" % (res["card"], res["skill"]))


def cmd_serve(a, out: Out) -> None:
    from drdoom.cockpit import serve

    srv = serve.make_server(a.host, a.port)
    print("doom dashboard: http://%s:%d/" % (a.host, srv.server_address[1]))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def cmd_notify(a, out: Out) -> None:
    from drdoom.cockpit import notify

    cfg = dict(config.load().get("notify", {}))
    if a.dry_run:
        cfg["dry_run"] = True
    out.emit({"result": notify.send(" ".join(a.text), cfg)})


def cmd_watch(a, out: Out) -> None:
    from drdoom.cockpit import notify

    out.emit({"result": notify.watch(core.list_tasks(), interval=a.interval, once=a.once)})


def cmd_revive(a, out: Out) -> None:
    from drdoom.cockpit import revive

    t = Task(a.task_pos)
    fn = revive.tick if a.action == "check" else getattr(revive, a.action)
    out.emit(fn(t.id))


def cmd_install_skills(a, out: Out) -> None:
    from drdoom.cockpit.runtime import install as rt_install

    src = os.path.join(util.REPO_ROOT, "skills")
    runtimes = ["claude", "copilot"] if a.runtime == "both" else [a.runtime]
    from drdoom.cockpit.runtime import install_commands

    scope = "project" if a.project else "user"
    res = [rt_install(src, r, scope, project_root=a.project, dry_run=a.dry_run) for r in runtimes]
    cmds = [install_commands(os.path.join(os.path.dirname(src), "commands"), r, scope, project_root=a.project,
                             dry_run=a.dry_run) for r in runtimes]
    lines = ["%s：%d 个 skill → %s" % (r, len(x), os.path.dirname(x[0]["dst"]) if x else "-")
             for r, x in zip(runtimes, res)]
    lines += ["%s：/drdoom 命令 %s" % (c["runtime"], c.get("dst") or "跳过（%s）" % c.get("reason"))
              for x in cmds for c in x]
    out.emit({"installed": res, "commands": cmds}, "\n".join(lines))


def cmd_selftest(a, out: Out) -> None:
    import unittest

    root = util.REPO_ROOT
    suite = unittest.defaultTestLoader.discover(os.path.join(root, "tests"), pattern=a.pattern,
                                                top_level_dir=root)
    r = unittest.TextTestRunner(verbosity=1 if not a.verbose else 2).run(suite)
    out.emit({"ran": r.testsRun, "failures": len(r.failures), "errors": len(r.errors),
              "skipped": len(r.skipped)}, "")
    if not r.wasSuccessful():
        raise CheckFailed("selftest failed")


# --------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-t", "--task", help="task id (or DRDOOM_TASK)")
    common.add_argument("--json", action="store_true", help="machine-readable output")
    p = argparse.ArgumentParser(prog="doom", description="DrDoom: long-horizon GPU inference perf harness")
    p.add_argument("--version", action="version", version="doom " + __version__)
    sub = p.add_subparsers(dest="command", metavar="<command>")

    def add(name: str, fn, help_: str, **kw) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, parents=[common], help=help_, **kw)
        sp.set_defaults(fn=fn)
        return sp

    s = add("new", cmd_new, "create a task")
    s.add_argument("id")
    s.add_argument("--repo", action="append", help="path[:target|dep], repeatable or comma separated")
    s.add_argument("--goal")
    s.add_argument("--target", help="e.g. 15%% or 1.15x")
    s.add_argument("--kind", choices=schema.KINDS)
    s.add_argument("--level", choices=schema.LEVELS)
    s.add_argument("--metric")
    s.add_argument("--direction", choices=("min", "max"))
    s.add_argument("--bench")
    s.add_argument("--correctness")
    s.add_argument("--parity")
    s.add_argument("--canary")
    s.add_argument("--gpus", type=int)
    s.add_argument("--category", choices=schema.CATEGORIES)
    s.add_argument("--route", choices=("auto", "manual"))
    s.add_argument("--parent")
    s.add_argument("--from-json")

    s = add("set", cmd_set, "change task.json fields (recorded)")
    s.add_argument("pairs", nargs="+")
    s.add_argument("--why")
    s.add_argument("--refreeze-ok", action="store_true")

    s = add("config", cmd_config, "show / change global config")
    s.add_argument("pairs", nargs="*")

    add("preflight", cmd_preflight, "write env_report.json")
    s = add("freeze", cmd_freeze, "freeze baseline, oracle and noise floor")
    s.add_argument("--refreeze", action="store_true")
    s.add_argument("--units", type=int)

    s = add("lane", cmd_lane, "lanes (worktree sets)")
    s.add_argument("action", choices=("new", "set", "list"))
    s.add_argument("name", nargs="?")
    s.add_argument("--repos")
    s.add_argument("--env", action="append")
    s.add_argument("--allow-env", action="append")
    s.add_argument("--overlay", action="append")
    s.add_argument("--base", choices=("latest", "baseline"), default="latest")
    s.add_argument("--engage", action="append", help="lane-specific engagement evidence regex")

    s = add("try", cmd_try, "self-test an idea on a lane (unpaired)")
    s.add_argument("--lane", required=True)
    s.add_argument("--idea", required=True)
    s.add_argument("--expect")
    s.add_argument("--no-bench", action="store_true")
    s.add_argument("--quick", action="store_true")

    s = add("run", cmd_run, "run a recorded diagnostic command")
    s.add_argument("--machine-exclusive", action="store_true")
    s.add_argument("--gpus", type=int)
    s.add_argument("--on", help="lease exactly these GPU indices, e.g. 2,3")
    s.add_argument("--lane")
    s.add_argument("--cwd")
    s.add_argument("--timeout", type=float)
    s.add_argument("cmd", nargs=argparse.REMAINDER)

    s = add("screen", cmd_screen, "same-lease interleaved screen of env variants (diagnostic)")
    s.add_argument("--variant", action="append", help="NAME:K=V,K2=V2 (repeat; the first is the reference)")
    s.add_argument("--rounds", type=int, default=1, help="rounds; odd rounds run the variants in reverse")
    s.add_argument("--metric", help="primary metric key (default: the task metric)")
    s.add_argument("--direction", choices=("max", "min"))
    s.add_argument("--require", action="append", help="constraint on the variant median, e.g. mean_tpot_ms<=21")
    s.add_argument("--gpus", type=int)
    s.add_argument("--on", help="lease exactly these GPU indices, e.g. 2,3")
    s.add_argument("--lane")
    s.add_argument("--cwd")
    s.add_argument("--timeout", type=float, help="per unit")
    s.add_argument("cmd", nargs=argparse.REMAINDER)

    s = add("note", cmd_note, "record a note")
    s.add_argument("text")
    s.add_argument("--kind", default="finding",
                   choices=("finding", "deadend", "survey", "plan", "summary", "lesson"))
    s.add_argument("--ack", type=int)
    s.add_argument("--lane")

    s = add("brief", cmd_brief, "report to the user (optionally ask)")
    s.add_argument("text")
    s.add_argument("--ask", action="store_true")
    s.add_argument("--gate")

    s = add("decide", cmd_decide, "record the user's decision")
    s.add_argument("text")
    s.add_argument("--gate", required=True)
    s.add_argument("--quote")
    s.add_argument("--default", action="store_true")
    s.add_argument("--delegate", help="hours of delegation")

    s = add("steer", cmd_steer, "leave a message for the agent")
    s.add_argument("task_pos", metavar="task")
    s.add_argument("text")
    s.add_argument("--stop", action="store_true")
    s = add("resume", cmd_resume, "resume a stopped task")
    s.add_argument("--why", default="")
    add("await", cmd_await, "list pending gates (exit 3 if any)")

    s = add("ms", cmd_ms, "milestones")
    msub = s.add_subparsers(dest="ms_action", metavar="<action>")
    for name, hlp in (("plan", "pre-register a milestone: title, expected gain, category, lanes"),
                      ("bootstrap", "plan a milestone that is closed without an A/B (verdict bootstrap)")):
        m = msub.add_parser(name, parents=[common], help=hlp)
        m.add_argument("title")
        m.add_argument("--expect")
        m.add_argument("--category", choices=schema.CATEGORIES)
        m.add_argument("--lanes")
        m.add_argument("--basis")
        m.add_argument("--ceiling")
        m.add_argument("--force", action="store_true")
    m = msub.add_parser("prep", parents=[common], help="run the paired A/B and gates for a planned lane")
    m.add_argument("--lane", required=True)
    m.add_argument("--force", action="store_true")
    m = msub.add_parser("regate", parents=[common],
                        help="re-derive engagement/work gates from the recorded unit logs (no new samples)")
    m.add_argument("--lane", required=True)
    m.add_argument("--n", type=int)
    m.add_argument("--accuracy", action="store_true",
                   help="also re-run commands.accuracy on a fresh arm at the verified candidate commits")
    m = msub.add_parser("review", parents=[common], help="record the independent review of a prepared milestone")
    m.add_argument("--n", type=int, required=True)
    m.add_argument("--reviewer", default="reviewer")
    m.add_argument("--findings")
    m.add_argument("--outcome", choices=("second-order", "confirmed", "corrupt", "measurement"))
    m = msub.add_parser("close", parents=[common], help="accept a reviewed milestone (local tag)")
    m.add_argument("--n", type=int)
    m.add_argument("--what", required=True)
    m.add_argument("--why", required=True)
    m.add_argument("--next")
    m.add_argument("--terminal", action="store_true")
    m.add_argument("--tests")
    m.add_argument("--diff-file")
    for name, hlp in (("push", "push a closed milestone to its remote"), ("drop", "abandon the open milestone plan")):
        m = msub.add_parser(name, parents=[common], help=hlp)
        m.add_argument("--n", type=int)
        if name == "drop":
            m.add_argument("--why", default="", help="reason (shown in the report)")
    m = msub.add_parser("revoke", parents=[common], help="undo the last closed milestone (delete its tag, reset the milestone branch)")
    m.add_argument("--remote-ok", action="store_true")

    s = add("overlay", cmd_overlay, "revertible overlays")
    s.add_argument("action", choices=("apply", "drop", "status"))
    s.add_argument("name", nargs="?")
    s.add_argument("--type", choices=("env", "pymod", "file-deploy", "worktree"), default="env")
    s.add_argument("--env", action="append", help="KEY=VALUE (env) or repo=path (worktree)")
    s.add_argument("--file", action="append", help="src[:target][@ENV_VAR]")
    s.add_argument("--in-place", action="store_true")
    s.add_argument("--spec", help="pymod manifest json")
    s.add_argument("--lane")

    s = add("status", cmd_status, "task status")
    s.add_argument("task_pos", nargs="?", metavar="task")
    s.add_argument("--handoff", action="store_true")
    s = add("next", cmd_next, "what must happen next (machine readable)")
    s.add_argument("task_pos", nargs="?", metavar="task")
    add("audit", cmd_audit, "verify hash chain and recompute all verdicts")
    s = add("report", cmd_report, "final report")
    s.add_argument("--done", action="store_true")
    s.add_argument("--defer-lessons", metavar="WHY", default="", help="finish although lessons are not settled")
    s = add("learn", cmd_learn, "stage learning report")
    s.add_argument("--round", type=int, default=None)
    s.add_argument("--check", action="store_true")
    s.add_argument("--file")

    s = add("profile", cmd_profile, "register profile traces")
    s.add_argument("--trace", action="append")
    s.add_argument("--kind", choices=("formal", "mapping"), default="formal")
    s.add_argument("--inflation", type=float)
    s.add_argument("--copy", action="store_true")
    s = add("analyze", cmd_analyze, "compute signals from traces")
    s.add_argument("--trace", action="append")
    s.add_argument("--gpu")
    s = add("triage", cmd_triage, "signals -> ranked optimization categories")
    s.add_argument("--sweep", help="serving sweep json for R7")

    s = add("extract", cmd_extract, "extract a kernel child task")
    s.add_argument("child")
    s.add_argument("--bench", required=True)
    s.add_argument("--correctness")
    s.add_argument("--repo", action="append")
    s.add_argument("--shapes")
    s.add_argument("--goal")
    s.add_argument("--metric")
    s.add_argument("--gpus", type=int)
    s.add_argument("--engage", action="append")

    s = add("prompt", cmd_prompt, "one-sentence optimization request -> task + spec gate (+ agent)",
            formatter_class=argparse.RawDescriptionHelpFormatter, epilog=PROMPT_EPILOG)
    s.add_argument("text", nargs="+", help="一句话优化目标；对已有任务（-t）则是追加指令")
    s.add_argument("--id", help="task id (default: derived from model + metric + time)")
    s.add_argument("--repo", action="append", help="target repo path (repeatable); paths in the text are also used")
    s.add_argument("--yes", action="store_true", help="accept all recommended answers for the spec gate")
    s.add_argument("--run", action="store_true", help="launch an agent (Claude Code / Copilot) to drive the task")
    s.add_argument("--runtime", choices=("auto", "claude", "copilot"), default="auto")
    s.add_argument("--model", help="agent model override")
    s.add_argument("--foreground", action="store_true", help="run the agent in this terminal")
    s.add_argument("--cwd", help="agent working directory (default: first target repo)")
    s.add_argument("--dry-run", action="store_true", help="only show the parse / agent command")

    s = add("hw", cmd_hw, "hardware table / calibration")
    s.add_argument("action", choices=("show", "calibrate", "isa"))
    s.add_argument("paths", nargs="*", help="isa: code objects, FlyDSL cache pickles / dirs, MLIR text")
    s.add_argument("--kernel", help="isa: kernel-name substring")
    s.add_argument("--hist", action="store_true", help="isa: opcode histogram")
    s.add_argument("--gpu")
    s.add_argument("--device", type=int, default=0)
    s.add_argument("--full", action="store_true")
    s = add("lease", cmd_lease, "GPU lease status")
    s.add_argument("action", choices=("status", "release"))
    s = add("survey", cmd_survey, "look for community implementations to use or adapt (aiter, mori, ...)")
    s.add_argument("--query", nargs="*", help="search terms (default: identifiers in the task goal)")
    s.add_argument("--source", action="append", help="extra or replacement source: name=URL[@subdir]")
    s.add_argument("--refresh", action="store_true", help="refresh the clones now")
    s.add_argument("--limit", type=int)
    s.add_argument("--skip", action="store_true", help="record that no survey is needed (needs --why)")
    s.add_argument("--why", default="")
    from drdoom.cockpit import evolve_cli

    evolve_cli.register(add)
    s = add("kb", cmd_kb, "knowledge cards")
    s.add_argument("action", choices=("search", "new", "check", "attest", "retract", "promote"))
    s.add_argument("query", nargs="*")
    s.add_argument("--kind")
    s.add_argument("--dir")
    s.add_argument("--outcome", choices=("confirm", "refute", "misleading", "not-applicable"),
                   help="attest: did the card hold / help on this task")
    s.add_argument("--note", default="", help="attest: what was tried and measured")
    s.add_argument("--why", default="", help="retract: reason")
    s.add_argument("--skill", default="", help="promote: target skill (default: by the card's category)")
    s = add("serve", cmd_serve, "web dashboard")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s = add("notify", cmd_notify, "send a notification")
    s.add_argument("text", nargs="+")
    s.add_argument("--dry-run", action="store_true")
    s = add("watch", cmd_watch, "watch tasks and alert")
    s.add_argument("--interval", type=float, default=60)
    s.add_argument("--once", action="store_true")
    s = add("revive", cmd_revive, "auto-resume watchdog")
    s.add_argument("action", choices=("start", "stop", "status", "check"))
    s.add_argument("task_pos", metavar="task")
    s = add("install-skills", cmd_install_skills, "install skills for Claude Code / Copilot")
    s.add_argument("--runtime", choices=("claude", "copilot", "both"), default="both")
    s.add_argument("--project")
    s.add_argument("--dry-run", action="store_true")
    s = add("selftest", cmd_selftest, "run the unit tests")
    s.add_argument("--pattern", default="test*.py")
    s.add_argument("--verbose", action="store_true")
    return p


PROMPT_EPILOG = """examples:
  doom prompt "把 Qwen3.5-35B 在 TP2、ISL 1024/OSL 256、并发 16 下的 TPOT 降 15%，模型 /models/Qwen3.5-35B" \\
      --repo /root/workspace/sglang --dry-run
  doom prompt "优化 /root/workspace/aiter 里的 rmsnorm kernel，延迟降低 30%" --yes --run
  doom prompt -t <task> "先别动 MoE，优先看 all-reduce overlap" --run
see docs/PROMPT.md"""

NO_REMINDERS = {"new", "config", "lease", "kb", "evolve", "serve", "notify", "watch", "hw", "install-skills",
                "selftest", None}


def _interrupt_on_term() -> None:
    """Treat SIGTERM / SIGHUP like Ctrl-C so running units are stopped and cleanup runs."""
    import signal
    import threading

    if threading.current_thread() is not threading.main_thread():
        return

    def _raise(signum, frame):
        raise KeyboardInterrupt("signal %d" % signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(sig) in (signal.SIG_DFL, None):
            signal.signal(sig, _raise)


def _record_friction(a, code: int, err: Optional[str]) -> None:
    """Remember where the harness said no, or was pushed through; never let that break a command."""
    forced = bool(getattr(a, "force", False)) and code == 0
    if code not in (2, 3) and not forced:
        return
    tid = getattr(a, "task_pos", None) or getattr(a, "task", None) or os.environ.get("DRDOOM_TASK")
    if not tid or not os.path.isfile(os.path.join(config.tasks_dir(), str(tid), "task.json")):
        return
    from drdoom.evolve import friction

    sub = getattr(a, "ms_action", None) or getattr(a, "action", None)
    try:
        friction.record(os.path.join(config.tasks_dir(), tid), " ".join(x for x in (a.command, sub) if x), code, err, forced)
    except OSError:
        pass


def main(argv: Optional[List[str]] = None) -> int:
    p = build_parser()
    a = p.parse_args(argv)
    if not getattr(a, "fn", None):
        p.print_help()
        return 2
    if a.command in ("run", "screen") and a.cmd and a.cmd[0] == "--":
        a.cmd = a.cmd[1:]
    out = Out(getattr(a, "json", False))
    code = 0
    err = None
    _interrupt_on_term()
    try:
        a.fn(a, out)
    except DrDoomError as e:
        code, err = e.code, str(e)
    except KeyboardInterrupt:
        code, err = 2, "interrupted"
    _record_friction(a, code, err)
    rem: List[str] = []
    if a.command not in NO_REMINDERS:
        try:
            if getattr(a, "task", None) or getattr(a, "task_pos", None) or os.environ.get("DRDOOM_TASK") or \
                    len(core.list_tasks()) == 1:
                rem = guard.reminders(_task(a))
        except DrDoomError:
            rem = []
    if out.as_json:
        payload = dict(out.payload)
        payload.update(exit_code=code, reminders=rem)
        if err:
            payload["error"] = err
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    else:
        if err:
            print("doom: %s (exit %d)" % (err, code), file=sys.stderr)
        if rem:
            print("\n— doom 提醒 —")
            for r in rem:
                print("* " + r)
    return code


if __name__ == "__main__":
    sys.exit(main())
