"""Natural-language optimization requests: one sentence -> draft task + spec questions + agent launch.

``doom prompt "把 Qwen3.5-35B 在 TP2、ISL 1024/OSL 256、并发 16 下的 TPOT 降 15%"`` parses the request with
deterministic rules (no LLM needed), creates a draft task, and posts ONE spec gate listing what was understood
and what is still missing (each with a recommended answer). ``--run`` hands the task to an agent runtime.
"""
from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from drdoom import util

METRICS = [
    # (regex, metric name, direction, level hint)
    (r"\bTPOT\b|每\s*token\s*延迟|解码延迟", "median_tpot_ms", "min", "serving"),
    (r"\bTTFT\b|首\s*token", "median_ttft_ms", "min", "serving"),
    (r"\bITL\b", "median_itl_ms", "min", "serving"),
    (r"\bQPS\b|请求吞吐|request throughput", "request_throughput", "max", "serving"),
    (r"吞吐|throughput|tok/s|tokens?/s", "output_throughput", "max", "serving"),
    (r"step\s*(时间|时延|延迟|time|latency)|每步", "step_us", "min", "step"),
    (r"层\s*(时间|时延|延迟)|layer\s*(time|latency)", "layer_us", "min", "layer"),
    (r"延迟|时延|耗时|latency|duration|快", "latency_us", "min", None),
]
CATEGORY_HINTS = [
    (r"通信|all[-_ ]?reduce|allgather|all[-_ ]?gather|reduce[-_ ]?scatter|all[-_ ]?to[-_ ]?all|overlap|SDMA|RCCL",
     "comm-overlap"),
    (r"调优表|tuned|tuning|autotune|回退|fallback|后端选择", "tuning"),
    (r"量化|quant|\bFP8\b|\bFP4\b|MXFP4|INT4|INT8|W4A|W8A", "quant"),
    (r"cuda\s*graph|hip\s*graph|launch|融合|fuse|fusion|小\s*kernel", "launch"),
    (r"调度|chunked[-_ ]?prefill|max[-_ ]running|调度配置|scheduler", "sched"),
    (r"投机|speculative|MTP|EAGLE|draft", "specdec"),
    (r"并行布局|\bEP\b.*负载|负载均衡|DP\s*attention|layout", "layout"),
]
GPU_TYPES = ("MI355X", "MI350X", "MI325X", "MI308X", "MI300X")
FRAMEWORKS = ("sglang", "vllm", "atom")


def _num(s: str) -> float:
    s = s.strip().lower().replace(",", "")
    mult = 1
    if s.endswith("k"):
        mult, s = 1000, s[:-1]  # serving workloads use decimal K (12K = 12000 tokens)
    return float(s) * mult


def _int(s: str) -> int:
    return int(round(_num(s)))


def parse(text: str) -> Dict[str, Any]:
    """Deterministic parse of a one-sentence optimization request. Never raises."""
    t = text.strip()
    low = t.lower()
    out: Dict[str, Any] = {"text": t, "evidence": {}}

    def ev(key: str, frag: str) -> None:
        out["evidence"][key] = frag

    # metric ---------------------------------------------------------------
    for rx, name, direction, lvl in METRICS:
        m = re.search(rx, t, re.I)
        if m:
            out["metric"] = {"name": name, "direction": direction}
            if lvl:
                out["level_hint"] = lvl
            ev("metric", m.group(0))
            break
    # target ---------------------------------------------------------------
    direction = (out.get("metric") or {}).get("direction", "min")
    m = (re.search(r"(降低?|减少|缩短|下降|reduce|cut|lower)\s*(?:到原来的)?\s*(\d+(?:\.\d+)?)\s*%", t, re.I)
         or re.search(r"\b(reduce|cut|lower|shrink)\b[^,;\n]{0,80}?\bby\s+(\d+(?:\.\d+)?)\s*%", t, re.I))
    if m:
        p = float(m.group(2)) / 100.0
        out["target"] = 1.0 / (1.0 - p) if direction == "min" else 1.0 + p
        ev("target", m.group(0))
    else:
        m = (re.search(r"(提升|提高|增加|加速|快|improve|increase|speed\s*up|boost)\s*(\d+(?:\.\d+)?)\s*%", t, re.I)
             or re.search(r"\b(improve|increase|speed\s*up|boost|raise)\b[^,;\n]{0,80}?\bby\s+(\d+(?:\.\d+)?)\s*%",
                          t, re.I))
        if m:
            out["target"] = 1.0 + float(m.group(2)) / 100.0
            ev("target", m.group(0))
        else:
            m = re.search(r"(\d+(?:\.\d+)?)\s*(x|×|倍)", t, re.I)
            if m and float(m.group(1)) > 1.0:
                out["target"] = float(m.group(1))
                ev("target", m.group(0))
    # parallel layout --------------------------------------------------------
    for key in ("tp", "dp", "ep"):
        m = re.search(r"\b%s\s*[=:]?\s*(\d+)\b" % key, low)
        if m:
            out[key] = int(m.group(1))
            ev(key, m.group(0))
    m = re.search(r"(\d+)\s*(张卡|卡|gpus?|x\s*mi\d+)", low)
    if m:
        out["gpus"] = int(m.group(1))
        ev("gpus", m.group(0))
    # workload -------------------------------------------------------------
    m = re.search(r"(?:isl|输入)\s*[=:]?\s*(\d+(?:\.\d+)?k?)\s*(?:[/,，、]\s*(?:osl|输出)?\s*[=:]?\s*(\d+(?:\.\d+)?k?))?",
                  low)
    if m:
        out["isl"] = _int(m.group(1))
        if m.group(2):
            out["osl"] = _int(m.group(2))
        ev("isl", m.group(0))
    if "osl" not in out:
        m = re.search(r"(?:osl|输出)\s*[=:]?\s*(\d+(?:\.\d+)?k?)", low)
        if m:
            out["osl"] = _int(m.group(1))
            ev("osl", m.group(0))
    if "isl" not in out:
        m = re.search(r"\b(\d+(?:\.\d+)?k?)\s*/\s*(\d+(?:\.\d+)?k?)\b", low)
        if m:
            out["isl"], out["osl"] = _int(m.group(1)), _int(m.group(2))
            ev("isl", m.group(0))
    m = re.search(r"(?:并发|concurrency|\bc)\s*[=:]?\s*(\d+)", low)
    if m:
        out["concurrency"] = int(m.group(1))
        ev("concurrency", m.group(0))
    m = re.search(r"(?:batch|bs|批)\s*[=:]?\s*(\d+)", low)
    if m:
        out["batch"] = int(m.group(1))
        ev("batch", m.group(0))
    # phase / model / framework / gpu ----------------------------------------
    if re.search(r"decode|解码", low):
        out["phase"] = "decode"
    elif re.search(r"prefill|预填充|extend", low):
        out["phase"] = "prefill"
    m = re.search(r"(/[\w./-]*models?/[\w./-]+|/models/[\w./-]+)", t)
    if m:
        out["model_path"] = m.group(1).rstrip("/。，,")
    m = re.search(r"\b((?:Qwen|DeepSeek|Llama|Mixtral|Kimi|GLM|gpt-oss|Mistral|Gemma)[\w.\-]*)", t, re.I)
    if m:
        out["model"] = m.group(1).rstrip(".-")
    elif out.get("model_path"):
        out["model"] = os.path.basename(out["model_path"].rstrip("/"))
    for fw in FRAMEWORKS:
        if re.search(r"\b%s\b" % fw, low):
            out["framework"] = fw
            break
    for g in GPU_TYPES:
        if g.lower() in low:
            out["gpu_type"] = g
            break
    # repos ----------------------------------------------------------------
    repos = []
    for p in re.findall(r"(?<![\w.:])(/[\w./+-]+)", t):
        p = p.rstrip("/。，,")
        if p == out.get("model_path"):
            continue
        if os.path.isdir(os.path.join(p, ".git")) or os.path.isdir(p) and os.path.exists(os.path.join(p, ".git")):
            repos.append(p)
    if repos:
        out["repos"] = repos
    # benchmark reference ("对标 X") and push target ("推送到 URL 的 B 分支") --------
    m = re.search(r"(?:对标|对照|相对于|相比|\bvs\.?|versus|benchmark against)\s*[:：]?\s*([^，,。；;、]{1,60})", t, re.I)
    if m and m.group(1).strip():
        out["reference"] = m.group(1).strip()
        ev("reference", m.group(0))
    if re.search(r"不(?:要)?(?:推送|推|push)|别(?:推送|push)|只在本地|(?:no|don'?t|do not)\s+push", t, re.I):
        out["no_push"] = True
        ev("push", "no_push")
    m = re.search(r"(?:推送到|推到|push\s+to)\s*[:：]?\s*((?:https?://|git@)?[\w.@:/~+-]+?)(?=\s*(?:的|$|[，,。；;\s]))"
                  r"(?:\s*的\s*([\w./+-]+?)\s*分支)?(?=$|[，,。；;\s])", t, re.I)
    if m:
        url = m.group(1).rstrip("/")
        if re.match(r"^(github\.com|gitlab\.com|[\w.-]+\.\w+)/", url) and not url.startswith(("http", "git@")):
            url = "https://" + url
        out["push_url"] = url
        if m.group(2):
            out["push_branch"] = m.group(2)
        ev("push", m.group(0))
    if "push_branch" not in out:
        m = re.search(r"(?:分支|branch)\s*[:：]?\s*([\w./+-]+)", t, re.I)
        if m and out.get("push_url"):
            out["push_branch"] = m.group(1)
    # kind / level ---------------------------------------------------------
    kernel_word = re.search(r"\bkernel\b|算子|核函数", low)
    if kernel_word and not out.get("concurrency") and out.get("level_hint") not in ("serving",):
        out["kind"], out["level"] = "kernel", "kernel"
    elif re.search(r"\blayer\b|层", low) and not out.get("concurrency"):
        out["kind"], out["level"] = "layer", "layer"
    else:
        out["kind"] = "pipeline"
        out["level"] = out.get("level_hint") if out.get("level_hint") in ("serving", "step") else (
            "serving" if out.get("concurrency") else "step")
    if out["kind"] == "kernel" and (out.get("metric") or {}).get("name") in (None, "step_us", "layer_us"):
        out["metric"] = {"name": "latency_us", "direction": "min"}
    if out["kind"] == "layer" and (out.get("metric") or {}).get("name") == "latency_us":
        out["metric"] = {"name": "layer_us", "direction": "min"}
    # lever hints -----------------------------------------------------------
    hints = []
    no_paths = re.sub(r"/[\w./+-]+", " ", t)  # model / repo paths often contain FP8, MoE, ... tokens
    for rx, cat in CATEGORY_HINTS:
        if re.search(rx, no_paths, re.I):
            hints.append(cat)
    if hints:
        out["category_hints"] = hints
    out["route"] = "manual" if (hints and out["kind"] != "kernel") else ("auto" if out["kind"] != "kernel" else "manual")
    return out


def task_id(intent: Dict[str, Any]) -> str:
    parts = [intent.get("model") or intent.get("kind", "task"), (intent.get("metric") or {}).get("name", "perf"),
             time.strftime("%m%d%H%M")]
    return util.slug("-".join(str(p) for p in parts).lower(), 64)


def _sglang_launch(intent: Dict[str, Any], port: int) -> str:
    mp = intent.get("model_path") or "<MODEL_PATH>"
    cmd = "python3 -m sglang.launch_server --model-path %s --port %d" % (mp, port)
    if intent.get("tp"):
        cmd += " --tp-size %d" % intent["tp"]
    if intent.get("dp"):
        cmd += " --dp-size %d" % intent["dp"]
    if intent.get("ep"):
        cmd += " --ep-size %d" % intent["ep"]
    return cmd


def _sglang_bench(intent: Dict[str, Any], port: int) -> str:
    isl, osl, c = intent.get("isl", 1024), intent.get("osl", 256), intent.get("concurrency", 16)
    return ("python3 -m sglang.bench_serving --backend sglang --dataset-name random --random-input-len %d "
            "--random-output-len %d --random-range-ratio 1.0 --num-prompts %d --max-concurrency %d --port %d "
            "--seed ${DRDOOM_SEED:-1}" % (isl, osl, 4 * c, c, port))


def draft_config(intent: Dict[str, Any], repos: Optional[List[str]] = None) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Return (task config, questions). Each question: {key, ask, recommend, required}."""
    cfg: Dict[str, Any] = {"goal": intent["text"], "kind": intent["kind"]}
    metric = dict(intent.get("metric") or {"name": "latency_us" if intent["kind"] != "pipeline" else
                                           "median_tpot_ms", "direction": "min"})
    metric["level"] = intent["level"]
    metric["target"] = round(intent.get("target", 1.10), 4)
    cfg["metric"] = metric
    cfg["triage"] = {"route": intent.get("route", "auto")}
    hints = intent.get("category_hints") or []
    if hints:
        cfg["category"] = hints[0]
    paths = list(repos or []) + [p for p in intent.get("repos", []) if p not in (repos or [])]
    cfg["repos"] = [{"path": os.path.abspath(p), "role": "target"} for p in paths]
    gpus = intent.get("gpus") or max(intent.get("tp", 1) * intent.get("dp", 1), 1)
    cfg["gpu"] = {"count": 0 if intent["kind"] == "kernel" and not intent.get("gpus") else gpus}
    if intent["kind"] == "kernel":
        cfg["gpu"]["count"] = 1
    cfg["workload"] = {k: intent[k] for k in ("model", "model_path", "isl", "osl", "concurrency", "batch", "phase",
                                             "tp", "dp", "ep", "gpu_type") if k in intent}
    if intent.get("gpu_type"):
        cfg["hw"] = {"gpu": intent["gpu_type"]}
    fw = intent.get("framework") or "sglang"
    port = 30000
    cfg["commands"] = {}
    if intent["level"] == "serving":
        cfg["serving"] = {"framework": fw, "lifecycle": "drdoom", "port": port}
        if fw == "sglang":
            cfg["serving"]["launch"] = _sglang_launch(intent, port)
            cfg["commands"]["bench"] = _sglang_bench(intent, port)
    if hints and "quant" in hints:
        cfg.setdefault("gates", {})["accuracy"] = {"gsm8k": True, "gsm8k_tol": 0.01, "gsm8k_n": 200}
    if intent.get("reference"):
        cfg["metric"]["reference"] = intent["reference"]
    if intent.get("no_push"):
        cfg["git"] = {"url": "", "branch": "", "push": "never"}
    elif intent.get("push_url"):
        # the push target is approved together with the spec (no separate push gate later)
        cfg["git"] = {"url": intent["push_url"], "branch": intent.get("push_branch", ""), "push": "spec"}
    qs: List[Dict[str, Any]] = []

    def q(key: str, ask: str, recommend: str, required: bool = True) -> None:
        qs.append({"key": key, "ask": ask, "recommend": recommend, "required": required})

    if not cfg["repos"]:
        q("repos", "要修改哪些仓库（target），哪些只读（dep）？", "框架仓库（如 sglang）为 target；算子库按需加入")
    if intent["level"] == "serving":
        if not intent.get("model_path"):
            q("workload.model_path", "模型权重路径？", "/models/%s" % (intent.get("model") or "<model>"))
        if fw != "sglang":
            q("serving.launch", "%s 的启动命令？（第一批只内置 SGLang）" % fw, "提供完整启动命令或改用 SGLang")
        for k, rec in (("isl", "1024"), ("osl", "256"), ("concurrency", "16")):
            if k not in intent:
                q("workload.%s" % k, "%s 取多少？" % k.upper(), rec)
    elif not cfg["commands"].get("bench"):
        q("commands.bench", "bench 命令（打印 DD_METRIC 行）？", "按 drdoom-measure skill 写一个 bench 脚本")
        q("commands.correctness", "正确性命令？", "与参考实现对比的单测（输出缓冲预填 sentinel）")
    if "target" not in intent:
        q("metric.target", "目标提升多少？", "10%")
    if not (intent.get("tp") or intent.get("gpus")) and intent["kind"] != "kernel":
        q("gpu.count", "用几张卡（并行布局）？", "按模型默认 TP")
    if not intent.get("reference"):
        q("metric.reference", "性能对标什么（对照实现 / 版本 / 历史数字）？",
          "对标冻结基线（当前版本）；有对照实现时写进 bench 的 DD_REF 行")
    if hints and "quant" in hints:
        q("gates.accuracy", "量化的精度参考和容差？", "gsm8k 5-shot greedy 200 题，容差 0.01；外加 4 类冒烟")
    else:
        q("gates.accuracy", "精度参考？", "kernel/layer：与参考实现对比的正确性测试；serving：输出一致性（基线自身不确定时降级为"
          " 4 类冒烟）", required=False)
    q("gates.engage", "新路径执行的证据（日志行或 kernel 名）？", "由编排者在每条 lane 用 --engage 指定", required=False)
    if not intent.get("push_url") and not intent.get("no_push"):
        q("git", "里程碑推送到哪个远端 / 分支？（批准需求即同时批准推送目标，之后推送不再单独问）",
          "只在本地 tag，不推送")
    return cfg, qs


def spec_text(intent: Dict[str, Any], cfg: Dict[str, Any], qs: List[Dict[str, Any]],
              related: Optional[List[Dict[str, Any]]] = None) -> str:
    """The single spec gate, in five parts: understanding & assumptions, open questions,
    performance target & reference, accuracy reference, push target."""
    m = cfg["metric"]
    wl = cfg.get("workload") or {}
    git = cfg.get("git") or {}
    lines = ["需求确认（唯一一次必答；回答“按推荐”即全部采用推荐答案）", "原话：%s" % intent["text"], "",
             "1. 理解与假设：kind=%s，level=%s，路线=%s%s；仓库=%s" % (
                 cfg["kind"], m["level"], cfg["triage"]["route"],
                 "，杠杆提示=%s" % ",".join(intent.get("category_hints", [])) if intent.get("category_hints") else "",
                 ", ".join(r["path"] for r in cfg.get("repos", [])) or "（未给出）")]
    if wl:
        lines.append("   workload：%s" % ", ".join("%s=%s" % kv for kv in sorted(wl.items())))
    lines.append("2. 待回答的问题：")
    open_qs = [x for x in qs if x["key"] not in ("metric.reference", "gates.accuracy", "git")]
    for i, x in enumerate(open_qs, 1):
        lines.append("   Q%d%s %s 推荐：%s" % (i, "" if x["required"] else "（可选）", x["ask"], x["recommend"]))
    if not open_qs:
        lines.append("   无")
    ref = m.get("reference")
    refq = next((x for x in qs if x["key"] == "metric.reference"), None)
    lines.append("3. 性能目标与对照来源：%s %s（%s），目标 %s；对照：%s" % (
        m["name"], "越小越好" if m["direction"] == "min" else "越大越好", m["level"], util.fmt_pct(m["target"]),
        ref or "（未给出）推荐：%s" % refq["recommend"] if refq else ref))
    accq = next((x for x in qs if x["key"] == "gates.accuracy"), None)
    lines.append("4. 精度参考：%s" % ("推荐：%s" % accq["recommend"] if accq else "按任务类型默认"))
    gitq = next((x for x in qs if x["key"] == "git"), None)
    if git.get("push") == "never":
        lines.append("5. 推送目标：不推送（里程碑只打本地 tag，ms push 会被拒绝）")
    elif git.get("url"):
        lines.append("5. 推送目标：%s%s（批准需求即批准推送，之后不再单独问）" % (
            git["url"], " 分支 %s" % git["branch"] if git.get("branch") else "（分支默认 drdoom/<task>/milestones）"))
    else:
        lines.append("5. 推送目标：（未给出）推荐：%s" % (gitq["recommend"] if gitq else "只在本地 tag"))
    if related is not None:
        if related:
            lines.append("6. 相关经验（开工前读；是否采纳写进第一份 brief）：")
            lines += ["   " + x for x in card_lines(related)]
        else:
            lines.append("6. 相关经验：经验库里没有适用的卡")
    return "\n".join(lines)


def card_lines(related: List[Dict[str, Any]]) -> List[str]:
    return ["- [%s %s] %s：%s%s%s" % (
                h.get("kind"), "★" * int(h.get("stars") or 1), h["name"], h.get("summary", ""),
                "（有反例，先读反例）" if h.get("contradicted") else "",
                "（%s；满足任一条件才值得重测：%s）" % ({"falsified": "已被配对 A/B 证伪", "repairable": "工程失败，可修"}
                                                  .get(h.get("failure"), h.get("failure")), "；".join(h["retest_when"]))
                if h.get("kind") == "dead-end" and h.get("retest_when") else "")
                for h in related]


def orchestrator_prompt(task_id_: str, text: str, skills_dir: str, follow_up: bool = False) -> str:
    head = ("用户对任务 %s 追加了指令：%s" % (task_id_, text)) if follow_up else ("用户的优化目标：%s" % text)
    return (
        "你是 DrDoom（doom CLI）的编排者，负责任务 %(tid)s（目录 $DRDOOM_HOME/tasks/%(tid)s）。%(head)s\n"
        "先读 %(skills)s/drdoom-orchestrator/SKILL.md，并按它工作；需要时再读同目录下的其他 drdoom-* 和 playbook-* skill。\n"
        "规则：\n"
        "1. 每一步先运行 `doom next -t %(tid)s --json`，按 action 做；先处理命令输出末尾的“doom 提醒”。\n"
        "2. 性能数字只来自 doom（`doom ms prep` 的官方验收）；不要自己计时，不要手写数字。\n"
        "3. 有未回答的 gate（例如 spec）且无法直接问人时：用 `doom brief` 把问题写清楚，然后运行 `doom await -t %(tid)s` 并结束本次会话，"
        "不要替用户回答。\n"
        "4. 退出码 3 表示被守卫拒绝：按提示处理，不要绕过。\n"
        "5. 每完成一个里程碑，用 `doom brief` 做一次 ≤10 行的汇报。"
    ) % {"tid": task_id_, "head": head, "skills": skills_dir}


def _card_applies(meta: Dict[str, Any], intent: Dict[str, Any], cfg: Dict[str, Any], gfx: Optional[str]) -> bool:
    """Scope filter: a card is offered only where its ``applies`` says it holds."""
    ap = meta.get("applies") or {}
    gl = ap.get("gfx") or []
    gl = [gl] if isinstance(gl, str) else gl
    if gfx and gl and gfx not in gl:
        return False
    kind = cfg.get("kind")
    text = (intent.get("text") or "").lower()
    cat = str(ap.get("category") or "")
    if cat == "kernel" and kind not in ("kernel", "layer"):
        return False
    if cat not in ("", "measurement", "kernel", "any"):
        hints = intent.get("category_hints") or []
        if cat not in hints and not (kind == "pipeline" and not hints):
            return False
    fw = str(ap.get("framework") or "").lower()
    if fw not in ("", "any"):
        task_fw = str((cfg.get("serving") or {}).get("framework") or "").lower()
        if fw != task_fw and fw not in text and not (fw == "aiter" and kind in ("kernel", "layer")):
            return False
    return True


def related_cards(intent: Dict[str, Any], cfg: Dict[str, Any], limit: int = 4,
                  min_score: float = 3.0) -> List[Dict[str, Any]]:
    """Knowledge cards to read before starting (spec part 6): kb.search on the request, then
    the card's own scope (gfx, category, framework); pitfalls first."""
    from drdoom.recon import kb
    from drdoom.recon.hw import table

    gfx = None
    if intent.get("gpu_type"):
        e = table.lookup(intent["gpu_type"])
        gfx = (e or {}).get("gfx")
    m = re.search(r"\bgfx\d{3,4}\b", (intent.get("text") or "").lower())
    gfx = gfx or (m.group(0) if m else None)
    q = " ".join([intent.get("text") or "", cfg.get("kind") or "", cfg["metric"].get("level") or "",
                  " ".join(intent.get("category_hints") or []), gfx or ""])
    out = []
    for h in kb.search(q, limit=20):
        if h["score"] < min_score:
            continue
        try:
            meta = kb.load_card(h["path"])["meta"]
        except Exception:
            continue
        if _card_applies(meta, intent, cfg, gfx):
            out.append(h)
    out.sort(key=lambda h: (h.get("kind") != "pitfall", -h["score"]))
    return out[:limit]
