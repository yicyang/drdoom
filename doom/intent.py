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

from . import util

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
    m = re.search(r"(降低?|减少|缩短|下降|reduce|cut|lower)\s*(?:到原来的)?\s*(\d+(?:\.\d+)?)\s*%", t, re.I)
    if m:
        p = float(m.group(2)) / 100.0
        out["target"] = 1.0 / (1.0 - p) if direction == "min" else 1.0 + p
        ev("target", m.group(0))
    else:
        m = re.search(r"(提升|提高|增加|加速|快|improve|increase|speed\s*up|boost)\s*(\d+(?:\.\d+)?)\s*%", t, re.I)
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
    for p in re.findall(r"(/[\w./+-]+)", t):
        p = p.rstrip("/。，,")
        if p == out.get("model_path"):
            continue
        if os.path.isdir(os.path.join(p, ".git")) or os.path.isdir(p) and os.path.exists(os.path.join(p, ".git")):
            repos.append(p)
    if repos:
        out["repos"] = repos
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
            "--seed ${DOOM_SEED:-1}" % (isl, osl, 4 * c, c, port))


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
        cfg["serving"] = {"framework": fw, "lifecycle": "doom", "port": port}
        if fw == "sglang":
            cfg["serving"]["launch"] = _sglang_launch(intent, port)
            cfg["commands"]["bench"] = _sglang_bench(intent, port)
    if hints and "quant" in hints:
        cfg.setdefault("gates", {})["accuracy"] = {"gsm8k": True, "gsm8k_tol": 0.01, "gsm8k_n": 200}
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
        q("commands.bench", "bench 命令（打印 DD_METRIC 行）？", "按 doom-measure skill 写一个 bench 脚本")
        q("commands.correctness", "正确性命令？", "与参考实现对比的单测（输出缓冲预填 sentinel）")
    if "target" not in intent:
        q("metric.target", "目标提升多少？", "10%")
    if not (intent.get("tp") or intent.get("gpus")) and intent["kind"] != "kernel":
        q("gpu.count", "用几张卡（并行布局）？", "按模型默认 TP")
    if hints and "quant" in hints:
        q("gates.accuracy", "量化的精度参考和容差？", "gsm8k 5-shot greedy 200 题，容差 0.01；外加 4 类冒烟")
    q("gates.engage", "新路径执行的证据（日志行或 kernel 名）？", "由编排者在每条 lane 用 --engage 指定", required=False)
    q("git", "里程碑推送到哪个远端 / 分支？", "先只在本地 tag，推送前再问", required=False)
    return cfg, qs


def spec_text(intent: Dict[str, Any], cfg: Dict[str, Any], qs: List[Dict[str, Any]]) -> str:
    m = cfg["metric"]
    lines = ["需求确认（由 doom prompt 解析，一次问齐）：", "原话：%s" % intent["text"],
             "理解：kind=%s level=%s 指标=%s（%s）目标=%s 路线=%s%s" % (
                 cfg["kind"], m["level"], m["name"], "越小越好" if m["direction"] == "min" else "越大越好",
                 util.fmt_pct(m["target"]), cfg["triage"]["route"],
                 "，杠杆提示=%s" % ",".join(intent.get("category_hints", [])) if intent.get("category_hints") else "")]
    wl = cfg.get("workload") or {}
    if wl:
        lines.append("workload：%s" % ", ".join("%s=%s" % kv for kv in sorted(wl.items())))
    for i, x in enumerate(qs, 1):
        lines.append("Q%d%s %s 推荐：%s" % (i, "" if x["required"] else "（可选）", x["ask"], x["recommend"]))
    return "\n".join(lines)


def orchestrator_prompt(task_id_: str, text: str, skills_dir: str, follow_up: bool = False) -> str:
    head = ("用户对任务 %s 追加了指令：%s" % (task_id_, text)) if follow_up else ("用户的优化目标：%s" % text)
    return (
        "你是 Doomsday（doom CLI）的编排者，负责任务 %(tid)s（目录 $DOOM_HOME/tasks/%(tid)s）。%(head)s\n"
        "先读 %(skills)s/doom-orchestrator/SKILL.md，并按它工作；需要时再读同目录下的其他 doom-* 和 playbook-* skill。\n"
        "规则：\n"
        "1. 每一步先运行 `doom next -t %(tid)s --json`，按 action 做；先处理命令输出末尾的“doom 提醒”。\n"
        "2. 性能数字只来自 doom（`doom ms prep` 的官方验收）；不要自己计时，不要手写数字。\n"
        "3. 有未回答的 gate（例如 spec）且无法直接问人时：用 `doom brief` 把问题写清楚，然后运行 `doom await -t %(tid)s` 并结束本次会话，"
        "不要替用户回答。\n"
        "4. 退出码 3 表示被守卫拒绝：按提示处理，不要绕过。\n"
        "5. 每完成一个里程碑，用 `doom brief` 做一次 ≤10 行的汇报。"
    ) % {"tid": task_id_, "head": head, "skills": skills_dir}
