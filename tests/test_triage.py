"""Tests for drdoom.triage: interval math, analyzers (exact signal values), rules, ladder, render."""
from __future__ import annotations

import json
import os
import random
import unittest

from drdoom.recon.hw import table as hwtable
from drdoom.recon.profile import load
from drdoom.recon.triage import analyzers, ladder, render, rules

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures", "traces")
REAL_SMALL = "/root/workspace/qwen35_35b_tp2_ar_overlap/traces_5k100/PR_2646d67bd9_bf16_3072in_TP0.trace.json.gz"
MI300X = hwtable.lookup("MI300X", calibration={})


def run(name, hw=None, opts=None, ctx=None):
    tr = load.load_any(os.path.join(FIX, name))
    s = analyzers.analyze(tr, hw, opts)
    c = rules.evaluate(s, ctx or {"noise_floor": 0.01})
    return tr, s, c


def ids(cands):
    return [c["id"] for c in cands]


class TestIntervals(unittest.TestCase):
    def test_against_brute_force(self):
        rng = random.Random(7)
        for _ in range(200):
            a = [(s, s + rng.randint(1, 20)) for s in (rng.randint(0, 100) for _ in range(rng.randint(0, 8)))]
            b = [(s, s + rng.randint(1, 20)) for s in (rng.randint(0, 100) for _ in range(rng.randint(0, 8)))]
            ua, ub = analyzers.union(a), analyzers.union(b)
            ca = {t for s, e in a for t in range(s, e)}
            cb = {t for s, e in b for t in range(s, e)}
            self.assertEqual(analyzers.total(ua), len(ca))
            self.assertEqual(analyzers.total(analyzers.subtract(ua, ub)), len(ca - cb))
            self.assertEqual(analyzers.total(analyzers.intersect(ua, ub)), len(ca & cb))
            cov = analyzers._Coverage(ub)
            for _ in range(5):
                s = rng.randint(0, 110)
                e = s + rng.randint(0, 30)
                self.assertEqual(cov.overlap(s, e), len({t for t in range(s, e)} & cb))

    def test_short_name(self):
        self.assertEqual(analyzers.short_name("_ZN5aiter26cross_device_reduce_1stageIDF16bLi2E.kd"),
                         "aiter::cross_device_reduce_1stage")
        self.assertEqual(analyzers.short_name("void at::native::vectorized_elementwise_kernel<8, X>(int)"),
                         "at::native::vectorized_elementwise_kernel")

    def test_backend_table(self):
        cases = {"Cijk_Alik_Bljk_BBS": "hipblaslt", "_ZN5aiter48fmoe_bf16_pertokenFp8_g1u1": "aiter_asm",
                 "_ZN5aiter24topksoftmax_4x256x8_bf16E.kd": "aiter", "_ZN7ck_tile6kentryILi1E": "ck",
                 "chunk_gdn_fwd_h_flydsl_opt.kd": "flydsl", "triton_poi_fused_mean_1.kd": "triton",
                 "_layer_norm_fwd_1pass_kernel.kd": "triton",
                 "void at::native::vectorized_elementwise_kernel<8>": "torch_native", "mystery": "unknown"}
        for n, b in cases.items():
            self.assertEqual(analyzers.backend_of(n), b, n)


class TestSignals(unittest.TestCase):
    def test_single_rank_exact(self):
        tr, s, c = run("single_rank_TP0.trace.json")
        self.assertEqual((s["phase"], s["n_steps"], s["step_inferred"]), ("decode", 3, False))
        self.assertEqual(s["step_us"]["median"], 1000.0)
        self.assertAlmostEqual(s["idle"]["idle_frac"], 0.348)
        g = s["idle"]["top_gaps"][0]
        self.assertEqual((g["gap_us"], g["before_kernel"], g["after_kernel"]), (100.0, "gemm_a_kernel", "rmsnorm_kernel"))
        df = s["dispatch_floor"]
        self.assertEqual((df["floor_per_kernel_us"], df["source"], df["n_kernels_per_step"]), (2.0, "inferred", 4))
        self.assertAlmostEqual(df["floor_frac"], 0.008)
        pc = s["per_call"]
        self.assertEqual((pc["num_kernel_launches"], pc["num_distinct_kernels"]), (12, 3))
        self.assertAlmostEqual(pc["total_gpu_time_ms"], 1.956)
        top = pc["top_kernels"][0]
        self.assertEqual((top["rank"], top["name"], top["calls"], top["total_ms"]), (1, "gemm_a_kernel", 6, 1.8))
        self.assertAlmostEqual(top["pct_gpu_time"], 92.0245, places=4)
        self.assertEqual((top["exclusive_ms"], top["hidden_ms"]), (1.8, 0.0))
        self.assertEqual(top["shapes"], [[[128, 4096], [4096, 4096]]])
        for k in ("short_name", "avg_us", "dtypes", "classification", "backend_guess", "editable", "opt_hint"):
            self.assertIn(k, top)
        self.assertEqual(s["partition"]["frac"], {"compute_only": 0.652, "comm_exposed": 0.0,
                                                  "overlapped": 0.0, "idle": 0.348})
        self.assertEqual(s["roofline"]["status"], "unknown")
        self.assertEqual(s["rank_skew"]["status"], "n/a")
        json.dumps(s)  # signals must be JSON-serializable

    def test_roofline_from_record_shapes(self):
        _, s, _ = run("single_rank_TP0.trace.json", MI300X)
        k = s["roofline"]["kernels"][0]
        # flops=2*128*4096*4096, bytes=(128*4096+4096*4096+128*4096)*2; bw=5.3e12*0.8
        t_roof = max(2 * 128 * 4096 * 4096 / 1307e12, (128 * 4096 * 2 + 4096 * 4096) * 2 / 4.24e12)
        self.assertEqual((k["short_name"], k["bound"], k["flops_bytes_source"]),
                         ("gemm_a_kernel", "memory", ["record_shapes"]))
        self.assertAlmostEqual(k["ratio"], 300e-6 / t_roof, places=3)

    def test_multi_stream_union_and_exclusive(self):
        _, s, _ = run("multi_stream.trace.json")
        self.assertEqual(s["partition"]["frac"], {"compute_only": 0.6, "comm_exposed": 0.0,
                                                  "overlapped": 0.0, "idle": 0.4})
        rows = {r["name"]: r for r in s["per_call"]["top_kernels"]}
        self.assertEqual((rows["k1_kernel"]["exclusive_ms"], rows["k1_kernel"]["hidden_ms"]), (0.2, 0.2))
        self.assertEqual((rows["k2_kernel"]["exclusive_ms"], rows["k2_kernel"]["hidden_ms"]), (0.1, 0.2))
        self.assertEqual((rows["k3_kernel"]["exclusive_ms"], rows["k3_kernel"]["hidden_ms"]), (0.1, 0.0))
        self.assertAlmostEqual(s["per_call"]["total_gpu_time_ms"], 0.8)

    def test_exposed_comm(self):
        _, s, _ = run("exposed_comm.trace.json")
        ec = s["exposed_comm"]
        self.assertEqual(ec["exposed_comm_frac"], {"AR": 0.399})
        self.assertEqual(ec["raw_comm_frac"], {"AR": 0.5})
        self.assertAlmostEqual(ec["overlappable_compute_frac"], 0.5)
        part = s["partition"]["frac"]
        self.assertEqual(part, {"compute_only": 0.5, "comm_exposed": 0.399, "overlapped": 0.101, "idle": 0.0})
        self.assertAlmostEqual(sum(part.values()), 1.0)

    def test_launch_bound(self):
        _, s, _ = run("launch_bound.trace.json")
        self.assertAlmostEqual(s["idle"]["idle_frac"], 0.8)
        self.assertEqual(s["dispatch_floor"]["n_kernels_per_step"], 100)
        self.assertAlmostEqual(s["dispatch_floor"]["floor_frac"], 0.2)

    def test_measured_floor(self):
        hw = hwtable.lookup("MI300X", calibration={"MI300X": {"empty_kernel_us": 1.5}})
        _, s, _ = run("launch_bound.trace.json", hw)
        self.assertEqual((s["dispatch_floor"]["source"], s["dispatch_floor"]["floor_per_kernel_us"]), ("measured", 1.5))
        self.assertAlmostEqual(s["dispatch_floor"]["floor_frac"], 0.15)

    def test_memory_bound_roofline(self):
        _, s, _ = run("memory_bound.trace.json", MI300X)
        ks = {k["short_name"]: k for k in s["roofline"]["kernels"]}
        self.assertEqual((ks["copy_like_kernel"]["bound"], ks["copy_like_kernel"]["ratio"]), ("memory", 1.1111))
        self.assertEqual(ks["copy_like_kernel"]["expected_e2e_gain"], 0.0)  # attainable = max(1, 0.889) = 1
        self.assertEqual((ks["slow_mfma_kernel"]["bound"], ks["slow_mfma_kernel"]["ratio"]), ("compute", 5.0))
        self.assertEqual(ks["slow_mfma_kernel"]["attainable"], 4.0)
        self.assertAlmostEqual(ks["slow_mfma_kernel"]["expected_e2e_gain"], (100 / 201) * 0.75, places=5)

    def test_rank_skew_shared_clock(self):
        _, s, _ = run("two_rank_shared")
        rs = s["rank_skew"]
        self.assertEqual(rs["status"], "ok")
        self.assertAlmostEqual(rs["skew_frac"], 0.05)
        self.assertEqual(rs["last_rank_hist"], {"1": 2})
        self.assertAlmostEqual(rs["wait_vs_work"], 50.0 / 150.0, places=5)
        self.assertEqual(rs["n_instances"], 2)

    def test_rank_skew_without_clock_evidence(self):
        _, s, _ = run("two_rank_noclock")
        self.assertEqual(s["rank_skew"]["status"], "unknown")
        self.assertIsNone(s["rank_skew"]["skew_frac"])
        self.assertTrue(any("no shared-clock evidence" in x for x in s["limitations"]))

    def test_truncated_degrades(self):
        _, s, c = run("truncated_TP0.trace.json.gz")
        self.assertTrue(any("truncated" in x for x in s["limitations"]))
        json.dumps(s)

    def test_empty_trace(self):
        _, s, c = run("rocprof/unknown_schema.db")
        self.assertEqual(c, [])
        self.assertIsNone(s["idle"]["idle_frac"])
        self.assertTrue(render.triage_md(s, c, ladder.rank(c), {}))

    def test_phase_selection(self):
        _, s, _ = run("single_rank_TP0.trace.json", opts={"phase": "prefill"})
        self.assertEqual(s["n_steps"], 0)
        _, s, _ = run("single_rank_TP0.trace.json", opts={"phase": "all"})
        self.assertEqual(s["n_steps"], 3)


class TestDispatchAudit(unittest.TestCase):
    LOGS = [
        "[aiter] shape is M:128, N:4096, K:4096 dtype=torch.bfloat16 otype=torch.bfloat16 bias=False, "
        "scaleAB=False, bpreshuffle=False, not found tuned config in /x/bf16_tuned_gemm.csv, will use default config!",
        "[aiter] shape is M:1, N:2048, K:4096 dtype=bf16 found padded_M: 16, N:2048, K:4096 is tuned on cu_num = 80 "
        "in /x.csv, libtype is asm, kernel name is rmsnorm_kernel",
    ]

    def test_tuned_and_backend(self):
        _, s, c = run("single_rank_TP0.trace.json",
                      opts={"logs": self.LOGS, "backend_expected": {"triton": "aiter", r"^tiny_fill": "triton"}})
        items = {it["short_name"]: it for it in s["dispatch_audit"]["items"]}
        self.assertEqual(items["gemm_a_kernel"]["tuned_row"], "miss")
        self.assertEqual(items["rmsnorm_kernel"]["tuned_row"], "hit")
        self.assertEqual(items["tiny_fill_kernel"]["tuned_row"], "unknown")
        self.assertEqual((items["gemm_a_kernel"]["backend_observed"], items["gemm_a_kernel"]["backend_expected"]),
                         ("triton", "aiter"))
        self.assertTrue(items["gemm_a_kernel"]["mismatch"])
        self.assertEqual(s["dispatch_audit"]["tuned_summary"]["misses"], 1)
        by = {x["id"]: x for x in c}
        self.assertEqual((by["R2:backend"]["tier"], by["R2:tuning"]["tier"]), (0, 1))
        self.assertEqual(by["R2:tuning"]["ceiling"]["kind"], "unknown")
        self.assertEqual(by["R2:tuning"]["score"], 0.0)
        # gap data turns the unknown ceiling into an estimate
        c2 = rules.evaluate(s, {"noise_floor": 0.01, "backend_gap": {"gemm_a_kernel": 0.5}})
        g = {x["id"]: x for x in c2}["R2:tuning"]["ceiling"]
        self.assertEqual(g["kind"], "estimate")
        self.assertAlmostEqual(g["gain"], 0.5 * 0.6)


class TestRules(unittest.TestCase):
    EXPECTED = {
        "single_rank_TP0.trace.json": (None, ["R1"]),
        "launch_bound.trace.json": (None, ["R1"]),
        "exposed_comm.trace.json": (None, ["R3"]),
        "memory_bound.trace.json": (MI300X, ["R5", "R6:slow_mfma_kernel"]),
        "two_rank_shared": (None, []),
    }

    def test_fixture_category_order(self):
        for name, (hw, order) in self.EXPECTED.items():
            _, s, c = run(name, hw)
            self.assertEqual(ladder.rank(c)["by_ladder"], order, name)
        _, s, c = run("single_rank_TP0.trace.json", MI300X)
        self.assertEqual(ladder.rank(c)["by_ladder"], ["R1", "R6:gemm_a_kernel"])

    def test_candidate_fields(self):
        _, s, c = run("launch_bound.trace.json")
        r1 = c[0]
        self.assertEqual((r1["rule"], r1["tier"], r1["ceiling"]["kind"], r1["ceiling"]["gain"]), ("R1", 2, "estimate", 0.95))
        self.assertAlmostEqual(r1["score"], 0.95 * 0.6 / 4.0)
        for k in ("category", "inference", "evidence", "source", "confidence", "cost", "unresolvable", "batch"):
            self.assertIn(k, r1)
        _, s, c = run("exposed_comm.trace.json")
        self.assertEqual(c[0]["ceiling"]["gain"], 0.399)
        _, s, c = run("memory_bound.trace.json", MI300X)
        by = {x["id"]: x for x in c}
        self.assertEqual(by["R5"]["ceiling"], {"kind": "bound", "gain": 0.47619,
                                               "formula": by["R5"]["ceiling"]["formula"]})

    def test_thresholds_exact(self):
        def sig(**kw):
            s = {"idle": {"idle_frac": 0.0}, "dispatch_floor": {"floor_frac": 0.0},
                 "exposed_comm": {"total_exposed_frac": 0.0, "overlappable_compute_frac": 0.5},
                 "roofline": {"kernels": []}, "per_call": {"top_kernels": []}}
            for k, v in kw.items():
                s[k] = v
            return s

        ev = lambda s: ids(rules.evaluate(s))  # noqa: E731
        self.assertEqual(ev(sig(idle={"idle_frac": 0.20})), [])
        self.assertEqual(ev(sig(idle={"idle_frac": 0.2001})), ["R1"])
        self.assertEqual(ev(sig(dispatch_floor={"floor_frac": 0.25})), [])
        self.assertEqual(ev(sig(dispatch_floor={"floor_frac": 0.2501})), ["R1"])
        self.assertEqual(ev(sig(exposed_comm={"total_exposed_frac": 0.10, "overlappable_compute_frac": 0.5})), [])
        self.assertEqual(ev(sig(exposed_comm={"total_exposed_frac": 0.11, "overlappable_compute_frac": 0.5})), ["R3"])
        self.assertEqual(ev(sig(exposed_comm={"total_exposed_frac": 0.3, "overlappable_compute_frac": 0.0})), [])
        k = {"name": "k", "short_name": "k", "bound": "memory", "ratio": 1.25, "pct_gpu_time": 50.0,
             "excl_step_frac": 0.5, "attainable": 1.0, "expected_e2e_gain": 0.0}
        self.assertEqual(ev(sig(roofline={"kernels": [k]})), [])
        self.assertEqual(ev(sig(roofline={"kernels": [dict(k, ratio=1.2499)]})), ["R5"])
        k6 = dict(k, bound="compute", ratio=2.0, pct_gpu_time=5.0, attainable=1.6, expected_e2e_gain=0.01)
        self.assertEqual(ev(sig(roofline={"kernels": [k6]})), [])
        self.assertEqual(ev(sig(roofline={"kernels": [dict(k6, ratio=2.01)]})), ["R6:k"])
        self.assertEqual(ev(sig(roofline={"kernels": [dict(k6, ratio=2.01, pct_gpu_time=4.99)]})), [])

    def test_serving_r7(self):
        pts = [{"concurrency": c, "throughput": t, "ttft_ms_p50": 100.0, "ttft_ms_p99": 150.0}
               for c, t in ((1, 100.0), (2, 190.0), (4, 200.0), (8, 205.0), (16, 206.0), (32, 207.0))]
        c = rules.evaluate({}, {"serving_sweep": {"points": pts, "pareto_gap": 0.12}})
        self.assertEqual(ids(c), ["R7"])
        self.assertEqual(c[0]["evidence"]["knee_concurrency"], 2.0)
        self.assertEqual(c[0]["ceiling"], {"kind": "estimate", "gain": 0.12, "formula": c[0]["ceiling"]["formula"]})
        steady = [dict(p, throughput=100.0 * p["concurrency"]) for p in pts]
        self.assertEqual(rules.evaluate({}, {"serving_sweep": {"points": steady}}), [])
        jitter = [dict(p, ttft_ms_p99=250.0) for p in steady]
        c = rules.evaluate({}, {"serving_sweep": {"points": jitter}})
        self.assertEqual((ids(c), c[0]["ceiling"]["kind"]), (["R7"], "unknown"))

    def test_batch2_disabled_by_default(self):
        s = {"rank_skew": {"status": "ok", "skew_frac": 0.2}, "ranks": [0, 1],
             "roofline": {"kernels": [{"short_name": "g", "bound": "compute", "excl_step_frac": 0.4,
                                       "pct_gpu_time": 40.0, "ratio": 1.1}]},
             "serial_chain": {"independent_branches": [{"short_branch_frac": 0.05}]}}
        ctx = {"precision_headroom": True, "spec_decode": {"enabled": True, "tpot_gain": 0.0, "fixed_overhead_frac": 0.1}}
        self.assertEqual(rules.evaluate(s, ctx), [])
        c = rules.evaluate(s, dict(ctx, enable_batch2=True))
        self.assertEqual(sorted(ids(c)), ["R10", "R4", "R8", "R9"])
        self.assertTrue(all(x["batch"] == 2 for x in c))
        by = {x["id"]: x for x in c}
        self.assertAlmostEqual(by["R4"]["ceiling"]["gain"], 0.1)
        self.assertAlmostEqual(by["R8"]["ceiling"]["gain"], 0.2)
        self.assertEqual(ids(rules.evaluate(s, dict(ctx, rules=["R4"]))), ["R4"])
        self.assertEqual([r["id"] for r in rules.RULES if r["batch"] == 2], ["R4", "R8", "R9", "R10"])

    def test_unresolvable(self):
        _, s, c = run("exposed_comm.trace.json", ctx={"noise_floor": 0.25})
        self.assertTrue(c[0]["unresolvable"])
        _, s, c = run("exposed_comm.trace.json", ctx={"noise_floor": 0.19})
        self.assertFalse(c[0]["unresolvable"])


def _c(cid, tier, score, gain=None, kind="estimate", pct=None):
    return {"id": cid, "tier": tier, "score": score, "ceiling": {"kind": kind, "gain": gain}, "pct_gpu": pct,
            "category": cid, "confidence": 0.5, "inference": "", "source": [], "cost": 1.0}


class TestLadder(unittest.TestCase):
    def test_order_and_promotion(self):
        cs = [_c("a", 2, 0.01, 0.1), _c("b", 0, 0.02, 0.1), _c("c", 0, 0.03, 0.1), _c("d", 6, 0.08, 0.3)]
        r = ladder.rank(cs)
        self.assertEqual(r["by_ladder"], ["c", "b", "a", "d"])  # 0.08 < 3 x 0.03
        cs[3]["score"] = 0.09
        r = ladder.rank(cs)
        self.assertEqual(r["promoted"], ["d"])
        self.assertEqual(r["by_ladder"], ["d", "c", "b", "a"])
        # zero-score candidates never get promoted, even over an all-zero lower tier
        r = ladder.rank([_c("x", 0, 0.0), _c("y", 3, 0.0)])
        self.assertEqual((r["by_ladder"], r["promoted"]), (["x", "y"], []))

    def test_other_orders(self):
        cs = [_c("a", 2, 0.1, 0.5, pct=None), _c("b", 1, 0.0, None, kind="unknown", pct=60.0),
              _c("c", 6, 0.01, 0.05, pct=30.0)]
        r = ladder.rank(cs)
        self.assertEqual(r["by_pct_gpu"], ["b", "c", "a"])
        self.assertEqual(r["by_gain"], ["a", "c", "b"])
        self.assertEqual(r["disagreements"][0]["top_by_pct"], "b")

    def test_gate(self):
        cs = [_c("a", 2, 0.1, 0.2, kind="bound"), _c("b", 2, 0.1, 0.25, kind="bound"), _c("c", 3, 0.1, 0.5)]
        g = ladder.gate_below_target(cs, 0.5)
        self.assertAlmostEqual(g["bound_union"], 1 - 0.8 * 0.75)
        self.assertTrue(g["hard_gate"])
        g = ladder.gate_below_target(cs, 0.3)
        self.assertFalse(g["hard_gate"])
        self.assertFalse(g["soft_warning"])
        g = ladder.gate_below_target([_c("c", 3, 0.1, 0.05)], 0.3)  # estimates only -> soft
        self.assertEqual((g["hard_gate"], g["soft_warning"], g["bound_union"]), (False, True, None))
        self.assertFalse(ladder.gate_below_target(cs, None)["hard_gate"])

    def test_gate_on_fixture(self):
        _, s, c = run("memory_bound.trace.json", MI300X)
        self.assertTrue(ladder.rank(c, 0.6)["gate"]["hard_gate"])  # bound R5 = 0.476 < 0.6
        self.assertFalse(ladder.rank(c, 0.4)["gate"]["hard_gate"])


class TestRender(unittest.TestCase):
    def test_sections(self):
        _, s, c = run("memory_bound.trace.json", MI300X, ctx={"noise_floor": 0.2})
        md = render.triage_md(s, c, ladder.rank(c, 0.6), {"noise_floor": 0.2})
        for h in ("## 瓶颈画像", "## 两种排序", "## 杠杆阶梯", "## 上限", "## unresolvable 候选", "## limitations"):
            self.assertIn(h, md)
        self.assertIn("硬 gate", md)
        self.assertIn("R6:slow_mfma_kernel", md)
        self.assertIn("仅计算 95.7%", md)


@unittest.skipUnless(os.path.exists(REAL_SMALL), "real trace not available")
class TestRealTriageSmoke(unittest.TestCase):
    def test_real(self):
        tr = load.load_any(REAL_SMALL)
        hw = hwtable.from_device_properties(tr.meta["ranks"][0][0]["device_properties"])
        s = analyzers.analyze(tr, hw)
        self.assertEqual(s["phase"], "all")  # 68% decode / 32% prefill by step time: no dominant phase
        self.assertAlmostEqual(s["phase_mix"]["decode"]["time_frac"], 0.68, places=2)
        self.assertEqual(analyzers.analyze(load.load_any(REAL_SMALL), hw, {"phase": "decode"})["phase"], "decode")
        self.assertAlmostEqual(sum(s["partition"]["frac"].values()), 1.0, places=4)
        self.assertGreater(s["exposed_comm"]["total_raw_frac"], 0.0)
        c = rules.evaluate(s, {"noise_floor": 0.01})
        md = render.triage_md(s, c, ladder.rank(c, 0.1), {"noise_floor": 0.01})
        self.assertIn("## 瓶颈画像", md)


if __name__ == "__main__":
    unittest.main()
