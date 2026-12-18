"""Tests for drdoom.profile: event model, Kineto/rocprof/rocpd parsers, step segmentation."""
from __future__ import annotations

import importlib.util
import os
import resource
import time
import unittest

from drdoom.recon.profile import load, model, rocprof, steps, torch_trace

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures", "traces")
REAL_SMALL = "/root/workspace/qwen35_35b_tp2_ar_overlap/traces_5k100/PR_2646d67bd9_bf16_3072in_TP0.trace.json.gz"


def fx(name: str) -> str:
    return os.path.join(FIX, name)


def _make_traces():
    spec = importlib.util.spec_from_file_location("make_traces", fx("make_traces.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


class TestFixtures(unittest.TestCase):
    def test_fixtures_match_generator(self):
        mt = _make_traces()
        for name, data in mt.render().items():
            with open(fx(name), "rb") as f:
                self.assertEqual(f.read(), data, "%s is stale; rerun make_traces.py" % name)


class TestModel(unittest.TestCase):
    def test_comm_classification(self):
        cases = {
            "_ZN5aiter30allreduce_fusion_kernel_1stageIDF16b": "AR",
            "_ZN5aiter26cross_device_reduce_1stageIDF16bLi2E": "AR",
            "ncclDevKernel_AllReduce_Sum_bf16_RING_LL": "AR",
            "quickreduce_kernel": "AR",
            "ncclDevKernel_ReduceScatter_Sum": "RS",
            "ncclDevKernel_AllGather_RING": "AG",
            "mori_dispatch_kernel": "other",
            "ep_alltoall_kernel": "A2A",
            "sdma_copy_kernel": "other",
            "gemm_kernel": None,
            "_layer_norm_fwd_1pass_kernel.kd": None,
        }
        for name, cls in cases.items():
            self.assertEqual(model.classify_comm(name), cls, name)
        table = [(r"my_ar", "AR")]
        self.assertEqual(model.classify_comm("my_ar_kernel", table), "AR")
        self.assertIsNone(model.classify_comm("ncclDevKernel_AllReduce", table))

    def test_reclassify(self):
        evs = [model.TraceEvent(name="my_ar_kernel", cat="kernel"), model.TraceEvent(name="nccl_x", cat="comm")]
        model.reclassify_comm(evs, [(r"my_ar", "AR")])
        self.assertEqual((evs[0].cat, evs[0].comm_class), ("comm", "AR"))
        self.assertEqual((evs[1].cat, evs[1].comm_class), ("kernel", None))


class TestTorchTrace(unittest.TestCase):
    def test_single_rank_parse(self):
        tr = torch_trace.parse(fx("single_rank_TP0.trace.json"))
        self.assertEqual(tr.ranks, [0])
        self.assertEqual(tr.summary()["by_cat"],
                         {"marker": 6, "kernel": 12, "runtime": 12, "cpu_op": 6, "memcpy": 1})
        self.assertEqual(tr.limitations, [])
        m = tr.meta["ranks"][0]
        self.assertEqual(m["host"], "fixture-host")
        self.assertEqual(m["base_time_ns"], 1_790_000_000_000_000_000)
        self.assertEqual(m["skipped"].get("python_function"), 1)
        self.assertTrue(m["complete"])
        gemm = [e for e in tr.events if e.name == "gemm_a_kernel"]
        self.assertEqual(len(gemm), 6)
        self.assertEqual((gemm[0].device, gemm[0].stream, gemm[0].dur_us), (0, 7, 300.0))
        self.assertEqual(gemm[0].args["op"], "aten::mm")
        self.assertEqual(gemm[0].args["shapes"], [[128, 4096], [4096, 4096]])
        gm = [e for e in tr.events if e.cat == "marker" and e.args.get("side") == "gpu"]
        self.assertEqual(len(gm), 3)

    def test_streaming_small_chunks_equivalent(self):
        a = torch_trace.parse(fx("two_rank_shared/TP-1.trace.json.gz"))
        b = torch_trace.parse(fx("two_rank_shared/TP-1.trace.json.gz"), chunk=97)
        self.assertEqual([e.to_dict() for e in a.events], [e.to_dict() for e in b.events])
        self.assertEqual(a.meta["ranks"][1]["host"], b.meta["ranks"][1]["host"])
        self.assertEqual(b.limitations, [])

    def test_array_format(self):
        tr = torch_trace.parse(fx("array_format.json"))
        self.assertEqual(tr.summary()["by_cat"]["kernel"], 3)
        self.assertTrue(any("rank unknown" in x for x in tr.limitations))

    def test_rank_resolution(self):
        self.assertEqual(torch_trace.rank_from_filename("/x/foo_TP-3.trace.json.gz"), 3)
        self.assertEqual(torch_trace.rank_from_filename("rank5.json"), 5)
        self.assertEqual(torch_trace.rank_from_filename("PR_bf16_TP1.trace.json.gz"), 1)
        self.assertIsNone(torch_trace.rank_from_filename("HTTP1.json"))
        self.assertIsNone(torch_trace.rank_from_filename("trace.json"))
        # no rank in name -> distributedInfo.rank
        tr = torch_trace.parse(fx("cpu_marker.trace.json"))
        self.assertEqual(tr.ranks, [0])
        self.assertFalse(any("rank unknown" in x for x in tr.limitations))

    def test_truncated_gzip_degrades(self):
        tr = torch_trace.parse(fx("truncated_TP0.trace.json.gz"))
        self.assertTrue(any("gzip stream incomplete" in x for x in tr.limitations))
        self.assertTrue(any("truncated" in x for x in tr.limitations))
        self.assertGreater(len(tr.events), 0)
        self.assertFalse(tr.meta["ranks"][0]["complete"])

    def test_not_a_trace(self):
        tr = torch_trace.parse(fx("rocprof/run_kernel_trace.csv"))
        self.assertEqual(tr.events, [])
        self.assertTrue(any("not a chrome trace" in x for x in tr.limitations))


class TestRocprof(unittest.TestCase):
    def test_kernel_csv(self):
        tr = rocprof.parse_csv(fx("rocprof/run_kernel_trace.csv"))
        self.assertEqual(len(tr.events), 4)
        e0 = tr.events[0]
        self.assertEqual((e0.name, e0.device, e0.dur_us, e0.corr_id), ("gemm_kernel", 0, 300.0, 1))
        self.assertAlmostEqual(e0.ts_us, 5_000_000.0)
        ar = [e for e in tr.events if e.cat == "comm"]
        self.assertEqual([(e.name, e.comm_class) for e in ar], [("custom_all_reduce_kernel", "AR")])
        self.assertTrue(any("Agent_Id" in x for x in tr.limitations))

    def test_rocpd(self):
        tr = rocprof.parse_rocpd(fx("rocprof/merged_results.db"))
        self.assertEqual(tr.ranks, [0, 1])
        self.assertEqual(tr.summary()["by_cat"], {"kernel": 4, "comm": 4, "memcpy": 1})
        k = [e for e in tr.events if e.rank == 1 and e.cat == "kernel"][0]
        self.assertEqual((k.device, k.dur_us), (1, 530.0))

    def test_rocpd_unknown_schema(self):
        tr = rocprof.parse_rocpd(fx("rocprof/unknown_schema.db"))
        self.assertEqual(tr.events, [])
        self.assertTrue(any("unknown rocpd schema" in x for x in tr.limitations))

    def test_detect(self):
        self.assertEqual(load.detect(fx("rocprof/merged_results.db")), "rocpd")
        self.assertEqual(load.detect(fx("rocprof/run_kernel_trace.csv")), "rocprof-csv")
        self.assertEqual(load.detect(fx("two_rank_shared/TP-0.trace.json.gz")), "torch")


class TestLoadAndClock(unittest.TestCase):
    def test_shared_clock_with_offset_origin(self):
        tr = load.load_any(fx("two_rank_shared"))
        self.assertEqual(tr.ranks, [0, 1])
        c = tr.meta["clock"]
        self.assertTrue(c["shared"])
        self.assertEqual(c["offset_us"], {0: 0.0, 1: 1000.0})
        self.assertIn("anchored", c["evidence"])
        # timestamps are never modified
        r1 = min(e.ts_us for e in tr.events if e.rank == 1 and e.cat == "kernel")
        self.assertAlmostEqual(r1, 1_000_000.0 - 1000.0)

    def test_no_clock_evidence(self):
        tr = load.load_any(fx("two_rank_noclock"))
        self.assertIsNone(tr.meta["clock"]["shared"])
        self.assertIn("host_name", tr.meta["clock"]["evidence"])

    def test_rocpd_clock(self):
        tr = load.load_any(fx("rocprof/merged_results.db"))
        self.assertTrue(tr.meta["clock"]["shared"])
        self.assertIn("rocpd", tr.meta["clock"]["evidence"])

    def test_missing_file(self):
        tr = load.load_any(fx("does_not_exist.json"))
        self.assertTrue(any("file not found" in x for x in tr.limitations))


class TestSteps(unittest.TestCase):
    def test_gpu_markers(self):
        tr = load.load_any(fx("single_rank_TP0.trace.json"))
        self.assertEqual(len(tr.steps), 3)
        self.assertEqual({s["source"] for s in tr.steps}, {"gpu_marker"})
        self.assertEqual({s["phase"] for s in tr.steps}, {"decode"})
        self.assertEqual([s["span_us"] for s in tr.steps], [1000.0] * 3)
        self.assertEqual([s["n_events"] for s in tr.steps], [4, 4, 4])
        self.assertFalse(tr.meta["step_inferred"])
        memcpy = [e for e in tr.events if e.cat == "memcpy"][0]
        self.assertIsNone(memcpy.step_id)  # starts exactly at a window end

    def test_inferred_from_gaps(self):
        tr = load.load_any(fx("no_marker.trace.json"))
        self.assertTrue(tr.meta["step_inferred"])
        self.assertEqual(len(tr.steps), 3)
        self.assertEqual([s["n_events"] for s in tr.steps], [5, 5, 5])
        self.assertEqual([s["span_us"] for s in tr.steps], [540.0] * 3)
        self.assertTrue(all(s["inferred"] for s in tr.steps))

    def test_cpu_markers_via_correlation(self):
        tr = load.load_any(fx("cpu_marker.trace.json"))
        self.assertEqual(len(tr.steps), 2)
        self.assertEqual(tr.steps[0]["source"], "cpu_marker+correlation")
        self.assertEqual(tr.steps[0]["phase"], "prefill")
        self.assertEqual((tr.steps[0]["start_us"], tr.steps[0]["span_us"]), (1_000_300.0, 500.0))

    def test_gap_threshold(self):
        f = steps.infer_gap_threshold
        self.assertEqual(f([5000, 5000, 10, 10, 10]), 5000)
        self.assertEqual(f([5000, 5000]), 5000)  # back-to-back kernels inside steps
        self.assertIsNone(f([350, 100]))
        self.assertIsNone(f([10, 20, 30]))
        self.assertEqual(f([4000, 900, 800, 60, 5]), 800)  # biggest ratio: 800/60 > 60/5 > 4000/900

    def test_spec_decode_phase_names(self):
        # SGLang EAGLE/MTP markers: VERIFY is the decode step; DRAFT over a fresh prefill is prefill work
        p = steps.phase_of
        self.assertEqual(p("step[VERIFY bs=14]"), "decode")
        self.assertEqual(p("step[TARGET_VERIFY bs=8]"), "decode")
        self.assertEqual(p("step[DRAFT bs=1 toks=12000]"), "prefill")
        self.assertEqual(p("step[DRAFT bs=14 toks=56]"), "decode")
        self.assertEqual(p("step[EXTEND bs=2 toks=16352]"), "prefill")
        self.assertEqual(p("step[DECODE bs=1]"), "decode")

    def test_phase_selected_by_time_not_count(self):
        from drdoom.recon.triage import analyzers

        tr = model.Trace()
        tr.steps = ([{"phase": "decode", "span_us": 30.0, "rank": 0, "step_id": i} for i in range(10)]
                    + [{"phase": "prefill", "span_us": 1000.0, "rank": 0, "step_id": 10 + i} for i in range(2)])
        sel, ph, _ = analyzers._select_steps(tr, None)
        self.assertEqual((ph, len(sel)), ("prefill", 2))  # 2000 of 2300 us
        tr.steps[-1]["span_us"] = 100.0  # prefill 1100 vs decode 300: 79% < 80% -> analyze all
        sel, ph, _ = analyzers._select_steps(tr, None)
        self.assertEqual((ph, len(sel)), ("all", 12))
        mix = analyzers.phase_mix(tr)
        self.assertEqual(mix["decode"]["steps"], 10)
        self.assertAlmostEqual(mix["prefill"]["time_frac"], 1100 / 1400, places=4)


@unittest.skipUnless(os.path.exists(REAL_SMALL), "real trace not available")
class TestRealTraceSmoke(unittest.TestCase):
    def test_load_real_trace(self):
        t = time.time()
        tr = load.load_any(REAL_SMALL)
        dt = time.time() - t
        self.assertLess(dt, 60.0)
        s = tr.summary()
        self.assertGreater(s["by_cat"].get("kernel", 0), 1000)
        self.assertGreater(s["by_cat"].get("comm", 0), 0)
        self.assertEqual(tr.ranks, [0])
        self.assertGreater(len(tr.steps), 10)
        self.assertIn("decode", {st["phase"] for st in tr.steps})
        self.assertLess(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 4096)


if __name__ == "__main__":
    unittest.main()
