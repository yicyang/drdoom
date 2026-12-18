"""Parity (four-hash) and accuracy gate tests, using the fake SGLang server."""
from __future__ import annotations

import json
import os
import shutil
import socket
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from drdoom.judge.gates import accuracy, serving_parity  # noqa: E402
from drdoom.lab.adapters.serving.base import READY, ServingAdapter  # noqa: E402

FAKE = os.path.join(ROOT, "tests", "fixtures", "servers", "fake_server.py")
SCRATCH = os.path.join(ROOT, "tests", ".scratch-accuracy")
CFG = {"poll_s": 0.05, "stall_s": 5.0, "startup_s": 10.0, "stop_s": 1.0, "release_s": 0,
       "health_timeout_s": 1.0, "ready_regex": "fired up and ready to roll", "dry_run": False}


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class FakeServer:
    """Context manager: fake server up and READY, yields its base URL."""

    def __init__(self, name: str, **env: str) -> None:
        self.dir = os.path.join(SCRATCH, name)
        self.env = dict(env)

    def __enter__(self) -> str:
        os.makedirs(self.dir, exist_ok=True)
        port = free_port()
        self.a = ServingAdapter(dict(CFG, port=port), self.dir, env=self.env,
                                snapshot_fn=lambda: None)
        self.a.start([sys.executable, FAKE, "--port", str(port)])
        assert self.a.wait_ready() == READY, self.a.outcome_reason
        return self.a.base_url

    def __exit__(self, *exc) -> None:
        self.a.stop()


class AccBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(SCRATCH, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(SCRATCH, ignore_errors=True)


class TestParity(AccBase):
    def test_pass_and_fail(self):
        prompts = serving_parity.DEFAULT_PROMPTS[:4]
        with FakeServer("det") as url:
            ref1 = serving_parity.collect(url, prompts, seed=0, max_tokens=16)
            ref2 = serving_parity.collect(url, prompts, seed=0, max_tokens=16)
            g = serving_parity.four_hash(lambda: serving_parity.collect(url, prompts, max_tokens=16),
                                         lambda: serving_parity.collect(url, prompts, max_tokens=16))
            other = serving_parity.collect(url, prompts, seed=1, max_tokens=16)
        self.assertEqual(g["result"], "pass", g)
        self.assertTrue(g["detail"]["ref_deterministic"])
        self.assertEqual(g["detail"]["token_match_rate"], 1.0)
        self.assertIsNone(g["detail"]["first_divergence"])
        # Candidate differs only in the last prompt.
        cand = ref1[:3] + other[3:]
        f = serving_parity.parity(ref1, ref2, cand, cand)
        self.assertEqual(f["result"], "fail")
        self.assertEqual(f["detail"]["reason"], "outputs_differ")
        self.assertEqual(f["detail"]["first_divergence"]["prompt"], 3)
        self.assertLess(f["detail"]["token_match_rate"], 1.0)
        self.assertGreater(f["detail"]["token_match_rate"], 0.5)
        # Candidate that is not even deterministic with itself.
        f2 = serving_parity.parity(ref1, ref2, ref1, cand)
        self.assertEqual(f2["result"], "fail")
        self.assertEqual(f2["detail"]["reason"], "candidate_nondeterministic")

    def test_baseline_nondeterministic_is_na(self):
        with FakeServer("nondet", FAKE_NONDET="1") as url:
            r1 = serving_parity.collect(url, ["a", "b"], max_tokens=8)
            r2 = serving_parity.collect(url, ["a", "b"], max_tokens=8)
        g = serving_parity.parity(r1, r2, r1, r1)
        self.assertEqual(g["result"], "n/a")
        self.assertEqual(g["detail"]["reason"], "baseline_nondeterministic")
        self.assertTrue(g["detail"]["smoke_required"])


class TestSmoke(AccBase):
    def test_prompt_set_shape(self):
        p = accuracy.load_prompts()
        self.assertEqual(set(p["categories"]), {"math", "code", "chinese", "reasoning"})
        ids = [it["id"] for lst in p["categories"].values() for it in lst]
        self.assertEqual(len(ids), len(set(ids)))
        for lst in p["categories"].values():
            self.assertGreaterEqual(len(lst), 5)

    def test_garbled_server_fails(self):
        with FakeServer("garbled", FAKE_GARBLED="1") as url:
            g = accuracy.smoke(url, max_tokens=64)
        self.assertEqual(g["result"], "fail")
        for cat in ("math", "code", "chinese", "reasoning"):
            self.assertEqual(g["detail"]["categories"][cat]["result"], "fail")
        reasons = g["detail"]["categories"]["math"]["failures"][0]["reasons"]
        self.assertTrue(any(r.startswith("garbled_nonprintable") for r in reasons), reasons)
        self.assertTrue(any(r.startswith("garbled_repetition") for r in reasons), reasons)
        self.assertIn("truncated", reasons)

    def test_correct_server_passes(self):
        p = accuracy.load_prompts()
        answers = {}
        for lst in p["categories"].values():
            for it in lst:
                parts = ["Let me work through this carefully."]
                if it.get("expected") is not None:
                    parts.append("The answer is %s." % it["expected"])
                parts += it.get("must_contain") or []
                answers[it["prompt"]] = " ".join(parts)
        path = os.path.join(SCRATCH, "answers.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(answers, f, ensure_ascii=False)
        with FakeServer("answers", FAKE_ANSWERS=path) as url:
            g = accuracy.smoke(url)
        self.assertEqual(g["result"], "pass", json.dumps(g["detail"], ensure_ascii=False)[:800])

    def _answers_with_code3(self, name, code3):
        p = accuracy.load_prompts()
        answers = {}
        for lst in p["categories"].values():
            for it in lst:
                parts = ["The answer is %s." % it["expected"]] if it.get("expected") is not None else []
                answers[it["prompt"]] = " ".join(parts + list(it.get("must_contain") or []))
        item = [it for lst in p["categories"].values() for it in lst if it["id"] == "code-3"][0]
        answers[item["prompt"]] = code3
        path = os.path.join(SCRATCH, name + ".json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(answers, f, ensure_ascii=False)
        return path

    def test_near_tie_wrong_answer_is_borderline(self):
        # Seen on Qwen3.8 baseline: greedy "20" for "30" with first-token logprobs 2:-0.62, 3:-1.49.
        tie = {"text": "20", "tokens": [["2", -0.62, [["2", -0.62], ["3", -1.49], ["1", -2.6]]],
                                        ["0", -0.01, [["0", -0.01]]]]}
        with FakeServer("tie", FAKE_ANSWERS=self._answers_with_code3("tie", tie)) as url:
            g = accuracy.smoke(url)
            capped = accuracy.smoke(url, thresholds={"max_borderline": 0})
        self.assertEqual(g["result"], "pass", g["detail"])
        self.assertEqual([b["id"] for b in g["detail"]["borderline"]], ["code-3"])
        self.assertEqual(g["detail"]["borderline"][0]["why"], "near_tie")
        self.assertEqual(g["detail"]["borderline"][0]["alt"], "3")
        self.assertEqual(capped["result"], "fail")

    def test_confident_wrong_answer_still_fails(self):
        wrong = {"text": "20", "tokens": [["2", -0.05, [["2", -0.05], ["3", -4.0]]], ["0", -0.01, [["0", -0.01]]]]}
        with FakeServer("wrong", FAKE_ANSWERS=self._answers_with_code3("wrong", wrong)) as url:
            g = accuracy.smoke(url)
        self.assertEqual(g["result"], "fail")
        self.assertEqual(g["detail"]["categories"]["code"]["failures"][0]["id"], "code-3")
        self.assertEqual(g["detail"]["borderline"], [])

    def test_borderline_flip_rules(self):
        toks = [{"token": "The", "logprob": -0.1, "top": [("The", -0.1)]},
                {"token": " 2", "logprob": -0.7, "top": [(" 2", -0.7), (" 3", -1.2), (" 7", -0.9)]}]
        f = accuracy.borderline_flip(toks, "30")
        self.assertEqual((f["pos"], f["alt"]), (1, " 3"))
        self.assertIsNone(accuracy.borderline_flip(toks, "30", max_gap=0.3))
        self.assertIsNone(accuracy.borderline_flip(toks, "42"))
        self.assertIsNone(accuracy.borderline_flip(toks, "30", max_pos=1))

    def test_output_checks(self):
        p = accuracy.load_prompts()
        outs = {it["id"]: {"text": "The answer is %s." % it.get("expected", "ok"), "finish_reason": "stop"}
                for lst in p["categories"].values() for it in lst}
        outs["code-5"] = "def is_even(n):\n    return n % 2 == 0"
        outs["code-6"] = "def reverse_string(s):\n    return s[::-1]"
        outs["zh-6"] = "长城是中国古代的军事防御工程，绵延上万里。"
        self.assertEqual(accuracy.smoke(outs)["result"], "pass")
        bad = dict(outs, **{"math-1": {"text": "The answer is 390.", "finish_reason": "stop"},
                            "zh-1": "", "reason-2": {"text": "Carol is", "finish_reason": "length"}})
        g = accuracy.smoke(bad)
        self.assertEqual(g["result"], "fail")
        cats = g["detail"]["categories"]
        self.assertEqual(cats["code"]["result"], "pass")
        self.assertIn("wrong_answer(expected 391)", cats["math"]["failures"][0]["reasons"])
        self.assertEqual(cats["chinese"]["failures"][0]["reasons"], ["empty"])
        self.assertIn("truncated", cats["reasoning"]["failures"][0]["reasons"])

    def test_answer_normalization(self):
        self.assertTrue(accuracy.answer_ok("So 2^10 = 1,024. The answer is 1,024.", "1024"))
        self.assertTrue(accuracy.answer_ok("<think>maybe 7</think>It is 8.", "8"))
        self.assertFalse(accuracy.answer_ok("<think>it is 8</think>It is 7.", "8"))
        self.assertTrue(accuracy.answer_ok("#### 42.0", 42))
        self.assertTrue(accuracy.answer_ok("Yes, they are.", "yes"))
        self.assertFalse(accuracy.answer_ok("Your eyes deceive you: no.", "yes"))
        self.assertTrue(accuracy.answer_ok("答案是北京。", "北京"))


class TestGsm8k(AccBase):
    def test_missing_dataset_unvalidated(self):
        r = accuracy.gsm8k("http://127.0.0.1:9", data_path=os.path.join(SCRATCH, "missing.jsonl"))
        self.assertEqual(r["status"], "unvalidated")
        self.assertEqual(r["reason"], "dataset_missing")
        g = accuracy.gate_gsm8k(r, 0.8)
        self.assertEqual(g["result"], "unvalidated")
        self.assertNotEqual(accuracy.gate_gsm8k(0.8, r)["result"], "pass")

    def test_gate_tolerance(self):
        self.assertEqual(accuracy.gate_gsm8k(0.80, 0.795)["result"], "pass")
        self.assertEqual(accuracy.gate_gsm8k(0.80, 0.78)["result"], "fail")
        self.assertEqual(accuracy.gate_gsm8k(0.80, 0.85)["result"], "pass")

    def test_em_against_fake(self):
        rows = [{"question": "Q%d: what is %d plus %d?" % (i, i, i), "answer": "%d+%d=%d\n#### %d" % (i, i, 2 * i, 2 * i)}
                for i in range(1, 8)]
        data = os.path.join(SCRATCH, "gsm8k.jsonl")
        with open(data, "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
        # The fake answers every question correctly except Q3.
        ans = {r["question"]: "Adding gives %s.\n#### %s" % (r["answer"].split("####")[1].strip(),
                                                              r["answer"].split("####")[1].strip())
               for r in rows}
        ans[rows[2]["question"]] = "I think it is #### 999"
        apath = os.path.join(SCRATCH, "gsm_answers.json")
        with open(apath, "w") as f:
            json.dump(ans, f)
        with FakeServer("gsm", FAKE_ANSWERS=apath) as url:
            r = accuracy.gsm8k(url, n=5, shots=2, seed=3, data_path=data)
            r_again = accuracy.gsm8k(url, n=5, shots=2, seed=3, data_path=data)
        self.assertEqual(r["status"], "ok", r)
        self.assertEqual(r["n"], 5)
        self.assertEqual(r["em"], r_again["em"])
        self.assertIn(r["correct"], (4, 5))  # Q3 may be an exemplar instead of a question
        self.assertEqual(accuracy.gate_gsm8k(r, r_again)["result"], "pass")


if __name__ == "__main__":
    unittest.main()
