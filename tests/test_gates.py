from drdoom.judge import gates
from drdoom.judge.gates import parity
from drdoom.lab.runner import RunResult
from drdoom.ledger import schema
from tests.helpers import DrDoomTestCase


class GateTest(DrDoomTestCase):
    def test_parity_exit_codes(self):
        mk = lambda rc: RunResult(rc, False, 1.0, "", "")
        self.assertEqual(parity.evaluate(mk(0), "x", "step")["result"], "pass")
        self.assertEqual(parity.evaluate(mk(1), "x", "step")["result"], "fail")
        na = parity.evaluate(mk(3), "x", "step")
        self.assertEqual((na["result"], na["detail"]["reason"]), ("n/a", "baseline_nondeterministic"))
        self.assertEqual(parity.evaluate(mk(2), "x", "step")["result"], "unvalidated")
        self.assertEqual(parity.evaluate(None, "", "step")["result"], "unvalidated")
        # outputs could not be compared: the smoke test becomes required even where it is optional
        ok = [gates.result(g, "pass") for g in ("correctness", "engage")] + [na]
        cfg = schema.normalize({"id": "x"})
        self.assertEqual([g["gate"] for g in gates.blocking(ok, "step", cfg)], ["smoke"])
        self.assertEqual(gates.blocking(ok + [gates.result("smoke", "pass")], "step", cfg), [])

    def test_parity_numerics_change_allowed(self):
        # A recorded decision that levers may change rounding: with no parity command, parity is n/a and
        # acceptance rests on the accuracy command (smoke stays required at serving level).
        na = parity.evaluate(None, "", "step", "allowed", True)
        self.assertEqual((na["result"], na["detail"]["reason"]), ("n/a", "numerics_change_allowed"))
        self.assertEqual(parity.evaluate(None, "", "step", "allowed", False)["result"], "unvalidated")
        self.assertEqual(parity.evaluate(None, "", "step", "forbid", True)["result"], "unvalidated")
        cfg = schema.normalize({"id": "x"})
        self.assertEqual(cfg["gates"]["parity"]["numerics_change"], "forbid")
        eng = gates.result("engage", "pass")
        self.assertEqual(gates.blocking([eng, na, gates.result("smoke", "pass")], "serving", cfg), [])
        self.assertEqual([g["gate"] for g in gates.blocking([eng, na, gates.result("smoke", "fail")],
                                                            "serving", cfg)], ["smoke"])

    def test_serving_blocking_matrix(self):
        cfg = schema.normalize({"id": "x"})
        eng = gates.result("engage", "pass")
        # parity pass satisfies the smoke requirement
        self.assertEqual(gates.blocking([eng, gates.result("parity", "pass")], "serving", cfg), [])
        # baseline nondeterministic -> smoke required
        na = gates.result("parity", "n/a", {"na_ok": True})
        self.assertEqual([g["gate"] for g in gates.blocking([eng, na], "serving", cfg)], ["smoke"])
        self.assertEqual(gates.blocking([eng, na, gates.result("smoke", "pass")], "serving", cfg), [])
        # an unvalidated required gate blocks; an optional one does not
        b = gates.blocking([gates.result("engage", "unvalidated"), gates.result("parity", "pass"),
                            gates.result("correctness", "unvalidated")], "serving", cfg)
        self.assertEqual([g["gate"] for g in b], ["engage"])
        # quantization tasks require gsm8k at serving level
        q = schema.normalize({"id": "x", "category": "quant"})
        self.assertIn("gsm8k", [g["gate"] for g in gates.blocking([eng, gates.result("parity", "pass")], "serving", q)])

    def test_gate_commands_are_not_measurement_contract(self):
        a = schema.normalize({"id": "x", "commands": {"bench": "b", "parity": "p1"}})
        b = schema.normalize({"id": "x", "commands": {"bench": "b", "parity": "p2", "accuracy": "acc"}})
        self.assertEqual(schema.contract_hash(a), schema.contract_hash(b))


class SmokeCheckerRegressionTest(DrDoomTestCase):
    """False positives found on a real Qwen3.5-35B server (pilot A)."""

    def test_unicode_subscript_and_correct_repetitive_math(self):
        from drdoom.judge.gates import accuracy

        self.assertEqual(accuracy.check_output("水的化学式是 **H₂O**。", "stop", {"expected": "H2O"}), [])
        t = "2^10 = " + " \\times ".join(["2"] * 10) + " = 1024. So the answer is 1024."
        self.assertEqual(accuracy.check_output(t, "stop", {"expected": 1024}), [])
        garbage = " ".join(["the cat sat on"] * 40)
        self.assertTrue(any("garbled" in r for r in accuracy.check_output(garbage, "stop", {"expected": 7})))


class FinalReportRegressionTest(DrDoomTestCase):
    def test_regress_cases_as_dicts(self):
        from drdoom.ledger.core import Task
        from drdoom.ship import final

        repo = self.toy_repo()
        t = Task.create("rr", {"repos": [{"path": repo}], "kind": "kernel"})
        t.events.append("verify", {"verify_id": "v1", "kind": "inc", "verdict": "regressed", "r": 0.9, "n": 1,
                                   "arms": ["P", "C"], "regress_cases": [{"key": "a/lat", "r": 0.9}]})
        text = open(final.write(t, done=True), encoding="utf-8").read()
        self.assertIn("a/lat", text)
