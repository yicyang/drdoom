import itertools
import random
import unittest

from drdoom.judge import verify
from drdoom.ledger import schema
from tests.helpers import DrDoomTestCase


def cfg(**over):
    c = schema.normalize({"id": "x", "metric": {"name": "lat", "direction": "min", "min_improve": 0.02}})
    for k, v in over.items():
        c["verify"][k] = v
    return c


def units(ref_vals, cand_vals, ref="P", cand="C", key="a/lat"):
    out = []
    t = 0
    for b, (ra, cb) in enumerate(zip(ref_vals, cand_vals), 1):
        seq = [(ref, ra), (cand, cb)] if b % 2 else [(cand, cb), (ref, ra)]
        for arm, v in seq:
            t += 1
            out.append({"arm": arm, "block": b, "status": "ok", "values": {key: v}, "t": t})
    return out


class OrderTest(DrDoomTestCase):
    def test_two_arm_abba(self):
        self.assertEqual([a for _, a in verify.order(["A", "B"], 4)], list("ABBAABBA"))
        with self.assertRaises(ValueError):
            verify.order(["A", "B"], 3)

    def test_williams_balances_carryover(self):
        seq = verify.order(["F", "P", "C"], 6)
        self.assertEqual(len(seq), 18)
        pairs = {}
        for k in range(1, 7):
            arms = [a for b, a in seq if b == k]
            for x, y in zip(arms, arms[1:]):
                pairs[(x, y)] = pairs.get((x, y), 0) + 1
        self.assertEqual(set(pairs.values()), {2})
        self.assertEqual(len(pairs), 6)

    def test_k_min_table(self):
        self.assertEqual([verify.k_min(n) for n in (4, 6, 8, 10, 12)], [4, 5, 7, 8, 9])


class DecideTest(DrDoomTestCase):
    def test_accepted_strong(self):
        d = verify.decide(units([100, 101, 100, 99], [80, 81, 80, 79]), "P", "C", cfg())
        self.assertEqual(d["verdict"], "accepted")
        self.assertTrue(d["strong"])
        self.assertAlmostEqual(d["r"], 1.25, places=2)

    def test_stack_when_sign_test_fails(self):
        # median clearly better, but one block goes the wrong way
        # the reference arm moves against the candidate in block 2: median ratio is high but only 3/4 agree
        d = verify.decide(units([100, 96, 100, 100], [90, 97, 90, 90]), "P", "C", cfg(max_noise=0.2))
        self.assertEqual(d["verdict"], "stack")
        self.assertFalse(d["strong"])

    def test_noisy(self):
        d = verify.decide(units([100, 120, 90, 110], [80, 100, 70, 95]), "P", "C", cfg())
        self.assertEqual(d["verdict"], "noisy")

    def test_flat_and_regressed(self):
        d = verify.decide(units([100, 100.2, 99.9, 100.1], [100.1, 100, 100.2, 99.9]), "P", "C", cfg())
        self.assertEqual(d["verdict"], "flat")
        d = verify.decide(units([100, 100, 100, 100], [110, 110.2, 109.9, 110]), "P", "C", cfg())
        self.assertEqual(d["verdict"], "regressed")

    def test_drift(self):
        # both arms warm up monotonically by ~6% across the run
        d = verify.decide(units([100, 98, 96, 94], [97, 95, 93, 91]), "P", "C", cfg())
        self.assertEqual(d["verdict"], "drift")

    def test_void_when_blocks_missing(self):
        u = units([100, 100, 100, 100], [80, 80, 80, 80])
        u[-1]["status"] = "void"
        d = verify.decide(u, "P", "C", cfg(), expected_blocks=4)
        self.assertEqual(d["verdict"], "void")

    def test_per_case_regression_and_secondary_metric(self):
        u = []
        t = 0
        for b in range(1, 5):
            for arm in (("P", "C") if b % 2 else ("C", "P")):
                t += 1
                good = arm == "C"
                u.append({"arm": arm, "block": b, "status": "ok", "t": t,
                          "values": {"a/lat": 80 if good else 100, "b/lat": 90 if good else 100,
                                     "c/lat": 110 if good else 100, "c/throughput": 90 if good else 100}})
        d = verify.decide(u, "P", "C", cfg())
        keys = {c["key"] for c in d["regress_cases"]}
        self.assertIn("c/lat", keys)
        self.assertIn("c/throughput", keys)  # throughput direction inferred as max

    def test_more_samples_do_not_make_acceptance_harder(self):
        rng = random.Random(1)
        ref = [100 * (1 + rng.uniform(-0.005, 0.005)) for _ in range(12)]
        cand = [90 * (1 + rng.uniform(-0.005, 0.005)) for _ in range(12)]
        for n in (4, 8, 12):
            d = verify.decide(units(ref[:n], cand[:n]), "P", "C", cfg())
            self.assertEqual(d["verdict"], "accepted", n)


class AggregateTest(unittest.TestCase):
    """A huge gain on a tiny case must not hide a loss on the case that dominates the total."""

    def _decide(self, how, weights=None):
        c = cfg()
        c["metric"].update(aggregate=how, weights=weights or {})
        u = [dict(p, values=dict(p["values"], **q["values"])) for p, q in zip(
            units([1000.0] * 4, [1050.0] * 4, key="big/lat"), units([1.0] * 4, [0.5] * 4, key="small/lat"))]
        return verify.decide(u, "P", "C", c)

    def test_sum_compares_totals(self):
        self.assertAlmostEqual(self._decide("sum")["r"], 1001.0 / 1050.5)
        self.assertAlmostEqual(self._decide("sum", {"small": 1000})["r"], 2000.0 / 1550.0)

    def test_mean_uses_the_weights(self):
        self.assertAlmostEqual(self._decide("mean")["r"], (1000 / 1050.0 + 2.0) / 2)
        self.assertAlmostEqual(self._decide("mean", {"big": 3, "small": 1})["r"], (3 * 1000 / 1050.0 + 2.0) / 4)


class RealButSmallTest(unittest.TestCase):
    def test_consistent_gain_below_min_improve(self):
        from drdoom.judge.verify import real_but_small

        base = {"verdict": "flat", "r": 1.018, "noise": 0.001, "n_pos": 6, "k_min": 5}
        self.assertTrue(real_but_small(base))
        self.assertFalse(real_but_small(dict(base, n_pos=3)))          # sign test fails
        self.assertFalse(real_but_small(dict(base, noise=0.01)))       # within noise
        self.assertFalse(real_but_small(dict(base, verdict="accepted")))


class AAControlTest(unittest.TestCase):
    def test_sandwich_order(self):
        seq = "".join(a for _, a in verify.order(["A", "B", "R"], 4, aa=True))
        self.assertEqual(seq, "ABRRBAABRRBA")

    def test_aa_difference_bounds_what_the_comparison_resolves(self):
        ref, cand = [100.0, 100.1, 99.9, 100.0], [97.0, 97.1, 96.9, 97.0]  # 3% better, quiet arms
        base = units(ref, cand)
        self.assertEqual(verify.decide(base, "P", "C", cfg()).get("verdict"), "accepted")
        # the duplicate reference unit of each block differs from its twin by ~3%: the machine cannot
        # resolve 3%, so the same comparison is no longer accepted
        dup = [{"arm": verify.dup_label("P"), "block": b, "status": "ok", "values": {"a/lat": v}, "t": 100 + b}
               for b, v in enumerate([103.0, 97.0, 103.2, 96.9], 1)]
        d = verify.decide(base + dup, "P", "C", cfg())
        self.assertEqual(d["aa"]["n"], 4)
        self.assertGreater(d["aa"]["spread"], 0.025)
        self.assertGreaterEqual(d["noise"], d["aa"]["spread"])
        self.assertNotEqual(d["verdict"], "accepted")
        # a quiet duplicate keeps the verdict and reports a small A/A difference
        quiet = [dict(u, values={"a/lat": u2}) for u, u2 in zip(dup, [100.05, 100.0, 99.95, 100.0])]
        d = verify.decide(base + quiet, "P", "C", cfg())
        self.assertEqual(d["verdict"], "accepted")
        self.assertLess(d["aa"]["spread"], 0.001)
