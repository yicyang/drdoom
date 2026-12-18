from drdoom.ledger import protocol
from tests.helpers import DrDoomTestCase


class ProtocolTest(DrDoomTestCase):
    def test_parse_and_aggregate(self):
        text = "\n".join([
            "noise line",
            'DD_METRIC case=a metric=lat value=10 unit=us rank=0 sample=1',
            'DD_METRIC case=a metric=lat value=12 unit=us rank=0 sample=2',
            'DD_METRIC case=a metric=lat value=20 unit=us rank=1',
            'DD_METRIC case=b value=5',
            'DD_REF case=a impl=canary value=3.5',
            'DD_ENGAGE case=a path="fused kernel" values=tile=128;warps=4',
            'DD_ACC case=a metric=em value=0.8',
            'DD_INFO key=accept_len value=2.5',
        ])
        r = protocol.parse(text)
        self.assertEqual(len(r.metrics), 4)
        self.assertEqual(r.engages[0]["path"], "fused kernel")
        self.assertEqual(r.engages[0]["values"], {"tile": "128", "warps": "4"})
        vals, errs = protocol.unit_values(r, "lat", "max", required=["a/lat", "b/lat"])
        self.assertEqual(vals["a/lat"], 20.0)  # rank0 median 11, rank1 20 -> max
        self.assertEqual(vals["b/lat"], 5.0)
        self.assertEqual(errs, [])
        vals, _ = protocol.unit_values(r, "lat", "sum")
        self.assertEqual(vals["a/lat"], 31.0)

    def test_errors(self):
        r = protocol.parse("DD_METRIC case=a value=nan\nDD_METRIC value=1\nDD_METRIC case=x value=1 unit=us\n"
                           "DD_METRIC case=x value=2 unit=ms\nDD_BOGUS a=1")
        self.assertEqual(len(r.errors), 3)
        vals, errs = protocol.unit_values(r, "m", "max", required=["zz/m"])
        self.assertTrue(any("unit conflict" in e for e in errs))
        self.assertTrue(any("missing required" in e for e in errs))
