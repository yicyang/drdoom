"""Plane dependency rules (docs/ARCHITECTURE.md): lower planes never import upper ones."""
import ast
import os
import unittest

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "drdoom")
PLANES = ("ledger", "recon", "lab", "judge", "ship", "evolve", "campaign", "cockpit")
ALLOWED = {
    "ledger": {"ledger"},
    "lab": {"ledger", "lab"},
    "judge": {"ledger", "judge"},
    "recon": {"ledger", "lab", "recon"},
    "ship": {"ledger", "judge", "ship"},
    "evolve": {"ledger", "recon", "judge", "evolve"},
    "campaign": {"ledger", "recon", "lab", "judge", "ship", "evolve", "campaign"},
    "cockpit": set(PLANES),
}


def plane_of(rel):
    head = rel.split(os.sep)[0]
    return head[:-3] if head.endswith(".py") else head


def imported_planes(path):
    for node in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "drdoom":
            parts = node.module.split(".")
            heads = [parts[1]] if len(parts) > 1 else [a.name for a in node.names]
            for h in heads:
                if h in PLANES:
                    yield h, node.lineno


class PlaneRulesTest(unittest.TestCase):
    def test_lower_planes_do_not_import_upper_planes(self):
        bad = []
        for dp, dns, fns in os.walk(ROOT):
            dns[:] = [d for d in dns if d != "__pycache__"]
            for fn in fns:
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(dp, fn)
                src = plane_of(os.path.relpath(path, ROOT))
                if src not in ALLOWED:
                    continue
                bad += ["%s:%d imports %s" % (os.path.relpath(path, ROOT), ln, tgt)
                        for tgt, ln in imported_planes(path) if tgt not in ALLOWED[src]]
        self.assertEqual(bad, [])

    def test_util_is_a_leaf(self):
        self.assertEqual(list(imported_planes(os.path.join(ROOT, "util.py"))), [])


if __name__ == "__main__":
    unittest.main()
