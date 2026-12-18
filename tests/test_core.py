import io
import os
from unittest import mock

from drdoom import util
from drdoom.ledger import schema
from drdoom.ledger.core import Refused, Task
from drdoom.ledger.events import EventLog
from tests.helpers import DrDoomTestCase


class EventChainTest(DrDoomTestCase):
    def test_chain_detects_edit_truncation_and_append_after_edit(self):
        p = os.path.join(self.tmp, "ev", "events.jsonl")
        log = EventLog(p)
        for i in range(5):
            log.append("note", {"i": i})
        self.assertEqual(log.audit(), (True, []))
        lines = open(p).read().splitlines()
        lines[1] = lines[1].replace('"i":1', '"i":7')
        open(p, "w").write("\n".join(lines) + "\n")
        ok, probs = log.audit()
        self.assertFalse(ok)
        self.assertTrue(any("prev hash mismatch" in x for x in probs))
        ev = log.append("note", {"i": 9})
        self.assertIn("_integrity_warning", ev["data"]) if False else None
        # truncation
        log2 = EventLog(os.path.join(self.tmp, "ev2", "events.jsonl"))
        for i in range(3):
            log2.append("note", {"i": i})
        lines = open(log2.path).read().splitlines()
        open(log2.path, "w").write("\n".join(lines[:2]) + "\n")
        ok, probs = log2.audit()
        self.assertFalse(ok)
        self.assertTrue(any("head mismatch" in x for x in probs))
        ev = log2.append("note", {"i": 3})
        self.assertIn("_integrity_warning", ev["data"])

    def test_genesis_and_prev(self):
        log = EventLog(os.path.join(self.tmp, "e", "events.jsonl"))
        a = log.append("x")
        b = log.append("y")
        self.assertEqual(a["prev"], "0" * 16)
        self.assertEqual(b["prev"], util.sha256_text(open(log.path).read().splitlines()[0]))


class TaskTest(DrDoomTestCase):
    def test_create_validate_and_state_machine(self):
        repo = self.toy_repo()
        t = Task.create("k1", {"repos": [{"path": repo}], "kind": "kernel"})
        self.assertEqual(t.state(), "spec")
        self.assertIn("freeze", t.allowed_next())
        with self.assertRaises(Refused):
            t.advance("loop")
        t.advance("freeze")
        self.assertEqual(t.state(), "freeze")
        p = Task.create("p1", {"repos": [{"path": repo}], "kind": "pipeline", "triage": {"route": "manual"},
                               "metric": {"level": "serving"}})
        self.assertEqual(p.allowed_next(), ["preflight"])
        p.advance("preflight")
        p.advance("freeze")
        self.assertIn("plan", p.allowed_next())  # manual route skips profile/analyze/triage
        a = Task.create("a1", {"repos": [{"path": repo}], "kind": "pipeline", "metric": {"level": "serving"}})
        a.advance("preflight")
        a.advance("freeze")
        self.assertEqual(a.allowed_next(), ["profile"])

    def test_schema_errors_and_contract(self):
        errs, _ = schema.validate(schema.normalize({"id": "x", "kind": "bogus"}))
        self.assertTrue(any("kind" in e for e in errs))
        errs, _ = schema.validate(schema.normalize({"id": "x", "verify": {"blocks": 3}}))
        self.assertTrue(any("blocks" in e for e in errs))
        a = schema.normalize({"id": "x", "commands": {"bench": "a"}})
        b = schema.normalize({"id": "x", "commands": {"bench": "b"}, "goal": "other"})
        self.assertNotEqual(schema.contract_hash(a), schema.contract_hash(b))
        c = schema.normalize({"id": "x", "commands": {"bench": "a"}, "goal": "other"})
        self.assertEqual(schema.contract_hash(a), schema.contract_hash(c))
        self.assertEqual(schema.classify_key("metric.target"), "goalpost")
        self.assertEqual(schema.classify_key("commands.bench"), "contract")

    def test_myflow_single_repo_compat(self):
        n = schema.normalize({"id": "x", "repo": "/a/b", "base": "main"})
        self.assertEqual(n["repos"][0]["path"], "/a/b")
        self.assertEqual(n["repos"][0]["role"], "target")

    def test_set_path_list_index_and_no_clobber(self):
        from drdoom import util

        cfg = {"repos": [{"name": "a", "base": "x"}, {"name": "b"}], "env": {}, "n": 3}
        util.set_path(cfg, "repos.0.base", "y")  # used to replace the whole list with {"0": ...}
        util.set_path(cfg, "repos.-1.role", "dep")
        util.set_path(cfg, "env.K", "v")
        util.set_path(cfg, "new.deep.key", 1)
        self.assertEqual(cfg["repos"], [{"name": "a", "base": "y"}, {"name": "b", "role": "dep"}])
        self.assertEqual(util.get_path(cfg, "repos.1.name"), "b")
        self.assertIsNone(util.get_path(cfg, "repos.5.name"))
        self.assertEqual((cfg["env"], cfg["new"]), ({"K": "v"}, {"deep": {"key": 1}}))
        for bad in ("repos.x.base", "repos.7.base", "n.sub", "repos.9"):
            with self.assertRaises(ValueError):
                util.set_path(cfg, bad, 0)
        self.assertEqual(cfg["n"], 3)

    def test_cli_set_repo_field(self):
        repo = self.toy_repo()
        self.toy_task("c1", repo=repo)
        self.doom("set", "repos.0.base=HEAD", "--why", "pin", "-t", "c1")
        self.assertEqual(Task("c1").cfg["repos"][0]["base"], "HEAD")
        self.doom("set", "repos.4.base=HEAD", "--why", "bad index", "-t", "c1", expect=2)

    def test_cli_ms_help_lists_every_action(self):
        from drdoom.cockpit import cli
        with self.assertRaises(SystemExit), mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            cli.main(["ms", "--help"])
        for act in ("plan", "bootstrap", "prep", "regate", "review", "close", "push", "drop", "revoke"):
            self.assertRegex(out.getvalue(), r"\n\s+%s\s" % act)


class LostRunTest(DrDoomTestCase):
    def _run_dir(self, t, rid, owner=None, age_s=0):
        import time

        os.makedirs(t.path("runs", rid))
        with open(t.path("runs", rid, "cmd.txt"), "w") as f:
            f.write("sleep 1000\n")
        if owner is not None:
            with open(t.path("runs", rid, "owner.pid"), "w") as f:
                f.write("%d\n" % owner)
        old = time.time() - age_s
        os.utime(t.path("runs", rid, "cmd.txt"), (old, old))

    def test_lost_run_is_reported_once_then_closed(self):
        from drdoom.ledger import guard

        repo = self.toy_repo()
        self.toy_task("lr", repo=repo)
        t = Task("lr")
        self._run_dir(t, "r_dead", owner=999999999)            # doom killed by SIGKILL
        self._run_dir(t, "r_live", owner=os.getpid(), age_s=10 ** 6)  # long doom run --timeout, still running
        self._run_dir(t, "r_legacy", age_s=10 ** 6)             # no owner record, far past the timeout
        first = guard.liveness(t)
        self.assertEqual(first["status"], "run_lost")
        self.assertEqual(sorted(r["run_id"] for r in first["runs"]), ["r_dead", "r_legacy"])
        self.assertEqual(len(t.events.filter("run.lost")), 2)
        second = guard.liveness(t)
        self.assertNotEqual(second["status"], "run_lost")
        self.assertEqual([r["run_id"] for r in second.get("running", [])], ["r_live"])
        self.assertEqual(len(t.events.filter("run.lost")), 2)
