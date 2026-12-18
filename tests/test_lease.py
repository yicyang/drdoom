import multiprocessing as mp
import os
import time

from drdoom.lab import lease, machine
from drdoom.ledger.core import Refused
from tests.helpers import DrDoomTestCase
from tests.test_machine import write_fake_amdsmi

CFG = {"max_use": 5, "max_vram_gb": 20, "wait_s": 0}


def _hold(home, amd, gpus, ev_ready, ev_release):
    os.environ["DRDOOM_HOME"] = home
    os.environ["DRDOOM_AMDSMI_CMD"] = amd
    with lease.acquire(0, gpus=gpus, gpu_cfg=CFG, wait_s=5, poll_s=0.1):
        ev_ready.set()
        ev_release.wait(10)


class LeaseTest(DrDoomTestCase):
    def setUp(self):
        super().setUp()
        os.environ["DRDOOM_AMDSMI_CMD"] = write_fake_amdsmi(self.tmp)
        machine._ID_CACHE.clear()

    def test_all_or_nothing_and_release_on_exit(self):
        ctx = mp.get_context("fork")
        ready, release = ctx.Event(), ctx.Event()
        p = ctx.Process(target=_hold, args=(os.environ["DRDOOM_HOME"], os.environ["DRDOOM_AMDSMI_CMD"], [2],
                                            ready, release))
        p.start()
        self.assertTrue(ready.wait(10))
        # GPUs 0 and 2 are idle but 2 is held by another doom process -> cannot get both
        with self.assertRaises(Refused):
            lease.acquire(0, gpus=[0, 2], gpu_cfg=CFG, wait_s=0.3, poll_s=0.1)
        # count-based pick skips the busy GPU 1 and the GPU 2 held by another doom job
        with lease.acquire(2, gpu_cfg=CFG, wait_s=0.3, poll_s=0.1) as ls:
            self.assertEqual(ls.indices, [0, 3])
        # but asking for 3 cannot be satisfied (0, 3 free; 1 busy; 2 held)
        with self.assertRaises(Refused):
            lease.acquire(3, gpu_cfg=CFG, wait_s=0.3, poll_s=0.1)
        st = lease.status()
        self.assertTrue(any(v for v in st["locks"].values()))
        release.set()
        p.join(10)
        with lease.acquire(0, gpus=[0, 2], gpu_cfg=CFG, wait_s=2, poll_s=0.1) as ls:
            self.assertEqual(ls.indices, [0, 2])
            self.assertEqual(ls.env()["HIP_VISIBLE_DEVICES"], "0,2")

    def test_busy_gpu_refused_and_machine_exclusive_blocks(self):
        with self.assertRaises(Refused):
            lease.acquire(0, gpus=[1], gpu_cfg=CFG, wait_s=0.2, poll_s=0.1)
        with lease.acquire(0, gpus=[0], gpu_cfg=CFG, wait_s=1, poll_s=0.1):
            with self.assertRaises(Refused):
                lease.acquire(0, machine_exclusive=True, gpu_cfg=CFG, wait_s=0.3, poll_s=0.1)
        with lease.acquire(0, machine_exclusive=True, gpu_cfg=CFG, wait_s=1, poll_s=0.1):
            pass

    def test_tainted_gpu_skipped(self):
        lease.set_tainted("0000:0a:00.0", "not released")
        with self.assertRaises(Refused):
            lease.acquire(0, gpus=[0], gpu_cfg=CFG, wait_s=0.2, poll_s=0.1)
        lease.set_tainted("0000:0a:00.0", None)
        with lease.acquire(0, gpus=[0], gpu_cfg=CFG, wait_s=1, poll_s=0.1):
            pass
