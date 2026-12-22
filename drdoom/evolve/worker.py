"""Runs one version of the judge over a batch of decisions. Executed as a script by ``replay.run_judge``
with PYTHONPATH pointing at the version under test, so the version being judged never judges itself.

usage: python3 worker.py <expected package root> <jobs.json> <results.json>"""
import json
import os
import sys


def main() -> int:
    root, src, dst = sys.argv[1:4]
    sys.path[:] = [root] + [p for p in sys.path if os.path.abspath(p or ".") != os.path.dirname(os.path.abspath(__file__))]
    import drdoom
    from drdoom.judge import verify
    from drdoom.judge.gates import work

    if os.path.realpath(os.path.dirname(os.path.dirname(drdoom.__file__))) != os.path.realpath(root):
        sys.stderr.write("wrong drdoom imported: %s\n" % drdoom.__file__)
        return 2
    with open(src, encoding="utf-8") as f:
        batch = json.load(f)
    out = []
    for job in batch["jobs"]:
        cfg = batch["cfgs"][job["cfg"]]
        units = [dict(u, block=tuple(u["block"]) if isinstance(u["block"], list) else u["block"]) for u in job["units"]]
        try:
            d = verify.decide(units, job["ref"], job["cand"], cfg, primary=job.get("primary"),
                              max_noise=job.get("max_noise"))
            r = {"verdict": d.get("verdict"), "r": d.get("r"), "noise": d.get("noise"),
                 "regress": sorted(c["key"] for c in d.get("regress_cases") or [])}
            if job.get("work"):
                r["work"] = work.evaluate(units, job["ref"], job["cand"], cfg)["result"]
        except Exception as e:
            r = {"error": "%s: %s" % (type(e).__name__, e)}
        out.append(r)
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
