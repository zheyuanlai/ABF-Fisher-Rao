"""Stage barrier of the Vanda A40 pipeline: wait until every job of the given job lists has a complete record.

    python scripts/vanda_a40/wait_stage.py --lists results/vanda_a40/jobs/bench_gpu.jsonl,results/vanda_a40/jobs/bench_cpu.jsonl

Both PBS jobs of the pipeline share the job lists (runner.py --claims); a job that finishes its part early waits here
for the other one before the stage's frozen decision (routing, selection) is taken.  Exit 0 when complete, 1 on
timeout (the pipeline then stops; nothing is decided on an incomplete stage).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import va_common as NC  # noqa: E402


def status(paths):
    jobs = []
    for p in paths:
        with open(p) as f:
            jobs += [json.loads(ln) for ln in f if ln.strip()]
    specs = {}
    done = 0
    for j in jobs:
        sp = specs.setdefault(j["system"], NC.H.system_spec(j["system"]))
        done += NC.record_status(j, NC.OUT_ROOT, sp) == "complete"
    return done, len(jobs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lists", required=True)
    ap.add_argument("--timeout", type=float, default=24 * 3600.0)
    ap.add_argument("--poll", type=float, default=60.0)
    a = ap.parse_args(argv)
    paths = a.lists.split(",")
    t0 = time.time()
    last = -1.0
    while True:
        done, n = status(paths)
        if done == n:
            print(f"STAGE_COMPLETE {done}/{n} {','.join(os.path.basename(p) for p in paths)}", flush=True)
            return 0
        if time.time() - last > 600:
            print(f"WAIT {done}/{n} complete ({(time.time() - t0) / 60:.0f} min)", flush=True)
            last = time.time()
        if time.time() - t0 > a.timeout:
            print(f"STAGE_TIMEOUT {done}/{n}", flush=True)
            return 1
        time.sleep(a.poll)


if __name__ == "__main__":
    sys.exit(main())
