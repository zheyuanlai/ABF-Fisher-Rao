#!/usr/bin/env python3
"""Run paper-campaign CPU job files (configs/paper_campaign/jobs_<stage>.json) in one pool of single-threaded
processes, longest first; finished jobs (record status 'done') are skipped, so a resubmission continues.  One ledger
row per job goes to results/paper_campaign/ledger.jsonl.

    NUMBA_NUM_THREADS=1 python scripts/paper_campaign/run_cpu.py configs/paper_campaign/jobs_smoke.json --procs 128
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "paper_campaign"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
COST = {"gateway": 300.0, "lta": 700.0, "b2": 60.0}       # rough walls (s) at production size, for ordering only


def job(j):
    import cells
    t0 = time.time()
    try:
        return cells.run(j)
    except Exception as e:  # keep the pool alive; the ledger records the failure
        return dict(job=j, status=f"FAILED {type(e).__name__}: {e}", wall_s=time.time() - t0,
                    traceback=traceback.format_exc()[-3000:])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobfiles", nargs="+")
    ap.add_argument("--procs", type=int, default=int(os.environ.get("NPROCS", "16")))
    ap.add_argument("--ledger", default="results/paper_campaign/ledger.jsonl")
    a = ap.parse_args(argv)
    jobs = []
    for jf in a.jobfiles:
        with open(os.path.join(ROOT, jf)) as f:
            jobs += json.load(f)["jobs"]
    seen, uniq = {}, []
    for j in jobs:                       # the same output requested twice (e.g. a re-asked rung): run it once
        if j["out"] in seen:
            if {k: v for k, v in j.items() if k != "stage"} != {k: v for k, v in seen[j["out"]].items() if k != "stage"}:
                raise SystemExit(f"conflicting jobs for {j['out']}")
            continue
        seen[j["out"]] = j
        uniq.append(j)
    if len(uniq) != len(jobs):
        print(f"{len(jobs) - len(uniq)} duplicate job entries dropped", flush=True)
    jobs = uniq
    jobs.sort(key=lambda j: COST.get(j["bench"], 100.0), reverse=True)
    print(f"[{time.strftime('%H:%M:%S')}] {len(jobs)} jobs on {a.procs} processes", flush=True)
    led = os.path.join(ROOT, a.ledger)
    os.makedirs(os.path.dirname(led), exist_ok=True)
    t0, n, nfail, tot = time.time(), 0, 0, 0.0
    with Pool(a.procs, maxtasksperchild=4) as pool, open(led, "a") as f:
        for rec in pool.imap_unordered(job, jobs):
            n += 1
            st = rec["status"]
            nfail += st.startswith("FAILED")
            tot += float(rec.get("wall_s", 0.0)) if st == "done" else 0.0
            f.write(json.dumps(dict(out=rec["job"]["out"], status=st, wall_s=rec.get("wall_s"),
                                    host=rec.get("host"), pbs_job=os.environ.get("PBS_JOBID"),
                                    finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                               sort_keys=True) + "\n")
            f.flush()
            print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(jobs)} {st[:200]} {rec['job']['out']} "
                  f"{float(rec.get('wall_s') or 0):.0f}s", flush=True)
            if st.startswith("FAILED"):
                print(rec.get("traceback", ""), flush=True)
    print(f"ALLDONE core-h {tot / 3600:.3f} wall {time.time() - t0:.0f}s failed {nfail}", flush=True)
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
