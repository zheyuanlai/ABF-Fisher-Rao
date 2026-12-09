"""Stage barrier: wait until every job of the given lists is complete (or failed in every runner).

    python scripts/vanda_a40_alanine/wait_stage.py --lists a.jsonl,b.jsonl [--timeout-h 24]

Exit 0 when all records are complete; exit 4 at the timeout or when no claim is held for a missing record for
10 minutes (every runner gave up on it).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ala_common as AC  # noqa: E402
import runner as RN  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lists", required=True)
    ap.add_argument("--claims", default=None)
    ap.add_argument("--timeout-h", type=float, default=24.0)
    a = ap.parse_args()
    jobs = []
    for p in a.lists.split(","):
        with open(p) as f:
            jobs += [json.loads(ln) for ln in f if ln.strip()]
    t0, orphan_since = time.time(), None
    while True:
        miss = [j for j in jobs if RN._status(AC, j, AC.OUT_ROOT) != "complete"]
        if not miss:
            print(f"BARRIER ok: {len(jobs)} records complete", flush=True)
            return 0
        held = [j for j in miss if a.claims and os.path.isdir(os.path.join(a.claims, RN._key(AC, j)))]
        if not held:
            orphan_since = orphan_since or time.time()
            if time.time() - orphan_since > 600:
                print(f"BARRIER failed: {len(miss)} records missing and unclaimed, e.g. {RN._key(AC, miss[0])}", flush=True)
                return 4
        else:
            orphan_since = None
        if time.time() - t0 > a.timeout_h * 3600:
            print(f"BARRIER timeout: {len(miss)} records missing", flush=True)
            return 4
        time.sleep(60)


if __name__ == "__main__":
    sys.exit(main())
