"""Progress of the NSCC A100 alanine study's job lists (no waiting: NSCC jobs are short, there is no in-job barrier).

    python scripts/nscc_a100_alanine/status.py --lists bench,prod [--quiet]

Prints complete / claimed / missing per list and the card-seconds spent by the complete records; exit 0 iff every
job of every list is complete.  Run on the login node or at the end of a PBS stage job.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ala_common as AC  # noqa: E402
import runner as RN  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lists", required=True, help="comma-separated list names under <out_root>/jobs/")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    all_ok = True
    for name in a.lists.split(","):
        p = os.path.join(AC.OUT_ROOT, "jobs", name + ".jsonl")
        if not os.path.exists(p):
            print(f"{name}: no job list yet")
            all_ok = False
            continue
        jobs = [json.loads(ln) for ln in open(p) if ln.strip()]
        cl = os.path.join(AC.OUT_ROOT, "claims", name)
        done = [j for j in jobs if RN._status(AC, j, AC.OUT_ROOT) == "complete"]
        miss = [j for j in jobs if RN._status(AC, j, AC.OUT_ROOT) != "complete"]
        held = [j for j in miss if os.path.isdir(os.path.join(cl, RN._key(AC, j)))]
        sec = 0.0
        for j in done:
            if j["kind"] != "init":
                r = json.load(open(AC.job_paths(j)["json"]))
                sec += float(r.get("wall_total_s", 0)) + float(r.get("start_overhead_s", 0))
        print(f"{name}: {len(done)}/{len(jobs)} complete, {len(held)} running (claimed), "
              f"{len(miss) - len(held)} to do; complete runs used {sec / 3600:.1f} card-h (engine + start-up)")
        if not a.quiet:
            for j in held:
                o = open(os.path.join(cl, RN._key(AC, j), "owner")).read().strip() if os.path.exists(
                    os.path.join(cl, RN._key(AC, j), "owner")) else "?"
                print(f"   running {RN._key(AC, j)}  ({o})")
        all_ok &= not miss
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
