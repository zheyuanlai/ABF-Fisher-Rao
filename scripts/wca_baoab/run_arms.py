#!/usr/bin/env python
"""Run one block of the BAOAB WCA campaign (scripts/wca_baoab/blocks.py).

    python scripts/wca_baoab/run_arms.py --block calib_g1 [--workers 16]

One process per seed; all arms of a seed start from the same positions and momenta and share the O-step noise.
"""
import argparse
import time

from common import OUT, commit, dumps, mc_bin_mean_force, np, os

from blocks import BLOCKS


def job(args):
    block, seed = args
    import wca_baoab_numba as wb
    b = BLOCKS[block]
    t0 = time.perf_counter()
    cfg = dict(wb.DEFAULT_CFG, **b["cfg"])
    tables = None
    if any(a["kind"] == "frozen" or a.get("frozen_bias", False) for a in b["arms"]):
        tab, _ = mc_bin_mean_force()                # the exact per-bin mean force (Metropolis reference)
        tables = {a["name"]: tab for a in b["arms"] if a["kind"] == "frozen" or a.get("frozen_bias", False)}
    res = wb.run(seed, b["N"], b["T"], b["arms"], cfg, save_every=b.get("save_every", 2.5), bias_tables=tables)
    res["meta_json"] = dumps(dict(block=block, seed=seed, N=b["N"], T=b["T"], arms=b["arms"], commit=commit(),
                                  wall_s=time.perf_counter() - t0, device="cpu", precision="float64"))
    p = os.path.join(OUT, block, "raw", f"s{seed}.npz")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    wb.save_result(res, p[:-4] + ".tmp.npz")
    os.replace(p[:-4] + ".tmp.npz", p)
    return seed, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", required=True, choices=sorted(BLOCKS))
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    lo, hi = BLOCKS[a.block]["seeds"]
    J = [(a.block, s) for s in range(lo, hi + 1) if not os.path.exists(os.path.join(OUT, a.block, "raw", f"s{s}.npz"))]
    print(len(J), "jobs", flush=True)
    import wca_baoab_numba as wb
    b = BLOCKS[a.block]
    wb.run(1, 8, 0.5, b["arms"], dict(wb.DEFAULT_CFG, **b["cfg"], abf_warmup_time=0.1, estimator_burn_in_time=0.1,
                                      max_event_fraction=0.3), save_every=0.5)        # compile before forking
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(a.workers) as ex:
        for k, fu in enumerate(as_completed([ex.submit(job, j) for j in J])):
            s, w = fu.result()
            print(f"[{k + 1}/{len(J)}] {a.block} seed {s}: {w / 60:.1f} min", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
