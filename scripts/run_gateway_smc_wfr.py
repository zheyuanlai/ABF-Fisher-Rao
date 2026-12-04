#!/usr/bin/env python
"""Entropic gateway: ABF vs ABF + birth-death FR vs ABF + SMC-WFR (configs/gateway_smc_wfr/prereg.json).

    python scripts/run_gateway_smc_wfr.py --block G1 [--workers 32]
    python scripts/run_gateway_smc_wfr.py --block G2 [--workers 32]

CPU only (numba); one process per seed, all arms of a seed on shared initial conditions and Langevin noise.
"""
import argparse
import json
import os
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "results", "gateway_smc_wfr")
DT, T = 2.5e-5, 40.0
CELL = dict(beta=16.0, H=0.5, omega_out=1.0, omega_in=32.0, s=0.1, dt=DT)
M = 4e-4 / DT
FR = dict(gamma=1.5, eta=0.1, fr_every=int(round(10 * M)), score_clip=3.0, max_event_fraction=0.08,
          ramp_steps=float(10000 * M), cap_min=1, min_count=1.0)
ESS_WINDOW = int(round(4000 * M))
ARMS_G1 = [dict(name="abf", kind="abf", n_bins=180), dict(name="bd", kind="bd", n_bins=180),
           dict(name="smc45", kind="smc", n_bins=180, fr_bins=45),
           dict(name="smc45_post", kind="smc", n_bins=180, fr_bins=45, predep=False),
           dict(name="smc18", kind="smc", n_bins=180, fr_bins=18), dict(name="smc90", kind="smc", n_bins=180, fr_bins=90),
           dict(name="smc180", kind="smc", n_bins=180, fr_bins=180),
           dict(name="smc45_mn", kind="smc", n_bins=180, fr_bins=45, resampler="multinomial")]
BLOCKS = {"G1": dict(N=2048, seeds=(9600, 9631), arms=ARMS_G1),
          "G2": dict(N=512, seeds=(9700, 9731), arms=ARMS_G1[:4])}


def job(args):
    block, seed = args
    import gateway_smc_numba as gs
    b = BLOCKS[block]
    n = int(round(T / DT))
    t0 = time.perf_counter()
    res = gs.run(seed, b["N"], n, b["arms"], CELL, FR, ess_window=ESS_WINDOW)
    try:
        commit = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    meta = dict(block=block, seed=seed, N=b["N"], n_steps=n, T=T, cell=CELL, fr=FR, arms=b["arms"], commit=commit,
                wall_s=time.perf_counter() - t0, cap=int(res["cap"]), ess_window=ESS_WINDOW,
                prereg="configs/gateway_smc_wfr/prereg.json", device="cpu", precision="float64")
    p = os.path.join(OUT, block, "raw", f"s{seed}.npz")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    keep = ("save_at", "u", "times", "M", "C", "ess", "wmax", "ess_run", "wmax_run", "P", "repl", "marg", "maxbias", "n_events")
    np.savez_compressed(p[:-4] + ".tmp.npz", meta_json=json.dumps(meta), **{k: res[k] for k in keep})
    os.replace(p[:-4] + ".tmp.npz", p)
    return block, seed, meta["wall_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", required=True, choices=sorted(BLOCKS))
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    lo, hi = BLOCKS[a.block]["seeds"]
    J = [(a.block, s) for s in range(lo, hi + 1) if not os.path.exists(os.path.join(OUT, a.block, "raw", f"s{s}.npz"))]
    print(len(J), "jobs", flush=True)
    import gateway_smc_numba as gs
    gs.run(1, 8, 400, BLOCKS[a.block]["arms"], CELL, FR)          # compile once before forking
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(a.workers) as ex:
        for k, fu in enumerate(as_completed([ex.submit(job, j) for j in J])):
            blk, s, w = fu.result()
            print(f"[{k + 1}/{len(J)}] {blk} seed {s}: {w:.0f} s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
