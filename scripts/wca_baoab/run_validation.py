#!/usr/bin/env python
"""BAOAB time-step validation on the WCA dimer (configs/wca_baoab/validation_prereg.json).

    python scripts/wca_baoab/run_validation.py [--workers 64] [--dts 0.02,0.01,0.005] [--gamma 1.0]
"""
import argparse
import time

from common import OUT, atomic_save, commit, dumps, mc_bin_mean_force, np, os

SEEDS = range(9800, 9864)
N, T, BURN = 16, 10100.0, 100.0


def job(args):
    dt, gamma, seed, table = args
    import wca_baoab_numba as wb
    t0 = time.perf_counter()
    cfg = dict(wb.DEFAULT_CFG, dt=dt, gamma=gamma, estimator_burn_in_time=BURN, abf_warmup_time=BURN,
               fr_interval=max(0.01, dt))           # unused by FROZEN arms; must be a multiple of dt
    arms = [dict(name="unbiased", kind="frozen"), dict(name="flat", kind="frozen")]
    res = wb.run(seed, N, T, arms, cfg, save_every=T / 4.0, bias_tables={"flat": table})
    meta = dict(dt=dt, gamma=gamma, seed=seed, N=N, T=T, burn=BURN, arms=[a["name"] for a in arms], commit=commit(),
                wall_s=time.perf_counter() - t0, prereg="configs/wca_baoab/validation_prereg.json")
    keep = ("M_prod", "C_prod", "U_mean", "K_mean", "p2_mean", "p4_mean", "fl_absmax", "rmin", "n_close", "n_force_evals",
            "nonfinite", "n_c2s", "n_s2c", "times", "z_hist")
    atomic_save(os.path.join(OUT, "validation", f"g{gamma:g}_dt{dt:g}", f"s{seed}.npz"), meta_json=dumps(meta),
                bias_table=table, **{k: np.asarray(res[k]) for k in keep})
    return dt, seed, meta["wall_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--dts", default="0.02,0.01,0.005")
    ap.add_argument("--gamma", type=float, default=1.0)
    a = ap.parse_args()
    table, n_mc = mc_bin_mean_force()
    assert n_mc == 64
    dts = [float(x) for x in a.dts.split(",")]
    J = [(dt, a.gamma, s, table) for dt in dts for s in SEEDS
         if not os.path.exists(os.path.join(OUT, "validation", f"g{a.gamma:g}_dt{dt:g}", f"s{s}.npz"))]
    J.sort(key=lambda j: j[0])                      # longest (smallest dt) first
    print(len(J), "jobs", flush=True)
    import wca_baoab_numba as wb
    wb.run(1, 2, 0.2, [dict(name="unbiased", kind="frozen")], dict(wb.DEFAULT_CFG, abf_warmup_time=0.1, estimator_burn_in_time=0.1),
           save_every=0.1)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(a.workers) as ex:
        for k, fu in enumerate(as_completed([ex.submit(job, j) for j in J])):
            dt, s, w = fu.result()
            print(f"[{k + 1}/{len(J)}] dt {dt:g} seed {s}: {w:.0f} s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
