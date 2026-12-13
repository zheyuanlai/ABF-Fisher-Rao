#!/usr/bin/env python3
"""Phase 2 physical check (docs/paper_campaign/EXPERIMENT_PLAN.md section 3): the gateway conditional-variance recorder
(y_sum_inst, y2_sum_inst per x-bin and save) against the closed form of the independent validation harness
src/gateway_validation.bin_averages: Var(Y | bin) of the Euler-Maruyama chain at h, with the within-bin x weight
flat (late ABF) and Gibbs (unbiased) both reported.  Y | X = x does not depend on an x-only bias, and cloning copies
(x, y) together, so every arm must reproduce it.

Pooled over the smoke seeds and every save at t >= T_MIN; per bin z = (v_hat - v_em) / (v_em sqrt(2 / (n - 1)))
(Gaussian sampling error, saves treated as independent: y relaxes in 1 / omega^2 <= 1 << 0.2 between saves).

    python scripts/paper_campaign/phys_check.py   # -> results/paper_campaign/smoke/phys_check.json
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "paper_campaign"))
import cells  # noqa: E402
import gateway_validation as GV  # noqa: E402

T_MIN = 10.0
N_MIN = 400


def main():
    B = cells.benchmarks()["gateway"]
    c = B["engine_cfg"]
    p = dict(beta=c["beta"], H=c["H"], omega_out=c["omega_out"], omega_in=c["omega_in"], s=c["s"])
    ref = GV.bin_averages(p, int(c["nb"]), h=float(c["h"]))
    out, ok = {}, True
    for d in sorted(glob.glob(os.path.join(ROOT, "results", "paper_campaign", "smoke", "gateway", "*"))):
        arm = os.path.basename(d)
        n = s1 = s2 = 0.0
        files = sorted(glob.glob(os.path.join(d, "s*.npz")))
        if not files:
            continue
        for f in files:
            with np.load(f, allow_pickle=False) as z:
                m = np.asarray(z["save_t"]) >= T_MIN
                n = n + np.asarray(z["hist_inst"], float)[m].sum(axis=0)
                s1 = s1 + np.asarray(z["y_sum_inst"], float)[m].sum(axis=0)
                s2 = s2 + np.asarray(z["y2_sum_inst"], float)[m].sum(axis=0)
        use = n >= N_MIN
        mean = np.where(n > 0, s1 / np.maximum(n, 1), 0.0)
        var = np.where(n > 1, (s2 - n * mean ** 2) / np.maximum(n - 1, 1), np.nan)
        zf = (var - ref["var_em_flat"]) / (ref["var_em_flat"] * np.sqrt(2.0 / np.maximum(n - 1, 1)))
        zg = (var - ref["var_em"]) / (ref["var_em"] * np.sqrt(2.0 / np.maximum(n - 1, 1)))
        zm = mean / np.sqrt(ref["var_em_flat"] / np.maximum(n, 1))
        rec = dict(files=len(files), bins_used=int(use.sum()), samples_min=float(n[use].min()) if use.any() else 0.0,
                   z_flat_rms=float(np.sqrt(np.mean(zf[use] ** 2))), z_flat_maxabs=float(np.max(np.abs(zf[use]))),
                   z_gibbs_rms=float(np.sqrt(np.mean(zg[use] ** 2))),
                   rel_err_flat_median=float(np.median(np.abs(var[use] / ref["var_em_flat"][use] - 1))),
                   z_mean_rms=float(np.sqrt(np.mean(zm[use] ** 2))),
                   gate_bins=[dict(x=float(ref["centres"][j]), n=float(n[j]), var=float(var[j]),
                                   var_em_flat=float(ref["var_em_flat"][j]), var_em=float(ref["var_em"][j]))
                              for j in np.where(use & (np.abs(ref["centres"]) < 0.15))[0]])
        rec["pass"] = bool(rec["z_flat_rms"] < 1.5 and rec["z_mean_rms"] < 1.5)
        ok &= rec["pass"]
        out[arm] = rec
        print(f"{arm:24s} bins {rec['bins_used']:3d} n_min {rec['samples_min']:7.0f}  z_rms flat {rec['z_flat_rms']:.2f} "
              f"(max {rec['z_flat_maxabs']:.2f}) gibbs {rec['z_gibbs_rms']:.2f}  mean z_rms {rec['z_mean_rms']:.2f}  "
              f"median |rel err| {rec['rel_err_flat_median']:.3f}  {'PASS' if rec['pass'] else 'FAIL'}")
    res = dict(check="gateway Var(Y | x-bin) recorder vs gateway_validation.bin_averages (EM at h)", t_min=T_MIN,
               n_min=N_MIN, rule="pass iff RMS over bins of z (flat weight) < 1.5 and RMS z of the mean < 1.5",
               arms=out, passed=bool(ok and out))
    path = os.path.join(ROOT, "results", "paper_campaign", "smoke", "phys_check.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("PHYS_CHECK", "PASSED" if res["passed"] else "FAILED")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
