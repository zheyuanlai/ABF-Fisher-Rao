#!/usr/bin/env python3
"""Phase 2 smoke check, alanine (stages smoke_phi, smoke_psi, smoke_2d of configs/paper_campaign/alanine_{1d,2d}.yaml).

Per stage and method: the run file loads with finite PMFs; force evaluations equal across the five methods; every
selection arm made events; selection diagnostics in range; errors e_F(t) under the equilibrium weight and the uniform
weight (1-D: every bin of the circle; 2-D: uniform8 = cells within 8 kT of the minimum) through the historical
helpers (scripts/analyze_alanine_burnin._aligned_l2_batch, analyze_alanine_1d.references, analyze_alanine_histogram
.build_masks: nothing re-implemented); I_F over [1 ps, end]; psi: the hidden phi > 0 walker fraction; cost: ms/step,
peak GPU memory, hardware.  Login node (reads npz only).

    python scripts/paper_campaign/alanine_smoke_check.py   # -> results/paper_campaign/alanine/smoke_summary.{json,md}
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))
import analyze_alanine_1d as A1           # noqa: E402
import analyze_alanine_burnin as AB       # noqa: E402
import analyze_alanine_histogram as AH    # noqa: E402

BASE = os.path.join(ROOT, "results", "paper_campaign", "alanine")
STAGES = ("smoke_phi", "smoke_psi", "smoke_2d")
ORDER = ("abf", "fr_uniform", "linear_uniform", "diffusion_uniform", "smc_uniform")


def integ(t, e, t0, t1):
    m = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)
    return float(np.trapezoid(e[m], t[m]) / (t[m][-1] - t[m][0]))


def main():
    refs = A1.references()
    rmeta = json.load(open(os.path.join(os.path.dirname(AH.REF), "meta.json")))
    pk2 = AH.build_masks(np.load(AH.REF, allow_pickle=True)["F"], float(rmeta["kT_kJ"]))
    rows, problems = [], []
    for st in STAGES:
        files = sorted(glob.glob(os.path.join(BASE, st, "raw", "*.npz")))
        runs = {}
        for f in files:
            d = np.load(f, allow_pickle=True)
            meta = json.loads(str(d["meta"]))
            runs[meta["method"]] = (d, meta, f)
        missing = [m for m in ORDER if m not in runs]
        if missing:
            problems.append(f"{st}: missing {missing}")
        nfe = {m: int(v[1]["force_evaluations"]) for m, v in runs.items()}
        if len(set(nfe.values())) > 1:
            problems.append(f"{st}: force evaluations differ {nfe}")
        for m in ORDER:
            if m not in runs:
                continue
            d, meta, f = runs[m]
            pmf = np.asarray(d["pmf"], float)
            t = np.asarray(d["times"], float)
            two_d = pmf.ndim == 4
            if two_d:
                F, wE, wU = pk2["F"], pk2["weights"]["equilibrium"], pk2["weights"]["uniform8"]
            else:
                pk = refs[meta["cv"]]["pack"]
                F, wE = pk["F"], pk["weights"]["equilibrium"]
                wU = np.where(np.isfinite(F), 1.0, 0.0)
            try:
                eE = AB._aligned_l2_batch(pmf, F, wE)          # (S, R)
                eU = AB._aligned_l2_batch(pmf, F, wU)
            except ValueError as ex:
                problems.append(f"{st} {m}: {ex}")
                continue
            ev = np.asarray(d["total_events"])
            if m != "abf" and int(ev.min()) <= 0:
                problems.append(f"{st} {m}: a seed made no selection event ({ev.tolist()})")
            rec = dict(stage=st, method=m, R=int(pmf.shape[1]), N=int(meta["n_replicas"]),
                       t_end=float(t[-1]), ms_per_step=float(meta["ms_per_step"]),
                       peak_cuda_gib=float(meta["peak_cuda_gib"]), wall_s=float(meta["wall_seconds"]),
                       force_evaluations=nfe[m], clip_fraction=float(meta["clip_fraction"]),
                       events_median=float(np.median(ev)), turnover_R_median=float(np.median(ev)) / meta["n_replicas"],
                       I_F_eq_median=float(np.median([integ(t, eE[:, r], 1.0, t[-1]) for r in range(eE.shape[1])])),
                       I_F_u_median=float(np.median([integ(t, eU[:, r], 1.0, t[-1]) for r in range(eU.shape[1])])),
                       e_F_eq_end_median=float(np.median(eE[-1])), e_F_u_end_median=float(np.median(eU[-1])),
                       config_hash=meta.get("config_hash"), path=os.path.relpath(f, ROOT))
            for k in ("sel_nearclip_frac", "sel_caphit_frac"):
                if k in d.files:
                    v = np.asarray(d[k], float)
                    if v.size and not np.all((v >= 0) & (v <= 1)):
                        problems.append(f"{st} {m}: {k} out of [0, 1]")
                    rec[k + "_median"] = float(np.median(v)) if v.size else None
            if "ess_age" in d.files:
                rec["ess_age_min_median"] = float(np.median(np.min(np.asarray(d["ess_age"], float), axis=0)))
            if "wmax" in d.files:
                rec["wmax_max_median"] = float(np.median(np.max(np.asarray(d["wmax"], float), axis=0)))
            if meta.get("cv") == "psi" and "joint_hist" in d.files:
                jh = np.asarray(d["joint_hist"], float)            # (S, R, n_phi, n_psi) walker counts
                n = jh.shape[-1]
                phi_pos = (-np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n) > 0
                frac = jh[..., phi_pos, :].sum(axis=(-1, -2)) / jh.sum(axis=(-1, -2))
                rec["hidden_phi_pos_frac_end_median"] = float(np.median(frac[-1]))
                rec["hidden_phi_pos_frac_max_median"] = float(np.median(frac.max(axis=0)))
            rows.append(rec)
    out = dict(problems=problems, rows=rows)
    os.makedirs(BASE, exist_ok=True)
    with open(os.path.join(BASE, "smoke_summary.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    hdr = ("| stage | method | R x N | I_F eq | I_F u | e_F eq (end) | events / N | near-clip | cap-hit | ESS age min | "
           "ms / step | peak GiB | psi: phi>0 frac end |")
    lines = ["# Alanine smoke summary (medians over the seeds of the batch)", "", hdr, "|" + "---|" * 13]
    for r in rows:
        g = lambda k, fmt="{:.3g}": fmt.format(r[k]) if r.get(k) is not None else "–"  # noqa: E731
        lines.append(f"| {r['stage']} | {r['method']} | {r['R']} x {r['N']} | {g('I_F_eq_median')} | {g('I_F_u_median')} | "
                     f"{g('e_F_eq_end_median')} | {g('turnover_R_median')} | {g('sel_nearclip_frac_median')} | "
                     f"{g('sel_caphit_frac_median')} | {g('ess_age_min_median')} | {g('ms_per_step')} | "
                     f"{g('peak_cuda_gib')} | {g('hidden_phi_pos_frac_end_median')} |")
    lines += ["", f"problems: {len(problems)}"] + [f"* {p}" for p in problems]
    with open(os.path.join(BASE, "smoke_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("ALANINE_SMOKE_CHECK", "PASSED" if not problems else "FAILED")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
