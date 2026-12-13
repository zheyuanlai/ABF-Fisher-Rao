#!/usr/bin/env python3
"""Alanine phi W_eps thresholds of Experiment II, by the predeclared rule (plan section 6.5, PREREGISTRATION section 6):
a candidate eps is admissible iff eps >= 1.5 x the reference noise floor of the equilibrium-weighted e_F (0.20 kJ/mol,
AUDIT.md section 4) and at least half of the historical NSCC ABF phi runs (results/alanine_marginal/L_abf, 16 seeds,
N 2048, 100 ps) reach it persistently (e_F <= eps at every save from some save on).  Candidates 1.0 / 0.5 / 0.25; if
0.25 fails, 0.35 (the A100 study's strict threshold) replaces it.  Login node (reads one npz).

    python scripts/paper_campaign/alanine_thresholds.py   # -> results/paper_campaign/alanine/thresholds.json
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
import analyze_alanine_1d as A1          # noqa: E402
import analyze_alanine_burnin as AB      # noqa: E402

NOISE_FLOOR = 0.20
CANDIDATES = (1.0, 0.5, 0.25)
REPLACEMENT = 0.35


def persistent_time(t, e, eps):
    ok = e <= eps
    for k in range(len(t)):
        if ok[k:].all():
            return float(t[k])
    return None


def main():
    f = sorted(glob.glob(os.path.join(ROOT, "results", "alanine_marginal", "L_abf", "raw", "*.npz")))
    if len(f) != 1:
        raise SystemExit(f"expected one L_abf run file, found {len(f)}")
    d = np.load(f[0], allow_pickle=True)
    pk = A1.references()["phi"]["pack"]
    t = np.asarray(d["times"], float)
    e = AB._aligned_l2_batch(np.asarray(d["pmf"], float), pk["F"], pk["weights"]["equilibrium"])
    rows = {}

    def check(eps):
        W = [persistent_time(t, e[:, r], eps) for r in range(e.shape[1])]
        n = sum(w is not None for w in W)
        rows[eps] = dict(eps=eps, floor_ok=bool(eps >= 1.5 * NOISE_FLOOR - 1e-12), persistent=n, seeds=e.shape[1],
                         reach_ok=bool(n >= e.shape[1] / 2), W_ps=W)
        rows[eps]["admissible"] = rows[eps]["floor_ok"] and rows[eps]["reach_ok"]
        return rows[eps]["admissible"]

    frozen = [eps for eps in CANDIDATES[:2] if check(eps)]
    frozen.append(CANDIDATES[2] if check(CANDIDATES[2]) else (REPLACEMENT if check(REPLACEMENT) else None))
    out = dict(rule=__doc__.split("\n\n")[0], source=os.path.relpath(f[0], ROOT), weight="equilibrium",
               e_F_T=dict(median=float(np.median(e[-1])), min=float(e[-1].min()), max=float(e[-1].max())),
               candidates=[rows[k] for k in sorted(rows, reverse=True)], frozen=frozen)
    p = os.path.join(ROOT, "results", "paper_campaign", "alanine", "thresholds.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        json.dump(out, fh, indent=1)
    for r in out["candidates"]:
        print(f"eps {r['eps']}: floor {'ok' if r['floor_ok'] else 'FAIL'}, persistent {r['persistent']}/{r['seeds']}"
              f" -> {'admissible' if r['admissible'] else 'not admissible'}")
    print("frozen", frozen)


if __name__ == "__main__":
    main()
