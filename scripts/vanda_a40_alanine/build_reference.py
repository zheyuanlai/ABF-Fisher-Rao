#!/usr/bin/env python
"""Rebuild results/alanine/reference/reference.npz on a machine that has only the git checkout.

``*.npz`` is gitignored, so the accepted 2-D umbrella/MBAR reference is not in the repository.  Its free-energy
surface was exported, float64-exact ('%.18e'), to deliverables/UROPS_2026_Alanine_CV/data/reference/reference_F2_kJ.csv
(scripts/export_reference_2d.py there; NaN = unvisited cell, +inf in the npz), with its sha256 in
reference_F2_info.json.  This script checks that sha256 and writes the three keys the 1-D engine, the basin map and
the scorers read:
    F      (97, 97) kJ/mol, rows phi, columns psi, +inf where unvisited
    mask8  finite & (F - min F <= 8 kT)                     (scripts/run_alanine_reference.py, same expression)
    meta   the JSON of results/alanine/reference/meta.json   (tracked)
The umbrella trajectories, counts and overlap matrix of the original file are not rebuilt (nothing here reads them).

    python scripts/vanda_a40_alanine/build_reference.py
"""
import hashlib
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SRC = os.path.join(ROOT, "deliverables/UROPS_2026_Alanine_CV/data/reference")
OUT = os.path.join(ROOT, "results/alanine/reference")


def main():
    info = json.load(open(os.path.join(SRC, "reference_F2_info.json")))
    csv = os.path.join(SRC, "reference_F2_kJ.csv")
    sha = hashlib.sha256(open(csv, "rb").read()).hexdigest()
    if sha != info["csv_sha256"]["reference_F2_kJ.csv"]:
        raise SystemExit(f"{csv}: sha256 {sha} differs from the recorded one")
    F = np.loadtxt(csv, delimiter=",")
    meta = json.load(open(os.path.join(OUT, "meta.json")))
    n, kT = int(meta["n_grid"]), float(meta["kT_kJ"])
    if F.shape != (n, n) or int(np.isnan(F).sum()) != int(info["nan_cells"]):
        raise SystemExit(f"unexpected surface: shape {F.shape}, {int(np.isnan(F).sum())} NaN cells")
    F = np.where(np.isnan(F), np.inf, F)
    finite = np.isfinite(F)
    mask8 = finite & (F - F[finite].min() <= 8 * kT)
    i, j = np.unravel_index(np.argmin(np.where(finite, F, np.inf)), F.shape)
    g = np.degrees(-np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n)
    if not np.allclose([g[i], g[j]], meta["global_min_deg"], atol=1e-9):
        raise SystemExit(f"global minimum at ({g[i]}, {g[j]}) deg, meta.json says {meta['global_min_deg']}")
    out = os.path.join(OUT, "reference.npz")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; not overwriting")
    np.savez_compressed(out, F=F, mask8=mask8, meta=json.dumps(meta))
    print(f"wrote {out}: F {F.shape}, {int(finite.sum())} finite cells, {int(mask8.sum())} cells within 8 kT, "
          f"csv sha256 ok, minimum ({g[i]:.2f}, {g[j]:.2f}) deg")


if __name__ == "__main__":
    main()
