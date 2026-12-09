#!/usr/bin/env python
"""Rebuild ``results/alanine/reference/reference.npz`` from the committed CSV copy of the accepted reference.

The accepted 2-D umbrella/MBAR reference (``scripts/run_alanine_reference.py``, ~2.4 GPU-h) is gitignored, so a
scratch purge removes it.  Its free-energy grid is committed at full float64 precision in
``deliverables/UROPS_2026_Alanine_CV/data/reference/reference_F2_kJ.csv`` (rows phi, columns psi, NaN = unvisited)
and its metadata in ``results/alanine/reference/meta.json``.  Every consumer of the npz in the 1-D / 2-D engines and
their analyzers reads only ``F``, ``mask8`` and ``meta`` (``alanine.basins.from_reference``,
``run_alanine_1d_study.build_frozen_bias``); ``mask8`` is recomputed exactly as the original script does.

Checks (the script refuses to write on failure):
  * the CSV hashes match ``reference_F2_info.json``;
  * 97 x 97, NaN count and the global minimum match the info file;
  * the 1-D marginals over each hidden axis match the committed ``reference_1d.json`` profiles to 1e-9 kJ/mol.

    python scripts/alanine_marginal/rebuild_reference.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "deliverables", "UROPS_2026_Alanine_CV", "data", "reference")
OUT = os.path.join(ROOT, "results", "alanine", "reference")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    from alanine.core1d_ala import marginal_reference_1d
    info = json.load(open(os.path.join(DATA, "reference_F2_info.json")))
    for name, want in info["csv_sha256"].items():
        got = sha(os.path.join(DATA, name))
        if got != want:
            raise SystemExit(f"{name}: sha256 {got} != {want}")
    F = np.loadtxt(os.path.join(DATA, "reference_F2_kJ.csv"), delimiter=",")
    meta = json.load(open(os.path.join(OUT, "meta.json")))
    kT, n = float(meta["kT_kJ"]), int(meta["n_grid"])
    if F.shape != (n, n) or tuple(info["shape"]) != (n, n):
        raise SystemExit(f"shape {F.shape} != {(n, n)}")
    finite = np.isfinite(F)
    if int((~finite).sum()) != int(info["nan_cells"]):
        raise SystemExit(f"NaN cells {(~finite).sum()} != {info['nan_cells']}")
    imin = np.unravel_index(np.nanargmin(np.where(finite, F, np.inf)), F.shape)
    dz = 2 * math.pi / n
    gmin = [math.degrees(-math.pi + (i + 0.5) * dz) for i in imin]
    if not np.allclose(gmin, info["global_min_phi_psi_deg"], atol=1e-9):
        raise SystemExit(f"global minimum {gmin} != {info['global_min_phi_psi_deg']}")
    mask8 = finite & (F - np.nanmin(F[finite]) <= 8 * kT)       # exactly scripts/run_alanine_reference.py
    r1 = json.load(open(os.path.join(DATA, "reference_1d.json")))
    for axis, name in ((0, "phi"), (1, "psi")):
        prof = r1["profiles"][name]
        Fc = np.asarray(prof["F"] if isinstance(prof, dict) else prof, float)
        F1 = marginal_reference_1d(F, kT, axis)
        ok = np.isfinite(Fc) & np.isfinite(F1)
        dev = float(np.max(np.abs((F1[ok] - F1[ok].min()) - (Fc[ok] - Fc[ok].min()))))
        if dev > 1e-9 or (np.isfinite(Fc) != np.isfinite(F1)).any():
            raise SystemExit(f"1-D marginal {name}: max deviation {dev:.3e} kJ/mol from reference_1d.json")
        print(f"  1-D marginal {name}: max |dev| {dev:.1e} kJ/mol vs reference_1d.json")
    meta = dict(meta, rebuilt_from="deliverables/UROPS_2026_Alanine_CV/data/reference/reference_F2_kJ.csv",
                rebuilt_note="F, mask8, meta only (counts/p/f_k/overlap/traj of the MBAR run are not in git)",
                original_npz_sha256=info["sha256_npz"])
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "reference.npz")
    np.savez_compressed(path, F=F, mask8=mask8, meta=json.dumps(meta))
    print(f"wrote {path}: F {F.shape}, finite {int(finite.sum())}, mask8 {int(mask8.sum())}, kT {kT}")


if __name__ == "__main__":
    main()
