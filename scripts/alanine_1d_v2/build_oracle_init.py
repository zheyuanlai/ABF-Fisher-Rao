#!/usr/bin/env python
"""Initial ensemble already at the 1-D ORACLE equilibrium (docs/ALANINE_1D_V2.md, experiment A2).

Under the frozen bias -F_ref(xi) the configurational target is exp(-beta (V - F_ref(xi))): its xi
marginal is uniform and its hidden conditional is the reference one.  On the 97 x 97 reference grid
the cell weights are therefore  P(phi_i, psi_j) = p_ref(hidden | xi) / n  (unvisited cells: 0).
Cells are drawn per walker (uniform jitter inside the cell), realised by rigid dihedral rotation
of the verified minimum and relieved of steric strain by restrained descent (kappa 200, as the
crossed-control init of scripts/run_alanine_study.py).  Velocities are drawn by the engine; the
first picoseconds of the run are the thermalisation and are excluded by the analysis.

    CUDA_VISIBLE_DEVICES=3 python -u scripts/alanine_1d_v2/build_oracle_init.py --cv psi \
        --seeds 0 1 2 3 --N 2048 --out results/alanine_1d_v2/init/oracle_eq_psi_seeds0-3_N2048.npz
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from alanine.core1d_ala import BackboneCV1D                                    # noqa: E402
from alanine.forcefield import TorchFF, extract_parameters, parameter_hash    # noqa: E402
from alanine.system import reference_minimum, relax_seeds, seed_umbrella_lattice  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", default="psi", choices=("phi", "psi"))
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--N", type=int, default=2048)
    ap.add_argument("--init-seed", type=int, default=4243)
    ap.add_argument("--reference", default="results/alanine/reference/reference.npz")
    ap.add_argument("--relax-steps", type=int, default=300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dt", type=float, default=0.001)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--temperature", type=float, default=300.0)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float64
    refd = np.load(a.reference, allow_pickle=True)
    rmeta = json.load(open(os.path.join(os.path.dirname(a.reference), "meta.json")))
    kT, n = float(rmeta["kT_kJ"]), int(rmeta["n_grid"])
    F2 = np.asarray(refd["F"], float)                     # rows phi, cols psi
    ok = np.isfinite(F2)
    W = np.where(ok, np.exp(-(np.where(ok, F2, 0.0) - np.nanmin(F2[ok])) / kT), 0.0)
    if a.cv == "psi":
        P = W / W.sum(0, keepdims=True) / n               # p(phi | psi) * uniform(psi)
    else:
        P = W / W.sum(1, keepdims=True) / n               # uniform(phi) * p(psi | phi)
    P = P / P.sum()
    phi_pos_target = float(P[(-np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n) > 0].sum())
    R, N = len(a.seeds), a.N
    rng = np.random.default_rng(a.init_seed)
    cells = rng.choice(P.size, size=R * N, p=P.ravel())
    ii, jj = np.unravel_index(cells, (n, n))
    dz = 2 * np.pi / n
    jit = rng.uniform(-0.5, 0.5, size=(R * N, 2)) * dz
    centres = np.stack([-math.pi + (ii + 0.5) * dz, -math.pi + (jj + 0.5) * dz], -1) + jit
    centres = (centres + np.pi) % (2 * np.pi) - np.pi
    system, X0 = reference_minimum()
    P_ff = extract_parameters(system)
    tff = TorchFF(P_ff, device=device, dtype=dtype)
    t0 = time.perf_counter()
    seeds_x = seed_umbrella_lattice(X0, centres)
    out = []
    for s in range(0, len(seeds_x), 4096):
        blk = torch.as_tensor(seeds_x[s:s + 4096], device=device, dtype=dtype)
        out.append(relax_seeds(tff, blk, centres[s:s + 4096], kappa=200.0, n_steps=a.relax_steps).cpu().numpy())
    x = np.concatenate(out)
    xt = torch.as_tensor(x, device=device, dtype=dtype)
    phi = BackboneCV1D("phi").value(xt).cpu().numpy(); psi = BackboneCV1D("psi").value(xt).cpu().numpy()
    dev = np.degrees(np.abs((np.stack([phi, psi], -1) - centres + np.pi) % (2 * np.pi) - np.pi))
    E = tff.energy(xt).cpu().numpy()
    fmax = tff.forces(xt).norm(dim=-1).amax(-1).cpu().numpy()
    print(f"relaxed {len(x)} seeds in {time.perf_counter() - t0:.0f}s on {device}; |d(phi,psi)| max {dev.max():.2f} deg "
          f"p99 {np.percentile(dev, 99):.2f}; E - E0: median {np.median(E - E.min()):.1f} max {np.max(E - E.min()):.1f} kJ/mol; "
          f"max |F| {fmax.max():.3g}; phi>0 fraction {np.mean(phi > 0):.4f} (target {phi_pos_target:.4f})", flush=True)
    if not (np.isfinite(x).all() and np.isfinite(E).all()):
        raise SystemExit("non-finite configuration after relaxation")
    meta = dict(init=f"oracle_eq_{a.cv}", init_seed=int(a.init_seed), R=R, N=N, seeds=[int(s) for s in a.seeds],
                init_equil_ps=0.0, dt=a.dt, gamma=a.gamma, temperature=a.temperature, param_hash=parameter_hash(P_ff),
                reference=a.reference, phi_pos_target=phi_pos_target, phi_pos_realised=float(np.mean(phi > 0)),
                relax_steps=a.relax_steps, max_dev_deg=float(dev.max()))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, init=x.reshape(R, N, x.shape[-2], 3), centres=centres.reshape(R, N, 2),
                        meta=json.dumps(meta))
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
