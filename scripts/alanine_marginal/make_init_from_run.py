#!/usr/bin/env python
"""Turn a run's final walker positions (``final_q``, from ``store_final_positions: true``) into an init cache.

Used for init B of docs/ALANINE_PHI_MARGINAL.md: the pre-equilibration stage runs 20 ps under the tilted oracle
bias ``F_fit + kT log(1 + a cos phi)`` from the C7eq ensemble; its final positions are an equilibrium sample with
phi-marginal ``(1 + a cos phi) / 2 pi`` and the reference hidden conditional.  The cache meta is written exactly as
``scripts/run_alanine_1d_study.py`` checks it for the TARGET stage (init mode, init_seed, R, N, seeds,
init_equil_ps, dt, gamma, temperature, param_hash), so the target stage loads it like any other cache.

    python scripts/alanine_marginal/make_init_from_run.py --run <raw npz> \
        --config configs/alanine_marginal/alanine_marginal.yaml --stage O_B0 --out <cache npz>
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", required=True, help="target stage that will load the cache")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = np.load(a.run, allow_pickle=True)
    if "final_q" not in d.files:
        raise SystemExit(f"{a.run} has no final_q (run it with store_final_positions: true)")
    rm = json.loads(str(d["meta"]))
    cfg = yaml.safe_load(open(a.config))
    st = cfg["stages"][a.stage]
    base = dict(cfg.get("base", {})); base.update(st.get("overrides", {}))
    seeds = [int(x) for x in st["seeds"]]
    q = d["final_q"]
    R, N = len(seeds), int(base["n_replicas"])
    if q.shape[:2] != (R, N):
        raise SystemExit(f"final_q shape {q.shape} != (R={R}, N={N})")
    if [int(x) for x in rm["seeds"]] != seeds:
        raise SystemExit(f"source run seeds {rm['seeds']} != target stage seeds {seeds}")
    if not np.isfinite(q).all():
        raise SystemExit("non-finite final positions")
    for k in ("dt", "gamma", "temperature"):
        if float(rm[k]) != float(base[k]):
            raise SystemExit(f"{k}: source {rm[k]} != target {base[k]}")
    meta = dict(init=st.get("init"), init_seed=int(st.get("init_seed", 4242)), R=R, N=N, seeds=seeds,
                init_equil_ps=float(base.get("init_equil_ps", 20.0)), dt=float(base["dt"]),
                gamma=float(base["gamma"]), temperature=float(base["temperature"]), param_hash=rm["param_hash"],
                built=time.strftime("%Y-%m-%dT%H:%M:%S"), source_run=os.path.basename(a.run),
                source_stage=rm["stage"], source_frozen=rm.get("frozen", {}), source_n_steps=int(rm["n_steps"]))
    # phi of the final positions -> first Fourier coefficient (the tilt's signature, 0.4 for a = 0.8)
    z = d["marg_hist"][-1]                                   # (R, n) instantaneous phi histogram at the last save
    n = z.shape[-1]; grid = -np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n
    a1 = (z * np.exp(1j * grid)).sum(-1)
    meta["a1_final_per_seed"] = [float(x) for x in a1.real]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp.npz"
    np.savez_compressed(tmp, init=q.reshape(R, N, q.shape[-2], 3), meta=json.dumps(meta))
    os.replace(tmp, a.out)
    print(f"wrote {a.out}: init {q.shape}, mean Re a1 at the end of the source run {a1.real.mean():.3f}")


if __name__ == "__main__":
    main()
