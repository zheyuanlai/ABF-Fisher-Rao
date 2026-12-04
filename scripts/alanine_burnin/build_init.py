#!/usr/bin/env python
"""Build a C7eq initial-ensemble cache for fresh seeds, in the exact format scripts/run_alanine_study.py writes
(so both the 1-D and the 2-D runner accept it).  Same builder (init_c7eq) as every earlier alanine cache.

    CUDA_VISIBLE_DEVICES=2 python scripts/alanine_burnin/build_init.py --seeds 100-115 --init-seed 5151 --out PATH
"""
import argparse, json, os, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from run_alanine_study import enforce_gpu_policy, git_provenance, init_c7eq, save_atomic   # noqa: E402
from alanine.forcefield import TorchFF, extract_parameters, parameter_hash                  # noqa: E402
from alanine.system import reference_minimum                                                # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", required=True); ap.add_argument("--init-seed", type=int, required=True)
ap.add_argument("--out", required=True); ap.add_argument("--N", type=int, default=2048)
ap.add_argument("--equil-ps", type=float, default=20.0)
a = ap.parse_args()
lo, hi = (int(x) for x in a.seeds.split("-")); seeds = list(range(lo, hi + 1)); R, N = len(seeds), a.N
if os.path.exists(a.out):
    raise SystemExit(f"{a.out} exists; refusing to overwrite")
vis, _ = enforce_gpu_policy(1.0)
dtype, device = torch.float64, "cuda"
system, X0 = reference_minimum(); P = extract_parameters(system); phash = parameter_hash(P)
tff = TorchFF(P, device=device, dtype=dtype)
t0 = time.perf_counter()
init = init_c7eq(X0, tff, R, N, a.equil_ps, 0.001, 1.0, 300.0, device, dtype, seed=a.init_seed)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
save_atomic(a.out, init=init.detach().cpu().numpy(), meta=json.dumps(dict(
    init="c7eq", init_seed=a.init_seed, R=R, N=N, seeds=seeds, init_equil_ps=a.equil_ps, dt=0.001, gamma=1.0,
    temperature=300.0, param_hash=phash, built=time.strftime("%Y-%m-%dT%H:%M:%S"), git=git_provenance(),
    cuda_visible_devices=vis)))
print(f"built {a.out} R={R} N={N} in {time.perf_counter() - t0:.0f}s", flush=True)
