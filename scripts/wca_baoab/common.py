"""Shared helpers of the BAOAB WCA campaign (2026-12-04)."""
import json
import os
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
for _p in (os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts", "numerical_validation"), os.path.join(ROOT, "scripts", "wca_baoab")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
OUT = os.path.join(ROOT, "results", "wca_baoab")
NB, ZMIN, ZMAX = 160, -0.2, 1.2
DZ = (ZMAX - ZMIN) / NB
CEN = ZMIN + (np.arange(NB) + 0.5) * DZ


def commit():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def mc_bin_mean_force():
    """Exact per-bin mean force (160 bins) from the pooled Metropolis chains."""
    import analyze_wca_validation as A
    mc = A.load_group("mc", "mc")
    C = sum(r["C"] for r in mc)
    M = sum(r["M"] for r in mc)
    return M / np.maximum(C, 1e-300), len(mc)


def mc_reference():
    import rescore_wca_history as R
    return R.mc_reference()


def bias_potential_at_centres(table):
    """A(centre_j) for A' = table (piecewise constant per bin), A(z_min) = 0."""
    t = np.asarray(table, dtype=float)
    return np.concatenate([[0.0], np.cumsum(t[:-1] * DZ)]) + 0.5 * t * DZ


def atomic_save(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def boot_median(x, seed=20261204, n=10000):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    m = np.median(x[rng.integers(0, len(x), (n, len(x)))], 1)
    return float(np.median(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def dumps(o):
    return json.dumps(o, default=float)
