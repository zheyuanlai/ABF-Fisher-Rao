"""Paper campaign, Phase 2: bitwise regression of the engines against the pre-campaign code.

    # login node (compute nodes have no git): copy the base commit's engines next to the results
    python scripts/paper_campaign/validate.py extract --base 1b98401a --out results/paper_campaign/validation/base
    # compute node (PBS), same env as production (scripts/laplacian_baselines/nscc/env.sh for the numba engines,
    # scripts/nscc_a100_alanine/env.sh for the torch alanine engines):
    python scripts/paper_campaign/validate.py regress --old results/paper_campaign/validation/base --what numba \
        --out results/paper_campaign/validation/regress_numba.json
    python scripts/paper_campaign/validate.py regress --old results/paper_campaign/validation/base --what alanine \
        --out results/paper_campaign/validation/regress_alanine.json

Each check runs the OLD and the NEW engine in the same process (so on the same numba compile target) with selection
active, and compares the listed outputs with np.array_equal (NaN-aware).  The numba engines must agree bitwise for
ABF / FR / Laplacian (gateway, LTA) and ABF / FR (B2: src/threewell_numba.py vs deliverables/.../meta_engine.py);
the alanine torch engines for abf / fr_uniform / smc_uniform on CPU, with unchanged config hashes.  The new
methods are also run once per engine (finite output, selection events > 0).
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import subprocess
import sys
import tarfile
import io
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SRC = os.path.join(ROOT, "src")
ENGINE_FILES = ["src/gateway_ladder_numba.py", "src/lta_ladder_numba.py"]
ALANINE_DIR = "src/alanine"


def extract(base, out):
    """git show the base commit's engines into out/ (gateway_ladder_old.py, lta_ladder_old.py, alanine_old/)."""
    os.makedirs(out, exist_ok=True)
    sha = subprocess.run(["git", "-C", ROOT, "rev-parse", base], capture_output=True, text=True, check=True).stdout.strip()
    for f, name in zip(ENGINE_FILES, ["gateway_ladder_old.py", "lta_ladder_old.py"]):
        txt = subprocess.run(["git", "-C", ROOT, "show", f"{sha}:{f}"], capture_output=True, text=True, check=True).stdout
        with open(os.path.join(out, name), "w") as fh:
            fh.write(txt)
    tar = subprocess.run(["git", "-C", ROOT, "archive", sha, ALANINE_DIR], capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(os.path.join(out, "_tmp"))
    dst = os.path.join(out, "alanine_old")
    if os.path.exists(dst):
        import shutil
        shutil.rmtree(dst)
    os.replace(os.path.join(out, "_tmp", ALANINE_DIR), dst)
    with open(os.path.join(out, "BASE.json"), "w") as fh:
        json.dump(dict(base=base, sha=sha, extracted_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), fh)
    print(f"extracted {sha} -> {out}")


def _same(a, b, keys):
    bad = []
    for k in keys:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        eq = x.shape == y.shape and (np.array_equal(x, y, equal_nan=True) if x.dtype.kind == "f" else np.array_equal(x, y))
        if not eq:
            bad.append(k)
    return bad


def regress_numba(old):
    sys.path.insert(0, old)
    sys.path.insert(0, os.path.join(ROOT, "deliverables", "UROPS_2026", "scripts"))
    import gateway_ladder_numba as gl
    import gateway_ladder_old as go
    import lta_ladder_numba as E
    import lta_ladder_old as O
    import threewell_numba as TW
    import meta_engine as ME
    O.ROOT = E.ROOT
    rows = []

    # gateway (N 64, 4000 steps at h 2.5e-5, no ramp, gamma 6: selection active from the first opportunity)
    cfg = dict(h=2.5e-5, ramp_t=0.0, gamma=6.0)
    sv = np.array([1000, 2000, 4000])
    keys = ["M_all", "C_all", "hist_inst", "X_final", "Y_final", "fr_deaths_cum", "fr_kd_cum", "fr_kc_cum", "traces",
            "gen_ess_win", "events_cum"]
    for m in ("abf", "fr", "laplacian"):
        c = dict(cfg, laplacian_scale=0.05) if m == "laplacian" else dict(cfg)
        a = gl.run_arm(c, m, 64, 8100, 4000, sv)
        b = go.run_arm(c, m, 64, 8100, 4000, sv)
        bad = _same(a, b, keys)
        rows.append(dict(engine="gateway", method=m, bitwise=not bad, differing=bad,
                         events=int(a["fr_deaths_cum"][-1])))
    for m, extra in (("linear", {}), ("smc", {}), ("fr", dict(kde_kernel="images", eta=0.5)),
                     ("laplacian", dict(kde_kernel="images", eta=0.5, laplacian_scale=0.5))):
        a = gl.run_arm(dict(cfg, **extra), m, 64, 8100, 4000, sv)
        rows.append(dict(engine="gateway", method=m, cfg=extra, new_arm=True, events=int(a["fr_deaths_cum"][-1]),
                         finite=bool(np.isfinite(a["M_all"]).all())))

    # LTA 150 K (N 64, 1500 steps, selection from step 200, high rate and cap)
    base = dict(n_steps=1500, warmup_steps=200, burn_in_steps=200, fr_start_steps=200, fr_rate=20.0,
                max_event_fraction=0.1)
    sv = np.array([0, 500, 1000, 1500])
    keys = ["M_all", "C_all", "q_final", "cum_deaths", "hist_inst", "gen_ess", "birth_hist", "death_hist"]
    for m in ("abf", "fr", "laplacian"):
        c = E.make_cfg(150.0, 64, 3, **base)
        if m == "laplacian":
            c["laplacian_scale"] = 0.5
        a = E.run_arm(c, m, sv)
        b = O.run_arm(dict(c), m, sv)
        bad = _same(a, b, [k for k in keys if k in a])
        rows.append(dict(engine="lta", method=m, bitwise=not bad, differing=bad, events=int(a["cum_deaths"][-1])))
    for m, extra in (("linear", {}), ("smc", {}), ("fr", dict(kde_kernel="images", kde_bandwidth=1.2)),
                     ("laplacian", dict(kde_kernel="images", kde_bandwidth=1.2, laplacian_scale=1.0))):
        a = E.run_arm(E.make_cfg(150.0, 64, 3, **base, **extra), m, sv)
        rows.append(dict(engine="lta", method=m, cfg=extra, new_arm=True, events=int(a["cum_deaths"][-1]),
                         finite=bool(np.isfinite(a["M_all"]).all())))

    # B2 (N 200, T 5, h 2e-3, ramp 1, gamma 5)
    cfg = dict(T=5.0, h=2e-3, N=200, ramp_t=1.0, gamma=5.0, max_event_fraction=0.05, save_dt=0.5)
    keys = ["M_all", "C_all", "hist_inst", "deaths_cum", "ess_win", "maxfam_win", "frac_upper", "X_final", "Y_final",
            "ess_run", "frac_left", "frac_gate", "frac_right"]
    for m in ("abf", "fr"):
        a = TW.run_arm(cfg, m, 910000)
        b = ME.run_arm(cfg, m, 910000)
        bad = _same(a, b, keys)
        rows.append(dict(engine="b2", method=m, bitwise=not bad, differing=bad, events=int(a["deaths_cum"][-1])))
    for m, extra in (("linear", {}), ("laplacian", dict(laplacian_scale=0.5)), ("smc", {}),
                     ("fr", dict(kde_kernel="images", eta=1.0))):
        a = TW.run_arm(dict(cfg, **extra), m, 910000)
        rows.append(dict(engine="b2", method=m, cfg=extra, new_arm=True, events=int(a["deaths_cum"][-1]),
                         finite=bool(np.isfinite(a["M_all"]).all())))
    return rows


def regress_alanine(old):
    import torch
    sys.path.insert(0, old)
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    torch.set_default_dtype(torch.float64)
    from alanine.system import reference_minimum, PHI_ATOMS, PSI_ATOMS
    from alanine.forcefield import extract_parameters, TorchFF
    from alanine.basins import from_reference
    from alanine.cv2d import BackboneCV2D
    import alanine.core1d_ala as N1
    import alanine.core2d_ala as N2
    O1 = importlib.import_module("alanine_old.core1d_ala")
    O2 = importlib.import_module("alanine_old.core2d_ala")
    from test_alanine_sampler import _init_dispersed
    system, X0 = reference_minimum()
    tff = TorchFF(extract_parameters(system), device="cpu")
    bm, _ = from_reference(os.path.join(ROOT, "results/alanine/reference/reference.npz"))
    lab = bm.label_tensor()
    init = _init_dispersed(X0, 2, 16)
    rows = []
    c1 = dict(n_steps=80, n_replicas=16, save_every=40, abf_warmup_steps=20, fr_start_steps=0, fr_every=10,
              fr_rate=200.0, rng_seed=1234, max_event_fraction=0.5, lineage_reset_steps=0, abf_min_count=2.0,
              abf_project_periodic=True)
    for cvn in ("phi", "psi"):
        for m in ("abf", "fr_uniform", "smc_uniform"):
            a = N1.run_sampler_ala1d(m, tff, N1.BackboneCV1D(cvn), N1.Ala1DSimConfig(cv=cvn, **c1), [0, 1], init, lab,
                                     "cpu", verbose=False)
            b = O1.run_sampler_ala1d(m, tff, O1.BackboneCV1D(cvn), O1.Ala1DSimConfig(cv=cvn, **c1), [0, 1], init, lab,
                                     "cpu", verbose=False)
            bad = _same(a, b, ["final_pmf", "total_events", "pmf", "final_fs", "final_cs", "joint_hist"])
            rows.append(dict(engine=f"alanine1d_{cvn}", method=m, bitwise=not bad, differing=bad,
                             hash_same=a["config_hash"] == b["config_hash"], events=a["total_events"].tolist()))
        for m, extra in (("linear_uniform", {}), ("diffusion_uniform", dict(laplacian_scale=1.0)),
                         ("diffusion_uniform", dict(kde_kernel="images", kde_bandwidth=1.2, laplacian_scale=1.0))):
            a = N1.run_sampler_ala1d(m, tff, N1.BackboneCV1D(cvn), N1.Ala1DSimConfig(cv=cvn, **c1, **extra), [0, 1],
                                     init, lab, "cpu", verbose=False)
            rows.append(dict(engine=f"alanine1d_{cvn}", method=m, cfg=extra, new_arm=True,
                             events=a["total_events"].tolist(), finite=bool(np.isfinite(a["pmf"]).all())))
    cv2 = BackboneCV2D(PHI_ATOMS, PSI_ATOMS, n_atoms=22)
    c2 = dict(n_steps=60, n_replicas=16, save_every=30, abf_warmup_steps=20, project_every=20, fr_start_steps=20,
              fr_every=10, fr_rate=200.0, rng_seed=1234, max_event_fraction=0.5, lineage_reset_steps=0)
    for est in ("kernel", "histogram"):
        for m in ("abf", "fr_uniform", "smc_uniform"):
            cc = dict(c2, abf_estimator=est, abf_min_count=2.0)
            a = N2.run_sampler_ala(m, tff, cv2, N2.AlaSimConfig(**cc), [0, 1], init, lab, "cpu", verbose=False)
            b = O2.run_sampler_ala(m, tff, cv2, O2.AlaSimConfig(**cc), [0, 1], init, lab, "cpu", verbose=False)
            bad = _same(a, b, ["final_pmf", "total_events", "final_f1s", "final_f2s", "final_csum", "pmf"])
            rows.append(dict(engine=f"alanine2d_{est}", method=m, bitwise=not bad, differing=bad,
                             hash_same=a["config_hash"] == b["config_hash"], events=a["total_events"].tolist()))
    for m, extra in (("linear_uniform", {}),
                     ("diffusion_uniform", dict(laplacian_scale=1.0, kde_kernel="images", kde_bandwidth=0.6))):
        a = N2.run_sampler_ala(m, tff, cv2, N2.AlaSimConfig(**c2, **extra), [0, 1], init, lab, "cpu", verbose=False)
        rows.append(dict(engine="alanine2d_kernel", method=m, cfg=extra, new_arm=True,
                         events=a["total_events"].tolist(), finite=bool(np.isfinite(a["pmf"]).all())))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--base", default="1b98401a")
    e.add_argument("--out", required=True)
    r = sub.add_parser("regress")
    r.add_argument("--old", required=True)
    r.add_argument("--what", choices=("numba", "alanine"), required=True)
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "extract":
        extract(a.base, a.out)
        return 0
    t0 = time.time()
    rows = regress_numba(a.old) if a.what == "numba" else regress_alanine(a.old)
    ok = all(r.get("bitwise", True) and r.get("hash_same", True) for r in rows) and \
        all((not r.get("new_arm")) or (r["finite"] and np.sum(r["events"]) > 0) for r in rows) and \
        all(r.get("new_arm") or np.sum(r["events"]) > 0 or r["method"] == "abf" for r in rows)
    with open(os.path.join(a.old, "BASE.json")) as fh:
        base = json.load(fh)
    out = dict(check=f"bitwise regression ({a.what}) vs base {base['sha'][:8]}", passed=bool(ok), rows=rows,
               host=platform.node(), python=platform.python_version(), wall_s=time.time() - t0,
               finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    for r_ in rows:
        print(json.dumps(r_, default=str))
    print("REGRESS_PASSED" if ok else "REGRESS_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
