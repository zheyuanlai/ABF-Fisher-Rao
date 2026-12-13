#!/usr/bin/env python3
"""Paper campaign: one run of one (benchmark, method, dose, seed) cell of the CPU benchmarks (gateway, B2, LTA 150 K).

Benchmark definitions: configs/paper_campaign/benchmarks.json.  A job is a dict

    {"bench": "gateway" | "b2" | "lta", "method": "abf" | "fr" | "linear" | "laplacian" | "smc",
     "seed": int, "mult": float (kappa / kappa_0), "sigma": float (KDE bandwidth),
     "r2": bool (LTA only: the accepted R2 online stop), "stage": str, "out": repo-relative .npz}

and its engine knobs follow the common dose axis of docs/paper_campaign/EXPERIMENT_PLAN.md section 4.1:
first-mode rate kappa = gamma m(sigma) (FR, Linear) or gamma a lambda_1 m(sigma) (Diffusion), m(sigma) =
exp(-lambda_1 sigma^2 / 2), anchored at kappa_0 = gamma_0 m(sigma_0), so the FR anchor cell runs the accepted FR knobs
(gamma_0, sigma_0, clip, cap) exactly, with the campaign's image KDE kernel.  Diffusion keeps gamma_0 (ramp and clock) and carries the dose in a;
SMC-FR runs at the nominal gamma = mult gamma_0 with no KDE.

    python scripts/paper_campaign/cells.py --show gateway laplacian 1 0.97     # print the engine knobs of a cell
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import socket
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
BENCH_FILE = os.path.join(ROOT, "configs", "paper_campaign", "benchmarks.json")
METHODS = ("abf", "fr", "linear", "laplacian", "smc")
ALANINE_METHOD = dict(abf="abf", fr="fr_uniform", linear="linear_uniform", laplacian="diffusion_uniform",
                      smc="smc_uniform")
# the accepted reference-free R2 online stop (configs/adaptive_fr/jobs_R2C3.json, unchanged)
R2_SPEC = {"name": "R2", "trigger": "occupancy", "check_every": 0.25, "W": 1.0, "R": 18, "level": 0.75, "persist": 1,
           "stop_factor": 2.0, "support_count": 200.0, "stability_tol": 0.05, "stability_gate": False,
           "essw_min": 0.15, "maxlin_min": 0.1, "maxlin_k": 6.0}


def benchmarks():
    with open(BENCH_FILE) as f:
        return json.load(f)


def m_sigma(lam, sigma):
    return math.exp(-0.5 * lam * sigma * sigma)


def dose_knobs(B, method, mult, sigma):
    """Engine knob values {gamma_knob: ..., sigma_knob: ..., scale_knob: ...} of one cell (abf: {})."""
    a = B["selection_anchor"]
    lam, g0, s0 = float(B["lambda1"]), float(a["kappa0"]), float(a["sigma0"])
    mult, sigma = float(mult), float(sigma)
    ratio = m_sigma(lam, s0) / m_sigma(lam, sigma)          # exactly 1.0 at sigma = sigma_0
    if method == "abf":
        return {}
    if method in ("fr", "linear"):
        return {a["gamma_knob"]: g0 * mult * ratio, a["sigma_knob"]: sigma}
    if method == "laplacian":
        return {a["gamma_knob"]: g0, a["sigma_knob"]: sigma, a["scale_knob"]: mult * ratio / lam}
    if method == "smc":
        return {a["gamma_knob"]: g0 * mult}
    raise ValueError(f"unknown method {method!r}")


def kappa_of(B, method, knobs):
    """Effective first-mode rate of an engine configuration (the inverse of dose_knobs)."""
    a = B["selection_anchor"]
    lam = float(B["lambda1"])
    if method in ("fr", "linear"):
        return knobs[a["gamma_knob"]] * m_sigma(lam, knobs[a["sigma_knob"]])
    if method == "laplacian":
        return knobs[a["gamma_knob"]] * knobs[a["scale_knob"]] * lam * m_sigma(lam, knobs[a["sigma_knob"]])
    return float("nan")


def git_commit():
    """HEAD commit read from .git (compute nodes have no git binary)."""
    try:
        head = open(os.path.join(ROOT, ".git", "HEAD")).read().strip()
        if head.startswith("ref: "):
            ref = head[5:]
            p = os.path.join(ROOT, ".git", ref)
            if os.path.exists(p):
                return open(p).read().strip()
            for line in open(os.path.join(ROOT, ".git", "packed-refs")):
                if line.strip().endswith(ref):
                    return line.split()[0]
        return head
    except OSError:
        return ""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _engine_file(bench):
    return {"gateway": "src/gateway_ladder_numba.py", "lta": "src/lta_ladder_numba.py",
            "b2": "src/threewell_numba.py"}[bench]


def build(job, B=None):
    """(engine cfg dict, engine method name, run kwargs) of one job, without running it."""
    B = B or benchmarks()[job["bench"]]
    method = job["method"]
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    knobs = dose_knobs(B, method, job.get("mult", 1.0), job.get("sigma", B["selection_anchor"]["sigma0"]))
    cfg = dict(B["engine_cfg"])
    cfg.update(knobs)
    cfg.update(job.get("cfg_overrides", {}))
    if job.get("r2"):
        if job["bench"] != "lta":
            raise ValueError("the R2 stop is defined for LTA only")
        if method != "abf":
            cfg["fr_controller"] = R2_SPEC
    return cfg, knobs


def run(job):
    """Run one job; write job['out'] (.npz) and job['out'][:-4] + '.json' (record).  Returns the record."""
    bench, method, seed = job["bench"], job["method"], int(job["seed"])
    B = benchmarks()[bench]
    cfg, knobs = build(job, B)
    out = os.path.join(ROOT, job["out"])
    rec_path = out[:-4] + ".json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(rec_path) and os.path.exists(out):
        with open(rec_path) as f:
            rec = json.load(f)
        if rec.get("status") == "done":
            return dict(rec, status="skip")
    t0 = time.monotonic()
    import numpy as np
    if bench == "gateway":
        import gateway_ladder_numba as E
        N = int(job.get("N", B["N"]))
        n_steps = int(round(float(job.get("T", B["T"])) / float(cfg["h"])))
        E.run_job(cfg, method, N, seed, n_steps, out)
    elif bench == "lta":
        import lta_ladder_numba as E
        N = int(job.get("N", B["N"]))
        c = E.make_cfg(float(B["T_K"]), N, seed, **cfg)
        n_steps = int(c["n_steps"])
        save, _ = E.budget_save_grid(n_steps)
        t0_step = int(B["primary_window_steps"][0])          # t0 of the primary metric is a save (plan section 5)
        if 0 < t0_step <= n_steps:
            save = np.unique(np.concatenate([save, np.array([t0_step], dtype=save.dtype)]))
        ck = out + ".ckpt.npz"
        res = E.run_arm(c, method, save, checkpoint_path=ck)
        E.save_result(out, res)
        if os.path.exists(ck):
            os.remove(ck)
    elif bench == "b2":
        import threewell_numba as E
        cfg["N"] = int(job.get("N", B["N"]))
        cfg["T"] = float(job.get("T", B["T"]))
        N, n_steps = int(cfg["N"]), int(round(cfg["T"] / float(cfg["h"])))
        res = E.run_arm(cfg, method, seed)
        tmp = out + f".tmp{os.getpid()}.npz"
        np.savez_compressed(tmp, **{k: (np.asarray(v) if not isinstance(v, str) else np.str_(v))
                                    for k, v in res.items()})
        os.replace(tmp, out)
    else:
        raise ValueError(f"unknown CPU benchmark {bench!r}")
    wall = time.monotonic() - t0
    rec = dict(job=job, status="done", engine_method=method, knobs=knobs,
               kappa=kappa_of(B, method, knobs) if method in ("fr", "linear", "laplacian") else None,
               N=N, n_steps=n_steps, walker_steps=N * n_steps, wall_s=wall,
               us_per_walker_step=1e6 * wall / (N * n_steps), git_commit=git_commit(),
               engine_sha256=sha256_file(os.path.join(ROOT, _engine_file(bench))),
               benchmarks_sha256=sha256_file(BENCH_FILE), host=socket.gethostname(), cpu=cpu_model(),
               pbs_job=os.environ.get("PBS_JOBID"), numba_threads=os.environ.get("NUMBA_NUM_THREADS"),
               python=platform.python_version(), finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    tmp = rec_path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1, sort_keys=True, default=str)
    os.replace(tmp, rec_path)
    return rec


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", nargs=4, metavar=("BENCH", "METHOD", "MULT", "SIGMA"))
    a = ap.parse_args()
    if a.show:
        b, m, mu, s = a.show
        B = benchmarks()[b]
        k = dose_knobs(B, m, float(mu), float(s))
        print(json.dumps(dict(knobs=k, kappa=kappa_of(B, m, k) if m in ("fr", "linear", "laplacian") else None)))
