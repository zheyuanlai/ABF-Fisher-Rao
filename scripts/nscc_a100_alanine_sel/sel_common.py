"""Diffusion and linear selection in the NSCC A100 alanine wall-clock study (the two arms missing from it).

A layer over scripts/nscc_a100_alanine/ala_common.py, loaded by that study's runner.py and child.py through
ALA_COMMON=sel_common.  The run itself IS ala_common.run_child (same clock, caps, saves, scorer, hardware record);
only these of its module globals are replaced, in this process:
    ENGINE_METHOD   + diffusion -> diffusion_uniform, linear -> linear_uniform
    engine_base     the study's engine keywords + the arm's frozen knobs + the campaign's kde_kernel
    init_path       the study's cached initial ensembles (read only; never rebuilt here)
    job_signature   this layer's own (the historical signatures and records are not touched)
Knobs: results/paper_campaign/calibration/frozen.json, benchmarks.alanine_phi.arms (laplacian = diffusion selection);
kde_kernel: configs/paper_campaign/benchmarks.json, alanine.base_1d.  Nothing is retuned per K.
Output: results/nscc_a100_alanine_sel (ALA_SEL_OUT_ROOT overrides, for the smoke).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "nscc_a100_alanine"))
import ala_common as AC  # noqa: E402
from ala_common import job_key, job_paths, jdump, load_config, summary_line  # noqa: E402,F401  (runner / child API)

VERSION = "nscc_a100_alanine_sel/1"
ROOT = AC.ROOT
HIST_ROOT = os.path.join(ROOT, "results", "nscc_a100_alanine")
OUT_ROOT = os.environ.get("ALA_SEL_OUT_ROOT") or os.path.join(ROOT, "results", "nscc_a100_alanine_sel")
FROZEN = os.path.join(ROOT, "results", "paper_campaign", "calibration", "frozen.json")
BENCHMARKS = os.path.join(ROOT, "configs", "paper_campaign", "benchmarks.json")
ARMS = ("diffusion", "linear")
FROZEN_KEY = {"diffusion": "laplacian", "linear": "linear"}
ENGINE_METHOD = {"diffusion": "diffusion_uniform", "linear": "linear_uniform"}
K_LADDER = (4096, 2048, 1024, 512, 256, 128, 64, 16)
SEEDS = tuple(range(662000, 662008))
ORDER_SEED = 20270101
_hist_engine_base = AC.engine_base


def arm_knobs(arm):
    with open(FROZEN) as fh:
        k = dict(json.load(fh)["benchmarks"]["alanine_phi"]["arms"][FROZEN_KEY[arm]]["knobs"])
    with open(BENCHMARKS) as fh:
        k["kde_kernel"] = json.load(fh)["alanine"]["base_1d"]["kde_kernel"]
    return k


def engine_base(arm):
    b = _hist_engine_base()
    b.update(arm_knobs(arm))
    return b


def init_path(N, seed, out_root=None):
    return os.path.join(HIST_ROOT, "init", f"N{int(N)}", f"s{int(seed)}.npz")


def build_init(*a, **k):
    raise AC.ALAError("this layer only reads the historical initial ensembles")


def make_job(arm, N, seed, kind="prod", cap=None):
    S = AC.spec()
    return dict(kind=kind, method=arm, N=int(N), seed=int(seed), n_steps=AC.n_steps_for(S, N),
                save_every=AC.save_every_for(S, N), wall_cap_s=float(S["wall_cap_s"] if cap is None else cap),
                config=f"{arm}{int(N)}")


def job_signature(job):
    d = dict(version=VERSION, job={k: job[k] for k in sorted(job)}, engine=engine_base(job["method"]),
             engine_method=ENGINE_METHOD[job["method"]], sources=AC.source_hashes())
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def record_status(job, out_root=OUT_ROOT):
    p = job_paths(job, out_root)
    if not (os.path.exists(p["json"]) and os.path.exists(p["npz"])):
        return "missing"
    try:
        with open(p["json"]) as fh:
            r = json.load(fh)
    except Exception:  # noqa: BLE001
        return "missing"
    if r.get("status") != "complete":
        return r.get("status", "missing")
    return "complete" if r.get("signature") == job_signature(job) else "stale"


def run_child(job, out_root=OUT_ROOT, launch_epoch=None):
    arm = job["method"]
    if os.path.abspath(out_root) == os.path.abspath(HIST_ROOT):
        raise AC.ALAError("refusing to write into the historical study")
    AC.ENGINE_METHOD = dict(AC.ENGINE_METHOD, **ENGINE_METHOD)
    AC.engine_base = lambda: engine_base(arm)
    AC.init_path = init_path
    AC.job_signature = job_signature
    AC.VERSION = VERSION
    rec = AC.run_child(job, out_root, launch_epoch=launch_epoch)
    rec.update(engine_method=ENGINE_METHOD[arm], knobs=arm_knobs(arm),
               frozen_sha256=hashlib.sha256(open(FROZEN, "rb").read()).hexdigest())
    jdump(rec, job_paths(job, out_root)["json"])
    return rec
