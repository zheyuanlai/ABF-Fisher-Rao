"""Paper campaign Experiment II, alanine phi on one A100: the wall-clock layer (plan §6; option (b) of 2026-12-13).

A layer over the historical NSCC A100 study's machinery (scripts/nscc_a100_alanine/: its runner.py and child.py load
this module when ALA_COMMON=wc_alanine; hardware facts, physics, initial-ensemble builder, the e_F scorer and the
persistent-index rule come from its ala_common.py unchanged).  The historical study's files, records and signatures are
not touched: this layer has its own VERSION, config (configs/paper_campaign/wallclock_alanine.json) and output root
(results/paper_campaign/wallclock/alanine; WC_ALA_OUT_ROOT overrides it, for smokes).

Engine: src/alanine/core1d_ala.py with the campaign's Experiment I settings, xi = phi: benchmarks.json alanine.base_1d +
cv phi + the arm's knobs, so a wall-clock run is an Experiment I run with one seed per process:
    abf        ABF (5 ps ramp)                    abf_w10    ABF with the 10 ps ramp (strong ABF)
    fr         ABF-FR       (fr_uniform)         linear     ABF-Linear   (linear_uniform)
    laplacian  ABF-Diffusion (diffusion_uniform) smc        ABF-SMC-FR   (smc_uniform)
Every selection arm targets the UNIFORM reaction-coordinate marginal (user rule), at the frozen alanine_phi knobs of
results/paper_campaign/calibration/frozen.json (WC_ALA_FROZEN overrides the path, for smokes only).  One seed per
process: rng_seed = the seed (Langevin stream), selection stream rng_seed + 987654321; every arm of (N, seed) loads one
initial ensemble, built once.

Blocks (config): bench (throughput windows, descriptive), pilot (each arm x N in pilot.N x 4 seeds, horizon B / N
walker-steps or the common wall cap W_cap, whichever ends first), decide (each arm's N by the allocation rule, the rule
of wc_cpu.choose_N), confirm (16 seeds: each arm's chosen (N, horizon) plus the six fixed-replica arms at N 2048 / 100 ps;
an arm whose chosen N is 2048 runs once, role 'shared', and serves both), w-star (W* by rule from the fixed-role runs and
Ibar_F^wall(W*) of every confirmation run).

e_F: the campaign's equilibrium-weighted aligned L2 against the phi marginal of the 2-D MBAR reference (ala_common.Scorer,
bitwise equal to the e_F that froze the Experiment II thresholds, VALIDATION §10); e_F_u the uniform-weight column of
Experiment I (calibrate_alanine._refs: weight 1 on every finite cell).  Endpoints are scored after the run from the stored
arrays (score_record; `rescore` re-scores without a rerun) and carry the thresholds they used.

The run signature covers only what changes a run (signature_inputs: the job's run fields, the engine digest with the
frozen knobs, the engine sources and the source of the run-path functions), never the config's analysis values, so
editing thresholds, the allocation rule, W* or this module's analysis code never stales a finished run.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import inspect
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (os.path.join(ROOT, "scripts", "nscc_a100_alanine"), os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts"),
           HERE):
    if _p not in sys.path:
        sys.path.append(_p)
import ala_common as AC  # noqa: E402

VERSION = "paper_campaign_wc_alanine/2"
CONFIG = os.path.join(ROOT, "configs", "paper_campaign", "wallclock_alanine.json")
OUT_ROOT = os.environ.get("WC_ALA_OUT_ROOT") or os.path.join(ROOT, "results", "paper_campaign", "wallclock", "alanine")
FROZEN = os.environ.get("WC_ALA_FROZEN") or os.path.join(ROOT, "results", "paper_campaign", "calibration", "frozen.json")
ARMS = ("abf", "abf_w10", "fr", "linear", "laplacian", "smc")
SELECTION_ARMS = ("fr", "linear", "laplacian", "smc")
KINDS = ("init", "bench", "pilot", "confirm")
FIXED_ROLES = ("fixed", "shared")            # runs at N_fixed over the Experiment I horizon (W*, Experiment I's Ibar_F)
ALLOC_ROLES = ("pilot", "chosen", "shared")  # runs scored on the allocation horizon (prefix at W_cap, W > W_cap censored)
# what a run depends on (signature_inputs): the engine and the layer's run path, never its analysis code
RUN_SOURCES = AC.ENGINE_SOURCES + ("scripts/nscc_a100_alanine/ala_common.py", "configs/paper_campaign/benchmarks.json")
ENGINE_SOURCES = RUN_SOURCES
RUN_PATH = ("_alanine", "engine_base", "arm_knobs", "engine_method", "arm_cfg_digest", "init_path", "job_paths",
            "check_software", "build_init", "Scorer", "_proc_ticks", "_gpu_apps", "run_child")
SIG_EXCLUDE_JOB_KEYS = ("W_censor_s",)       # an analysis value (the allocation censor), not a run input
KEEP = AC.KEEP + ("pmf",)
ALAError = AC.ALAError


def load_config(path=None):
    with open(path or CONFIG) as fh:
        return json.load(fh)


def spec(cfg=None):
    return dict((cfg or load_config())["science"])


def _alanine():
    import cells
    return cells.benchmarks()["alanine"]


def engine_base():
    """Engine keyword dict shared by every arm (xi = phi), without the per-job fields."""
    A = _alanine()
    b = dict(A["base_1d"])
    b.update(cv="phi", init_equil_ps=float(A["init"]["init_equil_ps"]))
    for k in ("rng_seed", "n_steps", "n_replicas", "save_every", "store_accumulators"):
        b.pop(k, None)
    return b


def arm_knobs(arm):
    if arm not in ARMS:
        raise ALAError(f"arm {arm!r}")
    if arm == "abf":
        return {}
    if arm == "abf_w10":
        return dict(_alanine()["strong_abf"])
    if not os.path.exists(FROZEN):
        raise ALAError(f"no frozen configuration at {FROZEN} (the freeze comes first)")
    fz = json.load(open(FROZEN))["benchmarks"]["alanine_phi"]["arms"][arm]
    return dict(fz["knobs"])


def engine_method(arm):
    import cells
    return "abf" if arm in ("abf", "abf_w10") else cells.ALANINE_METHOD[arm]


def arm_cfg_digest(arm):
    b = engine_base()
    b.update(arm_knobs(arm))
    return hashlib.sha256(json.dumps(dict(b, method=engine_method(arm)), sort_keys=True).encode()).hexdigest()[:16]


# ================================================================================================ jobs
def seed_block(name, X=None):
    lo, hi = (X or load_config())["seeds"][name]
    return list(range(int(lo), int(hi) + 1))


def horizon_cfg(X, smoke=False):
    """The allocation horizon (B, W_cap, save_every) and the fixed-replica horizon of the main design or the smoke."""
    S, P = X["science"], X["pilot"]
    if not smoke:
        return dict(B=int(P["B_walker_steps"]), W_cap_s=float(P["W_cap_s"]), save_every=int(P["save_every"]),
                    N_fixed=int(S["fixed_N"]), n_fixed=int(S["fixed_n_steps"]), se_fixed=int(S["fixed_save_every"]),
                    guard_s=float(S["fixed_guard_cap_s"]))
    M = X["smoke"]
    return dict(B=int(M["B_walker_steps"]), W_cap_s=float(M["W_cap_s"]), save_every=int(M["save_every"]),
                N_fixed=int(S["fixed_N"]), n_fixed=int(M["fixed_n_steps"]), se_fixed=int(M["save_every"]),
                guard_s=float(M["fixed_guard_cap_s"]))


def make_job(kind, arm, N, seed, role=None, X=None, smoke=False):
    """One run.  bench: a throughput window.  pilot / chosen: n_steps = ceil(B / N), engine wall cap W_cap (the engine
    stops after the first save past it), W_censor_s = W_cap.  fixed / shared: N_fixed over the Experiment I horizon with
    the guard cap (never binding in practice); a shared run also serves the chosen role (W_censor_s = W_cap, scored on
    its prefix at W_cap)."""
    X = X or load_config()
    S = X["science"]
    if kind not in KINDS or kind == "init":
        raise ALAError(f"kind {kind!r}")
    arm_knobs(arm)
    N = int(N)
    if kind == "bench":
        role = "bench"
        n, se, cap, cen = int(S["bench_steps"]), int(S["bench_steps"]) // 10, 0.0, None
    else:
        H = horizon_cfg(X, smoke)
        role = role or ("pilot" if kind == "pilot" else None)
        if (kind == "pilot") != (role == "pilot") or role not in ("pilot", "chosen") + FIXED_ROLES:
            raise ALAError(f"kind {kind!r} role {role!r}")
        if role in ("pilot", "chosen"):
            n, se, cap, cen = -(-H["B"] // N), H["save_every"], H["W_cap_s"], H["W_cap_s"]
        else:
            if N != H["N_fixed"]:
                raise ALAError(f"role {role} needs N {H['N_fixed']}, not {N}")
            n, se, cap = H["n_fixed"], H["se_fixed"], H["guard_s"]
            cen = H["W_cap_s"] if role == "shared" else None
    config = f"{arm}_N{N}" + ("" if kind in ("bench", "pilot") else f"_{role}")
    return dict(kind=kind, method=arm, N=N, seed=int(seed), n_steps=int(n), save_every=int(se), wall_cap_s=float(cap),
                W_censor_s=cen, role=role, stage="smoke" if smoke else "main", config=config)


def job_key(job):
    return f"{job['kind']}/{job['config']}/s{job['seed']}"


def job_paths(job, out_root=OUT_ROOT):
    base = os.path.join(out_root, job["kind"], job["config"], f"s{job['seed']}")
    return dict(base=base, json=base + ".json", npz=base + ".npz", log=base + ".log")


def init_path(N, seed, out_root=OUT_ROOT):
    return os.path.join(out_root, "init", f"N{int(N)}", f"s{int(seed)}.npz")


def _sha(path):
    with open(os.path.join(ROOT, path), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run_path_sha():
    """sha of the source of the functions a run executes in this module (RUN_PATH); the analysis code is outside."""
    src = "\n".join(inspect.getsource(globals()[f]) for f in RUN_PATH)
    return hashlib.sha256(src.encode()).hexdigest()[:16]


def signature_inputs(job):
    return dict(version=VERSION, job={k: job[k] for k in sorted(job) if k not in SIG_EXCLUDE_JOB_KEYS},
                engine=arm_cfg_digest(job["method"]), knobs=arm_knobs(job["method"]),
                sources={p: _sha(p) for p in RUN_SOURCES}, run_path=run_path_sha())


def job_signature(job):
    return hashlib.sha256(json.dumps(signature_inputs(job), sort_keys=True).encode()).hexdigest()[:16]


def record_status(job, out_root=OUT_ROOT):
    p = job_paths(job, out_root)
    if not (os.path.exists(p["json"]) and os.path.exists(p["npz"])):
        return "missing"
    try:
        r = json.load(open(p["json"]))
    except Exception:  # noqa: BLE001
        return "missing"
    if r.get("status") != "complete":
        return r.get("status", "missing")
    return "complete" if r.get("signature") == job_signature(job) else "stale"


def thresholds(X=None):
    S = spec(X)
    t = json.load(open(os.path.join(ROOT, S["thresholds_file"])))["frozen"]
    return dict(zip(S["threshold_names"], [float(x) for x in t]))


def check_software(kind, stage="main"):
    import torch
    sw = load_config().get("software")
    if stage == "smoke" or kind == "smoke" or not sw:
        return
    env, tv = os.environ.get("ALA_ENV", ""), torch.__version__
    if env != sw["env"] or tv != sw["torch"]:
        raise ALAError(f"software mismatch: env {env!r} torch {tv} vs {sw['env']!r} {sw['torch']}")


# ================================================================================================ the run child
class Scorer(AC.Scorer):
    """ala_common.Scorer (equilibrium weight on the cells within 8 kT) plus e_F_u, the uniform-weight column of
    Experiment I (calibrate_alanine._refs: weight 1 on every finite cell of the phi marginal; _aligned_l2_batch)."""

    def __init__(self):
        super().__init__()
        F = self.pack["F"]
        self.ok_u = np.isfinite(F)
        self.Fref_u = F[self.ok_u]
        w = np.where(self.ok_u, 1.0, 0.0)[self.ok_u]
        self.w_u = w / w.sum()

    def e_F_u(self, pmf):
        d = np.asarray(pmf, float)[..., self.ok_u] - self.Fref_u
        c = (d * self.w_u).sum(-1, keepdims=True)
        return np.sqrt(((d - c) ** 2 * self.w_u).sum(-1))


def build_init(N, seed, out_root=OUT_ROOT):
    """N walkers thermalised for init_equil_ps in C7eq (run_alanine_study.init_c7eq, generator seed = the seed),
    shared by every arm of (N, seed); its wall time is recorded."""
    import torch
    from run_alanine_study import init_c7eq
    from alanine.basins import from_reference
    from alanine.graphed import GraphedForces
    path = init_path(N, seed, out_root)
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    facts = AC._device_facts()
    b = engine_base()
    dtype = torch.float64
    _, ref_meta = from_reference(AC.REF)
    tff, X0, phash = AC._physics("cuda", dtype, ref_meta)
    t0 = time.perf_counter()
    ff = GraphedForces(tff, batch=int(N), device="cuda", dtype=dtype)
    init = init_c7eq(X0, AC._FF(tff, ff), 1, int(N), float(b["init_equil_ps"]), float(b["dt"]), float(b["gamma"]),
                     float(b["temperature"]), "cuda", dtype, seed=int(seed))
    x = init.cpu().numpy()
    wall = time.perf_counter() - t0
    if not np.isfinite(x).all():
        raise ALAError(f"non-finite initial ensemble N {N} seed {seed}")
    meta = dict(N=int(N), seed=int(seed), init="c7eq", init_equil_ps=float(b["init_equil_ps"]), dt=float(b["dt"]),
                gamma=float(b["gamma"]), temperature=float(b["temperature"]), param_hash=phash, init_wall_s=wall,
                version=VERSION, git_commit=AC.git_commit(), **facts)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, init=x, meta=json.dumps(meta))
    os.replace(tmp, path)
    return path


def _proc_ticks(cpus):
    """(busy, total) jiffies summed over the logical cpus `cpus` (/proc/stat) and this process's own utime + stime
    (all threads; /proc/self/stat), for the host-load covariate of a run (None if unreadable)."""
    try:
        busy = tot = 0
        want = set(int(c) for c in cpus)
        with open("/proc/stat") as fh:
            for ln in fh:
                if ln.startswith("cpu") and ln[3:4].isdigit():
                    f = ln.split()
                    if int(f[0][3:]) in want:
                        v = [int(x) for x in f[1:9]]          # user nice system idle iowait irq softirq steal
                        b = v[0] + v[1] + v[2] + v[5] + v[6] + v[7]
                        busy += b
                        tot += b + v[3] + v[4]
        st = open("/proc/self/stat").read().rsplit(")", 1)[1].split()
        return busy, tot, int(st[11]) + int(st[12])
    except (OSError, ValueError, IndexError):
        return None


def _gpu_apps(uuid):
    """PIDs of the compute processes nvidia-smi lists on the GPU `uuid` (None if nvidia-smi cannot tell)."""
    import subprocess
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
    except Exception:  # noqa: BLE001
        return None
    if r.returncode != 0:
        return None
    pids = []
    for ln in r.stdout.splitlines():
        f = [x.strip() for x in ln.split(",")]
        if len(f) == 2 and f[0].isdigit() and (not uuid or f[1] == uuid):
            pids.append(int(f[0]))
    return pids


def run_child(job, out_root=OUT_ROOT, launch_epoch=None):
    """Run one job in this (fresh) process and write its record, then score it (score_record, outside the run path).
    A fixed-role run stopped by the guard cap is a failed run (PREREGISTRATION §4): the first time its outputs are
    kept as <base>.attempt1.* and the child fails, so the runner releases the claim and a later pass reruns it once;
    a second stop is recorded (guard_truncated) and enters the analyses as a failure."""
    launch_epoch = float(launch_epoch) if launch_epoch is not None else time.time()
    t_imp = time.time()
    import torch
    from alanine.basins import from_reference
    from alanine.core1d_ala import Ala1DSimConfig, BackboneCV1D, run_sampler_ala1d
    from alanine.dynamics import KB
    from alanine.graphed import GraphedCV, GraphedForces
    check_software(job["kind"], job.get("stage", "main"))
    paths = job_paths(job, out_root)
    os.makedirs(os.path.dirname(paths["base"]), exist_ok=True)
    sig = job_signature(job)
    facts = AC._device_facts()
    N, seed, arm = int(job["N"]), int(job["seed"]), job["method"]
    dtype = torch.float64
    bm, ref_meta = from_reference(AC.REF)
    tff, X0, phash = AC._physics("cuda", dtype, ref_meta)
    labels = bm.label_tensor(device="cuda")
    b = engine_base()
    b.update(arm_knobs(arm))
    b.update(n_replicas=N, n_steps=int(job["n_steps"]), save_every=int(job["save_every"]), rng_seed=seed,
             wall_cap_s=float(job["wall_cap_s"]), store_accumulators=False)
    keys = set(Ala1DSimConfig.__dataclass_fields__)
    unknown = set(b) - keys - {"init_equil_ps"}
    if unknown:
        raise ALAError(f"engine keys not in Ala1DSimConfig: {sorted(unknown)}")
    sim = Ala1DSimConfig(**{k: v for k, v in b.items() if k in keys})
    cv = BackboneCV1D(sim.cv)
    ip = init_path(N, seed, out_root)
    if not os.path.exists(ip):
        raise ALAError(f"initial ensemble {ip} is missing (run the init job first)")
    cached = np.load(ip, allow_pickle=True)
    imeta = json.loads(str(cached["meta"]))
    want = dict(N=N, seed=seed, init_equil_ps=float(b["init_equil_ps"]), dt=sim.dt, gamma=sim.gamma,
                temperature=sim.temperature, param_hash=phash)
    if {k: imeta.get(k) for k in want} != want:
        raise ALAError(f"initial ensemble {ip} was built for other settings")
    init = torch.as_tensor(cached["init"], device="cuda", dtype=dtype)
    t_cap = time.perf_counter()
    force_fn = GraphedForces(tff, batch=N, device="cuda", dtype=dtype)
    cv_run = GraphedCV(cv, batch=N, beta=1.0 / (KB * sim.temperature), n_atoms=tff.n_atoms, device="cuda", dtype=dtype)
    capture_s = time.perf_counter() - t_cap
    cpus = sorted(os.sched_getaffinity(0))
    tk0 = _proc_ticks(cpus)
    out = run_sampler_ala1d(engine_method(arm), tff, cv_run, sim, [seed], init, labels, "cuda", dtype=dtype,
                            dump_dir=os.path.join(out_root, "_failures"), force_fn=force_fn, verbose=False)
    tk1 = _proc_ticks(cpus)
    uuid = facts["hardware"].get("gpu_uuid", "")
    apps = _gpu_apps(uuid)
    wall = np.asarray(out["wall_s_at_save"], float)
    steps = np.asarray(out["steps"], np.int64)
    pmf = np.asarray(out["pmf"], float)[:, 0]
    scorer = Scorer()
    e, e_u = scorer.e_F(pmf), scorer.e_F_u(pmf)
    so = float(out["timed_start_epoch"]) - launch_epoch
    half = len(steps) // 2
    c_ss = (wall[-1] - wall[half]) / max(int(steps[-1] - steps[half]), 1)
    host = dict(pinned_cpus=cpus, ticks_start=tk0, ticks_end=tk1)
    if tk0 and tk1:
        db, dt_, do = tk1[0] - tk0[0], tk1[1] - tk0[1], tk1[2] - tk0[2]
        host.update(busy_frac=db / max(dt_, 1), own_frac=do / max(dt_, 1),
                    foreign_busy_frac=max(db - do, 0) / max(dt_, 1))
    foreign = None if apps is None else [p for p in apps if p != os.getpid()]
    gpu = dict(uuid=uuid, apps=apps, own_pid=os.getpid(), own_pid_seen=(None if apps is None else os.getpid() in apps),
               foreign_pids=foreign)
    truncated = bool(out["truncated"])
    rec = dict(status="complete", signature=sig, version=VERSION, job=job, key=job_key(job), arm=arm,
               role=job.get("role"), engine_method=engine_method(arm), knobs=arm_knobs(arm),
               frozen_file=os.path.relpath(FROZEN, ROOT),
               frozen_sha256=(hashlib.sha256(open(FROZEN, "rb").read()).hexdigest()
                              if os.path.exists(FROZEN) else None),
               **facts, git_commit=AC.git_commit(), host=os.uname().nodename,
               pbs_jobid=os.environ.get("PBS_JOBID", ""), N=N, seed=seed, n_steps=int(job["n_steps"]),
               steps_done=int(out["steps_done"]), truncated=truncated,
               T_N_ps=float(job["n_steps"]) * sim.dt, T_done_ps=float(out["steps_done"]) * sim.dt, dt_ps=sim.dt,
               save_step=steps, wall_s_at_save=wall, e_F=e, e_F_u=e_u, e_flat=scorer.e_flat,
               start_overhead_s=so, import_s=t_imp - launch_epoch, graph_capture_s=capture_s,
               init_wall_s=float(imeta["init_wall_s"]), wall_total_s=float(out["wall_seconds"]),
               ms_per_step=float(out["ms_per_step"]), c_ss_ms_per_step=1e3 * float(c_ss),
               c_ss_us_per_walker_step=1e6 * float(c_ss) / N, peak_cuda_gib=float(out["peak_cuda_gib"]),
               total_events=int(np.asarray(out["total_events"]).sum()), clip_fraction=float(out["clip_fraction"]),
               final_e_F=float(e[-1]), config_hash=out["config_hash"], param_hash=phash,
               covariates=dict(host=host, gpu=gpu))
    arrays = {k: np.asarray(out[k])[:, 0] if np.asarray(out[k]).ndim >= 2 and k not in ("first_hit", "final_pmf")
              else np.asarray(out[k]) for k in KEEP if k in out}
    dest = paths
    if job.get("role") in FIXED_ROLES and truncated:
        a1 = paths["base"] + ".attempt1"
        if not os.path.exists(a1 + ".json"):
            rec["status"] = "guard_truncated"
            dest = dict(json=a1 + ".json", npz=a1 + ".npz")
        else:
            rec["guard_truncated"] = True          # second stop: a failed run, recorded and never dropped
            rec["attempt1"] = os.path.relpath(a1 + ".json", out_root)
    tmp = dest["npz"] + ".tmp.npz"
    np.savez_compressed(tmp, save_step=steps, wall_s_at_save=wall, e_F=e, e_F_u=e_u, grid=np.asarray(out["grid"]),
                        **arrays)
    os.replace(tmp, dest["npz"])
    AC.jdump(rec, dest["json"])
    if rec["status"] != "complete":
        raise ALAError(f"{job_key(job)}: fixed-role run stopped by the guard cap at {job['wall_cap_s']} s "
                       f"({rec['steps_done']}/{rec['n_steps']} steps): kept as attempt 1, to be rerun once")
    try:
        rec.update(score_record(rec, dict(save_step=steps, wall_s_at_save=wall, e_F=e, e_F_u=e_u)))
    except Exception as ex:  # noqa: BLE001  (a scoring bug must not cost the run: `rescore` fixes it)
        rec["score_error"] = repr(ex)
    AC.jdump(rec, paths["json"])
    return rec


# ================================================================================================ scoring (analysis)
def _expb():
    for p in (os.path.join(ROOT, "scripts", "final_campaign"), os.path.join(ROOT, "scripts", "equal_budget")):
        if p not in sys.path:
            sys.path.append(p)
    import expB_common
    return expB_common


def cap_prefix(wall, W_censor):
    """Number of saves of the run capped at W_censor: up to and including the first save whose wall exceeds it (the
    engine's stop rule, core1d_ala: the cap is run control only, so the capped run is this prefix of a longer one)."""
    wall = np.asarray(wall, float)
    if W_censor is None:
        return int(wall.size)
    over = np.flatnonzero(wall > float(W_censor))
    return int(wall.size) if over.size == 0 else int(over[0]) + 1


def endpoints(e, wall, step, N, thr, e_flat, W_censor=None, start_overhead_s=0.0, init_wall_s=0.0):
    """Per-run endpoints on the prefix at W_censor (pure): W_eps (timed clock, persistent: ala_common.persistent_index),
    W_eps_interp (expB_common.w_interp), W_eps_e2e (+ process start), W_eps_full (+ the initial ensemble's cost), force
    evaluations N x steps at the W_eps save; censored = inf, and W_eps > W_censor is censored too."""
    C = _expb()
    k = cap_prefix(wall, W_censor)
    e = np.asarray(e, float)[:k]
    wall = np.asarray(wall, float)[:k]
    step = np.asarray(step, np.int64)[:k]
    out = dict(final_e_F=float(e[-1]), completion_wall_s=float(wall[-1]), last_step=int(step[-1]), n_saves=int(k),
               e_flat=float(e_flat), W_censor_s=W_censor)
    for name, eps in thr.items():
        i = AC.persistent_index(e, float(eps))
        W = math.inf if i < 0 else float(wall[i])
        cens = i < 0 or (W_censor is not None and W > float(W_censor))
        out[f"W_{name}"] = math.inf if cens else W
        out[f"W_{name}_interp"] = math.inf if cens else float(C.w_interp(e, wall, float(eps), float(e_flat)))
        out[f"W_{name}_e2e"] = math.inf if cens else W + float(start_overhead_s)
        out[f"W_{name}_full"] = math.inf if cens else W + float(start_overhead_s) + float(init_wall_s)
        out[f"censored_{name}"] = bool(cens)
        out[f"idx_{name}"] = int(i)
        out[f"step_{name}"] = int(step[i]) if i >= 0 else -1
        out[f"force_evals_{name}"] = math.inf if cens else float(N) * float(step[i])
    return out


def exp1_ibar(t_ps, e, window):
    """Experiment I's Ibar_F: trapezoid of e over the saves in [t0, T] (ps) divided by the covered span
    (calibrate_alanine._integ)."""
    t_ps, e = np.asarray(t_ps, float), np.asarray(e, float)
    m = (t_ps >= window[0] - 1e-9) & (t_ps <= window[1] + 1e-9)
    if m.sum() < 2:
        return math.nan
    return float(np.trapezoid(e[m], t_ps[m]) / (t_ps[m][-1] - t_ps[m][0]))


def exp1_window():
    return tuple(float(x) for x in _alanine()["primary_window_ps"])


def score_record(rec, arrays, X=None):
    """Endpoints of one record from its arrays (save_step, wall_s_at_save, e_F, e_F_u): 'endpoints' is the role's own
    view (fixed / shared: the whole run, plus Experiment I's Ibar_F over [1, 100] ps, equilibrium and uniform weight;
    pilot / chosen: the allocation view, censored at W_cap); a shared run adds 'endpoints_chosen' (its prefix at W_cap,
    censored at W_cap: the run a chosen N 2048 arm would have made).  A fixed-role run that did not finish its horizon
    is a failure: completion and Experiment I's Ibar_F are +inf.  Every view stores the thresholds it used."""
    job = rec["job"]
    role = job.get("role")
    if role == "bench":
        return {}
    thr = thresholds(X)
    e, wall, step = arrays["e_F"], arrays["wall_s_at_save"], arrays["save_step"]
    args = (int(rec["N"]), thr, float(rec["e_flat"]))
    kw = dict(start_overhead_s=float(rec["start_overhead_s"]), init_wall_s=float(rec["init_wall_s"]))
    out = {}
    if role in FIXED_ROLES:
        ep = endpoints(e, wall, step, *args, W_censor=None, **kw)
        done = int(rec["steps_done"]) == int(rec["n_steps"]) and not rec.get("truncated")
        if done:
            t = np.asarray(step, float) * float(rec["dt_ps"])
            w = exp1_window()
            ep.update(Ibar_F_exp1=exp1_ibar(t, e, w), Ibar_F_u_exp1=exp1_ibar(t, arrays["e_F_u"], w), exp1_window_ps=w)
        else:
            ep.update(completion_wall_s=math.inf, Ibar_F_exp1=math.inf, Ibar_F_u_exp1=math.inf, failed="truncated")
        out["endpoints"] = ep
    if role in ALLOC_ROLES:
        out["endpoints_chosen" if role == "shared" else "endpoints"] = endpoints(
            e, wall, step, *args, W_censor=job["W_censor_s"], **kw)
    for v in out.values():
        v["thresholds"] = thr
    return out


def alloc_view(rec):
    """The allocation-horizon endpoints of a pilot / chosen / shared record."""
    return rec["endpoints_chosen"] if rec["job"].get("role") == "shared" else rec["endpoints"]


def fixed_view(rec):
    return rec["endpoints"]


def load_arrays(job, out_root=OUT_ROOT):
    with np.load(job_paths(job, out_root)["npz"]) as z:
        return {k: np.asarray(z[k]) for k in ("save_step", "wall_s_at_save", "e_F", "e_F_u") if k in z.files}


def check_scored(recs, X=None, views=("endpoints", "endpoints_chosen")):
    """The analyses refuse unscored records and records scored with thresholds other than the config's."""
    want = thresholds(X)
    bad = []
    for r in recs:
        if r["job"].get("role") == "bench":
            continue
        if r.get("score_error") or "endpoints" not in r:
            bad.append(f"{r['key']}: unscored ({r.get('score_error', 'no endpoints')})")
            continue
        for v in views:
            if v in r and r[v].get("thresholds") != want:
                bad.append(f"{r['key']}: {v} scored with {r[v].get('thresholds')}")
    if bad:
        raise ALAError(f"{len(bad)} record(s) need `rescore` (config thresholds {want}): {bad[0]}")


def _canon(x):
    return json.dumps(x, sort_keys=True, default=float)        # strings: NaN compares equal to NaN


def rescore(kind, X=None, out_root=OUT_ROOT, write=True, force=False, smoke=False):
    """Re-score the endpoints of every complete record of a block from its stored arrays (no rerun); returns the
    number of records whose endpoints changed."""
    X = X or load_config()
    n = changed = 0
    for j in [j for js in plan_parts(kind, X, smoke, out_root).values() for j in js if j["kind"] == kind]:
        p = job_paths(j, out_root)
        if record_status(j, out_root) != "complete":
            continue
        rec = json.load(open(p["json"]))
        new = score_record(rec, load_arrays(j, out_root), X)
        n += 1
        old = {k: rec.get(k) for k in new}
        if force or _canon(old) != _canon(new) or rec.get("score_error"):
            changed += 1
            rec.update(new)
            rec.pop("score_error", None)
            if write:
                AC.jdump(rec, p["json"])
    print(f"rescore {kind}: {n} records, {changed} changed{'' if write else ' (dry run)'}")
    return changed


def summary_line(rec):
    ep = rec.get("endpoints")
    if ep and rec["job"].get("role") in ALLOC_ROLES:
        ep = alloc_view(rec)
    names = spec()["threshold_names"]
    w = " ".join(f"W_{n}={ep[f'W_{n}']:.4g}" for n in names) if ep else ""
    cv = rec.get("covariates", {})
    fb = cv.get("host", {}).get("foreign_busy_frac")
    return (f"DONE {rec['key']} steps {rec['steps_done']}/{rec['n_steps']}{' (capped)' if rec['truncated'] else ''} "
            f"wall {rec['wall_total_s']:.1f}s c_ss {rec['c_ss_ms_per_step']:.3f} ms/step "
            f"({rec['c_ss_us_per_walker_step']:.2f} us/walker-step) overhead {rec['start_overhead_s']:.1f}s "
            f"e_F {rec['final_e_F']:.3f} events {rec['total_events']} {w} "
            f"host-foreign {fb if fb is None else round(fb, 3)} gpu-foreign {cv.get('gpu', {}).get('foreign_pids')} "
            f"[{AC.hw_label(rec.get('hardware', {}), short=True)} {rec.get('hardware', {}).get('gpu_uuid', '?')} "
            f"on {rec.get('host', '?')}]{' SCORE_ERROR' if rec.get('score_error') else ''}")


# ================================================================================================ plans
def with_init(jobs):
    seen, out = set(), []
    for j in jobs:
        k = (j["N"], j["seed"])
        if k not in seen:
            seen.add(k)
            out.append(dict(kind="init", N=j["N"], seed=j["seed"]))
        out.append(j)
    return out


def seed_order(seed, n, X):
    return [int(i) for i in np.random.default_rng(int(X["order_seed"]) + int(seed)).permutation(int(n))]


def plan_bench(X):
    S = X["science"]
    jobs = [make_job("bench", a, N, s, X=X) for s in seed_block("bench", X) for N in S["bench_N"] for a in ARMS]
    return {"all": with_init(jobs)}


def pilot_seeds(X, smoke):
    return [seed_block("smoke", X)[0]] if smoke else seed_block("pilot", X)


def confirm_seeds(X, smoke):
    return [seed_block("smoke", X)[1]] if smoke else seed_block("confirm", X)


def plan_pilot(X, smoke=False):
    """Per seed the arm x N cells in the order default_rng(order_seed + seed).permutation, split into parts by the
    N groups of pilot.parts (disjoint (N, seed) initial ensembles per part: one part = one 2 h gdev job)."""
    P = X["smoke"] if smoke else X["pilot"]
    arms, Ns = list(P.get("arms") or ARMS), [int(n) for n in P["N"]]
    groups = [[int(n) for n in g] for g in (P.get("parts") or [Ns])]
    if sorted(n for g in groups for n in g) != sorted(Ns):
        raise ALAError(f"pilot.parts {groups} must partition pilot.N {Ns}")
    parts = {}
    for seed in pilot_seeds(X, smoke):
        cells = [(a, N) for N in Ns for a in arms]
        order = seed_order(seed, len(cells), X)
        for gi, g in enumerate(groups):
            js = [make_job("pilot", cells[i][0], cells[i][1], seed, "pilot", X, smoke) for i in order
                  if cells[i][1] in g]
            parts[f"s{seed}{'abcdefgh'[gi]}"] = with_init(js)
    return parts


def allocation_path(out_root=OUT_ROOT):
    return os.path.join(out_root, "pilot", "allocation.json")


def confirm_arms(alloc, X, smoke=False):
    """[(role, arm, N)] of one confirmation seed, canonical order: per arm its fixed-replica run, then its chosen run
    unless the chosen N is N_fixed with the same horizon (then one 'shared' run serves both)."""
    H = horizon_cfg(X, smoke)
    arms = list((X["smoke"].get("arms") if smoke else None) or ARMS)
    out = []
    for a in arms:
        Nc = int(alloc["arms"][a]["chosen"]["N"])
        if Nc == H["N_fixed"] and -(-H["B"] // Nc) == H["n_fixed"] and H["save_every"] == H["se_fixed"]:
            out.append(("shared", a, Nc))
        else:
            out += [("fixed", a, H["N_fixed"]), ("chosen", a, Nc)]
    return out


def plan_confirm(X, smoke=False, out_root=OUT_ROOT):
    p = allocation_path(out_root)
    if not os.path.exists(p):
        raise ALAError(f"no allocation decision at {p}: run `decide` after the pilot")
    alloc = json.load(open(p))
    if alloc.get("problem"):
        raise ALAError(f"allocation decision has a problem: {alloc['problem']}")
    arms = confirm_arms(alloc, X, smoke)
    parts = {}
    for seed in confirm_seeds(X, smoke):
        js = [make_job("confirm", arms[i][1], arms[i][2], seed, arms[i][0], X, smoke)
              for i in seed_order(seed, len(arms), X)]
        parts[f"s{seed}"] = with_init(js)
    return parts


def plan_parts(what, X=None, smoke=False, out_root=OUT_ROOT):
    X = X or load_config()
    if what == "bench":
        if smoke:
            raise ALAError("no smoke bench")
        return plan_bench(X)
    if what == "pilot":
        return plan_pilot(X, smoke)
    if what == "confirm":
        return plan_confirm(X, smoke, out_root)
    raise ALAError(f"plan {what!r}")


def _write(name, jobs, out_root=OUT_ROOT):
    d = os.path.join(out_root, "jobs")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name + ".jsonl")
    tmp = p + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    os.replace(tmp, p)
    return p


def plan(what, smoke=False, out_root=OUT_ROOT, X=None):
    """Write jobs/<what>_<part>.jsonl per part and jobs/<what>.jsonl (all parts; 'smoke_' prefix for the smoke)."""
    parts = plan_parts(what, X, smoke, out_root)
    pre = ("smoke_" if smoke else "") + what
    allj, seen = [], set()
    for part, js in parts.items():
        _write(f"{pre}_{part}", js, out_root)
        for j in js:
            k = json.dumps(j, sort_keys=True)
            if k not in seen:
                seen.add(k)
                allj.append(j)
    p = _write(pre, allj, out_root)
    n_run = sum(j["kind"] != "init" for j in allj)
    print(f"{os.path.relpath(p, ROOT)}: {len(allj)} jobs ({n_run} runs, {len(allj) - n_run} initial ensembles) in "
          f"{len(parts)} part(s): {', '.join(parts)}")
    return p


def check_list(path, out_root=OUT_ROOT):
    """0 if every job of a job list is complete (init file present; record complete with a matching signature)."""
    jobs = [json.loads(ln) for ln in open(path) if ln.strip()]
    bad = []
    for j in jobs:
        ok = (os.path.exists(init_path(j["N"], j["seed"], out_root)) if j["kind"] == "init"
              else record_status(j, out_root) == "complete")
        if not ok:
            bad.append(f"init N{j['N']} s{j['seed']}" if j["kind"] == "init"
                       else f"{job_key(j)}: {record_status(j, out_root)}")
    print(f"CHECK_LIST {os.path.basename(path)}: {len(jobs) - len(bad)}/{len(jobs)} complete" +
          (f"; missing: {', '.join(bad[:8])}{' ...' if len(bad) > 8 else ''}" if bad else ""))
    return 0 if not bad else 1


# ================================================================================================ analyses
def _records(jobs, out_root):
    recs, missing = [], []
    for j in jobs:
        st = record_status(j, out_root)
        if st != "complete":
            missing.append(f"{job_key(j)}: {st}")
            continue
        recs.append(json.load(open(job_paths(j, out_root)["json"])))
    return recs, missing


def _qinf(x, q=50):
    from wc_cpu import quantile_inf             # the CPU layer's median (eqb_metrics.quantile_inf): censored = +inf
    return quantile_inf(list(x), q)


def _flag(rec, X):
    """Covariate flag of a run (no repeat on the A100, config contention): foreign compute processes on its GPU, or
    net foreign busy of its pinned host cpus above the threshold."""
    C = X["contention"]
    cv = rec.get("covariates", {})
    fb = cv.get("host", {}).get("foreign_busy_frac")
    fp = cv.get("gpu", {}).get("foreign_pids")
    return bool(fp) or (fb is not None and fb > float(C["host_foreign_busy_flag"]))


def _hw(recs):
    return sorted({f"{AC.hw_label(r.get('hardware', {}))} [{r.get('hardware', {}).get('gpu_uuid', '?')}]"
                   for r in recs})


def decide(X=None, out_root=OUT_ROOT, smoke=False, allow_incomplete=False, write=True):
    """Each arm's N by the allocation rule (config allocation_rule; wc_cpu.choose_N, the CPU layer's code) on the
    pilot's allocation view (W_mid > W_cap censored); per (arm, N) also the seeds reaching mid, the selection events
    (a chosen N where a selection arm made no event is flagged: selection inactive), the steady-state cost against
    the bench, the hosts and GPUs, and the covariate flags (flagged_seeds).  Refuses an incomplete pilot."""
    from wc_cpu import choose_N
    X = X or load_config()
    jobs = [j for js in plan_pilot(X, smoke).values() for j in js if j["kind"] == "pilot"]
    recs, missing = _records(jobs, out_root)
    if missing and not allow_incomplete:
        raise ALAError(f"pilot incomplete ({len(missing)} of {len(jobs)} runs): {missing[0]}")
    check_scored(recs, X)
    R = X["allocation_rule"]
    H = horizon_cfg(X, smoke)
    bench = {}
    bp = os.path.join(out_root, "bench", "summary.json")
    if os.path.exists(bp):
        bench = json.load(open(bp)).get("arms", {})
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in recs:
        by[r["arm"]][int(r["N"])].append(r)
    arms = list((X["smoke"].get("arms") if smoke else None) or ARMS)
    out = dict(rule=R, W_cap_s=H["W_cap_s"], B_walker_steps=H["B"], thresholds=thresholds(X), stage=jobs[0]["stage"],
               n_runs=len(recs), missing=missing, arms={}, hardware=_hw(recs))
    flagged = 0
    for a in arms:
        per_N, info_N = {}, {}
        for N, rs in sorted(by[a].items()):
            rs = sorted(rs, key=lambda r: r["seed"])
            ev = [alloc_view(r) for r in rs]
            per_N[N] = dict(W_mid=[AC.num(v["W_mid"]) for v in ev], W_loose=[AC.num(v["W_loose"]) for v in ev],
                            fe_mid=[AC.num(v["force_evals_mid"]) for v in ev])
            fl = [r["seed"] for r in rs if _flag(r, X)]
            flagged += len(fl)
            c = float(np.median([r["c_ss_ms_per_step"] for r in rs]))
            bc = (bench.get(a, {}).get(str(N)) or {}).get("median_c_ss_ms_per_step")
            info_N[str(N)] = dict(
                n_seeds=len(rs), seeds=[r["seed"] for r in rs], n_steps=int(rs[0]["n_steps"]),
                median_W_mid=_qinf(per_N[N]["W_mid"]), median_W_loose=_qinf(per_N[N]["W_loose"]),
                median_force_evals_mid=_qinf(per_N[N]["fe_mid"]),
                reached_mid=int(np.isfinite(per_N[N]["W_mid"]).sum()), W_mid=per_N[N]["W_mid"],
                median_events=float(np.median([r["total_events"] for r in rs])),
                n_zero_event_runs=int(sum(r["total_events"] == 0 for r in rs)),
                median_c_ss_ms_per_step=c, bench_c_ss_ms_per_step=bc, c_ss_over_bench=(c / bc if bc else None),
                n_truncated=int(sum(bool(r["truncated"]) for r in rs)),
                median_T_done_ps=float(np.median([r["T_done_ps"] for r in rs])),
                hosts=sorted({r["host"] for r in rs}), flagged_seeds=fl)
        if not per_N:
            out["arms"][a] = dict(status="no pilot records")
            out["problem"] = f"no pilot records for {a}"
            continue
        N, dec = choose_N(per_N, float(R["tie_frac"]))
        dec = {k: ({str(n): x for n, x in v.items()} if isinstance(v, dict) else v) for k, v in dec.items()}
        sel_off = a in SELECTION_ARMS and info_N[str(N)]["median_events"] == 0
        out["arms"][a] = dict(chosen=dict(N=int(N), n_steps=int(-(-H["B"] // int(N))), W_cap_s=H["W_cap_s"],
                                          selection_inactive=bool(sel_off)),
                              decision=dec, per_N=info_N)
    out["flagged_seeds"] = flagged
    if missing:
        out["incomplete"] = True
    if write:
        os.makedirs(os.path.dirname(allocation_path(out_root)), exist_ok=True)
        AC.jdump(out, allocation_path(out_root))
    for a, v in out["arms"].items():
        if "chosen" in v:
            d = v["decision"]
            print(f"DECIDE {a}: N {v['chosen']['N']} (median W_mid {AC.num(d.get('median_W_mid'))}, reached "
                  f"{d.get('reach')}, {'identifiable' if d.get('identifiable') else d.get('flag')}"
                  f"{', selection inactive' if v['chosen']['selection_inactive'] else ''})")
    return out


def w_star(X=None, out_root=OUT_ROOT, smoke=False, write=True):
    """W* by rule (config W_star_rule): floor(min over the arms of the median over the confirmation seeds of the
    completion wall of the fixed-role runs (fixed or shared; a run that did not finish its horizon is +inf)).  Then
    Ibar_F^wall(W*) (expB_common.ibar_wall, e_flat before the first save) of every confirmation run.  Completeness
    guard: every arm must hold every confirmation seed at N_fixed and the fixed horizon, scored with the config's
    thresholds; otherwise `problem` is set and W* stays undefined."""
    X = X or load_config()
    C = _expb()
    H = horizon_cfg(X, smoke)
    jobs = [j for js in plan_confirm(X, smoke, out_root).values() for j in js if j["kind"] == "confirm"]
    recs, missing = _records(jobs, out_root)
    check_scored(recs, X)
    seeds = confirm_seeds(X, smoke)
    arms = {}
    for r in recs:
        if r["job"]["role"] not in FIXED_ROLES:
            continue
        a = arms.setdefault(r["arm"], dict(seeds=[], walls=[], roles=[], flagged=[]))
        a["seeds"].append(int(r["seed"]))
        a["walls"].append(AC.num(fixed_view(r)["completion_wall_s"]))
        a["roles"].append(r["job"]["role"])
        if _flag(r, X):
            a["flagged"].append(int(r["seed"]))
    for a in arms.values():
        a["walls"] = [math.inf if w is None else float(w) for w in a["walls"]]
        a["n"] = len(a["walls"])
        a["median_completion_wall_s"] = _qinf(a["walls"]) if a["walls"] else math.nan
    want_arms = list((X["smoke"].get("arms") if smoke else None) or ARMS)
    out = dict(rule=X["W_star_rule"], stage="smoke" if smoke else "main", N_fixed=H["N_fixed"], n_fixed=H["n_fixed"],
               expected_seeds=len(seeds), arms=arms, W_star_s=math.nan, argmin_arm=None, missing=missing,
               flagged_seeds=sum(len(a["flagged"]) for a in arms.values()), hardware=_hw(recs))
    probs = [f"{m}: no fixed-role runs" for m in want_arms if m not in arms]
    probs += [f"{m}: {a['n']} of {len(seeds)} seeds" for m, a in arms.items() if a["n"] != len(seeds)]
    probs += [k for k in missing if k.split("/")[1].endswith(FIXED_ROLES)][:5]   # missing chosen runs do not block
    meds = {m: a["median_completion_wall_s"] for m, a in arms.items()}
    if not probs and not all(math.isfinite(v) for v in meds.values()):
        probs.append("a median completion wall is +inf (fixed-role failures): W* undefined")
    if probs:
        out["problem"] = "; ".join(probs)
    else:
        arg = min(meds, key=lambda m: meds[m])
        Ws = float(math.floor(meds[arg]))
        out.update(W_star_s=Ws, argmin_arm=arg, min_median_completion_wall_s=meds[arg])
        runs = []
        for r in recs:
            z = load_arrays(r["job"], out_root)
            e, wall = z["e_F"], z["wall_s_at_save"]
            runs.append(dict(key=r["key"], arm=r["arm"], role=r["job"]["role"], N=int(r["N"]), seed=int(r["seed"]),
                             Ibar_F_wall=float(C.ibar_wall(e, wall, Ws, float(r["e_flat"]))),
                             W_star_covered=bool(wall[-1] >= Ws), flagged=_flag(r, X)))
        out["runs"] = runs
        if Ws > H["W_cap_s"]:
            out["note"] = f"W* {Ws} s exceeds W_cap {H['W_cap_s']} s: chosen runs do not cover it"
    if write:
        p = os.path.join(out_root, "confirm", "w_star.json")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        AC.jdump(out, p)
    print(f"W_STAR {AC.num(out['W_star_s'])} s (argmin {out['argmin_arm']}){' PROBLEM ' + out['problem'] if 'problem' in out else ''}")
    return out


def _describe(x):
    x = [math.inf if v is None else float(v) for v in x]
    return dict(n=len(x), reached=int(np.isfinite(x).sum()), median=_qinf(x, 50), q25=_qinf(x, 25), q75=_qinf(x, 75))


def summarize_confirm(X=None, out_root=OUT_ROOT, smoke=False, write=True):
    """Descriptive per (arm, view): 'chosen' (chosen or shared runs, allocation view) and 'fixed' (fixed or shared
    runs, whole run): W_eps (timed, interp, e2e, full), force evaluations, Ibar_F^wall(W*) (from w_star.json),
    Experiment I's Ibar_F (fixed view), events, hosts and GPUs, flagged seeds."""
    X = X or load_config()
    jobs = [j for js in plan_confirm(X, smoke, out_root).values() for j in js if j["kind"] == "confirm"]
    recs, missing = _records(jobs, out_root)
    check_scored(recs, X)
    ws = {}
    wp = os.path.join(out_root, "confirm", "w_star.json")
    if os.path.exists(wp):
        W = json.load(open(wp))
        ws = {(r["key"]): r["Ibar_F_wall"] for r in W.get("runs", [])}
    names = spec(X)["threshold_names"]
    rows = collections.defaultdict(list)
    for r in recs:
        role = r["job"]["role"]
        if role in ("chosen", "shared"):
            rows[(r["arm"], "chosen")].append((r, alloc_view(r)))
        if role in FIXED_ROLES:
            rows[(r["arm"], "fixed")].append((r, fixed_view(r)))
    out = dict(stage="smoke" if smoke else "main", thresholds=thresholds(X), missing=missing, hardware=_hw(recs),
               arms={})
    for (a, view), rr in sorted(rows.items()):
        d = dict(N=sorted({int(r["N"]) for r, _ in rr}), seeds=[int(r["seed"]) for r, _ in rr],
                 events_median=float(np.median([r["total_events"] for r, _ in rr])),
                 hosts=sorted({r["host"] for r, _ in rr}), flagged_seeds=[int(r["seed"]) for r, _ in rr if _flag(r, X)])
        for n in names:
            for suf in ("", "_interp", "_e2e", "_full"):
                d[f"W_{n}{suf}"] = _describe([AC.num(v[f"W_{n}{suf}"]) for _, v in rr])
            d[f"force_evals_{n}"] = _describe([AC.num(v[f"force_evals_{n}"]) for _, v in rr])
        if ws:
            d["Ibar_F_wall"] = _describe([ws.get(r["key"]) for r, _ in rr])
        if view == "fixed":
            d["Ibar_F_exp1"] = _describe([AC.num(v.get("Ibar_F_exp1")) for _, v in rr])
            d["Ibar_F_u_exp1"] = _describe([AC.num(v.get("Ibar_F_u_exp1")) for _, v in rr])
        out["arms"].setdefault(a, {})[view] = d
    out["speedup"] = speedups(rows, confirm_seeds(X, smoke), names, out_root)
    if write:
        AC.jdump(out, os.path.join(out_root, "confirm", "summary.json"))
    return out


SPEEDUP_REFS = {"abf": ("abf_w10", "fr", "linear", "laplacian", "smc"),     # PREREGISTRATION §6.1 (vs ABF)
                "abf_w10": ("fr", "linear", "laplacian", "smc")}           # secondary: vs the strong-ABF arm


def speedups(rows, seeds, names, out_root=OUT_ROOT):
    """wc_cpu.speedup_paired (the CPU layer's code) per view ('chosen', 'fixed'), reference arm, arm and threshold,
    on the timed W_eps of the paired confirmation seeds.  A seed missing from an arm enters as +inf only if declared
    in <out>/confirm/failures.json ({arm: [seeds]}); any other gap leaves that speed-up 'incomplete'."""
    from wc_cpu import read_failures, speedup_paired
    fail = read_failures(os.path.join(out_root, "confirm", "failures.json"))
    seeds = [int(x) for x in seeds]
    W = {}
    for (arm, view), rr in rows.items():
        by = {int(r["seed"]): v for r, v in rr}
        for n in names:
            if all(s in by or (arm, s) in fail for s in seeds):
                W[(arm, view, n)] = [AC.num(by[s][f"W_{n}"]) if s in by else math.inf for s in seeds]
    out = {}
    for view in ("chosen", "fixed"):
        for ref, arms in SPEEDUP_REFS.items():
            for arm in arms:
                for n in names:
                    a, b = W.get((arm, view, n)), W.get((ref, view, n))
                    out.setdefault(view, {}).setdefault(f"{arm}_vs_{ref}", {})[n] = (
                        dict(status="incomplete") if a is None or b is None else speedup_paired(a, b))
    return out


def summarize_bench(X=None, out_root=OUT_ROOT, write=True):
    """Throughput (descriptive): per (arm, N) the median over the bench seeds of the steady-state ms / step and
    us / walker-step, with hosts and GPUs."""
    X = X or load_config()
    jobs = [j for js in plan_bench(X).values() for j in js if j["kind"] == "bench"]
    recs, missing = _records(jobs, out_root)
    arms = collections.defaultdict(dict)
    by = collections.defaultdict(list)
    for r in recs:
        by[(r["arm"], int(r["N"]))].append(r)
    for (a, N), rs in sorted(by.items()):
        arms[a][str(N)] = dict(n=len(rs), median_c_ss_ms_per_step=float(np.median([r["c_ss_ms_per_step"] for r in rs])),
                               median_us_per_walker_step=float(np.median([r["c_ss_us_per_walker_step"] for r in rs])),
                               hosts=sorted({r["host"] for r in rs}))
    out = dict(missing=missing, arms=arms, hardware=_hw(recs))
    if write:
        AC.jdump(out, os.path.join(out_root, "bench", "summary.json"))
    return out


# ================================================================================================ cost
def cost_estimate(X=None):
    """GPU-hours per block from the config's cost model (A100 ms / step per N, per-run process overhead, initial
    ensembles), the bound the config states; confirmation as a range over the possible allocations (every arm at
    N_fixed .. every arm at the most expensive other pilot N)."""
    X = X or load_config()
    M, S, P = X["cost_model"], X["science"], X["pilot"]
    ms = {int(k): float(v) for k, v in M["ms_per_step"].items()}
    ov, iov = float(M["run_overhead_s"]), float(M["init_overhead_s"])
    ini = {int(k): float(v) + iov for k, v in M["init_s"].items()}

    def run_s(N, n, cap, se):
        t = n * ms[N] / 1e3
        if cap > 0 and t > cap:
            t = cap + se * ms[N] / 1e3                       # the engine stops at the first save past the cap
        return t + ov
    nA = len(ARMS)
    bseeds = seed_block("bench", X)
    bench = sum(run_s(int(N), int(S["bench_steps"]), 0, 1) for N in S["bench_N"]) * nA * len(bseeds) \
        + sum(ini[int(N)] for N in S["bench_N"]) * len(bseeds)
    H = horizon_cfg(X)
    pil = {int(N): run_s(int(N), -(-H["B"] // int(N)), H["W_cap_s"], H["save_every"]) for N in P["N"]}
    ps = seed_block("pilot", X)
    pilot = sum(pil.values()) * nA * len(ps) + sum(ini[int(N)] for N in P["N"]) * len(ps)
    fixed = run_s(H["N_fixed"], H["n_fixed"], H["guard_s"], H["se_fixed"])
    cs = seed_block("confirm", X)
    others = [int(N) for N in P["N"] if int(N) != H["N_fixed"]]
    c_min = (nA * fixed + ini[H["N_fixed"]]) * len(cs)
    c_max = (nA * fixed + nA * max(pil[N] for N in others) + ini[H["N_fixed"]] + sum(ini[N] for N in others)) * len(cs)
    sm = float(M.get("smoke_gpu_h", 0.5))
    gh = {k: v / 3600.0 for k, v in dict(bench=bench, pilot=pilot, confirm_min=c_min, confirm_max=c_max).items()}
    gh["smoke"] = sm
    gh["total_max"] = gh["bench"] + gh["pilot"] + gh["confirm_max"] + sm
    gh["cap"] = float(M["cap_gpu_h"])
    gh["per_run_s"] = dict(pilot={str(k): v for k, v in pil.items()}, fixed=fixed)
    # 2 h gdev job: the runner starts a run only if (wall cap + 300 s) fit before walltime - 120 s
    dl = 7200.0 - 120.0
    gh["runner_reserve_s"] = dict(pilot=H["W_cap_s"] + 300.0, fixed=H["guard_s"] + 300.0, init=600.0, bench=340.0)
    gh["confirm_seed_s_max"] = nA * fixed + nA * max(pil[N] for N in others) + ini[H["N_fixed"]] + sum(ini[N] for N in others)
    gh["deadline_s"] = dl
    return gh


# ================================================================================================ smoke report
def smoke_report(X=None, out_root=OUT_ROOT, write=True):
    """Checks of the GPU smoke (tiny pilot -> decide -> confirmation -> W* through the real runner): every planned run
    complete and scored, hardware with GPU UUID in every record, the wall-cap stop (a capped run ends at the first save
    past W_cap: truncated, steps_done < n_steps, last save > W_cap >= the previous one), uncapped runs complete their
    steps, the confirmation follows the decision, W* defined."""
    X = X or load_config()
    H = horizon_cfg(X, True)
    checks, rows = [], []
    pj = [j for js in plan_pilot(X, True).values() for j in js if j["kind"] == "pilot"]
    pr, pm = _records(pj, out_root)
    checks.append(("pilot complete", not pm, f"{len(pr)}/{len(pj)}"))
    alloc = json.load(open(allocation_path(out_root))) if os.path.exists(allocation_path(out_root)) else None
    checks.append(("decision written", alloc is not None and "problem" not in alloc, ""))
    cr, cm = [], ["no plan"]
    if alloc is not None:
        cj = [j for js in plan_confirm(X, True, out_root).values() for j in js if j["kind"] == "confirm"]
        cr, cm = _records(cj, out_root)
        want = sorted((r, a, n) for r, a, n in confirm_arms(alloc, X, True))
        got = sorted((r["job"]["role"], r["arm"], int(r["N"])) for r in cr)
        checks.append(("confirmation follows the decision", want == got and not cm, f"{got}"))
    for r in pr + cr:
        z = load_arrays(r["job"], out_root)
        wall = z["wall_s_at_save"]
        cap = float(r["job"]["wall_cap_s"])
        capped = bool(r["truncated"])
        row = dict(key=r["key"], role=r["job"]["role"], N=int(r["N"]), steps=f"{r['steps_done']}/{r['n_steps']}",
                   truncated=capped, wall_cap_s=cap, last_save_wall_s=float(wall[-1]),
                   prev_save_wall_s=float(wall[-2]) if wall.size > 1 else None, n_saves=int(wall.size),
                   overshoot_s=(float(wall[-1]) - cap) if capped else None, c_ss_ms_per_step=r["c_ss_ms_per_step"],
                   events=r["total_events"], start_overhead_s=r["start_overhead_s"], init_wall_s=r["init_wall_s"],
                   gpu_uuid=r.get("hardware", {}).get("gpu_uuid"), host=r["host"],
                   foreign_busy_frac=r.get("covariates", {}).get("host", {}).get("foreign_busy_frac"),
                   gpu_apps=r.get("covariates", {}).get("gpu", {}).get("apps"),
                   own_pid_seen=r.get("covariates", {}).get("gpu", {}).get("own_pid_seen"),
                   scored=("endpoints" in r and not r.get("score_error")))
        if capped:
            row["cap_stop_ok"] = bool(r["steps_done"] < r["n_steps"] and wall[-1] > cap and wall.size > 1
                                      and wall[-2] <= cap)
        rows.append(row)
    checks.append(("every record scored", all(x["scored"] for x in rows), ""))
    checks.append(("GPU UUID in every record", all(str(x["gpu_uuid"] or "").startswith("GPU-") for x in rows), ""))
    cap_rows = [x for x in rows if x["role"] in ("pilot", "chosen") and x["N"] != H["N_fixed"]]
    checks.append(("capped runs stop at the first save past W_cap",
                   bool(cap_rows) and all(x["truncated"] and x.get("cap_stop_ok") for x in cap_rows),
                   f"{[(x['key'], x['steps'], round(x['overshoot_s'] or 0, 3)) for x in cap_rows]}"))
    full = [x for x in rows if x["N"] == H["N_fixed"]]
    checks.append(("N_fixed runs complete their steps", bool(full) and not any(x["truncated"] for x in full), ""))
    ws = None
    wp = os.path.join(out_root, "confirm", "w_star.json")
    if os.path.exists(wp):
        ws = json.load(open(wp))
    checks.append(("W* defined", bool(ws is not None and "problem" not in ws and AC.num(ws["W_star_s"]) > 0),
                   f"{ws and ws.get('W_star_s')}"))
    ok = all(c[1] for c in checks)
    out = dict(verdict="PASSED" if ok else "FAILED", checks=[dict(check=c, ok=bool(o), info=i) for c, o, i in checks],
               runs=rows, allocation=alloc and {a: v.get("chosen") for a, v in alloc["arms"].items()},
               W_star=ws and {k: ws.get(k) for k in ("W_star_s", "argmin_arm", "problem")})
    if write:
        AC.jdump(out, os.path.join(out_root, "smoke_report.json"))
    for c, o, i in checks:
        print(f"SMOKE_CHECK {'ok  ' if o else 'FAIL'} {c} {i}")
    print(f"SMOKE {out['verdict']}")
    return out


# ================================================================================================ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("what", choices=("bench", "pilot", "confirm"))
    p.add_argument("--smoke", action="store_true")
    p = sub.add_parser("decide")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--allow-incomplete", action="store_true")
    p = sub.add_parser("w-star")
    p.add_argument("--smoke", action="store_true")
    p = sub.add_parser("summarize-confirm")
    p.add_argument("--smoke", action="store_true")
    sub.add_parser("summarize-bench")
    p = sub.add_parser("rescore")
    p.add_argument("kind", choices=("pilot", "confirm"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("check-list")
    p.add_argument("path")
    sub.add_parser("cost")
    sub.add_parser("smoke-report")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        plan(a.what, a.smoke)
    elif a.cmd == "decide":
        decide(smoke=a.smoke, allow_incomplete=a.allow_incomplete)
    elif a.cmd == "w-star":
        out = w_star(smoke=a.smoke)
        return 1 if "problem" in out else 0
    elif a.cmd == "summarize-confirm":
        summarize_confirm(smoke=a.smoke)
    elif a.cmd == "summarize-bench":
        summarize_bench()
    elif a.cmd == "rescore":
        rescore(a.kind, write=not a.dry_run, force=a.force, smoke=a.smoke)
    elif a.cmd == "check-list":
        return check_list(a.path)
    elif a.cmd == "cost":
        print(json.dumps(cost_estimate(), indent=1))
    elif a.cmd == "smoke-report":
        return 0 if smoke_report()["verdict"] == "PASSED" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
