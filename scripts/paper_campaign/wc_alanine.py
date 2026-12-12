"""Paper campaign Experiment II, alanine phi on one A100: the common layer of the wall-clock runs (plan §6).

A new layer over the historical NSCC A100 study's machinery (scripts/nscc_a100_alanine/: its runner.py and child.py
load this module when ALA_COMMON=wc_alanine; hardware facts, physics, initial-ensemble builder, scorer and endpoint
helpers come from its ala_common.py unchanged).  The historical study's files, records and signatures are not
touched: this layer has its own VERSION, config (configs/paper_campaign/wallclock_alanine.json) and output root
(results/paper_campaign/wallclock/alanine).

Engine: src/alanine/core1d_ala.py with the campaign's Experiment I settings, xi = phi: benchmarks.json alanine.base_1d +
cv phi + the arm's knobs, so a wall-clock run is an Experiment I run with one seed per process:
    abf        ABF (5 ps ramp)                    abf_w10    ABF with the 10 ps ramp (strong ABF)
    fr         ABF-FR       (fr_uniform)         linear     ABF-Linear   (linear_uniform)
    laplacian  ABF-Diffusion (diffusion_uniform) smc        ABF-SMC-FR   (smc_uniform)
at the frozen knobs of results/paper_campaign/calibration/frozen.json (WC_ALA_FROZEN overrides the path, for smokes
only).  One seed per process: rng_seed = the seed, so the Langevin stream is the seed's and the selection stream is
rng_seed + 987654321 (r = 0); every arm of a seed loads one initial ensemble (N, seed), built once.

e_F: the campaign's equilibrium-weighted aligned L2 against the phi marginal of the 2-D MBAR reference
(ala_common.Scorer: the same reference file, axis, 8 kT mask, weights and formula as analyze_alanine_1d /
analyze_alanine_burnin._aligned_l2_batch, with which the Experiment II thresholds were frozen).  W_eps = the wall time
of the first save after which e_F <= eps at every later save (ala_common.endpoints).
"""
from __future__ import annotations

import hashlib
import json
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

VERSION = "paper_campaign_wc_alanine/1"
CONFIG = os.path.join(ROOT, "configs", "paper_campaign", "wallclock_alanine.json")
OUT_ROOT = os.environ.get("WC_ALA_OUT_ROOT") or os.path.join(ROOT, "results", "paper_campaign", "wallclock", "alanine")
FROZEN = os.environ.get("WC_ALA_FROZEN") or os.path.join(ROOT, "results", "paper_campaign", "calibration", "frozen.json")
ARMS = ("abf", "abf_w10", "fr", "linear", "laplacian", "smc")
KINDS = ("init", "bench", "fixed", "smoke")
ENGINE_SOURCES = AC.ENGINE_SOURCES + ("scripts/nscc_a100_alanine/ala_common.py", "scripts/paper_campaign/wc_alanine.py",
                                      "configs/paper_campaign/benchmarks.json")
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


def make_job(kind, arm, N, seed, cfg=None):
    S = spec(cfg)
    if kind not in KINDS or kind == "init":
        raise ALAError(f"kind {kind!r}")
    arm_knobs(arm)
    if kind == "bench":
        n, se, cap = int(S["bench_steps"]), int(S["bench_steps"]) // 10, 0.0
    else:
        n, se, cap = int(S["fixed_n_steps"]), int(S["fixed_save_every"]), float(S["fixed_wall_cap_s"])
    return dict(kind=kind, method=arm, N=int(N), seed=int(seed), n_steps=n, save_every=se, wall_cap_s=cap,
                config=f"{arm}_N{int(N)}")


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


def job_signature(job):
    d = dict(version=VERSION, job={k: job[k] for k in sorted(job)}, engine=arm_cfg_digest(job["method"]),
             sources={p: _sha(p) for p in ENGINE_SOURCES}, science=spec())
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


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


def thresholds():
    S = spec()
    t = json.load(open(os.path.join(ROOT, S["thresholds_file"])))["frozen"]
    return dict(zip(S["threshold_names"], [float(x) for x in t]))


def check_software(kind):
    import torch
    sw = load_config().get("software")
    if kind == "smoke" or not sw:
        return
    env, tv = os.environ.get("ALA_ENV", ""), torch.__version__
    if env != sw["env"] or tv != sw["torch"]:
        raise ALAError(f"software mismatch: env {env!r} torch {tv} vs {sw['env']!r} {sw['torch']}")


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


def run_child(job, out_root=OUT_ROOT, launch_epoch=None):
    """Run one job in this (fresh) process and write its record (ala_common.run_child with the campaign engine)."""
    launch_epoch = float(launch_epoch) if launch_epoch is not None else time.time()
    t_imp = time.time()
    import torch
    from alanine.basins import from_reference
    from alanine.core1d_ala import Ala1DSimConfig, BackboneCV1D, run_sampler_ala1d
    from alanine.dynamics import KB
    from alanine.graphed import GraphedCV, GraphedForces
    check_software(job["kind"])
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
    out = run_sampler_ala1d(engine_method(arm), tff, cv_run, sim, [seed], init, labels, "cuda", dtype=dtype,
                            dump_dir=os.path.join(out_root, "_failures"), force_fn=force_fn, verbose=False)
    wall = np.asarray(out["wall_s_at_save"], float)
    steps = np.asarray(out["steps"], np.int64)
    pmf = np.asarray(out["pmf"], float)[:, 0]
    scorer = AC.Scorer()
    e = scorer.e_F(pmf)
    so = float(out["timed_start_epoch"]) - launch_epoch
    half = len(steps) // 2
    c_ss = (wall[-1] - wall[half]) / max(int(steps[-1] - steps[half]), 1)
    rec = dict(status="complete", signature=sig, version=VERSION, job=job, key=job_key(job), arm=arm,
               engine_method=engine_method(arm), knobs=arm_knobs(arm), frozen_file=os.path.relpath(FROZEN, ROOT),
               frozen_sha256=(hashlib.sha256(open(FROZEN, "rb").read()).hexdigest()
                              if os.path.exists(FROZEN) else None),
               **facts, git_commit=AC.git_commit(), host=os.uname().nodename,
               pbs_jobid=os.environ.get("PBS_JOBID", ""), N=N, n_steps=int(job["n_steps"]),
               steps_done=int(out["steps_done"]), truncated=bool(out["truncated"]),
               T_N_ps=float(job["n_steps"]) * sim.dt, T_done_ps=float(out["steps_done"]) * sim.dt,
               save_step=steps, wall_s_at_save=wall, e_F=e, e_flat=scorer.e_flat,
               start_overhead_s=so, import_s=t_imp - launch_epoch, graph_capture_s=capture_s,
               init_wall_s=float(imeta["init_wall_s"]), wall_total_s=float(out["wall_seconds"]),
               ms_per_step=float(out["ms_per_step"]), c_ss_ms_per_step=1e3 * float(c_ss),
               c_ss_us_per_walker_step=1e6 * float(c_ss) / N, peak_cuda_gib=float(out["peak_cuda_gib"]),
               total_events=int(np.asarray(out["total_events"]).sum()), clip_fraction=float(out["clip_fraction"]),
               final_e_F=float(e[-1]), config_hash=out["config_hash"], param_hash=phash)
    if job["kind"] != "bench":
        rec["endpoints"] = AC.endpoints(wall, e, thresholds(), so, float(imeta["init_wall_s"]))
    arrays = {k: np.asarray(out[k])[:, 0] if np.asarray(out[k]).ndim >= 2 and k not in ("first_hit", "final_pmf")
              else np.asarray(out[k]) for k in KEEP if k in out}
    tmp = paths["npz"] + ".tmp.npz"
    np.savez_compressed(tmp, save_step=steps, wall_s_at_save=wall, e_F=e, grid=np.asarray(out["grid"]), **arrays)
    os.replace(tmp, paths["npz"])
    AC.jdump(rec, paths["json"])
    return rec


def summary_line(rec):
    ep = rec.get("endpoints", {})
    w = " ".join(f"W_{n}={ep[f'W_{n}']:.4g}" for n in spec()["threshold_names"]) if ep else ""
    return (f"DONE {rec['key']} steps {rec['steps_done']}/{rec['n_steps']}{' (capped)' if rec['truncated'] else ''} "
            f"wall {rec['wall_total_s']:.1f}s c_ss {rec['c_ss_ms_per_step']:.3f} ms/step "
            f"({rec['c_ss_us_per_walker_step']:.2f} us/walker-step) overhead {rec['start_overhead_s']:.1f}s "
            f"e_F {rec['final_e_F']:.3f} events {rec['total_events']} {w} "
            f"[{AC.hw_label(rec.get('hardware', {}), short=True)} on {rec.get('host', '?')}]")


# ================================================================================================ job lists
def _write(name, jobs, out_root=OUT_ROOT):
    d = os.path.join(out_root, "jobs")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name + ".jsonl")
    tmp = p + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    os.replace(tmp, p)
    print(f"{os.path.relpath(p, ROOT)}: {len(jobs)} jobs")
    return p


def with_init(jobs):
    seen, out = set(), []
    for j in jobs:
        k = (j["N"], j["seed"])
        if k not in seen:
            seen.add(k)
            out.append(dict(kind="init", N=j["N"], seed=j["seed"]))
        out.append(j)
    return out


def plan(what):
    """Job lists: 'fixed' (plan §6.3: N 2048, the six arms x 16 seeds, arm order permuted per seed by
    default_rng(order_seed + seed)), 'bench' (throughput windows, every arm x N), 'smoke' (fixed runs cut to 3 ps)."""
    X = load_config()
    S = spec(X)
    if what == "fixed":
        lo, hi = X["seeds"]["fixed"]
        jobs = []
        for seed in range(lo, hi + 1):
            order = np.random.default_rng(int(X["order_seed"]) + seed).permutation(len(ARMS))
            jobs += [make_job("fixed", ARMS[i], S["fixed_N"], seed, X) for i in order]
    elif what == "bench":
        lo, hi = X["seeds"]["bench"]
        jobs = [make_job("bench", a, N, s, X) for s in range(lo, hi + 1) for N in S["bench_N"] for a in ARMS]
    elif what == "smoke":
        lo, hi = X["seeds"]["smoke"]
        jobs = []
        for seed in (lo, hi):
            for a in ARMS:
                j = make_job("smoke", a, S["fixed_N"], seed, X)
                j.update(n_steps=3000, wall_cap_s=300.0)      # the runner reserves wall_cap_s + 300 s per run
                jobs.append(j)
    else:
        raise SystemExit(f"plan {what!r}")
    return _write(what, with_init(jobs))


if __name__ == "__main__":
    plan(sys.argv[1])
