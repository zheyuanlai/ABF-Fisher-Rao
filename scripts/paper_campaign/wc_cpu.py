#!/usr/bin/env python3
"""Paper campaign Experiment II on CPU (gateway, LTA 150 K): the wall-clock layer (docs/paper_campaign/EXPERIMENT_PLAN.md
section 6; config configs/paper_campaign/wallclock_cpu.json, frozen at the Phase 5 freeze).

A new layer over the walker-parallel CPU backends (src/parallel/{gateway,lta}_parallel.py run_arm_parallel, validated
in job 26477834) and the validated serial engines, modelled on scripts/paper_campaign/wc_alanine.py.  From the
historical Experiment B layer it imports LEAVES only (scripts/final_campaign/expB_common.py: save grid, run_parallel /
run_serial adapters with a hand-built spec, persistent_index, w_at, w_interp, ibar_wall, ibar_uniform, host_info,
save_run / load_run / write_json, ledger_append with an explicit path; expB_alloc.py: Registry with an explicit root,
sample_busy, used_cores, set_cpus, omp_env, launch_pinned, start_monitor with an explicit registry, hold_for_monitor,
finalize_telemetry, contention).  Never its system_spec, Scheduler, decide, gate or anything reading
configs/final_campaign/expB.json or configs/equal_budget_v2; every path is passed explicitly (nothing is written under
results/final_campaign, configs/final_campaign or $HOME).

Engine physics = Experiment I's engine_cfg (configs/paper_campaign/benchmarks.json) + the arm's frozen knobs
(results/paper_campaign/calibration/frozen.json; env WC_CPU_FROZEN overrides it for smokes); only N, n_steps, the save
grid, the threads and the noise mode vary per job.  e_F is Experiment I's scorer (metrics.scorer), applied by the
driver after the run.

Job kinds (plan <kind> --system gateway|lta [--smoke]):
  fixed    N_fixed (gateway 2048, LTA 1024), Experiment I horizon, parallel counter mode at 16 threads on a CCD pair,
           5 methods x 16 seeds, per-seed method order default_rng(20261213 + seed).permutation
  bench    short windows for every (method, N, t <= N) + the serial engine, 3 repeats in rotated order
           (summarize-bench -> us per walker-step and the fastest implementation per (method, N))
  pilot    8 seeds per (method, N) at the fastest implementation, a common wall budget W_pilot
           (decide-allocation -> each method's N by the config's allocation rule)
  confirm  each method's chosen arm + the fixed-replica arms, 32 fresh seeds
  law      counter mode (parallel, 1 thread) vs the production engine (serial run_arm), 64 vs 64 seeds at N_fixed,
           packed one process per core, untimed (law-summary: descriptive margin)
  equal    the equality check: replay-mode runs through this layer vs the existing pilot records (check-equal)
Execution: run --jobs FILE [--mode timed|packed]; timed = one run per CCD unit with the registry, the 1 Hz monitor
and the contention verdicts (net_contention: net foreign busy over the window, 'short' below 5 s; expB_alloc's
per-interval verdict kept as the covariate contention_expB); packed = one single-thread process per core, no telemetry.
Analysis: w-star (W* by rule from the fixed-replica runs, never an input), rescore-contention (offline verdicts from
the saved telemetry).  A run's signature covers only what changes the run (signature_inputs), never the config file.

    python scripts/paper_campaign/wc_cpu.py plan fixed --system gateway
    python scripts/paper_campaign/wc_cpu.py run --jobs results/paper_campaign/wallclock/cpu/jobs/gateway_fixed.jsonl
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import math
import os
import platform
import socket
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
VERSION = "paper_campaign_wc_cpu/1"
CONFIG = os.path.join(ROOT, "configs", "paper_campaign", "wallclock_cpu.json")
HOME = os.path.realpath(os.path.expanduser("~"))


def _under(path, root):
    p, r = os.path.realpath(path), os.path.realpath(root)
    return p == r or p.startswith(r + os.sep)


OUT_ROOT = os.path.abspath(os.environ.get("WC_CPU_OUT_ROOT")
                           or os.path.join(ROOT, "results", "paper_campaign", "wallclock", "cpu"))
CAL_FROZEN = os.path.join(ROOT, "results", "paper_campaign", "calibration", "frozen.json")
FROZEN = os.path.abspath(os.environ.get("WC_CPU_FROZEN") or CAL_FROZEN)
PILOT_ROOT = os.path.abspath(os.environ.get("WC_CPU_PILOT_ROOT")
                             or os.path.join(ROOT, "results", "paper_campaign", "pilot"))


def _default_cache():
    c = os.environ.get("WC_CPU_CACHE")
    if c and not _under(c, HOME):
        return os.path.abspath(c)
    x = os.environ.get("XDG_CACHE_HOME")
    if x and not _under(x, HOME):
        return os.path.join(os.path.abspath(x), "wc_cpu")
    return os.path.join(OUT_ROOT, "_cache")


CACHE_DIR = _default_cache()


def _safe_env(var, default):
    """Build / JIT caches never default to $HOME (gateway_parallel: ~/.cache/final_campaign_build; parallel_benchmark:
    ~/.cache/numba_mech): set before any engine import."""
    v = os.environ.get(var)
    if not v or _under(v, HOME):
        os.environ[var] = default


_safe_env("GW_PARALLEL_BUILD_DIR", os.path.join(CACHE_DIR, "gw_build"))
_safe_env("NUMBA_CACHE_DIR", os.path.join(CACHE_DIR, "numba"))

for _p in (os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts"), os.path.join(ROOT, "scripts", "equal_budget"),
           os.path.join(ROOT, "scripts", "mechanism"), os.path.join(ROOT, "scripts", "final_campaign"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import expB_common as C  # noqa: E402  (numpy only at import)
import expB_alloc as A  # noqa: E402  (numpy only at import)

SYSTEMS = ("gateway", "lta")
KIND_DIRS = ("fixed", "bench", "pilot", "confirm", "law", "equal")
TIMED_KINDS = ("fixed", "pilot", "confirm")          # kinds whose contended runs are repeated
LAYER_FILES = ("scripts/paper_campaign/wc_cpu.py", "configs/paper_campaign/wallclock_cpu.json",
               "configs/paper_campaign/benchmarks.json", "scripts/paper_campaign/cells.py",
               "scripts/final_campaign/expB_common.py", "scripts/final_campaign/expB_alloc.py")
SCORER_FILES = ("scripts/paper_campaign/metrics.py", "scripts/equal_budget/eqb_metrics.py",
                "scripts/analyze_gateway_replica_ladder.py")
ENGINE_FILES = {
    ("gateway", "parallel"): ("src/parallel/gateway_parallel.py", "src/parallel/gw_kernel.c", "src/parallel/philox.py",
                              "src/parallel/__init__.py", "src/gateway_ladder_numba.py"),
    ("lta", "parallel"): ("src/parallel/lta_parallel.py", "src/parallel/philox.py", "src/parallel/__init__.py",
                          "src/lta_ladder_numba.py"),
    ("gateway", "serial"): ("src/gateway_ladder_numba.py", "scripts/mechanism/parallel_benchmark.py"),
    ("lta", "serial"): ("src/lta_ladder_numba.py", "scripts/mechanism/parallel_benchmark.py"),
    ("gateway", "exp1"): ("src/gateway_ladder_numba.py", "scripts/paper_campaign/cells.py"),
    ("lta", "exp1"): ("src/lta_ladder_numba.py", "scripts/paper_campaign/cells.py"),
}
# The run signature (job_signature) covers only what changes a run: every job field except the analysis-only ones
# (N, n_steps, seed, replicate, impl, threads, noise, mode, timeout, grid, n_pre, ...), the save grid, the engine spec
# (Experiment I's engine_cfg + the frozen knobs, T_K, backend), the engine sources, the shared run-path modules and the
# source text of this module's run-path functions.  The config file, the thresholds, the allocation rule, the law
# rule, the contention verdicts, the endpoints and every summary are analysis: editing them never stales a run.
SIG_FILES = ("configs/paper_campaign/benchmarks.json", "scripts/paper_campaign/cells.py",
             "scripts/final_campaign/expB_common.py", "scripts/final_campaign/expB_alloc.py")
RUN_PATH = ("_safe_env", "frozen_knobs", "engine_cfg", "expb_spec", "exp1_grid", "union_grid", "job_grid",
            "_preimport", "run_child", "_run_exp1", "child_cmd", "Units", "run_timed", "run_packed")
SIG_EXCLUDE_JOB_KEYS = ("W_censor_s",)     # censoring of the endpoints: analysis
MIN_ASSESS_S = 8.0                         # contention: windows shorter than this are not assessed on their own
# keys of a run result that are timing, cost, provenance or labels (gateway_parallel.TIMING_KEYS, lta_parallel.COST_KEYS,
# expB_common.CONTRACT_EXTRA / WALL_PROVENANCE_KEYS, the score-statistics keys of score_stats=True): every OTHER key
# of this layer's result is science and must be bitwise the reference's in the equality check
NON_SCIENCE = frozenset((
    "wall_s_at_save", "wall_total_s", "warmup_s", "t_force_move_s", "t_abf_s", "t_sync_s", "t_fr_s", "t_save_s",
    "t_noise_s", "t_other_s", "threads", "meta", "meta_json", "noise_mode", "engine", "n_force_evals_at_save",
    "peak_rss_mb", "n_parallel_regions", "busy_per_thread_s", "wall_s", "n_checkpoints_written", "resumed_from",
    "sessions_json", "cfg", "cfg_json", "__json_keys__", "sel_score_stats_cum", "fr_score_nearclip_frac"))
NOT_SAVED = ("t0_epoch", "t0_epoch_source", "call_epoch", "return_epoch", "implementation", "meta")
num = C.num          # JSON records hold inf as "inf" and NaN as null (eqb_metrics.json_safe)


class WCError(RuntimeError):
    """A violated plan rule, config mismatch or refused overwrite."""


# ================================================================================================ config
def load_config(path=None):
    with open(path or CONFIG) as fh:
        return json.load(fh)


def methods(X=None):
    return tuple((X or load_config())["methods"])


def scfg(system, X=None):
    if system not in SYSTEMS:
        raise WCError(f"system must be one of {SYSTEMS}, not {system!r}")
    return (X or load_config())["systems"][system]


def benchmarks():
    import cells
    return cells.benchmarks()


def seed_block(system, name, X=None):
    lo, hi = scfg(system, X)["seeds"][name]
    return list(range(int(lo), int(hi) + 1))


def thresholds(system, X=None):
    t = scfg(system, X)["thresholds"]
    return {k: float(t[k]) for k in ("loose", "mid", "strict")}


def h_of(system):
    return float(benchmarks()[system]["engine_cfg"]["h"])


# ================================================================================================ knobs / engine cfg
def frozen_knobs(system, method, frozen_path=None):
    if method == "abf":
        return {}
    path = frozen_path or FROZEN
    if not os.path.exists(path):
        raise WCError(f"no frozen configuration at {path} (the freeze comes first; smokes pass WC_CPU_FROZEN)")
    with open(path) as fh:
        fz = json.load(fh)
    return dict(fz["benchmarks"][system]["arms"][method]["knobs"])


def exp1_knobs(system, method):
    """The knobs Experiment I's production builder uses for this arm (make_jobs.frozen_cells -> cells.build)."""
    import cells
    import make_jobs
    for m, mult, s in make_jobs.frozen_cells(system):
        if m == method:
            return cells.build(dict(bench=system, method=m, seed=0, mult=mult, sigma=s))[1]
    raise WCError(f"{system}: no production arm {method!r}")


def knob_check(system, frozen_path=None, X=None):
    """Problems (empty = OK): every arm's frozen knobs must equal Experiment I's exactly (bitwise floats)."""
    probs = []
    for m in methods(X):
        a, b = frozen_knobs(system, m, frozen_path), exp1_knobs(system, m)
        if sorted(a) != sorted(b) or any(np.float64(a[k]).tobytes() != np.float64(b[k]).tobytes() for k in a):
            probs.append(f"{system} {m}: frozen knobs {a} != Experiment I knobs {b}")
    return probs


def engine_cfg(system, method, frozen_path=None):
    """Experiment I's engine_cfg + the arm's frozen knobs (LTA: T_K goes in the spec, not here)."""
    cfg = dict(benchmarks()[system]["engine_cfg"])
    cfg.update(frozen_knobs(system, method, frozen_path))
    return cfg


def expb_spec(system, method, frozen_path=None, X=None):
    """The fields expB_common.run_parallel / run_serial read, built by hand (never expB_common.system_spec)."""
    S = scfg(system, X)
    B = benchmarks()[system]
    return dict(system=S["expB_system"], kind=("gateway" if system == "gateway" else "lta"),
                engine_cfg=engine_cfg(system, method, frozen_path),
                T_K=(float(B["T_K"]) if system == "lta" else None),
                validated_module=("gateway_ladder_numba" if system == "gateway" else "lta_ladder_numba"),
                engine_module=("gateway_parallel" if system == "gateway" else "lta_parallel"))


def cfg_digest(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


# ================================================================================================ save grids
def exp1_grid(system, n_steps):
    """Experiment I's save grid at n_steps (cells.run: gateway run_job's default prereg_save_grid(n_steps, h); LTA
    budget_save_grid(n_steps) + the primary-window start step 20000)."""
    n = int(n_steps)
    B = benchmarks()[system]
    if system == "gateway":
        import gateway_ladder_numba as gl
        return np.asarray(gl.prereg_save_grid(n, float(B["engine_cfg"]["h"])), dtype=np.int64)
    import lta_ladder_numba as L
    s = np.asarray(L.budget_save_grid(n)[0], dtype=np.int64)
    t0 = int(B["primary_window_steps"][0])
    if 0 < t0 <= n:
        s = np.unique(np.concatenate([s, np.array([t0], dtype=s.dtype)]))
    return s.astype(np.int64)


def union_grid(system, n_steps, n_pre=0):
    g = np.union1d(exp1_grid(system, n_steps), C.expb_save_grid(int(n_steps))[0])
    if 0 < int(n_pre) <= int(n_steps):
        g = np.union1d(g, np.array([int(n_pre)], dtype=np.int64))
    return np.asarray(g, dtype=np.int64)


def job_grid(job):
    if job.get("grid_steps") is not None:
        return np.asarray(job["grid_steps"], dtype=np.int64)
    if job["grid"] == "exp1":
        return exp1_grid(job["system"], job["n_steps"])
    return union_grid(job["system"], job["n_steps"], job.get("n_pre", 0))


# ================================================================================================ provenance
_SHA = {}


def sha_file(rel):
    p = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
    if p not in _SHA:
        _SHA[p] = C.sha256_file(p) if os.path.exists(p) else None
    return _SHA[p]


def sources_sha(system, impl):
    files = ENGINE_FILES[(system, impl)] + LAYER_FILES
    return {f: sha_file(f) for f in files}


def git_commit():
    """WC_CPU_COMMIT (passed at submission; compute nodes have no git), else read from .git (worktrees included)."""
    c = os.environ.get("WC_CPU_COMMIT")
    if c:
        return c
    try:
        g = os.path.join(ROOT, ".git")
        if os.path.isfile(g):
            gd = open(g).read().split("gitdir:", 1)[1].strip()
            gd = gd if os.path.isabs(gd) else os.path.normpath(os.path.join(ROOT, gd))
        else:
            gd = g
        head = open(os.path.join(gd, "HEAD")).read().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        common = gd
        cf = os.path.join(gd, "commondir")
        if os.path.exists(cf):
            cd = open(cf).read().strip()
            common = cd if os.path.isabs(cd) else os.path.normpath(os.path.join(gd, cd))
        for base in (gd, common):
            p = os.path.join(base, ref)
            if os.path.exists(p):
                return open(p).read().strip()
        for line in open(os.path.join(common, "packed-refs")):
            if line.strip().endswith(" " + ref):
                return line.split()[0]
    except (OSError, IndexError):
        pass
    return "unknown"


def cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _read(path):
    try:
        with open(path) as fh:
            return fh.read().strip()
    except OSError:
        return None


def topology(X=None):
    """CPU topology from sysfs vs the config's expectation (CCD i = cores 8i..8i+7, siblings c + 128, NPS4 pairs)."""
    al = (X or load_config())["allocation"]
    cs, nc, so = int(al["ccd_size"]), int(al["n_ccds"]), int(al["smt_offset"])
    online = A.parse_cpu_list(_read("/sys/devices/system/cpu/online") or "")
    l3, sib = {}, {}
    for c in online:
        base = f"/sys/devices/system/cpu/cpu{c}"
        for idx in sorted(glob.glob(base + "/cache/index*")):
            if _read(idx + "/level") == "3":
                l3[c] = tuple(A.parse_cpu_list(_read(idx + "/shared_cpu_list") or ""))
        sib[c] = tuple(A.parse_cpu_list(_read(base + "/topology/thread_siblings_list") or str(c)))
    nodes = {}
    for nd in sorted(glob.glob("/sys/devices/system/node/node*")):
        try:
            nodes[int(os.path.basename(nd)[4:])] = A.parse_cpu_list(_read(nd + "/cpulist") or "")
        except ValueError:
            continue
    groups = sorted(set(l3.values()))
    probs = []
    for i in range(nc):
        cores = list(range(cs * i, cs * i + cs))
        want = sorted(cores + [c + so for c in cores if c + so in online])
        if any(c not in online for c in cores):
            probs.append(f"CCD {i}: cores {cores[0]}-{cores[-1]} not all online")
            continue
        if tuple(want) not in groups:
            probs.append(f"CCD {i}: expected L3 group {A.cpu_list_str(want)} not found")
        for c in cores:
            if sib.get(c) and set(sib[c]) - {c, c + so}:
                probs.append(f"core {c}: siblings {sib[c]} not in {{{c}, {c + so}}}")
                break
    return dict(cpu_model=cpu_model(), n_online=len(online), online=A.cpu_list_str(online),
                l3_groups=[A.cpu_list_str(g) for g in groups], numa_nodes={k: A.cpu_list_str(v) for k, v in nodes.items()},
                smt=any(len(v) > 1 for v in sib.values()), host=socket.gethostname(), matches_expected=not probs,
                problems=probs)


def hardware_facts(host=None):
    h = host or C.host_info()
    return dict(cpu_model=cpu_model(), n_cpus_online=os.cpu_count(), hostname=socket.gethostname(),
                pinned_cpus=A.cpu_list_str(h.get("cpus", [])), n_pinned=len(h.get("cpus", [])),
                pbs_jobid=os.environ.get("PBS_JOBID", ""), platform=h.get("platform"), python=h.get("python"),
                numpy=h.get("numpy"))


# ================================================================================================ jobs
def config_name(method, N, impl, threads, noise="counter"):
    if impl == "serial":
        tail = "ser"
    elif impl == "exp1":
        tail = "exp1"
    else:
        tail = f"t{int(threads)}" + ("_replay" if noise == "replay" else "")
    return f"{method}_N{int(N)}_{tail}"


def make_job(kind, system, method, N, seed, n_steps, impl="parallel", threads=16, noise="counter", stage="main",
             mode="timed", timeout_s=1800.0, grid="union", n_pre=0, **extra):
    if impl not in ("parallel", "serial", "exp1"):
        raise WCError(f"impl {impl!r}")
    if impl == "serial":
        threads, noise = 1, "replay"
    j = dict(kind=kind, system=system, method=method, N=int(N), seed=int(seed), n_steps=int(n_steps), impl=impl,
             threads=int(threads), noise=noise, stage=stage, mode=mode, timeout_s=float(timeout_s), grid=grid,
             n_pre=int(n_pre), replicate=0)
    j.update(extra)
    j["config"] = config_name(method, N, impl, threads, noise)
    return j


def job_key(job):
    return f"{job['stage']}|{job['system']}|{job['kind']}|{job['config']}|s{job['seed']}|r{job.get('replicate', 0)}"


def job_paths(job, out_root=None):
    out_root = out_root or OUT_ROOT
    rep = int(job.get("replicate", 0))
    base = os.path.join(out_root, job["system"], job["kind"], job["config"],
                        f"s{job['seed']}" + (f".rep{rep}" if rep else ""))
    return dict(base=base, json=base + ".json", npz=base + ".npz", ef=base + ".ef.npz", log=base + ".log",
                tel_jsonl=base + ".telemetry.jsonl", tel_npz=base + ".telemetry.npz")


def run_path_sha():
    """sha256 of the source text of this module's run-path functions (RUN_PATH); analysis code is not hashed."""
    if "run_path" not in _SHA:
        import inspect
        g = globals()
        _SHA["run_path"] = hashlib.sha256("\n".join(inspect.getsource(g[n]) for n in RUN_PATH).encode()).hexdigest()
    return _SHA["run_path"]


def signature_inputs(job, frozen_path=None):
    """Everything that changes a run, and nothing else (see SIG_FILES): no config file, no thresholds, no W*."""
    system = job["system"]
    return dict(version=VERSION,
                job={k: job[k] for k in sorted(job) if k not in SIG_EXCLUDE_JOB_KEYS},
                grid_sha=C.sha256_array(job_grid(job)),
                spec=cfg_digest(expb_spec(system, job["method"], frozen_path)),
                knobs=frozen_knobs(system, job["method"], frozen_path),
                engine_sources={f: sha_file(f) for f in ENGINE_FILES[(system, job["impl"])]},
                shared_sources={f: sha_file(f) for f in SIG_FILES},
                run_path_sha256=run_path_sha())


def job_signature(job, frozen_path=None, X=None):
    """X is accepted for call compatibility and ignored: the config's analysis values never enter the signature."""
    d = signature_inputs(job, frozen_path)
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:20]


def record_status(job, out_root=None, frozen_path=None):
    p = job_paths(job, out_root)
    if not os.path.exists(p["json"]):
        return "missing"
    try:
        r = C.read_json(p["json"])
    except (OSError, ValueError):
        return "missing"
    st = r.get("status", "missing")
    if st in ("complete", "ran") and r.get("signature") != job_signature(job, frozen_path):
        return "stale"
    return st


def rotated_order(items, repeats):
    """[(repeat, item)]: repeat r runs the list rotated left by floor(r L / repeats) (expB_bench's rule)."""
    L = len(items)
    out = []
    for r in range(int(repeats)):
        s = (r * L) // int(repeats)
        out.extend((r, it) for it in items[s:] + items[:s])
    return out


def seed_order(seed, n, X=None):
    return [int(i) for i in np.random.default_rng(int((X or load_config())["order_seed"]) + int(seed)).permutation(n)]


# ---------------------------------------------------------------------------------------------- plans
def plan_fixed(system, X=None, smoke=False):
    X = X or load_config()
    S = scfg(system, X)
    M = methods(X)
    seeds = seed_block(system, "smoke", X)[:2] if smoke else seed_block(system, "fixed", X)
    n = int(X["smoke"]["fixed_n_steps"][system]) if smoke else int(S["n_steps_fixed"])
    jobs = []
    for seed in seeds:
        for i in seed_order(seed, len(M), X):
            jobs.append(make_job("fixed", system, M[i], S["N_fixed"], seed, n, "parallel", S["threads_fixed"],
                                 "counter", stage="smoke" if smoke else "main",
                                 timeout_s=X["timeouts"]["fixed_s"]))
    return jobs


def bench_items(system, X=None, smoke=False):
    X = X or load_config()
    b = scfg(system, X)["bench"]
    Ns = X["smoke"]["bench_N"] if smoke else b["N"]
    ts = X["smoke"]["bench_threads"] if smoke else b["threads"]
    items = []
    for m in methods(X):
        for N in Ns:
            if b.get("serial", True):
                items.append((m, int(N), "serial", 1))
            for t in ts:
                if int(t) <= int(N):
                    items.append((m, int(N), "parallel", int(t)))
    return items


def bench_n_steps(system, N, X=None, smoke=False):
    X = X or load_config()
    b = scfg(system, X)["bench"]
    ws = int(X["smoke"]["bench_walker_steps"][system]) if smoke else int(b["walker_steps"])
    return int(b["n_pre"]) + int(math.ceil(ws / int(N)))


def plan_bench(system, X=None, smoke=False):
    X = X or load_config()
    b = scfg(system, X)["bench"]
    seeds = seed_block(system, "smoke", X)[2:3] if smoke else seed_block(system, "bench", X)
    reps = 1 if smoke else int(b["repeats"])
    if len(seeds) < reps:
        raise WCError(f"{system}: {reps} bench repeats need {reps} bench seeds")
    jobs = []
    for r, (m, N, impl, t) in rotated_order(bench_items(system, X, smoke), reps):
        jobs.append(make_job("bench", system, m, N, seeds[r], bench_n_steps(system, N, X, smoke), impl, t, "counter",
                             stage="smoke" if smoke else "main", timeout_s=X["timeouts"]["bench_s"], grid="union",
                             n_pre=int(b["n_pre"]), repeat=int(r)))
    return jobs


def pilot_W(system, X=None, smoke=False):
    X = X or load_config()
    return float(X["smoke"]["pilot_W_s"]) if smoke else float(scfg(system, X)["pilot"]["W_cap_s"])


def pilot_n_steps(system, N, c_s, X=None, smoke=False):
    """Horizon of a pilot / confirmation run of (method, N) at its fastest implementation: the force-evaluation
    budget B / N, capped so the run ends near the common wall cap W_cap (n = ceil(f W_cap / (N c*)), c* the bench's
    median wall per walker-step); never below min_n_steps."""
    X = X or load_config()
    S = scfg(system, X)
    p = S["pilot"]
    W = pilot_W(system, X, smoke)
    if not (c_s > 0 and math.isfinite(c_s)):
        raise WCError(f"{system} N {N}: no finite bench throughput")
    n = int(math.ceil(float(p["horizon_factor"]) * W / (int(N) * float(c_s))))
    if p.get("cap_at_B", True) and not smoke:
        n = min(n, int(math.ceil(float(S["B_walker_steps"]) / int(N))))
    return max(int(p["min_n_steps"]), n)


def plan_pilot(system, X=None, smoke=False, out_root=None):
    X = X or load_config()
    summ = C.read_json(os.path.join(out_root or OUT_ROOT, system, "bench", "summary.json"))
    Ns = X["smoke"]["pilot_N"] if smoke else scfg(system, X)["bench"]["N"]
    seeds = seed_block(system, "smoke", X)[2:3] if smoke else seed_block(system, "pilot", X)
    W = pilot_W(system, X, smoke)
    cands = []
    for m in methods(X):
        for N in Ns:
            f = summ["fastest"][m].get(str(int(N)))
            if f is None:
                raise WCError(f"{system}: bench summary has no fastest implementation for {m} N {N}")
            cands.append((m, int(N), f["impl"], int(f["threads"]), float(f["s_per_walker_step"])))
    jobs = []
    for seed in seeds:
        for i in seed_order(seed, len(cands), X):
            m, N, impl, t, c = cands[i]
            n = pilot_n_steps(system, N, c, X, smoke)
            jobs.append(make_job("pilot", system, m, N, seed, n, impl, t, "counter", stage="smoke" if smoke else "main",
                                 timeout_s=2.0 * W + float(X["timeouts"]["pilot_extra_s"]), W_censor_s=W,
                                 bench_s_per_walker_step=c))
    return jobs


def plan_confirm(system, X=None, smoke=False, out_root=None):
    X = X or load_config()
    S = scfg(system, X)
    alloc = C.read_json(os.path.join(out_root or OUT_ROOT, system, "pilot", "allocation.json"))
    seeds = seed_block(system, "smoke", X)[3:4] if smoke else seed_block(system, "confirm", X)
    nf = int(X["smoke"]["fixed_n_steps"][system]) if smoke else int(S["n_steps_fixed"])
    W = pilot_W(system, X, smoke)
    arms, seen = [], set()
    for m in methods(X):
        a = alloc["methods"][m]["chosen"]
        for arm in ((m, int(a["N"]), a["impl"], int(a["threads"]), int(a["n_steps"]), "chosen"),
                    (m, int(S["N_fixed"]), "parallel", int(S["threads_fixed"]), nf, "fixed")):
            key = arm[:5]
            if key not in seen:
                seen.add(key)
                arms.append(arm)
    jobs = []
    for seed in seeds:
        for i in seed_order(seed, len(arms), X):
            m, N, impl, t, n, role = arms[i]
            j = make_job("confirm", system, m, N, seed, n, impl, t, "counter",
                         stage="smoke" if smoke else "main", role=role,
                         timeout_s=max(2.0 * W + float(X["timeouts"]["pilot_extra_s"]),
                                       float(X["timeouts"]["fixed_s"])),
                         W_censor_s=(W if role == "chosen" else None))
            j["config"] += f"_{role}"
            jobs.append(j)
    return jobs


def plan_law(system, X=None, smoke=False):
    X = X or load_config()
    S = scfg(system, X)
    L = X["law"]
    n = int(X["smoke"]["law_n_steps"][system]) if smoke else int(S["n_steps_fixed"])
    k = int(X["smoke"]["law_seeds"])
    sc = seed_block(system, "smoke", X)[:k] if smoke else seed_block(system, "law_counter", X)
    sp = seed_block(system, "smoke", X)[k:2 * k] if smoke else seed_block(system, "law_production", X)
    st = "smoke" if smoke else "main"
    jobs = []
    for m in L["methods"]:
        jobs += [make_job("law", system, m, S["N_fixed"], s, n, "parallel", 1, "counter", stage=st, mode="packed",
                          timeout_s=X["timeouts"]["law_s"], half="counter") for s in sc]
        jobs += [make_job("law", system, m, S["N_fixed"], s, n, "serial", 1, "replay", stage=st, mode="packed",
                          timeout_s=X["timeouts"]["law_s"], half="production") for s in sp]
    return jobs


def pilot_cell(system, method):
    """The pilot cell of the frozen rung (calibrate.job's naming) and its decision entry."""
    import calibrate
    d = C.read_json(os.path.join(ROOT, "results", "paper_campaign", "calibration", system, "decision.json"))
    if method == "abf":
        return "abf", None
    f = d["methods"][method]["frozen"]
    out = calibrate.job(system, method, 0, f["mult"], f["sigma"], "x")["out"]
    return os.path.basename(os.path.dirname(out)), f


def plan_equal(system, X=None, frozen_path=None):
    """Equality check (a): one replay-mode run per method at the frozen rung, the pilot record's seed, horizon and
    save grid (read from the record itself); SMC-FR (no pilot cell): a fresh Experiment I run (cells.run, packed)
    at the frozen SMC knobs and a shorter horizon is the reference.  Returns (replay jobs, reference jobs)."""
    X = X or load_config()
    S = scfg(system, X)
    seed = int(S["equal_check"]["seed"])
    rep, ref = [], []
    for m in methods(X):
        if m == "smc":
            n = int(S["smc_ref_n_steps"])
            grid = exp1_grid(system, n)
            ref.append(make_job("equal", system, m, S["N_fixed"], seed, n, "exp1", 1, "replay", stage="check",
                                mode="packed", timeout_s=X["timeouts"]["equal_s"], grid="exp1"))
            src = "fresh Experiment I run (cells.run)"
        else:
            cell, _ = pilot_cell(system, m)
            pn = os.path.join(PILOT_ROOT, system, cell, f"s{seed}.npz")
            if not os.path.exists(pn):
                raise WCError(f"pilot record {pn} missing (set WC_CPU_PILOT_ROOT to the tree that holds the npz)")
            with np.load(pn, allow_pickle=False) as z:
                grid = np.asarray(z["save_step"], dtype=np.int64)
            prec = C.read_json(pn[:-4] + ".json")
            n = int(prec["n_steps"])
            if int(prec["N"]) != int(S["N_fixed"]) or int(grid[-1]) != n or int(prec["job"]["seed"]) != seed:
                raise WCError(f"{pn}: N {prec['N']} / last save {grid[-1]} / seed {prec['job']['seed']} do not match "
                              f"N_fixed {S['N_fixed']} / n_steps {n} / seed {seed}")
            fz = frozen_knobs(system, m, frozen_path)
            if sorted(prec["knobs"]) != sorted(fz) or any(np.float64(prec["knobs"][k]).tobytes()
                                                          != np.float64(fz[k]).tobytes() for k in fz):
                raise WCError(f"{pn}: pilot knobs {prec['knobs']} != frozen knobs {fz}")
            src = os.path.relpath(pn, PILOT_ROOT)
        same = np.array_equal(grid, exp1_grid(system, n))
        rep.append(make_job("equal", system, m, S["N_fixed"], seed, n, "parallel", 8, "replay", stage="check",
                            timeout_s=X["timeouts"]["equal_s"], grid="exp1",
                            grid_steps=None if same else [int(x) for x in grid], reference=src))
    return rep, ref


def write_jobs(name, jobs, out_root=None):
    d = os.path.join(out_root or OUT_ROOT, "jobs")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name + ".jsonl")
    tmp = p + f".tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        for j in jobs:
            fh.write(json.dumps(j) + "\n")
    os.replace(tmp, p)
    print(f"{p}: {len(jobs)} jobs", flush=True)
    return p


def read_jobs(paths):
    jobs = []
    for p in paths:
        with open(p) as fh:
            jobs += [json.loads(line) for line in fh if line.strip()]
    return jobs


# ================================================================================================ the run (child)
def _preimport(job):
    if job["impl"] == "parallel":
        mod = C.parallel_engine(scfg(job["system"])["expB_system"])
        if callable(getattr(mod, "load_kernel", None)):     # gateway: build / load the C kernel
            mod.load_kernel()
        return mod
    if job["impl"] == "serial":
        import parallel_benchmark  # noqa: F401  (forces 1 thread; sets NUMBA_CACHE_DIR only if unset)
    import importlib
    return importlib.import_module("gateway_ladder_numba" if job["system"] == "gateway" else "lta_ladder_numba")


def timer_split(system, res, meta):
    """dynamics / ABF update / KDE + score / selection / saves (+ sync, other) in seconds (NaN for the serial
    engine, which has no clock inside its kernel)."""
    f = lambda k: float(res.get(k, math.nan))  # noqa: E731
    wall = f("wall_total_s")
    if system == "gateway":
        kde = float((meta.get("timers_extra") or {}).get("t_sel_density_score_s", math.nan))
    else:
        kde = float((meta.get("selection_timers") or {}).get("t_sel_score_s", math.nan))
    out = dict(dynamics_s=f("t_force_move_s"), abf_update_s=f("t_abf_s"), kde_score_s=kde,
               selection_s=f("t_fr_s") - kde if math.isfinite(kde) else f("t_fr_s"), saves_s=f("t_save_s"),
               sync_s=f("t_sync_s"), replay_noise_s=f("t_noise_s") if "t_noise_s" in res else math.nan)
    parts = [v for k, v in out.items() if k != "replay_noise_s" and math.isfinite(v)]
    if "t_noise_s" in res and math.isfinite(out["replay_noise_s"]):
        parts.append(out["replay_noise_s"])
    out["other_s"] = wall - sum(parts) if len(parts) >= 5 else math.nan
    out["definition"] = ("dynamics = force/bin + move (in-kernel, team mean); abf_update = deposit + bias read; "
                         "kde_score = KDE + score (+ score statistics; 0 for SMC-FR); selection = the rest of the "
                         "selection opportunity (resampling, copies, uniform draws); saves; sync = barrier / launch "
                         "waits; other = wall - the parts")
    return out


def selection_counters(system, res, N):
    if system == "gateway":
        deaths = float(np.asarray(res["fr_deaths_cum"])[-1])
        opps = int(np.asarray(res["fr_opp_cum"])[-1])
        return dict(replacements=deaths, opportunities=opps,
                    opportunities_with_death=int(np.asarray(res["fr_opp_death_cum"])[-1]), R=deaths / N)
    rep = float(np.asarray(res["total_replacement_events"]))
    return dict(replacements=rep, opportunities=int(np.asarray(res["cum_opps"])[-1]),
                opportunities_with_event=int(np.asarray(res["cum_opps_with_event"])[-1]), R=rep / N)


def throughput(job, step, wall, N):
    """Whole-run and post-burn-in / second-half wall per walker-step (seconds)."""
    step = np.asarray(step, dtype=np.int64)
    wall = np.asarray(wall, dtype=float)
    n = int(step[-1])
    out = dict(s_per_walker_step_whole=float(wall[-1]) / (N * n))
    lo = max(int(job.get("n_pre", 0)), n // 2) if job["kind"] != "bench" else int(job.get("n_pre", 0))
    i = int(np.searchsorted(step, lo))
    if lo == 0:
        w0, k0 = 0.0, 0
    else:
        i = min(i, step.size - 1)
        w0, k0 = float(wall[i]), int(step[i])
    out["s_per_walker_step"] = (float(wall[-1]) - w0) / (N * max(n - k0, 1))
    out["measured_from_step"] = k0
    out["us_per_walker_step"] = 1e6 * out["s_per_walker_step"]
    return out


def run_child(job, out_root=None, telemetry=None, hold=False, frozen_path=None):
    """Execute one job in this (pinned) process; write its record (status 'ran'; the driver finalises)."""
    out_root = out_root or OUT_ROOT
    host = C.host_info()                      # affinity before libgomp binds the main thread
    proc_start = time.time() - A.process_age_s()
    X = load_config()
    paths = job_paths(job, out_root)
    os.makedirs(os.path.dirname(paths["base"]), exist_ok=True)
    sig = job_signature(job, frozen_path, X)
    system, method, N = job["system"], job["method"], int(job["N"])
    if job["impl"] == "exp1":
        return _run_exp1(job, paths, sig, host, frozen_path)
    spec = expb_spec(system, method, frozen_path, X)
    saves = job_grid(job)
    t_imp = time.time()
    mod = _preimport(job)
    import_s = time.time() - t_imp
    eng_file = os.path.realpath(getattr(mod, "__file__", ""))
    if not _under(eng_file, ROOT):
        raise WCError(f"engine module {eng_file} is not under this layer's tree {ROOT}")
    holds = {}
    if hold and telemetry:
        holds["start"] = A.hold_for_monitor(telemetry, after=time.time(), boundary="start")
    if job["impl"] == "serial":
        res = C.run_serial(spec, method, N, int(job["seed"]), int(job["n_steps"]), saves)
    else:
        res = C.run_parallel(spec, method, N, int(job["seed"]), int(job["n_steps"]), saves, int(job["threads"]),
                             job["noise"])
    meta = C.parse_meta(res.get("meta"))
    wall = np.asarray(res["wall_s_at_save"], dtype=float)
    step = np.asarray(res["save_step"], dtype=np.int64)
    kind = "gateway" if system == "gateway" else "lta"
    science = {k: C.sha256_array(res[k]) for k in C.SCORE_KEYS[kind] + ("save_step",)}
    t0 = float(res["t0_epoch"])
    rec = dict(
        status="ran", version=VERSION, signature=sig, key=job_key(job), job=job, system=system, method=method, N=N,
        seed=int(job["seed"]), n_steps=int(job["n_steps"]), impl=job["impl"], threads=int(job["threads"]),
        noise=job["noise"], knobs=frozen_knobs(system, method, frozen_path),
        engine_cfg=spec["engine_cfg"], engine_cfg_sha256=cfg_digest(spec["engine_cfg"]),
        frozen_file=(None if method == "abf" else (frozen_path or FROZEN)),
        frozen_sha256=(None if method == "abf" else C.sha256_file(frozen_path or FROZEN)),
        wc_config_sha256=sha_file(CONFIG), benchmarks_sha256=sha_file("configs/paper_campaign/benchmarks.json"),
        git_commit=git_commit(), sources_sha256=sources_sha(system, job["impl"]), engine_file=eng_file,
        hardware=hardware_facts(host), host=host, pid=os.getpid(),
        process_start_epoch=proc_start, import_s=import_s, t0_epoch=t0, t0_epoch_source=res.get("t0_epoch_source"),
        start_overhead_s=t0 - proc_start, warmup_s=float(res.get("warmup_s", math.nan)),
        wall_total_s=float(res["wall_total_s"]), n_saves=int(step.size),
        timers={k: float(res.get(k, math.nan)) for k in C.TIMER_KEYS}, timer_split=timer_split(system, res, meta),
        peak_rss_mb=float(res.get("peak_rss_mb", math.nan)), n_force_evals=int(np.asarray(res["n_force_evals"])),
        counters=selection_counters(system, res, N), science_sha256=science,
        throughput=throughput(job, step, wall, N), engine=str(res.get("engine")), engine_threads=int(res["threads"]),
        engine_meta=meta, omp_team_cpus=((meta.get("omp") or {}).get("binding") or {}).get("team_cpus"),
        libgomp_loaded_before_import=(meta.get("omp") or {}).get("libgomp_loaded_before_import"),
        finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if int(job.get("replicate", 0)) > 0:
        first = job_paths(dict(job, replicate=0), out_root)
        try:
            rec["science_identical_to_first"] = C.read_json(first["json"]).get("science_sha256") == science
        except (OSError, ValueError):
            rec["science_identical_to_first"] = None
    rec["process_age_s"] = A.process_age_s()
    if job["kind"] == "bench":
        C.write_json(paths["json"], rec)
    else:
        keep = {k: v for k, v in res.items() if k not in NOT_SAVED}
        rec = C.save_run(paths["npz"], keep, rec)
    if hold and telemetry:
        holds["end"] = A.hold_for_monitor(telemetry, after=time.time())
    if holds:
        rec["holds"] = holds
        C.write_json(paths["json"], rec)
    return rec


def _run_exp1(job, paths, sig, host, frozen_path):
    """The SMC-FR equality reference: Experiment I's own code path (cells.run, diagnostics on) at the frozen knobs."""
    import cells
    fz = frozen_knobs(job["system"], job["method"], frozen_path)
    knobs_exp1 = exp1_knobs(job["system"], job["method"])
    if fz != knobs_exp1:
        raise WCError(f"frozen knobs {fz} != Experiment I knobs {knobs_exp1}")
    import make_jobs
    mult, sigma = next((mu, s) for m, mu, s in make_jobs.frozen_cells(job["system"]) if m == job["method"])
    cj = dict(bench=job["system"], method=job["method"], seed=int(job["seed"]), mult=mult, sigma=sigma,
              stage="wc_equal_ref", out=os.path.relpath(paths["npz"], ROOT), N=int(job["N"]))
    if job["system"] == "gateway":
        cj["T"] = int(job["n_steps"]) * h_of("gateway")
    else:
        cj["cfg_overrides"] = dict(n_steps=int(job["n_steps"]))
    t = time.time()
    crec = cells.run(cj)
    rec = dict(status="ran", version=VERSION, signature=sig, key=job_key(job), job=job, system=job["system"],
               method=job["method"], N=int(job["N"]), seed=int(job["seed"]), n_steps=int(job["n_steps"]), impl="exp1",
               cells_job=cj, cells_record=crec, wall_s=time.time() - t, hardware=hardware_facts(host),
               git_commit=git_commit(), sources_sha256=sources_sha(job["system"], "exp1"), knobs=fz,
               finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    C.write_json(paths["json"], rec)
    return rec


# ================================================================================================ scoring / endpoints
class Scorer:
    """Experiment I's scorer (metrics.scorer: the same object metrics.errors uses) on a run's accumulators."""

    def __init__(self, system):
        import metrics
        self.system = system
        self.s = metrics.scorer(system)
        self.T_K = float(benchmarks()[system]["T_K"]) if system == "lta" else None
        z = np.zeros((1, 180))
        self.e_flat = float(self.errors(dict(M_all=z, C_all=z, M_prod=z, C_prod=z))["e_F"][0])

    def errors(self, arrays):
        keys = ("M_all", "C_all") if self.system == "gateway" else ("M_all", "C_all", "M_prod", "C_prod")
        view = {k: arrays[k] for k in keys}
        if self.system == "lta":
            view["meta"] = {"T_K": self.T_K}
        e = self.s.errors(view)
        return dict(e_F=np.asarray(e["e_F"], float), e_Fp=np.asarray(e["e_Fp"], float))


_SCORERS = {}


def scorer(system):
    if system not in _SCORERS:
        _SCORERS[system] = Scorer(system)
    return _SCORERS[system]


def endpoints(e, wall, step, N, thr, e_flat, W_star=None, nfe_at=None, W_censor=None, exp1=None):
    """Per-run endpoints (pure; expB_common leaves): W, W_interp, force evaluations to accuracy per threshold
    (censored -> inf; W > W_censor is censored too), Ibar_F^wall(W*), final e_F.  exp1 = (exp1_steps, save_t, t0, T)
    adds Experiment I's Ibar_F (metrics.integrated over the run's own save times) on the Experiment I subset of the
    grid."""
    e = np.asarray(e, dtype=float)
    wall = np.asarray(wall, dtype=float)
    step = np.asarray(step, dtype=np.int64)
    out = dict(final_e_F=float(e[-1]), completion_wall_s=float(wall[-1]), e_flat=float(e_flat), n_saves=int(e.size),
               W_censor_s=W_censor)
    for name, eps in thr.items():
        i = C.persistent_index(e, eps)
        W = C.w_at(wall, i)
        Wi = C.w_interp(e, wall, eps, e_flat)
        cens = i < 0 or (W_censor is not None and W > float(W_censor))
        out[f"W_{name}"] = math.inf if cens else W
        out[f"W_{name}_interp"] = math.inf if cens else Wi
        out[f"W_{name}_uncensored_by_cap"] = W
        out[f"censored_{name}"] = bool(cens)
        out[f"idx_{name}"] = int(i)
        out[f"step_{name}"] = int(step[i]) if i >= 0 else -1
        out[f"force_evals_{name}"] = math.inf if cens else float(N) * float(step[i])
        if nfe_at is not None:
            out[f"engine_force_evals_{name}"] = math.inf if cens else float(np.asarray(nfe_at)[i])
    if W_star is not None:
        out["W_star_s"] = float(W_star)
        out["Ibar_F_wall"] = C.ibar_wall(e, wall, float(W_star), e_flat)
        out["W_star_covered"] = bool(wall[-1] >= float(W_star))
    try:
        out["Ibar_F_u"] = C.ibar_uniform(e, step, int(step[-1]))
    except Exception:  # noqa: BLE001  (a grid without the 200 uniform saves)
        out["Ibar_F_u"] = math.nan
    if exp1 is not None:
        import metrics
        ex, tt, t0, T = exp1
        m = np.isin(step, np.asarray(ex, dtype=np.int64))
        out["Ibar_F_exp1"] = metrics.integrated(np.asarray(tt, dtype=float)[m], e[m], float(t0), float(T))
        out["n_exp1_saves"] = int(m.sum())
    return out


def exp1_window(system):
    import metrics
    return metrics.window(system)


def score_run(job, out_root=None, X=None):
    """e_F per save (written to <base>.ef.npz) and the endpoints of one ran job (driver side, after the run)."""
    X = X or load_config()
    paths = job_paths(job, out_root)
    res = C.load_run(paths["npz"])
    sc = scorer(job["system"])
    e = sc.errors(res)
    step = np.asarray(res["save_step"], dtype=np.int64)
    wall = np.asarray(res["wall_s_at_save"], dtype=float)
    S = scfg(job["system"], X)
    exp1 = None
    if job["kind"] in ("fixed", "law", "confirm", "equal") and int(job["N"]) == int(S["N_fixed"]):
        t0, T = exp1_window(job["system"])
        tt = np.asarray(res["save_t"], dtype=float)
        if tt[-1] >= T - 1e-9:
            exp1 = (exp1_grid(job["system"], int(job["n_steps"])), tt, t0, T)
    # Ibar_F^wall(W*) is not computed here: W* is an analysis output (w_star, from the fixed runs)
    ep = endpoints(e["e_F"], wall, step, int(job["N"]), thresholds(job["system"], X), sc.e_flat, None,
                   res.get("n_force_evals_at_save"), job.get("W_censor_s"), exp1)
    ep["thresholds"] = thresholds(job["system"], X)      # the analyses refuse records scored with other thresholds
    tmp = paths["ef"] + f".tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, save_step=step, wall_s_at_save=wall, e_F=e["e_F"], e_Fp=e["e_Fp"],
                        n_force_evals_at_save=np.asarray(res.get("n_force_evals_at_save", np.zeros(0))))
    os.replace(tmp, paths["ef"])
    return ep, e


# ================================================================================================ the driver
class Units:
    """Static CCD units: one CCD for t <= ccd_size (and the serial engine), the pair (2k, 2k+1) for t <= 2 ccd_size."""

    def __init__(self, X=None, exclude=()):
        al = (X or load_config())["allocation"]
        self.cs, self.nc, self.so = int(al["ccd_size"]), int(al["n_ccds"]), int(al["smt_offset"])
        self.reserved = set(int(i) for i in al.get("reserved_ccds", [])) | set(int(i) for i in exclude)
        self.held = set()
        online = set(A.parse_cpu_list(_read("/sys/devices/system/cpu/online") or ""))
        self.online = online

    def usable(self):
        return [i for i in range(self.nc) if i not in self.reserved]

    def candidates(self, job):
        t = 1 if job["impl"] != "parallel" else int(job["threads"])
        if t <= self.cs:
            return [(i,) for i in self.usable() if i not in self.held]
        if t <= 2 * self.cs:
            return [(i, i + 1) for i in range(0, self.nc - 1, 2)
                    if i in self.usable() and i + 1 in self.usable() and not {i, i + 1} & self.held]
        raise WCError(f"t = {t} > {2 * self.cs}: not allocated")

    def cores(self, ccds, t):
        cores = [c for i in ccds for c in range(self.cs * i, self.cs * i + self.cs)]
        return cores[:int(t)]

    def cpus(self, ccds):
        out = []
        for i in ccds:
            for c in range(self.cs * i, self.cs * i + self.cs):
                out.append(c)
                if c + self.so in self.online:
                    out.append(c + self.so)
        return sorted(out)

    def reserved_cores(self):
        return [c for i in sorted(self.reserved) for c in range(self.cs * i, self.cs * i + self.cs)]


def _log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def child_cmd(job, out_root, frozen_path, telemetry=None):
    cmd = [sys.executable, os.path.abspath(__file__), "--out-root", out_root]
    if frozen_path:
        cmd += ["--frozen", frozen_path]
    cmd += ["child", "--job", json.dumps(job)]
    if telemetry:
        cmd += ["--telemetry", telemetry, "--hold"]
    return cmd


ACCEPT = ("uncontended", "short")          # verdicts that neither trigger a repeat nor exclude a run from the analysis
EXPB_KEYS = ("status", "reasons", "max_foreign_busy", "max_foreign_busy_lower", "worst_cpu", "ccd_max_foreign_busy",
             "ccd_max_foreign_busy_lower", "ctx_per_thread_s", "n_intervals", "n_incomplete", "n_rows_own_moved")


def net_contention(tel, t0_epoch, window_s, threads, pid=None, busy_thr=None, ctx_thr=None, min_window_s=None):
    """This layer's contention verdict over the wall window [t0, t0 + window_s] (config contention.rule) ->
    (verdict, expB covariate).

    Net foreign busy per cpu (the run's own cores and their SMT siblings) = max(sum_i (busy_i - own_i), 0) /
    sum_i total_i over the 1-s sample intervals overlapping the window: summed over the window, so the run's own-tick
    skew between adjacent intervals cancels (expB_alloc.contention sums the positive parts per interval; its verdict
    is returned as the covariate).  Rows with incomplete own accounting bound it as in expB: the upper bound takes
    their own ticks as recorded, the lower bound counts no foreign busy on the run's cores in those rows.
      short        window < min_window_s (8 s): not assessable at 1 Hz; not contended, never a reason to repeat
                   (a context-switch rate above ctx_thr is recorded in the reasons, not acted on)
      contended    lower bound > busy_thr on any cpu, or > ctx_thr involuntary switches per thread-second
      uncontended  no upper bound exceeds a threshold and the telemetry is sound
      unknown      otherwise (unsound telemetry: not covered, gap, overlap, another process's rows, no jiffies)
    Soundness checks and the switch rate are expB_alloc.contention's over the same window."""
    busy_thr = A.BUSY_THRESHOLD if busy_thr is None else float(busy_thr)
    ctx_thr = A.CTX_THRESHOLD if ctx_thr is None else float(ctx_thr)
    min_window_s = MIN_ASSESS_S if min_window_s is None else float(min_window_s)
    eb = A.contention(tel, t0_epoch, window_s, threads, busy_thr=busy_thr, ctx_thr=ctx_thr, pid=pid)
    cov = {k: eb.get(k) for k in EXPB_KEYS}
    out = dict(rule="net", window=eb["window"], window_s=float(window_s), threads=int(threads),
               busy_threshold=busy_thr, ctx_threshold=ctx_thr, min_window_s=min_window_s)
    if not eb.get("n_intervals"):
        return dict(out, status="unknown", contended=True, reasons=list(eb["reasons"]), net_foreign_busy=math.nan,
                    net_foreign_busy_lower=math.nan, worst_cpu=None, ctx_per_thread_s=math.nan, n_intervals=0,
                    covered=False), cov
    a, b = float(t0_epoch), float(t0_epoch) + float(window_s)
    t, tp = np.asarray(tel["t"], float), np.asarray(tel["tp"], float)
    sel = (t > a) & (tp < b) if b > a else (t >= a) & (tp <= a)
    S = t.size
    busy = np.asarray(tel["busy"], float)[sel]
    own = np.asarray(tel["own"], float)[sel]
    tot = np.asarray(tel["tot"], float)[sel]
    init = np.asarray(tel.get("init", np.zeros(S)), dtype=np.int64)[sel]
    xx = np.asarray(tel.get("x", np.zeros(S)), dtype=np.int64)[sel]
    inc = (init == 1) | (xx != 0)
    cpus = [int(c) for c in tel["cpus"]]
    cores = set(int(c) for c in tel.get("cores", []))
    is_core = np.array([c in cores for c in cpus], dtype=bool)
    sibs = set(A.sibling(c) for c in cores)
    in_scope = np.array([(c in cores) or (c in sibs) for c in cpus], dtype=bool)
    if not in_scope.any():
        in_scope = np.ones(len(cpus), dtype=bool)
    d = busy - own
    du = d.sum(axis=0)
    dl = np.where(inc[:, None] & is_core[None, :], 0.0, d).sum(axis=0)
    T = tot.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        fu = np.where(T > 0, np.maximum(du, 0.0) / np.where(T > 0, T, 1.0), np.nan)
        fl = np.where(T > 0, np.maximum(dl, 0.0) / np.where(T > 0, T, 1.0), np.nan)
    finite = np.isfinite(fu) & in_scope
    mf = float(np.max(fu[finite])) if finite.any() else math.nan
    mfl = float(np.max(fl[finite])) if finite.any() else math.nan
    worst = int(cpus[int(np.nanargmax(np.where(finite, fu, -1.0)))]) if finite.any() else None
    rate = num(eb.get("ctx_per_thread_s"))
    rate_u = rate if not inc.any() else math.inf
    ctx_hit = math.isfinite(rate) and rate > ctx_thr
    unsound = (not eb.get("covered")) or bool(eb.get("gap")) or not bool(np.all(np.isfinite(fu[in_scope])))
    reasons = []
    if finite.any() and mfl > busy_thr:
        reasons.append(f"net foreign busy {mfl:.3f} > {busy_thr} on cpu {worst}")
    elif finite.any() and mf > busy_thr:
        reasons.append(f"net foreign busy upper bound {mf:.3f} > {busy_thr} on cpu {worst} (incomplete own accounting)")
    if ctx_hit:
        reasons.append(f"{rate:.2f} involuntary switches per thread-second > {ctx_thr}")
    # expB's soundness reasons (coverage, gap, overlap, another process, jiffies, incomplete own accounting)
    reasons += [r for r in eb["reasons"] if not r.startswith("foreign busy") and "involuntary" not in r]
    if float(window_s) < min_window_s:
        status = "short"
        reasons.append(f"window {float(window_s):.2f} s < {min_window_s} s: not assessable at 1 Hz")
    elif eb.get("mixed_pid") or eb.get("overlap"):
        status = "unknown"
    elif (finite.any() and mfl > busy_thr) or ctx_hit:
        status = "contended"
    elif unsound or not math.isfinite(rate) or not (finite.any() and mf <= busy_thr and rate_u <= ctx_thr):
        status = "unknown"
    else:
        status = "uncontended"
    return dict(out, status=status, contended=status not in ACCEPT, reasons=reasons, net_foreign_busy=mf,
                net_foreign_busy_lower=mfl, worst_cpu=worst, ctx_per_thread_s=rate, n_intervals=int(sel.sum()),
                n_incomplete=int(inc.sum()), covered=bool(eb.get("covered")), gap=bool(eb.get("gap")),
                overlap=bool(eb.get("overlap")), mixed_pid=bool(eb.get("mixed_pid"))), cov


def window_verdicts(tel, rec, ep=None, min_window_s=None):
    """Verdicts of a timed run's windows (config contention.endpoint_windows) -> (contention, contention_expB): the
    whole run, then each endpoint's window [t0, t0 + W_eps] (the whole run when W_eps is censored).  A window of at
    least min_window_s (8 s) is assessed on its own (source 'own'); a shorter endpoint window inherits the whole run's
    verdict when the whole run is assessable (source 'inherited'; its own net values are kept for the record);
    otherwise it is 'short' (source 'short': not contended, never repeated)."""
    min_window_s = MIN_ASSESS_S if min_window_s is None else float(min_window_s)
    t0, nthr, pid = float(rec["t0_epoch"]), int(rec["threads"]), rec.get("pid")
    whole = float(rec["wall_total_s"])
    windows = {"whole_run": whole}
    if ep is not None:
        for name in ("loose", "mid", "strict"):
            W = num(ep.get(f"W_{name}"))
            if W is None or math.isnan(float(W)):
                continue
            windows[f"W_{name}"] = whole if math.isinf(float(W)) else float(W)
    cont, cont_b = {}, {}
    for wname, w in windows.items():
        v, eb = net_contention(tel, t0, w, nthr, pid=pid, min_window_s=min_window_s)
        eb["ccd_scope"] = {k: x for k, x in A.contention(tel, t0, w, nthr, pid=pid, scope="ccd").items()
                           if k in ("status", "max_foreign_busy", "max_foreign_busy_lower", "worst_cpu")}
        if w >= min_window_s:
            v["source"] = "own"
        elif wname != "whole_run" and cont["whole_run"]["source"] == "own":
            wv = cont["whole_run"]
            v = dict(v, own_status=v["status"], status=wv["status"], contended=wv["contended"], source="inherited",
                     reasons=[f"window {w:.2f} s < {min_window_s} s: the whole run's verdict ({wv['status']})"])
        else:
            v["source"] = "short"
        cont[wname], cont_b[wname] = v, eb
    return cont, cont_b


def needs_repeat(rec):
    """A timed run is repeated (up to max_repeats) iff any window assessed on its own -- the whole run, or an endpoint
    window >= min_window_s -- is neither uncontended nor short (contended; unknown counts as contended)."""
    cont = rec.get("contention") or {}
    if "source" in cont.get("whole_run", {}):
        sts = [v["status"] for v in cont.values() if v.get("source") == "own"]
    else:                                          # records of the earlier scheme: the whole-run verdict
        sts = [rec.get("contention_status", {}).get("whole_run")]
    return any(st not in ACCEPT for st in sts)


def finalize(job, rc, proc_wall, tel, alloc, out_root, ledger, X, mode, frozen_path=None):
    """Score, endpoints, contention verdicts, ledger row; status 'complete' (or 'failed')."""
    paths = job_paths(job, out_root)
    rec = None
    if os.path.exists(paths["json"]):
        try:
            rec = C.read_json(paths["json"])
        except (OSError, ValueError):
            rec = None
    n_alloc = len(alloc["cores_all"]) if alloc else 1
    C.ledger_append(C.ledger_row(f"wc_cpu-{job['stage']}-{job['system']}-{job['kind']}", job_key(job), n_alloc,
                                 proc_wall, note=f"rc {rc}; t {job['threads']}; mode {mode}"), ledger)
    if rc != 0 or rec is None or rec.get("status") != "ran":
        fail = dict(status="failed", key=job_key(job), job=job, rc=rc, proc_wall_s=proc_wall, log=paths["log"],
                    utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        C.write_json(paths["base"] + ".failed.json", fail)
        return fail
    if job["impl"] == "exp1":
        rec.update(status="complete", proc_wall_s=proc_wall)
        C.write_json(paths["json"], rec)
        return rec
    if job["kind"] != "bench":
        ep, _e = score_run(job, out_root, X)
        rec["endpoints"] = ep
    else:
        ep = None
    if mode == "timed":
        cont, cont_b = window_verdicts(tel, rec, ep, X["contention"]["min_window_s"])
        rec["contention"] = cont                    # the verdicts (config contention.rule / endpoint_windows)
        rec["contention_expB"] = cont_b             # covariate: expB_alloc.contention (positive parts per interval)
        rec["contention_status"] = {k: v["status"] for k, v in cont.items()}
        rec["contention_source"] = {k: v["source"] for k, v in cont.items()}
        rec["needs_repeat"] = needs_repeat(rec)
        rec["telemetry"] = os.path.basename(paths["tel_npz"]) if tel is not None else None
    else:
        rec["contention_status"] = {"whole_run": "untimed (packed)"}
    rec.update(status="complete", allocation=alloc, proc_wall_s=proc_wall, mode=mode,
               finalized_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    C.write_json(paths["json"], rec)
    return rec


def _summary_line(rec):
    if rec.get("status") != "complete":
        return f"FAILED {rec.get('key')} rc {rec.get('rc')} (log {rec.get('log')})"
    if rec.get("impl") == "exp1":
        return f"DONE {rec['key']} (Experiment I reference) wall {rec.get('wall_s', 0):.1f}s"
    tp = rec.get("throughput", {})
    ep = rec.get("endpoints") or {}
    w = " ".join(f"W_{n}={ep[f'W_{n}']:.4g}" for n in ("loose", "mid", "strict") if f"W_{n}" in ep)
    ef = f" e_F {ep['final_e_F']:.4g}" if ep else ""
    return (f"DONE {rec['key']} wall {rec['wall_total_s']:.2f}s {tp.get('us_per_walker_step', math.nan):.4f} "
            f"us/walker-step R {rec['counters']['R']:.3g}{ef} {w} "
            f"[{rec['contention_status'].get('whole_run')}; {rec['hardware']['cpu_model']}, cpus "
            f"{rec['hardware']['pinned_cpus']} on {rec['hardware']['hostname']}]")


def pending_from(jobs, out_root, frozen_path, X):
    """Jobs still to run: complete ones skipped, 'ran' ones finalised later, repeats re-derived; a complete record with
    a different signature stops the driver (never overwritten)."""
    out, ran = [], []
    max_rep = int(X["contention"]["max_repeats"])
    repeatable = lambda j: j["kind"] in TIMED_KINDS and j["mode"] == "timed"  # noqa: E731
    for j0 in jobs:
        for r in range(max_rep + 1):
            j = dict(j0, replicate=r)
            st = record_status(j, out_root, frozen_path)
            if st == "stale":
                raise WCError(f"{job_paths(j, out_root)['json']} holds a record of a different signature; refusing "
                              f"to overwrite (move it away)")
            if st == "ran":
                ran.append(j)
                break
            if st != "complete":
                out.append(j)
                break
            rec = C.read_json(job_paths(j, out_root)["json"])
            if not repeatable(j) or not needs_repeat(rec):
                break
    return out, ran


def run_timed(jobs, out_root=None, frozen_path=None, ledger=None, registry_root=None, X=None, exclude_ccds=(),
              check_topology=True, monitor=True, idle_max_wait_s=None):
    """One run per CCD unit (registry lock, idle check, taskset pinning, 1 Hz monitor, contention, repeats)."""
    X = X or load_config()
    out_root = out_root or OUT_ROOT
    ledger = ledger or os.path.join(out_root, "compute_ledger.csv")
    host = socket.gethostname()
    registry_root = registry_root or os.path.join(out_root, "registry",
                                                  f"{host}_{os.environ.get('PBS_JOBID', 'local').split('.')[0]}")
    topo = topology(X)
    if check_topology and not topo["matches_expected"]:
        raise WCError(f"CPU topology differs from the config: {topo['problems'][:4]}")
    al = dict(X["allocation"])
    if idle_max_wait_s is not None:
        al["idle_max_wait_s"] = float(idle_max_wait_s)
    units = Units(X, exclude_ccds)
    reg = A.Registry(registry_root)
    rcores = units.reserved_cores()
    core = A.pin_outside(reg, rcores) if rcores else None
    mon = A.start_monitor(registry_root, allowed=rcores or None,
                          log_path=os.path.join(out_root, "monitor.log")) if monitor else None
    pending, ran = pending_from(jobs, out_root, frozen_path, X)
    for j in ran:
        rec = finalize(j, 0, math.nan, None, None, out_root, ledger, X, j["mode"], frozen_path)
        _log("RECOVERED " + _summary_line(rec))
    pending = collections.deque(pending)
    _log(f"timed driver: {len(pending)} jobs; usable CCDs {units.usable()}; driver core {core}; registry "
         f"{registry_root}; {topo['cpu_model']} x {topo['n_online']} cpus on {topo['host']}")
    running = {}
    wait_since = None
    done = failed = 0
    max_rep = int(X["contention"]["max_repeats"])
    try:
        while pending or running:
            for rid, r in list(running.items()):
                rc = r["proc"].poll()
                over = time.time() - r["t_launch"] > float(r["job"]["timeout_s"])
                if rc is None and not over:
                    continue
                if rc is None:
                    rc = A.kill_process_group(r["proc"])
                    _log(f"TIMEOUT {job_key(r['job'])} after {r['job']['timeout_s']:.0f} s (rc {rc})")
                    rc = rc if rc else -9
                proc_wall = time.time() - r["t_launch"]
                reg.release(r["ccds"], r["token"])
                units.held -= set(r["ccds"])
                del running[rid]
                paths = job_paths(r["job"], out_root)
                tel = A.finalize_telemetry(paths["tel_jsonl"], paths["tel_npz"]) if monitor else None
                try:
                    rec = finalize(r["job"], rc, proc_wall, tel, r["alloc"], out_root, ledger, X, "timed",
                                   frozen_path)
                except Exception as ex:  # noqa: BLE001  (a finalisation error never stops the driver)
                    rec = dict(status="failed", key=job_key(r["job"]), rc=f"finalize: {ex!r}", log=paths["log"])
                _log(_summary_line(rec))
                if rec.get("status") == "complete":
                    done += 1
                    j = r["job"]
                    if j["kind"] in TIMED_KINDS and needs_repeat(rec) and int(j.get("replicate", 0)) < max_rep:
                        pending.appendleft(dict(j, replicate=int(j.get("replicate", 0)) + 1))
                        _log(f"  repeat queued: {job_key(pending[0])} ({rec['contention_status']})")
                else:
                    failed += 1
            if pending:
                look = list(pending)[:max(1, int(al.get("lookahead", 0)) or 1)]
                fits = [(k, j, units.candidates(j)) for k, j in enumerate(look)]
                fits = [f for f in fits if f[2]]
                if fits:
                    busy = A.sample_busy(None, float(al["idle_sample_s"]))
                    if wait_since is None:
                        wait_since = time.time()
                    launched = []
                    for k, j, _c in fits:
                        cands = units.candidates(j)
                        if not cands:
                            continue
                        loads = {u: max(float(busy.get(c, 0.0)) for c in units.cpus(u)) for u in cands}
                        ok = [u for u in cands if loads[u] <= float(al["idle_threshold"])]
                        flagged = False
                        if not ok:
                            if time.time() - wait_since < float(al["idle_max_wait_s"]):
                                continue
                            ok, flagged = [min(cands, key=lambda u: (loads[u], u))], True
                        u = min(ok, key=lambda u: (loads[u], u))
                        t = 1 if j["impl"] != "parallel" else int(j["threads"])
                        cores = units.cores(u, t)
                        paths = job_paths(j, out_root)
                        os.makedirs(os.path.dirname(paths["base"]), exist_ok=True)
                        for p in (paths["tel_jsonl"],):
                            if os.path.exists(p):
                                os.remove(p)
                        info = dict(kind=j["kind"], telemetry=paths["tel_jsonl"], job_key=job_key(j),
                                    driver=dict(pid=os.getpid(), start=A.proc_start_time(os.getpid())))
                        token = reg.acquire(u, dict(info, run_id=job_key(j), threads=t, cores=cores,
                                                    cpus=units.cpus(u)))
                        if token is None:
                            continue
                        units.held |= set(u)
                        alloc = dict(ccds=list(u), cores=cores, cores_all=units.cores(u, units.cs * len(u)),
                                     cpus=units.cpus(u), flagged=flagged, max_busy_at_launch=loads[u],
                                     waited_s=time.time() - wait_since)
                        proc = A.launch_pinned(child_cmd(j, out_root, frozen_path, paths["tel_jsonl"] if monitor
                                                         else None), cores, log_path=paths["log"])
                        try:
                            reg.add_pid(u, token, proc.pid)
                        except RuntimeError:
                            pass
                        running[proc.pid] = dict(job=j, proc=proc, ccds=u, token=token, alloc=alloc,
                                                 t_launch=time.time())
                        launched.append(k)
                        if flagged:
                            _log(f"  FLAG {job_key(j)}: no idle unit after {alloc['waited_s']:.0f} s (max busy "
                                 f"{loads[u]:.2f})")
                    for k in sorted(launched, reverse=True):
                        del pending[k]
                    if launched:
                        wait_since = None
            time.sleep(0.5)
    finally:
        for r in running.values():
            A.kill_process_group(r["proc"])
            reg.release(r["ccds"], r["token"])
        A.stop_monitor(mon)
    _log(f"timed driver done: {done} complete, {failed} failed")
    return dict(done=done, failed=failed)


def run_packed(jobs, cores, out_root=None, frozen_path=None, ledger=None, X=None):
    """One single-thread process per core, untimed (no registry, no telemetry)."""
    X = X or load_config()
    out_root = out_root or OUT_ROOT
    ledger = ledger or os.path.join(out_root, "compute_ledger.csv")
    pending, ran = pending_from(jobs, out_root, frozen_path, X)
    for j in ran:
        _log("RECOVERED " + _summary_line(finalize(j, 0, math.nan, None, None, out_root, ledger, X, "packed",
                                                   frozen_path)))
    pending = collections.deque(pending)
    free = list(cores)
    running = {}
    done = failed = 0
    _log(f"packed driver: {len(pending)} jobs on cores {A.cpu_list_str(cores)}")
    try:
        while pending or running:
            for pid, r in list(running.items()):
                rc = r["proc"].poll()
                if rc is None and time.time() - r["t"] <= float(r["job"]["timeout_s"]):
                    continue
                if rc is None:
                    rc = A.kill_process_group(r["proc"]) or -9
                free.append(r["core"])
                del running[pid]
                try:
                    rec = finalize(r["job"], rc, time.time() - r["t"], None, dict(cores=[r["core"]],
                                                                                    cores_all=[r["core"]]),
                                   out_root, ledger, X, "packed", frozen_path)
                except Exception as ex:  # noqa: BLE001
                    rec = dict(status="failed", key=job_key(r["job"]), rc=f"finalize: {ex!r}")
                _log(_summary_line(rec))
                done += rec.get("status") == "complete"
                failed += rec.get("status") != "complete"
            while pending and free:
                j = pending.popleft()
                c = free.pop(0)
                paths = job_paths(j, out_root)
                os.makedirs(os.path.dirname(paths["base"]), exist_ok=True)
                proc = A.launch_pinned(child_cmd(j, out_root, frozen_path), [c], log_path=paths["log"])
                running[proc.pid] = dict(job=j, proc=proc, core=c, t=time.time())
            time.sleep(0.5)
    finally:
        for r in running.values():
            A.kill_process_group(r["proc"])
    _log(f"packed driver done: {done} complete, {failed} failed")
    return dict(done=done, failed=failed)


# ================================================================================================ analysis
def load_records(system, kind, out_root=None, complete_only=True):
    recs = []
    for p in sorted(glob.glob(os.path.join(out_root or OUT_ROOT, system, kind, "*", "s*.json"))):
        if p.endswith(".failed.json"):
            continue
        r = C.read_json(p)
        if complete_only and r.get("status") != "complete":
            continue
        recs.append(r)
    return recs


def fastest(rows, tie_frac=0.03):
    """rows: [(impl, threads, median s per walker-step)] -> the fastest; within tie_frac of the best counts as tied
    and the tie goes to fewer cores (serial = 1 core and wins a tie with parallel t = 1)."""
    best = min(r[2] for r in rows)
    tied = [r for r in rows if r[2] <= best * (1.0 + tie_frac)]
    return min(tied, key=lambda r: (r[1], 0 if r[0] == "serial" else 1, r[2]))


def summarize_bench(system, out_root=None, X=None, write=True):
    X = X or load_config()
    out_root = out_root or OUT_ROOT
    recs = load_records(system, "bench", out_root)
    groups = collections.defaultdict(list)
    for r in recs:
        groups[(r["method"], int(r["N"]), r["impl"], int(r["threads"]))].append(r)
    table = []
    for (m, N, impl, t), rr in sorted(groups.items()):
        v = [float(r["throughput"]["s_per_walker_step"]) for r in rr]
        clean = [float(r["throughput"]["s_per_walker_step"]) for r in rr
                 if r.get("contention_status", {}).get("whole_run") == "uncontended"]
        table.append(dict(method=m, N=N, impl=impl, threads=t, n=len(v), n_uncontended=len(clean),
                          n_short=sum(r.get("contention_status", {}).get("whole_run") == "short" for r in rr),
                          s_per_walker_step=float(np.median(v)), us_per_walker_step=1e6 * float(np.median(v)),
                          us_per_walker_step_all=[1e6 * x for x in v],
                          contention=[r.get("contention_status", {}).get("whole_run") for r in rr],
                          timer_split_median={k: float(np.median([num(r["timer_split"][k]) for r in rr]))
                                              for k in ("dynamics_s", "abf_update_s", "kde_score_s", "selection_s",
                                                        "saves_s", "sync_s")},
                          wall_s_median=float(np.median([r["wall_total_s"] for r in rr])),
                          hardware=rr[0]["hardware"]["cpu_model"]))
    fast = collections.defaultdict(dict)
    for m in methods(X):
        for N in sorted({row["N"] for row in table if row["method"] == m}):
            rows = [(row["impl"], row["threads"], row["s_per_walker_step"]) for row in table
                    if row["method"] == m and row["N"] == N]
            impl, t, c = fastest(rows)
            fast[m][str(N)] = dict(impl=impl, threads=int(t), s_per_walker_step=c, us_per_walker_step=1e6 * c)
    out = dict(system=system, n_windows=len(recs), tie_frac=0.03,
               flagged_seeds=sum(r.get("contention_status", {}).get("whole_run") not in ACCEPT for r in recs),
               flagged_doc="bench windows are not replicated: windows whose verdict is neither uncontended nor short, "
                           "kept in the median of the repeats",
               rule="fastest = smallest median wall per walker-step over the repeats; within 3 % of the best is tied, "
                    "ties go to fewer cores (serial = 1 core, wins a tie with parallel t = 1)",
               table=table, fastest=fast, generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if write:
        C.write_json(os.path.join(out_root, system, "bench", "summary.json"), out)
    return out


def quantile_inf(x, q):
    import eqb_metrics as M
    return M.quantile_inf(x, q)


def choose_N(per_N, tie_frac=0.03):
    """per_N: {N: dict(W_mid=[...], W_loose=[...], fe_mid=[...])} (inf = censored) -> (N, info).  The config's
    allocation rule: smallest median W_mid; within tie_frac tied -> most seeds reaching mid, then smaller median
    force evaluations to mid, then smaller N; an N whose median is +inf is not identifiable; if none is
    identifiable, the N with the most seeds reaching mid (then smaller median W_loose, then smaller N), flagged."""
    med = {N: quantile_inf(v["W_mid"], 50) for N, v in per_N.items()}
    reach = {N: int(np.sum(np.isfinite(v["W_mid"]))) for N, v in per_N.items()}
    ident = [N for N in per_N if math.isfinite(med[N])]
    if ident:
        best = min(med[N] for N in ident)
        tied = [N for N in ident if med[N] <= best * (1.0 + tie_frac)]
        fe = {N: quantile_inf(per_N[N].get("fe_mid", [math.inf]), 50) for N in tied}
        N = min(tied, key=lambda n: (-reach[n], fe[n], n))
        return N, dict(identifiable=True, median_W_mid=med[N], tied=sorted(tied), reach=reach[N], medians=med,
                       reached=reach)
    wl = {N: quantile_inf(per_N[N].get("W_loose", [math.inf]), 50) for N in per_N}
    N = min(per_N, key=lambda n: (-reach[n], wl[n], n))
    return N, dict(identifiable=False, flag="not identifiable at mid", median_W_mid=med[N], reach=reach[N],
                   medians=med, reached=reach, median_W_loose=wl[N])


def check_scored_thresholds(recs, system, X):
    """Endpoints (and their contention windows) are computed at finalize with the config's thresholds of that time;
    the signature no longer covers the thresholds, so an analysis refuses records scored with other ones."""
    want = thresholds(system, X)
    bad = [r["key"] for r in recs if (r.get("endpoints") or {}).get("thresholds") != want]
    if bad:
        raise WCError(f"{len(bad)} {system} record(s) were scored with thresholds other than the config's {want} "
                      f"(e.g. {bad[0]}): re-score their endpoints before this analysis")


def pick_replicate(reps, window="whole_run"):
    """reps: the records of one job over its replicates -> (record, verdict, flagged): the first replicate whose
    verdict for `window` (whole_run, W_loose, W_mid, W_strict; a short endpoint window carries the inherited whole-run
    verdict) is uncontended or short; if none is, the LAST replicate, flagged -- the seed is kept and counted
    (config contention.repeat_rule)."""
    reps = sorted(reps, key=lambda r: int(r["job"].get("replicate", 0)))

    def verdict(r):
        cs = r.get("contention_status", {})
        return cs.get(window, cs.get("whole_run"))
    for r in reps:
        if verdict(r) in ACCEPT:
            return r, verdict(r), False
    return reps[-1], verdict(reps[-1]), True


def by_seed(recs):
    """{(method, N, config, seed): [records over replicates]}."""
    g = collections.defaultdict(list)
    for r in recs:
        g[(r["method"], int(r["N"]), r["job"]["config"], int(r["seed"]))].append(r)
    return g


def decide_allocation(system, out_root=None, X=None, write=True):
    """Each method's N by the config's allocation rule; per seed and endpoint the first replicate acceptable for that
    endpoint's window, else the last replicate, flagged and counted (pick_replicate)."""
    X = X or load_config()
    out_root = out_root or OUT_ROOT
    recs = load_records(system, "pilot", out_root)
    check_scored_thresholds(recs, system, X)
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for (m, N, _cfg, _s), reps in by_seed(recs).items():
        by[m][N].append(reps)
    out = dict(system=system, rule=X["allocation_rule"], methods={})
    flagged = 0
    for m in methods(X):
        per_N, arms = {}, {}
        for N, seeds in sorted(by[m].items()):
            mid = [pick_replicate(reps, "W_mid") for reps in seeds]
            loose = [pick_replicate(reps, "W_loose") for reps in seeds]
            rs = [p[0] for p in mid]
            per_N[N] = dict(W_mid=[num(r["endpoints"]["W_mid"]) for r in rs],
                            W_loose=[num(p[0]["endpoints"]["W_loose"]) for p in loose],
                            fe_mid=[num(r["endpoints"]["force_evals_mid"]) for r in rs])
            j0 = seeds[0][0]["job"]
            arms[N] = dict(impl=j0["impl"], threads=int(j0["threads"]), n_steps=int(j0["n_steps"]),
                           n_seeds=len(seeds), n_flagged_mid=sum(p[2] for p in mid),
                           n_flagged_loose=sum(p[2] for p in loose),
                           flagged_mid_seeds=[int(p[0]["seed"]) for p in mid if p[2]],
                           R_median=float(np.median([r["counters"]["R"] for r in rs])),
                           median_W_mid=quantile_inf(per_N[N]["W_mid"], 50),
                           reached_mid=int(np.sum(np.isfinite(per_N[N]["W_mid"]))))
            flagged += arms[N]["n_flagged_mid"] + arms[N]["n_flagged_loose"]
        if not per_N:
            out["methods"][m] = dict(status="no pilot records")
            continue
        N, info = choose_N(per_N)
        out["methods"][m] = dict(chosen=dict(N=int(N), **arms[N]), decision=info,
                                 per_N={str(k): v for k, v in arms.items()})
    out["flagged_seeds"] = flagged          # (seed, endpoint) picks with no acceptable replicate: last one used
    if write:
        C.write_json(os.path.join(out_root, system, "pilot", "allocation.json"), out)
    return out


def w_star(system, out_root=None, X=None, write=True, kinds=("fixed", "confirm"), e_flat=None):
    """W* by rule (config systems.<s>.W_star_rule), an analysis output: the smallest over the five arms of the median
    completion wall time (endpoints.completion_wall_s: the timed wall at the last save of the full Experiment I
    horizon) of the fixed-replica runs, floored to whole seconds; per seed the first replicate acceptable for the whole
    run, else the last one, flagged and counted (flagged_seeds).  Then Ibar_F^wall(W*) (expB_common.ibar_wall on the run's e_F(wall) from <base>.ef.npz) for
    every run of `kinds`.  Written to <out>/<system>/fixed/w_star.json with its inputs."""
    X = X or load_config()
    out_root = out_root or OUT_ROOT
    recs = load_records(system, "fixed", out_root)
    arms = {}
    for (m, N, cfg, seed), reps in sorted(by_seed(recs).items()):
        r, st, flag = pick_replicate(reps, "whole_run")
        a = arms.setdefault(m, dict(N=N, config=cfg, seeds=[], walls=[], replicates=[], verdicts=[], flagged=[]))
        if flag:
            a["flagged"].append(seed)
        a["seeds"].append(seed)
        a["walls"].append(float(r["endpoints"]["completion_wall_s"]))
        a["replicates"].append(int(r["job"].get("replicate", 0)))
        a["verdicts"].append(st)
    for a in arms.values():
        a["n"] = len(a["walls"])
        a["median_completion_wall_s"] = float(np.median(a["walls"])) if a["walls"] else math.nan
    S = scfg(system, X)
    smoke = {r["job"].get("stage") for r in recs} == {"smoke"}
    want = dict(stage="smoke" if smoke else "main", N=int(S["N_fixed"]),
                n_steps=int(X["smoke"]["fixed_n_steps"][system]) if smoke else int(S["n_steps_fixed"]),
                n_seeds=2 if smoke else len(seed_block(system, "fixed", X)))
    out = dict(system=system, rule=S.get("W_star_rule"), out_root=out_root, expected=want, arms=arms,
               W_star_s=math.nan, argmin_arm=None, flagged_seeds=sum(len(a["flagged"]) for a in arms.values()),
               hardware=sorted({r["hardware"]["cpu_model"] for r in recs}) if recs else [])
    meds = {m: a["median_completion_wall_s"] for m, a in arms.items() if math.isfinite(a["median_completion_wall_s"])}
    missing = [m for m in methods(X) if m not in meds]
    # completeness: every arm accounts for the whole fixed seed block at N_fixed and the fixed horizon
    probs = [f"{m}: {a['n']} of {want['n_seeds']} seeds" for m, a in arms.items() if a["n"] != want["n_seeds"]]
    probs += [f"{r['key']}: N {r['N']} / n_steps {r['job']['n_steps']} (expected {want['N']} / {want['n_steps']})"
              for r in recs if int(r["N"]) != want["N"] or int(r["job"]["n_steps"]) != want["n_steps"]][:5]
    if probs:
        out["problem"] = "incomplete fixed-replica set: " + "; ".join(probs)
    if missing:
        out["problem"] = f"no fixed-replica runs for {missing}: W* undefined"
    elif meds:
        arg = min(meds, key=lambda m: meds[m])
        out.update(W_star_s=float(math.floor(meds[arg])), argmin_arm=arg, min_median_completion_wall_s=meds[arg])
        Ws = out["W_star_s"]
        e_flat = scorer(system).e_flat if e_flat is None else float(e_flat)
        runs = []
        for kind in kinds:
            for r in load_records(system, kind, out_root):
                p = job_paths(r["job"], out_root)["ef"]
                if not os.path.exists(p):
                    continue
                with np.load(p) as z:
                    e, wall = np.asarray(z["e_F"], float), np.asarray(z["wall_s_at_save"], float)
                runs.append(dict(kind=kind, key=r["key"], method=r["method"], N=int(r["N"]), seed=int(r["seed"]),
                                 replicate=int(r["job"].get("replicate", 0)),
                                 verdict=r.get("contention_status", {}).get("whole_run"),
                                 Ibar_F_wall=float(C.ibar_wall(e, wall, Ws, e_flat)),
                                 W_star_covered=bool(wall[-1] >= Ws)))
        out["runs"] = runs
    if write:
        C.write_json(os.path.join(out_root, system, "fixed", "w_star.json"), out)
    return out


def rescore_contention(out_root=None, X=None, write=True, out_name="contention_rescore.json"):
    """Offline: the current verdicts (window_verdicts: net rule, 8-s minimum, endpoint inheritance) and the expB
    covariate for every timed record with telemetry under out_root, from <base>.telemetry.npz and the record's stored
    endpoints; the records are not modified.  Written to <out_root>/<out_name>."""
    X = X or load_config()
    out_root = out_root or OUT_ROOT
    mw = float(X["contention"]["min_window_s"])
    rows = []
    for p in sorted(glob.glob(os.path.join(out_root, "*", "*", "*", "s*.json"))):
        if p.endswith(".failed.json"):
            continue
        r = C.read_json(p)
        tp = p[:-5] + ".telemetry.npz"
        if r.get("status") != "complete" or r.get("mode") != "timed" or not os.path.exists(tp):
            continue
        cont, cont_b = window_verdicts(A.load_telemetry_npz(tp), r, r.get("endpoints"), mw)
        rows.append(dict(key=r["key"], system=r["system"], kind=r["job"]["kind"], threads=int(r["threads"]),
                         replicate=int(r["job"].get("replicate", 0)), wall_total_s=float(r["wall_total_s"]),
                         recorded=r.get("contention_status", {}),
                         needs_repeat=needs_repeat(dict(r, contention=cont)),
                         windows={wn: dict(window_s=v["window_s"], status=v["status"], source=v["source"],
                                           own_status=v.get("own_status", v["status"]),
                                           net_foreign_busy=v["net_foreign_busy"], worst_cpu=v["worst_cpu"],
                                           expB_status=cont_b[wn]["status"],
                                           expB_max_foreign_busy=cont_b[wn]["max_foreign_busy"])
                                  for wn, v in cont.items()}))

    def count(sel, field="status", window="whole_run"):
        return dict(collections.Counter(r["windows"][window][field] for r in rows if sel(r) and window in r["windows"]))
    assessed = [r["windows"]["whole_run"]["net_foreign_busy"] for r in rows
                if r["windows"]["whole_run"]["source"] == "own"
                and math.isfinite(num(r["windows"]["whole_run"]["net_foreign_busy"]))]
    out = dict(out_root=out_root, n_runs=len(rows), min_window_s=mw,
               rule="net foreign busy over the window > 0.10 or > 5 switches per thread-second; windows < min_window_s "
                    "not assessed on their own (endpoints inherit the whole run's verdict; a short whole run is "
                    "'short'); repeat iff any window assessed on its own is contended or unknown",
               whole_run=dict(net=count(lambda r: True), expB=count(lambda r: True, "expB_status")),
               repeats_triggered=sum(r["needs_repeat"] for r in rows),
               by_kind={f"{s}/{k}": dict(n=sum(r["system"] == s and r["kind"] == k for r in rows),
                                         net=count(lambda r, s=s, k=k: r["system"] == s and r["kind"] == k),
                                         expB=count(lambda r, s=s, k=k: r["system"] == s and r["kind"] == k,
                                                    "expB_status"),
                                         repeats_triggered=sum(r["needs_repeat"] for r in rows
                                                               if r["system"] == s and r["kind"] == k))
                        for s, k in sorted({(r["system"], r["kind"]) for r in rows})},
               by_window={b: dict(n=sum(lo <= r["wall_total_s"] < hi for r in rows),
                                  net=count(lambda r, lo=lo, hi=hi: lo <= r["wall_total_s"] < hi),
                                  expB=count(lambda r, lo=lo, hi=hi: lo <= r["wall_total_s"] < hi, "expB_status"))
                          for b, lo, hi in (("<8s", 0, mw), ("8-20s", mw, 20), (">=20s", 20, math.inf))},
               max_net_foreign_busy_assessed=max(assessed) if assessed else math.nan,
               endpoint_windows={wn: dict(status=count(lambda r: True, "status", wn),
                                          source=count(lambda r: True, "source", wn),
                                          expB=count(lambda r: True, "expB_status", wn))
                                 for wn in ("W_loose", "W_mid", "W_strict")},
               runs=rows)
    if write:
        C.write_json(os.path.join(out_root, out_name), out)
    return out


def rescore_endpoints(system, kind, out_root=None, X=None, write=True, force=False):
    """Re-score the endpoints of existing records with the config's current thresholds, from their stored e_F and
    wall arrays (<base>.ef.npz; no rerun, no scorer): W, W_interp, force evaluations and censoring per threshold;
    the threshold-independent keys (Ibar_F_exp1, completion wall, ...) are kept.  Timed records with telemetry also
    get their window verdicts recomputed for the new endpoint windows (a newly contended window is repeated at the
    driver's next pass over the plan).  Each rewritten record keeps a 'rescored' history entry.  Records already
    scored with these thresholds are skipped unless force."""
    X = X or load_config()
    out_root = out_root or OUT_ROOT
    thr = thresholds(system, X)
    res = dict(system=system, kind=kind, thresholds=thr, rescored=0, unchanged=0, no_arrays=0, keys=[],
               endpoints_identical=0)
    for p in sorted(glob.glob(os.path.join(out_root, system, kind, "*", "s*.json"))):
        if p.endswith(".failed.json"):
            continue
        r = C.read_json(p)
        if r.get("status") != "complete" or r.get("impl") == "exp1" or kind == "bench":
            continue
        old = r.get("endpoints") or {}
        if old.get("thresholds") == thr and not force:
            res["unchanged"] += 1
            continue
        paths = job_paths(r["job"], out_root)
        if not os.path.exists(paths["ef"]):
            res["no_arrays"] += 1
            continue
        with np.load(paths["ef"]) as z:
            e, wall, step = np.asarray(z["e_F"], float), np.asarray(z["wall_s_at_save"], float), z["save_step"]
            nfe = np.asarray(z["n_force_evals_at_save"]) if "n_force_evals_at_save" in z.files else np.zeros(0)
        new = endpoints(e, wall, step, int(r["N"]), thr, num(old["e_flat"]), None, nfe if nfe.size else None,
                        r["job"].get("W_censor_s"), None)
        ep = dict(old)
        ep.update(new)
        ep["thresholds"] = thr
        if all(json.dumps(C.json_safe(old.get(k)), sort_keys=True) == json.dumps(C.json_safe(v), sort_keys=True)
               for k, v in new.items()):
            res["endpoints_identical"] += 1
        r.setdefault("rescored", []).append(dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                                 what="endpoints", old_thresholds=old.get("thresholds"),
                                                 thresholds=thr))
        r["endpoints"] = ep
        if r.get("mode") == "timed" and os.path.exists(paths["tel_npz"]):
            cont, cont_b = window_verdicts(A.load_telemetry_npz(paths["tel_npz"]), r, ep,
                                           X["contention"]["min_window_s"])
            r.update(contention=cont, contention_expB=cont_b,
                     contention_status={k: v["status"] for k, v in cont.items()},
                     contention_source={k: v["source"] for k, v in cont.items()})
            r["needs_repeat"] = needs_repeat(r)
        if write:
            C.write_json(paths["json"], r)
        res["rescored"] += 1
        res["keys"].append(r["key"])
    return res


def boot_ratio(a, b, n_boot=10_000, seed=20261213):
    """Ratio of medians a / b with a 95 % bootstrap CI (each sample resampled independently)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return dict(ratio=math.nan, lo=math.nan, hi=math.nan)
    rng = np.random.default_rng(seed)
    ra = np.median(a[rng.integers(0, a.size, (n_boot, a.size))], axis=1)
    rb = np.median(b[rng.integers(0, b.size, (n_boot, b.size))], axis=1)
    r = ra / rb
    return dict(ratio=float(np.median(a) / np.median(b)), lo=float(np.percentile(r, 2.5)),
                hi=float(np.percentile(r, 97.5)))


def _median_inf_rows(x):
    """Row-wise quantile_inf(., 50) of a 2-D array (+inf = censored): numpy's linear interpolation, +inf as soon as
    an interpolation neighbour is +inf."""
    x = np.sort(np.asarray(x, dtype=float), axis=1)
    n = x.shape[1]
    p = 0.5 * (n - 1)
    lo, hi = int(math.floor(p)), int(math.ceil(p))
    a, b = x[:, lo], x[:, hi]
    with np.errstate(invalid="ignore"):
        m = a + (b - a) * (p - lo)
    return np.where(np.isinf(a) | np.isinf(b), np.inf, m)


def _ratio_inf(a, b):
    """a / b for medians in (0, +inf]: +inf / finite = +inf, finite / +inf = 0, +inf / +inf = NaN (not identifiable)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = a / b
    r = np.where(np.isinf(a) & np.isfinite(b), np.inf, r)
    r = np.where(np.isfinite(a) & np.isinf(b), 0.0, r)
    return np.where(np.isinf(a) & np.isinf(b), np.nan, r)


def speedup_paired(w_m, w_ref, n_boot=10_000, seed=20261213, level=0.95):
    """PREREGISTRATION §6.1 speed-up of method M against a reference arm at one threshold: the ratio of the medians
    of W_eps over the paired seeds, median(W_M) / median(W_ref) (< 1: M reaches eps sooner), with a percentile CI
    from a paired bootstrap (resample the seed indices, both arms together; n_boot resamples,
    numpy default_rng(seed)).  +inf = censored (or a run failed twice), kept, never dropped; medians are quantile_inf.
    Not identifiable (reported as None): the point ratio when both medians are +inf; the lower bound when it is 0
    (the reference's resampled median +inf), the upper bound when it is +inf (M's resampled median +inf); both bounds
    when any resample has both medians +inf.  w_m[i] and w_ref[i] must belong to the same seed."""
    a, b = np.asarray(w_m, dtype=float), np.asarray(w_ref, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise WCError(f"speedup_paired: need two equal-length 1-D samples, got {a.shape} and {b.shape}")
    if np.isnan(a).any() or np.isnan(b).any():
        raise WCError("speedup_paired: NaN in a sample (a missing seed must be declared failed, i.e. +inf)")
    ma, mb = quantile_inf(a, 50), quantile_inf(b, 50)
    point = float(_ratio_inf(ma, mb))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, (int(n_boot), a.size))
    r = _ratio_inf(_median_inf_rows(a[idx]), _median_inf_rows(b[idx]))
    n_nan = int(np.isnan(r).sum())
    q = 100.0 * (1.0 - level) / 2.0
    lo = hi = None
    if n_nan == 0:
        lo, hi = quantile_inf(r, q), quantile_inf(r, 100.0 - q)
        lo = None if lo <= 0.0 else float(lo)
        hi = None if math.isinf(hi) else float(hi)
    return dict(ratio=None if math.isnan(point) else point, lo=lo, hi=hi, level=level, n_seeds=int(a.size),
                median_M=ma, median_ref=mb, reached_M=int(np.isfinite(a).sum()), reached_ref=int(np.isfinite(b).sum()),
                n_boot=int(n_boot), boot_seed=int(seed), frac_resamples_M_inf=float(np.mean(np.isinf(r))),
                frac_resamples_ref_inf=float(np.mean(r == 0.0)), n_resamples_not_identifiable=n_nan)


def read_failures(path):
    """Declared second failures (PREREGISTRATION §4, §6.1): {arm: [seeds]} -> {(arm, seed)}; a missing file = none."""
    if not os.path.exists(path):
        return set()
    return {(str(m), int(s)) for m, ss in C.read_json(path).items() for s in ss}


def _fixed_view_cpu(rec, out_root, X):
    """The fixed-replica view of a confirmation record: its endpoints, except that a run planned once for both roles
    (the chosen arm equal to the fixed one, plan_confirm) is re-scored without the allocation cap W_censor."""
    ep = rec["endpoints"]
    if rec["job"].get("W_censor_s") is None:
        return ep
    with np.load(job_paths(rec["job"], out_root)["ef"]) as z:
        e, wall, step = (np.asarray(z[k]) for k in ("e_F", "wall_s_at_save", "save_step"))
    ep2 = endpoints(e, wall, step, int(rec["N"]), ep["thresholds"], float(ep["e_flat"]), None, None, None)
    keep = {k: v for k, v in ep2.items()
            if k.startswith(("W_", "censored_", "idx_", "step_", "force_")) and k != "W_censor_s"}
    return dict(ep, **keep, W_censor_s=None)


def summarize_confirm(system, out_root=None, X=None, write=True, failures=None):
    """Experiment II confirmation summary of one CPU system (PREREGISTRATION §6.1): per method and view -- 'chosen'
    (each method's chosen arm, allocation view, censored at the pilot cap) and 'fixed' (the fixed-replica arm of the
    confirmation, whole run) -- the median / quartiles / reach of W_eps, W_eps^interp and force evaluations per
    threshold, Experiment I's Ibar_F (fixed view), Ibar_F^wall(W*) (from w_star.json) and flagged seeds; then the
    speed-up (speedup_paired) of every selection method against ABF in both views at every threshold.  Per seed and
    endpoint the first replicate acceptable for that endpoint's window, else the last one, flagged (pick_replicate).
    A seed missing from an arm enters as +inf only if declared in <out>/<system>/confirm/failures.json; any other gap
    leaves the speed-ups uncomputed ('incomplete')."""
    X = X or load_config()
    out_root = out_root or OUT_ROOT
    recs = load_records(system, "confirm", out_root)
    check_scored_thresholds(recs, system, X)
    S = scfg(system, X)
    seeds = list(seed_block(system, "confirm", X))
    if recs and {r["job"].get("stage") for r in recs} == {"smoke"}:
        seeds = sorted({int(r["seed"]) for r in recs})
    fail = read_failures(failures or os.path.join(out_root, system, "confirm", "failures.json"))
    nf = int(S["n_steps_fixed"]) if seeds == list(seed_block(system, "confirm", X)) else None
    names = list(thresholds(system, X))
    ws = {}
    wp = os.path.join(out_root, system, "fixed", "w_star.json")
    if os.path.exists(wp):
        ws = {r["key"]: r["Ibar_F_wall"] for r in C.read_json(wp).get("runs", [])}
    views = {"chosen": collections.defaultdict(dict), "fixed": collections.defaultdict(dict)}
    for (m, N, cfg, seed), reps in by_seed(recs).items():
        j = reps[0]["job"]
        if j.get("role") == "chosen":
            views["chosen"][m][seed] = reps
        is_fixed = int(N) == int(S["N_fixed"]) and j["impl"] == "parallel" and \
            int(j["threads"]) == int(S["threads_fixed"]) and (nf is None or int(j["n_steps"]) == nf)
        if j.get("role") == "fixed" or (j.get("role") == "chosen" and is_fixed and nf is not None):
            views["fixed"][m][seed] = reps
    out = dict(system=system, stage="smoke" if nf is None else "main", thresholds=thresholds(system, X),
               seeds=seeds, declared_failures=sorted(map(list, fail)), arms={}, speedup={},
               hardware=sorted({r["hardware"]["cpu_model"] for r in recs}) if recs else [])
    W_by = {}
    for view, arms in views.items():
        for m in methods(X):
            per = arms.get(m, {})
            missing = [s for s in seeds if s not in per and (m, s) not in fail]
            d = dict(n=len(per), missing=missing, failed=[s for s in seeds if s not in per and (m, s) in fail],
                     N=sorted({int(rr[0]["N"]) for rr in per.values()}), flagged={})
            for n in names:
                picks = {s: pick_replicate(per[s], f"W_{n}") for s in per}
                eps = {s: (_fixed_view_cpu(p[0], out_root, X) if view == "fixed" else p[0]["endpoints"])
                       for s, p in picks.items()}
                d["flagged"][n] = sorted(s for s, p in picks.items() if p[2])
                W_by[(view, m, n)] = (None if missing else
                                      [num(eps[s][f"W_{n}"]) if s in eps else math.inf for s in seeds])
                for key in (f"W_{n}", f"W_{n}_interp", f"force_evals_{n}"):
                    v = [num(eps[s][key]) if s in eps else math.inf for s in seeds if s in eps or (m, s) in fail]
                    d[key] = dict(median=quantile_inf(v, 50) if v else math.nan,
                                  q25=quantile_inf(v, 25) if v else math.nan,
                                  q75=quantile_inf(v, 75) if v else math.nan,
                                  reached=int(np.isfinite(v).sum()), n=len(v))
            whole = {s: pick_replicate(per[s], "whole_run")[0] for s in per}
            if view == "fixed":
                v = [num(r["endpoints"].get("Ibar_F_exp1")) for r in whole.values()]
                d["Ibar_F_exp1"] = dict(median=float(np.median(v)) if v else math.nan, n=len(v))
            if ws:
                v = [ws.get(r["key"], math.nan) for r in whole.values()]
                d["Ibar_F_wall"] = dict(median=float(np.nanmedian(v)) if v else math.nan, n=len(v))
            out["arms"].setdefault(m, {})[view] = d
    for view in views:
        for m in methods(X):
            if m == "abf":
                continue
            for n in names:
                a, b = W_by.get((view, m, n)), W_by.get((view, "abf", n))
                out["speedup"].setdefault(view, {}).setdefault(m, {})[n] = (
                    dict(status="incomplete") if a is None or b is None else speedup_paired(a, b))
    if write:
        C.write_json(os.path.join(out_root, system, "confirm", "summary.json"), out)
    return out


def law_summary(system, out_root=None, X=None, write=True):
    X = X or load_config()
    out_root = out_root or OUT_ROOT
    recs = load_records(system, "law", out_root)
    check_scored_thresholds(recs, system, X)
    margin = float(X["law"]["margin"])
    out = dict(system=system, rule=X["law"]["rule"], methods={}, flagged_seeds=0,
               flagged_doc="law runs are packed and untimed: no contention verdict")
    for m in X["law"]["methods"]:
        half = {h: [r for r in recs if r["method"] == m and r["job"].get("half") == h]
                for h in ("counter", "production")}
        res = dict(n={h: len(v) for h, v in half.items()})
        for metric in ("Ibar_F_exp1", "final_e_F"):
            a = [num(r["endpoints"].get(metric)) for r in half["counter"]]
            b = [num(r["endpoints"].get(metric)) for r in half["production"]]
            br = boot_ratio(a, b)
            br["consistent"] = bool(math.isfinite(br["lo"]) and br["lo"] >= 1 - margin and br["hi"] <= 1 + margin)
            try:
                from scipy.stats import ks_2samp
                fa, fb = np.asarray(a, float), np.asarray(b, float)
                br["ks"] = float(ks_2samp(fa[np.isfinite(fa)], fb[np.isfinite(fb)]).statistic)
            except Exception:  # noqa: BLE001
                br["ks"] = None
            res[metric] = br
        res["reached_mid"] = {h: int(sum(math.isfinite(num(r["endpoints"]["W_mid"])) for r in v))
                              for h, v in half.items()}
        out["methods"][m] = res
    if write:
        C.write_json(os.path.join(out_root, system, "law", "summary.json"), out)
    return out


# ================================================================================================ checks
def _load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def same_bits(a, b):
    """Bitwise equality: dtype, shape and bytes (gateway_parallel._diff_record's rule)."""
    a, b = np.asarray(a), np.asarray(b)
    return bool(a.dtype == b.dtype and a.shape == b.shape
                and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())


def check_scorer(system, paths=None):
    """Check (b): this layer's scorer on a saved pilot run == metrics.errors (max |difference| must be exactly 0)."""
    import metrics
    if paths is None:
        X = load_config()
        seed = int(scfg(system, X)["equal_check"]["seed"])
        paths = [os.path.join(PILOT_ROOT, system, pilot_cell(system, m)[0], f"s{seed}.npz")
                 for m in methods(X) if m != "smc"]
    out = []
    for p in paths:
        mine = scorer(system).errors(_load_npz(p))
        ref = metrics.errors(system, metrics.load(system, p))
        d = {k: float(np.max(np.abs(mine[k] - ref[k]))) for k in ("e_F", "e_Fp")}
        out.append(dict(path=p, n_saves=int(mine["e_F"].size), max_abs_diff=d,
                        bitwise=bool(np.array_equal(mine["e_F"], ref["e_F"]) and np.array_equal(mine["e_Fp"], ref["e_Fp"]))))
    return dict(system=system, passed=all(o["bitwise"] and o["max_abs_diff"]["e_F"] == 0.0 for o in out), runs=out)


def compare_pair(system, paths, ref_path):
    """One layer run (job_paths dict: npz, ef, json) vs a reference result file written by the engine (pilot
    record / cells.run): every science key of the layer's result (NON_SCIENCE excluded) must be in the reference and
    bitwise equal (dtype, shape, bytes); e_F of the layer's scorer must equal metrics.errors on the reference
    exactly; Experiment I's Ibar_F (when the run covers the window) must equal metrics.integrated on the reference."""
    import metrics
    mine = _load_npz(paths["npz"])
    ref = _load_npz(ref_path)
    science = sorted(k for k in mine if k not in NON_SCIENCE)
    keys = [k for k in science if k in ref]
    missing = [k for k in science if k not in ref]
    diff = [k for k in keys if not same_bits(mine[k], ref[k])]
    with np.load(paths["ef"]) as z:
        ef = np.asarray(z["e_F"])
    er = metrics.errors(system, metrics.load(system, ref_path))
    ef_ref = er["e_F"]
    dmax = float(np.max(np.abs(ef - ef_ref))) if ef.shape == ef_ref.shape else math.inf
    rec = C.read_json(paths["json"])
    out = dict(reference=os.path.relpath(ref_path, ROOT) if _under(ref_path, ROOT) else ref_path,
               keys_compared=keys, n_keys=len(keys), keys_missing_in_reference=missing, keys_differing=diff,
               reference_only_keys=sorted(k for k in ref if k not in mine and k not in NON_SCIENCE),
               n_saves=int(ef.size), e_F_max_abs_diff=dmax, e_F_bitwise=bool(np.array_equal(ef, ef_ref)),
               replacements=rec["counters"]["replacements"], opportunities=rec["counters"]["opportunities"],
               threads=rec["threads"], noise=rec["noise"])
    ib = (rec.get("endpoints") or {}).get("Ibar_F_exp1")
    if ib is not None:
        t0, T = metrics.window(system)
        ib_ref = metrics.integrated(er["t"], ef_ref, t0, T)
        out.update(Ibar_F_exp1=num(ib), Ibar_F_exp1_reference=ib_ref, Ibar_F_exp1_equal=bool(num(ib) == ib_ref))
    out["passed"] = bool((not diff) and (not missing) and len(keys) >= 10 and ef.shape == ef_ref.shape
                         and dmax == 0.0 and np.array_equal(ef, ef_ref) and out.get("Ibar_F_exp1_equal", True))
    return out


def check_equal(system, out_root=None, X=None, write=True, frozen_path=None):
    """Check (a): every replay-mode run of this layer vs its reference (pilot record; fresh Experiment I run for
    SMC-FR) on the shared result keys (bitwise) and on e_F (layer scorer vs metrics.errors on the reference)."""
    X = X or load_config()
    out_root = out_root or OUT_ROOT
    rep_jobs, ref_jobs = plan_equal(system, X, frozen_path)
    rows, ok = [], True
    for j in rep_jobs:
        p = job_paths(j, out_root)
        row = dict(method=j["method"], config=j["config"], seed=j["seed"], n_steps=j["n_steps"])
        if record_status(j, out_root, frozen_path) != "complete":
            row.update(passed=False, problem="layer run not complete")
            rows.append(row)
            ok = False
            continue
        if j["method"] == "smc":
            rj = next(r for r in ref_jobs if r["method"] == "smc")
            ref_path = job_paths(rj, out_root)["npz"]
        else:
            ref_path = os.path.join(PILOT_ROOT, j["system"], pilot_cell(system, j["method"])[0], f"s{j['seed']}.npz")
        if not os.path.exists(ref_path):
            row.update(passed=False, problem=f"reference {ref_path} missing")
            rows.append(row)
            ok = False
            continue
        row.update(compare_pair(system, p, ref_path))
        ok &= bool(row["passed"])
        rows.append(row)
    out = dict(system=system, passed=bool(ok and len(rows) == len(methods(X))), rows=rows,
               scorer_check=check_scorer(system))
    out["passed"] = bool(out["passed"] and out["scorer_check"]["passed"])
    if write:
        C.write_json(os.path.join(out_root, system, "equal", "check.json"), out)
    return out


def provisional_frozen(path, systems=SYSTEMS):
    """A provisional frozen file for the smoke from the final CPU decisions (freeze.frozen_table), gateway + LTA
    only; never written at results/paper_campaign/calibration/frozen.json."""
    import freeze
    if os.path.realpath(path) == os.path.realpath(CAL_FROZEN):
        raise WCError("the provisional frozen file must never be written at the calibration's frozen.json")
    fz, problems = freeze.frozen_table()
    bad = [p for p in problems if p.split()[0].rstrip(":") in systems]
    if bad:
        raise WCError(f"CPU decisions not final: {bad}")
    out = dict(generator="scripts/paper_campaign/wc_cpu.py provisional-frozen (freeze.frozen_table, gateway + LTA "
                         "only)", provisional=True, benchmarks={s: fz[s] for s in systems})
    C.write_json(path, out)
    return path


def warm(system, threads=2):
    """Compile every code path once (numba caches, gateway C kernel) at a tiny size, before concurrent children."""
    X = load_config()
    for m in methods(X):
        spec = expb_spec(system, m)
        n = 400 if system == "gateway" else 300
        g = np.array([n // 2, n], dtype=np.int64)
        cfg_over = {} if system == "gateway" else dict(warmup_steps=100, burn_in_steps=100, fr_start_steps=150)
        spec["engine_cfg"] = dict(spec["engine_cfg"], **cfg_over)
        if system == "gateway":
            spec["engine_cfg"]["fr_interval_t"] = 2.5e-4
        for noise in ("counter", "replay"):
            C.run_parallel(spec, m, 16, 1, n, g, threads, noise)
    print(f"warm {system} parallel done", flush=True)


def warm_serial(system):
    X = load_config()
    for m in methods(X):
        spec = expb_spec(system, m)
        n = 400 if system == "gateway" else 300
        if system == "lta":
            spec["engine_cfg"] = dict(spec["engine_cfg"], warmup_steps=100, burn_in_steps=100, fr_start_steps=150)
        C.run_serial(spec, m, 16, 1, n, np.array([n // 2, n], dtype=np.int64))
    print(f"warm {system} serial done", flush=True)


def smoke_report(out_root=None, X=None):
    """Facts for VALIDATION section 11: runs complete per kind, the equality checks, us per walker-step per method at
    the fixed N (fixed smoke, 16 threads) and the bench smoke's fastest implementations."""
    X = X or load_config()
    out_root = out_root or OUT_ROOT
    rep = dict(out_root=out_root, systems={})
    for s in SYSTEMS:
        d = dict()
        for k in KIND_DIRS:
            allj = [p for p in glob.glob(os.path.join(out_root, s, k, "*", "s*.json")) if not p.endswith("failed.json")]
            rs = [C.read_json(p) for p in allj]
            d[f"{k}_complete"] = sum(r.get("status") == "complete" for r in rs)
            d[f"{k}_failed"] = len(glob.glob(os.path.join(out_root, s, k, "*", "*.failed.json")))
            d[f"{k}_contention"] = dict(collections.Counter(r.get("contention_status", {}).get("whole_run")
                                                            for r in rs if r.get("status") == "complete"))
        fx = load_records(s, "fixed", out_root)
        per = {}
        for m in methods(X):
            rr = [r for r in fx if r["method"] == m and int(r.get("job", {}).get("replicate", 0)) == 0]
            if rr:
                per[m] = dict(n=len(rr), us_per_walker_step=[r["throughput"]["us_per_walker_step"] for r in rr],
                              us_per_walker_step_whole=[1e6 * r["throughput"]["s_per_walker_step_whole"] for r in rr],
                              measured_from_step=rr[0]["throughput"]["measured_from_step"], N=rr[0]["N"],
                              threads=rr[0]["threads"], n_steps=rr[0]["n_steps"],
                              warmup_s=[r["warmup_s"] for r in rr], start_overhead_s=[r["start_overhead_s"] for r in rr],
                              R=[r["counters"]["R"] for r in rr],
                              timer_split=rr[0]["timer_split"], peak_rss_mb=[r["peak_rss_mb"] for r in rr],
                              hardware=f"{rr[0]['hardware']['cpu_model']}, cpus {rr[0]['hardware']['pinned_cpus']} "
                                       f"on {rr[0]['hardware']['hostname']}")
        d["fixed_throughput"] = per
        bp = os.path.join(out_root, s, "bench", "summary.json")
        if os.path.exists(bp):
            b = C.read_json(bp)
            d["bench_fastest"] = b["fastest"]
            d["bench_table"] = [{k: r[k] for k in ("method", "N", "impl", "threads", "us_per_walker_step",
                                                   "wall_s_median")} for r in b["table"]]
        for name, rel in (("equal_check", "equal/check.json"), ("allocation", "pilot/allocation.json"),
                          ("law", "law/summary.json")):
            p = os.path.join(out_root, s, rel)
            if os.path.exists(p):
                d[name] = C.read_json(p)
        rep["systems"][s] = d
    C.write_json(os.path.join(out_root, "smoke_report.json"), rep)
    return rep


# ================================================================================================ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--frozen", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("what", choices=("fixed", "bench", "pilot", "confirm", "law", "equal"))
    p.add_argument("--system", choices=SYSTEMS, required=True)
    p.add_argument("--smoke", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--jobs", nargs="+", required=True)
    r.add_argument("--mode", choices=("timed", "packed"), default=None)
    r.add_argument("--cores", default=None, help="packed mode: cpu list")
    r.add_argument("--exclude-ccds", default="")
    r.add_argument("--no-topology-check", action="store_true")
    r.add_argument("--idle-max-wait", type=float, default=None, help="timed mode: override allocation.idle_max_wait_s")
    c = sub.add_parser("child")
    c.add_argument("--job", required=True)
    c.add_argument("--telemetry", default=None)
    c.add_argument("--hold", action="store_true")
    for name in ("summarize-bench", "decide-allocation", "law-summary", "check-equal", "check-scorer", "warm",
                 "warm-serial", "w-star", "summarize-confirm"):
        s = sub.add_parser(name)
        s.add_argument("--system", choices=SYSTEMS, required=True)
        if name == "warm":
            s.add_argument("--threads", type=int, default=2)
    pf = sub.add_parser("provisional-frozen")
    pf.add_argument("--out", required=True)
    sub.add_parser("topology")
    sub.add_parser("knob-check")
    sub.add_parser("smoke-report")
    rc_ = sub.add_parser("rescore-contention")
    rc_.add_argument("--out-name", default="contention_rescore.json")
    re_ = sub.add_parser("rescore-endpoints", help="re-score endpoints with the config's thresholds (no rerun)")
    re_.add_argument("--system", choices=SYSTEMS, required=True)
    re_.add_argument("--kind", choices=("fixed", "pilot", "confirm", "law", "equal"), required=True)
    re_.add_argument("--dry-run", action="store_true")
    re_.add_argument("--force", action="store_true", help="also records already scored with these thresholds")
    a = ap.parse_args(argv)
    out_root = os.path.abspath(a.out_root) if a.out_root else OUT_ROOT
    frozen = os.path.abspath(a.frozen) if a.frozen else None
    X = load_config()
    if a.cmd not in ("child", "warm", "warm-serial"):
        C.limit_driver_threads()          # driver / analysis: one thread for numpy / torch (before any torch import)
    if a.cmd == "plan":
        if a.what != "equal":
            probs = knob_check(a.system, frozen, X)
            if probs:
                raise WCError("; ".join(probs))
        tag = f"{a.system}_{a.what}" + ("_smoke" if a.smoke else "")
        if a.what == "fixed":
            write_jobs(tag, plan_fixed(a.system, X, a.smoke), out_root)
        elif a.what == "bench":
            write_jobs(tag, plan_bench(a.system, X, a.smoke), out_root)
        elif a.what == "pilot":
            write_jobs(tag, plan_pilot(a.system, X, a.smoke, out_root), out_root)
        elif a.what == "confirm":
            write_jobs(tag, plan_confirm(a.system, X, a.smoke, out_root), out_root)
        elif a.what == "law":
            write_jobs(tag, plan_law(a.system, X, a.smoke), out_root)
        else:
            rep, ref = plan_equal(a.system, X, frozen)
            write_jobs(tag, rep, out_root)
            write_jobs(tag + "_ref", ref, out_root)
        return 0
    if a.cmd == "run":
        jobs = read_jobs(a.jobs)
        modes = {j["mode"] for j in jobs}
        mode = a.mode or (modes.pop() if len(modes) == 1 else None)
        if mode is None:
            raise WCError(f"jobs of several modes {modes}: pass --mode")
        if mode == "packed":
            cores = A.parse_cpu_list(a.cores) if a.cores else sorted(os.sched_getaffinity(0))
            res = run_packed(jobs, cores, out_root, frozen, X=X)
        else:
            excl = [int(x) for x in a.exclude_ccds.split(",") if x.strip()]
            res = run_timed(jobs, out_root, frozen, X=X, exclude_ccds=excl, check_topology=not a.no_topology_check,
                            idle_max_wait_s=a.idle_max_wait)
        return 0 if res["failed"] == 0 else 1
    if a.cmd == "child":
        run_child(json.loads(a.job), out_root, a.telemetry, a.hold, frozen)
        return 0
    if a.cmd == "summarize-bench":
        s = summarize_bench(a.system, out_root, X)
        for m, d in s["fastest"].items():
            print(m, " ".join(f"N{N}:{v['impl'][:3]}{'' if v['impl'] == 'serial' else v['threads']}="
                              f"{v['us_per_walker_step']:.4f}us" for N, v in d.items()), flush=True)
        return 0
    if a.cmd == "decide-allocation":
        s = decide_allocation(a.system, out_root, X)
        for m, d in s["methods"].items():
            print(m, json.dumps(d.get("chosen")), d.get("decision", {}).get("identifiable"), flush=True)
        return 0
    if a.cmd == "w-star":
        s = w_star(a.system, out_root, X)
        print(f"W_STAR {a.system} {s['W_star_s']} s (argmin arm {s['argmin_arm']}; medians "
              f"{ {m: round(v['median_completion_wall_s'], 3) for m, v in s['arms'].items()} }; "
              f"{s.get('problem', 'ok')}; {s['hardware']})", flush=True)
        return 0 if math.isfinite(s["W_star_s"]) and "problem" not in s else 1
    if a.cmd == "summarize-confirm":
        s = summarize_confirm(a.system, out_root, X)
        for view, d in s["speedup"].items():
            for m, dd in d.items():
                print(f"SPEEDUP {a.system} {view} {m} vs abf " + " ".join(
                    f"{n}: {v.get('status') or (v['ratio'], v['lo'], v['hi'])}" for n, v in dd.items()), flush=True)
        return 0
    if a.cmd == "rescore-contention":
        s = rescore_contention(out_root, X, out_name=a.out_name)
        print(json.dumps(C.json_safe({k: v for k, v in s.items() if k != "runs"}), indent=1), flush=True)
        return 0
    if a.cmd == "rescore-endpoints":
        s = rescore_endpoints(a.system, a.kind, out_root, X, write=not a.dry_run, force=a.force)
        print(json.dumps(C.json_safe({k: v for k, v in s.items() if k != "keys"})), flush=True)
        return 0
    if a.cmd == "law-summary":
        print(json.dumps(C.json_safe(law_summary(a.system, out_root, X)), indent=1)[:4000], flush=True)
        return 0
    if a.cmd == "check-equal":
        s = check_equal(a.system, out_root, X, frozen_path=frozen)
        for row in s["rows"]:
            print(f"{a.system} {row['method']:9s} {'PASS' if row['passed'] else 'FAIL'} keys {row.get('n_keys')} "
                  f"differing {row.get('keys_differing')} missing {row.get('keys_missing_in_reference')} saves "
                  f"{row.get('n_saves')} e_F max|diff| {row.get('e_F_max_abs_diff')} replacements "
                  f"{row.get('replacements')} ref {row.get('reference')} {row.get('problem', '')}", flush=True)
        sc = s["scorer_check"]
        for o in sc["runs"]:
            print(f"{a.system} scorer {os.path.basename(os.path.dirname(o['path']))} saves {o['n_saves']} max|diff| "
                  f"{o['max_abs_diff']} bitwise {o['bitwise']}", flush=True)
        print(f"EQUAL_CHECK {a.system} {'PASSED' if s['passed'] else 'FAILED'}", flush=True)
        return 0 if s["passed"] else 1
    if a.cmd == "check-scorer":
        s = check_scorer(a.system)
        print(json.dumps(C.json_safe(s), indent=1), flush=True)
        return 0 if s["passed"] else 1
    if a.cmd == "warm":
        warm(a.system, a.threads)
        return 0
    if a.cmd == "warm-serial":
        warm_serial(a.system)
        return 0
    if a.cmd == "provisional-frozen":
        print(provisional_frozen(os.path.abspath(a.out)))
        return 0
    if a.cmd == "topology":
        topo = topology(X)
        print(json.dumps(topo, indent=1))
        print(f"TOPOLOGY {'MATCHES' if topo['matches_expected'] else 'DIFFERS'}", flush=True)
        return 0 if topo["matches_expected"] else 1
    if a.cmd == "knob-check":
        probs = [p for s in SYSTEMS for p in knob_check(s, frozen, X)]
        print("\n".join(probs) or "knobs: frozen == Experiment I for every arm")
        return 1 if probs else 0
    if a.cmd == "smoke-report":
        rep = smoke_report(out_root, X)
        print(json.dumps(C.json_safe(rep), indent=1)[:20000], flush=True)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
