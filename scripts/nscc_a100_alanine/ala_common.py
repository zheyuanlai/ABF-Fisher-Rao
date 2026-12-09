"""NSCC A100 alanine wall-clock study: common layer (ladder, jobs, paths, the run child, scoring, endpoints, hardware).

docs/nscc_a100/ALANINE_PREREGISTRATION.md, configs/nscc_a100_alanine/campaign.json.  A port of the Vanda A40 alanine
study (scripts/vanda_a40_alanine/, docs/vanda_a40/ALANINE_PREREGISTRATION.md) to one NVIDIA A100-40GB of NSCC ASPIRE2A,
with the same science: one walker-step budget B, a ladder of walker counts N with n_steps(N) = B / N, every run a fresh
process on one A100, the wall-clock stamped at every save, W = the wall time to persistent accuracy.  Every record
carries the hardware it ran on (GPU model / UUID / driver, host CPU model, cores of the PBS job, cores the run was
pinned to), and every table and figure states it, read from the records.  The system is Ace-Ala-Nme with xi = phi, the engine is
src/alanine/core1d_ala.py (torch, float64, CUDA-graph replay), and the three arms are its methods
    abf           histogram ABF (projected bias)
    fr            abf + the birth-death Fisher-Rao step     (engine method fr_uniform)
    smc           abf + the SMC-WFR step                    (engine method smc_uniform)
The engine configuration is read from configs/alanine_smc_wfr/alanine_smc_wfr.yaml (stage S_phi_smc_A, the confirmed
Stage C settings), never retyped; only n_replicas, n_steps, save_every, rng_seed and wall_cap_s change per job.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.append(_p)

VERSION = "nscc_a100_alanine/1"
CONFIG = os.path.join(ROOT, "configs", "nscc_a100_alanine", "campaign.json")
OUT_ROOT = os.environ.get("ALA_OUT_ROOT") or os.path.join(ROOT, "results", "nscc_a100_alanine")
REF = os.path.join(ROOT, "results", "alanine", "reference", "reference.npz")
ENGINE_YAML = os.path.join(ROOT, "configs", "alanine_smc_wfr", "alanine_smc_wfr.yaml")
ENGINE_STAGE = "S_phi_smc_A"
ENGINE_METHOD = {"abf": "abf", "fr": "fr_uniform", "smc": "smc_uniform"}
METHODS = ("abf", "fr", "smc")
LABEL = {"abf": "ABF", "fr": "ABF + birth-death", "smc": "ABF + SMC-WFR"}
THR_NAMES = ("loose", "mid", "strict")
ENGINE_SOURCES = ("src/alanine/core1d_ala.py", "src/alanine/core2d_ala.py", "src/alanine/forcefield.py",
                  "src/alanine/graphed.py", "src/alanine/dynamics.py", "src/alanine/cv2d.py", "src/alanine/system.py",
                  "src/alanine/basins.py", "src/alkanes/periodic.py", "src/alkanes/cv.py", "src/alkanes/core.py")
KEEP = ("pmf", "mean_force", "counts", "marg_hist", "kl_uniform", "basin_frac", "events_cum", "ess_age", "ess_perm",
        "wmax", "n_unique", "trust_frac", "temperature", "first_hit", "total_events", "final_pmf")


class ALAError(RuntimeError):
    pass


def load_config(path=None):
    with open(path or CONFIG) as fh:
        return json.load(fh)


def engine_base():
    """The engine keyword dict of the confirmed Stage C configuration (xi = phi), without the per-job fields."""
    import yaml
    with open(ENGINE_YAML) as fh:
        y = yaml.safe_load(fh)
    b = dict(y["base"])
    b.update(y["stages"][ENGINE_STAGE]["overrides"])
    for k in ("rng_seed", "n_steps", "n_replicas", "save_every", "store_accumulators"):
        b.pop(k, None)
    if b["cv"] != "phi":
        raise ALAError("the engine stage is not a phi stage")
    return b


def engine_cfg_digest():
    return hashlib.sha256(json.dumps(engine_base(), sort_keys=True).encode()).hexdigest()[:16]


def spec(cfg=None):
    X = cfg or load_config()
    s = dict(X["science"])
    s["dt"] = float(engine_base()["dt"])
    return s


def methods_for(N):
    return ("abf",) if int(N) == 1 else METHODS


def n_steps_for(S, N):
    B, N = int(S["B"]), int(N)
    if N < 1 or B % N:
        raise ALAError(f"budget {B} is not divisible by N {N}")
    return B // N


def save_every_for(S, N, n_steps=None):
    """Saves at equal walker-step intervals (n_saves over the budget, the same aggregate sampling between two saves at
    every rung), but never more than max_save_steps steps apart: the A40 study's Amendment 1, part of this design from
    the start, so that W is resolved to ~10 s of wall-clock at small N as well (it changes the rungs N <= 128)."""
    q = int(S["B"]) // int(S["n_saves"])
    if q % int(N):
        raise ALAError(f"save interval {q} walker-steps is not divisible by N {N}")
    se = q // int(N)
    cap = int(S.get("max_save_steps", 0))
    return min(se, cap) if cap > 0 else se


def bench_window(S, N):
    """(n_steps, save_every) of a throughput benchmark: bench_steps steps at every N (the per-step cost does not
    depend on the step index: every step runs the estimator update, and the selection arms meet bench_steps /
    fr_every opportunities), 10 saves; c_ss is the cost per step over the second half."""
    n = int(S["bench_steps"])
    return n, n // 10


def make_job(kind, method, N, seed, r=None, cfg=None):
    S = spec(cfg)
    N = int(N)
    if method not in METHODS:
        raise ALAError(f"method {method!r}")
    if N == 1 and method != "abf":
        raise ALAError("no selection arm at N = 1")
    if kind == "bench":
        n_steps, se = bench_window(S, N)
        cap = 0.0
    else:
        n_steps, se = n_steps_for(S, N), save_every_for(S, N)
        cap = float(S["wall_cap_s"])
    j = dict(kind=kind, method=method, N=N, seed=int(seed), n_steps=int(n_steps), save_every=int(se),
             wall_cap_s=cap, config=f"{method}{N}")
    if r is not None:
        j["r"] = int(r)
    return j


def job_key(job):
    return f"{job['kind']}/{job['config']}/s{job['seed']}" + (f"_r{job['r']}" if "r" in job else "")


def job_paths(job, out_root=OUT_ROOT):
    tag = f"s{job['seed']}" + (f"_r{job['r']}" if "r" in job else "")
    base = os.path.join(out_root, job["kind"], job["config"], tag)
    return dict(base=base, json=base + ".json", npz=base + ".npz", log=base + ".log")


def init_path(N, seed, out_root=OUT_ROOT):
    return os.path.join(out_root, "init", f"N{int(N)}", f"s{int(seed)}.npz")


def _sha(path):
    with open(os.path.join(ROOT, path), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def source_hashes():
    return {p: _sha(p) for p in ENGINE_SOURCES + ("scripts/nscc_a100_alanine/ala_common.py",)}


def job_signature(job):
    d = dict(version=VERSION, job={k: job[k] for k in sorted(job)}, engine_cfg=engine_cfg_digest(),
             sources=source_hashes(), science=spec())
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def record_status(job, out_root=OUT_ROOT):
    """'complete' iff the record exists, belongs to this job signature and its arrays are on disk."""
    p = job_paths(job, out_root)
    if not (os.path.exists(p["json"]) and os.path.exists(p["npz"])):
        return "missing"
    try:
        with open(p["json"]) as f:
            r = json.load(f)
    except Exception:  # noqa: BLE001
        return "missing"
    if r.get("status") != "complete":
        return r.get("status", "missing")
    return "complete" if r.get("signature") == job_signature(job) else "stale"


def num(x):
    """JSON number -> float ('inf' strings and None included)."""
    if x is None:
        return math.nan
    return float(x)


def jdump(obj, path):
    def enc(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=enc)
    os.replace(tmp, path)


# ================================================================================================ scoring
class Scorer:
    """e_F of the project's alanine studies (docs/ALANINE_BURNIN.md section 5): the equilibrium-weighted, aligned L2
    distance (kJ/mol) of the estimated F(phi) from the full phi marginal of the accepted 2-D reference, on the cells
    within 8 kT of the marginal's minimum."""

    def __init__(self):
        from alanine.core1d_ala import marginal_reference_1d
        from alanine.metrics_ala import build_masks
        refd = np.load(REF, allow_pickle=True)
        meta = json.loads(str(refd["meta"]))
        self.kT = float(meta["kT_kJ"])
        self.pack = build_masks(marginal_reference_1d(refd["F"], self.kT, 0), self.kT)
        w = self.pack["weights"]["equilibrium"]
        self.ok = (w > 0) & np.isfinite(self.pack["F"])
        self.w = w[self.ok] / w[self.ok].sum()
        self.Fref = self.pack["F"][self.ok]
        self.e_flat = float(self.e_F(np.zeros((1, self.pack["F"].size)))[0])

    def e_F(self, pmf):
        """pmf (..., n) -> (...) ; the engine's PMF is finite on every cell."""
        d = np.asarray(pmf, float)[..., self.ok] - self.Fref
        c = (d * self.w).sum(-1, keepdims=True)
        return np.sqrt(((d - c) ** 2 * self.w).sum(-1))


def persistent_index(e, thr):
    """First save index i with e[k] <= thr for every k >= i; -1 if the last save is above thr."""
    bad = np.flatnonzero(~(np.asarray(e, float) <= thr))
    i = 0 if bad.size == 0 else int(bad[-1]) + 1
    return i if i < len(e) else -1


def endpoints(wall, e, thresholds, start_overhead_s, init_wall_s):
    """W_<name> (engine's timed start), W_<name>_e2e (process launch) and W_<name>_full (launch + the measured cost of
    the run's initial ensemble) per threshold; censored = inf."""
    out = {}
    for name, thr in thresholds.items():
        i = persistent_index(e, float(thr))
        W = math.inf if i < 0 else float(wall[i])
        out[f"W_{name}"] = W
        out[f"W_{name}_e2e"] = W + start_overhead_s
        out[f"W_{name}_full"] = W + start_overhead_s + init_wall_s
        out[f"idx_{name}"] = int(i)
        out[f"censored_{name}"] = bool(i < 0)
    return out


# ================================================================================================ hardware
def git_commit():
    """The checked-out commit, read from .git directly (NSCC compute nodes have no git binary)."""
    if os.environ.get("ABFFR_GIT_COMMIT"):
        return os.environ["ABFFR_GIT_COMMIT"]
    g = os.path.join(ROOT, ".git")
    try:
        head = open(os.path.join(g, "HEAD")).read().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        p = os.path.join(g, ref)
        if os.path.exists(p):
            return open(p).read().strip()
        for ln in open(os.path.join(g, "packed-refs")):
            if ln.rstrip().endswith(" " + ref):
                return ln.split()[0]
    except OSError:
        pass
    return ""


def cpu_model():
    try:
        for ln in open("/proc/cpuinfo"):
            if ln.startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def _nvidia_smi(uuid):
    """driver, max SM clock, power limit and ECC of the GPU with this UUID ({} if nvidia-smi is unavailable)."""
    import subprocess
    q = "uuid,driver_version,clocks.max.sm,power.limit,ecc.mode.current,memory.total"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30).stdout
    except Exception:  # noqa: BLE001
        return {}
    for ln in out.splitlines():
        f = [x.strip() for x in ln.split(",")]
        if len(f) == 6 and (not uuid or f[0] == uuid):
            return dict(gpu_uuid=f[0], driver=f[1], sm_clock_max=f[2], power_limit=f[3], ecc=f[4], gpu_memory=f[5])
    return {}


def _physical_cores(cpus):
    """Number of distinct physical cores (package, core id) among the logical CPUs cpus; 0 if sysfs is unreadable."""
    seen = set()
    try:
        for c in cpus:
            t = f"/sys/devices/system/cpu/cpu{c}/topology/"
            seen.add((open(t + "physical_package_id").read().strip(), open(t + "core_id").read().strip()))
    except OSError:
        return 0
    return len(seen)


def cpu_slices(n):
    """Split this process's cpuset into n disjoint slices of whole physical cores (each core with its SMT siblings), for
    n runners in one multi-GPU PBS job: two runs never share a physical core.  Returns n comma-separated CPU lists."""
    cores = {}
    for c in sorted(os.sched_getaffinity(0)):
        t = f"/sys/devices/system/cpu/cpu{c}/topology/"
        try:
            key = (open(t + "physical_package_id").read().strip(), open(t + "core_id").read().strip())
        except OSError:
            key = ("?", str(c))
        cores.setdefault(key, []).append(c)
    phys = sorted(cores.values())
    k = len(phys) // int(n)
    if k < 2:
        raise ALAError(f"{len(phys)} physical cores cannot give {n} slices of >= 2 cores")
    return [",".join(str(c) for grp in phys[i * k:(i + 1) * k] for c in grp) for i in range(int(n))]


def hardware_facts():
    """What this process runs on: GPU (model, UUID, memory, SMs, driver), host CPU model, the cores of the PBS job and
    the cores this process is pinned to, torch's CPU threads.  job_ncpus is PBS's NCPUS (physical cores); the job's
    cpuset also holds their SMT siblings (job_logical_cpus = 2 x NCPUS on ASPIRE2A).  Stored in every record (user rule: every wall-clock
    number names its hardware)."""
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ALAError(f"expected exactly one visible CUDA device, saw {torch.cuda.device_count()}")
    p = torch.cuda.get_device_properties(0)
    uuid = str(getattr(p, "uuid", "") or "")
    uuid = uuid if not uuid or uuid.startswith("GPU-") else "GPU-" + uuid
    hw = dict(gpu=torch.cuda.get_device_name(0), gpu_uuid=uuid, gpu_mem_gib=round(p.total_memory / 2 ** 30, 2),
              gpu_sm_count=int(p.multi_processor_count), torch=torch.__version__, cuda=torch.version.cuda,
              cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
              cpu_model=cpu_model(), host=os.uname().nodename,
              job_ncpus=int(os.environ.get("NCPUS") or 0),
              job_logical_cpus=int(os.environ.get("ALA_JOB_LOGICAL_CPUS") or 0),
              pinned_cpus=sorted(os.sched_getaffinity(0)), n_pinned_cpus=len(os.sched_getaffinity(0)),
              n_pinned_physical_cores=_physical_cores(os.sched_getaffinity(0)),
              torch_cpu_threads=int(torch.get_num_threads()), pbs_jobid=os.environ.get("PBS_JOBID", ""),
              pbs_queue=os.environ.get("PBS_QUEUE", ""))
    hw.update({k: v for k, v in _nvidia_smi(uuid).items() if v})
    return hw


def hw_label(hw, short=False):
    """'NVIDIA A100-SXM4-40GB + 2 cores of AMD EPYC 7713 (16-core job)' from a record's hardware dict."""
    gpu = hw.get("gpu", "?")
    ncore = hw.get("n_pinned_physical_cores") or hw.get("n_pinned_cpus", "?")
    cpu = hw.get("cpu_model", "?").replace(" 64-Core Processor", "").replace("(R)", "").replace("(TM)", "")
    if short:
        return f"{gpu.replace('NVIDIA ', '')} + {ncore} host cores"
    return (f"{gpu} + {ncore} host cores of {cpu} "
            f"({hw.get('job_ncpus', '?')}-core PBS job)")


# ================================================================================================ the run child
def check_software(kind, cfg=None):
    """Benchmark and production runs must use the env frozen in campaign.json ('software': env name and torch version);
    development kinds (smoke, probe) are exempt.  Raises on a mismatch."""
    import torch
    sw = (cfg or load_config()).get("software")
    if kind not in ("bench", "prod", "init") or not sw:
        return
    env, tv = os.environ.get("ALA_ENV", ""), torch.__version__
    if env != sw["env"] or tv != sw["torch"]:
        raise ALAError(f"software mismatch: env {env!r} torch {tv} vs frozen env {sw['env']!r} torch {sw['torch']}")


def _device_facts():
    hw = hardware_facts()
    hw["env"] = os.environ.get("ALA_ENV", "")
    return dict(gpu=hw["gpu"], torch=hw["torch"], cuda=hw["cuda"], cuda_visible_devices=hw["cuda_visible_devices"],
                hardware=hw)


class _FF:
    """masses + forces view for init_c7eq (lets the equilibration use the CUDA-graph force)."""

    def __init__(self, tff, forces):
        self.masses, self.forces, self.n_atoms = tff.masses, forces, tff.n_atoms


def _physics(device, dtype, ref_meta):
    from alanine.forcefield import TorchFF, extract_parameters, parameter_hash
    from alanine.system import reference_minimum
    system, X0 = reference_minimum()
    P = extract_parameters(system)
    phash = parameter_hash(P)
    if phash != ref_meta["param_hash"]:
        raise ALAError(f"physics hash mismatch: run {phash} vs reference {ref_meta['param_hash']}")
    return TorchFF(P, device=device, dtype=dtype), X0, phash


def build_init(N, seed, out_root=OUT_ROOT):
    """The initial ensemble of (N, seed): N walkers thermalised independently for init_equil_ps in C7eq
    (scripts/run_alanine_study.init_c7eq, generator seed = the run seed).  Written once; its wall time is recorded so
    that the 'full' clock can charge it to every run that starts from it."""
    import torch
    from run_alanine_study import init_c7eq
    from alanine.basins import from_reference
    from alanine.graphed import GraphedForces
    path = init_path(N, seed, out_root)
    if os.path.exists(path):
        return path
    if os.path.abspath(out_root) == os.path.abspath(OUT_ROOT):
        check_software("init")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    facts = _device_facts()
    b = engine_base()
    dtype = torch.float64
    _, ref_meta = from_reference(REF)
    tff, X0, phash = _physics("cuda", dtype, ref_meta)
    t0 = time.perf_counter()
    ff = GraphedForces(tff, batch=int(N), device="cuda", dtype=dtype)
    init = init_c7eq(X0, _FF(tff, ff), 1, int(N), float(b["init_equil_ps"]), float(b["dt"]), float(b["gamma"]),
                     float(b["temperature"]), "cuda", dtype, seed=int(seed))
    x = init.cpu().numpy()
    wall = time.perf_counter() - t0
    if not np.isfinite(x).all():
        raise ALAError(f"non-finite initial ensemble N {N} seed {seed}")
    meta = dict(N=int(N), seed=int(seed), init="c7eq", init_equil_ps=float(b["init_equil_ps"]), dt=float(b["dt"]),
                gamma=float(b["gamma"]), temperature=float(b["temperature"]), param_hash=phash, init_wall_s=wall,
                **facts)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, init=x, meta=json.dumps(meta))
    os.replace(tmp, path)
    return path


def run_child(job, out_root=OUT_ROOT, launch_epoch=None):
    """Run one job in this (fresh) process and write its record."""
    launch_epoch = float(launch_epoch) if launch_epoch is not None else time.time()
    t_imp = time.time()
    import torch
    from alanine.basins import from_reference
    from alanine.core1d_ala import Ala1DSimConfig, BackboneCV1D, run_sampler_ala1d
    from alanine.dynamics import KB
    from alanine.graphed import GraphedCV, GraphedForces
    S = spec()
    check_software(job["kind"])
    paths = job_paths(job, out_root)
    os.makedirs(os.path.dirname(paths["base"]), exist_ok=True)
    sig = job_signature(job)
    facts = _device_facts()
    N, seed = int(job["N"]), int(job["seed"])
    dtype = torch.float64
    bm, ref_meta = from_reference(REF)
    tff, X0, phash = _physics("cuda", dtype, ref_meta)
    labels = bm.label_tensor(device="cuda")
    b = engine_base()
    b.update(n_replicas=N, n_steps=int(job["n_steps"]), save_every=int(job["save_every"]), rng_seed=seed,
             wall_cap_s=float(job["wall_cap_s"]), store_accumulators=False)
    keys = {f for f in Ala1DSimConfig.__dataclass_fields__}
    unknown = set(b) - keys - {"init_equil_ps"}
    if unknown:
        raise ALAError(f"engine keys not in Ala1DSimConfig: {sorted(unknown)}")
    sim = Ala1DSimConfig(**{k: v for k, v in b.items() if k in keys})
    cv = BackboneCV1D(sim.cv)
    ip = init_path(N, seed, out_root)
    if not os.path.exists(ip):
        raise ALAError(f"initial ensemble {ip} is missing (run the init stage first)")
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
    out = run_sampler_ala1d(ENGINE_METHOD[job["method"]], tff, cv_run, sim, [seed], init, labels, "cuda", dtype=dtype,
                            dump_dir=os.path.join(out_root, "_failures"), force_fn=force_fn, verbose=False)
    wall = np.asarray(out["wall_s_at_save"], float)
    steps = np.asarray(out["steps"], np.int64)
    pmf = np.asarray(out["pmf"], float)[:, 0]
    scorer = Scorer()
    e = scorer.e_F(pmf)
    so = float(out["timed_start_epoch"]) - launch_epoch
    half = len(steps) // 2
    c_ss = (wall[-1] - wall[half]) / max(int(steps[-1] - steps[half]), 1)
    rec = dict(status="complete", signature=sig, version=VERSION, job=job, key=job_key(job), **facts,
               git_commit=git_commit(), host=os.uname().nodename,
               pbs_jobid=os.environ.get("PBS_JOBID", ""),
               N=N, n_steps=int(job["n_steps"]), steps_done=int(out["steps_done"]), truncated=bool(out["truncated"]),
               T_N_ps=float(job["n_steps"]) * sim.dt, T_done_ps=float(out["steps_done"]) * sim.dt,
               save_step=steps, wall_s_at_save=wall, e_F=e, e_flat=scorer.e_flat,
               start_overhead_s=so, import_s=t_imp - launch_epoch, graph_capture_s=capture_s,
               init_wall_s=float(imeta["init_wall_s"]), wall_total_s=float(out["wall_seconds"]),
               ms_per_step=float(out["ms_per_step"]), c_ss_ms_per_step=1e3 * float(c_ss),
               c_ss_us_per_walker_step=1e6 * float(c_ss) / N, peak_cuda_gib=float(out["peak_cuda_gib"]),
               total_events=int(np.asarray(out["total_events"]).sum()), clip_fraction=float(out["clip_fraction"]),
               final_e_F=float(e[-1]), config_hash=out["config_hash"], param_hash=phash)
    if job["kind"] != "bench":
        rec["endpoints"] = endpoints(wall, e, S["thresholds"], so, float(imeta["init_wall_s"]))
    arrays = {k: np.asarray(out[k])[:, 0] if np.asarray(out[k]).ndim >= 2 and k not in ("first_hit", "final_pmf")
              else np.asarray(out[k]) for k in KEEP if k in out}
    tmp = paths["npz"] + ".tmp.npz"
    np.savez_compressed(tmp, save_step=steps, wall_s_at_save=wall, e_F=e, grid=np.asarray(out["grid"]), **arrays)
    os.replace(tmp, paths["npz"])
    jdump(rec, paths["json"])
    return rec


def summary_line(rec):
    j = rec["job"]
    ep = rec.get("endpoints", {})
    w = " ".join(f"W_{n}={ep[f'W_{n}']:.4g}" for n in THR_NAMES) if ep else ""
    return (f"DONE {rec['key']} steps {rec['steps_done']}/{rec['n_steps']}{' (capped)' if rec['truncated'] else ''} "
            f"wall {rec['wall_total_s']:.1f}s c_ss {rec['c_ss_ms_per_step']:.3f} ms/step "
            f"({rec['c_ss_us_per_walker_step']:.2f} us/walker-step) overhead {rec['start_overhead_s']:.1f}s "
            f"e_F {rec['final_e_F']:.3f} events {rec['total_events']} {w} "
            f"[{hw_label(rec.get('hardware', {}), short=True)} on {rec.get('host', '?')}]")
