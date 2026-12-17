#!/usr/bin/env python3
"""Paper campaign: the three-panel CONVERGENCE package (results/paper_campaign/convergence/), in the convention of
deliverables/UROPS_2026 (median + IQR across seeds at every saved checkpoint, 10 significant digits, per-seed CSVs as
the unit of inference, meta JSON, automated validation).

Stages (all write under results/paper_campaign/convergence/ of THIS tree; raw data are read, never written):
  export     PBS CPU job: reads the Experiment I production records (688 CPU npz, 48 alanine batch files) through the
             same scorers as Table 1 (analyze._cpu_task / analyze._ala_task -> metrics.run_summary,
             calibrate_alanine.summarise) and adds e_xi = ||p_hat_t - u||_L2 from the stored instantaneous histograms:
             panel (c) = binned Gaussian KDE at the benchmark's calibration anchor sigma0 (marginal.py, the same h
             for every arm); supplementary exi_hist (raw histogram, the definition until 2026-12-17) and
             exi_kde_lo / exi_kde_hi (2/3 and 4/3 sigma0).
             -> per_seed/, per_seed_supplementary/, meta/_export/<block>.json
  wallclock  Experiment II (light, re-runnable while the alanine confirmation runs): e_F against the timed wall clock
             and against force evaluations, per system and view.  -> wallclock/{per_seed,data,meta}/
  build      login node, from the CSVs and meta/_export only: quartile CSVs, meta/<bench>.json, figures,
             CONVERGENCE_SUMMARY.md, wallclock figures.
Validation: scripts/paper_campaign/validate_convergence.py (exit 1 on any FAIL).

  python scripts/paper_campaign/convergence.py export --data /scratch/users/nus/e1297740/ABF-Fisher-Rao --procs 16
  python scripts/paper_campaign/convergence.py wallclock --data /scratch/users/nus/e1297740/ABF-Fisher-Rao
  python scripts/paper_campaign/convergence.py build
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import platform
import socket
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
for _p in (os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts"), os.path.join(ROOT, "scripts", "equal_budget"),
           os.path.join(ROOT, "scripts", "paper_campaign")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MAIN_TREE = "/scratch/users/nus/e1297740/ABF-Fisher-Rao"
OUTC = os.environ.get("CONV_OUT") or os.path.join(ROOT, "results", "paper_campaign", "convergence")
D_DATA, D_SUPP = os.path.join(OUTC, "data"), os.path.join(OUTC, "data_supplementary")
D_SEED, D_SEED_SUPP = os.path.join(OUTC, "per_seed"), os.path.join(OUTC, "per_seed_supplementary")
D_META, D_EXPORT, D_FIG = os.path.join(OUTC, "meta"), os.path.join(OUTC, "meta", "_export"), os.path.join(OUTC, "figures")
D_WC = os.path.join(OUTC, "wallclock")
D_META_SUPP = os.path.join(D_META, "supplementary")
D_WC_SEED, D_WC_SEED_SUPP = os.path.join(D_WC, "per_seed"), os.path.join(D_WC, "per_seed_supplementary")
D_WC_DATA, D_WC_DATA_SUPP = os.path.join(D_WC, "data"), os.path.join(D_WC, "data_supplementary")
D_WC_META, D_WC_META_SUPP = os.path.join(D_WC, "meta"), os.path.join(D_WC, "meta", "supplementary")

ORDER = ("abf", "abf_w10", "laplacian", "linear", "fr", "smc")           # campaign method keys
ARM_ID = {"abf": "abf", "abf_w10": "abf_w10", "laplacian": "diffusion", "linear": "linear", "fr": "fr", "smc": "smc_fr"}
ARM_KEY = {v: k for k, v in ARM_ID.items()}
# ABF-w10 (ABF with a 10 ps ramp, alanine only) is a SECONDARY, supplementary configuration: an ABF hyperparameter,
# not a method.  It never enters a main CSV, figure or meta; its files carry the suffix _abf_w10 and live in the
# *_supplementary directories (user decision 2026-12-13).  Data and summaries are unchanged; only where it is shown.
W10 = "abf_w10"
MAIN_ORDER = tuple(a for a in ORDER if a != W10)
LABEL = {"abf": "ABF", "abf_w10": "ABF-w10", "laplacian": "ABF-Diffusion", "linear": "ABF-Linear", "fr": "ABF-FR",
         "smc": "ABF-SMC-FR"}
BLOCKS = {"gateway": ("cpu", "gateway"), "b2": ("cpu", "b2"), "lta": ("cpu", "lta"), "alanine_phi": ("ala", "phi"),
          "alanine_psi": ("ala", "psi"), "alanine_2d": ("ala", "2d"), "b2_leftwell": ("cpu", "b2"),
          "lta_r2": ("cpu", "lta")}
MAIN = ("gateway", "b2", "lta", "alanine_phi", "alanine_psi", "alanine_2d")
SUPP_BLOCKS = ("b2_leftwell", "lta_r2")
BID = {"gateway": "B1", "b2": "B2", "lta": "B3", "alanine_phi": "B4", "alanine_psi": "B5", "alanine_2d": "B6"}
PANEL = ("eF", "eFp", "exi")
# e_xi read-outs besides panel (c) (KDE at sigma0): the raw histogram and the KDE at 2/3 and 4/3 sigma0 (marginal.py)
EXI_SUPP = ("exi_hist", "exi_kde_lo", "exi_kde_hi")
SUPP_METRICS = {"gateway": ("tv", "eFp_stat") + EXI_SUPP, "b2": ("tv",) + EXI_SUPP, "lta": ("tv",) + EXI_SUPP,
                "b2_leftwell": ("tv",) + EXI_SUPP, "lta_r2": ("tv",) + EXI_SUPP,
                "alanine_phi": ("eF_u", "tv", "phi_pos") + EXI_SUPP, "alanine_psi": ("eF_u", "tv", "phi_pos") + EXI_SUPP,
                "alanine_2d": ("eF_u", "tv", "phi_pos") + EXI_SUPP}
ERROR_METRICS = ("eF", "eFp", "exi", "eF_u", "tv", "eFp_stat") + EXI_SUPP   # must be > 0 (log axes); phi_pos is a fraction
TWO_PI = 2.0 * math.pi
# panel (c) geometry per engine: (cells, cell width [area], |domain|, domain text, unit of e_xi)
GEOM = {"gateway": (180, 3.6 / 180, 3.6, "x in [-1.8, 1.8] (reflecting walls), 180 equal bins", "x^-1/2"),
        "b2": (120, 6.0 / 120, 6.0, "x in [-3, 3] (reflecting walls), 120 equal bins", "x^-1/2"),
        "lta": (180, TWO_PI / 180, TWO_PI, "periodic CV on the circle [-pi, pi), 180 equal bins", "rad^-1/2"),
        "phi": (97, TWO_PI / 97, TWO_PI, "phi on the circle [-pi, pi), 97 equal bins", "rad^-1/2"),
        "psi": (97, TWO_PI / 97, TWO_PI, "psi on the circle [-pi, pi), 97 equal bins", "rad^-1/2"),
        "2d": (97 * 97, (TWO_PI / 97) ** 2, TWO_PI ** 2, "(phi, psi) on the torus [-pi, pi)^2, 97 x 97 equal cells",
               "rad^-1")}
ALA_KNOBS = ("method", "fr_rate", "kde_bandwidth", "laplacian_scale", "smc_bins", "fr_every", "fr_start_steps",
             "fr_stop_steps", "max_event_fraction", "score_clip", "abf_warmup_steps", "abf_estimator", "abf_min_count",
             "abf_hist_levels", "abf_force_clip", "abf_bandwidth", "lineage_reset_steps", "kde_kernel", "n_replicas",
             "dt", "save_every", "n_steps", "temperature", "gamma", "init", "config_hash", "param_hash", "frozen_label")
CPU_PROV = ("git_commit", "engine_sha256", "benchmarks_sha256", "engine_method", "knobs", "kappa", "N", "n_steps",
            "numba_threads", "pbs_job", "cpu", "host", "wall_s", "finished_utc")


# ------------------------------------------------------------------------------------------------- small helpers
def fmt(v):
    v = float(v)
    if not math.isfinite(v):
        return "nan"
    return f"{v:.10g}"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def js(o):
    if isinstance(o, dict):
        return {str(k): js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [js(v) for v in o]
    if isinstance(o, np.ndarray):
        return js(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else ("inf" if f > 0 else ("-inf" if f < 0 else "nan"))
    return o


def jload(p):
    return json.load(open(p))


def jdump(o, p, indent=1):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(js(o), f, indent=indent)


def l2_uniform(counts, N, width, L):
    """||p - u||_{L2} per row: p = counts / (N width) (density on the full domain), u = 1 / L.  counts (..., K)."""
    p = np.asarray(counts, float) / (N * width)
    return np.sqrt((((p - 1.0 / L) ** 2) * width).sum(-1))


def exi_curves(engine, counts, exi_analyze, N, width, L):
    """Every e_xi read-out of one run (marginal.curves), checked against analyze.py's panel-(c) curve (same function)
    and against the independent raw-histogram formula l2_uniform (the pre-2026-12-17 definition)."""
    import marginal as MG
    out = MG.curves(engine, counts)
    d = float(np.max(np.abs(out["exi"] - np.asarray(exi_analyze, float))))
    if d > 1e-12:
        raise SystemExit(f"{engine}: e_xi (KDE) differs from analyze.py's by {d:.2e}")
    flat = counts.reshape(counts.shape[:-2] + (-1,)) if engine == "2d" else counts
    ref = l2_uniform(flat, N, width, L)
    dh = float(np.max(np.abs(out["exi_hist"] - ref) / ref))
    if dh > 1e-9:
        raise SystemExit(f"{engine}: e_xi histogram read-out differs from l2_uniform by {dh:.2e} (relative)")
    return out, dict(exi_vs_analyze_max_abs_dev=d, exi_hist_vs_l2_uniform_max_rel_dev=dh)


def multinomial_floor(N, K, width):
    """sqrt(E||p_hat - u||^2) for N independent exactly-uniform walkers on K equal cells: (1 - 1/K) / (N width)."""
    return math.sqrt((1.0 - 1.0 / K) / (N * width))


def quartiles(x):
    """(q25, median, q75) across seeds (axis 1), numpy's default linear percentile."""
    return np.percentile(np.asarray(x, float), [25.0, 50.0, 75.0], axis=1)


def seed_dir(block, m, arm):
    """The one routing rule for per-seed Experiment I files: main blocks' panel metrics of the five methods go to
    per_seed/; supplementary metrics, supplementary blocks and every ABF-w10 file go to per_seed_supplementary/."""
    return D_SEED if (block in MAIN and m in PANEL and arm != W10) else D_SEED_SUPP


def write_seed_csv(path, t, x, seeds, tname="t"):
    x = np.asarray(x, float)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(f"{tname}," + ",".join(f"seed_{s}" for s in seeds) + "\n")
        for i in range(len(t)):
            fh.write(fmt(t[i]) + "," + ",".join(fmt(v) for v in x[i]) + "\n")


def read_csv(path):
    with open(path) as fh:
        r = csv.reader(fh)
        head = next(r)
        rows = [[float(v) for v in row] for row in r]
    return head, np.asarray(rows, float)


def read_seed_csv(path):
    head, a = read_csv(path)
    return a[:, 0], a[:, 1:], [int(h.split("_", 1)[1]) for h in head[1:]]


def write_quartile_csv(path, t, arms, tname="t"):
    """arms: [(arm_id, (T, S) array)] -> t,<id>_median,<id>_q25,<id>_q75,..."""
    cols, data = [tname], [np.asarray(t, float)]
    for aid, x in arms:
        q25, med, q75 = quartiles(x)
        cols += [f"{aid}_median", f"{aid}_q25", f"{aid}_q75"]
        data += [med, q25, q75]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for i in range(len(data[0])):
            fh.write(",".join(fmt(c[i]) for c in data) + "\n")


def git_commit():
    import analyze as A
    return A._git_commit(ROOT)


# ================================================================================================= export (PBS)
_DATA = {}


def _init(data):
    import analyze as A
    A._init_worker(data)
    _DATA["data"] = data


def _cpu_job(args):
    block, bench, rp = args
    import analyze as A
    data = _DATA["data"]
    r = A._cpu_task((block, bench, rp))
    if r is None:
        return None
    npz = rp[:-5] + ".npz"
    with np.load(npz, allow_pickle=False) as z:
        h = np.asarray(z["hist_inst"], float)
        save_t = np.asarray(z["save_t"], float)
    K, w, L = GEOM[bench][:3]
    N = int(r["N"])
    tot = h.sum(1)
    if h.shape[1] != K or np.any(tot != N):
        raise SystemExit(f"{npz}: hist_inst {h.shape} / sums {np.unique(tot)} != ({K} bins, N {N})")
    if not np.array_equal(save_t, np.asarray(r["t"], float)):
        raise SystemExit(f"{npz}: save_t differs from the scorer's t")
    ex_, chk = exi_curves(bench, h, r["curves"]["exi"], N, w, L)
    cur = dict(eF=r["curves"]["e_F"], eFp=r["curves"]["e_Fp"], tv=r["curves"]["tv"], **ex_)
    if bench == "gateway":
        cur["eFp_stat"] = r["curves"]["e_Fp_stat"]
    rec = json.load(open(rp))
    prov = {k: rec.get(k) for k in CPU_PROV}
    prov.update(seed=int(r["seed"]), cell=r["cell"], npz=os.path.relpath(npz, data), npz_sha256=sha256_file(npz),
                record=os.path.relpath(rp, data))
    return dict(kind="cpu", block=block, bench=bench, arm=r["arm"], seeds=[int(r["seed"])], N=N, t=np.asarray(r["t"]),
                curves={k: np.asarray(v, float)[:, None] for k, v in cur.items()},
                summary={int(r["seed"]): r["summary"]}, prov=[prov], checks=dict(hist_sum_equals_N=True, **chk))


def _ala_job(args):
    cv, block, arm, path = args
    import analyze as A
    data = _DATA["data"]
    r = A._ala_task((cv, block, arm, path))
    with np.load(path, allow_pickle=True) as z:
        mh = np.asarray(z["marg_hist"], float)
        meta = json.loads(str(z["meta"]))
    N = int(r["N"])
    T, S = mh.shape[:2]
    c = np.rint(mh * N)
    dev = float(np.max(np.abs(mh * N - c)))
    flat = c.reshape(T, S, -1)
    K, w, L = GEOM[cv][:3]
    if flat.shape[-1] != K or dev > 0.05 or np.any(flat.sum(-1) != N):
        raise SystemExit(f"{path}: marg_hist is not N-walker counts / N (max dev {dev}, cells {flat.shape[-1]})")
    ex_, chk = exi_curves(cv, c, r["curves"]["exi"], N, w, L)
    cur = dict(eF=r["curves"]["e_F"], eFp=r["curves"]["e_Fp"], eF_u=r["curves"]["e_F_u"], tv=r["curves"]["tv"],
               phi_pos=r["curves"]["phi_pos"], **ex_)
    prov = dict(npz=os.path.relpath(path, data), npz_sha256=sha256_file(path), run_id=meta.get("run_id"),
                stage=meta.get("stage"), seeds=[int(s) for s in r["seeds"]], git=meta.get("git"),
                knobs={k: meta.get(k) for k in ALA_KNOBS if k in meta}, reference=meta.get("reference"),
                device=meta.get("device"), dtype=meta.get("dtype"), wall_seconds=meta.get("wall_seconds"),
                ms_per_step=meta.get("ms_per_step"))
    return dict(kind="ala", block=block, bench=block, arm=arm, seeds=[int(s) for s in r["seeds"]], N=N,
                t=np.asarray(r["t"]), curves={k: np.asarray(v, float) for k, v in cur.items()},
                summary={int(s): v for s, v in r["summary"].items()}, prov=[prov], floors=r["floors"],
                checks=dict(marg_hist_count_max_dev=dev, **chk))


def _expected(data, mini):
    import analyze as A
    cpu, ala, expected = A._tasks(data, mini)
    return cpu, ala, expected


def _floors(block, N, data):
    """Floors of the three panels (value, kind, source, drawn) from the scorers / references."""
    import metrics
    kind, cv = BLOCKS[block]
    eng = cv if kind == "ala" else cv
    K, w, L = GEOM[eng][:3]
    import marginal as MG
    fl = {m: [dict(v, label="iid-uniform level", kind=MG.DEF_LEVEL, drawn=True)] for m, v in MG.levels(eng, N).items()}
    fl["exi_hist"][0]["check_multinomial"] = multinomial_floor(N, K, w)
    fl["eF"], fl["eFp"] = [], []
    ref = {}
    if kind == "cpu":
        sc = metrics.scorer(cv)
        if cv == "gateway":
            ri = sc.reference_info
            fl["eFp"].append(dict(value=ri["zero_noise_floor"]["e_Fp"], label="within-bin floor",
                                  kind="HARD lower bound of e_F' (scorer: e_Fp^2 = e_Fp_stat^2 + floor^2 for every "
                                       "Gamma; within-bin variation of F'_ref, steep at the gate)", drawn=True))
            fl["eF"].append(dict(value=ri["zero_noise_floor"]["e_F"], label="zero-noise e_F", drawn=False,
                                 kind="e_F of the exact bin-averaged mean force (~0: analytic reference); not drawn"))
            ref = dict(path=ri["path"], sha256=ri["sha256"], kind="analytic F, F' (eqb_metrics.GatewayScorer)")
        elif cv == "lta":
            ri = sc.reference_info
            fl["eF"].append(dict(value=ri["F_ref_se_rms"], label="reference s.e. (RMS)", drawn=True,
                                 kind="RMS over the 180 bins of the exact-MC reference's standard error of F "
                                      "(indicative reference-noise level, not a hard bound)"))
            fl["eF"].append(dict(value=ri["zero_noise_floor"]["e_F"], label="zero-noise e_F", drawn=False,
                                 kind="e_F at Gamma = gamma_ref (mean-force vs density route consistency of the "
                                      "reference); NOT a lower bound (scorer: floor_is_lower_bound False); not drawn"))
            fl["eFp"].append(dict(value=ri["gamma_se_rms"], label="reference s.e. (RMS)", drawn=True,
                                  kind="RMS over the 180 bins of the reference mean force's standard error "
                                       "(indicative reference-noise level, not a hard bound)"))
            ref = dict(path=ri["path"], sha256=ri["sha256"], kind="exact Metropolis MC (eqb_metrics.LTAScorer, 150 K)")
        else:
            fl["eFp"].append(dict(value=sc.floor_eFp, label="piecewise-constant floor", drawn=True,
                                  kind="domain-RMS on [-2.5, 2.5] of (bin average of F'_ref) - F'_ref: the best "
                                       "piecewise-constant Gamma on the 120 bins (threewell_numba.Scorer.floor_eFp)"))
            fl["eF"].append(dict(value=sc.floor_eF, label="zero-noise e_F", drawn=False,
                                 kind="e_F of the exact bin-averaged F' integrated (Scorer.floor_eF); not a lower "
                                      "bound; not drawn"))
            ref = dict(path=None, sha256=None, kind="y-quadrature reference (src/threewell_numba.reference)")
    return fl, ref


def _alanine_floors(block, mf_floor, data, checks):
    """e_F reference-noise floors of the alanine read-out (eq-weighted aligned L2 on the 8 kT mask)."""
    import analyze as A
    cv = BLOCKS[block][1]
    R = A._ala_refs()
    refs = R["refs"]
    F, wE, _ = refs[cv]
    out = []
    pk = os.path.join(ROOT, "deliverables", "UROPS_2026_Alanine_CV", "data", "reference")
    if cv in ("phi", "psi"):
        r1 = jload(os.path.join(pk, "reference_1d.json"))
        p = r1["profiles"][cv]
        Fj, wj = np.asarray(p["F"], float), np.asarray(p["eq_weight"], float)
        mF = np.isfinite(F) & np.isfinite(Fj)
        dF = (F - Fj)[mF]
        a, b = wE / wE.sum(), wj / wj.sum()
        same_F = float(np.max(np.abs(dF - dF.mean()))) if dF.size else math.inf
        same_w = float(np.max(np.abs(a - b)))
        checks[f"reference_1d_{cv}_F_max_dev_after_shift"] = same_F
        checks[f"reference_1d_{cv}_eq_weight_max_dev"] = same_w
        checks[f"reference_1d_{cv}_mask_equal"] = bool(np.array_equal(wE > 0, np.asarray(p["mask8"], bool)))
        ok = same_F < 1e-9 and same_w < 1e-12 and checks[f"reference_1d_{cv}_mask_equal"]
        out.append(dict(value=float(p["eF_reference_noise_floor_median"]), label="reference noise", drawn=bool(ok),
                        kind="median over 200 bootstrap replicates of the reference of the aligned, equilibrium-"
                             "weighted L2 between replicate and point estimate (the 1-D marginal of the 2-D MBAR "
                             "reference, propagated replicate by replicate)",
                        source="deliverables/UROPS_2026_Alanine_CV/data/reference/reference_1d.json "
                               f"profiles.{cv}.eF_reference_noise_floor_median",
                        same_reference_and_weight_as_campaign=bool(ok)))
    else:
        se = np.loadtxt(os.path.join(pk, "reference_F2_se_kJ.csv"), delimiter=",")
        F2 = np.loadtxt(os.path.join(pk, "reference_F2_kJ.csv"), delimiter=",")
        m = np.isfinite(F2) & np.isfinite(F)
        d = (F2 - F)[m]
        checks["reference_F2_csv_max_dev_after_shift"] = float(np.max(np.abs(d - d.mean())))
        ok = (wE > 0) & np.isfinite(se)
        v = float(np.sqrt((se[ok] ** 2 * wE[ok]).sum() / wE[ok].sum()))
        checks["eF_floor_2d_recomputed"] = v
        checks["eF_floor_2d_documented"] = 0.559
        out.append(dict(value=v, label="reference noise", drawn=True,
                        kind="equilibrium-weighted RMS of the reference's copy-level bootstrap s.e. per cell on the "
                             "8 kT mask (analyze_alanine_histogram.error_series definition; documented 0.559 in "
                             "docs/ALANINE_HISTOGRAM_ABF.md)",
                        source="deliverables/UROPS_2026_Alanine_CV/data/reference/reference_F2_se_kJ.csv with the "
                               "campaign's equilibrium weight"))
    fl_p = [dict(value=mf_floor, label="reference noise", drawn=True,
                 kind="sqrt(sum_k w_k se_k^2): the campaign mean-force reference's standard error "
                      "(mean_force_ref.npz, frozen-bias runs) with the normalised equilibrium weight of the e_F' read-out")]
    return out, fl_p


def export(data, procs, commit, mini, only=None, ala_per_cv=0):
    import multiprocessing as mp
    import analyze as A
    t_start = time.time()
    _init(data)
    cpu, ala, expected = _expected(data, mini)
    if only:
        cpu = [x for x in cpu if x[0] in only]
        ala = [x for x in ala if x[1] in only]
    if ala_per_cv:
        keep = {}
        for x in ala:
            keep.setdefault(x[0], [])
            if len(keep[x[0]]) < ala_per_cv:
                keep[x[0]].append(x)
        ala = [x for v in keep.values() for x in v]
    print(f"convergence export: {len(cpu)} CPU runs, {len(ala)} alanine batch files, data {data}, procs {procs}",
          flush=True)
    ctx = mp.get_context("spawn")
    results = []
    with ctx.Pool(procs, initializer=_init, initargs=(data,)) as pool:
        jobs = [pool.apply_async(_ala_job, (x,)) for x in ala]
        jobs += [pool.apply_async(_cpu_job, (x,)) for x in cpu]
        for k, j in enumerate(jobs):
            results.append(j.get())
            if (k + 1) % 100 == 0 or k + 1 == len(jobs):
                print(f"  {k + 1}/{len(jobs)} done, {time.time() - t_start:.0f} s", flush=True)
    t_pool = time.time() - t_start
    blocks = {}
    for r in results:
        if r is None:
            continue
        b = blocks.setdefault(r["block"], dict(t=r["t"], N=r["N"], bench=r["bench"], arms={}, floors={}, checks={}))
        if not np.array_equal(b["t"], r["t"]):
            raise SystemExit(f"{r['block']}: save grids differ between runs")
        if b["N"] != r["N"]:
            raise SystemExit(f"{r['block']}: N differs between runs")
        a = b["arms"].setdefault(r["arm"], dict(cols={}, summary={}, prov=[]))
        for i, s in enumerate(r["seeds"]):
            if s in a["summary"]:
                raise SystemExit(f"{r['block']} {r['arm']}: seed {s} twice")
            a["summary"][s] = r["summary"][s]
            a["cols"][s] = {k: v[:, i] for k, v in r["curves"].items()}
        a["prov"] += r["prov"]
        if "floors" in r:
            b["floors"].update(r["floors"])
        for k, v in r["checks"].items():
            if k in ("marg_hist_count_max_dev", "exi_vs_analyze_max_abs_dev", "exi_hist_vs_l2_uniform_max_rel_dev"):
                b["checks"][k] = max(b["checks"].get(k, 0.0), v)
            else:
                b["checks"][k] = v
    import metrics
    for blk, b in sorted(blocks.items()):
        kind, cv = BLOCKS[blk]
        t = np.asarray(b["t"], float)
        for arm, a in b["arms"].items():
            seeds = sorted(a["cols"])
            if not mini and seeds != sorted(expected[blk]):
                raise SystemExit(f"{blk} {arm}: seeds {len(seeds)} != expected {len(expected[blk])}")
            a["seeds"] = seeds
            for m in a["cols"][seeds[0]]:
                x = np.stack([a["cols"][s][m] for s in seeds], axis=1)
                write_seed_csv(os.path.join(seed_dir(blk, m, arm), f"{blk}_{m}_{ARM_ID[arm]}.csv"), t, x, seeds)
        if kind == "cpu":
            fl, ref = _floors(blk, b["N"], data)
            t0, T = metrics.window(cv)
            units = dict(t="reduced time" if cv != "lta" else "engine time units (EM step h = 2e-4)",
                         eF={"gateway": "reduced energy (beta = 16)", "b2": "reduced energy (beta = 4)",
                             "lta": "kJ/mol"}[cv],
                         eFp={"gateway": "reduced force (energy per unit x)", "b2": "reduced force (energy per unit x)",
                              "lta": "kJ/mol/rad"}[cv], exi=GEOM[cv][4])
        else:
            fl, ref = _floors(blk, b["N"], data)
            eF_fl, eFp_fl = _alanine_floors(blk, b["floors"]["e_Fp"], data, b["checks"])
            fl["eF"], fl["eFp"] = eF_fl, eFp_fl
            t0, T = 1.0, 100.0
            R = A._ala_refs()
            refp = os.path.join(data, "results", "alanine", "reference", "reference.npz")
            mfp = os.path.join(data, "results", "paper_campaign", "alanine", "reference", "mean_force_ref.npz")
            ref = dict(path=os.path.relpath(refp, data), sha256=sha256_file(refp),
                       mean_force_path=os.path.relpath(mfp, data), mean_force_sha256=sha256_file(mfp),
                       kind="2-D umbrella / MBAR free energy (1-D: its marginal); mean force: campaign frozen-bias "
                            "reference (mean_force_ref.npz)")
            del R
            units = dict(t="ps", eF="kJ/mol", eFp="kJ/mol/rad", exi=GEOM[cv][4])
        win = (t >= t0 - 1e-12) & (t <= T + 1e-12)
        out = dict(block=blk, kind=kind, engine_key=cv, N=b["N"], t=[float(v) for v in t],
                   window=dict(t0=t0, T=T, first_save_in_window=float(t[win][0]), last_save_in_window=float(t[win][-1]),
                               n_saves_in_window=int(win.sum()),
                               rule="I_F = trapezoid of e_F over the saves with t0 <= t <= T, divided by (last - first "
                                    "save in that set) (metrics.integrated / calibrate_alanine._integ)"),
                   floors=fl, reference=ref, units=units, checks=b["checks"],
                   arms={arm: dict(seeds=a["seeds"], summary=a["summary"], prov=a["prov"]) for arm, a in b["arms"].items()},
                   generator=dict(script="scripts/paper_campaign/convergence.py export", commit=commit or git_commit(),
                                  data_root=data, host=socket.gethostname(), cpu=A._cpu_model(), procs=procs,
                                  pbs_job=os.environ.get("PBS_JOBID"), python=platform.python_version(),
                                  numpy=np.__version__, mini=mini, pool_wall_s=t_pool,
                                  started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start))))
        jdump(out, os.path.join(D_EXPORT, f"{blk}.json"))
        print(f"  {blk}: {len(b['arms'])} arms x {len(next(iter(b['arms'].values()))['seeds'])} seeds, "
              f"{t.size} saves, floors {[(k, round(v[0]['value'], 5)) for k, v in fl.items() if v]}", flush=True)
    print(f"CONVERGENCE_EXPORT_DONE {time.time() - t_start:.0f} s", flush=True)


# ===================================================================================== Experiment II (wall clock)
WC_SYSTEMS = ("gateway", "lta", "alanine_phi")


def _wc_cpu_runs(system, data):
    """{(view, arm): {seed: run}} with the view rule of wc_cpu.summarize_confirm / analyze._wc_cpu and the whole-run
    replicate (wc_cpu.pick_replicate(reps, 'whole_run'))."""
    import collections
    import wc_cpu as WC
    out_root = os.path.join(data, "results", "paper_campaign", "wallclock", "cpu")
    X = WC.load_config()
    S = WC.scfg(system, X)
    W_cap = float(S["pilot"]["W_cap_s"])
    recs = [r for r in WC.load_records(system, "confirm", out_root)
            if os.path.exists(WC.job_paths(r["job"], out_root)["ef"])]
    WC.check_scored_thresholds(recs, system, X)
    nf = int(S["n_steps_fixed"])
    views = {"fixed": collections.defaultdict(dict), "chosen": collections.defaultdict(dict)}
    for (m, N, cfg, seed), reps in WC.by_seed(recs).items():
        j = reps[0]["job"]
        if j.get("role") == "chosen":
            views["chosen"][m][seed] = reps
        is_fixed = int(N) == int(S["N_fixed"]) and j["impl"] == "parallel" and \
            int(j["threads"]) == int(S["threads_fixed"]) and int(j["n_steps"]) == nf
        if j.get("role") == "fixed" or (j.get("role") == "chosen" and is_fixed):
            views["fixed"][m][seed] = reps
    runs = {}
    for view, arms in views.items():
        for m, ss in arms.items():
            for s, reps in ss.items():
                rec, _v, flag = WC.pick_replicate(reps, "whole_run")
                p = WC.job_paths(rec["job"], out_root)["ef"]
                with np.load(p) as z:
                    a = {k: np.asarray(z[k]) for k in ("save_step", "wall_s_at_save", "e_F", "n_force_evals_at_save")}
                hw = rec["hardware"]
                runs.setdefault((view, m), {})[int(s)] = dict(
                    step=a["save_step"].astype(np.int64), wall=a["wall_s_at_save"].astype(float),
                    e=a["e_F"].astype(float), fe=a["n_force_evals_at_save"].astype(float),
                    e_flat=float(rec["endpoints"]["e_flat"]), N=int(rec["N"]), flagged=bool(flag),
                    replicate=int(rec["job"].get("replicate", 0)), threads=int(rec["job"]["threads"]),
                    impl=rec["job"]["impl"], key=rec["key"], role=rec["job"].get("role"),
                    W_censor_s=rec["endpoints"].get("W_censor_s"),
                    ef_npz=os.path.relpath(p, data), hardware=f"{hw['cpu_model']}, {hw['n_pinned']} pinned cores",
                    git_commit=rec.get("git_commit"), engine=str(rec.get("engine")),
                    force_evals_source="n_force_evals_at_save (engine counter, stored per save)")
    fail = WC.read_failures(os.path.join(out_root, system, "confirm", "failures.json"))
    info = dict(layer="cpu", W_cap_s=W_cap, N_fixed=int(S["N_fixed"]), threads_fixed=int(S["threads_fixed"]),
                n_steps_fixed=nf, thresholds=WC.thresholds(system, X), seeds=[int(s) for s in WC.seed_block(system, "confirm", X)],
                declared_failures=sorted([list(map(str, k)) for k in fail]) if fail else [],
                w_star=_jl(os.path.join(out_root, system, "fixed", "w_star.json")),
                summary=os.path.exists(os.path.join(out_root, system, "confirm", "summary.json")),
                n_records=len(recs), hardware=sorted({f"{r['hardware']['cpu_model']}" for r in recs}))
    return runs, info


def _jl(p):
    return json.load(open(p)) if os.path.exists(p) else {}


def _wc_alanine_runs(data):
    import collections
    import wc_alanine as WA
    out_root = os.path.join(data, "results", "paper_campaign", "wallclock", "alanine")
    X = WA.load_config()
    H = WA.horizon_cfg(X)
    jobs = [j for js_ in WA.plan_confirm(X, False, out_root).values() for j in js_ if j["kind"] == "confirm"]
    recs, missing = WA._records(jobs, out_root)
    WA.check_scored(recs, X)
    runs = collections.defaultdict(dict)
    for r in recs:
        role = r["job"]["role"]
        arr = r if "wall_s_at_save" in r else WA.load_arrays(r["job"], out_root)
        step = np.asarray(arr["save_step"], np.int64)
        N = int(r["N"])
        hw = r.get("hardware", {})
        base = dict(step=step, wall=np.asarray(arr["wall_s_at_save"], float), e=np.asarray(arr["e_F"], float),
                    fe=(N * step).astype(float), e_flat=float(r["e_flat"]), N=N, flagged=bool(WA._flag(r, X)),
                    key=r["key"], role=role, hardware=WA.AC.hw_label(hw),
                    hardware_details=f"{hw.get('gpu')}, torch {hw.get('torch')}, CUDA {hw.get('cuda')}, driver "
                                     f"{hw.get('driver')}, env {hw.get('env')}",
                    force_evals_source="N x save_step (derived: one force evaluation per walker per step)")
        if role in ("chosen", "shared"):
            ep = WA.alloc_view(r)
            runs[("chosen", r["arm"])][int(r["seed"])] = dict(base, W_censor_s=ep.get("W_censor_s"))
        if role in WA.FIXED_ROLES:
            ep = WA.fixed_view(r)
            runs[("fixed", r["arm"])][int(r["seed"])] = dict(base, W_censor_s=ep.get("W_censor_s"))
    seeds = [int(s) for s in WA.confirm_seeds(X, False)]
    info = dict(layer="alanine", W_cap_s=float(H["W_cap_s"]), N_fixed=int(H["N_fixed"]), n_steps_fixed=int(H["n_fixed"]),
                thresholds=WA.thresholds(X), seeds=seeds, n_records=len(recs), n_planned=len(jobs),
                n_missing_runs=len(missing), w_star=_jl(os.path.join(out_root, "confirm", "w_star.json")),
                summary=os.path.exists(os.path.join(out_root, "confirm", "summary.json")),
                hardware=sorted({WA.AC.hw_label(r.get("hardware", {})) for r in recs}))
    return dict(runs), info


def wallclock(data, commit):
    """Experiment II convergence: per system and view, e_F vs timed wall (zero-order hold on the Figure 5 grid) and
    e_F vs force evaluations (true saves)."""
    import analyze as A
    t_start = time.time()
    for system in WC_SYSTEMS:
        if system == "alanine_phi":
            runs, info = _wc_alanine_runs(data)
            scale, W_cap = "linear", info["W_cap_s"]
        else:
            runs, info = _wc_cpu_runs(system, data)
            scale, W_cap = "log", info["W_cap_s"]
        arms = [m for m in ORDER if any((v, m) in runs for v in ("fixed", "chosen"))]
        # the Figure 5 grid (analyze._wgrid over both views; chosen runs end at min(last save, W_cap))
        allr = []
        for (view, m), ss in runs.items():
            for s, r in ss.items():
                end = float(r["wall"][-1]) if view == "fixed" else min(float(r["wall"][-1]), W_cap)
                allr.append((r["wall"], r["e"], r["e_flat"], end))
        grid = A._wgrid(allr, scale)
        meta = dict(system=system, layer=info["layer"], scale=scale, info=info, views={}, generator=dict(
            script="scripts/paper_campaign/convergence.py wallclock", commit=commit or git_commit(), data_root=data,
            host=socket.gethostname(), started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start))))
        complete = True
        supp = {}
        for view in ("fixed", "chosen"):
            vmeta = dict(arms={})
            # wall-clock grid of this view: fixed up to the last fixed save of any run (hold after a run ends),
            # chosen up to W_cap (every chosen run continues past W_cap)
            ends = {m: {s: (float(r["wall"][-1]) if view == "fixed" else min(float(r["wall"][-1]), W_cap))
                        for s, r in runs.get((view, m), {}).items()} for m in arms}
            if view == "fixed":
                hi = max(max(e.values()) for e in ends.values() if e)
            else:
                hi = W_cap
            g = grid[grid <= hi * (1 + 1e-12)]
            qarms, fe_shared = [], None
            vsupp = dict(arms={})
            for m in arms:
                ss = runs.get((view, m), {})
                if not ss:
                    continue
                seeds = sorted(ss)
                if len(seeds) != len(info["seeds"]):
                    complete = False
                # raw per-save data (every save of the record): wide matrices when every seed has the same save
                # grid (all CPU runs), else one long file (seed, save_step, force_evals, wall_s, e_F) because the
                # capped alanine runs stop at different saves (wc_alanine.cap_prefix)
                nmin = min(ss[s]["step"].size for s in seeds)
                if any(not np.array_equal(ss[s]["step"][:nmin], ss[seeds[0]]["step"][:nmin]) or
                       not np.array_equal(ss[s]["fe"][:nmin], ss[seeds[0]]["fe"][:nmin]) for s in seeds):
                    raise SystemExit(f"{system} {view} {m}: save grids differ between seeds")
                same = all(ss[s]["step"].size == nmin for s in seeds)
                raw_n = nmin
                fe = ss[seeds[0]]["fe"][:raw_n]
                E = np.stack([ss[s]["e"][:raw_n] for s in seeds], 1)
                aid = ARM_ID[m]
                # ABF-w10 files go to the supplementary directories (never into a main CSV or meta)
                dseed = D_WC_SEED_SUPP if m == W10 else D_WC_SEED
                ddata = D_WC_DATA_SUPP if m == W10 else D_WC_DATA
                if same:
                    Wm = np.stack([ss[s]["wall"][:raw_n] for s in seeds], 1)
                    write_seed_csv(os.path.join(dseed, f"{system}_{view}_eF_{aid}.csv"), fe, E, seeds,
                                   "force_evals")
                    write_seed_csv(os.path.join(dseed, f"{system}_{view}_wall_{aid}.csv"), fe, Wm, seeds,
                                   "force_evals")
                    raw_files = [f"{system}_{view}_eF_{aid}.csv", f"{system}_{view}_wall_{aid}.csv"]
                else:
                    pr = os.path.join(dseed, f"{system}_{view}_raw_{aid}.csv")
                    os.makedirs(os.path.dirname(pr), exist_ok=True)
                    with open(pr, "w") as fh:
                        fh.write("seed,save_step,force_evals,wall_s,e_F\n")
                        for s in seeds:
                            r = ss[s]
                            for k in range(r["step"].size):
                                fh.write(f"{s},{int(r['step'][k])},{fmt(r['fe'][k])},{fmt(r['wall'][k])},{fmt(r['e'][k])}\n")
                    raw_files = [os.path.basename(pr)]
                # step-held e_F on the wall grid: the latest save with wall <= w; e_flat before the first save;
                # after a fixed run's last save its final e_F is held (the Ibar_F^wall convention, PREREG §6.3)
                V = np.empty((g.size, len(seeds)))
                for i, s in enumerate(seeds):
                    r = ss[s]
                    k = np.searchsorted(r["wall"], g, side="right") - 1
                    V[:, i] = np.where(k < 0, r["e_flat"], r["e"][np.clip(k, 0, None)])
                write_seed_csv(os.path.join(dseed, f"{system}_{view}_eF_wall_{aid}.csv"), g, V, seeds, "w")
                if m == W10:
                    write_quartile_csv(os.path.join(ddata, f"{system}_{view}_eF_vs_wall_{aid}.csv"), g, [(aid, V)], "w")
                else:
                    qarms.append((aid, V))
                # force-evaluation view: true saves; chosen view up to the last save every seed reached by W_cap
                if view == "chosen":
                    kcap = min(int(np.sum(ss[s]["wall"][:raw_n] <= W_cap)) for s in seeds)
                else:
                    kcap = raw_n
                (vsupp if m == W10 else vmeta)["arms"][aid] = dict(
                    method=m, N=sorted({ss[s]["N"] for s in seeds}), seeds=seeds, n=len(seeds),
                    n_saves=raw_n, n_saves_per_seed={s: int(ss[s]["step"].size) for s in seeds},
                    raw_format="wide" if same else "long", raw_files=raw_files,
                    n_saves_force_view=kcap, e_flat={s: ss[s]["e_flat"] for s in seeds},
                    end_wall_s={s: ends[m][s] for s in seeds}, w_end_min=min(ends[m].values()),
                    w_end_max=max(ends[m].values()), flagged=[s for s in seeds if ss[s]["flagged"]],
                    threads=sorted({ss[s].get("threads") for s in seeds if ss[s].get("threads") is not None}),
                    impl=sorted({ss[s].get("impl") for s in seeds if ss[s].get("impl") is not None}),
                    roles=sorted({ss[s]["role"] for s in seeds}), hardware=sorted({ss[s]["hardware"] for s in seeds}),
                    hardware_details=sorted({ss[s].get("hardware_details", "") for s in seeds} - {""}),
                    force_evals_source=ss[seeds[0]]["force_evals_source"],
                    records=sorted({ss[s]["key"] for s in seeds}))
                fq = os.path.join(ddata, f"{system}_{view}_eF_vs_force_{aid}.csv")
                write_quartile_csv(fq, fe[:kcap], [(aid, E[:kcap])], "force_evals")
            write_quartile_csv(os.path.join(D_WC_DATA, f"{system}_{view}_eF_vs_wall.csv"), g, qarms, "w")
            grid_meta = dict(grid_n=int(g.size), grid_first=float(g[0]), grid_last=float(g[-1]),
                             grid_rule=("Figure 5 grid (analyze._wgrid over both views and every confirmation arm: " +
                                        ("240 log-spaced points from 10^floor(log10(first save)) to the last end"
                                         if scale == "log" else "240 linear points from 0 to the last end") +
                                        f"), cut at {'the last fixed-view save' if view == 'fixed' else 'W_cap'}"))
            vmeta.update(grid_meta)
            meta["views"][view] = vmeta
            if vsupp["arms"]:
                vsupp.update(grid_meta)
                supp.setdefault("views", {})[view] = vsupp
        meta["complete"] = complete
        meta["provisional"] = not complete
        if supp.get("views"):
            # the main meta lists the five methods only; the full W* record (computed over every confirmation arm,
            # W* unchanged) goes with the strong-ABF configuration's views into the supplementary meta
            ws = meta["info"].get("w_star")
            if isinstance(ws, dict):
                meta["info"] = dict(meta["info"])
                meta["info"]["w_star"] = dict(
                    ws, arms={k: v for k, v in ws.get("arms", {}).items() if k != W10},
                    runs=[r for r in ws.get("runs", []) if r.get("arm") != W10],
                    note_main_view=("arms and runs listed for the five methods; W* itself is computed over every "
                                    "confirmation arm (unchanged; full record in the layer's w_star.json and in the "
                                    "supplementary meta)"))
            sm = dict(meta, views=supp["views"], info=info,
                      status=("SUPPLEMENTARY: strong-ABF configuration ABF-w10 (secondary, descriptive; an ABF "
                              "hyperparameter, not a method; every selection method uses the 5 ps ramp, so a "
                              "comparison with ABF-w10 changes two things at once)"))
            jdump(sm, os.path.join(D_WC_META_SUPP, f"{system}_{W10}.json"))
        jdump(meta, os.path.join(D_WC_META, f"{system}.json"))
        print(f"  wallclock {system}: complete {complete}, "
              + ", ".join(f"{v}: {len(m['arms'])} arms x {min(a['n'] for a in m['arms'].values())}-"
                          f"{max(a['n'] for a in m['arms'].values())} seeds"
                          for v, m in meta["views"].items() if m["arms"]), flush=True)
    print(f"CONVERGENCE_WALLCLOCK_DONE {time.time() - t_start:.1f} s", flush=True)


# ============================================================================================ build (login node)
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("export", "wallclock", "build"))
    ap.add_argument("--data", default=os.environ.get("PC_DATA_ROOT", MAIN_TREE))
    ap.add_argument("--procs", type=int, default=int(os.environ.get("NPROCS", "4")))
    ap.add_argument("--commit", default="")
    ap.add_argument("--mini", action="store_true", help="2 seeds per CPU arm, b0 alanine batches (testing only)")
    ap.add_argument("--only", default="", help="comma-separated blocks (testing only)")
    ap.add_argument("--ala-per-cv", type=int, default=0, help="alanine batch files per CV (testing only)")
    a = ap.parse_args()
    if a.stage == "export":
        export(a.data, a.procs, a.commit, a.mini, [b for b in a.only.split(",") if b], a.ala_per_cv)
    elif a.stage == "wallclock":
        wallclock(a.data, a.commit)
    else:
        import convergence_build as CB
        CB.build()


if __name__ == "__main__":
    main()
