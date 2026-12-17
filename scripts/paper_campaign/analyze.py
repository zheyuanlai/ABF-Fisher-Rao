#!/usr/bin/env python3
"""Phase 6, Experiment I: reduce the production and calibration records to small summaries for plot.py.

    python scripts/paper_campaign/analyze.py [--data DIR] [--procs 16] [--commit SHA] [--mini]
    python scripts/paper_campaign/analyze.py --wallclock [--data DIR]   # Experiment II only -> summaries/wallclock.json
                                                                        # (Figure 5, Table 4; login node, < 1 min)

Reads (read-only) under --data (default: the main working tree, which holds the gitignored raw npz):
  CPU      results/paper_campaign/prod/<block>/<cell>/s<seed>.{json,npz}, blocks gateway, b2, lta, b2_leftwell, lta_r2;
           every run through metrics.run_summary (the function collect.py uses), so I_F, e_F(T), R, ... are the
           Table 1 numbers exactly;
  alanine  results/paper_campaign/alanine/prod_<cv>_b<k>_<arm>/raw/*.npz through calibrate_alanine.summarise (also
           collect.py's), the reference results/alanine/reference/reference.npz and the mean-force reference
           results/paper_campaign/alanine/reference/mean_force_ref.npz;
  calibration  results/paper_campaign/calibration/*/decision.json (this tree: every pilot rung is summarised there).
Writes results/paper_campaign/summaries/ (this tree):
  per_seed.json      {block: {arm: {seed: scalars}}}: the run_summary / summarise fields plus mechanism scalars;
  curves.json        {block: t grid, window, floors, {arm: {metric: [q25, q50, q75] per save}}} over seeds;
  profiles.npz       free-energy estimates (aligned to the reference) at chosen times: the representative seed (the
                     lower median of I_F) and pointwise seed quartiles of the aligned error; alanine 2-D surfaces;
  geometry.npz       potentials, reference profiles and surfaces for Figure 1;
  mechanism.json     reference values of the mechanism diagnostics (targets, channel shares, hidden-phi masses);
  calibration.json   the pilot rung tables of every benchmark (Figure 6);
  verify.json        this reduction against results/paper_campaign/analysis/prod/table1.json (arm quartiles, median G);
  meta.json          provenance (commit, data root, host, CPU, timings) and the metric definitions.
Metric definitions: see DEFINITIONS below (also copied into meta.json).  --mini: 2 seeds per CPU arm and the b0
alanine batches only, for building plot.py against a schema-identical summary (never committed as a result).
Needs Python >= 3.12 (env ltafl: numpy, scipy, numba, torch CPU).  One process per run file (spawn pool).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import platform
import socket
import sys
import time
import warnings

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
OUT = os.path.join(ROOT, "results", "paper_campaign", "summaries")
CPU_BLOCKS = {"gateway": "gateway", "b2": "b2", "lta": "lta", "b2_leftwell": "b2", "lta_r2": "lta"}
ALA_CVS = ("phi", "psi", "2d")
ALA_ARMS = ("abf", "abf_w10", "fr", "linear", "laplacian", "smc")
ALA_METHOD = {"abf": "abf", "fr_uniform": "fr", "linear_uniform": "linear", "diffusion_uniform": "laplacian",
              "smc_uniform": "smc"}
ALA_SEED0 = {"phi": 9930000, "psi": 9931000, "2d": 9932000}
# far-state targets of the uniform reaction-coordinate marginal (eqb_metrics.FAR, frozen 2026-10-10)
FAR_TARGET = {"gateway": 0.361, "lta": 0.252}
TV_K = {"gateway": 18, "lta": 18, "b2": 12}          # coarse cells of the CPU marginal TV (10 production bins each)
PROFILE_T = {"gateway": (0.5, 1.0, 2.0, 4.0, 10.0, 40.0), "lta": (6.0, 12.0, 30.0, 60.0),
             "b2": (10.0, 25.0, 50.0, 100.0, 200.0), "alanine": (5.0, 10.0, 25.0, 50.0, 100.0)}
DT_ALA_PS = 1e-3                                      # alanine time step (ps): first_hit is in steps

DEFINITIONS = {
    "e_F": "free-energy error per save: gateway / LTA / B2 the accepted scorers of metrics.errors (gateway RMS on the "
           "151 eval nodes of [-1.5, 1.5] after centring; LTA RMS over 180 bins after removing the mean difference; "
           "B2 centred domain-RMS on [-2.5, 2.5]); alanine aligned L2 against the MBAR reference "
           "(calibrate_alanine._refs / summarise), equilibrium weight (8 kT mask) and, as e_F_u, uniform weight",
    "I_F": "(T - t0)^-1 int_t0^T e_F dt, trapezoid over the saves in the primary window (metrics.integrated / "
           "calibrate_alanine._integ): exactly the Table 1 statistic",
    "e_Fp": "mean-force error per save: gateway / LTA / B2 the scorers' e_F' (gateway function-space RMS with the "
            "hard within-bin floor 0.0323; LTA RMS of Gamma - gamma_ref over 180 bins; B2 domain-RMS of Gamma - "
            "F'_ref including the piecewise-constant floor); alanine 1-D: the engine's bin mean force (= cumulative "
            "acc_fs / acc_cs), centred, against the centred campaign reference mean force (mean_force_ref.npz, "
            "frozen-bias runs, window [10, 100] ps), RMS with the normalised equilibrium weight; alanine 2-D: the "
            "spectral gradient of the PMF estimate (the applied, projected field) against the campaign 2-D reference "
            "bin mean force, vector RMS with the normalised equilibrium weight on the 8 kT mask "
            "(analyze_alanine_burnin.errors, with the campaign references)",
    "e_Fp_stat": "gateway only: e_F' without its within-bin floor (eqb_metrics.GatewayScorer.stat_error), so "
                 "e_Fp^2 = e_Fp_stat^2 + 0.0323^2",
    "tv": "marginal diagnostic: total variation 0.5 sum_k |p_k - q_k| of the instantaneous walker histogram of xi on "
          "coarse cells against the uniform target (the selection target of every method): gateway, LTA 18 cells "
          "of 10 ABF bins, B2 12 cells of 10 bins (eqb_metrics.coarse_bins / tv_to_uniform; floor = exact E[TV] of "
          "N iid uniform draws, eqb_metrics.tv_floor); alanine 24 cells of ~15 deg (1-D) and 12 x 12 cells (2-D) "
          "(analyze_alanine_burnin.tv_uniform, floor by its normal approximation)",
    "exi": ("marginal error e_xi = ||p_hat_t - u||_L2 of the binned Gaussian KDE of the instantaneous walker histogram "
            "against the uniform target, evaluation bandwidth = the benchmark's calibration anchor sigma0 (gateway, B2, "
            "LTA 0.1; alanine 0.15 rad), the same for every arm; floor = its exact iid-uniform RMS "
            "(scripts/paper_campaign/marginal.py; reporting change of 2026-12-17, PREREGISTRATION §8 item 4)"),
    "representative seed": "per (block, arm) the seed whose I_F is the lower median (rank (n - 1) // 2 of n)",
    "aligned error profile D": "estimate minus reference after removing the scorer's own offset: gateway mean over "
                               "the eval nodes, LTA mean over bins, B2 domain mean, alanine equilibrium-weighted mean "
                               "over the 8 kT mask (NaN outside the mask)",
    "far fraction": "gateway: instantaneous fraction of walkers in the right well x > 0.5 (target 0.361 under the "
                    "uniform marginal); LTA: fraction in the window |z| < 1.5 A (target 0.252); establishment = "
                    "first save after which the fraction stays >= half the target (eqb_metrics' rule)",
    "barrier": "LTA: max - min of the free-energy estimate (eqb_metrics.lta_estimator) per save",
    "b2 channels": "B2: fractions of all walkers in the gate |x| <= 0.5 with y > 0.9 (upper channel) or y < 0.519 "
                   "(lower); share = upper / (upper + lower)",
    "hidden phi": "alanine: walker fraction with phi > 0 (phi run: marg_hist; psi run: joint_hist summed over psi; "
                  "2-D: marg_hist summed over psi); C7ax = the engine's basin_frac[..., 2]",
}


# ----------------------------------------------------------------------------------------------------------- helpers
def _git_commit(root=ROOT):
    """HEAD of this tree; a worktree's .git is a file pointing at its gitdir (no git binary on compute nodes)."""
    try:
        g = os.path.join(root, ".git")
        if os.path.isfile(g):
            g = open(g).read().split("gitdir:", 1)[1].strip()
        head = open(os.path.join(g, "HEAD")).read().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        for base in (g, os.path.normpath(os.path.join(g, "..", ".."))):
            p = os.path.join(base, ref)
            if os.path.exists(p):
                return open(p).read().strip()
            pr = os.path.join(base, "packed-refs")
            if os.path.exists(pr):
                for line in open(pr):
                    if line.strip().endswith(ref):
                        return line.split()[0]
    except (OSError, IndexError):
        pass
    return ""


def _cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _f(x):
    """JSON-safe float (inf / nan kept as strings so the file stays standard JSON)."""
    x = float(x)
    if math.isfinite(x):
        return x
    return "inf" if x > 0 else ("-inf" if x < 0 else "nan")


def _rs(a, sig=6):
    """A curve as a list rounded to `sig` significant digits (JSON)."""
    out = []
    for v in np.asarray(a, float).ravel():
        if not math.isfinite(v):
            out.append(_f(v))
        elif v == 0:
            out.append(0.0)
        else:
            out.append(float(f"{v:.{sig}g}"))
    return out


def _scal(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, (list, tuple)):
            out[k] = [_f(x) if isinstance(x, (float, np.floating)) else (int(x) if isinstance(x, (int, np.integer))
                                                                          else x) for x in v]
        elif isinstance(v, (bool, np.bool_)):
            out[k] = bool(v)
        elif isinstance(v, (int, np.integer)):
            out[k] = int(v)
        elif isinstance(v, (float, np.floating)):
            out[k] = _f(v)
        elif isinstance(v, str):
            out[k] = v
    return out


def _persistent_t(t, ok):
    import eqb_metrics as E
    i = E.persistent_first(ok)
    return float("inf") if i is None else float(t[i])


def _nearest(t, targets):
    idx = []
    for x in targets:
        k = int(np.argmin(np.abs(np.asarray(t) - x)))
        if abs(t[k] - x) > 1e-6 * max(1.0, abs(x)) + 1e-9:
            raise SystemExit(f"no save at t = {x} (nearest {t[k]})")
        idx.append(k)
    return idx


def _patch_alanine_reference(data):
    """The alanine MBAR reference is gitignored: point the historical loaders at the data tree's copy."""
    import analyze_alanine_1d as A1
    import analyze_alanine_histogram as AH
    ref = os.path.join(data, "results", "alanine", "reference", "reference.npz")
    if not os.path.exists(os.path.join(ROOT, "results", "alanine", "reference", "reference.npz")):
        A1.REF = AH.REF = ref
    return A1.REF


_W = {}


def _init_worker(data):
    _W["data"] = data
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


# ------------------------------------------------------------------------------------------------------- CPU runs
def _gateway_profiles(M, C, idx):
    """Aligned estimate and error profile of the accepted gateway scorer at the saves idx (its own read-out)."""
    import torch
    import metrics
    sa = metrics.scorer("gateway").sa
    Ms, Cs = M[idx], C[idx]
    e, _, _ = sa.est(Ms.shape[1], Ms.shape[0])
    e.M = torch.as_tensor(Ms, dtype=torch.float64)
    e.C = torch.as_tensor(Cs, dtype=torch.float64)
    B = e.pmf_profile(sa.idx0, e.bin_mean_force()).numpy().astype(float)
    em = sa.eval_mask.numpy().astype(bool)
    Fr = sa.F_ref.numpy()[0].astype(float)
    Bc = B - B[:, em].mean(1, keepdims=True)
    D = Bc - (Fr - Fr[em].mean())[None]
    return Bc, D


def _lta_profiles(res, idx):
    import eqb_metrics as E
    import metrics
    sc = metrics.scorer("lta")
    _, F, _ = E.lta_estimator(res["M_all"], res["C_all"], res["M_prod"], res["C_prod"])
    dF = F - sc.F_ref[None]
    c = dF.mean(1, keepdims=True)
    return F, (F - c)[idx], (dF - c)[idx]


def _b2_profiles(res, idx, sub=10):
    import metrics
    sc = metrics.scorer("b2")
    G = sc.gamma(np.asarray(res["M_all"], float)[idx], np.asarray(res["C_all"], float)[idx])
    Fe = np.concatenate([np.zeros((G.shape[0], 1)), np.cumsum(G * sc.delta, axis=1)], axis=1)
    Fh = np.stack([np.interp(sc.xe, sc.edges, Fe[s]) for s in range(G.shape[0])])
    Fc = Fh - Fh.mean(1, keepdims=True)
    D = Fc - (sc.F_ref - sc.F_ref.mean())[None]
    return Fc[:, ::sub], D[:, ::sub]


def _cpu_task(args):
    block, bench, rp = args
    import eqb_metrics as E
    import metrics
    rec = json.load(open(rp))
    if rec.get("status") != "done":
        return None
    j = rec["job"]
    s, res, e, c = metrics.run_summary(bench, rp[:-5] + ".npz")
    t = np.asarray(e["t"], float)
    N = int(c["N"])
    K = TV_K[bench]
    tv = E.tv_to_uniform(E.coarse_bins(np.asarray(res["hist_inst"], float), K))
    import marginal as MG
    exi = MG.l2_uniform(bench, np.asarray(res["hist_inst"], float), MG.sigma0(bench))
    curves = dict(e_F=e["e_F"], e_Fp=e["e_Fp"], tv=tv, exi=exi)
    sc = dict(s)
    idx = _nearest(t, PROFILE_T[bench])
    prof = {}
    if bench == "gateway":
        ee = metrics.scorer("gateway").errors(res)
        curves["e_Fp_stat"] = ee["e_Fp_stat"]
        rf = np.asarray(res["region_frac"], float)
        curves.update(far=rf[:, 2], gate=rf[:, 1], lr_transitions=np.asarray(res["events_cum"], float)[:, 0],
                      lineage_visited=np.asarray(res["lineage_visited"], float)[:, 0] / N)
        sc.update(t_establish=_persistent_t(t, rf[:, 2] >= 0.5 * FAR_TARGET["gateway"]),
                  transitions_lr=float(res["events_cum"][-1, 0]), transitions_rl=float(res["events_cum"][-1, 1]))
        sc["delay_establish"] = sc["t_establish"] - sc["first_arrival_t"]
        Bc, D = _gateway_profiles(np.asarray(res["M_all"], float), np.asarray(res["C_all"], float), idx)
        prof = dict(F=Bc, D=D)
        # self-check: the RMS of D on the eval nodes is the scorer's e_F
        em = metrics.scorer("gateway").sa.eval_mask.numpy().astype(bool)
        sc["check_profile_vs_e_F"] = float(np.max(np.abs(np.sqrt(np.mean(D[:, em] ** 2, 1)) - e["e_F"][idx])))
    elif bench == "lta":
        rf = np.asarray(res["region_frac"], float)
        F, Fa, D = _lta_profiles(res, idx)
        h = float(res["cfg"]["h"])
        curves.update(far=rf[:, 2], cage=rf[:, 0], barrier=F.max(1) - F.min(1),
                      translocations=np.asarray(res["events_translocations"], float),
                      window_crossings=np.asarray(res["events_window_crossings"], float))
        fw, fo = int(res["first_window_step"]), int(res["first_opposite_step"])
        sc.update(t_establish=_persistent_t(t, rf[:, 2] >= 0.5 * FAR_TARGET["lta"]),
                  first_window_t=fw * h if fw >= 0 else float("inf"),
                  first_opposite_t=fo * h if fo >= 0 else float("inf"),
                  barrier_T=float(F[-1].max() - F[-1].min()),
                  translocations_T=float(res["events_translocations"][-1]))
        prof = dict(F=Fa, D=D)
        sc["check_profile_vs_e_F"] = float(np.max(np.abs(np.sqrt(np.mean(D ** 2, 1)) - e["e_F"][idx])))
    else:
        for k in ("frac_upper", "frac_lower", "frac_gate", "frac_left", "frac_right"):
            curves[k] = np.asarray(res[k], float)
        tc = np.asarray(res["trans_cum"], float)
        curves.update(trans_upper=tc[:, 2], trans_lower=tc[:, 3])
        up, lo = curves["frac_upper"], curves["frac_lower"]
        with np.errstate(invalid="ignore", divide="ignore"):
            curves["upper_share"] = np.where(up + lo > 0, up / (up + lo), np.nan)
        m = t >= 100.0 - 1e-9
        sc.update(upper_share_late=float(np.nanmean(curves["upper_share"][m])),
                  frac_gate_late=float(np.mean(curves["frac_gate"][m])),
                  trans_upper_T=float(tc[-1, 2]), trans_lower_T=float(tc[-1, 3]))
        Fc, D = _b2_profiles(res, idx)
        prof = dict(F=Fc, D=D)
    sc["tv_T"] = float(tv[-1])
    return dict(kind="cpu", block=block, bench=bench, arm=j["method"], seed=int(j["seed"]),
                cell=os.path.basename(os.path.dirname(rp)), N=N, t=t, summary=_scal(sc),
                curves={k: np.asarray(v, float) for k, v in curves.items()}, prof=prof, prof_t=t[idx])


# --------------------------------------------------------------------------------------------------- alanine runs
_REFS = {}


def _ala_refs():
    if not _REFS:
        _patch_alanine_reference(_W.get("data", MAIN_TREE))
        import calibrate_alanine as CA
        refs, l2 = CA._refs()
        mf = np.load(os.path.join(_W.get("data", MAIN_TREE), "results", "paper_campaign", "alanine", "reference",
                                  "mean_force_ref.npz"))
        _REFS.update(refs=refs, l2=l2, mf={k: np.asarray(mf[k]) for k in mf.files})
    return _REFS


def _ala_mf_ref(cv, refs, mf):
    """(reference field(s), normalised equilibrium weight, floor) of the alanine mean-force error."""
    wE = np.asarray(refs[cv][1], float)
    ww = np.where(np.isfinite(wE), wE, 0.0)
    ww = ww / ww.sum()
    if cv == "2d":
        G = mf["2d_mean_force"].astype(float)                       # (97, 97, 2): components (phi, psi)
        se = mf["2d_se"].astype(float)
        if not np.all(np.isfinite(G[ww > 0])):
            raise SystemExit("2-D mean-force reference not finite on the equilibrium mask")
        floor = float(np.sqrt((ww * (se[..., 0] ** 2 + se[..., 1] ** 2)).sum()))
        return (np.where(np.isfinite(G[..., 0]), G[..., 0], 0.0), np.where(np.isfinite(G[..., 1]), G[..., 1], 0.0)), \
            ww, floor
    g = mf[f"{cv}_mean_force"].astype(float)
    g = g - g.mean()
    floor = float(np.sqrt((ww * mf[f"{cv}_se"].astype(float) ** 2).sum()))
    return g, ww, floor


def _spectral_grad(pmf):
    import torch
    from alkanes import poisson2d as ps
    n = pmf.shape[-1]
    dz = 2 * math.pi / n
    s1, s2 = ps.spectral_gradient(torch.as_tensor(np.asarray(pmf, float)), dz, dz)
    return s1.numpy(), s2.numpy()


def _ala_mf_error(cv, d, pmf, refs, mf):
    """(e_F' per save and seed, reference floor, the same at the last save with the two 2-D components swapped:
    an orientation check that must be much larger than the true error)."""
    G, ww, floor = _ala_mf_ref(cv, refs, mf)
    if cv == "2d":
        s1, s2 = _spectral_grad(pmf)
        e = np.sqrt((ww * ((s1 - G[0]) ** 2 + (s2 - G[1]) ** 2)).sum((-2, -1)))
        sw = np.sqrt((ww * ((s2[-1] - G[0]) ** 2 + (s1[-1] - G[1]) ** 2)).sum((-2, -1)))
        return e, floor, sw
    mfa = np.asarray(d["mean_force"], float)
    mfa = mfa - mfa.mean(-1, keepdims=True)
    return np.sqrt((ww * (mfa - G) ** 2).sum(-1)), floor, None


def _align(pmf, F, w):
    """(estimate - c, D = estimate - F - c) with c the w-weighted mean difference over w > 0 (NaN outside)."""
    ok = (w > 0) & np.isfinite(F)
    d = pmf - np.where(np.isfinite(F), F, 0.0)
    ww = np.where(ok, w, 0.0)
    ax = tuple(range(-F.ndim, 0))
    c = (d * ww).sum(ax, keepdims=True) / ww.sum()
    return pmf - c, np.where(ok, d - c, np.nan)


def _ala_task(args):
    cv, block, arm, path = args
    import analyze_alanine_burnin as AB
    import calibrate_alanine as CA
    R = _ala_refs()
    refs, l2, mf = R["refs"], R["l2"], R["mf"]
    per, meta = CA.summarise(path, refs[cv], l2)
    m = ALA_METHOD.get(meta["method"], meta["method"])
    if m != (arm if arm != "abf_w10" else "abf") or (arm == "abf_w10") != (int(meta["abf_warmup_steps"]) == 10000):
        raise SystemExit(f"{path}: engine method {meta['method']} / warm-up {meta['abf_warmup_steps']} != arm {arm}")
    d = np.load(path, allow_pickle=True)
    t = np.asarray(d["times"], float)
    seeds = [int(s) for s in np.asarray(d["seeds"]).tolist()]
    N = int(meta["n_replicas"])
    F, wE, wU = refs[cv]
    pmf = np.asarray(d["pmf"], float)                                # (S, R, n[, n])
    eE, eU = l2(pmf, F, wE), l2(pmf, F, wU)
    eFp, mf_floor, swapped = _ala_mf_error(cv, d, pmf, refs, mf)
    two = cv == "2d"
    mh = np.asarray(d["marg_hist"], float)
    tv, tv_floor = AB.tv_uniform(mh, two, N)
    import marginal as MG
    exi = MG.l2_uniform(cv, np.rint(mh * N), MG.sigma0(cv))          # marg_hist = counts / N (float32)
    grid = np.asarray(d["grid"], float)
    pos = grid > 0
    if cv == "phi":
        hid = mh[..., pos].sum(-1) / mh.sum(-1)
    elif cv == "psi":
        jh = np.asarray(d["joint_hist"], float)                       # (S, R, phi, psi)
        hid = jh[:, :, pos, :].sum((-1, -2)) / jh.sum((-1, -2))
        del jh
    else:
        hid = mh[:, :, pos, :].sum((-1, -2)) / mh.sum((-1, -2))
    bf = np.asarray(d["basin_frac"], float)
    curves = dict(e_F=eE, e_F_u=eU, e_Fp=eFp, tv=tv, exi=exi, phi_pos=hid, c7ax=bf[..., 2], c5=bf[..., 1], c7eq=bf[..., 0],
                  ess_age=np.asarray(d["ess_age"], float), wmax_age=np.asarray(d["wmax_age"], float),
                  turnover=np.asarray(d["events_cum"], float) / N, kl_uniform=np.asarray(d["kl_uniform"], float))
    idx = _nearest(t, PROFILE_T["alanine"])
    Fa, D = _align(pmf[idx], F, wE)                                   # (k, R, n[, n])
    fh = np.asarray(d["first_hit"])[:, 2]
    mwin = (t >= 1.0 - 1e-9) & (t <= 100.0 + 1e-9)
    out = dict(kind="ala", block=f"alanine_{cv}", bench=f"alanine_{cv}", arm=arm, seeds=seeds, N=N, t=t,
               curves={k: np.asarray(v, float) for k, v in curves.items()},
               prof=dict(F=Fa.astype(np.float32 if two else float), D=D.astype(np.float32 if two else float)),
               prof_t=t[idx], floors=dict(tv=tv_floor, e_Fp=mf_floor, exi=MG.iid_level(cv, MG.sigma0(cv), N)),
               summary={})
    for r, s in enumerate(seeds):
        v = dict(per[s])
        v.update(I_Fp=float(np.trapezoid(eFp[mwin, r], t[mwin]) / (t[mwin][-1] - t[mwin][0])), e_Fp_T=float(eFp[-1, r]),
                 e_F_u_T=float(eU[-1, r]), tv_T=float(tv[-1, r]), phi_pos_T=float(hid[-1, r]),
                 phi_pos_mean=float(np.trapezoid(hid[mwin, r], t[mwin]) / (t[mwin][-1] - t[mwin][0])),
                 c7ax_T=float(bf[-1, r, 2]), first_hit_c7ax_ps=float(fh[r]) * DT_ALA_PS if fh[r] >= 0 else float("inf"),
                 turnover_T=float(curves["turnover"][-1, r]))
        if swapped is not None:
            v["check_mf_swapped_T"] = float(swapped[r])
        out["summary"][s] = _scal(v)
    return out


# ----------------------------------------------------------------------------------------------------- geometry
def _geometry(data):
    """Figure 1 arrays: potentials, reference profiles and surfaces; mechanism reference values."""
    import cells
    B = cells.benchmarks()
    geo, ref = {}, {}
    # B1 gateway: V = H (x^2 - 1)^2 + omega(x)^2 y^2 / 2, omega = w_out + (w_in - w_out) exp(-x^2 / (2 s^2))
    g = B["gateway"]["engine_cfg"]
    x = np.linspace(-1.8, 1.8, 361)
    y = np.linspace(-1.0, 1.0, 161)
    om = g["omega_out"] + (g["omega_in"] - g["omega_out"]) * np.exp(-x ** 2 / (2 * g["s"] ** 2))
    geo.update({"gateway/x": x, "gateway/y": y, "gateway/omega": om,
                "gateway/V": g["H"] * (x[None, :] ** 2 - 1) ** 2 + 0.5 * om[None, :] ** 2 * y[:, None] ** 2})
    z = np.load(os.path.join(ROOT, "results", "equal_budget_v2", "references", "gateway_reference.npz"))
    geo.update({"gateway/x_ref": z["x_grid"], "gateway/F_ref": z["F_ref"], "gateway/eval_mask": z["eval_mask"],
                "gateway/Fp_ref": z["Fp_ref"]})
    ref["gateway"] = dict(beta=g["beta"], far_target=FAR_TARGET["gateway"], far="right well x > 0.5")
    # B2 three-well bi-channel
    import threewell_numba as TW
    xb = np.linspace(TW.XMIN, TW.XMAX, 301)
    yb = np.linspace(TW.YMIN, TW.YMAX, 301)
    Vv = np.vectorize(TW.V)
    geo.update({"b2/x": xb, "b2/y": yb, "b2/V": Vv(xb[None, :], yb[:, None])})
    beta = float(B["b2"]["engine_cfg"]["beta"])
    xg, Fb, Fpb, pb = TW.reference(beta, nx=1201, ny=1201)
    geo.update({"b2/x_ref": xg, "b2/F_ref": Fb, "b2/Fp_ref": Fpb})
    geo["b2/stationary"] = np.array([[-1.048, -0.042], [1.048, -0.042], [0.0, 1.537], [0.0, -0.316], [-0.617, 1.103],
                                     [0.617, 1.103], [0.0, 0.519]])
    # equilibrium channel shares in the gate |x| <= 0.5: p(y | x) prop. exp(-beta V), averaged over x uniformly (the
    # flat x marginal of a converged xi-only bias) and Boltzmann-weighted (no bias)
    xs = np.linspace(-0.5, 0.5, 401)
    ys = np.linspace(TW.YMIN, TW.YMAX, 3001)
    Vg = Vv(xs[None, :], ys[:, None])
    P = np.exp(-beta * (Vg - Vg.min()))
    Zx = np.trapezoid(P, ys, axis=0)
    up = np.trapezoid(np.where(ys[:, None] > 0.9, P, 0.0), ys, axis=0) / Zx
    lo = np.trapezoid(np.where(ys[:, None] < TW.Y_CHANNEL, P, 0.0), ys, axis=0) / Zx
    flat = dict(upper=float(np.mean(up)), lower=float(np.mean(lo)))
    wb = Zx / Zx.sum()
    boltz = dict(upper=float((wb * up).sum()), lower=float((wb * lo).sum()))
    ref["b2"] = dict(beta=beta, gate_fraction_flat=1.0 / 6.0,
                     channel_given_gate_flat=dict(flat, share=flat["upper"] / (flat["upper"] + flat["lower"])),
                     channel_given_gate_boltzmann=dict(boltz, share=boltz["upper"] / (boltz["upper"] + boltz["lower"])),
                     frac_upper_flat=flat["upper"] / 6.0, frac_lower_flat=flat["lower"] / 6.0)
    # B3 LTA: framework, reference profile
    fw = np.load(os.path.join(data, "cache", "lta", "framework.npz"), allow_pickle=True)
    z = np.load(os.path.join(ROOT, "results", "equal_budget_v2", "references", "lta_T150_reference.npz"))
    geo.update({"lta/pos": fw["pos"], "lta/kind": np.asarray(fw["kind"]).astype(str), "lta/a": fw["a_pseudo"],
                "lta/box": fw["box"], "lta/grid_phi": z["grid_phi"], "lta/F_ref": z["F_ref"],
                "lta/F_ref_se": z["F_ref_se"]})
    ref["lta"] = dict(far_target=FAR_TARGET["lta"], far="window |z| < 1.5 A", a=float(fw["a_pseudo"]),
                      barrier_ref=float(z["F_ref"].max() - z["F_ref"].min()), units="kJ/mol")
    # alanine: MBAR (phi, psi) surface, 1-D marginals, basins, hidden-phi reference masses
    R = _ala_refs()
    refs = R["refs"]
    import analyze_alanine_1d as A1
    a1 = A1.references()
    F2, kT = a1["F2"], a1["kT"]
    grid = a1["grid"]
    geo.update({"alanine/grid": grid, "alanine/F2": F2, "alanine/F_phi": refs["phi"][0], "alanine/F_psi": refs["psi"][0],
                "alanine/w_phi": refs["phi"][1], "alanine/w_psi": refs["psi"][1], "alanine/w_2d": refs["2d"][1],
                "alanine/F2_masked": refs["2d"][0]})
    for k, v in R["mf"].items():
        geo[f"alanine/mf_{k}"] = v
    fin = np.isfinite(F2)
    P2 = np.where(fin, np.exp(-(np.where(fin, F2, 0.0) - np.nanmin(F2[fin])) / kT), 0.0)
    pos = grid > 0
    cond_phi_given_psi = P2[pos, :].sum(0) / P2.sum(0)                     # P(phi > 0 | psi)
    summ = json.load(open(os.path.join(data, "results", "paper_campaign", "alanine", "reference", "summary.json")))
    rpsi = [r for r in summ["references"] if r["stage"] == "ref_psi"][0]
    ref["alanine"] = dict(kT=kT, phi_pos_boltzmann=float(P2[pos].sum() / P2.sum()),
                          phi_pos_flat_phi=float(pos.mean()),
                          phi_pos_flat_psi=float(cond_phi_given_psi.mean()),
                          phi_pos_flat_psi_frozen_run=0.5 * (rpsi["hidden_phi_pos_first"] + rpsi["hidden_phi_pos_second"]),
                          phi_pos_flat_2d=float(pos.mean()),
                          c7ax_boltzmann=float(a1["c7ax_ref_pop"]))
    mfr = {}
    for cv in ALA_CVS:
        _, _, fl = _ala_mf_ref(cv, refs, R["mf"])
        mfr[cv] = fl
    ref["alanine"]["e_Fp_floor"] = mfr
    G, ww, _ = _ala_mf_ref("2d", refs, R["mf"])
    ref["alanine"]["mf_2d_ref_rms"] = float(np.sqrt((ww * (G[0] ** 2 + G[1] ** 2)).sum()))
    # basin centres from a production run file
    f = sorted(glob.glob(os.path.join(data, "results", "paper_campaign", "alanine", "prod_phi_b0_abf", "raw", "*.npz")))[0]
    meta = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    ref["alanine"]["basins"] = dict(zip(meta["basin_names"], meta["basin_centres_deg"]))
    return geo, ref


def _calibration():
    out = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "paper_campaign", "calibration", "*", "decision.json"))):
        d = json.load(open(p))
        b = d["benchmark"]
        frozen = {m: v.get("frozen") for m, v in d["methods"].items()}
        rows = []
        for r in d["rungs"]:
            fz = frozen.get(r["method"])
            row = {k: r.get(k) for k in ("method", "mult", "sigma", "kappa", "ratio_median", "ratio_u_median", "wins",
                                         "R_median", "ess_min_median", "maxfam_max_median", "e_F_T_ratio_median",
                                         "nearclip_median", "unchosen_share_median", "safe", "active", "eligible")}
            row["ratio_q"] = [float(v) for v in np.percentile(r["ratios"], [25, 50, 75])]
            row["frozen"] = bool(fz is not None and fz["mult"] == r["mult"] and fz["sigma"] == r["sigma"])
            rows.append(row)
        out[b] = dict(activity_floor_R=d["activity_floor_R"], abf_I_F_median=d["abf_I_F_median"],
                      n_seeds=len(d["pilot_seeds"]), rungs=rows,
                      frozen={m: (None if v is None else dict(mult=v["mult"], sigma=v["sigma"])) for m, v in frozen.items()})
    return out


# --------------------------------------------------------------------------------------------------- aggregation
def _tasks(data, mini):
    import make_jobs as MJ
    cpu, ala, expected = [], [], {}
    for blk, bench in CPU_BLOCKS.items():
        files = sorted(glob.glob(os.path.join(data, "results", "paper_campaign", "prod", blk, "*", "s*.json")))
        if mini:
            keep = {}
            for f in files:
                keep.setdefault(os.path.dirname(f), [])
                if len(keep[os.path.dirname(f)]) < 2:
                    keep[os.path.dirname(f)].append(f)
            files = [f for v in keep.values() for f in v]
        cpu += [(blk, bench, f) for f in files]
        expected[blk] = MJ.B2_LEFTWELL_SEEDS if blk == "b2_leftwell" else MJ.PROD_SEEDS[bench]
    for cv in ALA_CVS:
        for f in sorted(glob.glob(os.path.join(data, "results", "paper_campaign", "alanine", f"prod_{cv}_b*", "raw",
                                               "*.npz"))):
            st = os.path.basename(os.path.dirname(os.path.dirname(f)))
            arm = st.split("_", 3)[3]
            if arm not in ALA_ARMS:
                raise SystemExit(f"{st}: unknown arm {arm}")
            if mini and not st.startswith(f"prod_{cv}_b0_"):
                continue
            ala.append((cv, f"alanine_{cv}", arm, f))
        expected[f"alanine_{cv}"] = list(range(ALA_SEED0[cv], ALA_SEED0[cv] + 32))
    return cpu, ala, expected


def _q(a):
    a = np.asarray(a, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)              # saves where a ratio is undefined in every seed
        return [_rs(np.nanpercentile(a, q, axis=0)) for q in (25, 50, 75)]


def aggregate(results, expected, mini):
    runs, tgrid, floors, prof = {}, {}, {}, {}
    for r in results:
        if r is None:
            continue
        b = r["block"]
        if b in tgrid:
            if not np.array_equal(tgrid[b], r["t"]):
                raise SystemExit(f"{b}: save grids differ between runs")
        else:
            tgrid[b] = r["t"]
        if r["kind"] == "cpu":
            items = [(r["seed"], r["summary"], {k: v for k, v in r["curves"].items()},
                      {k: v for k, v in r["prof"].items()})]
        else:
            items = [(s, r["summary"][s], {k: v[:, i] for k, v in r["curves"].items()},
                      {k: v[:, i] for k, v in r["prof"].items()}) for i, s in enumerate(r["seeds"])]
            floors.setdefault(b, {}).update(r["floors"])
        arm = runs.setdefault(b, {}).setdefault(r["arm"], {})
        for s, summ, cur, pr in items:
            if s in arm:
                raise SystemExit(f"{b} {r['arm']}: seed {s} twice")
            arm[s] = dict(summary=summ, curves=cur, prof=pr)
        prof.setdefault(b, r["prof_t"])
    if not mini:
        for b, arms in runs.items():
            for a, ss in arms.items():
                if sorted(ss) != sorted(expected[b]):
                    raise SystemExit(f"{b} {a}: seeds {len(ss)} != the preregistered {len(expected[b])}")
    return runs, tgrid, floors, prof


def write_outputs(runs, tgrid, floors, prof_t, geo, mref, calib, meta, mini):
    import cells
    import eqb_metrics as E
    import metrics
    os.makedirs(OUT, exist_ok=True)
    B = cells.benchmarks()
    per_seed = {b: {a: {str(s): v["summary"] for s, v in sorted(ss.items())} for a, ss in arms.items()}
                for b, arms in runs.items()}
    curves, profiles = {}, {}
    for b, arms in runs.items():
        bench = b if b in ("gateway", "lta", "b2") else ("b2" if b == "b2_leftwell" else ("lta" if b == "lta_r2" else b))
        t = tgrid[b]
        if bench in ("gateway", "lta", "b2"):
            t0, T = metrics.window(bench)
            N = int(B[bench]["N"])
            import marginal as MG
            fl = dict(tv=E.tv_floor(N, TV_K[bench])[0], exi=MG.iid_level(bench, MG.sigma0(bench), N))
            sc = metrics.scorer(bench)
            if bench == "gateway":
                fl.update(e_Fp=sc.reference_info["zero_noise_floor"]["e_Fp"], e_F=sc.reference_info["zero_noise_floor"]["e_F"])
                units = dict(t="t.u.", e_F="reduced energy", e_Fp="reduced force")
            elif bench == "lta":
                fl.update(e_F=sc.reference_info["zero_noise_floor"]["e_F"])
                units = dict(t="t.u.", e_F="kJ/mol", e_Fp="kJ/mol/rad")
            else:
                fl.update(e_Fp=sc.floor_eFp, e_F=sc.floor_eF)
                units = dict(t="t.u.", e_F="reduced energy (1/beta = 0.25)", e_Fp="reduced force")
        else:
            t0, T = 1.0, 100.0
            N = 2048
            fl = dict(floors.get(b, {}))
            units = dict(t="ps", e_F="kJ/mol", e_Fp="kJ/mol/rad")
        cb = dict(t=_rs(t, 8), window=[t0, T], N=N, floors={k: _f(v) for k, v in fl.items()}, units=units, arms={},
                  n={a: len(ss) for a, ss in arms.items()})
        for a, ss in arms.items():
            seeds = sorted(ss)
            keys = sorted(ss[seeds[0]]["curves"])
            cb["arms"][a] = {k: _q(np.stack([ss[s]["curves"][k] for s in seeds])) for k in keys}
            # profiles: representative seed (lower median I_F) + pointwise quartiles of the aligned error
            I = np.array([float(ss[s]["summary"]["I_F"]) for s in seeds])
            rep = seeds[int(np.argsort(I, kind="stable")[(len(seeds) - 1) // 2])]
            profiles[f"{b}/{a}/rep_seed"] = np.array(rep)
            profiles[f"{b}/{a}/rep_F"] = np.asarray(ss[rep]["prof"]["F"])
            profiles[f"{b}/{a}/rep_D"] = np.asarray(ss[rep]["prof"]["D"])
            Dall = np.stack([np.asarray(ss[s]["prof"]["D"], float) for s in seeds])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN cells outside the alanine masks
                if b == "alanine_2d":                                 # surfaces: seed median of D and of |D| only
                    profiles[f"{b}/{a}/D_med"] = np.nanmedian(Dall, axis=0).astype(np.float32)
                    profiles[f"{b}/{a}/absD_med"] = np.nanmedian(np.abs(Dall), axis=0).astype(np.float32)
                else:
                    profiles[f"{b}/{a}/D_q"] = np.nanpercentile(Dall, [25, 50, 75], axis=0)
                    profiles[f"{b}/{a}/absD_med"] = np.nanmedian(np.abs(Dall), axis=0)
        profiles[f"{b}/t"] = np.asarray(prof_t[b], float)
        curves[b] = cb
    # grids of the profiles
    import torch  # noqa: F401  (scorer internals)
    sa = metrics.scorer("gateway").sa
    profiles["gateway/x"] = sa.x_grid.numpy()
    profiles["gateway/eval_mask"] = sa.eval_mask.numpy()
    profiles["gateway/F_ref"] = sa.F_ref.numpy()[0] - sa.F_ref.numpy()[0][sa.eval_mask.numpy()].mean()
    lsc = metrics.scorer("lta")
    profiles["lta/x"] = lsc.grid_phi
    profiles["lta/F_ref"] = lsc.F_ref - lsc.F_ref.mean()
    bsc = metrics.scorer("b2")
    profiles["b2/x"] = bsc.xe[::10]
    profiles["b2/F_ref"] = (bsc.F_ref - bsc.F_ref.mean())[::10]
    R = _ala_refs()["refs"]
    for cv in ALA_CVS:
        profiles[f"alanine_{cv}/F_ref"] = R[cv][0]
        profiles[f"alanine_{cv}/w_eq"] = R[cv][1]
    with open(os.path.join(OUT, "per_seed.json"), "w") as f:
        json.dump(per_seed, f, indent=0)
    with open(os.path.join(OUT, "curves.json"), "w") as f:
        json.dump(curves, f, separators=(",", ":"))
    np.savez_compressed(os.path.join(OUT, "profiles.npz"), **profiles)
    np.savez_compressed(os.path.join(OUT, "geometry.npz"), **geo)
    with open(os.path.join(OUT, "mechanism.json"), "w") as f:
        json.dump(mref, f, indent=1, default=_f)
    with open(os.path.join(OUT, "calibration.json"), "w") as f:
        json.dump(calib, f, indent=0, default=_f)
    v = verify(per_seed, mini)
    with open(os.path.join(OUT, "verify.json"), "w") as f:
        json.dump(v, f, indent=1, default=_f)
    meta["verify"] = dict(max_rel_dev_quartiles=v["max_rel_dev"], max_abs_dev_median_G=v["max_abs_dev_median_G"],
                          passed=v["passed"])
    meta["n_runs"] = {b: {a: len(ss) for a, ss in arms.items()} for b, arms in runs.items()}
    meta["definitions"] = DEFINITIONS
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=_f)
    return v


def verify(per_seed, mini):
    """Per-arm quartiles of I_F and e_F(T) (and alanine I_F_u) and every family-1 median G against table1.json."""
    t1 = json.load(open(os.path.join(ROOT, "results", "paper_campaign", "analysis", "prod", "table1.json")))
    rows, worst = [], 0.0
    fl = lambda v: float("inf") if v == "inf" else float(v)  # noqa: E731
    for r in t1["arms"]:
        b, m = r["block"], r["method"]
        if b not in per_seed or m not in per_seed[b]:
            rows.append(dict(block=b, method=m, status="missing"))
            continue
        vals = per_seed[b][m]
        for key, tk in (("I_F", "I_F_quartiles"), ("e_F_T", "e_F_T_quartiles")):
            mine = np.percentile([fl(v[key]) for v in vals.values()], [25, 50, 75])
            dev = float(np.max(np.abs(mine - np.array(r[tk])) / np.abs(np.array(r[tk]))))
            worst = max(worst, dev)
            rows.append(dict(block=b, method=m, metric=key, n=len(vals), mine=mine.tolist(), table1=r[tk], rel_dev=dev))
    for r in t1["secondary"]:
        if not r["block"].endswith("_uniform_weight"):
            continue
        b = r["block"].replace("_uniform_weight", "")
        if b not in per_seed:
            continue
        for arm, key in ((r["method"], "I_m_quartiles"), (r["ref"], "I_ref_quartiles")):
            mine = np.percentile([fl(v["I_F_u"]) for v in per_seed[b][arm].values()], [25, 50, 75])
            dev = float(np.max(np.abs(mine - np.array(r[key])) / np.abs(np.array(r[key]))))
            worst = max(worst, dev)
            rows.append(dict(block=b, method=arm, metric="I_F_u", mine=mine.tolist(), table1=r[key], rel_dev=dev))
    gdev = 0.0
    for r in t1["family1"]:
        b = r["benchmark"]
        if b not in per_seed:
            continue
        a, ref = per_seed[b][r["method"]], per_seed[b][r["ref"]]
        common = sorted(set(a) & set(ref))
        G = [fl(a[s]["I_F"]) / fl(ref[s]["I_F"]) - 1.0 for s in common]
        d = abs(float(np.median(G)) - r["median_G"])
        gdev = max(gdev, d)
        rows.append(dict(block=b, method=r["method"], metric="median_G", n=len(common), mine=float(np.median(G)),
                         table1=r["median_G"], abs_dev=d))
    passed = bool(worst < 1e-9 and gdev < 1e-9) if not mini else None
    return dict(rows=rows, max_rel_dev=worst, max_abs_dev_median_G=gdev, passed=passed,
                note="mini mode: subset of seeds, deviations expected" if mini else "")


# ===================================================================== Experiment II (wall clock): Figure 5, Table 4
# `analyze.py --wallclock` reads the Phase 5 records (read-only, under --data) through the layers' own functions
# (wc_cpu.py, wc_alanine.py: load_records / by_seed / pick_replicate / _fixed_view_cpu, plan_confirm / _records /
# alloc_view / fixed_view, w_star with write=False) and writes summaries/wallclock.json.  Per system and view (fixed
# replica, best allocation) and method: per-seed W_eps, force evaluations, completion wall and Ibar_F^wall(W*), their
# quantile_inf quartiles (checked equal to the layer's confirm summary), e_F(wall) quartile curves, the bench
# throughput and overhead against ABF, and the speed-ups copied verbatim from the layer's confirm summary.json.  Nothing
# under --data is written.  Light: about 1500 small files, seconds on one core.
WC_REL = os.path.join("results", "paper_campaign", "wallclock")
WC_GRID_N = 240
WC_DOC = {
    "views": "fixed: the fixed-replica arm of the confirmation (N_fixed, the Experiment I horizon, whole run); chosen: "
             "each method at its allocated N (pilot allocation), censored at the pilot cap W_cap (PREREGISTRATION §6.1)",
    "W_eps": "timed wall at the first save after which e_F <= eps at every later save; +inf (inf) = censored; per seed "
             "the replicate the layer picks for that endpoint's window (pick_replicate); CPU fixed view of a run "
             "planned for both roles re-scored without the cap (_fixed_view_cpu)",
    "quartiles": "wc_cpu.quantile_inf (numpy linear interpolation, +inf as soon as a neighbour is +inf)",
    "curves": "per seed the step function e_F(w) = e_F at the latest save with wall <= w (e_flat before the first save), "
              "whole-run replicate; pointwise q25 / q50 / q75 over the seeds on grid points up to the earliest end over "
              "the seeds (fixed: last save; chosen: min(last save, W_cap)); no extrapolation",
    "overhead_bench": "bench median wall per walker-step of the method / ABF's at the same N, impl and threads (the "
                      "method's fastest configuration); ratio_fastest: fastest / ABF's fastest at that N",
    "speedup": "copied verbatim from the layer's confirm/summary.json (wc_cpu.speedup_paired: median W_M / median W_ref "
               "over the paired seeds, < 1 = faster; lo / hi None = not identifiable; ratio 0 = the reference median is "
               "+inf); status 'incomplete' while seeds are missing",
    "Ibar_F_wall": "(1/W*) int_0^W* e_F(w) dw (expB_common.ibar_wall), from the layer's w_star output; a CPU confirm "
                   "run missing there is taken from wc_cpu.w_star(write=False) (same function, same W*)",
}


def _js(o):
    """Recursively JSON-safe (floats through _f; numpy scalars and arrays to Python)."""
    if isinstance(o, dict):
        return {str(k): _js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_js(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_js(v) for v in o.tolist()]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return _f(o)
    return o


def _wnum(x):
    """Record value -> float: 'inf' strings kept as inf, None as NaN."""
    if x is None:
        return math.nan
    return float(x)


def _wdesc(v):
    from wc_cpu import quantile_inf
    v = [float(x) for x in v]
    if not v:
        return dict(median=math.nan, q25=math.nan, q75=math.nan, reached=0, n=0)
    return dict(median=quantile_inf(v, 50), q25=quantile_inf(v, 25), q75=quantile_inf(v, 75),
                reached=int(np.isfinite(v).sum()), n=len(v))


def _wsame(a, b, rel=1e-12):
    a, b = _wnum(a), _wnum(b)
    if math.isnan(a) and math.isnan(b):
        return True
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def _wgrid(runs, kind):
    """A common wall grid for one system: log-spaced from the earliest first save (CPU) or linear from 0 (alanine)."""
    walls = [w for w, _e, _f0, _end in runs if len(w)]
    hi = max(end for *_x, end in runs)
    if kind == "log":
        lo = min(float(w[0]) for w in walls)
        return np.geomspace(10 ** math.floor(math.log10(lo)), hi, WC_GRID_N)
    return np.linspace(0.0, hi, WC_GRID_N)


def _wcurve(runs, grid):
    """runs: [(wall, e_F, e_flat, end)] -> pointwise quartiles of the per-seed step functions (see WC_DOC)."""
    if not runs:
        return None
    vals = np.full((len(runs), grid.size), np.nan)
    for i, (wall, e, ef, end) in enumerate(runs):
        k = np.searchsorted(wall, grid, side="right") - 1
        v = np.where(k < 0, ef, e[np.clip(k, 0, None)])
        v[grid > end] = np.nan
        vals[i] = v
    ok = np.all(np.isfinite(vals), axis=0)
    q = np.full((3, grid.size), np.nan)
    if ok.any():
        q[:, ok] = np.percentile(vals[:, ok], [25, 50, 75], axis=0)
    ends = [r[3] for r in runs]
    return dict(q25=_rs(q[0]), q50=_rs(q[1]), q75=_rs(q[2]), n=len(runs), w_end=min(ends),
                end_median=float(np.median(ends)))


def _wstats(rows, names):
    """rows: {seed: per-seed dict} -> the arm's per-seed lists and quartiles (keys W_eps, W_eps_interp,
    force_evals_eps, completion_wall_s, Ibar_F_wall)."""
    seeds = sorted(rows)
    keys = [f"{p}{n}{s}" for n in names for p, s in (("W_", ""), ("W_", "_interp"), ("force_evals_", ""))]
    keys += ["completion_wall_s", "Ibar_F_wall"]
    per = {k: [rows[s].get(k, math.nan) for s in seeds] for k in keys}
    st = {}
    for k in keys:
        v = per[k]
        if k == "Ibar_F_wall":
            v = [x for x in v if not math.isnan(x)]
        st[k] = _wdesc(v)
    extra = {k: [rows[s].get(k) for s in seeds] for k in ("W_star_covered", "flagged", "replicate", "threads", "impl")
             if any(k in rows[s] for s in seeds)}
    return dict(seeds=seeds, per_seed=dict(per, **extra), stats=st)


def _wverify(mine, ref, keys, tag, problems, checks):
    """Compare our quartiles with the layer summary's (median / q25 / q75 / reached / n, where present)."""
    for k in keys:
        r = ref.get(k)
        if not isinstance(r, dict):
            continue
        for f in ("median", "q25", "q75", "reached", "n"):
            if f not in r:
                continue
            checks[0] += 1
            if not _wsame(mine[k][f], r[f]):
                problems.append(f"{tag} {k}.{f}: mine {mine[k][f]} vs summary {r[f]}")


def _wc_bench_cpu(system, out_root):
    p = os.path.join(out_root, system, "bench", "summary.json")
    if not os.path.exists(p):
        return dict(status="pending")
    B = json.load(open(p))
    tab = {(r["method"], int(r["N"]), r["impl"], int(r["threads"])): r for r in B["table"]}
    out = {}
    for m, byN in B["fastest"].items():
        for N, f in byN.items():
            N = int(N)
            row = tab[(m, N, f["impl"], int(f["threads"]))]
            ref = tab.get(("abf", N, f["impl"], int(f["threads"])))
            fa = B["fastest"]["abf"][str(N)]
            ts = row["timer_split_median"]
            tot = sum(float(v) for v in ts.values())
            out.setdefault(m, {})[str(N)] = dict(
                impl=f["impl"], threads=int(f["threads"]), us=float(f["us_per_walker_step"]),
                us_all=row["us_per_walker_step_all"],
                abf_us_matched=float(ref["us_per_walker_step"]) if ref else math.nan,
                ratio_matched=float(row["us_per_walker_step"]) / float(ref["us_per_walker_step"]) if ref else math.nan,
                ratio_all=[x / float(ref["us_per_walker_step"]) for x in row["us_per_walker_step_all"]] if ref else [],
                ratio_fastest=float(f["us_per_walker_step"]) / float(fa["us_per_walker_step"]),
                abf_fastest_impl=fa["impl"], abf_fastest_threads=int(fa["threads"]),
                selection_share=(float(ts["kde_score_s"]) + float(ts["selection_s"])) / tot if tot > 0 else math.nan)
    return dict(status="complete", source=os.path.relpath(p, out_root), n_windows=B.get("n_windows"),
                flagged_seeds=B.get("flagged_seeds"), rule=B.get("rule"), table_lookup=tab, arms=out)


def _wc_bench_at(bench, m, N, impl, threads):
    """Bench numbers of (m, N, impl, threads): the method's, ABF's at the same configuration, their ratio."""
    tab = bench.get("table_lookup") or {}
    r, a = tab.get((m, int(N), impl, int(threads))), tab.get(("abf", int(N), impl, int(threads)))
    if not r:
        return dict(us=math.nan, ratio=math.nan, selection_share=math.nan)
    ts = r["timer_split_median"]
    tot = sum(float(v) for v in ts.values())
    return dict(us=float(r["us_per_walker_step"]),
                abf_us=float(a["us_per_walker_step"]) if a else math.nan,
                ratio=float(r["us_per_walker_step"]) / float(a["us_per_walker_step"]) if a else math.nan,
                selection_share=(float(ts["kde_score_s"]) + float(ts["selection_s"])) / tot if tot > 0 else math.nan)


def _wc_cpu(system, data_root):
    import collections
    import wc_cpu as WC
    t0 = time.time()
    out_root = os.path.join(data_root, WC_REL, "cpu")
    X = WC.load_config()
    S = WC.scfg(system, X)
    thr = WC.thresholds(system, X)
    names = list(thr)
    seeds = list(WC.seed_block(system, "confirm", X))
    meths = list(WC.methods(X))
    W_cap = float(S["pilot"]["W_cap_s"])
    fail = WC.read_failures(os.path.join(out_root, system, "confirm", "failures.json"))
    recs = [r for r in WC.load_records(system, "confirm", out_root)
            if os.path.exists(WC.job_paths(r["job"], out_root)["ef"])]
    WC.check_scored_thresholds(recs, system, X)
    nf = int(S["n_steps_fixed"])
    views = {"fixed": collections.defaultdict(dict), "chosen": collections.defaultdict(dict)}
    for (m, N, cfg, seed), reps in WC.by_seed(recs).items():            # wc_cpu.summarize_confirm's view rule
        j = reps[0]["job"]
        if j.get("role") == "chosen":
            views["chosen"][m][seed] = reps
        is_fixed = int(N) == int(S["N_fixed"]) and j["impl"] == "parallel" and \
            int(j["threads"]) == int(S["threads_fixed"]) and int(j["n_steps"]) == nf
        if j.get("role") == "fixed" or (j.get("role") == "chosen" and is_fixed):
            views["fixed"][m][seed] = reps
    # W* and Ibar_F^wall: the layer's fixed/w_star.json; confirm runs it does not cover from w_star(write=False)
    wp = os.path.join(out_root, system, "fixed", "w_star.json")
    WS = json.load(open(wp)) if os.path.exists(wp) else {}
    ws_runs = {r["key"]: r for r in WS.get("runs", [])}
    whole = {(v, m, s): WC.pick_replicate(reps, "whole_run") for v, arms in views.items() for m, ss in arms.items()
             for s, reps in ss.items()}
    need = [p[0]["key"] for p in whole.values() if p[0]["key"] not in ws_runs]
    ibar_src = "fixed/w_star.json"
    if need and math.isfinite(_wnum(WS.get("W_star_s"))):
        mem = WC.w_star(system, out_root=out_root, X=X, write=False)
        if not _wsame(mem["W_star_s"], WS["W_star_s"]):
            raise SystemExit(f"wallclock {system}: W* recomputed {mem['W_star_s']} != w_star.json {WS['W_star_s']}")
        add = {r["key"]: r for r in mem.get("runs", []) if r["key"] in set(need)}
        ws_runs.update(add)
        ibar_src = (f"fixed/w_star.json ({len(WS.get('runs', []))} runs) + wc_cpu.w_star(write=False) for "
                    f"{len(add)} confirm runs it does not cover")
    # per seed
    arms_out, curve_runs = {}, {}
    for view, arms in views.items():
        for m in meths:
            per = arms.get(m, {})
            rows = {}
            for s, reps in per.items():
                d = {}
                for n in names:
                    rec, _v, flag = WC.pick_replicate(reps, f"W_{n}")
                    ep = WC._fixed_view_cpu(rec, out_root, X) if view == "fixed" else rec["endpoints"]
                    d[f"W_{n}"] = _wnum(ep[f"W_{n}"])
                    d[f"W_{n}_interp"] = _wnum(ep[f"W_{n}_interp"])
                    d[f"force_evals_{n}"] = _wnum(ep[f"force_evals_{n}"])
                rec, _v, flag = whole[(view, m, s)]
                w = ws_runs.get(rec["key"], {})
                d.update(completion_wall_s=_wnum(rec["endpoints"]["completion_wall_s"]),
                         Ibar_F_wall=_wnum(w.get("Ibar_F_wall")), W_star_covered=w.get("W_star_covered"),
                         flagged=bool(flag), replicate=int(rec["job"].get("replicate", 0)),
                         threads=int(rec["job"]["threads"]), impl=rec["job"]["impl"])
                with np.load(WC.job_paths(rec["job"], out_root)["ef"]) as z:
                    wall, e = np.asarray(z["wall_s_at_save"], float), np.asarray(z["e_F"], float)
                end = float(wall[-1]) if view == "fixed" else min(float(wall[-1]), W_cap)
                curve_runs.setdefault((view, m), []).append((wall, e, float(rec["endpoints"]["e_flat"]), end))
                rows[s] = d
            for s in seeds:                                      # declared second failures enter as +inf
                if s not in per and (m, s) in fail:
                    rows[s] = {f"{p}{n}{x}": math.inf for n in names
                               for p, x in (("W_", ""), ("W_", "_interp"), ("force_evals_", ""))}
            a = _wstats(rows, names)
            a.update(N=sorted({int(r[0]["N"]) for r in per.values()}),
                     threads=sorted({int(r[0]["job"]["threads"]) for r in per.values()}),
                     impl=sorted({r[0]["job"]["impl"] for r in per.values()}),
                     n_steps=sorted({int(r[0]["job"]["n_steps"]) for r in per.values()}),
                     missing=[s for s in seeds if s not in per and (m, s) not in fail],
                     n_expected=len(seeds), n_replicate_records=sum(len(r) for r in per.values()),
                     hardware=sorted({f"{r[0]['hardware']['cpu_model']}, {r[0]['hardware']['n_pinned']} pinned cores"
                                      for r in per.values()}))
            arms_out.setdefault(view, {})[m] = a
    allr = [r for v in curve_runs.values() for r in v]
    grid = _wgrid(allr, "log")
    for (view, m), runs in curve_runs.items():
        arms_out[view][m]["curve"] = _wcurve(runs, grid)
    # the layer's confirm summary: the frozen file if written, else the same function with write=False
    sp = os.path.join(out_root, system, "confirm", "summary.json")
    if os.path.exists(sp):
        SM, sm_src = json.load(open(sp)), "confirm/summary.json"
    else:
        SM = json.loads(json.dumps(WC.summarize_confirm(system, out_root=out_root, X=X, write=False),
                                   default=lambda o: _js(o)))
        sm_src = "wc_cpu.summarize_confirm(write=False): confirm/summary.json not written yet"
    probs, checks = [], [0]
    keys = [f"{p}{n}{x}" for n in names for p, x in (("W_", ""), ("W_", "_interp"), ("force_evals_", ""))]
    for view in ("fixed", "chosen"):
        for m in meths:
            ref = SM.get("arms", {}).get(m, {}).get(view, {})
            _wverify(arms_out[view][m]["stats"], ref, keys, f"{system}/{view}/{m}", probs, checks)
            if ref and ref.get("n") != len(views[view].get(m, {})):
                probs.append(f"{system}/{view}/{m}: n {len(views[view].get(m, {}))} vs summary {ref.get('n')}")
            if sm_src == "confirm/summary.json" and ibar_src == "fixed/w_star.json" and "Ibar_F_wall" in ref:
                v = [x for x in arms_out[view][m]["per_seed"]["Ibar_F_wall"] if not math.isnan(x)]
                checks[0] += 1
                if v and not _wsame(float(np.median(v)), ref["Ibar_F_wall"]["median"]):
                    probs.append(f"{system}/{view}/{m} Ibar_F_wall median {np.median(v)} vs {ref['Ibar_F_wall']}")
            if "Ibar_F_exp1" in ref:
                arms_out[view][m]["Ibar_F_exp1"] = ref["Ibar_F_exp1"]
    alloc_p = os.path.join(out_root, system, "pilot", "allocation.json")
    AL = json.load(open(alloc_p)) if os.path.exists(alloc_p) else {}
    alloc = {}
    for m, v in AL.get("methods", {}).items():
        c = v.get("chosen", {})
        alloc[m] = dict(N=c.get("N"), impl=c.get("impl"), threads=c.get("threads"), n_steps=c.get("n_steps"),
                        pilot_median_W_mid=c.get("median_W_mid"), pilot_reached_mid=c.get("reached_mid"),
                        identifiable=v.get("decision", {}).get("identifiable"), tied=v.get("decision", {}).get("tied"),
                        per_N={N: dict(median_W_mid=x.get("median_W_mid"), reached_mid=x.get("reached_mid"),
                                       threads=x.get("threads"), n_seeds=x.get("n_seeds"))
                               for N, x in v.get("per_N", {}).items()})
    bench = _wc_bench_cpu(system, out_root)
    for view in ("fixed", "chosen"):
        for m in meths:
            a = arms_out[view][m]
            if a["N"] and a["impl"] and a["threads"] and bench.get("status") == "complete":
                a["bench_at_config"] = _wc_bench_at(bench, m, a["N"][0], a["impl"][0], a["threads"][0])
    bench.pop("table_lookup", None)
    law_p = os.path.join(out_root, system, "law", "summary.json")
    law = dict(status="pending")
    if os.path.exists(law_p):
        L = json.load(open(law_p))
        law = dict(status="complete", rule=L.get("rule"),
                   methods={m: {k: v[k] for k in ("n", "Ibar_F_exp1", "final_e_F", "reached_mid") if k in v}
                            for m, v in L.get("methods", {}).items()})
    complete = all(not arms_out[v][m]["missing"] for v in arms_out for m in meths)
    hw = sorted({r["hardware"]["cpu_model"] for r in recs})
    return dict(layer="cpu", system=system, thresholds=thr, names=names, seeds=seeds, methods=meths,
                N_fixed=int(S["N_fixed"]), threads_fixed=int(S["threads_fixed"]), n_steps_fixed=nf,
                B_walker_steps=float(S["B_walker_steps"]), W_cap_s=W_cap,
                W_star=dict(W_star_s=WS.get("W_star_s", math.nan), argmin_arm=WS.get("argmin_arm"),
                            min_median_completion_wall_s=WS.get("min_median_completion_wall_s"),
                            median_completion_wall_s={m: a.get("median_completion_wall_s")
                                                      for m, a in WS.get("arms", {}).items()},
                            n_fixed_seeds={m: a.get("n") for m, a in WS.get("arms", {}).items()},
                            flagged_seeds=WS.get("flagged_seeds"), problem=WS.get("problem"),
                            source="fixed/w_star.json" if WS else "pending"),
                Ibar_source=ibar_src, grid=_rs(grid), grid_scale="log", views=arms_out,
                speedup=SM.get("speedup", {}), speedup_source=sm_src, summary_declared_failures=SM.get("declared_failures"),
                verify=dict(passed=not probs, n_checks=checks[0], problems=probs[:20]),
                complete=complete, n_records=len(recs), allocation=alloc, bench=bench, law=law,
                hardware=dict(cpu_model=hw, text=(", ".join(h.replace(" 64-Core Processor", "") for h in hw) or "?")),
                wall_s=time.time() - t0)


def _wc_alanine(data_root):
    import collections
    import wc_alanine as WA
    t0 = time.time()
    out_root = os.path.join(data_root, WC_REL, "alanine")
    X = WA.load_config()
    thr = WA.thresholds(X)
    names = list(WA.spec(X)["threshold_names"])
    H = WA.horizon_cfg(X)
    seeds = [int(s) for s in WA.confirm_seeds(X, False)]
    arms = list(WA.ARMS)
    jobs = [j for js in WA.plan_confirm(X, False, out_root).values() for j in js if j["kind"] == "confirm"]
    recs, missing = WA._records(jobs, out_root)
    WA.check_scored(recs, X)
    rows = collections.defaultdict(dict)
    for r in recs:
        role = r["job"]["role"]
        if role in ("chosen", "shared"):
            rows[("chosen", r["arm"])][int(r["seed"])] = (r, WA.alloc_view(r))
        if role in WA.FIXED_ROLES:
            rows[("fixed", r["arm"])][int(r["seed"])] = (r, WA.fixed_view(r))
    wp = os.path.join(out_root, "confirm", "w_star.json")
    WS = json.load(open(wp)) if os.path.exists(wp) else {}
    ws_runs = {r["key"]: r for r in WS.get("runs", [])}
    arms_out, curve_runs = {}, {}
    for view in ("fixed", "chosen"):
        for a in arms:
            per = rows.get((view, a), {})
            rr = {}
            for s, (r, ep) in per.items():
                d = {f"{p}{n}{x}": _wnum(ep[f"{p}{n}{x}"]) for n in names
                     for p, x in (("W_", ""), ("W_", "_interp"), ("force_evals_", ""))}
                w = ws_runs.get(r["key"], {})
                d.update(completion_wall_s=_wnum(ep["completion_wall_s"]), Ibar_F_wall=_wnum(w.get("Ibar_F_wall")),
                         W_star_covered=w.get("W_star_covered"), flagged=bool(WA._flag(r, X)))
                rr[s] = d
                arr = r if "wall_s_at_save" in r else WA.load_arrays(r["job"], out_root)
                wall, e = np.asarray(arr["wall_s_at_save"], float), np.asarray(arr["e_F"], float)
                k = WA.cap_prefix(wall, ep.get("W_censor_s"))
                wall, e = wall[:k], e[:k]
                end = float(wall[-1]) if view == "fixed" else min(float(wall[-1]), float(H["W_cap_s"]))
                curve_runs.setdefault((view, a), []).append((wall, e, float(r["e_flat"]), end))
            o = _wstats(rr, names)
            o.update(N=sorted({int(r["N"]) for r, _ in per.values()}), missing=[s for s in seeds if s not in per],
                     n_expected=len(seeds), roles=sorted({r["job"]["role"] for r, _ in per.values()}),
                     hardware=sorted({WA.AC.hw_label(r.get("hardware", {})) for r, _ in per.values()}),
                     events_median=float(np.median([r["total_events"] for r, _ in per.values()])) if per else math.nan)
            arms_out.setdefault(view, {})[a] = o
    allr = [r for v in curve_runs.values() for r in v]
    grid = _wgrid(allr, "linear") if allr else np.linspace(0.0, float(H["W_cap_s"]), WC_GRID_N)
    for (view, a), runs in curve_runs.items():
        arms_out[view][a]["curve"] = _wcurve(runs, grid)
    sp = os.path.join(out_root, "confirm", "summary.json")
    if os.path.exists(sp):
        SM, sm_src = json.load(open(sp)), "confirm/summary.json"
    else:
        SM = json.loads(json.dumps(WA.summarize_confirm(X, out_root=out_root, write=False), default=lambda o: _js(o)))
        sm_src = "wc_alanine.summarize_confirm(write=False): confirm/summary.json not written yet"
    probs, checks = [], [0]
    keys = [f"{p}{n}{x}" for n in names for p, x in (("W_", ""), ("W_", "_interp"), ("force_evals_", ""))]
    for view in ("fixed", "chosen"):
        for a in arms:
            ref = SM.get("arms", {}).get(a, {}).get(view, {})
            # Ibar_F^wall too once both layer files are final (the summary reads w_star.json's per-run values)
            kk = keys + (["Ibar_F_wall"] if sm_src == "confirm/summary.json" and WS and "Ibar_F_wall" in ref else [])
            _wverify(arms_out[view][a]["stats"], ref, kk, f"alanine/{view}/{a}", probs, checks)
            if ref and len(ref.get("seeds", [])) != len(arms_out[view][a]["seeds"]):
                probs.append(f"alanine/{view}/{a}: n {len(arms_out[view][a]['seeds'])} vs summary {len(ref['seeds'])}")
            for k in ("Ibar_F_exp1", "Ibar_F_wall"):
                if k in ref:
                    arms_out[view][a][f"summary_{k}"] = ref[k]
    AL = json.load(open(WA.allocation_path(out_root)))
    alloc = {a: dict(N=v["chosen"]["N"], n_steps=v["chosen"]["n_steps"],
                     pilot_median_W_mid=v["decision"].get("median_W_mid"), pilot_reached_mid=v["decision"].get("reach"),
                     identifiable=v["decision"].get("identifiable"), tied=v["decision"].get("tied"),
                     selection_inactive=v["chosen"].get("selection_inactive"),
                     per_N={N: dict(median_W_mid=x.get("median_W_mid"), reached_mid=x.get("reached_mid"),
                                    median_events=x.get("median_events"), n_seeds=x.get("n_seeds"),
                                    median_c_ss_ms_per_step=x.get("median_c_ss_ms_per_step"))
                            for N, x in v["per_N"].items()})
             for a, v in AL["arms"].items() if "chosen" in v}
    BS = json.load(open(os.path.join(out_root, "bench", "summary.json")))
    bjobs = [j for js in WA.plan_bench(X).values() for j in js if j["kind"] == "bench"]
    brecs, bmiss = WA._records(bjobs, out_root)
    ball = collections.defaultdict(list)
    for r in brecs:
        ball[(r["arm"], int(r["N"]))].append(float(r["c_ss_us_per_walker_step"]))
    bench = {}
    for a, byN in BS["arms"].items():
        for N, v in byN.items():
            ref = BS["arms"]["abf"][N]["median_us_per_walker_step"]
            al = ball.get((a, int(N)), [])
            bench.setdefault(a, {})[N] = dict(us=v["median_us_per_walker_step"], ms_per_step=v["median_c_ss_ms_per_step"],
                                              n=v["n"], us_all=al, ratio_matched=v["median_us_per_walker_step"] / ref,
                                              ratio_all=[x / ref for x in al])
    for view in ("fixed", "chosen"):
        for a in arms:
            o = arms_out[view][a]
            N = o["N"][0] if o["N"] else (H["N_fixed"] if view == "fixed" else alloc.get(a, {}).get("N"))
            b = bench.get(a, {}).get(str(N))
            if b:
                o["bench_at_config"] = dict(us=b["us"], abf_us=bench["abf"][str(N)]["us"], ratio=b["ratio_matched"],
                                            selection_share=math.nan)
    complete = all(not arms_out[v][a]["missing"] for v in arms_out for a in arms)
    hw = sorted({WA.AC.hw_label(r.get("hardware", {})) for r in recs}) or BS.get("hardware", [])
    return dict(layer="alanine", system="alanine_phi", thresholds=thr, names=names, seeds=seeds, methods=arms,
                N_fixed=int(H["N_fixed"]), n_steps_fixed=int(H["n_fixed"]), B_walker_steps=float(H["B"]),
                W_cap_s=float(H["W_cap_s"]),
                W_star=dict(W_star_s=WS.get("W_star_s", math.nan), argmin_arm=WS.get("argmin_arm"),
                            min_median_completion_wall_s=WS.get("min_median_completion_wall_s"),
                            median_completion_wall_s={m: a.get("median_completion_wall_s")
                                                      for m, a in WS.get("arms", {}).items()},
                            problem=WS.get("problem"),
                            source="confirm/w_star.json" if WS else "pending (needs all 16 confirmation seeds)"),
                Ibar_source="confirm/w_star.json" if WS else "pending",
                grid=_rs(grid), grid_scale="linear", views=arms_out, speedup=SM.get("speedup", {}),
                speedup_source=sm_src, verify=dict(passed=not probs, n_checks=checks[0], problems=probs[:20]),
                complete=complete, n_records=len(recs), n_missing_runs=len(missing), n_planned_runs=len(jobs),
                allocation=alloc, bench=dict(status="complete", arms=bench, n_records=len(brecs), missing=len(bmiss),
                                             hardware=BS.get("hardware")),
                law=dict(status="not part of the alanine layer"),
                hardware=dict(text="; ".join(sorted({h for h in hw})) if hw else "?", gpu_records=hw,
                              details=sorted({f"{h.get('gpu')}, torch {h.get('torch')}, CUDA {h.get('cuda')}, driver "
                                              f"{h.get('driver')}, env {h.get('env')}"
                                              for h in (r.get("hardware", {}) for r in (recs or brecs))})),
                wall_s=time.time() - t0)


def wallclock_main(data_root, commit=""):
    t0 = time.time()
    out = dict(meta=dict(generator="scripts/paper_campaign/analyze.py --wallclock", commit=commit or _git_commit(),
                         data_root=data_root, host=socket.gethostname(), cpu=_cpu_model(),
                         pbs_job=os.environ.get("PBS_JOBID"), python=platform.python_version(), numpy=np.__version__,
                         started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), definitions=WC_DOC),
               systems={})
    for s, fn in (("gateway", lambda: _wc_cpu("gateway", data_root)), ("lta", lambda: _wc_cpu("lta", data_root)),
                  ("alanine_phi", lambda: _wc_alanine(data_root))):
        for attempt in range(3):     # a confirmation still writing records can race the layer's summary: re-read
            v = fn()
            if v["verify"]["passed"] or "not written yet" not in v["speedup_source"]:
                break
            print(f"wallclock {s}: records changed while reading (live confirmation), re-reading", flush=True)
        out["systems"][s] = v
    out["meta"]["wall_s"] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "wallclock.json")
    with open(p, "w") as f:
        json.dump(_js(out), f, separators=(",", ":"))
    bad = []
    for s, v in out["systems"].items():
        n = {view: {m: f"{len(a['seeds'])}/{a['n_expected']}" for m, a in arms.items()} for view, arms in v["views"].items()}
        print(f"wallclock {s}: {v['n_records']} records, complete {v['complete']}, verify "
              f"{'PASSED' if v['verify']['passed'] else 'FAILED'} ({v['verify']['n_checks']} checks), W* "
              f"{v['W_star']['W_star_s']}, summary: {v['speedup_source']}; seeds {n}; {v['wall_s']:.1f} s", flush=True)
        if not v["verify"]["passed"]:
            bad += v["verify"]["problems"]
    print(f"WALLCLOCK_DONE {time.time() - t0:.1f} s -> {os.path.relpath(p, ROOT)} ({os.path.getsize(p) / 1e3:.0f} kB)")
    if bad:
        print("\n".join(bad[:20]))
        sys.exit(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("PC_DATA_ROOT", MAIN_TREE))
    ap.add_argument("--procs", type=int, default=int(os.environ.get("NPROCS", "4")))
    ap.add_argument("--commit", default="")
    ap.add_argument("--mini", action="store_true")
    ap.add_argument("--wallclock", action="store_true",
                    help="Experiment II only: write summaries/wallclock.json (Figure 5, Table 4) and exit")
    a = ap.parse_args()
    if a.wallclock:
        wallclock_main(a.data, a.commit)
        return
    global OUT
    if a.mini:
        OUT = os.path.join(ROOT, "results", "paper_campaign", "summaries_mini")
    t_start = time.time()
    _init_worker(a.data)
    cpu, ala, expected = _tasks(a.data, a.mini)
    print(f"analyze: {len(cpu)} CPU runs, {len(ala)} alanine batch files, data {a.data}, procs {a.procs}", flush=True)
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    results = []
    with ctx.Pool(a.procs, initializer=_init_worker, initargs=(a.data,)) as pool:
        jobs = [pool.apply_async(_ala_task, (x,)) for x in ala]          # the large alanine files first
        jobs += [pool.apply_async(_cpu_task, (x,)) for x in cpu]
        for k, j in enumerate(jobs):
            results.append(j.get())
            if (k + 1) % 50 == 0 or k + 1 == len(jobs):
                print(f"  {k + 1}/{len(jobs)} done, {time.time() - t_start:.0f} s", flush=True)
    t_pool = time.time() - t_start
    runs, tgrid, floors, prof_t = aggregate(results, expected, a.mini)
    del results
    geo, mref = _geometry(a.data)
    calib = _calibration()
    meta = dict(generator="scripts/paper_campaign/analyze.py", commit=a.commit or _git_commit(), data_root=a.data,
                host=socket.gethostname(), cpu=_cpu_model(), procs=a.procs, pbs_job=os.environ.get("PBS_JOBID"),
                python=platform.python_version(), numpy=np.__version__, mini=a.mini,
                started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
                pool_wall_s=t_pool, profile_times=PROFILE_T, tv_cells=TV_K,
                alanine_reference=_patch_alanine_reference(a.data))
    v = write_outputs(runs, tgrid, floors, prof_t, geo, mref, calib, meta, a.mini)
    print(f"verify: max relative deviation of the arm quartiles {v['max_rel_dev']:.3g}, max |median G - Table 1| "
          f"{v['max_abs_dev_median_G']:.3g} -> {'PASSED' if v['passed'] else ('mini' if a.mini else 'FAILED')}")
    print(f"ANALYZE_DONE {time.time() - t_start:.0f} s, outputs {os.path.relpath(OUT, ROOT)}", flush=True)
    if v["passed"] is False:
        sys.exit(3)


if __name__ == "__main__":
    main()
