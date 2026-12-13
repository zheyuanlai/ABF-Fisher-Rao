#!/usr/bin/env python3
"""Phase 6, Experiment I: reduce the production and calibration records to small summaries for plot.py.

    python scripts/paper_campaign/analyze.py [--data DIR] [--procs 16] [--commit SHA] [--mini]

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
    curves = dict(e_F=e["e_F"], e_Fp=e["e_Fp"], tv=tv)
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
    curves = dict(e_F=eE, e_F_u=eU, e_Fp=eFp, tv=tv, phi_pos=hid, c7ax=bf[..., 2], c5=bf[..., 1], c7eq=bf[..., 0],
                  ess_age=np.asarray(d["ess_age"], float), wmax_age=np.asarray(d["wmax_age"], float),
                  turnover=np.asarray(d["events_cum"], float) / N, kl_uniform=np.asarray(d["kl_uniform"], float))
    idx = _nearest(t, PROFILE_T["alanine"])
    Fa, D = _align(pmf[idx], F, wE)                                   # (k, R, n[, n])
    fh = np.asarray(d["first_hit"])[:, 2]
    mwin = (t >= 1.0 - 1e-9) & (t <= 100.0 + 1e-9)
    out = dict(kind="ala", block=f"alanine_{cv}", bench=f"alanine_{cv}", arm=arm, seeds=seeds, N=N, t=t,
               curves={k: np.asarray(v, float) for k, v in curves.items()},
               prof=dict(F=Fa.astype(np.float32 if two else float), D=D.astype(np.float32 if two else float)),
               prof_t=t[idx], floors=dict(tv=tv_floor, e_Fp=mf_floor), summary={})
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
            fl = dict(tv=E.tv_floor(N, TV_K[bench])[0])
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("PC_DATA_ROOT", MAIN_TREE))
    ap.add_argument("--procs", type=int, default=int(os.environ.get("NPROCS", "4")))
    ap.add_argument("--commit", default="")
    ap.add_argument("--mini", action="store_true")
    a = ap.parse_args()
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
