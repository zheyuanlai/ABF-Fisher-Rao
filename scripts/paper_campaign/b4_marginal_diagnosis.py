#!/usr/bin/env python
"""B4 (alanine dipeptide, xi = phi): why the selection arms' phi marginal is LESS flat than ABF's after ~30 ps, under
every read-out of the marginal (raw histogram, KDE at any bandwidth).  Read-only analysis of existing raw records.

Sources (all 1-D, N = 2048 walkers, saves every 1 ps unless stated):
  campaign   production B4, 32 paired seeds, ABF / Diffusion / Linear / FR / SMC-FR (+ ABF-w10), via
             results/paper_campaign/convergence/meta/_export/alanine_phi.json;
  pilots     calibration pilots, 8 seeds paired with the pilot ABF: FR / Linear / Diffusion at selection bandwidth
             0.15 / 0.67 / 1.18 rad and rate multipliers 1/64 .. 4 (results/paper_campaign/alanine/pilot_phi_*);
  study      the 2026-12-09 mechanism study (docs/ALANINE_PHI_MARGINAL.md), 16 seeds: cumulative and forgetting ABF
             +- FR (L_*), the prescribed-bias replay 2 x 2 (P00, P01, P10, P11, donors D_*), the exact-bias arms
             (O_*, saves every 0.05 ps).

Analyses (section numbers = REPORT.md):
  1  read-out bandwidth: paired change of e_xi vs ABF for h in H_GRID (h = 0 is the raw histogram);
  1b SMC-FR's own read-out: TV and L2 of the walker histogram on 24 cells (97 bins pooled);
  2  Fourier modes: e_xi^2(h) = (1/pi) sum_{m=1}^{48} lambda_m(h)^2 |a_m|^2 exactly (lambda_m: eigenvalues of the
     circulant binned kernel; checked), so a read-out bandwidth only re-weights the mode powers with positive weights.
     Per mode: paired difference of the window-mean power, and the seed-pooled systematic power
     Q_m = (|sum_s a_m|^2 - sum_s |a_m|^2) / (S (S - 1)), an unbiased estimate of |E a_m|^2 that contains no
     within-seed sampling noise (clone correlation included).  e_sys(h)^2 = (1/pi) sum lambda^2 Q.
  3  mean shape of the marginal (KDE at sigma0) and of the bias equilibrium, by phi;
  4  bias-equilibrium decomposition with the saved PMF A_t: psi_eq ~ exp(-(F_ref - r(t) A_t) / kT), smoothed with the
     read-out kernel; ||p - u||^2 = ||r||^2 + ||b||^2 + 2 <r, b>, b = psi_eq - u, r = p - psi_eq;
  5  calibration pilots: e_xi and I_F against the pilot ABF for every (method, selection bandwidth, rate);
  6  the 2026-12-09 study arms re-scored with the KDE read-out (replay 2 x 2, forgetting, exact bias).

Usage:  PYTHONPATH=src python -s scripts/paper_campaign/b4_marginal_diagnosis.py [--out DIR] [--boot 2000]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "scripts", "paper_campaign"), os.path.join(ROOT, "scripts"), os.path.join(ROOT, "src")]
import marginal as MG  # noqa: E402

ENG = "phi"
K = 97
TWO_PI = 2.0 * math.pi
W = TWO_PI / K
U = 1.0 / TWO_PI
M_MAX = 48
SIG0 = MG.sigma0(ENG)                                     # 0.15 rad
H_GRID = (0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0,
          2.5, 3.0)
CAMP_WINDOWS = ((1.0, 25.0), (25.0, 50.0), (50.0, 100.0), (1.0, 100.0))     # convergence sensitivity windows
STUDY_WINDOWS = ((5.0, 25.0), (30.0, 60.0), (60.0, 100.0), (1.0, 100.0))    # 2026-12-09 preregistered windows
ARM_NAME = {"abf": "ABF", "laplacian": "Diffusion", "linear": "Linear", "fr": "FR", "smc": "SMC-FR",
            "abf_w10": "ABF-w10"}
SEL = ("laplacian", "linear", "fr", "smc")
NOISE_MODES = (30, 48)                                    # modes with negligible signal: sampling-noise probe


# ------------------------------------------------------------------------------------------------------ helpers
def window_mean(t, x, lo, hi):
    """Trapezoid mean over the saves with lo <= t <= hi (identical to convergence_build.window_mean); x (T, ...)."""
    m = (t >= lo - 1e-9) & (t <= hi + 1e-9)
    tt, z = t[m], x[m]
    dt = np.diff(tt).reshape((-1,) + (1,) * (z.ndim - 1))
    return (dt * (z[:-1] + z[1:]) / 2.0).sum(0) / (tt[-1] - tt[0])


def paired(a, b, boot, rng, ratio=True):
    """Paired comparison of per-seed values b against a: median of 100 (b / a - 1) (or of b - a), percentile 95 %
    bootstrap CI of that median, number of seeds with b < a."""
    d = 100.0 * (b / a - 1.0) if ratio else (b - a)
    idx = rng.integers(0, d.size, size=(boot, d.size))
    med = np.median(d[idx], axis=1)
    return dict(median=float(np.median(d)), lo=float(np.percentile(med, 2.5)), hi=float(np.percentile(med, 97.5)),
                below=int(np.sum(b < a)), n=int(d.size))


def fmt(p, unit="%"):
    return f"{p['median']:+.1f}{unit} [{p['lo']:+.1f}, {p['hi']:+.1f}] {p['below']}/{p['n']}"


def counts_of(mh, N):
    return np.rint(np.asarray(mh, float) * N)


def exi(counts, h):
    return MG.l2_uniform(ENG, counts, h)


def modes(counts, grid):
    """a_m = sum_k f_k e^{i m phi_k}, m = 1..M_MAX, of the walker fractions f (..., K) -> (..., M_MAX) complex."""
    f = counts / counts.sum(-1, keepdims=True)
    E = np.exp(1j * np.outer(grid, np.arange(1, M_MAX + 1)))
    return f @ E


def lam(h):
    """Eigenvalues lambda_m(h), m = 1..M_MAX, of the column-normalised circulant binned kernel (1 for h = 0)."""
    A = MG._kernel(ENG, float(h))
    col = A[:, 0] * W                                     # unit mass
    x = (np.arange(K) + 0.5) * W
    return np.real(col @ np.exp(-1j * np.outer(x - x[0], np.arange(1, M_MAX + 1))))


def pooled_q(a):
    """Seed-pooled unbiased |E a|^2 over the seed axis -2 of a (..., S, M)."""
    S = a.shape[-2]
    s = a.sum(-2)
    return (np.abs(s) ** 2 - (np.abs(a) ** 2).sum(-2)) / (S * (S - 1))


def load(path, keys):
    with np.load(path, allow_pickle=True) as z:
        out = {k: np.asarray(z[k]) for k in keys if k in z.files}
        out["meta"] = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return out


_REF = {}


def reference():
    if not _REF:
        import analyze_alanine_1d as A1
        import calibrate_alanine as CA
        refs, l2 = CA._refs()
        F, wE, wU = refs["phi"]
        _REF.update(F=np.asarray(F, float), wE=np.asarray(wE, float), wU=np.asarray(wU, float), l2=l2,
                    kT=float(A1.references()["kT"]))
    return _REF


def bias_equilibrium(pmf, t, ramp_ps):
    """psi_eq fractions (T, S, K) of the bias r(t) A_t against the reference F: exp(-(F - r A) / kT), normalised."""
    R = reference()
    r = np.minimum(1.0, t / ramp_ps)[:, None, None]
    g = -(R["F"][None, None, :] - r * pmf) / R["kT"]
    g -= g.max(-1, keepdims=True)
    e = np.exp(g)
    return e / e.sum(-1, keepdims=True)


# ----------------------------------------------------------------------------------------------------- loaders
def campaign():
    ex = json.load(open(os.path.join(ROOT, "results/paper_campaign/convergence/meta/_export/alanine_phi.json")))
    N = int(ex["N"])
    arms, seeds0 = {}, None
    for arm, a in ex["arms"].items():
        parts = [load(os.path.join(ROOT, p["npz"]), ("times", "grid", "marg_hist", "pmf", "hist_untrusted_frac",
                                                     "ess_age", "events_cum")) for p in a["prov"]]
        seeds = sum([list(p["seeds"]) for p in a["prov"]], [])
        if seeds0 is None:
            seeds0 = seeds
        if seeds != seeds0:
            raise SystemExit(f"campaign {arm}: seeds not paired with the first arm")
        d = {k: np.concatenate([p[k] for p in parts], 1) for k in ("marg_hist", "pmf", "hist_untrusted_frac",
                                                                   "ess_age", "events_cum")}
        d.update(t=np.asarray(parts[0]["times"], float), grid=np.asarray(parts[0]["grid"], float),
                 knobs=a["prov"][0]["knobs"], N=N)
        d["counts"] = counts_of(d["marg_hist"], N)
        arms[arm] = d
    return arms, seeds0


def pilots():
    base = os.path.join(ROOT, "results/paper_campaign/alanine")
    out = {}
    for dd in sorted(glob.glob(os.path.join(base, "pilot_phi_*"))):
        name = os.path.basename(dd)
        f = glob.glob(os.path.join(dd, "raw", "*.npz"))
        if len(f) != 1:
            continue
        d = load(f[0], ("times", "seeds", "marg_hist", "pmf"))
        mt = re.match(r"pilot_phi_(\w+?)_m([\d.]+)_s([\d.]+)$", name)
        key = "abf" if name == "pilot_phi_abf" else (mt.group(1), float(mt.group(2)), float(mt.group(3)))
        N = int(d["meta"].get("n_replicas", 2048))
        out[key] = dict(t=np.asarray(d["times"], float), seeds=[int(s) for s in d["seeds"]], N=N,
                        counts=counts_of(d["marg_hist"], N), pmf=np.asarray(d["pmf"], float),
                        rate=float(d["meta"].get("fr_rate", float("nan"))), name=name)
    return out


def study():
    base = os.path.join(ROOT, "results/alanine_marginal")
    out = {}
    for arm in ("L_abf", "L_fr", "L_abf_m10", "L_fr_m10", "L_abf_m20", "L_fr_m20", "P00", "P01", "P10", "P11",
                "D_abf", "D_fr", "O_A0", "O_A1", "O_A2", "O_B0", "O_B1", "O_B2"):
        f = glob.glob(os.path.join(base, arm, "raw", "*.npz"))
        if len(f) != 1:
            print(f"study {arm}: {len(f)} raw files, skipped")
            continue
        d = load(f[0], ("times", "seeds", "marg_hist", "pmf"))
        N = int(d["meta"].get("n_replicas", 2048))
        out[arm] = dict(t=np.asarray(d["times"], float), seeds=[int(s) for s in d["seeds"]], N=N,
                        counts=counts_of(d["marg_hist"], N), pmf=np.asarray(d["pmf"], float))
    return out


# ---------------------------------------------------------------------------------------------------- analyses
def a1_bandwidth(C, boot, rng):
    """Section 1: paired change of the window-mean e_xi against ABF for every read-out bandwidth."""
    t = C["abf"]["t"]
    rows = []
    for h in H_GRID:
        e = {arm: exi(C[arm]["counts"], h) for arm in C}
        for lo, hi in CAMP_WINDOWS:
            a = window_mean(t, e["abf"], lo, hi)
            row = dict(h=h, window=[lo, hi], abf_median=float(np.median(a)), arms={})
            for arm in SEL + ("abf_w10",):
                row["arms"][arm] = paired(a, window_mean(t, e[arm], lo, hi), boot, rng)
            rows.append(row)
    return rows


def a1b_cells(C, boot, rng):
    """Section 1b: SMC-FR's own read-out, the walker histogram on 24 cells.  SMC-FR selects on 24 EQUAL cells of the
    continuous angle; the saved data are 97 bins, so the 24 cells are approximated by the 97 bins pooled as in the
    campaign TV (analyze_alanine_burnin.tv_uniform; 97 = 24 x 4 + 1, one cell has 5 bins).  TV and L2 on those cells."""
    import analyze_alanine_burnin as AB
    t = C["abf"]["t"]
    k = AB.TV_POOL["1d"]
    rows = []
    for metric in ("tv24", "l2_24"):
        val = {}
        for arm, d in C.items():
            mh = d["counts"] / d["counts"].sum(-1, keepdims=True)
            if metric == "tv24":
                val[arm] = AB.tv_uniform(mh, False, d["N"])[0]
            else:
                h, sizes = AB._pool_cells(mh, k, [mh.ndim - 1])
                q = sizes / sizes.sum()
                wc = q * TWO_PI                                            # cell widths
                val[arm] = np.sqrt((((h / wc - U) ** 2) * wc).sum(-1))
        for lo, hi in CAMP_WINDOWS:
            a = window_mean(t, val["abf"], lo, hi)
            row = dict(metric=metric, window=[lo, hi], abf_median=float(np.median(a)), arms={})
            for arm in SEL:
                row["arms"][arm] = paired(a, window_mean(t, val[arm], lo, hi), boot, rng)
            rows.append(row)
    return rows


def a2_modes(C, boot, rng):
    """Section 2: Fourier-mode decomposition, systematic (seed-pooled) vs per-seed power."""
    t = C["abf"]["t"]
    grid = C["abf"]["grid"]
    out = dict(identity_max_rel_err={}, windows={}, lambda2={})
    A = {arm: modes(C[arm]["counts"], grid) for arm in C}                 # (T, S, M)
    for h in (0.0, SIG0, 0.67):
        l2 = lam(h) ** 2
        out["lambda2"][str(h)] = l2.tolist()
        for arm in ("abf", "fr"):
            e2 = exi(C[arm]["counts"], h) ** 2
            e2m = (l2 * np.abs(A[arm]) ** 2).sum(-1) / math.pi
            out["identity_max_rel_err"][f"{arm}_h{h}"] = float(np.max(np.abs(e2m - e2) / e2))
    if max(out["identity_max_rel_err"].values()) > 1e-8:
        raise SystemExit(f"mode identity failed: {out['identity_max_rel_err']}")
    S = A["abf"].shape[1]
    for lo, hi in CAMP_WINDOWS:
        key = f"{lo:g}-{hi:g}"
        P = {arm: window_mean(t, np.abs(A[arm]) ** 2, lo, hi) for arm in A}              # (S, M) per seed
        Q = {arm: window_mean(t, pooled_q(A[arm]), lo, hi) for arm in A}                 # (M,) systematic
        # jackknife over seeds for the systematic e_sys^2 ratio arm / ABF at sigma0
        l2s = lam(SIG0) ** 2
        res = dict(P_mean={arm: P[arm].mean(0).tolist() for arm in P}, Q={arm: Q[arm].tolist() for arm in Q},
                   noise_factor={}, e_sys={}, e_var={}, e_mean2={}, dP_paired={}, sys_ratio={})
        for arm in A:
            lo_m, hi_m = NOISE_MODES
            res["noise_factor"][arm] = float(P[arm][:, lo_m - 1:hi_m].mean() * C[arm]["N"])
            for h in H_GRID:
                l2h = lam(h) ** 2
                es2 = float((l2h * Q[arm]).sum() / math.pi)
                em2 = float((l2h * P[arm].mean(0)).sum() / math.pi)
                res["e_sys"].setdefault(arm, {})[str(h)] = math.sqrt(max(es2, 0.0))
                res["e_mean2"].setdefault(arm, {})[str(h)] = em2
                res["e_var"].setdefault(arm, {})[str(h)] = math.sqrt(max(em2 - es2, 0.0))
        for arm in SEL + ("abf_w10",):
            d = P[arm] - P["abf"]                                         # (S, M) paired per-seed differences
            res["dP_paired"][arm] = dict(median=np.median(d, 0).tolist(), below=(d < 0).sum(0).tolist())
            rat = {}
            for h in (0.0, SIG0, 0.67, 1.5):
                l2h = lam(h) ** 2
                full = (l2h * Q[arm]).sum() / (l2h * Q["abf"]).sum()
                jk = []
                for s in range(S):
                    keep = np.arange(S) != s
                    qa = window_mean(t, pooled_q(A["abf"][:, keep]), lo, hi)
                    qb = window_mean(t, pooled_q(A[arm][:, keep]), lo, hi)
                    jk.append((l2h * qb).sum() / (l2h * qa).sum())
                jk = np.asarray(jk)
                se = math.sqrt((S - 1) / S * ((jk - jk.mean()) ** 2).sum())
                rat[str(h)] = dict(ratio_e_sys2=float(full), jackknife_se=float(se))
            res["sys_ratio"][arm] = rat
        # share of the paired e^2 difference carried by modes 1..3 at sigma0
        res["low_mode_share_sigma0"] = {}
        for arm in SEL:
            dm = (l2s * (P[arm] - P["abf"]).mean(0)) / math.pi
            tot = dm.sum()
            res["low_mode_share_sigma0"][arm] = dict(total_de2=float(tot), m1_3=float(dm[:3].sum()),
                                                     m1_6=float(dm[:6].sum()), m7_up=float(dm[6:].sum()))
        out["windows"][key] = res
    return out


def a3_a4_bias(C, boot, rng):
    """Sections 3-4: mean shapes and the bias-equilibrium decomposition (read-out kernel sigma0)."""
    R = reference()
    t = C["abf"]["t"]
    grid = C["abf"]["grid"]
    out = dict(shape={}, decomposition={}, untrusted_frac_after_25ps={}, e_F={})
    for arm, d in C.items():
        ramp = float(d["knobs"]["abf_warmup_steps"]) * float(d["knobs"]["dt"])
        p = MG.density(ENG, d["counts"], SIG0)                            # (T, S, K) walkers
        q = MG.density(ENG, bias_equilibrium(d["pmf"], t, ramp), SIG0)    # bias equilibrium, same kernel
        b, r = q - U, p - q
        nb2, nr2, cr = (b * b).sum(-1) * W, (r * r).sum(-1) * W, 2.0 * (r * b).sum(-1) * W
        e2 = ((p - U) ** 2).sum(-1) * W
        if not np.allclose(e2, nb2 + nr2 + cr, rtol=1e-9, atol=1e-14):
            raise SystemExit("decomposition does not add up")
        d["_dec"] = dict(e=np.sqrt(e2), b=np.sqrt(nb2), r=np.sqrt(nr2), cross=cr, e2=e2, b2=nb2, r2=nr2)
        d["_eF"] = R["l2"](d["pmf"], R["F"], R["wE"])
        d["_eFu"] = R["l2"](d["pmf"], R["F"], R["wU"])
        m = t >= 25.0
        out["untrusted_frac_after_25ps"][arm] = float(np.nanmax(d["hist_untrusted_frac"][m]))
        for lo, hi in CAMP_WINDOWS:
            key = f"{lo:g}-{hi:g}"
            sel = (t >= lo - 1e-9) & (t <= hi + 1e-9)
            out["shape"].setdefault(key, {})[arm] = dict(
                walkers_minus_u=(p[sel].mean((0, 1)) - U).tolist(), bias_eq_minus_u=(q[sel].mean((0, 1)) - U).tolist())
    out["phi_grid_deg"] = np.degrees(grid).tolist()
    for lo, hi in CAMP_WINDOWS:
        key = f"{lo:g}-{hi:g}"
        rows = {}
        for arm, d in C.items():
            D = d["_dec"]
            rows[arm] = {k: float(np.median(window_mean(t, D[k], lo, hi))) for k in ("e", "b", "r", "cross", "e2", "b2", "r2")}
            rows[arm]["e_F"] = float(np.median(window_mean(t, d["_eF"], lo, hi)))
            rows[arm]["e_F_u"] = float(np.median(window_mean(t, d["_eFu"], lo, hi)))
        for arm in SEL + ("abf_w10",):
            A0, B0 = C["abf"]["_dec"], C[arm]["_dec"]
            rows[arm]["vs_abf"] = dict(
                e=paired(window_mean(t, A0["e"], lo, hi), window_mean(t, B0["e"], lo, hi), boot, rng),
                b=paired(window_mean(t, A0["b"], lo, hi), window_mean(t, B0["b"], lo, hi), boot, rng),
                r=paired(window_mean(t, A0["r"], lo, hi), window_mean(t, B0["r"], lo, hi), boot, rng),
                cross_abs=paired(window_mean(t, A0["cross"], lo, hi), window_mean(t, B0["cross"], lo, hi), boot, rng,
                                 ratio=False),
                e_F=paired(window_mean(t, C["abf"]["_eF"], lo, hi), window_mean(t, C[arm]["_eF"], lo, hi), boot, rng),
                e_F_u=paired(window_mean(t, C["abf"]["_eFu"], lo, hi), window_mean(t, C[arm]["_eFu"], lo, hi), boot, rng))
        out["decomposition"][key] = rows
    # how well the bias equilibrium alone predicts the walkers' e_xi across seeds (25-100 ps)
    corr = {}
    for arm, d in C.items():
        x = window_mean(t, d["_dec"]["b"], 25.0, 100.0)
        y = window_mean(t, d["_dec"]["e"], 25.0, 100.0)
        corr[arm] = float(np.corrcoef(x, y)[0, 1])
    out["corr_b_e_25_100_across_seeds"] = corr
    # e_xi of the bias equilibrium vs uniform-weighted e_F, pooled over arms and seeds, 25-100 ps
    xs, ys = [], []
    for d in C.values():
        xs.append(window_mean(t, d["_eFu"], 25.0, 100.0)); ys.append(window_mean(t, d["_dec"]["b"], 25.0, 100.0))
    out["corr_eFu_b_25_100_pooled"] = float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1])
    xs = [window_mean(t, d["_eF"], 25.0, 100.0) for d in C.values()]
    out["corr_eF_b_25_100_pooled"] = float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1])
    # first-order identity: psi_eq = u (1 - delta / kT) => ||psi_eq - u||_L2 = e_F^u / (kT sqrt(2 pi)); and how
    # closely the WALKERS' e_xi follows e_F^u, per arm across seeds (window means, 25-100 ps)
    lin = {}
    for arm, d in C.items():
        fu = window_mean(t, d["_eFu"], 25.0, 100.0)
        bb = window_mean(t, d["_dec"]["b"], 25.0, 100.0)
        ee = window_mean(t, d["_dec"]["e"], 25.0, 100.0)
        pred = fu / (R["kT"] * math.sqrt(TWO_PI))
        lin[arm] = dict(b_over_linear_prediction_median=float(np.median(bb / pred)),
                        corr_b_eFu=float(np.corrcoef(bb, fu)[0, 1]), corr_exi_eFu=float(np.corrcoef(ee, fu)[0, 1]),
                        exi_over_linear_prediction_median=float(np.median(ee / pred)))
    out["linear_identity_25_100"] = lin
    return out


def a5_pilots(P, boot, rng):
    """Section 5: every calibration pilot against the pilot ABF (8 paired seeds)."""
    R = reference()
    if "abf" not in P:
        return []
    A = P["abf"]
    t = A["t"]
    ea = exi(A["counts"], SIG0)
    Fa = R["l2"](A["pmf"], R["F"], R["wE"])
    rows = []
    for key, d in P.items():
        if key == "abf":
            continue
        if d["seeds"] != A["seeds"] or not np.array_equal(d["t"], t):
            print(f"pilot {d['name']}: not paired with the pilot ABF, skipped")
            continue
        e = exi(d["counts"], SIG0)
        Fe = R["l2"](d["pmf"], R["F"], R["wE"])
        row = dict(method=key[0], mult=key[1], sigma=key[2], rate=d["rate"], name=d["name"])
        for lo, hi in CAMP_WINDOWS:
            row[f"exi_{lo:g}-{hi:g}"] = paired(window_mean(t, ea, lo, hi), window_mean(t, e, lo, hi), boot, rng)
        row["I_F_1-100"] = paired(window_mean(t, Fa, 1.0, 100.0), window_mean(t, Fe, 1.0, 100.0), boot, rng)
        rows.append(row)
    return rows


def a6_study(Sd, boot, rng):
    """Section 6: the 2026-12-09 arms re-scored with the KDE read-out (and h = 0, 0.67 for robustness)."""
    contrasts = (("L_fr", "L_abf", "normal comparison, cumulative estimator (replicates the campaign)"),
                 ("P01", "P00", "FR's direct effect under ABF's recorded bias history"),
                 ("P11", "P10", "FR's direct effect under FR's recorded bias history"),
                 ("P10", "P00", "FR's bias history alone, no FR"),
                 ("P11", "P00", "both (= the normal comparison, via the replays)"),
                 ("P00", "D_abf", "replay validation"),
                 ("P11", "D_fr", "replay validation"),
                 ("L_fr_m10", "L_abf_m10", "FR vs ABF, 10 ps forgetting estimator"),
                 ("L_fr_m20", "L_abf_m20", "FR vs ABF, 20 ps forgetting estimator"),
                 ("L_abf_m10", "L_abf", "forgetting vs cumulative, ABF"),
                 ("O_A1", "O_A0", "exact bias, C7eq start, FR 0.05"),
                 ("O_A2", "O_A0", "exact bias, C7eq start, FR 0.15"),
                 ("O_B1", "O_B0", "exact bias, tilted start, FR 0.05"),
                 ("O_B2", "O_B0", "exact bias, tilted start, FR 0.15"))
    rows = []
    for b, a, what in contrasts:
        if a not in Sd or b not in Sd:
            continue
        A, B = Sd[a], Sd[b]
        if A["seeds"] != B["seeds"] or not np.array_equal(A["t"], B["t"]):
            raise SystemExit(f"study {b} vs {a}: not paired")
        t = A["t"]
        wins = ((0.0, 5.0), (5.0, 20.0), (0.0, 20.0)) if a.startswith("O_") else STUDY_WINDOWS + CAMP_WINDOWS[:3]
        row = dict(b=b, a=a, what=what, windows={})
        for h in (0.0, SIG0, 0.67):
            ea, eb = exi(A["counts"], h), exi(B["counts"], h)
            for lo, hi in wins:
                row["windows"].setdefault(f"{lo:g}-{hi:g}", {})[str(h)] = paired(
                    window_mean(t, ea, lo, hi), window_mean(t, eb, lo, hi), boot, rng)
        rows.append(row)
    curves = {arm: dict(t=d["t"].tolist(), median=np.median(exi(d["counts"], SIG0), 1).tolist())
              for arm, d in Sd.items()}
    return rows, curves


# ------------------------------------------------------------------------------------------------------ output
def figures(out, C, res, study_curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"abf": "#222222", "laplacian": "#d55e00", "linear": "#009e73", "fr": "#0072b2", "smc": "#a23b72",
           "abf_w10": "#999999"}
    fig, ax = plt.subplots(2, 3, figsize=(13.5, 7.6))
    # (a) read-out bandwidth sweep, 25-50 and 50-100 ps
    for j, win in enumerate(("25-50", "50-100")):
        a = ax[0, j]
        for arm in SEL:
            hs, med, lo, hi = [], [], [], []
            for r in res["bandwidth"]:
                if f"{r['window'][0]:g}-{r['window'][1]:g}" == win:
                    p = r["arms"][arm]
                    hs.append(max(r["h"], 0.012)); med.append(p["median"]); lo.append(p["lo"]); hi.append(p["hi"])
            a.plot(hs, med, "o-", ms=3, color=col[arm], label=ARM_NAME[arm])
            a.fill_between(hs, lo, hi, color=col[arm], alpha=0.12, lw=0)
        a.axhline(0, color="k", lw=0.8)
        a.axvline(SIG0, color="k", ls=":", lw=0.8)
        a.set_xscale("log")
        a.set_xlabel("read-out bandwidth h (rad); leftmost point = raw histogram")
        a.set_ylabel("paired change of e_ξ vs ABF (%)")
        a.set_title(f"({'ab'[j]}) {win} ps: no bandwidth makes selection flatter")
        if j == 0:
            a.legend(fontsize=8)
    # (c) mode powers 25-50 ps
    a = ax[0, 2]
    m = np.arange(1, M_MAX + 1)
    w = res["modes"]["windows"]["25-50"]
    for arm in ("abf", "fr"):
        a.semilogy(m, np.maximum(np.asarray(w["Q"][arm]), 1e-7), "o-", ms=3, color=col[arm],
                   label=f"{ARM_NAME[arm]}: systematic |E a_m|²")
        a.semilogy(m, w["P_mean"][arm], "--", color=col[arm], lw=1, label=f"{ARM_NAME[arm]}: per-seed |a_m|²")
    a.axhline(1.0 / 2048, color="k", ls=":", lw=0.8, label="1/N (independent walkers)")
    l2 = np.asarray(res["modes"]["lambda2"][str(SIG0)])
    a2 = a.twinx()
    a2.plot(m, l2, color="#e69f00", lw=1)
    a2.set_ylabel("KDE weight λ_m² at σ₀", color="#e69f00")
    a.set_xlim(0.5, 20.5)
    a.set_xlabel("Fourier mode m")
    a.set_ylabel("mode power, mean over 25–50 ps")
    a.set_title("(c) FR's excess is in modes 1–3 (systematic)")
    a.legend(fontsize=7, loc="upper right")
    # (d) shapes 25-50 ps
    a = ax[1, 0]
    deg = np.asarray(res["bias"]["phi_grid_deg"])
    for arm in ("abf", "fr"):
        s = res["bias"]["shape"]["25-50"][arm]
        a.plot(deg, s["walkers_minus_u"], color=col[arm], label=f"{ARM_NAME[arm]}: walkers")
        a.plot(deg, s["bias_eq_minus_u"], ls="--", color=col[arm], label=f"{ARM_NAME[arm]}: bias equilibrium")
    a.axhline(0, color="k", lw=0.8)
    a.set_xlabel("φ (degrees)")
    a.set_ylabel("p(φ) − 1/2π, mean 25–50 ps (KDE σ₀)")
    a.set_title("(d) where the marginal deviates")
    a.legend(fontsize=7)
    # (e) decomposition over time, ABF vs FR
    a = ax[1, 1]
    t = C["abf"]["t"]
    for arm in ("abf", "fr"):
        D = C[arm]["_dec"]
        a.plot(t, np.median(D["e"], 1), color=col[arm], label=f"{ARM_NAME[arm]}: e_ξ (walkers)")
        a.plot(t, np.median(D["b"], 1), ls="--", color=col[arm], label=f"{ARM_NAME[arm]}: ‖ψ_eq − u‖ (bias)")
        a.plot(t, np.median(D["r"], 1), ls=":", color=col[arm], label=f"{ARM_NAME[arm]}: ‖p − ψ_eq‖ (lag)")
    a.set_yscale("log")
    a.set_ylim(0.01, 1.0)
    a.set_xlabel("time (ps)")
    a.set_ylabel("L² distance (rad^-1/2), seed median")
    a.set_title("(e) bias equilibrium vs lag")
    a.legend(fontsize=7)
    # (f) replay 2x2 (study, KDE sigma0)
    a = ax[1, 2]
    sty = {"P00": ("#222222", "-", "ABF's bias, no FR"), "P01": ("#222222", "--", "ABF's bias, FR"),
           "P10": ("#0072b2", "-", "FR's bias, no FR"), "P11": ("#0072b2", "--", "FR's bias, FR")}
    for arm, (c, ls, lab) in sty.items():
        if arm in study_curves:
            a.plot(study_curves[arm]["t"], study_curves[arm]["median"], color=c, ls=ls, label=lab)
    a.set_yscale("log")
    a.set_xlabel("time (ps)")
    a.set_ylabel("e_ξ (KDE σ₀), seed median")
    a.set_title("(f) replayed bias: FR flattens under either history")
    a.legend(fontsize=7)
    fig.suptitle("B4 alanine, ξ = φ: the selection arms' later marginal deficit is a bias-history effect, not a read-out effect",
                 fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"b4_marginal_diagnosis.{ext}"), dpi=150)
    plt.close(fig)
    # pilot map
    if res["pilots"]:
        fig, a = plt.subplots(1, 2, figsize=(11, 4.2))
        mk = {0.15: "o", 0.67: "s", 1.18: "^"}
        mc = {"fr": "#0072b2", "linear": "#009e73", "laplacian": "#d55e00"}
        for j, win in enumerate(("25-50", "50-100")):
            for r in res["pilots"]:
                x = r["I_F_1-100"]["median"]
                y = r[f"exi_{win}"]["median"]
                a[j].scatter(x, y, marker=mk.get(r["sigma"], "x"), color=mc.get(r["method"], "k"),
                             s=12 + 10 * math.log2(r["mult"] * 64 + 1), alpha=0.8)
            a[j].axhline(0, color="k", lw=0.8); a[j].axvline(0, color="k", lw=0.8)
            a[j].set_xlabel("paired change of Ī_F [1, 100] vs pilot ABF (%)")
            a[j].set_ylabel(f"paired change of e_ξ {win} ps (%)")
            a[j].set_title(f"calibration pilots, {win} ps (8 seeds each)")
        from matplotlib.lines import Line2D
        h = [Line2D([], [], ls="", marker=mk[s], color="k", label=f"selection bandwidth {s}") for s in mk]
        h += [Line2D([], [], ls="", marker="o", color=c, label=ARM_NAME.get(k, k)) for k, c in mc.items()]
        a[1].legend(handles=h, fontsize=7)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(out, f"b4_pilots.{ext}"), dpi=150)
        plt.close(fig)


def report(out, res):
    L = ["# B4 (alanine, ξ = φ) marginal diagnosis — generated tables",
         "",
         f"Generated by `scripts/paper_campaign/b4_marginal_diagnosis.py` ({res['generated_utc']}). Read-only. Paired change",
         "= median over seeds of 100 (b / a − 1), percentile-bootstrap 95 % CI of that median, seeds with b < a.",
         f"Read-out KDE bandwidth σ₀ = {SIG0} rad unless stated; h = 0 is the raw histogram. Interpretation:",
         "`docs/paper_campaign/B4_MARGINAL.md`.", ""]
    L += ["## 1. Read-out bandwidth (campaign, 32 seeds): FR / all selection arms vs ABF", ""]
    for win in ("25-50", "50-100", "1-25", "1-100"):
        L += [f"### window {win} ps", "", "| h (rad) | ABF median e_ξ | Diffusion | Linear | FR | SMC-FR |", "|---|---|---|---|---|---|"]
        for r in res["bandwidth"]:
            if f"{r['window'][0]:g}-{r['window'][1]:g}" == win:
                L.append(f"| {r['h']:g} | {r['abf_median']:.4f} | " + " | ".join(fmt(r["arms"][a]) for a in SEL) + " |")
        L.append("")
    L += ["## 1b. SMC-FR's own read-out: walker histogram on 24 cells (97 bins pooled; campaign, 32 seeds)", "",
          "| metric | window | ABF median | Diffusion | Linear | FR | SMC-FR |", "|---|---|---|---|---|---|---|"]
    for r in res["cells"]:
        L.append(f"| {r['metric']} | {r['window'][0]:g}-{r['window'][1]:g} | {r['abf_median']:.4f} | "
                 + " | ".join(fmt(r["arms"][a]) for a in SEL) + " |")
    L += ["", "## 2. Fourier modes (campaign)", "",
          f"Identity e_ξ² = (1/π) Σ λ_m² |a_m|² checked: max rel. error {max(res['modes']['identity_max_rel_err'].values()):.1e}.",
          "", "Seed-pooled systematic e_sys (no within-seed noise) and per-seed spread e_var, medians of the window means:", "",
          "| window | arm | e_sys h=0 | e_sys σ₀ | e_sys 0.67 | e_var σ₀ | noise factor N·|a_m|² (m 30–48) |", "|---|---|---|---|---|---|---|"]
    for win, w in res["modes"]["windows"].items():
        for arm in ("abf",) + SEL:
            L.append(f"| {win} | {ARM_NAME[arm]} | {w['e_sys'][arm]['0.0']:.4f} | {w['e_sys'][arm][str(SIG0)]:.4f} | "
                     f"{w['e_sys'][arm]['0.67']:.4f} | {w['e_var'][arm][str(SIG0)]:.4f} | {w['noise_factor'][arm]:.2f} |")
    L += ["", "Ratio of systematic power e_sys² (arm / ABF) ± jackknife s.e.:", "",
          "| window | arm | h = 0 | h = σ₀ | h = 0.67 | h = 1.5 |", "|---|---|---|---|---|---|"]
    for win, w in res["modes"]["windows"].items():
        for arm in SEL:
            r = w["sys_ratio"][arm]
            L.append(f"| {win} | {ARM_NAME[arm]} | " + " | ".join(
                f"{r[h]['ratio_e_sys2']:.2f} ± {r[h]['jackknife_se']:.2f}" for h in ("0.0", str(SIG0), "0.67", "1.5")) + " |")
    L += ["", "Share of the mean paired e_ξ² difference (arm − ABF) at σ₀ carried by low modes:", "",
          "| window | arm | Δe² total | modes 1–3 | modes 1–6 | modes ≥ 7 |", "|---|---|---|---|---|---|"]
    for win, w in res["modes"]["windows"].items():
        for arm in SEL:
            s = w["low_mode_share_sigma0"][arm]
            L.append(f"| {win} | {ARM_NAME[arm]} | {s['total_de2']:.2e} | {s['m1_3']:.2e} | {s['m1_6']:.2e} | {s['m7_up']:.2e} |")
    L += ["", "## 4. Bias-equilibrium decomposition (campaign, KDE σ₀)", "",
          f"Largest untrusted-bin fraction after 25 ps: {res['bias']['untrusted_frac_after_25ps']}.",
          f"Across seeds (25–100 ps), corr(‖ψ_eq − u‖, e_ξ): {res['bias']['corr_b_e_25_100_across_seeds']}.",
          f"Pooled over arms and seeds (25–100 ps): corr(e_F uniform weight, ‖ψ_eq − u‖) = {res['bias']['corr_eFu_b_25_100_pooled']:.2f};"
          f" corr(e_F equilibrium weight, ‖ψ_eq − u‖) = {res['bias']['corr_eF_b_25_100_pooled']:.2f} (a between-arm"
          " contrast, not a relation).", "",
          "First-order identity ‖ψ_eq − u‖ ≈ e_F^u / (kT √(2π)) and the walkers' e_ξ against e_F^u, per arm across seeds"
          " (window means 25–100 ps):", "",
          "| arm | ‖ψ_eq − u‖ / prediction (median) | corr(‖ψ_eq − u‖, e_F^u) | e_ξ / prediction (median) | corr(e_ξ, e_F^u) |",
          "|---|---|---|---|---|"] + [
          f"| {ARM_NAME[a]} | {v['b_over_linear_prediction_median']:.2f} | {v['corr_b_eFu']:.2f} | "
          f"{v['exi_over_linear_prediction_median']:.2f} | {v['corr_exi_eFu']:.2f} |"
          for a, v in res["bias"]["linear_identity_25_100"].items()] + [""]
    for win, rows in res["bias"]["decomposition"].items():
        L += [f"### window {win} ps (seed medians of window means; paired changes vs ABF)", "",
              "| arm | e_ξ | ‖ψ_eq − u‖ (bias) | ‖p − ψ_eq‖ (lag) | 2⟨r, b⟩ | e_F | e_F uniform w. | Δe_ξ | Δ bias | Δ lag | Δ cross (abs) | Δe_F | Δe_F^u |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm in ("abf",) + SEL + ("abf_w10",):
            r = rows[arm]
            base = f"| {ARM_NAME[arm]} | {r['e']:.4f} | {r['b']:.4f} | {r['r']:.4f} | {r['cross']:+.5f} | {r['e_F']:.3f} | {r['e_F_u']:.3f} |"
            if "vs_abf" in r:
                v = r["vs_abf"]
                base += (f" {fmt(v['e'])} | {fmt(v['b'])} | {fmt(v['r'])} | {v['cross_abs']['median']:+.5f} |"
                         f" {fmt(v['e_F'])} | {fmt(v['e_F_u'])} |")
            else:
                base += " | | | | | |"
            L.append(base)
        L.append("")
    if res["pilots"]:
        L += ["## 5. Calibration pilots (8 seeds each, paired with the pilot ABF; e_ξ at σ₀)", "",
              "| method | sel. bandwidth | rate mult. | rate | Δe_ξ 1–25 | Δe_ξ 25–50 | Δe_ξ 50–100 | Δe_ξ 1–100 | ΔĪ_F 1–100 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(res["pilots"], key=lambda r: (r["method"], r["sigma"], r["mult"])):
            L.append(f"| {ARM_NAME.get(r['method'], r['method'])} | {r['sigma']:g} | {r['mult']:g} | {r['rate']:.4g} | "
                     + " | ".join(fmt(r[f"exi_{w}"]) for w in ("1-25", "25-50", "50-100", "1-100"))
                     + f" | {fmt(r['I_F_1-100'])} |")
        n_flat = sum(1 for r in res["pilots"] if r["exi_25-50"]["median"] < 0 and r["exi_50-100"]["median"] < 0)
        L += ["", f"Pilots with a flatter marginal than ABF in both 25–50 and 50–100 ps (median): {n_flat} of {len(res['pilots'])}.", ""]
    L += ["## 6. 2026-12-09 study arms re-scored (16 seeds)", ""]
    for r in res["study"]:
        L += [f"### {r['b']} vs {r['a']}: {r['what']}", "", "| window | h = 0 (histogram) | h = σ₀ | h = 0.67 |", "|---|---|---|---|"]
        for win, v in r["windows"].items():
            L.append(f"| {win} | {fmt(v['0.0'])} | {fmt(v[str(SIG0)])} | {fmt(v['0.67'])} |")
        L.append("")
    open(os.path.join(out, "REPORT.md"), "w").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "paper_campaign", "b4_marginal"))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--skip", default="", help="comma list of sections to skip: pilots,study")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(20261217)
    t0 = time.time()
    C, seeds = campaign()
    print(f"campaign loaded: {list(C)} x {len(seeds)} seeds ({time.time() - t0:.0f} s)", flush=True)
    res = dict(generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), sigma0=SIG0, h_grid=list(H_GRID),
               campaign_seeds=seeds)
    res["bandwidth"] = a1_bandwidth(C, a.boot, rng)
    res["cells"] = a1b_cells(C, a.boot, rng)
    print(f"1 bandwidth done ({time.time() - t0:.0f} s)", flush=True)
    res["modes"] = a2_modes(C, a.boot, rng)
    print(f"2 modes done ({time.time() - t0:.0f} s)", flush=True)
    res["bias"] = a3_a4_bias(C, a.boot, rng)
    print(f"3-4 bias done ({time.time() - t0:.0f} s)", flush=True)
    skip = set(filter(None, a.skip.split(",")))
    res["pilots"] = [] if "pilots" in skip else a5_pilots(pilots(), a.boot, rng)
    print(f"5 pilots done ({time.time() - t0:.0f} s)", flush=True)
    res["study"], curves = ([], {}) if "study" in skip else a6_study(study(), a.boot, rng)
    res["study_curves"] = curves
    print(f"6 study done ({time.time() - t0:.0f} s)", flush=True)
    json.dump(res, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    report(a.out, res)
    figures(a.out, C, res, curves)
    print(f"B4_DIAGNOSIS_DONE {time.time() - t0:.0f} s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
