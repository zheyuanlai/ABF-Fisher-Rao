#!/usr/bin/env python
"""Analysis of the alanine burn-in / FR-timing / three-CV study (docs/ALANINE_BURNIN.md).  Safe on partial data.

    python scripts/analyze_alanine_burnin.py [--no-figs]

Arms come from three roots (all projected 1-D ABF or 2-D histogram ABF, c_min 800):
  results/alanine_burnin    this study (1-D stages W_*, T_*, C_*; 2-D stages D2_*)
  results/alanine_1d_v2     phi/psi projected ABF (ramp 5 ps), FR 0.02 / 0.15 from 0.5 ps, exact-bias runs
  results/alanine_histogram 2-D histogram ABF ramp 0 / 1 / 5 ps and FR 0.02 / 0.15 from 0.5 ps (ramp 5)
e_F: equilibrium-weighted aligned L2 vs the full 1-D reference marginal (1-D) or the raw 97 x 97 reference (2-D,
8 kT mask; endpoint floor = the reference's own bootstrap noise).  Paired statistic: per-seed (b - a) / a.
Writes results/alanine_burnin/analysis/{SCOREBOARD.md, summary.json, fig_*.png}; the frozen selection
(docs/ALANINE_BURNIN.md section 6) goes to results/alanine_burnin/analysis/selection.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, os.path.join(SCRIPTS, "..", "src"))

import analyze_alanine_1d as A1                                                       # noqa: E402
from analyze_fr_start_timing import FLOORS, integrate, paired_stats, verdict          # noqa: E402

ROOT = os.path.abspath(os.path.join(SCRIPTS, ".."))
BI = os.path.join(ROOT, "results/alanine_burnin")
OUT = os.path.join(BI, "analysis")
SOURCES = [
    ("v2", os.path.join(ROOT, "results/alanine_1d_v2"),
     {"phi_pabf", "phi_pabf_u02", "phi_pabf_u15", "phi_oracle_c7eq", "psi_pabf", "psi_pabf_u02", "psi_pabf_u15",
      "psi_oracle_c7eq"}),
    ("h", os.path.join(ROOT, "results/alanine_histogram"), {"hA_c800_w0", "hA_c800_w1", "hA_c800_w5", "hu02_t0", "hu15_t0"}),
    ("bi", BI, None),
]
WINDOWS = {"IF": (1.0, 100.0), "I_early": (1.0, 20.0), "I_mid": (20.0, 50.0), "I_late": (50.0, 100.0)}
AT = (2, 5, 10, 20, 50, 100)
EPS_PHI = (0.5, 0.4)
PERSIST_PS = 10.0
KEEP = ("pmf", "mean_force", "times", "temperature", "ess_age", "wmax", "total_events", "first_hit", "basin_frac", "marg_hist",
        "joint_hist", "kl_uniform", "events_cum", "seeds")


# ----------------------------------------------------------------------------- loading
def load_all():
    runs = {}
    for tag, root, only in SOURCES:
        for f in sorted(glob.glob(os.path.join(root, "*", "raw", "*.npz"))):
            st = os.path.basename(os.path.dirname(os.path.dirname(f)))
            if only is not None and st not in only:
                continue
            d = np.load(f, allow_pickle=True)
            if "final_pmf" not in d.files:
                continue
            meta = json.loads(str(d["meta"]))
            data = {k: np.asarray(d[k]) for k in KEEP if k in d.files}
            runs[f"{tag}:{st}"] = dict(stage=st, tag=tag, data=data, meta=meta, path=f, t=np.asarray(d["times"], float),
                                       two_d=data["pmf"].ndim == 4)
    return runs


def info(run):
    m = run["meta"]
    two_d = run["two_d"]
    return dict(method=m["method"], cv="2d" if two_d else m["cv"],
                frozen=m.get("bias_mode", "adaptive") == "frozen",
                warmup_ps=float(m.get("abf_warmup_steps", 5000)) * 1e-3,
                fr_rate=float(m.get("fr_rate", 0.02)) if m["method"] != "abf" else 0.0,
                fr_start_ps=max(float(m.get("fr_start_steps", 0)) * 1e-3, float(m.get("fr_every", 500)) * 1e-3)
                if m["method"] != "abf" else float("nan"),
                fr_stop_ps=float(m.get("fr_stop_steps", 0) or 0) * 1e-3 if m["method"] != "abf" else float("nan"),
                fr_every=int(m.get("fr_every", 500)), c_min=float(m.get("abf_min_count", 800.0)),
                block=tuple(int(s) for s in m["seeds"]), N=int(m["n_replicas"]), n_steps=int(m["n_steps"]))


def label(run):
    i = info(run)
    if i["frozen"]:
        return "exact bias"
    s = f"ramp {i['warmup_ps']:g}"
    if i["method"] == "abf":
        return "ABF " + s
    s = f"FR {i['fr_rate']:g} " + s + f", start {i['fr_start_ps']:g}"
    if i["fr_stop_ps"] > 0:
        s += f", stop {i['fr_stop_ps']:g}"
    return s


# ----------------------------------------------------------------------------- errors
def _aligned_l2_batch(F, Fref, w):
    """Vectorised alanine.metrics_ala.aligned_l2 over leading axes (F finite everywhere)."""
    ok = (w > 0) & np.isfinite(Fref)
    if not np.isfinite(F[..., ok]).all():
        raise ValueError("non-finite estimate on the scored cells")
    d = F[..., ok] - Fref[ok]
    ww = w[ok] / w[ok].sum()
    c = (d * ww).sum(-1, keepdims=True)
    return np.sqrt(((d - c) ** 2 * ww).sum(-1))


def errors(runs):
    refs = A1.references()
    mfr, mf_checks = mf_references(refs)
    refs["mf"], refs["mf_checks"], refs["tv_floor"] = mfr, mf_checks, {}
    two = {k: r for k, r in runs.items() if info(r)["cv"] == "2d"}
    floor2d = float("nan")
    import torch
    from alkanes import poisson2d as ps
    dz = 2 * math.pi / refs["n"]
    for k, r in two.items():
        R2 = mfr["2d"]
        pmf = torch.as_tensor(r["data"]["pmf"].astype(float))
        s1, s2 = ps.spectral_gradient(pmf, dz, dz)              # = the projected (applied, unramped) field exactly
        r["e_mf"] = np.sqrt((R2["w"] * ((s1.numpy() - R2["G1"]) ** 2 + (s2.numpy() - R2["G2"]) ** 2)).sum((-2, -1)))
        if r["stage"] in MF_REF_2D_ARMS and r["tag"] == "h":
            r["e_mf"] = r["e_mf"] * np.nan                       # its late samples are in the reference
        r["tv"], refs["tv_floor"]["2d"] = tv_uniform(r["data"]["marg_hist"], True, info(r)["N"])
        r["data"].pop("marg_hist", None)
    if two:
        import analyze_alanine_histogram as AH
        ctx = AH.error_series(two)
        floor2d = ctx["reference_noise_floor_raw"]
        for r in two.values():
            r["e"] = r["e"]["raw"]
    for k, r in runs.items():
        i = info(r)
        if i["cv"] == "2d":
            continue
        pk = refs[i["cv"]]["pack"]
        pmf = r["data"].pop("pmf")
        r["e"] = _aligned_l2_batch(pmf.astype(float), pk["F"], pk["weights"]["equilibrium"])
        R1 = mfr[i["cv"]]
        mfa = r["data"].pop("mean_force").astype(float)
        mfa = mfa - mfa.mean(-1, keepdims=True)                    # applied (projected) force = d PMF / d xi
        r["e_mf"] = np.sqrt((R1["w"] * (mfa - R1["G"]) ** 2).sum(-1))
        if i["frozen"]:
            r["e_mf"] = r["e_mf"] * np.nan                       # exact-bias runs: passive estimate / the reference itself
        r["tv"], refs["tv_floor"][i["cv"]] = tv_uniform(r["data"]["marg_hist"], False, i["N"])
        mh = r["data"]["marg_hist"].astype(float)
        dz = 2 * math.pi / mh.shape[-1]
        p = mh / mh.sum(-1, keepdims=True) / dz
        r["exi"] = np.sqrt(((p - 1.0 / (2 * math.pi)) ** 2 * dz).sum(-1))
        if not i["frozen"]:
            rr = dict(data=r["data"], meta=r["meta"], t=r["t"])
            r["dcond"] = A1.cond_distance(rr, refs)
            if i["cv"] == "psi":
                jh = r["data"]["joint_hist"].astype(float)
                r["mass_pos"] = jh[:, :, refs["grid"] > 0, :].sum((2, 3)) / i["N"]
        r["data"].pop("joint_hist", None)
    return refs, floor2d


# ----------------------------------------------------------------------------- mean force + marginal
MF_REF_1D = {"phi": ("phi_oracle_c7eq", (20.0, 100.0)), "psi": ("psi_oracle_eq", (5.0, 50.0))}
MF_REF_2D_ARMS = ("hA_c800_w1", "hu02_t5", "hu02_t20")     # never scored for the mean force (circular)
MF_REF_2D_WIN = (50.0, 100.0)
TV_POOL = {"1d": 4, "2d": 8}        # 97 cells -> 24 bins of ~15 deg (1-D), 12 x 12 cells of ~30 deg (2-D)


def _win_idx(t, w):
    return int(np.argmin(np.abs(t - w[0]))), int(np.argmin(np.abs(t - w[1])))


def mf_references(refs):
    """Reference mean force per CV, NOT the central difference of the MBAR surface (its noise, 1.26 kJ/mol/rad on
    phi, is as large as ABF's own error at 100 ps).  Instead: the bin mean force of independent EQUILIBRIUM samples,
    i.e. the quantity the histogram estimator converges to.
      phi:  the exact-bias run (frozen -F_ref(phi)), window [20, 100] ps, 16 seeds pooled
      psi:  the exact-bias run started AT the oracle equilibrium (A2), window [5, 50] ps, 4 seeds
      2d:   late window [50, 100] ps of three 2-D histogram runs (ABF ramp 1, FR 0.02 from 5 and 20 ps) that are
            never scored on the mean force; adaptive-box rule (c_min 800) on the pooled sums, Poisson-projected.
    Every reference is checked against MBAR: its TI integral vs F_ref (aligned L2, equilibrium weight) and its rms
    difference from MBAR's central difference (should be ~ MBAR's derivative noise)."""
    import torch
    out, checks = {}, {}
    dz = 2 * math.pi / refs["n"]
    for cv, (st, win) in MF_REF_1D.items():
        f = glob.glob(os.path.join(ROOT, "results/alanine_1d_v2", st, "raw", "*.npz"))[0]
        d = np.load(f, allow_pickle=True); t = np.asarray(d["times"], float); ia, ib = _win_idx(t, win)
        fs_r = d["acc_fs"][ib].astype(float) - d["acc_fs"][ia].astype(float)
        cs_r = d["acc_cs"][ib].astype(float) - d["acc_cs"][ia].astype(float)
        if cs_r.sum(0).min() < 800:
            raise ValueError(f"{cv} reference: a bin has < 800 samples")
        g = fs_r.sum(0) / cs_r.sum(0); g = g - g.mean()
        gr = fs_r / np.maximum(cs_r, 1); gr = gr - gr.mean(-1, keepdims=True)
        w = refs[cv]["pack"]["weights"]["equilibrium"]; ww = np.where(np.isfinite(w), w, 0.0); ww = ww / ww.sum()
        se = np.sqrt((ww * gr.std(0, ddof=1) ** 2 / gr.shape[0]).sum())
        F_ti = A1_pmf(g, dz)
        G_mbar = (np.roll(refs[cv]["full"], -1) - np.roll(refs[cv]["full"], 1)) / (2 * dz)
        ok = np.isfinite(G_mbar) & (ww > 0)
        out[cv] = dict(G=g, w=ww, se=float(se))
        checks[cv] = dict(source=f"{st} {win}", n_seeds=int(fs_r.shape[0]), se_weighted_rms=float(se),
                          ti_vs_Fref=float(_aligned_l2_batch(F_ti[None], refs[cv]["pack"]["F"], w)[0]),
                          rms_vs_mbar_central_diff=float(np.sqrt((ww[ok] * (g[ok] - G_mbar[ok]) ** 2).sum() / ww[ok].sum())))
    # 2-D
    from alanine.core2d_ala import adaptive_box_mean_force
    from alkanes import poisson2d as ps
    F1 = F2 = C = None; per_arm = []
    for st in MF_REF_2D_ARMS:
        f = glob.glob(os.path.join(ROOT, "results/alanine_histogram", st, "raw", "*.npz"))[0]
        d = np.load(f, allow_pickle=True); t = np.asarray(d["times"], float); ia, ib = _win_idx(t, MF_REF_2D_WIN)
        a1 = (d["acc_f1s"][ib].astype(float) - d["acc_f1s"][ia].astype(float)).sum(0)
        a2 = (d["acc_f2s"][ib].astype(float) - d["acc_f2s"][ia].astype(float)).sum(0)
        c = (d["acc_csum"][ib].astype(float) - d["acc_csum"][ia].astype(float)).sum(0)
        per_arm.append((a1, a2, c))
        F1, F2, C = (a1, a2, c) if F1 is None else (F1 + a1, F2 + a2, C + c)

    def proj(a1, a2, c):
        g1, g2, den, _ = adaptive_box_mean_force(torch.as_tensor(a1), torch.as_tensor(a2), torch.as_tensor(c), 4, 800.0)
        tr = den >= 800.0
        g1 = torch.where(tr, g1, torch.zeros_like(g1)); g2 = torch.where(tr, g2, torch.zeros_like(g2))
        B, G1, G2 = ps.poisson_projection(g1, g2, dz, dz)
        return B.numpy(), G1.numpy(), G2.numpy(), float(tr.double().mean())
    B, G1, G2, trust = proj(F1, F2, C)
    pk2 = build_masks_2d(refs)
    w2 = pk2["weights"]["equilibrium"]; ww2 = np.where(np.isfinite(w2), w2, 0.0); ww2 = ww2 / ww2.sum()
    arms = [proj(*x) for x in per_arm]
    spread = np.mean([np.sqrt((ww2 * ((a[1] - G1) ** 2 + (a[2] - G2) ** 2)).sum()) for a in arms])
    se2 = float(spread / math.sqrt(len(arms) - 1))          # leave-in spread of an arm about the pool, / sqrt(k-1)
    Fr = refs["F2"]
    Gm1 = (np.roll(Fr, -1, 0) - np.roll(Fr, 1, 0)) / (2 * dz); Gm2 = (np.roll(Fr, -1, 1) - np.roll(Fr, 1, 1)) / (2 * dz)
    ok = np.isfinite(Gm1) & np.isfinite(Gm2) & (ww2 > 0)
    out["2d"] = dict(G1=G1, G2=G2, w=ww2, se=se2)
    checks["2d"] = dict(source=f"{', '.join(MF_REF_2D_ARMS)} {MF_REF_2D_WIN}", trusted_frac=trust, se_weighted_rms=se2,
                        ti_vs_Fref=float(_aligned_l2_batch(B[None], pk2["F"], w2)[0]),
                        rms_vs_mbar_central_diff=float(np.sqrt((ww2[ok] * ((G1 - Gm1)[ok] ** 2 + (G2 - Gm2)[ok] ** 2)).sum() / ww2[ok].sum())))
    return out, checks


def A1_pmf(g, dz):
    """The engine's periodic trapezoid integral of a closed bin force (alkanes.periodic.free_energy_from_mean_force)."""
    import torch
    from alkanes import periodic as per
    grid = torch.as_tensor(-math.pi + (np.arange(len(g)) + 0.5) * dz)
    return per.free_energy_from_mean_force(torch.as_tensor(g)[None], grid, dz)[0].numpy()


def build_masks_2d(refs):
    from alanine.metrics_ala import build_masks
    if "pack2" not in refs:
        refs["pack2"] = build_masks(refs["F2"], refs["kT"])
    return refs["pack2"]


def _pool_cells(a, k, axes):
    """Sum blocks of k cells along each axis in ``axes`` (the remainder joins the last block); also the block sizes."""
    sizes = None
    for ax in axes:
        n = a.shape[ax]; nb = n // k
        idx = np.minimum(np.arange(n) // k, nb - 1)
        a = np.stack([a.take(np.nonzero(idx == b)[0], axis=ax).sum(ax) for b in range(nb)], ax)
        sz = np.bincount(idx).astype(float)
        sizes = sz if sizes is None else np.multiply.outer(sizes, sz)
    return a, sizes


def tv_uniform(marg, two_d, N):
    """Total-variation distance of the instantaneous walker histogram of xi from uniform, on coarse cells, and its
    finite-K floor E[TV] = 0.5 sum sqrt(2 q (1 - q) / (pi K)) (normal approximation of the multinomial)."""
    k = TV_POOL["2d" if two_d else "1d"]
    axes = (-2, -1) if two_d else (-1,)
    h, sizes = _pool_cells(marg.astype(float), k, [a % marg.ndim for a in axes])
    q = sizes / sizes.sum()
    p = h / h.sum(axis=tuple(range(h.ndim - len(axes), h.ndim)), keepdims=True)
    tv = 0.5 * np.abs(p - q).sum(axis=tuple(range(h.ndim - len(axes), h.ndim)))
    floor = 0.5 * np.sqrt(2 * q * (1 - q) / (math.pi * N)).sum()
    return tv, float(floor)


POOL_AX = {"ess_age": 1, "wmax": 1, "total_events": 0, "first_hit": 0, "basin_frac": 1, "marg_hist": 1,
           "kl_uniform": 1, "events_cum": 1, "seeds": 0}


def pool_blocks(runs):
    """Stage C runs as two 16-seed blocks per arm (stage names ending _A / _B, same knobs, different seeds, init
    ensembles and dynamics streams).  Concatenate each pair along the seed axis into one arm named without the
    suffix; the blocks themselves leave the table."""
    for k in sorted(runs):
        if not (k.startswith("bi:") and k.endswith("_A")):
            continue
        kb = k[:-2] + "_B"
        if kb not in runs:
            continue
        A, B = runs[k], runs[kb]
        ia, ib = info(A), info(B)
        for f in ("method", "cv", "warmup_ps", "fr_rate", "fr_stop_ps", "c_min", "n_steps"):
            if not (ia[f] == ib[f] or (isinstance(ia[f], float) and math.isnan(ia[f]) and math.isnan(ib[f]))):
                raise ValueError(f"cannot pool {k} and {kb}: {f} differs ({ia[f]} vs {ib[f]})")
        if not np.allclose(A["t"], B["t"]):
            raise ValueError(f"cannot pool {k} and {kb}: save times differ")
        data = {}
        for f, v in A["data"].items():
            if f in POOL_AX:
                data[f] = np.concatenate([v, B["data"][f]], POOL_AX[f])
            elif f == "temperature":
                data[f] = 0.5 * (np.asarray(v, float) + np.asarray(B["data"][f], float))
        meta = dict(A["meta"]); meta["seeds"] = list(A["meta"]["seeds"]) + list(B["meta"]["seeds"])
        meta["clip_fraction"] = max(float(A["meta"].get("clip_fraction", 0)), float(B["meta"].get("clip_fraction", 0)))
        meta["rng_seed"] = [A["meta"].get("rng_seed"), B["meta"].get("rng_seed")]
        P = dict(stage=A["stage"][:-2], tag="bi", data=data, meta=meta, path=[A["path"], B["path"]], t=A["t"],
                 two_d=A["two_d"], e=np.concatenate([A["e"], B["e"]], 1))
        for f in ("exi", "mass_pos", "e_mf", "tv"):
            if f in A:
                P[f] = np.concatenate([A[f], B[f]], 1)
        if "dcond" in A:
            P["dcond"] = {w: {g: np.concatenate([A["dcond"][w][g], B["dcond"][w][g]], 0) for g in A["dcond"][w]}
                          for w in A["dcond"]}
        runs[k[:-2]] = P
        del runs[k], runs[kb]
    return runs


# ----------------------------------------------------------------------------- per-arm metrics
def tau_eps(t, e, eps, hold=PERSIST_PS):
    """First save t with e <= eps at every save in [t, t + hold]; NaN = censored (no such t with t + hold <= T)."""
    T = float(t[-1]); out = np.full(e.shape[1], np.nan)
    for r in range(e.shape[1]):
        for i, ti in enumerate(t):
            if ti + hold > T + 1e-9:
                break
            sel = (t >= ti - 1e-9) & (t <= ti + hold + 1e-9)
            if np.all(e[sel, r] <= eps):
                out[r] = ti
                break
    return out


def arm_metrics(run):
    t, e, d, i = run["t"], run["e"], run["data"], info(run)
    rec = {}
    for k, w in WINDOWS.items():
        rec[k] = integrate(t, e, *w)
    for tt in AT:
        rec[f"e@{tt}"] = e[int(np.argmin(np.abs(t - tt)))]
    if i["cv"] == "phi":
        for eps in EPS_PHI:
            rec[f"tau{eps:g}"] = tau_eps(t, e, eps)
    T = np.asarray(d["temperature"], float)
    for tt in (1, 2, 5):
        rec[f"T@{tt}"] = float(T[int(np.argmin(np.abs(t - tt)))])
    fh = d["first_hit"][:, 2].astype(float)
    rec["c7ax_hit_ps"] = np.where(fh >= 0, fh * 1e-3, np.nan)
    if i["method"] != "abf":
        mm = run["meta"]
        st0, ev_every, stop_s = int(mm.get("fr_start_steps", 0)), int(mm.get("fr_every", 500)), int(mm.get("fr_stop_steps", 0) or 0)
        nxt = np.arange(1, i["n_steps"] + 1)
        n_opp = max(int(((nxt >= st0) & ((nxt - st0) % ev_every == 0) & ((stop_s <= 0) | (nxt < stop_s))).sum()), 1)
        start = i["fr_start_ps"]
        ev = d["total_events"].astype(float)
        sel = t >= max(start, 1.0) - 1e-9
        rec["events_per_opp_med"] = float(np.median(ev)) / n_opp
        rec["event_frac_per_opp_max"] = float(ev.max()) / i["N"] / n_opp
        rec["ess_age_min"] = float(np.nanmin(d["ess_age"][sel]))
        rec["wmax_max"] = float(np.nanmax(d["wmax"][sel]))
        rec["floors_ok"] = bool(rec["ess_age_min"] >= FLOORS["ess"] and rec["wmax_max"] <= FLOORS["wmax"]
                                and rec["event_frac_per_opp_max"] < FLOORS["event_frac"])
    for nm, arr in (("MF", run.get("e_mf")), ("TV", run.get("tv"))):
        if arr is None:
            continue
        rec[f"I{nm}"] = integrate(t, arr, 1.0, 100.0)
        rec[f"I{nm}_early"] = integrate(t, arr, 1.0, 20.0)
        for tt in (20, 50, 100):
            rec[f"{nm.lower()}@{tt}"] = arr[int(np.argmin(np.abs(t - tt)))]
    rec["clip"] = float(run["meta"].get("clip_fraction", 0.0))
    rec["admissible"] = bool(rec["clip"] < 1e-3)
    if "exi" in run:
        rec["exi_mean"] = integrate(t, run["exi"], 1.0, t[-1]) / (t[-1] - 1.0)
    if "dcond" in run:
        last = list(run["dcond"])[-1]
        rec["dcond_last"] = run["dcond"][last]["dcond"]
    if "mass_pos" in run:
        rec["mass_pos@100"] = run["mass_pos"][-1]
    return rec


def med(x):
    x = np.asarray(x, float)
    return float(np.nanmedian(x)) if np.isfinite(x).any() else float("nan")


# ----------------------------------------------------------------------------- matching / contrasts
def find_abf(runs, i, warmup=None):
    for k, r in runs.items():
        j = info(r)
        if (j["method"] == "abf" and not j["frozen"] and j["cv"] == i["cv"] and j["block"] == i["block"]
                and j["c_min"] == i["c_min"] and j["warmup_ps"] == (i["warmup_ps"] if warmup is None else warmup)):
            return k
    return None


CONTRAST_KEYS = (list(WINDOWS) + [f"e@{tt}" for tt in AT]
                 + ["IMF", "IMF_early", "mf@20", "mf@50", "mf@100", "ITV", "ITV_early", "tv@20", "tv@100"])


def contrast(runs, M, a, b):
    """Paired (b - a) / a for every window / time and metric; verdict on IF[1,100] + e@100 + b's floors."""
    out = {}
    for k in CONTRAST_KEYS:
        if k in M[a] and k in M[b]:
            xa, xb = np.asarray(M[a][k], float), np.asarray(M[b][k], float)
            if np.isfinite(xa).all() and np.isfinite(xb).all():
                out[k] = paired_stats(xa, xb)
    fl = M[b].get("floors_ok", True)
    out["verdict"] = verdict(out["IF"], out["e@100"], fl)
    return out


def fmt(s):
    if s is None:
        return "n/a"
    return f"{100 * s['median']:+.1f} % [{100 * s['lo']:+.1f}, {100 * s['hi']:+.1f}] {int(round(s['win_rate'] * s['n']))}/{s['n']}"


def select(runs, M):
    """Frozen rule (docs/ALANINE_BURNIN.md section 6) on the phi arms of seeds 0-15."""
    blk = tuple(range(16))
    abf = [k for k, r in runs.items() if info(r)["cv"] == "phi" and info(r)["method"] == "abf"
           and not info(r)["frozen"] and info(r)["block"] == blk and M[k]["admissible"]]
    fr = [k for k, r in runs.items() if info(r)["cv"] == "phi" and info(r)["method"] != "abf"
          and info(r)["block"] == blk and M[k]["admissible"]]
    if not abf or not fr:
        return None
    best_abf = min(abf, key=lambda k: med(M[k]["IF"]))

    def simplicity(k):            # earlier start, no stop, lower rate, longer ramp
        i = info(runs[k])
        return (i["fr_start_ps"], 1 if i["fr_stop_ps"] > 0 else 0, i["fr_rate"], -i["warmup_ps"])
    best_val = min(med(M[k]["IF"]) for k in fr)
    ties = [k for k in fr if med(M[k]["IF"]) <= best_val * 1.01]
    best_fr = min(ties, key=simplicity)
    w_only = [k for k in fr if runs[k]["stage"].startswith("W_") or runs[k]["tag"] == "v2"]
    wv = min(med(M[k]["IF"]) for k in w_only)
    best_w = min([k for k in w_only if med(M[k]["IF"]) <= wv * 1.01], key=simplicity)
    return dict(best_abf=best_abf, best_abf_label=label(runs[best_abf]), best_abf_IF=med(M[best_abf]["IF"]),
                best_fr=best_fr, best_fr_label=label(runs[best_fr]), best_fr_IF=med(M[best_fr]["IF"]),
                best_fr_knobs={k: info(runs[best_fr])[k] for k in ("warmup_ps", "fr_rate", "fr_start_ps", "fr_stop_ps")},
                stageW_best=best_w, w_star=info(runs[best_w])["warmup_ps"], r_star=info(runs[best_w])["fr_rate"],
                n_abf=len(abf), n_fr=len(fr), ties=ties)


# ----------------------------------------------------------------------------- figures
CV_TITLE = {"2d": r"$\xi = (\phi, \psi)$", "phi": r"$\xi = \phi$", "psi": r"$\xi = \psi$"}


def _band(ax, t, e, color, lab, ls="-"):
    q = np.nanpercentile(e, [25, 50, 75], axis=1)
    ax.fill_between(t, q[0], q[2], color=color, alpha=0.18, lw=0)
    ax.plot(t, q[1], color=color, lw=1.8, ls=ls, label=lab)


METRICS = (("e", "free energy", r"$e_F(t)$ (kJ/mol)", "IF", "e@100"),
           ("e_mf", "mean force", r"$e_{F'}(t)$ (kJ/mol/rad)", "IMF", "mf@100"),
           ("tv", r"marginal of $\xi$ vs uniform", r"TV$(\hat p_\xi(t), U)$", "ITV", "tv@100"))
C_ABF, C_FR = "#3a6ea5", "#d2691e"


def _panel(ax, runs, M, pair, cv, met, kind, refs, floor2d, oracle, top):
    import matplotlib.ticker as mt
    key, name, ylab, ik, ek = met
    a, b = pair
    ra, rb = runs[a], runs[b]
    t = ra["t"]; sel = t >= 1.0 - 1e-9
    ib = info(rb)
    if kind == "curves":
        _band(ax, t[sel], ra[key][sel], C_ABF, "ABF")
        _band(ax, t[sel], rb[key][sel], C_FR, "ABF + FR")
        if key == "e" and oracle and cv in oracle and oracle[cv] in runs:
            ro = runs[oracle[cv]]
            ax.plot(ro["t"][sel], np.nanmedian(ro["e"][sel], 1), color="0.45", lw=1.0, ls="--", label="exact bias")
        fl = {"e": floor2d if cv == "2d" else float("nan"), "e_mf": refs["mf"][cv]["se"],
              "tv": refs["tv_floor"].get(cv, float("nan"))}[key]
        lo = np.nanmin(np.nanpercentile(np.concatenate([ra[key][sel], rb[key][sel]], 1), 25, axis=1))
        if np.isfinite(fl) and fl >= 0.25 * lo:              # a floor far below the data only flattens the curves
            ax.axhline(fl, color="0.55", lw=0.8, ls=":",
                       label={"e": "reference noise", "e_mf": "reference noise", "tv": "finite-K floor"}[key])
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mt.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(mt.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(mt.LogLocator(base=10, subs=tuple(range(1, 10))))
        ax.yaxis.set_minor_formatter(mt.NullFormatter())
        lo_hi = ax.get_ylim()
        if lo_hi[1] / lo_hi[0] < 3:                         # narrow range (psi): label a few minor ticks too
            ax.yaxis.set_major_locator(mt.LogLocator(base=10, subs=tuple(range(1, 10))))
        ax.set_ylabel(ylab)
    else:
        ratio = rb[key][sel] / ra[key][sel]
        q = np.nanpercentile(ratio, [25, 50, 75], axis=1)
        ax.fill_between(t[sel], q[0], q[2], color=C_FR, alpha=0.2, lw=0)
        ax.plot(t[sel], q[1], color=C_FR, lw=1.6, label="FR / ABF, paired")
        ax.axhline(1.0, color="k", lw=0.8)
        ax.set_ylabel("ratio FR / ABF  (" + name + ")")
    ax.axvspan(1.0, max(ib["warmup_ps"], 1.0), color="0.85", alpha=0.5, lw=0)
    if ib["fr_stop_ps"] > 0:
        ax.axvline(ib["fr_stop_ps"], color=C_FR, lw=0.8, ls=":")
    s = contrast(runs, M, a, b)
    head = (name + "\n") if top else ""
    ax.set_title(head + r"$\Delta I_{[1,100]}$ " + fmt(s.get(ik)) + "\n" + r"$\Delta$ at 100 ps " + fmt(s.get(ek)),
                 fontsize=8.3)
    ax.set_xlabel("t (ps)"); ax.set_xlim(1, t[-1])


def convergence_figs(runs, M, pairs, stem, title, refs, floor2d, oracle=None):
    """Rows = CV ((phi,psi), phi, psi); columns = free-energy error, mean-force error, TV of the xi marginal from
    uniform.  Median over seeds with the IQR band; panel titles carry the paired change of the [1,100] integral and of
    the 100 ps value (median [BCa 95 % CI] wins/n).  Writes <stem>_grid.png, <stem>_grid_ratio.png, <stem>_<cv>.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cvs = [cv for cv in ("2d", "phi", "psi") if cv in pairs]
    rown = {"2d": r"$\xi = (\phi, \psi)$", "phi": r"$\xi = \phi$", "psi": r"$\xi = \psi$"}
    for kind in ("curves", "ratio"):
        fig, axs = plt.subplots(len(cvs), 3, figsize=(14, 3.35 * len(cvs) + 0.7), constrained_layout=True, squeeze=False)
        for i, cv in enumerate(cvs):
            for j, met in enumerate(METRICS):
                _panel(axs[i, j], runs, M, pairs[cv], cv, met, kind, refs, floor2d, oracle, top=(i == 0))
            axs[i, 0].set_ylabel(rown[cv] + "\n" + axs[i, 0].get_ylabel(), fontsize=10)
            axs[i, 0].legend(fontsize=7.5, frameon=False, loc="lower left")
        fig.suptitle(title, fontsize=10.5)
        p = f"{stem}_grid.png" if kind == "curves" else f"{stem}_grid_ratio.png"
        fig.savefig(p, dpi=150); plt.close(fig); print(f"wrote {p}")
    for cv in cvs:
        fig, axs = plt.subplots(1, 3, figsize=(14, 4.0), constrained_layout=True)
        for j, met in enumerate(METRICS):
            _panel(axs[j], runs, M, pairs[cv], cv, met, "curves", refs, floor2d, oracle, top=True)
        axs[0].legend(fontsize=7.5, frameon=False, loc="lower left")
        fig.suptitle(rown[cv] + ": " + title, fontsize=10.5)
        p = f"{stem}_{cv}.png"
        fig.savefig(p, dpi=150); plt.close(fig); print(f"wrote {p}")


def sweep_figure(runs, M, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blk = tuple(range(16))
    phi = {k: r for k, r in runs.items() if info(r)["cv"] == "phi" and info(r)["block"] == blk and not info(r)["frozen"]}
    groups = [("ABF", lambda i: i["method"] == "abf"),
              ("FR 0.02, start 0.5 ps", lambda i: i["method"] != "abf" and i["fr_rate"] == 0.02 and i["fr_start_ps"] == 0.5 and not i["fr_stop_ps"] > 0),
              ("FR 0.05, start 0.5 ps", lambda i: i["method"] != "abf" and i["fr_rate"] == 0.05 and i["fr_start_ps"] == 0.5 and not i["fr_stop_ps"] > 0),
              ("FR timing (start / stop)", lambda i: i["method"] != "abf" and (i["fr_start_ps"] > 0.5 or i["fr_stop_ps"] > 0 or i["fr_rate"] not in (0.02, 0.05, 0.15)))]
    cols = {0.0: "#7b3294", 1.0: "#d7191c", 2.0: "#fdae61", 5.0: "#2c7bb6", 10.0: "#1a9641"}
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True, constrained_layout=True)
    ref = find_abf(runs, dict(cv="phi", block=blk, c_min=800.0, warmup_ps=5.0))
    for ax, (ttl, f) in zip(axs, groups):
        ks = sorted([k for k, r in phi.items() if f(info(r))], key=lambda k: (info(runs[k])["warmup_ps"], label(runs[k])))
        for j, k in enumerate(ks):
            i = info(runs[k]); t = runs[k]["t"]; sel = t >= 1
            c = cols.get(i["warmup_ps"], "k") if ttl != "FR timing (start / stop)" else plt.cm.tab10(j)
            ax.plot(t[sel], np.nanmedian(runs[k]["e"][sel], 1), color=c, lw=1.5,
                    label=f"{label(runs[k])}  I_F {med(M[k]['IF']):.1f}")
        if ref is not None:
            ax.plot(runs[ref]["t"][1:], np.nanmedian(runs[ref]["e"][1:], 1), color="k", lw=0.9, ls="--", label="ABF ramp 5 (v2)")
        ax.set_yscale("log"); ax.set_title(ttl); ax.set_xlabel("t (ps)"); ax.legend(fontsize=7, frameon=False)
    axs[0].set_ylabel(r"median $e_F(t)$, $\xi=\phi$ (kJ/mol)")
    fig.savefig(path, dpi=140); plt.close(fig)
    print(f"wrote {path}")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figs", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    runs = load_all()
    print(f"loaded {len(runs)} arms: {', '.join(sorted(runs))}")
    refs, floor2d = errors(runs)
    runs = pool_blocks(runs)
    M = {k: arm_metrics(r) for k, r in runs.items()}
    lines = ["# Alanine burn-in study: scoreboard", "",
             "Generated by `scripts/analyze_alanine_burnin.py`. e_F in kJ/mol; I_F in kJ/mol·ps; medians over seeds; "
             "paired change = per-seed (arm − reference) / reference, median [BCa 95 % CI] wins/n.", ""]
    summary = dict(arms={}, contrasts={}, floor2d=floor2d)
    # ---- per-arm table
    for cv in ("phi", "psi", "2d"):
        ks = sorted([k for k in runs if info(runs[k])["cv"] == cv],
                    key=lambda k: (info(runs[k])["block"], info(runs[k])["method"] != "abf", info(runs[k])["warmup_ps"], label(runs[k])))
        if not ks:
            continue
        lines += [f"## Arms, {cv}", "",
                  "| arm | seeds | I_F [1,100] | I_early [1,20] | I_mid [20,50] | I_late [50,100] | e@5 | e@20 | e@50 | e@100 | mean force: I [1,100] / e@100 | TV to uniform: mean [1,100] / @100 | T@1/2/5 (K) | C7ax hit (ps) | extra |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in ks:
            m, i = M[k], info(runs[k])
            extra = []
            if cv == "phi" and "tau0.5" in m:
                for eps in EPS_PHI:
                    tv = m[f"tau{eps:g}"]
                    extra.append(f"τ{eps:g} {med(tv):.0f} ps ({int(np.isnan(tv).sum())} cens.)")
            if "events_per_opp_med" in m:
                extra.append(f"ev/opp {m['events_per_opp_med']:.1f}, ESS≥{m['ess_age_min']:.2f}")
            if "dcond_last" in m:
                extra.append(f"D_cond {med(m['dcond_last']):.3f}")
            if "mass_pos@100" in m:
                extra.append(f"φ>0 mass {med(m['mass_pos@100']):.3f}")
            if not m["admissible"]:
                extra.append(f"**clip {m['clip']:.1e}**")
            blk = f"{i['block'][0]}–{i['block'][-1]}"
            lines.append(f"| {k} ({label(runs[k])}) | {blk} | {med(m['IF']):.2f} | {med(m['I_early']):.2f} | {med(m['I_mid']):.2f} | "
                         f"{med(m['I_late']):.2f} | {med(m['e@5']):.3f} | {med(m['e@20']):.3f} | {med(m['e@50']):.3f} | "
                         f"{med(m['e@100']):.3f} | {med(m.get('IMF', np.nan)):.1f} / {med(m.get('mf@100', np.nan)):.3f} | "
                         f"{med(m.get('ITV', np.nan)) / 99.0:.3f} / {med(m.get('tv@100', np.nan)):.3f} | {m['T@1']:.0f}/{m['T@2']:.0f}/{m['T@5']:.0f} | {med(m['c7ax_hit_ps']):.2f} | {'; '.join(extra)} |")
            summary["arms"][k] = dict(label=label(runs[k]), info={kk: (list(v) if isinstance(v, tuple) else v) for kk, v in i.items()},
                                      **{kk: (med(v) if isinstance(v, np.ndarray) else v) for kk, v in m.items()})
        lines.append("")
    # ---- selection
    sel = select(runs, M)
    if sel is not None:
        json.dump(sel, open(os.path.join(OUT, "selection_current.json"), "w"), indent=2, default=str)
        lines += ["## Selection rule applied to the current phi arms (seeds 0–15)", "",
                  f"* best ABF: **{sel['best_abf']}** ({sel['best_abf_label']}), median I_F {sel['best_abf_IF']:.2f}",
                  f"* best FR: **{sel['best_fr']}** ({sel['best_fr_label']}), median I_F {sel['best_fr_IF']:.2f}",
                  f"* Stage W best FR: {sel['stageW_best']} -> w* = {sel['w_star']:g} ps, r* = {sel['r_star']:g}", ""]
    # ---- contrasts: every adaptive arm vs w5 ABF / matched ABF / best ABF (same block, same cv)
    lines += ["## Paired contrasts", "",
              "| arm | reference | ΔI_F [1,100] | ΔI_early | ΔI_mid | ΔI_late | Δe_F(20) | Δe_F(50) | Δe_F(100) | verdict | ΔI_mean-force | Δe_mean-force(100) | ΔI_TV | ΔTV(100) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(runs, key=lambda k: (info(runs[k])["cv"], info(runs[k])["block"], label(runs[k]))):
        i = info(runs[k])
        if i["frozen"]:
            continue
        refs_k = []
        if i["method"] == "abf":
            r5 = find_abf(runs, i, warmup=5.0)
            if r5 and r5 != k:
                refs_k.append(("ABF ramp 5", r5))
        else:
            mk = find_abf(runs, i)
            if mk:
                refs_k.append(("matched ABF", mk))
            if sel is not None and i["cv"] == "phi" and i["block"] == tuple(range(16)) and sel["best_abf"] != mk:
                refs_k.append(("best ABF", sel["best_abf"]))
            if i["block"] != tuple(range(16)):
                abfs = [kk for kk, r in runs.items() if info(r)["cv"] == i["cv"] and info(r)["block"] == i["block"]
                        and info(r)["method"] == "abf" and not info(r)["frozen"]]
                if abfs:
                    bb = min(abfs, key=lambda kk: med(M[kk]["IF"]))
                    if bb != mk:
                        refs_k.append(("best ABF (this block)", bb))
        for nm, rk in refs_k:
            s = contrast(runs, M, rk, k)
            summary["contrasts"][f"{k} vs {rk}"] = {kk: v for kk, v in s.items()}
            lines.append(f"| {k} ({label(runs[k])}) | {nm}: {rk} | {fmt(s['IF'])} | {fmt(s['I_early'])} | {fmt(s['I_mid'])} | "
                         f"{fmt(s['I_late'])} | {fmt(s['e@20'])} | {fmt(s['e@50'])} | {fmt(s['e@100'])} | {s['verdict']} | "
                         f"{fmt(s.get('IMF'))} | {fmt(s.get('mf@100'))} | {fmt(s.get('ITV'))} | {fmt(s.get('tv@100'))} |")
    lines.append("")
    if np.isfinite(floor2d):
        lines.append(f"2-D raw read-out: endpoint floor (reference bootstrap noise) {floor2d:.3f} kJ/mol.\n")
    lines += ["## Mean-force and marginal read-outs", "",
              "Mean force = the APPLIED (projected) field, i.e. the derivative / gradient of the reported PMF, scored as the "
              "equilibrium-weighted rms difference (kJ/mol/rad) from a reference built from independent equilibrium samples "
              "(MBAR's central difference is too noisy: 1.26 kJ/mol/rad on phi). Checks of each reference:", "",
              "| CV | source | reference noise (weighted rms s.e.) | TI integral vs F_ref | rms vs MBAR central difference |",
              "|---|---|---|---|---|"]
    for cv, c in refs["mf_checks"].items():
        lines.append(f"| {cv} | {c['source']} | {c['se_weighted_rms']:.3f} | {c['ti_vs_Fref']:.3f} | {c['rms_vs_mbar_central_diff']:.2f} |")
    lines += ["", "TV = total-variation distance of the instantaneous walker histogram of ξ from uniform, on 15° bins (1-D) "
              "or 30° × 30° cells (2-D). Finite-K floors (K = 2048): "
              + ", ".join(f"{cv} {v:.3f}" for cv, v in refs["tv_floor"].items()) + ".", ""]
    summary["mf_reference_checks"] = refs["mf_checks"]; summary["tv_floor"] = refs["tv_floor"]
    open(os.path.join(OUT, "SCOREBOARD.md"), "w").write("\n".join(lines))
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    print(f"wrote {os.path.join(OUT, 'SCOREBOARD.md')}")
    if a.no_figs:
        return
    sweep_figure(runs, M, os.path.join(OUT, "fig_phi_sweep.png"))
    interim = {"2d": ("h:hA_c800_w5", "h:hu02_t0"), "phi": ("v2:phi_pabf", "v2:phi_pabf_u02"),
               "psi": ("v2:psi_pabf", "v2:psi_pabf_u02")}
    if all(x in runs for p in interim.values() for x in p):
        convergence_figs(runs, M, interim, os.path.join(OUT, "fig_convergence_ramp5_u02_seeds0-15"),
                         "ABF vs ABF + FR (rate 0.02 from 0.5 ps), ABF ramp 5 ps, histogram ABF, K = 2048, 16 paired seeds (0–15)",
                         refs, floor2d, oracle={"phi": "v2:phi_oracle_c7eq"})
    # final figures: Stage C (two 16-seed blocks pooled)
    final = os.path.join(OUT, "final_pairs.json")
    if os.path.exists(final):
        for tagname, pairs in json.load(open(final)).items():
            if all(x in runs for p in pairs["pairs"].values() for x in p):
                convergence_figs(runs, M, pairs["pairs"], os.path.join(OUT, f"fig_convergence_{tagname}"), pairs["title"],
                                 refs, floor2d)


if __name__ == "__main__":
    main()
