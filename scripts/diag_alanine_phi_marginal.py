#!/usr/bin/env python
"""Section 10 of docs/ALANINE_BURNIN.md: why is the phi marginal of ABF + FR LESS uniform than ABF's at 30-60 ps while
its free energy and mean force are better?  Read-only diagnostics on the saved Stage C phi arms (32 fresh seeds) plus
the section 10.1 runs (discount at 10 ps, FR-event recorder) when they exist.

    python scripts/diag_alanine_phi_marginal.py

Quantities (all from the raw npz; the stored pmf is the periodic integral of the projected = applied field):
  tv_seed  TV of each seed's instantaneous walker histogram from uniform (24 bins of 15 deg) = the panel in the figure
  tv_pool  TV of the seed-pooled histogram (32 x 2048 walkers): systematic part only (finite-K floor ~0.008)
  tv_eq    TV of the frozen-bias equilibrium marginal exp(-(F - ramp * B_t) / kT) of the arm's CURRENT bias B_t
  tv_lag   TV between the walker histogram and that frozen-bias marginal (walkers vs their own bias's equilibrium)
  e_nu     equilibrium-weighted aligned L2 of B_t - F (= e_F of the scoreboard); e_unif the same with uniform weight
  seg      integral of (applied mean force - G) over six phi segments = each segment's contribution to the F error
  win      the same for the mean force of the samples taken INSIDE a time window only (acc_fs / acc_cs differences)
Writes results/alanine_burnin/marginal_diag/{DIAG.md, diag.json, fig_*.png}.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, os.path.join(SCRIPTS, "..", "src"))

import analyze_alanine_1d as A1                                       # noqa: E402
import analyze_alanine_burnin as AB                                   # noqa: E402
from analyze_fr_start_timing import integrate, paired_stats          # noqa: E402

ROOT = os.path.abspath(os.path.join(SCRIPTS, ".."))
BI = os.path.join(ROOT, "results/alanine_burnin")
OUT = os.path.join(BI, "marginal_diag")
SEGS = (("C5", -180, -120), ("shoulder", -120, -75), ("C7eq/aR", -75, -45), ("barrier0", -45, 45), ("C7ax", 45, 90),
        ("barrier120", 90, 181))
REGIONS = (("C5 (phi < -105 or > 135)", lambda c: (c < -105) | (c > 135)),
           ("shoulder/C7eq (-105..-30)", lambda c: (c >= -105) & (c < -30)),
           ("barrier0 (-30..45)", lambda c: (c >= -30) & (c < 45)),
           ("C7ax island (45..90)", lambda c: (c >= 45) & (c < 90)),
           ("barrier120 (90..135)", lambda c: (c >= 90) & (c <= 135)))
WINS = ((0, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 45), (45, 60), (60, 100))
C = {"ABF": "#3a6ea5", "FR": "#d2691e", "ABF10": "0.45", "ABF+disc": "#6a9fd4", "FR+disc": "#f0a050"}
KEYS = ("pmf", "mean_force", "marg_hist", "joint_hist", "acc_fs", "acc_cs", "counts", "events_cum")


def load(stages, extra=()):
    fs = []
    for st in stages:
        fs += sorted(glob.glob(os.path.join(BI, st, "raw", "*.npz")))
    if not fs:
        return None
    ds = [np.load(f, allow_pickle=True) for f in fs]
    o = {k: (np.concatenate([d[k] for d in ds], 1) if d0.ndim > 1 else d0)
         for k in KEYS + tuple(extra) if k in ds[0].files for d0 in (ds[0][k],)}
    o["t"] = np.asarray(ds[0]["times"], float)
    o["seeds"] = np.concatenate([d["seeds"] for d in ds])
    o["meta"] = [json.loads(str(d["meta"])) for d in ds]
    o["files"] = fs
    return o


def references():
    refs = A1.references()
    mfr, _ = AB.mf_references(refs)
    grid = refs["grid"]
    deg = np.degrees(grid)
    nu = refs["phi"]["pack"]["weights"]["equilibrium"]
    nu = np.where(np.isfinite(nu), nu, 0.0)
    nu = nu / nu.sum()
    idx = np.minimum(np.arange(97) // 4, 23)
    return dict(F=refs["phi"]["full"], kT=refs["kT"], grid=grid, deg=deg, nu=nu, G=mfr["phi"]["G"], P2=refs["P2"],
                idx=idx, centers=np.array([deg[idx == b].mean() for b in range(24)]),
                q24=np.bincount(idx).astype(float) / 97.0, dz=2 * math.pi / 97)


def pool24(a, R):
    return np.stack([a[..., R["idx"] == b].sum(-1) for b in range(24)], -1)


def metrics(d, R, warm_ps):
    t = d["t"]
    out = dict(t=t)
    mh = d["marg_hist"].astype(float)
    p = pool24(mh, R)
    p = p / p.sum(-1, keepdims=True)
    q = R["q24"]
    out["p"] = p
    out["tv_seed"] = 0.5 * np.abs(p - q).sum(-1)
    out["pbar"] = p.mean(1)
    out["tv_pool"] = 0.5 * np.abs(out["pbar"] - q).sum(-1)
    B = d["pmf"].astype(float)                                   # (T, R, 97) applied PMF estimate
    ramp = np.minimum(1.0, t / warm_ps)[:, None, None]
    lp = -(R["F"] - ramp * B) / R["kT"]
    lp -= lp.max(-1, keepdims=True)
    peq = np.exp(lp)
    peq /= peq.sum(-1, keepdims=True)
    h = pool24(peq, R)
    out["h24"] = h
    out["tv_eq"] = 0.5 * np.abs(h - q).sum(-1)
    out["tv_lag"] = 0.5 * np.abs(p - h).sum(-1)
    eps = B - R["F"]
    eu = eps - eps.mean(-1, keepdims=True)
    out["e_unif"] = np.sqrt((eu ** 2).mean(-1))
    en = eps - (eps * R["nu"]).sum(-1, keepdims=True)
    out["e_nu"] = np.sqrt((R["nu"] * en ** 2).sum(-1))
    out["eps_u"] = eu
    mfa = d["mean_force"].astype(float)
    mfa = mfa - mfa.mean(-1, keepdims=True)
    err = mfa - R["G"]
    out["e_mf"] = np.sqrt((R["nu"] * err ** 2).sum(-1))           # nu-weighted, as AB.errors (reference weights)
    out["mfc24"] = pool24(R["nu"] * err ** 2, R)                  # contribution per 24-bin region
    out["seg"] = np.stack([(err[..., (R["deg"] >= a) & (R["deg"] < b)] * R["dz"]).sum(-1) for _, a, b in SEGS], -1)
    # windowed (samples inside the window only), seed-pooled
    fs, cs = d["acc_fs"].astype(float), d["acc_cs"].astype(float)
    win = np.full((len(WINS), len(SEGS)), np.nan)
    share = np.full((len(WINS), len(SEGS)), np.nan)
    for i, (a, b) in enumerate(WINS):
        ia, ib = int(np.argmin(abs(t - a))), int(np.argmin(abs(t - b)))
        dfs, dcs = (fs[ib] - fs[ia]).sum(0), (cs[ib] - cs[ia]).sum(0)
        g = np.where(dcs > 0, dfs / np.maximum(dcs, 1e-300), np.nan)
        for j, (_, lo, hi) in enumerate(SEGS):
            m = (R["deg"] >= lo) & (R["deg"] < hi)
            win[i, j] = np.nansum((g - R["G"])[m] * R["dz"])
            share[i, j] = dcs[m].sum() / cs[-1].sum(0)[m].sum()
    out["win"], out["win_share"] = win, share
    # hidden psi in the C5-C7eq shoulder bins (24-bin index 4, 5): beta-type psi fraction, walkers pooled over seeds
    deg = R["deg"]
    beta = (deg >= 110) | (deg < -150)
    jh = d["joint_hist"].astype(float).sum(1)                     # (T, 97 phi, 97 psi)
    for b in (4, 5):
        hb = jh[:, R["idx"] == b, :].sum(1)
        out[f"beta_psi_bin{b}"] = hb[:, beta].sum(-1) / np.maximum(hb.sum(-1), 1)
    cum = np.cumsum(jh, 0)
    eqb = np.stack([R["P2"][R["idx"] == b, :].sum(0) for b in range(24)], 0)
    eqb = eqb / eqb.sum(-1, keepdims=True)
    cb = np.stack([cum[:, R["idx"] == b, :].sum(1) for b in range(24)], 1)
    cb = cb / np.maximum(cb.sum(-1, keepdims=True), 1e-300)
    out["cond_tv_cum"] = 0.5 * np.abs(cb - eqb).sum(-1)          # (T, 24)
    out["counts24"] = pool24(d["counts"].astype(float), R)        # cumulative samples per region (T, R, 24)
    return out


def eq_beta_psi(R, b):
    """beta-type psi fraction in pooled bin b under the UNBIASED equilibrium (nu-weighted over the bin's phi cells)."""
    deg = R["deg"]
    beta = (deg >= 110) | (deg < -150)
    h = R["P2"][R["idx"] == b, :].sum(0)
    return float(h[beta].sum() / h.sum())


def target_beta_psi(R, b):
    """beta-type psi fraction in pooled bin b that a flat-phi biased ensemble should show: psi at conditional equilibrium
    in each phi cell, phi uniform over the bin's cells.  This, not eq_beta_psi, is what the walkers converge to."""
    deg = R["deg"]
    beta = (deg >= 110) | (deg < -150)
    P = R["P2"][R["idx"] == b, :]
    return float(np.mean(P[:, beta].sum(1) / P.sum(1)))


def at(m, key, tt):
    i = int(np.argmin(abs(m["t"] - tt)))
    return m[key][i]


def pstat(ma, mb, key, w0, w1):
    a = integrate(ma["t"], ma[key], w0, w1)
    b = integrate(mb["t"], mb[key], w0, w1)
    return paired_stats(a, b)


def fmt(s):
    return f"{100 * s['median']:+.1f} % [{100 * s['lo']:+.1f}, {100 * s['hi']:+.1f}] {s['win_rate'] * s['n']:.0f}/{s['n']}"


# ----------------------------------------------------------------------------- figures
def _band(ax, t, e, color, lab, ls="-", lw=1.8):
    q = np.nanpercentile(e, [25, 50, 75], axis=1)
    ax.fill_between(t, q[0], q[2], color=color, alpha=0.15, lw=0)
    ax.plot(t, q[1], color=color, lw=lw, ls=ls, label=lab)


def fig_mechanism(M, R, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a, b = M["ABF"], M["FR"]
    t = a["t"]
    s = t >= 1
    fig, ax = plt.subplots(2, 4, figsize=(21, 9.2))
    # (a) TV: per seed, pooled, frozen-bias
    x = ax[0, 0]
    _band(x, t[s], a["tv_seed"][s], C["ABF"], "ABF, per seed (the panel)")
    _band(x, t[s], b["tv_seed"][s], C["FR"], "ABF + FR, per seed")
    x.plot(t[s], a["tv_pool"][s], color=C["ABF"], ls="--", lw=1.2, label="seed-pooled histogram")
    x.plot(t[s], b["tv_pool"][s], color=C["FR"], ls="--", lw=1.2)
    x.plot(t[s], np.median(a["tv_eq"][s], 1), color=C["ABF"], ls=":", lw=1.6, label="equilibrium of the current bias")
    x.plot(t[s], np.median(b["tv_eq"][s], 1), color=C["FR"], ls=":", lw=1.6)
    x.set_yscale("log"); x.set_xlabel("t (ps)"); x.set_ylabel("TV to uniform (24 bins)")
    x.set_title("(a) the gap is systematic and sits in the BIAS"); x.legend(fontsize=7.5)
    # (b) F error: nu vs uniform weighting
    x = ax[0, 1]
    _band(x, t[s], a["e_nu"][s], C["ABF"], "ABF, equilibrium-weighted (= e_F)")
    _band(x, t[s], b["e_nu"][s], C["FR"], "ABF + FR, equilibrium-weighted")
    _band(x, t[s], a["e_unif"][s], C["ABF"], "ABF, uniform-weighted", ls="--")
    _band(x, t[s], b["e_unif"][s], C["FR"], "ABF + FR, uniform-weighted", ls="--")
    x.set_yscale("log"); x.set_xlabel("t (ps)"); x.set_ylabel("aligned L2 of $B_t - F$ (kJ/mol)")
    x.set_title("(b) FR is better where $\\nu$ lives, worse uniformly"); x.legend(fontsize=7.5)
    # (c) bias error profile at 30 and 60 ps
    x = ax[0, 2]
    for tt, ls in ((30, "-"), (60, "--")):
        x.plot(R["deg"], np.median(at(a, "eps_u", tt), 0), color=C["ABF"], ls=ls, label=f"ABF {tt} ps")
        x.plot(R["deg"], np.median(at(b, "eps_u", tt), 0), color=C["FR"], ls=ls, label=f"ABF + FR {tt} ps")
    x.axhline(0, color="0.6", lw=0.7)
    y2 = x.twinx(); y2.fill_between(R["deg"], R["nu"] / R["nu"].max(), color="0.85", zorder=0, lw=0)
    y2.set_yticks([]); y2.set_ylim(0, 4); x.set_zorder(y2.get_zorder() + 1); x.patch.set_visible(False)
    for _, lo, hi in SEGS[1:]:
        x.axvline(lo, color="0.8", lw=0.6)
    x.set_xlabel("$\\phi$ (deg)"); x.set_ylabel("$B_t - F$, uniform-aligned (kJ/mol)")
    x.set_title("(c) bias error vs $\\phi$ (grey: equilibrium weight $\\nu$)"); x.legend(fontsize=7.5)
    # (d) walker excess at 40 ps
    x = ax[0, 3]
    for tt, ls in ((20, ":"), (40, "-")):
        x.plot(R["centers"], at(a, "pbar", tt) - R["q24"], color=C["ABF"], ls=ls, marker=".", label=f"ABF {tt} ps")
        x.plot(R["centers"], at(b, "pbar", tt) - R["q24"], color=C["FR"], ls=ls, marker=".", label=f"ABF + FR {tt} ps")
    x.axhline(0, color="0.6", lw=0.7)
    y2 = x.twinx(); y2.plot(R["deg"], R["F"] - np.nanmin(R["F"]), color="0.7", lw=1.0); y2.set_ylabel("F($\\phi$) (kJ/mol)", color="0.5")
    x.set_xlabel("$\\phi$ (deg)"); x.set_ylabel("walker fraction $-$ uniform (seed-pooled)")
    x.set_title("(d) both overfill the $\\phi>0$ island; FR drains it later"); x.legend(fontsize=7.5)
    # (e) mean-force error contributions at 30 ps
    x = ax[1, 0]
    for tt, ls in ((20, ":"), (30, "-"), (50, "--")):
        x.plot(R["centers"], np.median(at(a, "mfc24", tt), 0), color=C["ABF"], ls=ls, marker=".", label=f"ABF {tt} ps")
        x.plot(R["centers"], np.median(at(b, "mfc24", tt), 0), color=C["FR"], ls=ls, marker=".", label=f"ABF + FR {tt} ps")
    x.set_xlim(-180, 0); x.set_xlabel("$\\phi$ (deg)"); x.set_ylabel("$\\nu$-weighted squared mean-force error")
    x.set_title("(e) the mean-force gain is the C5-C7eq shoulder ($\\phi\\approx-100°$)"); x.legend(fontsize=7.5)
    # (f) hidden psi in the shoulder
    x = ax[1, 1]
    for k, ls in (("beta_psi_bin5", "-"), ("beta_psi_bin4", "--")):
        b_ = 5 if k.endswith("5") else 4
        x.plot(t, a[k], color=C["ABF"], ls=ls, label=f"ABF, $\\phi\\approx{R['centers'][b_]:.0f}°$")
        x.plot(t, b[k], color=C["FR"], ls=ls, label=f"ABF + FR, $\\phi\\approx{R['centers'][b_]:.0f}°$")
        x.axhline(eq_beta_psi(R, b_), color="k", ls=ls, lw=0.8)
    x.set_xlabel("t (ps)"); x.set_ylabel("fraction of walkers with $\\beta$-type $\\psi$")
    x.set_title("(f) hidden $\\psi$ mix in the shoulder (black: equilibrium)"); x.legend(fontsize=7.5)
    # (g) windowed segment errors
    x = ax[1, 2]
    mid = np.array([(w0 + w1) / 2 for w0, w1 in WINS])
    for j, nm in enumerate([s_[0] for s_ in SEGS]):
        if nm not in ("shoulder", "barrier0", "barrier120"):
            continue
        ls = {"shoulder": "-", "barrier0": "--", "barrier120": ":"}[nm]
        x.plot(mid, a["win"][:, j], color=C["ABF"], ls=ls, marker="o", ms=3, label=f"ABF {nm}")
        x.plot(mid, b["win"][:, j], color=C["FR"], ls=ls, marker="o", ms=3, label=f"ABF + FR {nm}")
    x.axhline(0, color="0.6", lw=0.7); x.set_yscale("symlog", linthresh=1.0)
    x.set_xlabel("window midpoint (ps)"); x.set_ylabel("segment error of the samples IN the window (kJ/mol)")
    x.set_title("(g) FR's late samples are unbiased; ABF's cancel the transient"); x.legend(fontsize=7)
    # (h) cumulative segment errors
    x = ax[1, 3]
    for j, nm in enumerate([s_[0] for s_ in SEGS]):
        if nm not in ("shoulder", "barrier0", "barrier120"):
            continue
        ls = {"shoulder": "-", "barrier0": "--", "barrier120": ":"}[nm]
        x.plot(t[s], np.median(a["seg"][s][..., j], 1), color=C["ABF"], ls=ls, label=f"ABF {nm}")
        x.plot(t[s], np.median(b["seg"][s][..., j], 1), color=C["FR"], ls=ls, label=f"ABF + FR {nm}")
    x.axhline(0, color="0.6", lw=0.7); x.set_yscale("symlog", linthresh=0.5)
    x.set_xlabel("t (ps)"); x.set_ylabel("segment error of the cumulative estimate (kJ/mol)")
    x.set_title("(h) what the estimator remembers"); x.legend(fontsize=7)
    fig.suptitle("$\\xi=\\phi$, ABF vs ABF + FR (0.05, ramp 5 ps), 32 fresh paired seeds: why the marginal of FR is less "
                 "uniform at 30-60 ps", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_discount(M, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = [k for k in ("ABF_A", "FR_A", "ABF+disc", "FR+disc") if k in M]
    col = {"ABF_A": C["ABF"], "FR_A": C["FR"], "ABF+disc": C["ABF"], "FR+disc": C["FR"]}
    lss = {"ABF_A": "-", "FR_A": "-", "ABF+disc": "--", "FR+disc": "--"}
    lab = {"ABF_A": "ABF", "FR_A": "ABF + FR", "ABF+disc": "ABF, samples < 10 ps discounted x0.05",
           "FR+disc": "ABF + FR, samples < 10 ps discounted x0.05"}
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.8))
    for x, (key, ttl, yl) in zip(ax, (("e_nu", "free energy, equilibrium-weighted ($e_F$)", "kJ/mol"),
                                       ("e_mf", "mean force", "kJ/mol/rad"),
                                       ("tv_seed", "marginal of $\\phi$ vs uniform", "TV"),
                                       ("e_unif", "free energy, uniform-weighted", "kJ/mol"))):
        for k in arms:
            m = M[k]; s = m["t"] >= 1
            _band(x, m["t"][s], m[key][s], col[k], lab[k], ls=lss[k])
        x.set_yscale("log"); x.set_xlabel("t (ps)"); x.set_ylabel(yl); x.set_title(ttl)
    ax[0].legend(fontsize=7.5)
    fig.suptitle("Discounting the 0-10 ps transient samples (seeds 100-115)", fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_frstep(rec, R, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    st = rec["step"] * 0.001
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.4))
    x = ax[0]
    q = np.percentile(rec["dtv"], [10, 50, 90], axis=1)
    x.fill_between(st, q[0], q[2], color=C["FR"], alpha=0.2, lw=0); x.plot(st, q[1], color=C["FR"], lw=1.2)
    x.axhline(0, color="0.5", lw=0.7); x.set_xlabel("t (ps)"); x.set_ylabel("TV after $-$ TV before one FR step")
    x.set_title("direct effect of each FR step on the binned marginal")
    x = ax[1]
    q = np.percentile(rec["dkl"], [10, 50, 90], axis=1)
    x.fill_between(st, q[0], q[2], color=C["FR"], alpha=0.2, lw=0); x.plot(st, q[1], color=C["FR"], lw=1.2)
    x.axhline(0, color="0.5", lw=0.7); x.set_xlabel("t (ps)"); x.set_ylabel("KDE KL after $-$ before")
    x.set_title("... on the KDE KL that FR descends")
    x = ax[2]
    a5 = st > 5
    x.plot(st[a5], np.median(np.cumsum(rec["dtv"][a5], 0), 1), color=C["FR"], label="cumulative direct FR effect on TV (from 5 ps)")
    x.plot(st[a5], np.median(np.cumsum(rec["md"][a5], 0), 1), color=C["FR"], ls="--",
           label="cumulative MD drift between FR steps (from 5 ps)")
    if "gap" in rec:
        x.plot(rec["gap_t"], rec["gap"], color="k", lw=1.0, label="TV(FR) $-$ TV(ABF), seed medians")
    x.axhline(0, color="0.5", lw=0.7); x.set_xlabel("t (ps)"); x.legend(fontsize=8)
    x.set_title("FR's own pushes vs the observed gap")
    x = ax[3]
    cols = ("#2e7d32", "#7cb342", "0.5", "#c62828", "#8e24aa")
    for (nm, _), c_ in zip(REGIONS, cols):
        sm = np.convolve(np.median(rec["flow"][nm], 1), np.ones(5) / 5, mode="same")
        x.plot(st, 1e4 * sm, color=c_, label=nm)
    x.axhline(0, color="0.5", lw=0.7); x.set_xlabel("t (ps)"); x.set_ylabel("walkers moved per FR step (x 1e-4 of N)")
    x.set_title("where each FR step moves walkers (seed median)"); x.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    R = references()
    raw = {"ABF": load(["C_phi_abf_w5_A", "C_phi_abf_w5_B"]), "FR": load(["C_phi_fr_A", "C_phi_fr_B"]),
           "ABF10": load(["C_phi_abf_w10_A", "C_phi_abf_w10_B"]),
           "ABF_A": load(["C_phi_abf_w5_A"]), "FR_A": load(["C_phi_fr_A"]),
           "ABF+disc": load(["M_abf_disc_A"]), "FR+disc": load(["M_fr_disc_A"])}
    raw = {k: v for k, v in raw.items() if v is not None}
    assert (raw["ABF"]["seeds"] == raw["FR"]["seeds"]).all()
    M = {k: metrics(v, R, 10.0 if k == "ABF10" else 5.0) for k, v in raw.items()}
    a, b = M["ABF"], M["FR"]
    L = ["# phi marginal diagnostic (docs/ALANINE_BURNIN.md section 10)", "",
         "Generated by `scripts/diag_alanine_phi_marginal.py`. Seeds 100-131 (Stage C), ABF ramp 5 vs FR 0.05 ramp 5.",
         "Medians over seeds unless marked pooled.", "",
         "## TV decomposition", "",
         "| t (ps) | TV per seed ABF / FR | TV seed-pooled ABF / FR | TV equilibrium of current bias ABF / FR | "
         "TV walkers vs own-bias equilibrium ABF / FR | e_F uniform ABF / FR | e_F equilibrium ABF / FR |",
         "|---|---|---|---|---|---|---|"]
    J = {"tv_table": []}
    for tt in (5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100):
        row = dict(t=tt)
        for k in ("tv_seed", "tv_eq", "tv_lag", "e_unif", "e_nu"):
            row[k] = [float(np.median(at(a, k, tt))), float(np.median(at(b, k, tt)))]
        row["tv_pool"] = [float(at(a, "tv_pool", tt)), float(at(b, "tv_pool", tt))]
        J["tv_table"].append(row)
        L.append(f"| {tt} | {row['tv_seed'][0]:.3f} / {row['tv_seed'][1]:.3f} | {row['tv_pool'][0]:.3f} / "
                 f"{row['tv_pool'][1]:.3f} | {row['tv_eq'][0]:.3f} / {row['tv_eq'][1]:.3f} | {row['tv_lag'][0]:.3f} / "
                 f"{row['tv_lag'][1]:.3f} | {row['e_unif'][0]:.2f} / {row['e_unif'][1]:.2f} | {row['e_nu'][0]:.3f} / "
                 f"{row['e_nu'][1]:.3f} |")
    L += ["", "## Paired contrasts, FR vs ABF (32 seeds; per-seed (FR - ABF) / ABF of the window integral)", "",
          "| quantity | [5, 25] | [30, 60] | [1, 100] |", "|---|---|---|---|"]
    J["contrasts"] = {}
    for key, nm in (("tv_seed", "TV per seed"), ("tv_eq", "TV equilibrium of current bias"),
                    ("tv_lag", "TV walkers vs own-bias equilibrium"), ("e_unif", "e_F uniform-weighted"),
                    ("e_nu", "e_F equilibrium-weighted"), ("e_mf", "mean force")):
        cells = []
        for w in ((5, 25), (30, 60), (1, 100)):
            sres = pstat(a, b, key, *w)
            J["contrasts"][f"{key}{list(w)}"] = sres
            cells.append(fmt(sres))
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    L += ["", "## Bias error by phi segment (integral of applied mean force - G, kJ/mol; seed median)", "",
          "| t (ps) | " + " | ".join(f"{s_[0]} ABF / FR" for s_ in SEGS) + " |", "|---" * (len(SEGS) + 1) + "|"]
    for tt in (10, 20, 30, 40, 60, 100):
        L.append(f"| {tt} | " + " | ".join(f"{np.median(at(a, 'seg', tt)[:, j]):+.2f} / {np.median(at(b, 'seg', tt)[:, j]):+.2f}"
                                           for j in range(len(SEGS))) + " |")
    L += ["", "## Mean force of the samples taken INSIDE each window (seed-pooled), segment error (kJ/mol) and "
          "the window's share of the segment's 100-ps samples", "",
          "| segment | " + " | ".join(f"[{w0},{w1}] ABF / FR" for w0, w1 in WINS) + " |", "|---" * (len(WINS) + 1) + "|"]
    for j, s_ in enumerate(SEGS):
        L.append(f"| {s_[0]} | " + " | ".join(f"{a['win'][i, j]:+.2f} / {b['win'][i, j]:+.2f} ({100 * a['win_share'][i, j]:.0f}/"
                                              f"{100 * b['win_share'][i, j]:.0f} %)" for i in range(len(WINS))) + " |")
    J["win"] = {"ABF": a["win"].tolist(), "FR": b["win"].tolist(), "segments": [s_[0] for s_ in SEGS],
                "windows": [list(w) for w in WINS]}
    L += ["", "## Hidden psi in the C5-C7eq shoulder (fraction of beta-type psi, walkers pooled)", "",
          f"equilibrium: phi~{R['centers'][5]:.0f} deg {eq_beta_psi(R, 5):.3f}; phi~{R['centers'][4]:.0f} deg "
          f"{eq_beta_psi(R, 4):.3f}", "", "| t (ps) | bin -98 ABF / FR | bin -113 ABF / FR | cumulative conditional psi TV, "
          "bin -98 ABF / FR | bin -113 ABF / FR |", "|---|---|---|---|---|"]
    for tt in (5, 10, 20, 30, 50, 100):
        L.append(f"| {tt} | {at(a, 'beta_psi_bin5', tt):.2f} / {at(b, 'beta_psi_bin5', tt):.2f} | "
                 f"{at(a, 'beta_psi_bin4', tt):.2f} / {at(b, 'beta_psi_bin4', tt):.2f} | "
                 f"{at(a, 'cond_tv_cum', tt)[5]:.3f} / {at(b, 'cond_tv_cum', tt)[5]:.3f} | "
                 f"{at(a, 'cond_tv_cum', tt)[4]:.3f} / {at(b, 'cond_tv_cum', tt)[4]:.3f} |")
    L += ["", "## Cumulative samples per region, FR / ABF (seed median of the ratio)", "",
          "| phi (deg) | " + " | ".join(f"{tt} ps" for tt in (10, 20, 30, 50, 100)) + " |", "|---" * 6 + "|"]
    for bb in range(24):
        L.append(f"| {R['centers'][bb]:.0f} | " + " | ".join(
            f"{np.median(at(b, 'counts24', tt)[:, bb] / at(a, 'counts24', tt)[:, bb]):.2f}" for tt in (10, 20, 30, 50, 100)) + " |")
    fig_mechanism(M, R, os.path.join(OUT, "fig_marginal_mechanism.png"))
    # ---- section 10.1 runs
    if "ABF+disc" in M or "FR+disc" in M:
        L += ["", "## Discount test (section 10.1; seeds 100-115; accumulators x0.05 at 10 ps)", "",
              "| arm | reference | ΔI e_F [1,100] | ΔI e_F [30,60] | ΔI e_F uniform [30,60] | ΔI mean force [1,100] | "
              "ΔI TV [30,60] | ΔI TV [1,100] |", "|---|---|---|---|---|---|---|---|"]
        pairs = [("FR+disc", "FR_A"), ("ABF+disc", "ABF_A"), ("FR+disc", "ABF+disc"), ("FR_A", "ABF_A"), ("FR+disc", "ABF_A")]
        J["discount"] = {}
        for arm, ref in pairs:
            if arm not in M or ref not in M:
                continue
            ma, mb = M[ref], M[arm]
            cells = [pstat(ma, mb, "e_nu", 1, 100), pstat(ma, mb, "e_nu", 30, 60), pstat(ma, mb, "e_unif", 30, 60),
                     pstat(ma, mb, "e_mf", 1, 100), pstat(ma, mb, "tv_seed", 30, 60), pstat(ma, mb, "tv_seed", 1, 100)]
            J["discount"][f"{arm} vs {ref}"] = cells
            L.append(f"| {arm} | {ref} | " + " | ".join(fmt(c) for c in cells) + " |")
        L += ["", "| arm | reference | ΔI TV walkers vs own-bias equilibrium [30,60] | ΔI TV equilibrium of current bias [30,60] | "
              "ΔI mean force [30,60] | ΔI mean force [10,30] |", "|---|---|---|---|---|---|"]
        for arm, ref in pairs:
            if arm not in M or ref not in M:
                continue
            ma, mb = M[ref], M[arm]
            cells = [pstat(ma, mb, "tv_lag", 30, 60), pstat(ma, mb, "tv_eq", 30, 60), pstat(ma, mb, "e_mf", 30, 60),
                     pstat(ma, mb, "e_mf", 10, 30)]
            J["discount"][f"{arm} vs {ref} (lag/eq/mf)"] = cells
            L.append(f"| {arm} | {ref} | " + " | ".join(fmt(c) for c in cells) + " |")
        dk = [k for k in ("ABF_A", "FR_A", "ABF+disc", "FR+disc") if k in M]
        L += ["", "Hidden psi at phi~-98 deg (beta fraction, walkers pooled; equilibrium "
              f"{eq_beta_psi(R, 5):.3f}):", "", "| t (ps) | " + " | ".join(dk) + " |", "|---" * (len(dk) + 1) + "|"]
        for tt in (10, 15, 20, 30, 45, 60):
            L.append(f"| {tt} | " + " | ".join(f"{at(M[k], 'beta_psi_bin5', tt):.2f}" for k in dk) + " |")
        c5 = (R["centers"] < -105) | (R["centers"] > 135)
        L += ["", "Cumulative samples in C5 (phi < -105 or > 135 deg), FR / ABF (seed median of the ratio):", "",
              "| pair | 10 ps | 20 ps | 30 ps | 60 ps |", "|---|---|---|---|---|"]
        for fa, aa in (("FR_A", "ABF_A"), ("FR+disc", "ABF+disc")):
            if fa in M and aa in M:
                L.append(f"| {fa} / {aa} | " + " | ".join(
                    f"{np.median(at(M[fa], 'counts24', tt)[:, c5].sum(-1) / at(M[aa], 'counts24', tt)[:, c5].sum(-1)):.2f}"
                    for tt in (10, 20, 30, 60)) + " |")
        L += ["", "Mean force of the samples taken inside each window (seed-pooled), segment error (kJ/mol), "
              "ABF / FR for the plain arms and ABF+disc / FR+disc:", "",
              "| segment | " + " | ".join(f"[{w0},{w1}]" for w0, w1 in WINS[2:7]) + " |", "|---" * 6 + "|"]
        for j, s_ in enumerate(SEGS):
            if s_[0] not in ("shoulder", "barrier0", "barrier120"):
                continue
            for fa, aa, tag in (("FR_A", "ABF_A", "plain"), ("FR+disc", "ABF+disc", "disc")):
                if fa in M and aa in M:
                    L.append(f"| {s_[0]} {tag} | " + " | ".join(f"{M[aa]['win'][i, j]:+.2f} / {M[fa]['win'][i, j]:+.2f}"
                                                               for i in range(2, 7)) + " |")
        L += ["", "Segment errors at 30 / 60 ps (seed median, kJ/mol):", ""]
        for k in ("ABF_A", "FR_A", "ABF+disc", "FR+disc"):
            if k in M:
                L.append(f"* {k}: " + "; ".join(f"{s_[0]} {np.median(at(M[k], 'seg', 30)[:, j]):+.2f} / "
                                                f"{np.median(at(M[k], 'seg', 60)[:, j]):+.2f}" for j, s_ in enumerate(SEGS)))
        fig_discount(M, os.path.join(OUT, "fig_marginal_discount.png"))
    rec = load(["M_fr_rec_A"], extra=("fr_hist_step", "fr_hist_pre", "fr_hist_post", "fr_kl_pre", "fr_kl_post", "fr_events"))
    if rec is not None:
        d = np.load(rec["files"][0], allow_pickle=True)
        ref = raw["FR_A"]
        nT = len(rec["t"])
        same = all(np.array_equal(np.asarray(d[k]), ref_k[:nT]) for k, ref_k in
                   (("pmf", np.load(ref["files"][0], allow_pickle=True)["pmf"]),
                    ("events_cum", np.load(ref["files"][0], allow_pickle=True)["events_cum"]),
                    ("marg_hist", np.load(ref["files"][0], allow_pickle=True)["marg_hist"])))
        pre, post = d["fr_hist_pre"].astype(float), d["fr_hist_post"].astype(float)
        pp = pool24(pre, R); pq = pool24(post, R)
        pp /= pp.sum(-1, keepdims=True); pq /= pq.sum(-1, keepdims=True)
        tv_pre = 0.5 * np.abs(pp - R["q24"]).sum(-1); tv_post = 0.5 * np.abs(pq - R["q24"]).sum(-1)
        r = dict(step=np.asarray(d["fr_hist_step"], float), dtv=tv_post - tv_pre,
                 dkl=np.asarray(d["fr_kl_post"]) - np.asarray(d["fr_kl_pre"]))
        ev = np.asarray(d["fr_events"])
        r["gap_t"] = M["FR_A"]["t"]; r["gap"] = np.median(M["FR_A"]["tv_seed"], 1) - np.median(M["ABF_A"]["tv_seed"], 1)
        r["flow"] = {nm: ((pq - pp) * 1.0)[:, :, f(R["centers"])].sum(-1) for nm, f in REGIONS}
        r["md"] = np.concatenate([np.zeros((1, tv_pre.shape[1])), tv_pre[1:] - tv_post[:-1]], 0)   # MD drift between steps
        after5 = r["step"] * 0.001 > 5
        fired = ev > 0
        # cross-process determinism: the discount arms run the reference code path exactly until 10 ps
        det = []
        for arm, refk in (("ABF+disc", "ABF_A"), ("FR+disc", "FR_A"), ("M_fr_rec_A", "FR_A")):
            xa = d if arm == "M_fr_rec_A" else (np.load(raw[arm]["files"][0], allow_pickle=True) if arm in raw else None)
            if xa is None:
                continue
            xb = np.load(raw[refk]["files"][0], allow_pickle=True)
            dd = np.abs(np.asarray(xa["pmf"])[:10].astype(float) - np.asarray(xb["pmf"])[:10].astype(float)).reshape(10, -1).max(1)
            det.append((arm, refk, dd[0], dd[3], dd[9]))
        mrec = metrics(rec, R, 5.0)
        rep = pstat(M["FR_A"], mrec, "tv_seed", 5, 60)
        rep_e = pstat(M["FR_A"], mrec, "e_nu", 5, 60)
        L += ["", "## FR-event recorder (section 10.1; seeds 100-115, 0-60 ps)", "",
              f"* bitwise identical to `C_phi_fr_A` on pmf, events and walker histograms at every save 0-60 ps: **{same}**",
              f"* opportunities after 5 ps with >= 1 event: {int(fired[after5].sum())} of {fired[after5].size}",
              f"* among them, the step LOWERS the binned TV in {100 * np.mean(r['dtv'][after5][fired[after5]] < 0):.1f} % "
              f"and the KDE KL in {100 * np.mean(r['dkl'][after5][fired[after5]] < 0):.1f} %",
              f"* median per-opportunity ΔTV {np.median(r['dtv'][after5][fired[after5]]):+.5f}, ΔKL "
              f"{np.median(r['dkl'][after5][fired[after5]]):+.5f}; median events per opportunity {np.median(ev[after5]):.0f}",
              f"* cumulative direct FR effect on TV over 5-60 ps (seed median of the sum): "
              f"{np.median(r['dtv'][after5].sum(0)):+.3f}; MD drift between FR steps over the same span "
              f"{np.median(r['md'][after5].sum(0)):+.3f} (per 0.5 ps median {np.median(r['md'][after5]):+.5f}, "
              f"raises TV in {100 * np.mean(r['md'][after5] > 0):.1f} %)",
              "", "Bitwise check, explained: max |Δ pmf| (kJ/mol) against the reference at save 0 / 3 / 9 ps. "
              "The discount arms are the reference code path exactly until 10 ps, so any difference there is "
              "cross-process GPU round-off (float64 atomics), not the new code:", ""]
        for arm, refk, d0, d3, d9 in det:
            L.append(f"* {arm} vs {refk}: {d0:.1e} / {d3:.1e} / {d9:.1e}")
        L += ["", "Where FR moves walkers (net change of a region's walker fraction per FR step, x 1e-4, seed median of "
              "the window mean) and each arm's walker fraction minus uniform in that region (seed median):", "",
              "| region | uniform share | FR flow 5-15 | 15-30 | 30-45 | 45-60 | walkers - uniform 15-30 ps ABF / FR | "
              "30-60 ps ABF / FR | 30-60 ps ABF+disc / FR+disc | bias equilibrium - uniform 30-60 ps ABF / FR |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        J["region_flow"] = {}
        for nm, f in REGIONS:
            msk = f(R["centers"])
            fl = []
            for w0, w1 in ((5, 15), (15, 30), (30, 45), (45, 60)):
                mm = (r["step"] * 0.001 > w0) & (r["step"] * 0.001 <= w1)
                fl.append(float(1e4 * np.median(r["flow"][nm][mm].mean(0))))

            def dev(k, w0, w1, key="p"):
                if k not in M:
                    return float("nan")
                tt_ = M[k]["t"]; ss = (tt_ >= w0) & (tt_ <= w1)
                return float(np.median(M[k][key][ss][:, :, msk].sum(-1).mean(0) - msk.sum() / 24))
            row = dict(flow=fl, dev15_30=[dev("ABF_A", 15, 30), dev("FR_A", 15, 30)],
                       dev30_60=[dev("ABF_A", 30, 60), dev("FR_A", 30, 60)],
                       dev30_60_disc=[dev("ABF+disc", 30, 60), dev("FR+disc", 30, 60)],
                       eq30_60=[dev("ABF_A", 30, 60, "h24"), dev("FR_A", 30, 60, "h24")])
            J["region_flow"][nm] = row
            L.append(f"| {nm} | {msk.sum() / 24:.3f} | " + " | ".join(f"{v:+.1f}" for v in fl) + " | " +
                     " | ".join(f"{row[k][0]:+.3f} / {row[k][1]:+.3f}" for k in ("dev15_30", "dev30_60", "dev30_60_disc", "eq30_60"))
                     + " |")
        L += ["", f"Recorder run as a statistical replicate of `C_phi_fr_A` (same seeds, init, RNG): ΔI TV[5,60] "
              f"{fmt(rep)}; ΔI e_F[5,60] {fmt(rep_e)}"]
        J["recorder"] = dict(bitwise_same=bool(same), frac_tv_down=float(np.mean(r['dtv'][after5][fired[after5]] < 0)),
                             frac_kl_down=float(np.mean(r['dkl'][after5][fired[after5]] < 0)),
                             median_dtv=float(np.median(r['dtv'][after5][fired[after5]])),
                             cum_dtv_5_60=float(np.median(r['dtv'][after5].sum(0))),
                             cum_md_5_60=float(np.median(r['md'][after5].sum(0))),
                             frac_md_up=float(np.mean(r['md'][after5] > 0)),
                             determinism=[[a_, b_, float(x0), float(x3), float(x9)] for a_, b_, x0, x3, x9 in det],
                             replicate_tv_5_60=rep, replicate_eF_5_60=rep_e)
        fig_frstep(r, R, os.path.join(OUT, "fig_fr_step.png"))
    open(os.path.join(OUT, "DIAG.md"), "w").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(OUT, "diag.json"), "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
