#!/usr/bin/env python
"""Alanine dipeptide movies v2: ABF vs ABF + Fisher-Rao on the Ramachandran plane (docs/ALANINE_MOVIES_V2.md).

    python scripts/make_alanine_movie_v2.py --case phi   [--only 150] [--workers 32] [--fps 20]
    python scripts/make_alanine_movie_v2.py --case psi
    python scripts/make_alanine_movie_v2.py --case 2d

Reads the Stage C block-A re-runs with output-only records (results/alanine_movie_v2/V_*; configs
configs/alanine_movie/alanine_movie_v2{,_2d}.yaml): 16 seeds per arm, snapshots of ONE seed every 0.1 ps (chosen
before the runs: the seed whose Stage C paired dI_F is closest to the block median).  Layout after the gateway movie:
walkers on the reference F(phi, psi) (top), histogram of xi against uniform (second row), and the three convergence
panels e_F, e_F', e_xi of the movie seed (bottom).  For xi = phi a mechanism row shows the C7ax -> C5 reallocation
(docs/ALANINE_BURNIN.md sections 10-11).  Frames: every 0.1 ps up to 40 ps (slow motion), every 0.5 ps after.
Run with the `abffr` env (imageio-ffmpeg).  Writes results/alanine_movie_v2/<case>/{*.mp4, movie_summary.json}.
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
sys.path.insert(0, SCRIPTS); sys.path.insert(0, os.path.join(SCRIPTS, "..", "src"))
from movie_common import render_movie                                       # noqa: E402

ROOT = os.path.abspath(os.path.join(SCRIPTS, ".."))
MV = os.path.join(ROOT, "results/alanine_movie_v2")
REF = os.path.join(ROOT, "results/alanine/reference/reference.npz")
CASES = {"phi": ("V_phi_abf", "V_phi_fr"), "psi": ("V_psi_abf", "V_psi_fr"), "2d": ("V2d_abf", "V2d_fr")}
C_ABF, C_FR = "#2f6fad", "#e8601c"
C_C5, C_OTHERBORN, C_DIE = "#b8ff3c", "#ffc27a", "#ff3030"
C_ISLAND, C_SHOULDER, C_C5BAND = "#d62728", "#c9a400", "#2ca02c"
SLOW_UNTIL = 40.0            # ps; frame every snapshot (0.1 ps) before, every 5th after
FADE = 5                     # snapshots an FR event stays visible
G = {}

DEG = math.pi / 180.0
ISLAND = (45.0, 90.0)
SHOULDER = (-105.0, -90.0)
BASINS = (("C$_5$", -152, 156), ("C$_7^{\\rm eq}$", -80, 72), (r"$\alpha_R$", -72, -36), ("C$_7^{\\rm ax}$", 66, -60))


def in_c5(phi_deg):
    return (phi_deg < -105.0) | (phi_deg >= 135.0)


def beta_psi(psi_deg):
    return (psi_deg >= 110.0) | (psi_deg < -150.0)


# ----------------------------------------------------------------------------- data
def _npz(stage):
    f = sorted(glob.glob(os.path.join(MV, stage, "raw", "*.npz")))
    if not f:
        raise SystemExit(f"missing run for stage {stage} under {MV}")
    return np.load(f[0], allow_pickle=True), f[0]


def _snap_seed_index(z):
    """The seed whose saved PMF equals the snapshot PMF at the first save after t = 0 (the 2-D runner does not record
    snapshot_seed_index in its meta; this identifies it from the data in either engine)."""
    t = np.asarray(z["times"], float); st = np.asarray(z["snap_times"], float)
    ti = int(np.argmin(abs(t - 2.0))); k = int(np.argmin(abs(st - t[ti])))
    assert abs(st[k] - t[ti]) < 1e-9
    pm = np.asarray(z["pmf"])[ti].astype(np.float32)
    dev = np.abs(pm.reshape(pm.shape[0], -1) - z["snap_pmf"][k].astype(np.float32).reshape(1, -1)).max(1)
    r0 = int(np.argmin(dev))
    assert dev[r0] < 1e-4 and np.sort(dev)[1] > 1e-3, f"cannot identify the snapshot seed ({np.sort(dev)[:2]})"
    return r0


def prepare(case):
    import analyze_alanine_1d as A1
    import analyze_alanine_burnin as AB
    from analyze_fr_start_timing import integrate, paired_stats
    from alanine.metrics_ala import aligned_l2, build_masks
    refs = A1.references()
    mfr, _ = AB.mf_references(refs)
    refd = np.load(REF, allow_pickle=True)
    F2 = np.asarray(refd["F"], float)
    kT = float(refs["kT"]); n = F2.shape[0]
    dz = 2 * math.pi / n
    two = case == "2d"
    d = dict(case=case, two=two, F2=F2, n=n)
    if two:
        pack = build_masks(F2, kT)
        wE, wU = pack["weights"]["equilibrium"], pack["weights"]["uniform8"]
        FE = pack["F"]
    else:
        pk = refs[case]["pack"]
        FE, wE = pk["F"], pk["weights"]["equilibrium"]
        wU = np.where(np.isfinite(FE), 1.0, 0.0)
    runs = {}
    for key, st in zip(("abf", "fr"), CASES[case]):
        z, path = _npz(st)
        meta = json.loads(str(z["meta"]))
        seeds = list(np.asarray(z["seeds"]).tolist())
        r0 = _snap_seed_index(z)
        if "snapshot_seed_index" in meta:
            assert r0 == int(meta["snapshot_seed_index"]), "snapshot seed index mismatch"
        r = dict(path=os.path.relpath(path, ROOT), seed=int(seeds[r0]), r0=r0, meta=meta, seeds=seeds,
                 st=np.asarray(z["snap_times"], float), t=np.asarray(z["times"], float), wid=z["snap_wid"],
                 die=z["snap_ev_die"], birth=z["snap_ev_birth"], N=int(meta["n_replicas"]))
        if two:
            r["phi"], r["psi"] = z["snap_phi"], z["snap_psi"]
        else:
            cvv, hid = z["snap_cv"], z["snap_hidden"]
            r["phi"], r["psi"] = (cvv, hid) if case == "phi" else (hid, cvv)
        # FR events: columns (slot, cv, hidden) in 1-D, (slot, phi, psi) in 2-D -> (slot, phi, psi)
        for k in ("die", "birth"):
            e = np.asarray(r[k], float)
            if e.size and case == "psi":
                e = e[:, [0, 2, 1]]
            r[k] = e
        # birth region of every FR-born walker (snapshot ids >= N index the birth record in order)
        nb = len(r["birth"])
        if nb:
            assert int(r["wid"].max()) - r["N"] + 1 == nb, "walker ids must index the birth record"
        bphi = np.degrees(r["birth"][:, 1]) if nb else np.zeros(0)
        born = r["wid"] >= r["N"]
        bidx = np.where(born, r["wid"] - r["N"], 0)
        r["born_c5"] = born & (in_c5(bphi[bidx]) if nb else False)
        r["born_other"] = born & ~r["born_c5"]
        pdeg, sdeg = np.degrees(r["phi"]), np.degrees(r["psi"])
        S = len(r["st"])
        # per-snapshot errors of the live PMF of the movie seed
        pm = z["snap_pmf"].astype(float)
        r["eF"] = np.array([aligned_l2(pm[i], FE, wE) for i in range(S)])
        r["eFu"] = np.array([aligned_l2(pm[i], FE, wU) for i in range(S)])
        # TV of the walkers from uniform (the scoreboard's coarse cells), per snapshot
        bi = np.clip(np.floor((r["phi"] + math.pi) / dz).astype(int), 0, n - 1)
        bj = np.clip(np.floor((r["psi"] + math.pi) / dz).astype(int), 0, n - 1)
        if two:
            h = np.zeros((S, n * n)); np.add.at(h, (np.repeat(np.arange(S), bi.shape[1]), (bi * n + bj).ravel()), 1)
            r["tv"], d["tv_floor"] = AB.tv_uniform(h.reshape(S, n, n), True, r["N"])
            r["h2"] = h.reshape(S, n, n)
        else:
            b1 = bi if case == "phi" else bj
            h = np.zeros((S, n)); np.add.at(h, (np.repeat(np.arange(S), b1.shape[1]), b1.ravel()), 1)
            r["tv"], d["tv_floor"] = AB.tv_uniform(h, False, r["N"])
        # mean-force error of the movie seed at the 1-ps saves; e_F of all seeds for the block contrast
        if two:
            import torch
            from alkanes import poisson2d as ps
            pmf = np.asarray(z["pmf"], float)                      # (T, R, n, n)
            R2 = mfr["2d"]
            s1, s2 = ps.spectral_gradient(torch.as_tensor(pmf[:, r0]), dz, dz)
            r["emf"] = np.sqrt((R2["w"] * ((s1.numpy() - R2["G1"]) ** 2 + (s2.numpy() - R2["G2"]) ** 2)).sum((-2, -1)))
            r["e_all"] = np.array([[aligned_l2(pmf[ti, s], FE, wE) for s in range(pmf.shape[1])] for ti in range(pmf.shape[0])])
        else:
            R1 = mfr[case]
            mf = np.asarray(z["mean_force"], float)[:, r0]
            mfa = mf - mf.mean(-1, keepdims=True)
            r["emf"] = np.sqrt((R1["w"] * (mfa - R1["G"]) ** 2).sum(-1))
            r["e_all"] = AB._aligned_l2_batch(np.asarray(z["pmf"], float), FE, wE)
        r["IF"] = integrate(r["t"], r["e_all"], 1, 100)
        # populations and hidden psi (movie seed)
        r["frac_pos"] = (pdeg > 0).mean(1)
        r["frac_island"] = ((pdeg >= ISLAND[0]) & (pdeg < ISLAND[1])).mean(1)
        c5 = in_c5(pdeg)
        r["frac_c5"] = c5.mean(1); r["frac_c5_born"] = (c5 & r["born_c5"]).mean(1)
        sh = (pdeg >= SHOULDER[0]) & (pdeg < SHOULDER[1]); bt = beta_psi(sdeg)
        k = 10                                                     # 1 ps trailing window
        cs = lambda a: np.convolve(a.astype(float), np.ones(k), mode="full")[:S]
        nsh, nb_, nbc = cs(sh.sum(1)), cs((sh & bt).sum(1)), cs((sh & bt & r["born_c5"]).sum(1))
        r["beta_sh"] = nb_ / np.maximum(nsh, 1); r["beta_sh_c5"] = nbc / np.maximum(nsh, 1)
        # cumulative events (by the snapshot slot they precede)
        for k2 in ("die", "birth"):
            e = r[k2]
            ph = np.degrees(e[:, 1]) if len(e) else np.zeros(0)
            sl = e[:, 0].astype(int) if len(e) else np.zeros(0, int)
            r[f"cum_{k2}"] = np.array([np.sum(sl <= i) for i in range(S)])
            if k2 == "die":
                isl = (ph >= ISLAND[0]) & (ph < ISLAND[1])
                r["cum_die_island"] = np.array([np.sum((sl <= i) & isl) for i in range(S)])
            else:
                r["cum_birth_c5"] = np.array([np.sum((sl <= i) & in_c5(ph)) for i in range(S)])
        runs[key] = r
    a, b = runs["abf"], runs["fr"]
    assert np.allclose(a["st"], b["st"]) and a["seed"] == b["seed"] and a["seeds"] == b["seeds"]
    d.update(abf=a, fr=b, S=len(a["st"]), N=a["N"], seed=a["seed"])
    blk = paired_stats(a["IF"], b["IF"])
    seed_rel = float((b["IF"][a["r0"]] - a["IF"][a["r0"]]) / a["IF"][a["r0"]])
    d["summary"] = dict(case=case, seed=a["seed"], seed_index=a["r0"], n_seeds=len(a["seeds"]),
                        dI_F_movie_seed=seed_rel, dI_F_block=blk, runs=[a["path"], b["path"]],
                        fr_deaths=int(b["cum_die"][-1]), fr_births=int(b["cum_birth"][-1]),
                        fr_deaths_island=int(b["cum_die_island"][-1]), fr_births_c5=int(b["cum_birth_c5"][-1]),
                        eF_final=[float(a["eF"][-1]), float(b["eF"][-1])], tv_floor=d["tv_floor"])
    # landscape image (reference F, kJ/mol; white above F_TOP or unvisited)
    import matplotlib
    from matplotlib import cm, colors
    top = 56.0
    lev = np.arange(0, top + 0.1, 4.0)
    norm = colors.BoundaryNorm(lev, 256)
    cmap = matplotlib.colormaps["Blues_r"]
    Fm = np.where(np.isfinite(F2), F2, np.inf)
    rgba = cmap(norm(np.clip(Fm, 0, top - 1e-6)))
    rgba[Fm >= top] = (1, 1, 1, 1)
    d["land"] = np.transpose(rgba, (1, 0, 2))                      # rows = psi, cols = phi
    return d


# ----------------------------------------------------------------------------- drawing
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                         "axes.unicode_minus": False, "axes.formatter.use_mathtext": True, "font.size": 13,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 15,
                         "axes.labelsize": 13, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5})
    return plt


def _frames(S, st):
    idx = [i for i in range(S) if st[i] <= SLOW_UNTIL + 1e-9]
    idx += [i for i in range(idx[-1] + 5, S, 5)]
    if idx[-1] != S - 1:
        idx.append(S - 1)
    return idx


def _rama(ax, r, i, d, fr_arm):
    ax.imshow(d["land"], origin="lower", extent=(-180, 180, -180, 180), aspect="auto", interpolation="bilinear")
    p, s = np.degrees(r["phi"][i]), np.degrees(r["psi"][i])
    nat = ~(r["born_c5"][i] | r["born_other"][i])
    ax.scatter(p[nat], s[nat], s=2.2, c="white", alpha=0.85, lw=0, zorder=3)
    if fr_arm:
        bo, bc = r["born_other"][i], r["born_c5"][i]
        ax.scatter(p[bo], s[bo], s=3.0, c=C_OTHERBORN, alpha=0.95, lw=0, zorder=4)
        ax.scatter(p[bc], s[bc], s=3.0, c=C_C5, alpha=0.95, lw=0, zorder=4)
        for k, mk, col in (("die", "x", C_DIE), ("birth", "o", C_C5)):
            e = r[k]
            if not len(e):
                continue
            age = i - e[:, 0]
            sel = (age >= 0) & (age < FADE)
            if sel.any():
                al = 1.0 - age[sel] / FADE
                rgba = np.zeros((sel.sum(), 4))
                rgba[:, :3] = np.array(__import__("matplotlib").colors.to_rgb(col)); rgba[:, 3] = al
                kw = dict(marker=mk, s=26, zorder=5)
                if mk == "o":
                    ax.scatter(np.degrees(e[sel, 1]), np.degrees(e[sel, 2]), facecolors="none", edgecolors=rgba, lw=1.0, **kw)
                else:
                    ax.scatter(np.degrees(e[sel, 1]), np.degrees(e[sel, 2]), c=rgba, lw=1.2, **kw)
    for lab, x, y in BASINS:
        ax.text(x, y, lab, color="#ffd84d", fontsize=12, ha="center", va="center", zorder=6,
                path_effects=[__import__("matplotlib.patheffects", fromlist=["x"]).withStroke(linewidth=2.2, foreground="#0b2545")])
    if d["case"] == "phi":
        for x0 in SHOULDER:
            ax.axvline(x0, color=C_SHOULDER, lw=0.9, ls="--", zorder=2)
        for x0 in ISLAND:
            ax.axvline(x0, color=C_ISLAND, lw=0.9, ls="--", zorder=2)
        ax.text(np.mean(SHOULDER), 183, "shoulder", color=C_SHOULDER, fontsize=10, ha="center", va="bottom")
        ax.text(np.mean(ISLAND), 183, "island", color=C_ISLAND, fontsize=10, ha="center", va="bottom")
    ax.set_xlim(-180, 180); ax.set_ylim(-180, 180)
    ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_yticks([-180, -90, 0, 90, 180])
    box = dict(boxstyle="round,pad=0.3", fc="#0b2545", ec="none", alpha=0.72)
    ax.text(0.015, 0.02, f"$\\phi>0$: {100 * r['frac_pos'][i]:.1f} %", transform=ax.transAxes, color="white",
            fontsize=11, ha="left", va="bottom", zorder=7, bbox=box)
    if fr_arm:
        txt = (f"FR deaths {r['cum_die'][i]:,}  (island {r['cum_die_island'][i]:,})\n"
               f"FR births {r['cum_birth'][i]:,}  (in C$_5$ {r['cum_birth_c5'][i]:,})")
        ax.text(0.985, 0.02, txt, transform=ax.transAxes, color="white", fontsize=10.5, ha="right", va="bottom", zorder=7,
                linespacing=1.3, bbox=box)


def _hist1d(ax, r, i, d, col, show_uniform):
    case = d["case"]
    x = np.degrees(r["phi"][i] if case == "phi" else r["psi"][i])
    edges = np.linspace(-180, 180, 25)
    h, _ = np.histogram(x, edges)
    y = h / h.sum() * 24.0
    if case == "phi":
        ax.axvspan(*ISLAND, color=C_ISLAND, alpha=0.10, lw=0); ax.axvspan(*SHOULDER, color=C_SHOULDER, alpha=0.16, lw=0)
        ax.axvspan(-180, -105, color=C_C5BAND, alpha=0.08, lw=0); ax.axvspan(135, 180, color=C_C5BAND, alpha=0.08, lw=0)
    yc = np.minimum(y, 3.0)
    ax.stairs(yc, edges, color=col, lw=1.6, fill=False, zorder=3)
    ax.stairs(yc, edges, color=col, alpha=0.18, fill=True, zorder=2)
    over = y > 3.0
    if over.any():
        ax.scatter(0.5 * (edges[:-1] + edges[1:])[over], np.full(over.sum(), 2.93), marker="^", color=col, s=22, zorder=4)
    ax.axhline(1.0, color="0.3", ls="--", lw=1.0)
    if show_uniform:
        ax.text(178, 1.07, "uniform", color="0.35", fontsize=11, ha="right", va="bottom")
    ax.set_xlim(-180, 180); ax.set_ylim(0, 3.0); ax.set_xticks([-180, -90, 0, 90, 180])
    lab = "\\phi" if case == "phi" else "\\psi"
    ax.set_xlabel(f"${lab}=\\xi$ (deg)")


def _hist2d(ax, r, i, d):
    from analyze_alanine_burnin import _pool_cells
    h = r["h2"][i]
    hp, sizes = _pool_cells(h[None], 8, [1, 2])
    p = hp[0] / hp[0].sum(); q = sizes / sizes.sum()
    v = np.log2(np.maximum(p / q, 1e-3))
    im = ax.imshow(v.T, origin="lower", extent=(-180, 180, -180, 180), aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2,
                   interpolation="nearest")
    ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_yticks([-180, -90, 0, 90, 180])
    ax.set_xlabel("$\\phi$ (deg)")
    return im


def _curve(ax, t, y, i_t, col, ls="-", lw=1.8, dot=True):
    m = t <= i_t + 1e-9
    if m.sum() == 0:
        return
    ax.plot(t[m], y[m], color=col, lw=lw, ls=ls)
    if dot:
        ax.plot(t[m][-1], y[m][-1], "o", color=col, ms=5)


def draw_frame(job):
    i, path = job
    plt = _style()
    d = G["d"]
    a, b = d["abf"], d["fr"]
    tnow = a["st"][i]
    phi_case = d["case"] == "phi"
    H = 14.8 if phi_case else 11.2
    fig = plt.figure(figsize=(12.8, H), dpi=100)
    top_h = (4.0 / H, 1.6 / H)
    y0 = 1.0 - 0.75 / H
    xs, w = ((0.075, 0.52), 0.405) if d["two"] else ((0.075, 0.545), 0.43)
    axR = [fig.add_axes([x, y0 - top_h[0], w, top_h[0]]) for x in xs]
    y1 = y0 - top_h[0] - 0.62 / H
    axH = [fig.add_axes([x, y1 - top_h[1], w, top_h[1]]) for x in xs]
    for ax, r, col, nm, fr_arm in zip(axR, (a, b), (C_ABF, C_FR), ("ABF", "ABF + FR"), (False, True)):
        _rama(ax, r, i, d, fr_arm)
        ax.set_title(nm, color=col, fontsize=17, pad=16)
    axR[0].set_ylabel("$\\psi$ (deg)"); axR[1].set_yticklabels([])
    if d["two"]:
        for ax, r in zip(axH, (a, b)):
            im = _hist2d(ax, r, i, d)
        axH[0].set_ylabel("$\\psi$ (deg)"); axH[1].set_yticklabels([])
        cax = fig.add_axes([xs[1] + w + 0.01, y1 - top_h[1], 0.012, top_h[1]])
        cb = fig.colorbar(im, cax=cax, ticks=[-2, -1, 0, 1, 2]); cb.ax.set_yticklabels(["1/4", "1/2", "1", "2", "4"])
        cb.set_label("histogram / uniform", fontsize=11)
    else:
        for k, (ax, r, col) in enumerate(zip(axH, (a, b), (C_ABF, C_FR))):
            _hist1d(ax, r, i, d, col, show_uniform=(k == 1))
        axH[0].set_ylabel("histogram of $\\xi$\n/ uniform"); axH[1].set_yticklabels([])
    yb = y1 - top_h[1] - 0.95 / H
    cw, gap = 0.255, 0.075
    cx = [0.075 + k * (cw + gap) for k in range(3)]
    if phi_case:
        mh = 2.15 / H
        axM = [fig.add_axes([x, yb - mh, cw, mh]) for x in cx]
        _mechanism(axM, a, b, tnow, d)
        yb = yb - mh - 0.92 / H
    ch = 2.35 / H
    axC = [fig.add_axes([x, yb - ch, cw, ch]) for x in cx]
    _convergence(axC, a, b, tnow, d)
    cvl = {"phi": "\\phi", "psi": "\\psi", "2d": "(\\phi,\\psi)"}[d["case"]]
    fig.text(0.5, 1.0 - 0.36 / H, f"$\\xi={cvl}$,   $t={tnow:5.1f}$ ps", ha="center", va="center", fontsize=20)
    if tnow > SLOW_UNTIL + 1e-9:                                   # corner note: never collides with the column labels
        fig.text(0.985, 1.0 - 0.36 / H, "playback $5\\times$ faster", ha="right", va="center", fontsize=13, color="0.35")
    s = d["summary"]
    fig.text(0.5, 0.012, f"alanine dipeptide, 300 K, {d['N']} walkers; ABF ramp 5 ps, FR rate 0.05 (uniform target on $\\xi$). "
             f"Seed {s['seed']} = median of {s['n_seeds']}; its $\\Delta I_F$ {100 * s['dI_F_movie_seed']:+.1f} %, "
             f"{s['n_seeds']}-seed median {100 * s['dI_F_block']['median']:+.1f} %.", ha="center", va="bottom", fontsize=10.5, color="0.35")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return i


def _mechanism(ax, a, b, tnow, d):
    st = a["st"]
    x = ax[0]
    _curve(x, st, 100 * a["frac_island"], tnow, C_ABF); _curve(x, st, 100 * b["frac_island"], tnow, C_FR)
    x.axhline(100 * (ISLAND[1] - ISLAND[0]) / 360, color="0.3", ls=":", lw=1.0)
    x.text(99, 100 * 45 / 360 + 0.8, "uniform", color="0.35", fontsize=10, ha="right", va="bottom")
    x.set_ylim(0, max(30, 100 * max(a["frac_island"].max(), b["frac_island"].max()) * 1.08))
    x.set_title("C$_7^{\\rm ax}$ island ($45^\\circ\\leq\\phi<90^\\circ$)", fontsize=13.5)
    x.set_ylabel("% of walkers")
    x.text(0.97, 0.93, f"FR deaths here: {b['cum_die_island'][int(np.searchsorted(st, tnow + 1e-9) - 1)]:,}",
           transform=x.transAxes, ha="right", va="top", fontsize=10.5, color=C_DIE)
    x = ax[1]
    ii = int(np.searchsorted(st, tnow + 1e-9) - 1)
    m = st <= tnow + 1e-9
    x.fill_between(st[m], 100 * (b["frac_c5"][m] - b["frac_c5_born"][m]), 100 * b["frac_c5"][m], color=C_C5, alpha=0.55,
                   lw=0, label="walkers FR gave birth to in C$_5$")
    _curve(x, st, 100 * a["frac_c5"], tnow, C_ABF); _curve(x, st, 100 * b["frac_c5"], tnow, C_FR)
    x.axhline(100 * 120 / 360, color="0.3", ls=":", lw=1.0)
    x.text(99, 100 * 120 / 360 + 0.8, "uniform", color="0.35", fontsize=10, ha="right", va="bottom")
    x.set_ylim(0, 60); x.legend(loc="lower right", fontsize=9.5, frameon=False)
    x.set_title("C$_5$ ($\\phi<-105^\\circ$ or $\\phi\\geq135^\\circ$)", fontsize=13.5)
    x.text(0.97, 0.93, f"FR births here: {b['cum_birth_c5'][ii]:,}", transform=x.transAxes, ha="right", va="top",
           fontsize=10.5, color="#3d8f00")
    x = ax[2]
    x.fill_between(st[m], 0, b["beta_sh_c5"][m], color=C_C5, alpha=0.55, lw=0, label="from walkers born in C$_5$")
    _curve(x, st, a["beta_sh"], tnow, C_ABF); _curve(x, st, b["beta_sh"], tnow, C_FR)
    beq = G["beta_eq"]
    x.axhline(beq, color="k", ls=":", lw=1.0)
    x.text(99, beq + 0.02, f"target {beq:.2f} ($\\psi$ at equilibrium given $\\phi$)", color="0.2", fontsize=10,
           ha="right", va="bottom")
    x.set_ylim(0, 1); x.legend(loc="upper right", fontsize=9.5, frameon=False)
    x.set_title("hidden $\\psi$ at the shoulder ($\\phi\\approx-98^\\circ$)", fontsize=13.5)
    x.set_ylabel("$\\beta$-type $\\psi$ fraction (1 ps)")
    for xx in ax:
        xx.set_xlim(0, 100); xx.set_xlabel("time $t$ (ps)", fontsize=12)
        xx.axvline(tnow, color="0.75", lw=0.8, zorder=0)


def _convergence(ax, a, b, tnow, d):
    st, t = a["st"], a["t"]
    x = ax[0]
    _curve(x, st, a["eF"], tnow, C_ABF); _curve(x, st, b["eF"], tnow, C_FR)
    if d["case"] == "phi":
        _curve(x, st, a["eFu"], tnow, C_ABF, ls="--", lw=1.1, dot=False)
        _curve(x, st, b["eFu"], tnow, C_FR, ls="--", lw=1.1, dot=False)
        x.text(0.97, 0.97, "solid: equilibrium-weighted\ndashed: uniform-weighted", transform=x.transAxes, ha="right",
               va="top", fontsize=9.5, color="0.3")
    x.set_title("Free energy $e_F$"); x.set_ylabel("kJ/mol")
    lo = min(np.min(a["eF"][st >= 1]), np.min(b["eF"][st >= 1])) * 0.7
    hi = max(a["eF"].max(), b["eF"].max(), (a["eFu"].max() if d["case"] == "phi" else 0)) * 1.3
    x.set_ylim(lo, hi)
    x = ax[1]
    _curve(x, t, a["emf"], tnow, C_ABF); _curve(x, t, b["emf"], tnow, C_FR)
    x.set_title("Mean force $e_{F'}$"); x.set_ylabel("kJ/mol/rad")
    x.set_ylim(min(a["emf"][t >= 1].min(), b["emf"][t >= 1].min()) * 0.7, max(a["emf"].max(), b["emf"].max()) * 1.3)
    x = ax[2]
    _curve(x, st, a["tv"], tnow, C_ABF, lw=1.4); _curve(x, st, b["tv"], tnow, C_FR, lw=1.4)
    x.axhline(d["tv_floor"], color="0.3", ls=":", lw=1.0)
    x.set_title("Marginal $e_\\xi$ (TV to uniform)")
    x.set_ylim(d["tv_floor"] * 0.6, max(a["tv"].max(), b["tv"].max()) * 1.3)
    for xx in ax:
        xx.set_yscale("log"); xx.set_xlim(0, 100); xx.set_xlabel("time $t$ (ps)", fontsize=12)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=tuple(CASES), required=True)
    ap.add_argument("--only", type=int, default=None, help="render one frame (index into the frame list) and stop")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--root", default=None, help="read runs from (and write the movie to) this root instead (smoke tests)")
    args = ap.parse_args()
    global MV
    if args.root:
        MV = os.path.abspath(args.root)
    d = prepare(args.case)
    G["d"] = d
    if args.case == "phi":
        import diag_alanine_phi_marginal as DG
        G["beta_eq"] = DG.target_beta_psi(DG.references(), 5)
    out = os.path.join(MV, args.case)
    os.makedirs(out, exist_ok=True)
    idx = _frames(d["S"], d["abf"]["st"])
    S2 = len(idx)
    G["idx"] = idx

    def job(jb):                                                   # map frame number -> snapshot index
        k, p = jb
        return draw_frame((idx[k], p))

    G["job"] = job
    mp4 = os.path.join(out, f"alanine_{args.case}_abf_vs_fr.mp4")
    render_movie(_job_entry, S2, stride=1, frames_dir=os.path.join(out, "frames"), workers=args.workers, fps=args.fps,
                 mp4=mp4, only=args.only, hold_seconds=2.5, root=ROOT)
    s = dict(d["summary"])
    s["frames"] = S2; s["fps"] = args.fps; s["slow_until_ps"] = SLOW_UNTIL
    if args.only is None:
        json.dump(s, open(os.path.join(out, "movie_summary.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in s.items() if k != "dI_F_block"}, default=float))
    print("block dI_F:", s["dI_F_block"])


def _job_entry(jb):
    return G["job"](jb)


if __name__ == "__main__":
    main()
