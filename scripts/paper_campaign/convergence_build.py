#!/usr/bin/env python3
"""Build stage of the convergence package (login node; reads only the per-seed CSVs and meta/_export written by
convergence.py export / wallclock, plus small committed files): quartile CSVs, meta/<bench>.json, three-panel figures,
supplementary figures, Experiment II figures and CONVERGENCE_SUMMARY.md.

    python scripts/paper_campaign/convergence.py build
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

import convergence as C

os.environ.setdefault("MPLCONFIGDIR", "/scratch/users/nus/e1297740/cache/mpl")
import plot as P  # noqa: E402  (campaign palette, rcParams, log-axis helpers)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = C.ROOT
TABLE1 = os.path.join(ROOT, "results", "paper_campaign", "analysis", "prod", "table1.json")
PER_SEED_JSON = os.path.join(ROOT, "results", "paper_campaign", "summaries", "per_seed.json")
TITLE = {"gateway": "B1 entropic gateway", "b2": "B2 three-well bi-channel (negative control)",
         "lta": "B3 ethane / LTA 150 K", "alanine_phi": "B4 alanine dipeptide, ξ = φ",
         "alanine_psi": "B5 alanine dipeptide, ξ = ψ", "alanine_2d": "B6 alanine dipeptide, ξ = (φ, ψ)",
         "b2_leftwell": "B2 left-well start (sensitivity block)", "lta_r2": "B3 LTA, R2 online-stop schedule (secondary block)"}
TLAB = {"cpu_red": "t (reduced time)", "lta": "t (engine time units; h = 2e-4 per step)", "ala": "t (ps)"}
YLAB = {"eF": "e$_F$", "eFp": "e$_{F^{\\prime}}$", "exi": "e$_\\xi$ = ‖p̂$_t$ − u‖$_{L^2}$", "eF_u": "e$_F^{\\,u}$ (uniform weight)",
        "exi_hist": "e$_\\xi$ (raw histogram)", "exi_kde_lo": "e$_\\xi$ (KDE, (2/3)σ$_0$)", "exi_kde_hi": "e$_\\xi$ (KDE, (4/3)σ$_0$)",
        "tv": "TV(p$_t$, u)", "phi_pos": "fraction of walkers with φ > 0", "eFp_stat": "e$_{F^{\\prime}}^{stat}$"}
PTITLE = {"eF": "(a) free-energy error", "eFp": "(b) mean-force error", "exi": "(c) RC-marginal error vs uniform (KDE)"}
EXI_ALL = ("exi_hist", "exi_kde_lo", "exi", "exi_kde_hi")          # panel (c) and its estimator sensitivity
EXI_NAME = {"exi_hist": "raw histogram", "exi_kde_lo": "KDE (2/3)σ₀", "exi": "KDE σ₀ (panel c)", "exi_kde_hi": "KDE (4/3)σ₀"}
# windows of the estimator-sensitivity table: [t0, T/4], [T/4, T/2], [T/2, T] and [t0, T], from CHECK_FRAC (which
# predates the KDE change); chosen after the B4 / B5 peek of 2026-12-17, as PREREGISTRATION §8 item 4 discloses
LOGX = {"gateway": True, "lta": True, "lta_r2": True}
# crossing levels for the benchmarks without Experiment II thresholds: multiples of ABF's Table 1 median e_F(T),
# fixed in code before the curves were read
REL_LEVELS = (("loose", 2.0), ("mid", 1.25), ("strict", 1.0))
CHECK_FRAC = (0.10, 0.25, 0.50, 1.00)


def engine(block):
    return C.BLOCKS[block][1]


def kind(block):
    return C.BLOCKS[block][0]


def tlabel(block):
    if kind(block) == "ala":
        return TLAB["ala"]
    return TLAB["lta"] if engine(block) == "lta" else TLAB["cpu_red"]


DISPLAY = {"x^-1/2": "x$^{-1/2}$", "rad^-1/2": "rad$^{-1/2}$", "rad^-1": "rad$^{-1}$",
           "reduced energy (beta = 16)": "reduced energy", "reduced energy (beta = 4)": "reduced energy",
           "reduced force (energy per unit x)": "reduced force"}


def unit(block, m, ex):
    u = _unit(block, m, ex)
    return DISPLAY.get(u, u)


def _unit(block, m, ex):
    return ex["units"]["exi" if m.startswith("exi") else ("eFp" if m in ("eFp", "eFp_stat") else "eF")] if m in (
        "eF", "eFp", "eF_u", "eFp_stat") + EXI_ALL else ("1" if m in ("tv", "phi_pos") else "")


def schedule(block, ex, w10=False):
    """Selection on / off, ABF ramp and estimator markers per block (from the configs and run metadata).  w10: the
    supplementary ABF-w10 curves are drawn (adds their 10 ps ramp end); the main figures and metas never pass it."""
    e = engine(block)
    if e == "gateway":
        return dict(selection_on_t=0.0, selection_first_opportunity_t=0.004, selection_every_t=0.004,
                    selection_off_t=None, rate_ramp=dict(form="g(t) = gamma (1 - exp(-t / tau))", tau=4.0),
                    abf_ramp=None, estimator_switch_t=None,
                    markers=[dict(t=4.0, label="selection-rate ramp τ = 4", ls=":")],
                    text="selection (all four methods) from the first opportunity t = 0.004, every 0.004, rate ramped "
                         "as g(t) = gamma (1 - e^{-t/4}); never stopped. ABF: own-bin bias Gamma = M / (C + 1), no ramp.")
    if e == "b2":
        return dict(selection_on_t=0.0, selection_first_opportunity_t=0.01, selection_every_t=0.01, selection_off_t=None,
                    rate_ramp=dict(form="r(t) = gamma (1 - exp(-t / tau))", tau=20.0), abf_ramp=None,
                    estimator_switch_t=None, markers=[dict(t=20.0, label="selection-rate ramp τ = 20", ls=":")],
                    text="selection from t = 0 (first opportunity t = 0.01, every 0.01 = 5 steps), rate ramped as "
                         "r(t) = gamma (1 - e^{-t/20}); never stopped. ABF: walker's own pre-move bin, no ramp.")
    if e == "lta":
        r2 = block == "lta_r2"
        stops = {}
        if r2:
            for a, A in ex["arms"].items():
                v = [float(x["r2_t_stop"]) for x in A["summary"].values()
                     if x.get("r2_t_stop") is not None and math.isfinite(float(x["r2_t_stop"]))]
                if v:
                    stops[a] = dict(median=float(np.median(v)), min=float(min(v)), max=float(max(v)), n=len(v))
        return dict(selection_on_t=4.0, selection_every_t=0.001, selection_off_t=("per seed (R2 online stop)" if r2 else None),
                    r2_stop_t=stops or None,
                    rate_ramp=None, abf_ramp=dict(t0=0.0, t1=4.0), estimator_switch_t=4.0,
                    markers=[dict(t=4.0, label="t = 4: ABF ramp ends, estimator switch, selection on", ls="--")],
                    text="ABF bias ramp over 0 <= t <= 4 (warm-up 20 000 steps); at t = 4 the reported estimator switches "
                         "from the all-steps to the production accumulators (burn-in 20 000 steps) and selection starts "
                         "(every 5 steps = 0.001); " + ("stopped per seed by the R2 occupancy controller." if r2 else
                                                        "never stopped."))
    mk = [dict(t=5.0, label="ABF ramp ends (5 ps)", ls="--")]
    ramp = dict(t0=0.0, t1=5.0)
    txt = ("selection from t = 0, every 500 steps = 0.5 ps, never stopped (fr_stop_steps = 0 means never, "
           "core1d_ala); ABF bias ramp 0-5 ps (abf_warmup_steps 5000) for every method.")
    if w10:
        mk.append(dict(t=10.0, label="ABF-w10 ramp ends (10 ps)", ls=(0, (4, 2))))
        ramp["abf_w10_t1"] = 10.0
        txt += " Supplementary ABF-w10: ramp 0-10 ps (abf_warmup_steps 10000)."
    return dict(selection_on_t=0.0, selection_every_t=0.5, selection_off_t=None, rate_ramp=None,
                abf_ramp=ramp, estimator_switch_t=None, markers=mk, text=txt)


# -------------------------------------------------------------------------------------------------- CSV assembly
def load_block(block):
    """The export and the MAIN arms (the five methods; ABF-w10 is built separately, see build_w10)."""
    ex = C.jload(os.path.join(C.D_EXPORT, f"{block}.json"))
    arms = [a for a in C.MAIN_ORDER if a in ex["arms"]]
    return ex, arms


def seed_path(block, m, arm):
    return os.path.join(C.seed_dir(block, m, arm), f"{block}_{m}_{C.ARM_ID[arm]}.csv")


def per_seed(block, m, arm):
    return C.read_seed_csv(seed_path(block, m, arm))


def quartile_csv(block, m, arms, out, extra=None):
    t0, cols = None, []
    for a in arms:
        if extra and a in extra:
            t, x, _s = extra[a]
        else:
            t, x, _s = per_seed(block, m, a)
        if t0 is None:
            t0 = t
        elif not np.array_equal(t, t0):
            raise SystemExit(f"{block} {m}: time grids differ between arms")
        cols.append((C.ARM_ID[a], x))
    C.write_quartile_csv(out, t0, cols)
    return out


def csv_quartiles(path):
    """t and {arm_id: {median, q25, q75}}; path may be a list of CSVs on the same grid (main + supplementary)."""
    if isinstance(path, (list, tuple)):
        t, q = csv_quartiles(path[0])
        for p_ in path[1:]:
            t2, q2 = csv_quartiles(p_)
            if not np.array_equal(t, t2):
                raise SystemExit(f"{p_}: time grid differs from {path[0]}")
            q.update(q2)
        return t, q
    head, a = C.read_csv(path)
    out = {}
    for i, h in enumerate(head[1:], 1):
        aid, q = h.rsplit("_", 1)
        out.setdefault(aid, {})[q] = a[:, i]
    return a[:, 0], out


# ------------------------------------------------------------------------------------------------------ statistics
def integrated(t, e, t0, T):
    m = (t >= t0 - 1e-12) & (t <= T + 1e-12)
    tt, ee = t[m], e[m]
    return np.trapezoid(ee, tt, axis=0) / (tt[-1] - tt[0])


def reproduce(block, ex, arms, t1, src=None):
    """Per arm I_F / e_F(T) quartiles from the per-seed CSVs vs Table 1 (arms) and summaries/per_seed.json; family-1
    median G vs Table 1."""
    import stats as S
    t0, T = ex["window"]["t0"], ex["window"]["T"]
    out = dict(arms={}, family1=[])
    I = {}
    for a in arms:
        t, x, seeds = per_seed((src or {}).get(a, block), "eF", a)
        Iv = integrated(t, x, t0, T)
        eT = x[-1]
        I[a] = dict(zip(seeds, Iv))
        q = lambda v: [float(z) for z in np.percentile(v, [25, 50, 75])]  # noqa: E731
        row = next((r for r in t1["arms"] if r["block"] == block and r["method"] == a), None)
        o = dict(n=len(seeds), I_F_quartiles_from_csv=q(Iv), e_F_T_quartiles_from_csv=q(eT))
        if row:
            o.update(table1_I_F_quartiles=row["I_F_quartiles"], table1_e_F_T_quartiles=row["e_F_T_quartiles"],
                     max_rel_dev_I_F=float(np.max(np.abs(np.array(o["I_F_quartiles_from_csv"]) - row["I_F_quartiles"])
                                                  / np.abs(row["I_F_quartiles"]))),
                     max_rel_dev_e_F_T=float(np.max(np.abs(np.array(o["e_F_T_quartiles_from_csv"]) - row["e_F_T_quartiles"])
                                                    / np.abs(row["e_F_T_quartiles"]))))
        out["arms"][C.ARM_ID[a]] = o
    if "abf" in I:
        for r in t1["family1"] + t1.get("secondary", []):
            blk = r.get("benchmark", r.get("block"))
            if blk != block or r["ref"] != "abf" or r.get("metric", "I_F") != "I_F" or r["method"] not in I:
                continue
            seeds = sorted(I["abf"])
            G = S.paired_G(np.array([I[r["method"]][s] for s in seeds]), np.array([I["abf"][s] for s in seeds]))
            out["family1"].append(dict(method=C.ARM_ID[r["method"]], median_G_from_csv=float(np.median(G)),
                                       table1_median_G=r["median_G"], table1_ci=r["ci"], wins=r["wins"], n=r["n"],
                                       verdict=r.get("verdict"), abs_dev=abs(float(np.median(G)) - r["median_G"])))
    return out


def crossing(t, med, eps):
    """(first save with median <= eps, first save after which the median stays <= eps), inf if never."""
    ok = med <= eps
    first = float(t[np.argmax(ok)]) if ok.any() else math.inf
    if ok[-1]:
        bad = np.flatnonzero(~ok)
        pers = float(t[bad[-1] + 1]) if bad.size else float(t[0])
    else:
        pers = math.inf
    return first, pers


def levels(block, t1):
    """Crossing levels: Experiment II thresholds where they exist (B1, B3, B4), else multiples of ABF's Table 1 median
    e_F(T) (REL_LEVELS)."""
    sysmap = {"gateway": "gateway", "lta": "lta", "alanine_phi": "alanine_phi"}
    if block in sysmap:
        if block == "alanine_phi":
            import wc_alanine as WA
            thr = WA.thresholds(WA.load_config())
        else:
            import wc_cpu as WC
            thr = WC.thresholds(block, WC.load_config())
        return [(k, float(v)) for k, v in thr.items()], "Experiment II thresholds (configs/paper_campaign/wallclock_*.json)"
    row = next(r for r in t1["arms"] if r["block"] == block and r["method"] == "abf")
    m = row["e_F_T_quartiles"][1]
    return [(k, c * m) for k, c in REL_LEVELS], (f"multiples {', '.join(f'{c:g}' for _, c in REL_LEVELS)} of ABF's Table 1 "
                                                 f"median e_F(T) = {m:.4g} (rule fixed before reading the curves)")


# -------------------------------------------------------------------------------------------------------- figures
def _fl(ex, m):
    return [f for f in ex["floors"].get(m, []) if f.get("drawn")]


def draw_panel(ax, block, ex, m, arms, path, sched, show_markers=True, floors=True, logx=None):
    t, q = csv_quartiles(path)
    for a in arms:
        aid = C.ARM_ID[a]
        st = P._style(a)
        ax.fill_between(t, q[aid]["q25"], q[aid]["q75"], color=P.PALETTE[a], alpha=0.13, lw=0, zorder=2)
        ax.plot(t, q[aid]["median"], zorder=3, **st)
    lx = LOGX.get(block, False) if logx is None else logx
    ax.set_yscale("log")
    if lx:
        ax.set_xscale("log")
        ax.set_xlim(t[0], t[-1])
    else:
        ax.set_xlim(0.0 if t[0] >= 0 else t[0], t[-1])
    t0 = ex["window"]["t0"]
    if t0 > t[0] + 1e-12:
        ax.axvspan(t[0] if lx else min(0.0, t[0]), t0, color="#EEEEEE", lw=0, zorder=0)
        ax.axvline(t0, color=P.INK2, lw=0.6, ls="-", zorder=1)
    if floors:
        for f in _fl(ex, m):
            P._floor(ax, f["value"], f"{f['label']} {f['value']:.3g}", loc="right")
    if show_markers:
        for mk in sched["markers"]:
            if abs(mk["t"] - t0) < 1e-9 and mk["ls"] == "-":
                continue
            ax.axvline(mk["t"], color="#888888", lw=0.7, ls=mk["ls"], zorder=1)
        for a, st in (sched.get("r2_stop_t") or {}).items():
            ax.plot([st["median"]] * 2, [0.9, 1.0], transform=ax.get_xaxis_transform(), color=P.PALETTE[a], lw=1.6,
                    solid_capstyle="butt", zorder=4)
    P._logy(ax)
    if lx:
        P._logy(ax, "x")
    ax.set_xlabel(tlabel(block))
    u = unit(block, m, ex)
    ax.set_ylabel(f"{YLAB[m]} ({u})" if u and u != "1" else YLAB[m])
    return t, q


def legend(fig, arms, block, ex, sched, y=-0.02, floors=True, ncol=5):
    h = [Line2D([], [], **P._style(a), label=P.LABEL[a]) for a in arms]
    h.append(Patch(color="#999999", alpha=0.3, lw=0, label="IQR across seeds"))
    if ex["window"]["t0"] > ex["t"][0] + 1e-12:
        h.append(Patch(color="#EEEEEE", lw=0, label=f"before t₀ = {ex['window']['t0']:g} (outside the Ī$_F$ window)"))
    for mk in sched["markers"]:
        h.append(Line2D([], [], color="#888888", lw=0.7, ls=mk["ls"], label=mk["label"]))
    if sched.get("r2_stop_t"):
        h.append(Line2D([], [], color="#555555", lw=1.6, label="top ticks: median R2 stop time per arm"))
    if floors:
        h.append(Line2D([], [], color=P.INK2, lw=0.7, ls=":", label="floor (value printed)"))
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, y), ncol=min(len(h), ncol), frameon=False,
               fontsize=6.5, handlelength=2.2, columnspacing=1.2)


def figure(block, ex, arms, paths, out_dir, name, title, metrics=C.PANEL, ptitles=None, logx=None, w10=False):
    sched = schedule(block, ex, w10)
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.55 * len(metrics), 2.35))
    axes = np.atleast_1d(axes)
    for ax, m, pth, k in zip(axes, metrics, paths, range(len(metrics))):
        draw_panel(ax, block, ex, m, arms, pth, sched, logx=logx)
        ax.set_title((ptitles or PTITLE)[m] if isinstance((ptitles or PTITLE), dict) else (ptitles or PTITLE)[k],
                     loc="left", fontsize=7.5)
    fig.suptitle(title, fontsize=8, x=0.01, ha="left", y=1.04 + (0.02 if w10 else 0.0))
    fig.tight_layout(w_pad=1.2)
    legend(fig, arms, block, ex, sched, ncol=(6 if w10 else 5) if len(metrics) >= 3 else 3)
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.03,
                    **({"metadata": {"CreationDate": None}} if ext == "pdf" else {}))
    plt.close(fig)
    return [os.path.relpath(os.path.join(out_dir, f"{name}.{e}"), ROOT) for e in ("pdf", "png")]


def panel_c_text(block, ex):
    e = engine(block)
    import marginal as MG
    K = C.GEOM[e][0]
    return (f"(c): binned Gaussian KDE of the instantaneous replica histogram ({'97 x 97 cells' if e == '2d' else f'{K} bins'}), "
            f"h = σ$_0$ = {MG.sigma0(e):g}{' rad' if e in ('lta', 'phi', 'psi', '2d') else ''} for every arm, N = {ex['N']}")


# ------------------------------------------------------------------------------------------------------------ meta
DEF_EXI_HIST = ("exi_hist (supplementary; panel (c) until 2026-12-17): ||c / (N w) - u||_{L2} = sqrt(sum_k (c_k / (N w) "
                "- 1/|D|)^2 w) of the raw INSTANTANEOUS histogram c_k (counts of the N current replicas on the K equal "
                "cells of width [area] w covering the domain D of measure |D|); the UROPS 2026 definition "
                "(deliverables/UROPS_2026/scripts/common.l2_to_uniform). Its sampling term (1 - 1/K)/(N w) is as large "
                "as the signal at the campaign's N and K, which is why panel (c) now uses the KDE.")


def definitions(block):
    import analyze as A
    import marginal as MG
    d = dict(e_F=A.DEFINITIONS["e_F"], e_Fp=A.DEFINITIONS["e_Fp"], e_xi=MG.DEF_EXI, e_xi_hist=DEF_EXI_HIST,
             e_xi_level=MG.DEF_LEVEL, I_F=A.DEFINITIONS["I_F"],
             statistics="median and 25th / 75th percentiles ACROSS SEEDS of the per-seed error at every saved checkpoint "
                        "(numpy percentile, linear interpolation); not confidence bounds",
             tv=A.DEFINITIONS["tv"])
    if kind(block) == "ala":
        d["e_F_u"] = ("alanine e_F with UNIFORM weight: 1-D on the reference's finite support, 2-D on the 8 kT mask "
                      "(calibrate_alanine._refs: weights 'uniform8'); same alignment")
        d["phi_pos"] = A.DEFINITIONS["hidden phi"]
    if block == "gateway":
        d["e_Fp_stat"] = A.DEFINITIONS["e_Fp_stat"]
    return d


def unique(vals):
    out = []
    for v in vals:
        if v not in out:
            out.append(v)
    return out


def provenance(ex, arms):
    pv = {}
    for a in arms:
        P_ = ex["arms"][a]["prov"]
        if kind(ex["block"]) == "cpu":
            pv[C.ARM_ID[a]] = dict(
                cell=unique([p["cell"] for p in P_]), git_commit=unique([p["git_commit"] for p in P_]),
                engine_sha256=unique([p["engine_sha256"] for p in P_]),
                benchmarks_sha256=unique([p["benchmarks_sha256"] for p in P_]),
                engine_method=unique([p["engine_method"] for p in P_]), knobs=unique([p["knobs"] for p in P_]),
                kappa=unique([p["kappa"] for p in P_]), pbs_job=unique([p["pbs_job"] for p in P_]),
                cpu=unique([p["cpu"] for p in P_]), numba_threads=unique([p["numba_threads"] for p in P_]),
                n_steps=unique([p["n_steps"] for p in P_]),
                files=[dict(seed=p["seed"], npz=p["npz"], sha256=p["npz_sha256"]) for p in sorted(P_, key=lambda z: z["seed"])])
        else:
            pv[C.ARM_ID[a]] = dict(
                git=unique([p["git"] for p in P_]), knobs=unique([{k: v for k, v in p["knobs"].items()
                                                                  if k not in ("config_hash", "param_hash")} for p in P_]),
                config_hash=unique([p["knobs"].get("config_hash") for p in P_]),
                param_hash=unique([p["knobs"].get("param_hash") for p in P_]), device=unique([p["device"] for p in P_]),
                dtype=unique([p["dtype"] for p in P_]),
                files=[dict(run_id=p["run_id"], npz=p["npz"], sha256=p["npz_sha256"], seeds=p["seeds"]) for p in P_])
    return pv


FROZEN = os.path.join(ROOT, "results", "paper_campaign", "calibration", "frozen.json")
FROZEN_BENCH = dict(gateway="gateway", b2="b2", b2_leftwell="b2", lta="lta", lta_r2="lta", alanine_phi="alanine_phi",
                    alanine_psi="alanine_psi", alanine_2d="alanine_2d")


def frozen_selection(block, arms, cfg):
    """Per arm: the frozen.json entry (rung, knobs) and the effective engine knobs = base config + frozen knobs.  The
    2-D alanine records do not carry kde_bandwidth / laplacian_scale in their meta, so this is the source for them
    (make_alanine.py writes exactly these overrides into configs/paper_campaign/alanine_prod_2d.yaml)."""
    F = C.jload(FROZEN)["benchmarks"][FROZEN_BENCH[block]]["arms"]
    base = dict(cfg.get("base") or cfg.get("engine_cfg") or {})
    out = dict(source=os.path.relpath(FROZEN, ROOT), sha256=C.sha256_file(FROZEN), arms={})
    for a in arms:
        aid = C.ARM_ID[a]
        if a == "abf":
            out["arms"][aid] = dict(frozen_json=None, effective_knobs=dict(base, method="abf"))
        elif a == "abf_w10":
            out["arms"][aid] = dict(frozen_json=None, effective_knobs=dict(base, **cfg.get("strong_abf", {}), method="abf"))
        else:
            e = F[a]
            out["arms"][aid] = dict(frozen_json=e, effective_knobs=dict(base, **e["knobs"], method=a))
    return out


def nrange(M, view):
    """'10' or '10-13': the range of seeds per arm in one Experiment II view."""
    n = [a["n"] for a in M["views"][view]["arms"].values()]
    return f"{min(n)}" if min(n) == max(n) else f"{min(n)}-{max(n)}"


def window_mean(t, x, lo, hi):
    """Trapezoid mean of x (T, S) over the saves with lo <= t <= hi, divided by (last - first save in that set)."""
    m = (t >= lo - 1e-9) & (t <= hi + 1e-9)
    tt, z = t[m], x[m]
    return (np.diff(tt)[:, None] * (z[:-1] + z[1:]) / 2.0).sum(0) / (tt[-1] - tt[0])


def exi_sensitivity(block, ex, arms):
    """Panel (c) estimator sensitivity (exploratory): per window and read-out, ABF's median window-mean e_xi and, per
    selection arm, the median over seeds of the PAIRED change 100 (e_arm / e_ABF - 1) and the number of seeds below ABF."""
    t0, T = ex["window"]["t0"], ex["window"]["T"]
    wins = [(t0, CHECK_FRAC[1] * T), (CHECK_FRAC[1] * T, CHECK_FRAC[2] * T), (CHECK_FRAC[2] * T, T), (t0, T)]
    out = dict(windows=[list(w) for w in wins], rule="[t0, T/4], [T/4, T/2], [T/2, T], [t0, T] (CHECK_FRAC)", rows=[])
    for m in EXI_ALL:
        t, xa, sa = per_seed(block, m, "abf")
        for lo, hi in wins:
            a = window_mean(t, xa, lo, hi)
            row = dict(metric=m, window=[lo, hi], abf_median=float(np.median(a)), arms={})
            for arm in arms:
                if arm == "abf":
                    continue
                t2, x, s2 = per_seed(block, m, arm)
                if s2 != sa or not np.array_equal(t2, t):
                    raise SystemExit(f"{block} {m} {arm}: seeds or saves not paired with ABF")
                v = window_mean(t, x, lo, hi)
                row["arms"][C.ARM_ID[arm]] = dict(median=float(np.median(v)),
                                                  median_paired_change_pct=float(np.median(100.0 * (v / a - 1.0))),
                                                  below_abf=int(np.sum(v < a)), n=int(a.size))
            out["rows"].append(row)
    return out


def write_meta(block, ex, arms, files, rep, sched, figs, lv, ck, supp=False, sens=None):
    import cells
    import marginal as MG
    B = cells.benchmarks()
    e = engine(block)
    K, w, L, dom, uexi = C.GEOM[e]
    if kind(block) == "cpu":
        bb = B[e]
        cfg = dict(N=ex["N"], engine=bb.get("engine"), engine_cfg=bb.get("engine_cfg"),
                   horizon=bb.get("T", ex["t"][-1]), n_steps=bb.get("n_steps"), save=bb.get("save"),
                   primary_window=ex["window"], domain=bb.get("domain"), reference=bb.get("reference"),
                   source_config=bb.get("source"), benchmarks_json="configs/paper_campaign/benchmarks.json")
        if block == "b2_leftwell":
            # make_jobs.py: the sensitivity block overrides the engine's init (benchmarks.json sensitivity_init)
            cfg["engine_cfg"] = dict(cfg["engine_cfg"], init="left_well")
            cfg["block_override"] = ("init = 'left_well' (scripts/paper_campaign/make_jobs.py, benchmarks.json "
                                     "b2.sensitivity_init); every other knob as B2")
        if block == "lta_r2":
            cfg["fr_controller"] = cells.R2_SPEC
            cfg["block_override"] = ("selection stopped per seed by the accepted reference-free R2 occupancy "
                                     "controller (cells.R2_SPEC, configs/adaptive_fr/jobs_R2C3.json); ABF is the "
                                     "primary-block ABF (same seeds, no selection to stop)")
    else:
        bb = B["alanine"]
        cfg = dict(N=ex["N"], engine=bb["engines"]["phipsi" if e == "2d" else e],
                   base=bb["base_2d" if e == "2d" else "base_1d"], init=bb["init"],
                   horizon_ps=100.0, primary_window=ex["window"], reference=bb.get("reference"),
                   benchmarks_json="configs/paper_campaign/benchmarks.json")
        if supp:
            cfg["strong_abf"] = bb["strong_abf"]
    t = np.asarray(ex["t"])
    fsel = frozen_selection(block, arms, cfg)
    meta = dict(
        benchmark=C.BID.get(block, block), block=block, title=TITLE[block],
        status=(SUPP_LABEL + "; final (Experiment I production, all seeds)") if supp else
        "final (Experiment I production, all seeds)",
        arms={C.ARM_ID[a]: dict(campaign_key=a, label=P.LABEL[a], colour=P.PALETTE[a],
                                linestyle="dashed (4, 2)" if a == "abf_w10" else "solid",
                                n_seeds=len(ex["arms"][a]["seeds"])) for a in arms},
        seeds={C.ARM_ID[a]: ex["arms"][a]["seeds"] for a in arms},
        config=cfg, schedule=sched,
        frozen_knobs_per_arm={k: v["knobs"] for k, v in provenance(ex, arms).items()},
        frozen_selection=fsel,
        provenance=dict(runs=provenance(ex, arms), reference=ex["reference"],
                        exporter=ex["generator"], build=dict(script="scripts/paper_campaign/convergence.py build",
                                                             commit=C.git_commit(),
                                                             utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                        table1=os.path.relpath(TABLE1, ROOT), table1_sha256=C.sha256_file(TABLE1)),
        definitions=definitions(block), units=dict(t=ex["units"]["t"], eF=ex["units"]["eF"], eFp=ex["units"]["eFp"],
                                                   exi=uexi),
        marginal=dict(type="binned Gaussian KDE of the instantaneous replica histogram (counts of the N current walkers "
                           "at the save, not interval-averaged), exact heat kernel of the domain at the cell centres",
                      estimator="scripts/paper_campaign/marginal.py (l2_uniform, iid_level)",
                      kernel=MG.GEOM[e][3], bandwidth_rule=("h = sigma0 = benchmarks.json selection_anchor.sigma0 of "
                                                            f"'{MG.ANCHOR[e]}' (the calibration anchor, fixed at the "
                                                            "freeze), the same for every arm"),
                      bandwidth=MG.sigma0(e), sensitivity_bandwidths={m: MG.bandwidths(e)[m] for m in ("exi_kde_lo", "exi_kde_hi")},
                      raw_histogram_metric="exi_hist", sensitivity=sens,
                      selection_bandwidths_of_the_arms={
                          C.ARM_ID[a]: fsel["arms"][C.ARM_ID[a]]["frozen_json"]["sigma"]
                          for a in arms if a in ("fr", "linear", "laplacian")},
                      selection_note="SMC-FR selects on coarse histogram cells (smc_bins), ABF does not select",
                      cells=K, cell_width=w, domain=dom, domain_measure=L, u=1.0 / L, N=ex["N"],
                      source=("hist_inst (engine, int64 / float64 counts summing to N; checked)" if kind(block) == "cpu"
                              else "marg_hist (engine: counts / N stored as float32; reconstructed counts rint(p N) are "
                                   f"integers to {ex['checks'].get('marg_hist_count_max_dev', 0):.1e} and sum to N)")),
        floors=ex["floors"], checks=ex["checks"],
        time_grid=dict(n=int(t.size), first=float(t[0]), last=float(t[-1]), window=ex["window"],
                       note="every row is a checkpoint the engine saved (no interpolation, smoothing or thinning); "
                            "the three panels and all arms share this grid"),
        files=files, figures=figs, reproduced_statistics=rep, crossing_levels=lv, checkpoints=ck)
    C.jdump(meta, os.path.join(C.D_META_SUPP, f"{block}_{C.W10}.json") if supp else os.path.join(C.D_META, f"{block}.json"))
    return meta


SUPP_LABEL = ('SUPPLEMENTARY: strong-ABF configuration ABF-w10 (secondary, descriptive; an ABF hyperparameter, not a method; every selection method uses the 5 ps ramp, so a comparison with ABF-w10 changes two things at once)')


def reproduce_w10(block, ex, t1):
    """ABF-w10's own quartiles (as reproduce) plus the preregistered secondary comparisons of table1.json (blocks
    <block>_vs_w10: ABF-w10 vs ABF and each selection method vs ABF-w10), recomputed from the per-seed CSVs."""
    import stats as S
    out = reproduce(block, ex, [C.W10], t1)
    out.pop("family1", None)
    t0, T = ex["window"]["t0"], ex["window"]["T"]
    I = {}
    for a in C.ORDER:
        if a in ex["arms"]:
            t, x, seeds = per_seed(block, "eF", a)
            I[a] = dict(zip(seeds, integrated(t, x, t0, T)))
    out["secondary"] = []
    for r in t1.get("secondary", []):
        if r.get("block") != f"{block}_vs_w10" or r.get("metric", "I_F") != "I_F":
            continue
        seeds = sorted(I[r["ref"]])
        G = S.paired_G(np.array([I[r["method"]][s] for s in seeds]), np.array([I[r["ref"]][s] for s in seeds]))
        out["secondary"].append(dict(method=C.ARM_ID[r["method"]], ref=C.ARM_ID[r["ref"]], table1_block=r["block"],
                                     median_G_from_csv=float(np.median(G)), wins_from_csv=int(np.sum(G < 0)),
                                     table1_median_G=r["median_G"], table1_ci=r["ci"], wins=r["wins"], n=r["n"],
                                     abs_dev=abs(float(np.median(G)) - r["median_G"])))
    return out


def build_w10(block, ex, arms, files, t1, lv, lv_rule, ck):
    """SUPPLEMENTARY: the strong-ABF configuration ABF-w10 of one alanine block.  Its quartile CSVs
    (data_supplementary/<block>_<metric>_abf_w10.csv, same 4-column format), a figure with the five methods plus
    ABF-w10 (figures/supplementary/<block>_with_abf_w10) and its own meta (meta/supplementary/<block>_abf_w10.json)."""
    w = [C.W10]
    sfiles = {}
    for m in C.PANEL + tuple(C.SUPP_METRICS.get(block, ())):
        sfiles[m] = os.path.relpath(quartile_csv(block, m, w, os.path.join(C.D_SUPP, f"{block}_{m}_{C.W10}.csv")), ROOT)
    allarms = [a for a in C.ORDER if a in arms or a == C.W10]
    sched = schedule(block, ex, w10=True)
    nseed = len(ex["arms"][C.W10]["seeds"])
    ttl = (f"SUPPLEMENTARY — strong-ABF configuration ABF-w10 (grey dashed: ABF with a 10 ps ramp; secondary, "
           f"descriptive; every method uses the 5 ps ramp)\n{TITLE[block]}: {nseed} paired seeds, median and IQR "
           f"across seeds; {panel_c_text(block, ex)}")
    figs = figure(block, ex, allarms, [[os.path.join(ROOT, files[m]), os.path.join(ROOT, sfiles[m])] for m in C.PANEL],
                  os.path.join(C.D_FIG, "supplementary"), f"{block}_with_{C.W10}", ttl, w10=True)
    rep = reproduce_w10(block, ex, t1)
    tt = np.asarray(ex["t"])
    cps = {}
    for m in C.PANEL:
        _t, q = csv_quartiles(os.path.join(ROOT, sfiles[m]))
        a = q[C.W10]
        cps[m] = {C.W10: [dict(t=float(tt[i]), median=float(a["median"][i]), q25=float(a["q25"][i]),
                               q75=float(a["q75"][i])) for i in ck]}
    cross = {}
    if lv:
        _t, q = csv_quartiles(os.path.join(ROOT, sfiles["eF"]))
        cross[C.W10] = {}
        for k, v in lv:
            f1, f2 = crossing(_t, q[C.W10]["median"], v)
            cross[C.W10][k] = dict(level=v, first_t=f1, persistent_t=f2)
    return write_meta(block, ex, [C.W10], sfiles, rep, sched, figs, dict(levels=lv, rule=lv_rule, crossings=cross),
                      dict(indices=ck, values=cps), supp=True)


# ------------------------------------------------------------------------------------------------------- summary
def nearest_idx(t, x):
    return int(np.argmin(np.abs(t - x)))


def checkpoints(block, ex):
    t = np.asarray(ex["t"])
    t0, T = ex["window"]["t0"], ex["window"]["T"]
    want = [t0] + [f * T for f in CHECK_FRAC]
    idx = []
    for x in want:
        i = nearest_idx(t, x)
        if i not in idx:
            idx.append(i)
    return idx


def fmt_q(m, lo, hi):
    return f"{m:.3g} [{lo:.3g}, {hi:.3g}]"


def ft(x):
    return "never" if not math.isfinite(x) else f"{x:g}"


def build():
    t_start = time.time()
    t1 = C.jload(TABLE1)
    summary, w10s = {}, {}
    for block in C.MAIN + C.SUPP_BLOCKS:
        if not os.path.exists(os.path.join(C.D_EXPORT, f"{block}.json")):
            print(f"build: {block} not exported, skipped")
            continue
        ex, arms = load_block(block)
        files = {}
        extra = None
        arms_q = list(arms)
        if block == "lta_r2" and os.path.exists(os.path.join(C.D_EXPORT, "lta.json")):
            exl, _ = load_block("lta")
            arms_q = ["abf"] + arms
            extra = {}
        sup = block in C.SUPP_BLOCKS
        for m in C.PANEL:
            if extra is not None:
                extra["abf"] = per_seed("lta", m, "abf")
            d = C.D_SUPP if sup else C.D_DATA
            files[m] = os.path.relpath(quartile_csv(block, m, arms_q, os.path.join(d, f"{block}_{m}.csv"), extra), ROOT)
        for m in C.SUPP_METRICS.get(block, ()):
            if sup:
                continue
            files[m] = os.path.relpath(quartile_csv(block, m, arms, os.path.join(C.D_SUPP, f"{block}_{m}.csv")), ROOT)
        sched = schedule(block, ex)
        if block == "lta_r2":
            ex = dict(ex)
            ex["arms"] = dict(ex["arms"])
            ex["arms"]["abf"] = exl["arms"]["abf"]
            arms = arms_q
        figs = []
        nseed = sorted({len(ex["arms"][a]["seeds"]) for a in arms})
        ttl = (f"{TITLE[block]}: {'/'.join(map(str, nseed))} paired seeds, median and IQR across seeds; "
               f"{panel_c_text(block, ex)}")
        out_dir = os.path.join(C.D_FIG, "supplementary") if sup else C.D_FIG
        figs += figure(block, ex, arms, [os.path.join(ROOT, files[m]) for m in C.PANEL], out_dir, block, ttl)
        rep = reproduce(block, ex, arms, t1, {"abf": "lta"} if block == "lta_r2" else None)
        lv, lv_rule = (levels(block, t1) if block in C.MAIN else ([], ""))
        ck = checkpoints(block, ex)
        cps = {}
        tt = np.asarray(ex["t"])
        for m in C.PANEL:
            _t, q = csv_quartiles(os.path.join(ROOT, files[m]))
            cps[m] = {C.ARM_ID[a]: [dict(t=float(tt[i]), median=float(q[C.ARM_ID[a]]["median"][i]),
                                         q25=float(q[C.ARM_ID[a]]["q25"][i]), q75=float(q[C.ARM_ID[a]]["q75"][i]))
                                    for i in ck] for a in arms}
        cross = {}
        if lv:
            _t, q = csv_quartiles(os.path.join(ROOT, files["eF"]))
            for a in arms:
                cross[C.ARM_ID[a]] = {}
                for k, v in lv:
                    f1, f2 = crossing(_t, q[C.ARM_ID[a]]["median"], v)
                    cross[C.ARM_ID[a]][k] = dict(level=v, first_t=f1, persistent_t=f2)
        sens = exi_sensitivity(block, ex, arms) if block in C.MAIN else None
        meta = write_meta(block, ex, arms, files, rep, sched, figs, dict(levels=lv, rule=lv_rule, crossings=cross),
                          dict(indices=ck, values=cps), sens=sens)
        summary[block] = meta
        print(f"build {block}: {len(arms)} arms, figures {figs[0]}", flush=True)
        if block in C.MAIN and C.W10 in ex["arms"]:
            w10s[block] = build_w10(block, ex, arms, files, t1, lv, lv_rule, ck)
            print(f"build {block}: supplementary ABF-w10, figures {w10s[block]['figures'][0]}", flush=True)
    supp_figures(summary)
    wc, wcs = wallclock_figures()
    write_summary(summary, wc, t1, w10s, wcs)
    print(f"CONVERGENCE_BUILD_DONE {time.time() - t_start:.1f} s")


def exi_estimator_figure(summary, out):
    """SUPPLEMENTARY: panel (c) under four read-outs of the same walkers (rows: the six main benchmarks; columns: raw
    histogram, KDE at 2/3, 1 and 4/3 sigma0), each with its own iid-uniform level."""
    import marginal as MG
    have = [b for b in C.MAIN if b in summary]
    if not have:
        return []
    fig, axes = plt.subplots(len(have), len(EXI_ALL), figsize=(2.2 * len(EXI_ALL), 1.9 * len(have)), squeeze=False)
    for i, b in enumerate(have):
        ex, arms = load_block(b)
        sched = schedule(b, ex)
        e = engine(b)
        hs = dict(MG.bandwidths(e), exi_hist=0.0)
        for j, m in enumerate(EXI_ALL):
            ax = axes[i, j]
            src = os.path.join(C.D_DATA if m == "exi" else C.D_SUPP, f"{b}_{m}.csv")
            draw_panel(ax, b, ex, m, arms, src, sched, show_markers=False)
            ax.set_ylabel(f"{C.BID[b]}  e$_\\xi$" if j == 0 else "")
            if i < len(have) - 1:
                ax.set_xlabel("")
            if i == 0:
                ax.set_title(EXI_NAME[m], fontsize=7.5, loc="left")
            ax.text(0.98, 0.97, ("h → 0" if m == "exi_hist" else f"h = {hs[m]:.3g}"), transform=ax.transAxes,
                    ha="right", va="top", fontsize=6)
    fig.suptitle("SUPPLEMENTARY: the RC-marginal error e$_\\xi$ = ‖p̂$_t$ − u‖$_{L^2}$ of the same walkers under four "
                 "estimators (rows B1–B6; panel (c) of the main figures is the σ$_0$ column).\nDotted: the estimator's "
                 "exact RMS for N independent uniform walkers. 32 paired seeds, median and IQR.", fontsize=8, x=0.01,
                 ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.975), h_pad=0.6, w_pad=0.6)
    ex, arms = load_block(have[0])
    legend(fig, arms, have[0], ex, dict(markers=[]), y=0.0)
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(out, f"exi_estimators.{ext}")
        fig.savefig(p, bbox_inches="tight", pad_inches=0.03, **({"metadata": {"CreationDate": None}} if ext == "pdf" else {}))
        paths.append(os.path.relpath(p, ROOT))
    plt.close(fig)
    return paths


def supp_figures(summary):
    """Floor-removed gateway e_F', the alanine uniform-weight e_F and the panel-(c) estimator comparison (clearly
    labelled supplementary figures)."""
    out = os.path.join(C.D_FIG, "supplementary")
    os.makedirs(out, exist_ok=True)
    exi_estimator_figure(summary, out)
    if "gateway" in summary:
        ex, arms = load_block("gateway")
        p1 = os.path.join(C.D_DATA, "gateway_eFp.csv")
        p2 = os.path.join(C.D_SUPP, "gateway_eFp_stat.csv")
        figs = figure("gateway", ex, arms, [p1, p2], out, "gateway_eFp_floor_removed",
                      "B1 entropic gateway, SUPPLEMENTARY: e$_{F'}$ with its within-bin floor (left, as in the\n"
                      "main figure) and with the floor removed (right: (e$_{F'}^{stat}$)$^2$ = e$_{F'}^2$ − 0.0323$^2$ per seed)",
                      metrics=("eFp", "eFp_stat"), ptitles=["(b) e$_{F'}$ (as in the main figure)",
                                                             "(b′) floor removed: e$_{F'}^{stat}$"])
        summary["gateway"]["figures_supplementary"] = figs
    have = [b for b in ("alanine_phi", "alanine_psi", "alanine_2d") if b in summary]
    if have:
        fig, axes = plt.subplots(1, len(have), figsize=(2.55 * len(have), 2.35))
        axes = np.atleast_1d(axes)
        for ax, b in zip(axes, have):
            ex, arms = load_block(b)
            draw_panel(ax, b, ex, "eF_u", arms, os.path.join(C.D_SUPP, f"{b}_eF_u.csv"), schedule(b, ex), floors=False)
            ax.set_title(f"{C.BID[b]}: " + {"alanine_phi": "ξ = φ", "alanine_psi": "ξ = ψ",
                                             "alanine_2d": "ξ = (φ, ψ)"}[b], loc="left")
        fig.suptitle("Alanine, SUPPLEMENTARY: uniform-weight e$_F^{\\,u}$ (the preregistered panel (a) uses the "
                     "equilibrium weight); 32 seeds, median and IQR", fontsize=8, x=0.01, ha="left", y=1.04)
        fig.tight_layout(w_pad=1.2)
        ex, arms = load_block(have[0])
        legend(fig, arms, have[0], ex, schedule(have[0], ex), floors=False)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(out, f"alanine_eF_uniform_weight.{ext}"), bbox_inches="tight", pad_inches=0.03,
                        **({"metadata": {"CreationDate": None}} if ext == "pdf" else {}))
        plt.close(fig)


# ------------------------------------------------------------------------------------------ Experiment II figures
WC_TITLE = {"gateway": "B1 entropic gateway", "lta": "B3 ethane / LTA 150 K", "alanine_phi": "B4 alanine dipeptide, ξ = φ"}
WC_UNIT = {"gateway": "reduced energy", "lta": "kJ/mol", "alanine_phi": "kJ/mol"}


def wc_hw(M):
    """Hardware per view, from the records (CPU model + pinned cores, or GPU + host cores)."""
    parts = []
    for view, name in (("fixed", "fixed view"), ("chosen", "best allocation")):
        h = sorted({x for a in M["views"][view]["arms"].values() for x in a["hardware"]})
        h = [x.replace(" 64-Core Processor", "") for x in h]
        if h:
            parts.append(f"{name}: {' / '.join(h)}")
    if all(p.split(": ", 1)[1] == parts[0].split(": ", 1)[1] for p in parts):
        return "hardware: " + parts[0].split(": ", 1)[1]
    return "hardware: " + "; ".join(parts)


def wc_entries(system, view, M, MS=None):
    """[(arm_id, view-meta of the arm, e_F-vs-wall CSV, e_F-vs-force CSV)] in campaign order: the five methods from the
    main files, plus ABF-w10 from the supplementary files when MS (its supplementary meta) is given."""
    out = []
    for src in (M, MS):
        if not src or view not in src.get("views", {}):
            continue
        sup = src is MS
        for aid, a in src["views"][view]["arms"].items():
            wall = (os.path.join(C.D_WC_DATA_SUPP, f"{system}_{view}_eF_vs_wall_{aid}.csv") if sup
                    else os.path.join(C.D_WC_DATA, f"{system}_{view}_eF_vs_wall.csv"))
            force = os.path.join(C.D_WC_DATA_SUPP if sup else C.D_WC_DATA, f"{system}_{view}_eF_vs_force_{aid}.csv")
            out.append((aid, a, wall, force))
    rank = {C.ARM_ID[m]: i for i, m in enumerate(C.ORDER)}
    return sorted(out, key=lambda e: rank[e[0]])


def wallclock_figures():
    """Main figures (five methods) and, where the strong-ABF configuration ran, a supplementary figure with it."""
    out, outs = {}, {}
    for system in C.WC_SYSTEMS:
        mp = os.path.join(C.D_WC_META, f"{system}.json")
        if not os.path.exists(mp):
            continue
        M = C.jload(mp)
        sp = os.path.join(C.D_WC_META_SUPP, f"{system}_{C.W10}.json")
        MS = C.jload(sp) if os.path.exists(sp) else None
        wc_figure(system, M, None, os.path.join(C.D_WC, "figures"), system)
        if MS:
            wc_figure(system, M, MS, os.path.join(C.D_WC, "figures", "supplementary"), f"{system}_with_{C.W10}")
            outs[system] = MS
        out[system] = M
        print(f"build wallclock {system}: complete {M['complete']}" + (", supplementary ABF-w10 figure" if MS else ""),
              flush=True)
    return out, outs


def wc_figure(system, M, MS, out_dir, fname):
    """One Experiment II figure: (a) fixed view, (b) best allocation, (c) both views against force evaluations."""
    info = M["info"]
    hw = wc_hw(M)
    prov = "" if M["complete"] else ("; PROVISIONAL: " + ", ".join(
        f"{v} {nrange(M, v)}/{len(info['seeds'])} seeds" for v in ("fixed", "chosen") if M["views"][v]["arms"]))
    fig, axes = plt.subplots(1, 3, figsize=(7.65, 2.45))
    lab = {}
    chosenN = {aid: a["N"] for aid, a, _w, _f in wc_entries(system, "chosen", M, MS)}
    for k, view in enumerate(("fixed", "chosen")):
        ax = axes[k]
        E_ = wc_entries(system, view, M, MS)
        w, q = csv_quartiles(unique([e[2] for e in E_]))
        for aid, a, _w, _f in E_:
            m = a["method"]
            ax.fill_between(w, q[aid]["q25"], q[aid]["q75"], color=P.PALETTE[m], alpha=0.13, lw=0)
            if view == "fixed":
                live = w <= a["w_end_min"]
                st = dict(P._style(m))
                st["ls"] = ":"
                ax.plot(w, q[aid]["median"], **st)
                ax.plot(w[live], q[aid]["median"][live], **P._style(m))
            else:
                ax.plot(w, q[aid]["median"], **P._style(m))
            lab[m] = a["N"]
        ax.set_yscale("log")
        if M["scale"] == "log":
            ax.set_xscale("log")
        ax.set_xlim(w[0] if M["scale"] == "log" else 0.0, w[-1])
        # threshold labels where the curves are not: left on the log-wall axes (CPU, curves start high),
        # right on the linear-wall axes (alanine, curves end low)
        lx, ha = (0.02, "left") if M["scale"] == "log" else (0.98, "right")
        for name, eps in info["thresholds"].items():
            ax.axhline(eps, color=P.INK2, lw=0.6, ls=(0, (1, 2)))
            ax.text(lx, eps * 1.04, f"{name} {eps:g}", transform=ax.get_yaxis_transform(), ha=ha,
                    va="bottom", fontsize=5.6, color=P.INK2)
        ws = info.get("w_star", {}).get("W_star_s")
        if view == "fixed" and ws not in (None, "inf") and isinstance(ws, (int, float)) and math.isfinite(ws):
            ax.axvline(ws, color="#888888", lw=0.7, ls="--")
            ax.text(ws, 0.98, f" W* = {ws:g} s", transform=ax.get_xaxis_transform(), fontsize=5.8, color=P.INK2,
                    va="top")
        if view == "chosen":
            ax.axvline(info["W_cap_s"], color="#888888", lw=0.7, ls="--")
        P._logy(ax)
        if M["scale"] == "log":
            P._logy(ax, "x")
        ax.set_xlabel("timed wall clock w (s)")
        ax.set_ylabel(f"e$_F$ ({WC_UNIT[system]})")
        Ns = sorted({n for _aid, a, _w, _f in E_ for n in a["N"]})
        ax.set_title(("(a) fixed replica count N = " + "/".join(map(str, Ns))) if view == "fixed"
                     else "(b) best allocation (pilot N per method)", loc="left")
    ax = axes[2]
    for view, ls in (("fixed", "-"), ("chosen", "--")):
        for aid, a, _w, p in wc_entries(system, view, M, MS):
            m = a["method"]
            f, q = csv_quartiles(p)
            pos = f > 0  # the alanine t = 0 save (0 force evaluations) stays in the CSV; a log axis cannot show it
            f, q = f[pos], {aid: {k: v[pos] for k, v in q[aid].items()}}
            st = dict(P._style(m))
            st["ls"] = ls if m != "abf_w10" else (0, (4, 2))
            st["lw"] = 1.0 if view == "chosen" else st["lw"]
            ax.plot(f, q[aid]["median"], **st)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for name, eps in info["thresholds"].items():
        ax.axhline(eps, color=P.INK2, lw=0.6, ls=(0, (1, 2)))
    P._logy(ax)
    P._logy(ax, "x")
    ax.set_xlabel("force evaluations (walker-steps)")
    ax.set_ylabel(f"e$_F$ ({WC_UNIT[system]})")
    ax.set_title("(c) both views vs force evaluations", loc="left")
    sup = ("SUPPLEMENTARY — strong-ABF configuration ABF-w10 (grey dashed: ABF with a 10 ps ramp; secondary, "
           "descriptive; every method uses the 5 ps ramp)\n") if MS else ""
    fig.suptitle(f"{sup}{WC_TITLE[system]}, Experiment II: e$_F$ against timed wall clock and work; median across seeds "
                 f"(IQR band in (a), (b))\n{hw}{prov}", fontsize=7.5, x=0.01, ha="left", y=1.13 if MS else 1.08)
    fig.tight_layout(w_pad=1.0)
    hs = [Line2D([], [], **P._style(m), label=f"{P.LABEL[m]} (best N {'/'.join(map(str, chosenN[C.ARM_ID[m]]))})"
                 if C.ARM_ID[m] in chosenN else P.LABEL[m])
          for m in C.ORDER if m in lab]
    hs += [Line2D([], [], color="#555555", ls="-", label="(c) fixed view"),
           Line2D([], [], color="#555555", ls="--", lw=1.0, label="(c) best-allocation view (to W$_{cap}$)"),
           Line2D([], [], color="#555555", ls=":", label="(a) final e$_F$ held after the run ends"),
           Line2D([], [], color=P.INK2, ls=(0, (1, 2)), lw=0.6, label="Experiment II thresholds")]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False, fontsize=6.3)
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{fname}.{ext}"), bbox_inches="tight", pad_inches=0.03,
                    **({"metadata": {"CreationDate": None}} if ext == "pdf" else {}))
    plt.close(fig)


def wc_crossings(M, supp=False):
    """Per view and arm: the wall at which the median curve first stays <= each threshold (supp: M is the
    supplementary ABF-w10 meta, read from wallclock/data_supplementary)."""
    res = {}
    for view in M["views"]:
        for aid, a in M["views"][view]["arms"].items():
            p = (os.path.join(C.D_WC_DATA_SUPP, f"{M['system']}_{view}_eF_vs_wall_{aid}.csv") if supp
                 else os.path.join(C.D_WC_DATA, f"{M['system']}_{view}_eF_vs_wall.csv"))
            if not os.path.exists(p):
                continue
            w, q = csv_quartiles(p)
            res.setdefault(view, {})[aid] = {k: crossing(w, q[aid]["median"], v)[1]
                                             for k, v in M["info"]["thresholds"].items()}
    return res


def write_summary(summary, wc, t1, w10s=None, wcs=None):
    import convergence_notes as N
    L = ["# Convergence summary (paper campaign, Experiment I and II)", "",
         "Generated by `scripts/paper_campaign/convergence.py build` from the CSVs of this package; the prose "
         "paragraphs come from `scripts/paper_campaign/convergence_notes.py` (written after reading the tables).", "",
         "**Confirmatory** numbers are only the Table 1 statistics (Ī$_F$ and e$_F$(T), per-seed paired, Holm-"
         "corrected; `results/paper_campaign/analysis/prod/table1.md`). **Everything else here is exploratory**: "
         "checkpoint medians, crossing times of the median curves, e$_{F'}$, e$_\\xi$ and all Experiment II curves.", "",
         "Crossing times are read off the MEDIAN curve: `first` = first save with median ≤ level, `stays` = first "
         "save after which the median never exceeds the level again. They are not the per-seed persistent W$_\\varepsilon$ "
         "of Experiment II (PREREGISTRATION §6.2), whose median over seeds is a different statistic.", ""]
    for block in C.MAIN:
        if block not in summary:
            continue
        M = summary[block]
        arms = list(M["arms"])
        L += [f"## {M['benchmark']} {TITLE[block].split(' ', 1)[1]}", ""]
        L += [f"Figure `figures/{block}.png`; data `data/{block}_{{eF,eFp,exi}}.csv`; {len(M['seeds']['abf'])} "
              f"seeds per arm; {M['time_grid']['n']} saves from t = {M['time_grid']['first']:g} to {M['time_grid']['last']:g} "
              f"({M['units']['t']}); primary window [{M['time_grid']['window']['t0']:g}, {M['time_grid']['window']['T']:g}].", ""]
        L += ["**Confirmatory (Table 1).**", "", "| arm | Ī$_F$ median [IQR] | e$_F$(T) median [IQR] | G vs ABF (median [95 % CI], wins) |",
              "|---|---|---|---|"]
        fam = {r["method"]: r for r in M["reproduced_statistics"]["family1"]}
        for aid in arms:
            r = M["reproduced_statistics"]["arms"][aid]
            iq, eq = r["table1_I_F_quartiles"], r["table1_e_F_T_quartiles"]
            g = fam.get(aid)
            gs = (f"{g['table1_median_G']:+.3f} [{g['table1_ci'][0]:+.3f}, {g['table1_ci'][1]:+.3f}], {g['wins']}/{g['n']}"
                  + (f" ({g['verdict']})" if g.get("verdict") else " (secondary, descriptive)")) if g else "–"
            L.append(f"| {M['arms'][aid]['label']} | {fmt_q(iq[1], iq[0], iq[2])} | {fmt_q(eq[1], eq[0], eq[2])} | {gs} |")
        L.append("")
        names = dict(eF=f"e$_F$ ({M['units']['eF']})", eFp=f"e$_{{F'}}$ ({M['units']['eFp']})",
                     exi=f"e$_\\xi$ ({M['units']['exi']})")
        ckv = M["checkpoints"]["values"]
        ts = [v["t"] for v in ckv["eF"][arms[0]]]
        L += ["**Checkpoints (exploratory): median [q25, q75] across seeds at saved times.**", ""]
        for m in C.PANEL:
            L += [f"{names[m]}", "", "| arm | " + " | ".join(f"t = {x:g}" for x in ts) + " |",
                  "|---|" + "---|" * len(ts)]
            for aid in arms:
                L.append(f"| {M['arms'][aid]['label']} | " + " | ".join(fmt_q(v["median"], v["q25"], v["q75"])
                                                                     for v in ckv[m][aid]) + " |")
            L.append("")
        lv = M["crossing_levels"]
        if lv["levels"]:
            L += [f"**Crossing times of the median e$_F$ (exploratory).** Levels: {lv['rule']}: "
                  + ", ".join(f"{k} {v:.4g}" for k, v in lv["levels"]) + ".", "",
                  "| arm | " + " | ".join(f"{k} ({v:.3g}): first / stays" for k, v in lv["levels"]) + " |",
                  "|---|" + "---|" * len(lv["levels"])]
            for aid in arms:
                c = lv["crossings"][aid]
                L.append(f"| {M['arms'][aid]['label']} | " + " | ".join(f"{ft(c[k]['first_t'])} / {ft(c[k]['persistent_t'])}"
                                                                     for k, _ in lv["levels"]) + " |")
            L.append("")
        se = M["marginal"].get("sensitivity")
        if se:
            L += [f"**Panel (c) estimator sensitivity (exploratory).** Median over seeds of the paired change of the "
                  f"window-mean e$_\\xi$ against ABF (seeds below ABF / n); windows {se['rule']}. Read-outs: raw histogram, "
                  f"KDE at (2/3)σ$_0$, σ$_0$ = {M['marginal']['bandwidth']:g} (panel c) and (4/3)σ$_0$; iid-uniform levels "
                  + ", ".join(f"{EXI_NAME[m]} {M['floors'][m][0]['value']:.3g}" for m in EXI_ALL) + ".", "",
                  "| read-out | window | ABF median | " + " | ".join(M["arms"][a]["label"] for a in arms if a != "abf") + " |",
                  "|---|---|---|" + "---|" * (len(arms) - 1)]
            for r in se["rows"]:
                L.append(f"| {EXI_NAME[r['metric']]} | [{r['window'][0]:g}, {r['window'][1]:g}] | {r['abf_median']:.3g} | "
                         + " | ".join(f"{r['arms'][a]['median_paired_change_pct']:+.1f} % ({r['arms'][a]['below_abf']}/"
                                      f"{r['arms'][a]['n']})" for a in arms if a != "abf") + " |")
            L.append("")
        L += ["**What the curves show.** " + N.NOTES.get(block, "(notes pending)"), ""]
    L += ["## Experiment II: e$_F$ against wall clock (exploratory curves)", "",
          "Figures `wallclock/figures/<system>.png`; data `wallclock/data/`. Wall-clock times of the median curve "
          "(first wall after which the median stays ≤ the threshold) on the Figure 5 grid; the preregistered "
          "statistics (per-seed W$_\\varepsilon$, speed-ups) are in Table 4.", ""]
    for system, M in wc.items():
        cr = wc_crossings(M)
        hw = wc_hw(M)
        L += [f"### {WC_TITLE[system]} ({hw}){'' if M['complete'] else ' — PROVISIONAL (confirmation still running)'}", ""]
        th = M["info"]["thresholds"]
        L += ["| view | arm | N | " + " | ".join(f"{k} {v:g}" for k, v in th.items()) + " |", "|---|---|---|" + "---|" * len(th)]
        for view in ("fixed", "chosen"):
            for aid, a in M["views"][view]["arms"].items():
                c = cr.get(view, {}).get(aid, {})
                L.append(f"| {view} | {P.LABEL[a['method']]} | {'/'.join(map(str, a['N']))} | "
                         + " | ".join(f"{c[k]:.3g} s" if math.isfinite(c[k]) else "not within the grid" for k in th) + f" |")
        pre = ""
        if not M["complete"]:
            cnt = "; ".join(f"{v} view {nrange(M, v)} of {len(M['info']['seeds'])} seeds per arm"
                            for v in ("fixed", "chosen") if M["views"][v]["arms"])
            pre = (f"PROVISIONAL at this build ({cnt}; {M['info'].get('n_records', '?')} of "
                   f"{M['info'].get('n_planned', '?')} planned records; export started {M['generator']['started_utc']}). "
                   "When the confirmation is complete, re-run `convergence.py wallclock`, `build` and "
                   "`validate_convergence.py`, and update the numbers below by hand. ")
        L += ["", pre + N.WC_NOTES.get(system, ""), ""]
    L += w10_section(summary, w10s or {}, wcs or {}, wc)
    open(os.path.join(C.OUTC, "CONVERGENCE_SUMMARY.md"), "w").write("\n".join(L) + "\n")


def w10_section(summary, w10s, wcs, wc):
    """The final section of CONVERGENCE_SUMMARY.md: the strong-ABF configuration ABF-w10 (secondary)."""
    import convergence_notes as N
    if not w10s and not wcs:
        return []
    L = ["## Supplementary: strong-ABF configuration ABF-w10", "",
         "**" + SUPP_LABEL[0].upper() + SUPP_LABEL[1:] + ".** ABF-w10 is ABF with a 10 ps ramp (abf_warmup_steps "
         "10 000 at Δt 1 fs) instead of 5 ps, run on the alanine blocks only. None of the main tables, figures, "
         "CSVs or metas above contains it. Files: `data_supplementary/<block>_<metric>_abf_w10.csv`, "
         "`per_seed_supplementary/<block>_<metric>_abf_w10.csv`, `meta/supplementary/<block>_abf_w10.json`, "
         "`figures/supplementary/<block>_with_abf_w10.png` (the main panels with ABF-w10 added); Experiment II in "
         "`wallclock/{data,per_seed,meta}_supplementary/` (meta: `wallclock/meta/supplementary/`) and "
         "`wallclock/figures/supplementary/`. The comparisons are table1.json's preregistered secondary rows "
         "(blocks `<block>_vs_w10`): descriptive, no test.", ""]
    for block, S in w10s.items():
        M = summary[block]
        L += [f"### {M['benchmark']} {TITLE[block].split(' ', 1)[1]}", "",
              f"Figure `figures/supplementary/{block}_with_abf_w10.png`; {len(S['seeds'][C.W10])} seeds (the paired "
              "production seeds of every other arm).", "",
              "| row | Ī$_F$ median [IQR] | e$_F$(T) median [IQR] | median G [95 % CI], wins |", "|---|---|---|---|"]
        r = S["reproduced_statistics"]["arms"][C.W10]
        iq, eq = r["table1_I_F_quartiles"], r["table1_e_F_T_quartiles"]
        sec = S["reproduced_statistics"]["secondary"]
        g0 = next((g for g in sec if g["method"] == C.W10), None)
        gtxt = (lambda g: f"{g['table1_median_G']:+.3f} [{g['table1_ci'][0]:+.3f}, {g['table1_ci'][1]:+.3f}], "  # noqa: E731
                          f"{g['wins']}/{g['n']}")
        L.append(f"| ABF-w10 (G vs ABF) | {fmt_q(iq[1], iq[0], iq[2])} | {fmt_q(eq[1], eq[0], eq[2])} | "
                 f"{gtxt(g0) if g0 else '–'} |")
        for aid in M["arms"]:
            g = next((x for x in sec if x["method"] == aid and x["ref"] == C.W10), None)
            if g:
                L.append(f"| {M['arms'][aid]['label']} vs ABF-w10 | – | – | {gtxt(g)} |")
        L.append("")
        ckv = S["checkpoints"]["values"]
        ts = [v["t"] for v in ckv["eF"][C.W10]]
        names = dict(eF=f"e$_F$ ({M['units']['eF']})", eFp=f"e$_{{F'}}$ ({M['units']['eFp']})",
                     exi=f"e$_\\xi$ ({M['units']['exi']})")
        L += ["Checkpoints of ABF-w10 (exploratory): median [q25, q75] across seeds; the five methods' rows are in "
              "the main section above.", "", "| metric | " + " | ".join(f"t = {x:g}" for x in ts) + " |",
              "|---|" + "---|" * len(ts)]
        for m in C.PANEL:
            L.append(f"| {names[m]} | " + " | ".join(fmt_q(v["median"], v["q25"], v["q75"]) for v in ckv[m][C.W10]) + " |")
        L.append("")
        lv = S["crossing_levels"]
        if lv["levels"]:
            c = lv["crossings"][C.W10]
            L += ["Crossing times of ABF-w10's median e$_F$ (first / stays; levels as in the main section): "
                  + "; ".join(f"{k} {v:.3g}: {ft(c[k]['first_t'])} / {ft(c[k]['persistent_t'])}" for k, v in lv["levels"])
                  + ".", ""]
        if N.W10_NOTES.get(block):
            L += [N.W10_NOTES[block], ""]
    for system, MS in wcs.items():
        cr = wc_crossings(MS, supp=True)
        th = MS["info"]["thresholds"]
        L += [f"### Experiment II, {WC_TITLE[system]} ({wc_hw(wc.get(system, MS))})", "",
              f"Figure `wallclock/figures/supplementary/{system}_with_abf_w10.png`. Crossings of the median curve "
              "(first wall after which it stays ≤ the threshold), on the same grid as the main curves.", "",
              "| view | arm | N | " + " | ".join(f"{k} {v:g}" for k, v in th.items()) + " |",
              "|---|---|---|" + "---|" * len(th)]
        for view in ("fixed", "chosen"):
            for aid, a in MS["views"].get(view, {}).get("arms", {}).items():
                c = cr.get(view, {}).get(aid, {})
                L.append(f"| {view} | {P.LABEL[a['method']]} | {'/'.join(map(str, a['N']))} | "
                         + " | ".join(f"{c[k]:.3g} s" if math.isfinite(c[k]) else "not within the grid" for k in th) + " |")
        L += ["", N.W10_WC_NOTES.get(system, ""), ""]
    return L
