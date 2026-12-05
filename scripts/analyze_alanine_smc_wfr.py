#!/usr/bin/env python
"""Alanine dipeptide: ABF vs ABF + birth-death Fisher-Rao vs ABF + SMC-WFR on xi = phi, psi, (phi, psi)
(docs/ALANINE_SMC_WFR.md, design frozen in configs/alanine_smc_wfr/prereg.json).  Safe on partial data.

    python scripts/analyze_alanine_smc_wfr.py [--no-figs]

Arms: ABF and birth-death = the confirmed Stage C runs of the burn-in study (results/alanine_burnin); SMC-WFR =
results/alanine_smc_wfr.  Metrics, references and the paired statistic are those of scripts/analyze_alanine_burnin.py
(imported, not re-implemented).  Writes results/alanine_smc_wfr/analysis/{SCOREBOARD.md, summary.json, fig_*.png}.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, os.path.join(SCRIPTS, "..", "src"))

import analyze_alanine_burnin as AB                                                   # noqa: E402
from analyze_fr_start_timing import paired_stats                                      # noqa: E402

ROOT = AB.ROOT
BI = os.path.join(ROOT, "results/alanine_burnin")
SM = os.path.join(ROOT, "results/alanine_smc_wfr")
OUT = os.path.join(SM, "analysis")
CVS = ("phi", "psi", "2d")
PRIMARY = {"phi": dict(abf=(BI, "C_phi_abf_w5"), bd=(BI, "C_phi_fr"), smc=(SM, "S_phi_smc")),
           "psi": dict(abf=(BI, "C_psi_abf"), bd=(BI, "C_psi_fr"), smc=(SM, "S_psi_smc")),
           "2d": dict(abf=(BI, "D2_C_abf"), bd=(BI, "D2_C_fr"), smc=(SM, "D2_S_smc"))}
EXPLORE = {"phi": [("12 bins", "X_phi_smc_b12"), ("48 bins", "X_phi_smc_b48"), ("rate 0.02", "X_phi_smc_r02"),
                   ("rate 0.10", "X_phi_smc_r10")],
           "2d": [("24 x 24 cells", "D2_X_smc_b24")]}
BEST_ABF = {"phi": (BI, "C_phi_abf_w10")}     # best ABF ramp of the burn-in study (10 ps); secondary comparator
ARM_NAME = {"abf": "ABF", "bd": "ABF + birth-death", "smc": "ABF + SMC-WFR"}
COLOR = {"abf": "#3a6ea5", "bd": "#d2691e", "smc": "#2e8b57"}
EQ_IF, EQ_END = 0.10, 0.25               # R2 margins (prereg)
SAME_KEYS = ("dt", "gamma", "temperature", "n_steps", "n_replicas", "save_every", "rng_seed", "n_grid", "abf_estimator",
             "abf_hist_levels", "abf_min_count", "abf_force_clip", "abf_warmup_steps", "fr_rate", "fr_start_steps",
             "fr_every", "fr_stop_steps", "lineage_reset_steps")


def load_one(root, stage):
    f = sorted(glob.glob(os.path.join(root, stage, "raw", "*.npz")))
    if not f:
        return None
    d = np.load(f[0], allow_pickle=True)
    if "final_pmf" not in d.files:
        return None
    meta = json.loads(str(d["meta"]))
    data = {k: np.asarray(d[k]) for k in AB.KEEP if k in d.files}
    return dict(stage=stage, tag="bi", data=data, meta=meta, path=f[0], t=np.asarray(d["times"], float),
                two_d=data["pmf"].ndim == 4)


def load_all():
    runs, have = {}, {}
    for cv, arms in PRIMARY.items():
        for arm, (root, st) in arms.items():
            for blk in "AB":
                r = load_one(root, f"{st}_{blk}")
                if r is not None:
                    runs[f"bi:{st}_{blk}"] = r
                    have.setdefault((cv, arm), []).append(blk)
    for cv, (root, st) in BEST_ABF.items():
        for blk in "AB":
            r = load_one(root, f"{st}_{blk}")
            if r is not None:
                runs[f"bi:{st}_{blk}"] = r
    for cv, lst in EXPLORE.items():
        for _, st in lst:
            r = load_one(SM, f"{st}_A")
            if r is not None:
                runs[f"bi:{st}_A"] = r
    return runs, have


def stage_smc_bins(cv, meta):
    """Selection cells per angle of an SMC run: the run metadata (1-D runner) or the stage override in the frozen config
    (the 2-D runner does not copy the knob into the metadata; it reaches the engine through the same override)."""
    if meta.get("smc_bins") is not None:
        return int(meta["smc_bins"])
    import yaml
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "alanine_smc_wfr",
                                           "alanine_smc_wfr_2d.yaml" if cv == "2d" else "alanine_smc_wfr.yaml")))
    return int(cfg["stages"][meta["stage"]]["overrides"]["smc_bins"])


def check_pairing(runs, have):
    """The SMC arm must differ from the birth-death arm in the method (and smc_bins) only, block by block."""
    notes = []
    for cv, arms in PRIMARY.items():
        for blk in "AB":
            ks = {a: f"bi:{st}_{blk}" for a, (_, st) in arms.items()}
            if not all(k in runs for k in ks.values()):
                continue
            ma, mb, ms = (runs[ks[a]]["meta"] for a in ("abf", "bd", "smc"))
            assert list(ma["seeds"]) == list(mb["seeds"]) == list(ms["seeds"]), (cv, blk, "seeds differ")
            assert ms["method"] == "smc_uniform" and mb["method"] == "fr_uniform" and ma["method"] == "abf"
            for k in SAME_KEYS:
                if k in mb or k in ms:
                    assert mb.get(k, 0) == ms.get(k, 0), (cv, blk, k, mb.get(k), ms.get(k))
            for k in SAME_KEYS:
                if k.startswith("fr_"):
                    continue
                if k in ma or k in ms:
                    assert ma.get(k, 0) == ms.get(k, 0), (cv, blk, k, ma.get(k), ms.get(k))
            assert mb.get("init_cache") == ms.get("init_cache") == ma.get("init_cache"), (cv, blk, "init cache")
            notes.append(f"{cv} block {blk}: seeds {ms['seeds'][0]}-{ms['seeds'][-1]}, same initial ensemble, noise stream "
                         f"and knobs; selection cells per angle {stage_smc_bins(cv, ms)}")
    return notes


def r2_class(s, margin):
    lo, hi = s["lo"], s["hi"]
    if -margin < lo and hi < margin:
        return "EQUIVALENT" + ("_SIG" if (lo > 0 or hi < 0) else "")
    if hi < 0:
        return "SMC_BETTER"
    if lo > 0:
        return "SMC_WORSE"
    return "UNRESOLVED"


def r1_class(v):
    if v.startswith("SAFE_ACCELERATOR") or v.startswith("ACCELERATION_POSITIVE"):
        return "positive"
    if v.startswith("NEUTRAL"):
        return "neutral"
    if v.startswith("HARMFUL"):
        return "harmful"
    return "inconclusive"


def pstat(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None
    return paired_stats(a, b)


def med(x):
    return AB.med(x)


def turnover(run):
    """Replaced walkers per seed over the run, and the cumulative count at the saves."""
    return run["data"]["total_events"].astype(float), run["data"]["events_cum"].astype(float)


def spread(M, key, n_boot=4000, seed=20261205):
    """Seed-to-seed spread of each arm (exploratory, not preregistered): interquartile range / median of I_F and e_F(100),
    and the ratio of the SMC and birth-death interquartile ranges with a percentile interval from resampling seeds."""
    rng = np.random.default_rng(seed)
    out = {}
    for name in ("IF", "e@100"):
        x = {arm: np.asarray(M[k][name], float) for arm, k in key.items()}
        iqr = lambda v: float(np.subtract(*np.percentile(v, [75, 25])))                 # noqa: E731
        rec = {arm: dict(iqr=iqr(v), rel=iqr(v) / float(np.median(v))) for arm, v in x.items()}
        n = x["bd"].size
        idx = rng.integers(0, n, size=(n_boot, n))
        r = np.array([iqr(x["smc"][i]) / iqr(x["bd"][i]) for i in idx])
        rec["smc_over_bd"] = dict(ratio=iqr(x["smc"]) / iqr(x["bd"]), lo=float(np.percentile(r, 2.5)),
                                  hi=float(np.percentile(r, 97.5)))
        out[name] = rec
    return out


def analyze_set(runs, M, key, n_tag):
    """Three-arm record for one CV; ``key`` = dict(abf, bd, smc) of run keys present in ``runs``."""
    rec = dict(n=n_tag, arms={}, contrasts={})
    for arm, k in key.items():
        m = M[k]
        a = dict(IF=med(m["IF"]), e100=med(m["e@100"]), e20=med(m["e@20"]), e50=med(m["e@50"]),
                 IMF=med(m.get("IMF", np.nan)), mf100=med(m.get("mf@100", np.nan)),
                 ITV=med(m.get("ITV", np.nan)) / 99.0, tv100=med(m.get("tv@100", np.nan)),
                 c7ax_hit_ps=med(m["c7ax_hit_ps"]), clip=m["clip"], T1=m["T@1"], T5=m["T@5"],
                 n_seeds=int(np.asarray(m["IF"]).size))
        if arm != "abf":
            ev, _ = turnover(runs[k])
            a.update(replaced_per_seed=float(np.median(ev)), events_per_opp=m.get("events_per_opp_med", float("nan")),
                     ess_age_min=m.get("ess_age_min", float("nan")), wmax_max=m.get("wmax_max", float("nan")),
                     floors_ok=m.get("floors_ok", True))
        if "mass_pos@100" in m:
            a["mass_pos100"] = med(m["mass_pos@100"])
        if "dcond_last" in m:
            a["dcond_last"] = med(m["dcond_last"])
        rec["arms"][arm] = a
    for name, (a, b) in (("bd_vs_abf", ("abf", "bd")), ("smc_vs_abf", ("abf", "smc")), ("smc_vs_bd", ("bd", "smc"))):
        c = AB.contrast(runs, M, key[a], key[b])
        for extra in ("mass_pos@100", "dcond_last"):
            if extra in M[key[a]] and extra in M[key[b]]:
                c[extra] = pstat(M[key[a]][extra], M[key[b]][extra])
        rec["contrasts"][name] = c
    ev_b, _ = turnover(runs[key["bd"]]); ev_s, _ = turnover(runs[key["smc"]])
    rec["turnover_ratio"] = dict(median=float(np.median(ev_s / np.maximum(ev_b, 1.0))),
                                 lo=float(np.percentile(ev_s / np.maximum(ev_b, 1.0), 2.5)),
                                 hi=float(np.percentile(ev_s / np.maximum(ev_b, 1.0), 97.5)))
    c = rec["contrasts"]
    rec["R1"] = dict(bd=c["bd_vs_abf"]["verdict"], smc=c["smc_vs_abf"]["verdict"])
    rec["R2"] = dict(IF=r2_class(c["smc_vs_bd"]["IF"], EQ_IF), e100=r2_class(c["smc_vs_bd"]["e@100"], EQ_END))
    rec["R3_cv"] = bool(r1_class(rec["R1"]["bd"]) == r1_class(rec["R1"]["smc"]) and rec["R2"]["IF"].startswith("EQUIVALENT"))
    return rec


def fmt(s):
    return AB.fmt(s)


# ----------------------------------------------------------------------------- uniformly weighted free-energy error
CONTRASTS = (("bd_vs_abf", ("abf", "bd")), ("smc_vs_abf", ("abf", "smc")), ("smc_vs_bd", ("bd", "smc")))


def uniform_weighted(runs):
    """Uniformly weighted aligned L2 of the PMF against the reference, per block run.  Post hoc: not in this study's
    preregistration; the definition is the one of docs/ALANINE_BURNIN.md section 11.3, fixed there before these runs.
    1-D: every reference bin of the circle with equal weight.  2-D: the ``uniform8`` weight of metrics_ala.build_masks,
    equal weight on the reference cells within 8 kT of the minimum, which is the support e_F is scored on.
    Must run BEFORE AB.errors, which drops the PMF series.  Also returns the equilibrium-weighted error from the same
    routine, to be checked against AB.errors."""
    import analyze_alanine_histogram as AH
    refs = AB.A1.references()
    rmeta = json.load(open(os.path.join(os.path.dirname(AH.REF), "meta.json")))
    pk2 = AH.build_masks(np.load(AH.REF, allow_pickle=True)["F"], float(rmeta["kT_kJ"]))
    EU, EN = {}, {}
    for k, r in runs.items():
        pmf = r["data"]["pmf"].astype(float)
        if r["two_d"]:
            F, wE, wU = pk2["F"], pk2["weights"]["equilibrium"], pk2["weights"]["uniform8"]
        else:
            pk = refs[AB.info(r)["cv"]]["pack"]
            F, wE = pk["F"], pk["weights"]["equilibrium"]
            wU = np.where(np.isfinite(F), 1.0, 0.0)
        EU[k], EN[k] = AB._aligned_l2_batch(pmf, F, wU), AB._aligned_l2_batch(pmf, F, wE)
    return EU, EN


def u_metrics(t, e):
    rec = {k: AB.integrate(t, e, *w) for k, w in AB.WINDOWS.items()}
    rec["e@100"] = e[int(np.argmin(np.abs(t - 100.0)))]
    return rec


def u_set(MU, key):
    """Three-arm record of the uniformly weighted error for one CV (same paired statistic as the primary table)."""
    con = {name: {m: pstat(MU[key[a]][m], MU[key[b]][m]) for m in MU[key[a]]} for name, (a, b) in CONTRASTS}
    return dict(arms={arm: dict(IF=med(MU[k]["IF"]), e100=med(MU[k]["e@100"])) for arm, k in key.items()}, contrasts=con,
                R2=dict(IF=r2_class(con["smc_vs_bd"]["IF"], EQ_IF), e100=r2_class(con["smc_vs_bd"]["e@100"], EQ_END)))


# ----------------------------------------------------------------------------- phi mechanism (walker snapshots)
SHOULDER_CELLS = (20, 21, 22, 23)        # phi cells centred -104 .. -93 deg (docs/ALANINE_BURNIN.md sections 10-11)
BETA_TARGET = 0.446                      # beta-psi fraction there for walkers flat in phi (section 11)
REGION_EDGES_DEG = (-105.0, -30.0, 45.0, 90.0, 135.0)
REGIONS = ("C5", "shoulder/C7eq", "barrier 0", "C7ax island", "barrier 120")


def phi_mechanism(paths):
    """Per-seed quantities from the instantaneous (phi, psi) walker histograms saved every ps:
    beta-type psi fraction among the walkers in the shoulder cells (mean over the saves in [15, 30] ps), and the
    walker mass per phi region (mean over [5, 30] ps and at 100 ps)."""
    out = {}
    js, t = [], None
    for f in (paths if isinstance(paths, (list, tuple)) else [paths]):
        d = np.load(f, allow_pickle=True)
        js.append(d["joint_hist"].astype(float)); t = np.asarray(d["times"], float)
    J = np.concatenate(js, 1)                                   # (saves, seeds, phi cell, psi cell)
    n = J.shape[-1]
    cen = np.degrees(-np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n)
    beta = (cen >= 110.0) | (cen < -150.0)
    w = (t >= 15.0 - 1e-9) & (t <= 30.0 + 1e-9)
    sh = J[w][:, :, list(SHOULDER_CELLS), :]
    out["beta_shoulder_15_30"] = sh[..., beta].sum((0, 2, 3)) / np.maximum(sh.sum((0, 2, 3)), 1.0)
    reg = np.digitize(cen, REGION_EDGES_DEG) % 5                # 0 C5 | 1 shoulder | 2 barrier0 | 3 island | 4 barrier120
    reg = np.where(cen >= 135.0, 0, np.where(cen < -105.0, 0, reg))
    mphi = J.sum(-1) / J.sum((-2, -1))[..., None]
    w2 = (t >= 5.0 - 1e-9) & (t <= 30.0 + 1e-9)
    for r, name in enumerate(REGIONS):
        out[f"mass_{name}_5_30"] = mphi[w2][:, :, reg == r].sum(-1).mean(0)
        out[f"mass_{name}_100"] = mphi[-1][:, reg == r].sum(-1)
    return out


def phi_regions():
    """Region index of each phi bin (the five regions of the walker table) and the equilibrium mass of each region."""
    pk = AB.A1.references()["phi"]["pack"]
    n = pk["F"].size
    cen = np.degrees(-np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n)
    reg = np.digitize(cen, REGION_EDGES_DEG) % 5
    reg = np.where(cen >= 135.0, 0, np.where(cen < -105.0, 0, reg))
    wE = pk["weights"]["equilibrium"]; wE = np.where(np.isfinite(wE), wE, 0.0); wE = wE / wE.sum()
    return pk["F"], reg, wE


def phi_error_regions(runs):
    """xi = phi, t = 100 ps: the aligned squared free-energy error split over the five phi regions, per seed, under the
    uniform and the equilibrium weight (the parts sum to e_F^u(100)^2 and e_F(100)^2), and the mean residual of each
    region after the uniform alignment.  Post hoc.  Run before AB.errors."""
    F, reg, wE = phi_regions()
    out = {}
    for k, r in runs.items():
        if r["two_d"] or AB.info(r)["cv"] != "phi":
            continue
        d = r["data"]["pmf"][-1].astype(float) - F
        rec = {}
        for name, w in (("uniform", np.full(F.size, 1.0 / F.size)), ("equilibrium", wE)):
            al = d - (d * w).sum(-1, keepdims=True)
            sq = al ** 2 * w
            rec[name] = np.stack([sq[:, reg == j].sum(-1) for j in range(len(REGIONS))], 1)
            if name == "uniform":                  # mean aligned residual of each region, kJ/mol (estimate - reference)
                rec["residual"] = np.stack([al[:, reg == j].mean(-1) for j in range(len(REGIONS))], 1)
        out[k] = rec
    return out


def figures(pooled, M, keys, refs, floor2d, n_seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt
    cvs = [cv for cv in CVS if cv in keys]
    mets = AB.METRICS
    # ---- convergence, three curves
    fig, axs = plt.subplots(len(cvs), 3, figsize=(14.5, 3.5 * len(cvs) + 0.8), constrained_layout=True, squeeze=False)
    for i, cv in enumerate(cvs):
        k = keys[cv]
        for j, (key, name, ylab, ik, ek) in enumerate(mets):
            ax = axs[i, j]
            t = pooled[k["abf"]]["t"]; sel = t >= 1.0 - 1e-9
            for arm in ("abf", "bd", "smc"):
                AB._band(ax, t[sel], pooled[k[arm]][key][sel], COLOR[arm], ARM_NAME[arm])
            fl = {"e": floor2d if cv == "2d" else float("nan"), "e_mf": refs["mf"][cv]["se"],
                  "tv": refs["tv_floor"].get(cv, float("nan"))}[key]
            lo = np.nanmin(np.nanpercentile(np.concatenate([pooled[k[a]][key][sel] for a in k], 1), 25, axis=1))
            if np.isfinite(fl) and fl >= 0.25 * lo:
                ax.axhline(fl, color="0.55", lw=0.8, ls=":", label="reference noise" if key != "tv" else "finite-K floor")
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(mt.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(mt.FormatStrFormatter("%g"))
            ax.yaxis.set_minor_formatter(mt.NullFormatter())
            if ax.get_ylim()[1] / ax.get_ylim()[0] < 3:
                ax.yaxis.set_major_locator(mt.LogLocator(base=10, subs=tuple(range(1, 10))))
            ax.axvspan(1.0, 5.0, color="0.85", alpha=0.5, lw=0)
            sa = AB.contrast(pooled, M, k["abf"], k["smc"]); sb = AB.contrast(pooled, M, k["bd"], k["smc"])
            head = (name + "\n") if i == 0 else ""
            ax.set_title(head + r"SMC vs ABF: $\Delta I$ " + fmt(sa.get(ik)) + "\n" + r"SMC vs birth-death: $\Delta I$ "
                         + fmt(sb.get(ik)), fontsize=8.2)
            ax.set_xlabel("t (ps)"); ax.set_xlim(1, t[-1])
            ax.set_ylabel((AB.CV_TITLE[cv] + "\n" if j == 0 else "") + ylab, fontsize=9.5 if j == 0 else 9)
        axs[i, 0].legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.suptitle(f"Alanine dipeptide, 2048 walkers, {n_seeds} paired seeds: ABF vs ABF + birth-death vs ABF + SMC-WFR "
                 "(median, interquartile band; grey = ABF ramp)", fontsize=10.5)
    p = os.path.join(OUT, "fig_convergence_grid.png"); fig.savefig(p, dpi=150); plt.close(fig); print(f"wrote {p}")
    # ---- paired ratios to ABF and SMC / birth-death
    fig, axs = plt.subplots(len(cvs), 3, figsize=(14.5, 3.2 * len(cvs) + 0.8), constrained_layout=True, squeeze=False)
    for i, cv in enumerate(cvs):
        k = keys[cv]
        for j, (key, name, ylab, ik, ek) in enumerate(mets):
            ax = axs[i, j]
            t = pooled[k["abf"]]["t"]; sel = t >= 1.0 - 1e-9
            for arm, den, lab in (("bd", "abf", "birth-death / ABF"), ("smc", "abf", "SMC-WFR / ABF")):
                q = np.nanpercentile(pooled[k[arm]][key][sel] / pooled[k[den]][key][sel], [25, 50, 75], axis=1)
                ax.fill_between(t[sel], q[0], q[2], color=COLOR[arm], alpha=0.16, lw=0)
                ax.plot(t[sel], q[1], color=COLOR[arm], lw=1.6, label=lab)
            q = np.nanpercentile(pooled[k["smc"]][key][sel] / pooled[k["bd"]][key][sel], [25, 50, 75], axis=1)
            ax.plot(t[sel], q[1], color="k", lw=1.0, ls="--", label="SMC-WFR / birth-death")
            ax.axhline(1.0, color="0.4", lw=0.8)
            ax.set_xlabel("t (ps)"); ax.set_xlim(1, t[-1])
            ax.set_ylabel((AB.CV_TITLE[cv] + "\n" if j == 0 else "") + "paired ratio", fontsize=9.5 if j == 0 else 9)
            if i == 0:
                ax.set_title(name, fontsize=9)
        axs[i, 0].legend(fontsize=7.5, frameon=False, loc="best")
    fig.suptitle("Per-seed ratio of each Fisher-Rao arm to ABF (median, interquartile band) and of SMC-WFR to birth-death "
                 "(median)", fontsize=10.5)
    p = os.path.join(OUT, "fig_ratio_grid.png"); fig.savefig(p, dpi=150); plt.close(fig); print(f"wrote {p}")
    # ---- turnover and genealogy
    fig, axs = plt.subplots(2, len(cvs), figsize=(4.6 * len(cvs), 6.4), constrained_layout=True, squeeze=False)
    for i, cv in enumerate(cvs):
        k = keys[cv]
        t = pooled[k["abf"]]["t"]
        for arm in ("bd", "smc"):
            ev = pooled[k[arm]]["data"]["events_cum"].astype(float) / AB.info(pooled[k[arm]])["N"]
            q = np.nanpercentile(ev, [25, 50, 75], axis=1)
            axs[0, i].fill_between(t, q[0], q[2], color=COLOR[arm], alpha=0.18, lw=0)
            axs[0, i].plot(t, q[1], color=COLOR[arm], lw=1.7, label=ARM_NAME[arm])
            es = pooled[k[arm]]["data"]["ess_age"].astype(float)
            q = np.nanpercentile(es, [25, 50, 75], axis=1)
            axs[1, i].fill_between(t, q[0], q[2], color=COLOR[arm], alpha=0.18, lw=0)
            axs[1, i].plot(t, q[1], color=COLOR[arm], lw=1.7, label=ARM_NAME[arm])
        axs[0, i].set_title(AB.CV_TITLE[cv], fontsize=10); axs[0, i].set_xlabel("t (ps)"); axs[1, i].set_xlabel("t (ps)")
        axs[0, i].set_ylabel("cumulative replaced walkers / K"); axs[1, i].set_ylabel("ancestor ESS / K (6 ps window)")
        axs[1, i].axhline(0.30, color="0.5", lw=0.8, ls=":"); axs[1, i].set_ylim(0, 1.02)
        axs[0, i].legend(fontsize=8, frameon=False)
    fig.suptitle("Selection turnover and genealogy: birth-death vs SMC-WFR", fontsize=10.5)
    p = os.path.join(OUT, "fig_turnover.png"); fig.savefig(p, dpi=150); plt.close(fig); print(f"wrote {p}")


def figure_weighting(pooled, EU, keys, n_seeds):
    """Per-seed ratio of each Fisher-Rao arm's free-energy error to ABF's, under the equilibrium weight (solid) and the
    uniform weight (dashed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cvs = [cv for cv in CVS if cv in keys]
    fig, axs = plt.subplots(1, len(cvs), figsize=(4.9 * len(cvs), 4.1), constrained_layout=True, squeeze=False)
    for i, cv in enumerate(cvs):
        ax, k = axs[0, i], keys[cv]
        t = pooled[k["abf"]]["t"]; sel = t >= 1.0 - 1e-9
        for arm, lab in (("bd", "birth-death"), ("smc", "SMC-WFR")):
            for E, ls, wl in (({a: pooled[kk]["e"] for a, kk in k.items()}, "-", "equilibrium weight"),
                              ({a: EU[kk] for a, kk in k.items()}, "--", "uniform weight")):
                q = np.nanpercentile(E[arm][sel] / E["abf"][sel], [25, 50, 75], axis=1)
                ax.fill_between(t[sel], q[0], q[2], color=COLOR[arm], alpha=0.12, lw=0)
                ax.plot(t[sel], q[1], color=COLOR[arm], lw=1.6, ls=ls, label=f"{lab}, {wl}")
        ax.axhline(1.0, color="0.4", lw=0.8)
        ax.set_title(AB.CV_TITLE[cv], fontsize=10); ax.set_xlabel("t (ps)"); ax.set_xlim(1, t[-1])
        ax.set_ylabel("free-energy error / ABF's, per seed" if i == 0 else "")
    axs[0, 0].legend(fontsize=7.5, frameon=False, loc="best")
    fig.suptitle(f"Free-energy error relative to ABF under two weights over the CV ({n_seeds} paired seeds; median, "
                 "interquartile band)", fontsize=10.5)
    p = os.path.join(OUT, "fig_weighting.png"); fig.savefig(p, dpi=150); plt.close(fig); print(f"wrote {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figs", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    runs, have = load_all()
    print(f"loaded {len(runs)} block runs: {', '.join(sorted(runs))}")
    notes = check_pairing(runs, have)
    EU, EN = uniform_weighted(runs)
    RG = phi_error_regions(runs)
    refs, floor2d = AB.errors(runs)
    for k, r in runs.items():                      # the routine that gives e_u reproduces the scoreboard's e_F exactly
        assert np.allclose(EN[k], r["e"], rtol=1e-9, atol=1e-12), k
    blocks = dict(runs)
    MB = {k: AB.arm_metrics(r) for k, r in blocks.items()}
    pooled = AB.pool_blocks(dict(runs))
    MP = {k: AB.arm_metrics(r) for k, r in pooled.items()}
    for k in list(EU):
        if k.endswith("_A") and k[:-2] + "_B" in EU:
            EU[k[:-2]] = np.concatenate([EU[k], EU[k[:-2] + "_B"]], 1)
    MU = {k: u_metrics((blocks[k] if k in blocks else pooled[k])["t"], e) for k, e in EU.items()}
    for k, r in pooled.items():
        assert EU[k].shape == r["e"].shape, k
    for k in list(RG):
        if k.endswith("_A") and k[:-2] + "_B" in RG:
            RG[k[:-2]] = {w: np.concatenate([RG[k][w], RG[k[:-2] + "_B"][w]], 0) for w in RG[k]}
    summary = dict(pairing=notes, floor2d=floor2d, primary={}, block_A={}, exploratory={}, mf_reference_se={
        cv: refs["mf"][cv]["se"] for cv in refs["mf"]}, tv_floor=refs["tv_floor"])
    keys_p = {}
    for cv, arms in PRIMARY.items():
        kp = {arm: f"bi:{st}" for arm, (_, st) in arms.items()}
        ka = {arm: f"bi:{st}_A" for arm, (_, st) in arms.items()}
        if all(k in pooled for k in kp.values()):
            summary["primary"][cv] = analyze_set(pooled, MP, kp, 32)
            summary["primary"][cv]["spread"] = spread(MP, kp)
            keys_p[cv] = kp
            summary.setdefault("uniform", {})[cv] = u_set(MU, kp)
        if all(k in blocks for k in ka.values()):
            summary["block_A"][cv] = analyze_set(blocks, MB, ka, 16)
            summary.setdefault("uniform_block_A", {})[cv] = u_set(MU, ka)
        for lab, st in EXPLORE.get(cv, []):
            kx = f"bi:{st}_A"
            if kx not in blocks or not all(k in blocks for k in ka.values()):
                continue
            m = MB[kx]
            ev = blocks[kx]["data"]["total_events"].astype(float)
            summary["exploratory"].setdefault(cv, {})[lab] = dict(
                stage=st + "_A", IF=med(m["IF"]), e100=med(m["e@100"]), replaced_per_seed=float(np.median(ev)),
                ess_age_min=m.get("ess_age_min", float("nan")), floors_ok=m.get("floors_ok", True),
                vs_abf=AB.contrast(blocks, MB, ka["abf"], kx), vs_smc=AB.contrast(blocks, MB, ka["smc"], kx),
                vs_bd=AB.contrast(blocks, MB, ka["bd"], kx),
                uniform=dict(IF=med(MU[kx]["IF"]), e100=med(MU[kx]["e@100"]),
                             vs_abf={m: pstat(MU[ka["abf"]][m], MU[kx][m]) for m in ("IF", "e@100")},
                             vs_smc={m: pstat(MU[ka["smc"]][m], MU[kx][m]) for m in ("IF", "e@100")}))
    for cv, (_, st) in BEST_ABF.items():
        kb = f"bi:{st}"
        if cv in keys_p and kb in pooled:
            summary.setdefault("vs_best_abf", {})[cv] = dict(
                stage=st, IF=med(MP[kb]["IF"]), e100=med(MP[kb]["e@100"]),
                bd=AB.contrast(pooled, MP, kb, keys_p[cv]["bd"]), smc=AB.contrast(pooled, MP, kb, keys_p[cv]["smc"]),
                uniform=dict(IF=med(MU[kb]["IF"]), e100=med(MU[kb]["e@100"]),
                             **{arm: {m: pstat(MU[kb][m], MU[keys_p[cv][arm]][m]) for m in MU[kb]} for arm in ("bd", "smc")}))
    mech = None
    if "phi" in keys_p:
        mech = {arm: phi_mechanism(pooled[keys_p["phi"][arm]]["path"]) for arm in ("abf", "bd", "smc")}
        summary["phi_mechanism"] = dict(
            medians={arm: {k: float(np.median(v)) for k, v in mech[arm].items()} for arm in mech},
            contrasts={f"{b}_vs_{a}": {k: pstat(mech[a][k], mech[b][k]) for k in mech[a]}
                       for a, b in (("abf", "bd"), ("abf", "smc"), ("bd", "smc"))},
            beta_target=BETA_TARGET, shoulder_cells=list(SHOULDER_CELLS))
    if "phi" in keys_p:
        kp = keys_p["phi"]
        _, reg, wE = phi_regions()
        rr = dict(regions=list(REGIONS), bins=[int((reg == j).sum()) for j in range(len(REGIONS))],
                  nu_mass=[float(wE[reg == j].sum()) for j in range(len(REGIONS))])
        for w in ("uniform", "equilibrium"):
            for arm, k in kp.items():
                x = RG[k][w]
                assert np.allclose(np.sqrt(x.sum(1)), (EU[k] if w == "uniform" else pooled[k]["e"])[-1], rtol=1e-9), (w, arm)
            rr[w] = {arm: dict(median=[float(v) for v in np.median(RG[k][w], 0)],
                               diff_vs_abf=[float(v) for v in np.median(RG[k][w] - RG[kp["abf"]][w], 0)],
                               lower_than_abf=[int(v) for v in (RG[k][w] < RG[kp["abf"]][w]).sum(0)],
                               n=int(RG[k][w].shape[0])) for arm, k in kp.items()}
        rr["residual"] = {arm: dict(median=[float(v) for v in np.median(RG[k]["residual"], 0)],
                                    diff_vs_abf=[float(v) for v in np.median(RG[k]["residual"] - RG[kp["abf"]]["residual"], 0)],
                                    lower_than_abf=[int(v) for v in (RG[k]["residual"] < RG[kp["abf"]]["residual"]).sum(0)],
                                    n=int(RG[k]["residual"].shape[0])) for arm, k in kp.items()}
        summary["phi_error_regions"] = rr
    done = [cv for cv in ("phi", "psi", "2d") if cv in summary["primary"]]
    if len(done) == 3:
        summary["R3"] = "REPRODUCES" if all(summary["primary"][cv]["R3_cv"] for cv in done) else "DOES_NOT_REPRODUCE"
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)

    L = ["# Alanine dipeptide: ABF vs ABF + birth-death vs ABF + SMC-WFR", "",
         "Generated by `scripts/analyze_alanine_smc_wfr.py`. e_F in kJ/mol, I_F = integral of e_F over [1, 100] ps in "
         "kJ/mol·ps; medians over seeds; paired change = per-seed (b − a) / a, median [BCa 95 % CI] wins/n "
         "(wins = seeds where b is lower).", ""]
    for title, block in (("Primary: 32 seeds (blocks A + B)", "primary"), ("Block A only (16 seeds)", "block_A")):
        if not summary[block]:
            continue
        L += [f"## {title}", "",
              "| CV | arm | I_F | e_F(20) | e_F(50) | e_F(100) | mean force: I / at 100 | TV to uniform: mean / at 100 | "
              "replaced walkers per seed | per opportunity | min ESS_age | max w_max | hidden: phi>0 mass at 100 (psi) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for cv in ("phi", "psi", "2d"):
            if cv not in summary[block]:
                continue
            for arm in ("abf", "bd", "smc"):
                x = summary[block][cv]["arms"][arm]
                L.append(f"| {cv} | {ARM_NAME[arm]} | {x['IF']:.2f} | {x['e20']:.3f} | {x['e50']:.3f} | {x['e100']:.3f} | "
                         f"{x['IMF']:.1f} / {x['mf100']:.3f} | {x['ITV']:.3f} / {x['tv100']:.3f} | "
                         + (f"{x['replaced_per_seed']:.0f} | {x['events_per_opp']:.1f} | {x['ess_age_min']:.2f} | "
                            f"{x['wmax_max']:.4f} | " if arm != "abf" else "0 | | | | ")
                         + (f"{x['mass_pos100']:.4f} |" if "mass_pos100" in x else " |"))
        L += ["", "| CV | contrast | ΔI_F [1,100] | ΔI early [1,20] | ΔI mid [20,50] | ΔI late [50,100] | Δe_F(100) | "
              "ΔI mean force | Δ mean force (100) | ΔI TV | ΔTV(100) | verdict |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for cv in ("phi", "psi", "2d"):
            if cv not in summary[block]:
                continue
            S = summary[block][cv]
            for name, lab in (("bd_vs_abf", "birth-death vs ABF"), ("smc_vs_abf", "SMC-WFR vs ABF"),
                              ("smc_vs_bd", "SMC-WFR vs birth-death")):
                c = S["contrasts"][name]
                v = c["verdict"] if name != "smc_vs_bd" else f"I_F {S['R2']['IF']}; endpoint {S['R2']['e100']}"
                L.append(f"| {cv} | {lab} | {fmt(c['IF'])} | {fmt(c['I_early'])} | {fmt(c['I_mid'])} | {fmt(c['I_late'])} | "
                         f"{fmt(c['e@100'])} | {fmt(c.get('IMF'))} | {fmt(c.get('mf@100'))} | {fmt(c.get('ITV'))} | "
                         f"{fmt(c.get('tv@100'))} | {v} |")
        L += ["", "| CV | SMC / birth-death replaced walkers, per-seed ratio: median [2.5, 97.5 pct] | hidden phi>0 mass at 100 ps "
              "(psi): birth-death vs ABF | SMC vs ABF | SMC vs birth-death | R3 for this CV |", "|---|---|---|---|---|---|"]
        for cv in ("phi", "psi", "2d"):
            if cv not in summary[block]:
                continue
            S = summary[block][cv]; tr = S["turnover_ratio"]
            mp = [fmt(S["contrasts"][n].get("mass_pos@100")) if S["contrasts"][n].get("mass_pos@100") else ""
                  for n in ("bd_vs_abf", "smc_vs_abf", "smc_vs_bd")]
            L.append(f"| {cv} | {tr['median']:.2f} [{tr['lo']:.2f}, {tr['hi']:.2f}] | {mp[0]} | {mp[1]} | {mp[2]} | "
                     f"{'same class and equivalent' if S['R3_cv'] else 'not met'} |")
        L.append("")
    if "R3" in summary:
        L += [f"**R3 (overall): {summary['R3']}**", ""]
    if summary.get("vs_best_abf"):
        L += ["## Secondary: against the best ABF ramp of the burn-in study (32 seeds; not a preregistered contrast here)", "",
              "| CV | best ABF | its I_F | its e_F(100) | contrast | ΔI_F | ΔI early | ΔI mid | ΔI late | Δe_F(100) | ΔI mean force "
              "| verdict |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for cv, v in summary["vs_best_abf"].items():
            for arm, lab in (("bd", "birth-death vs best ABF"), ("smc", "SMC-WFR vs best ABF")):
                c = v[arm]
                L.append(f"| {cv} | {v['stage']} | {v['IF']:.2f} | {v['e100']:.3f} | {lab} | {fmt(c['IF'])} | {fmt(c['I_early'])} | "
                         f"{fmt(c['I_mid'])} | {fmt(c['I_late'])} | {fmt(c['e@100'])} | {fmt(c.get('IMF'))} | {c['verdict']} |")
        L.append("")
    if summary.get("uniform"):
        U = summary["uniform"]
        L += ["## Uniformly weighted free-energy error, 32 seeds (post hoc, not preregistered)", "",
              "Same runs, same aligned L2 and same paired statistic as the primary table; only the weight over the CV "
              "changes: equal weight on every reference bin of the circle (phi, psi) or on the reference cells within 8 kT "
              "of the minimum (2d), instead of the equilibrium weight. Definition from docs/ALANINE_BURNIN.md section 11.3. "
              "I_F^u in kJ/mol·ps, e_F^u in kJ/mol. Last column: the preregistered R2 margins (10 % integrated, 25 % at "
              "100 ps) applied to this metric.", "",
              "| CV | ABF: I_F^u / e_F^u(100) | birth-death | SMC-WFR |", "|---|---|---|---|"]
        for cv in CVS:
            if cv in U:
                x = U[cv]["arms"]
                L.append(f"| {cv} | " + " | ".join(f"{x[a]['IF']:.1f} / {x[a]['e100']:.3f}" for a in ("abf", "bd", "smc")) + " |")
        L += ["", "| CV | contrast | ΔI_F^u [1,100] | ΔI early [1,20] | ΔI mid [20,50] | ΔI late [50,100] | Δe_F^u(100) | "
              "SMC vs birth-death |", "|---|---|---|---|---|---|---|---|"]
        for cv in CVS:
            if cv not in U:
                continue
            for name, lab in (("bd_vs_abf", "birth-death vs ABF"), ("smc_vs_abf", "SMC-WFR vs ABF"),
                              ("smc_vs_bd", "SMC-WFR vs birth-death")):
                c = U[cv]["contrasts"][name]
                v = f"I {U[cv]['R2']['IF']}; endpoint {U[cv]['R2']['e100']}" if name == "smc_vs_bd" else ""
                L.append(f"| {cv} | {lab} | {fmt(c['IF'])} | {fmt(c['I_early'])} | {fmt(c['I_mid'])} | {fmt(c['I_late'])} | "
                         f"{fmt(c['e@100'])} | {v} |")
        L.append("")
        vb = summary.get("vs_best_abf", {})
        if any("uniform" in v for v in vb.values()):
            L += ["Against the best ABF ramp (uniformly weighted):", "",
                  "| CV | best ABF: I_F^u / e_F^u(100) | contrast | ΔI_F^u [1,100] | ΔI early | ΔI mid | ΔI late | Δe_F^u(100) |",
                  "|---|---|---|---|---|---|---|---|"]
            for cv, v in vb.items():
                u = v["uniform"]
                for arm, lab in (("bd", "birth-death vs best ABF"), ("smc", "SMC-WFR vs best ABF")):
                    c = u[arm]
                    L.append(f"| {cv} | {u['IF']:.1f} / {u['e100']:.3f} | {lab} | {fmt(c['IF'])} | {fmt(c['I_early'])} | "
                             f"{fmt(c['I_mid'])} | {fmt(c['I_late'])} | {fmt(c['e@100'])} |")
            L.append("")
        if summary["exploratory"]:
            L += ["Exploratory SMC arms, uniformly weighted (block A, 16 seeds):", "",
                  "| CV | SMC arm | I_F^u | e_F^u(100) | vs ABF: ΔI_F^u | vs ABF: Δe_F^u(100) | vs primary SMC: ΔI_F^u | "
                  "vs primary SMC: Δe_F^u(100) |", "|---|---|---|---|---|---|---|---|"]
            for cv in ("phi", "2d"):
                if cv not in summary["exploratory"]:
                    continue
                b = summary["uniform_block_A"][cv]
                L.append(f"| {cv} | primary | {b['arms']['smc']['IF']:.1f} | {b['arms']['smc']['e100']:.3f} | "
                         f"{fmt(b['contrasts']['smc_vs_abf']['IF'])} | {fmt(b['contrasts']['smc_vs_abf']['e@100'])} | | |")
                for lab, e in summary["exploratory"].get(cv, {}).items():
                    u = e["uniform"]
                    L.append(f"| {cv} | {lab} | {u['IF']:.1f} | {u['e100']:.3f} | {fmt(u['vs_abf']['IF'])} | "
                             f"{fmt(u['vs_abf']['e@100'])} | {fmt(u['vs_smc']['IF'])} | {fmt(u['vs_smc']['e@100'])} |")
            L.append("")
    if summary.get("phi_error_regions"):
        rr = summary["phi_error_regions"]
        L += ["## phi: squared free-energy error at 100 ps by region (post hoc, 32 seeds)", "",
              "Aligned squared error split over the five phi regions of the walker table; the parts of a row sum to "
              "e_F(100)^2 under that weight. (kJ/mol)^2, median over seeds; in brackets the median paired difference to ABF "
              "and the number of seeds where the arm is lower than ABF.", "",
              "| weight | arm | " + " | ".join(rr["regions"]) + " |", "|---|---|" + "---|" * len(rr["regions"]),
              "| | bins of 97 / equilibrium mass | " + " | ".join(f"{b} / {m:.4f}" for b, m in zip(rr["bins"], rr["nu_mass"])) + " |"]
        for w in ("uniform", "equilibrium"):
            for arm in ("abf", "bd", "smc"):
                x = rr[w][arm]
                cells = [f"{x['median'][j]:.4f}" + ("" if arm == "abf" else
                         f" ({x['diff_vs_abf'][j]:+.4f}, {x['lower_than_abf'][j]}/{x['n']})") for j in range(len(rr["regions"]))]
                L.append(f"| {w} | {ARM_NAME[arm]} | " + " | ".join(cells) + " |")
        L += ["", "Mean residual of each region (estimate minus reference, kJ/mol) after the uniform alignment, median over "
              "seeds; in brackets the median paired difference to ABF and the number of seeds where the arm's residual is "
              "below ABF's.", "", "| arm | " + " | ".join(rr["regions"]) + " |", "|---|" + "---|" * len(rr["regions"])]
        for arm in ("abf", "bd", "smc"):
            x = rr["residual"][arm]
            cells = [f"{x['median'][j]:+.3f}" + ("" if arm == "abf" else
                     f" ({x['diff_vs_abf'][j]:+.3f}, {x['lower_than_abf'][j]}/{x['n']})") for j in range(len(rr["regions"]))]
            L.append(f"| {ARM_NAME[arm]} | " + " | ".join(cells) + " |")
        L.append("")
    if summary["primary"]:
        L += ["## Seed-to-seed spread, 32 seeds (exploratory, not preregistered)", "",
              "Interquartile range over seeds as a fraction of the median; last column = ratio of the SMC-WFR and birth-death "
              "interquartile ranges [95 % percentile interval, seeds resampled].", "",
              "| CV | metric | ABF | birth-death | SMC-WFR | SMC / birth-death IQR |", "|---|---|---|---|---|---|"]
        for cv in ("phi", "psi", "2d"):
            if cv not in summary["primary"]:
                continue
            for name, lab in (("IF", "I_F"), ("e@100", "e_F(100)")):
                sp = summary["primary"][cv]["spread"][name]; q = sp["smc_over_bd"]
                L.append(f"| {cv} | {lab} | {100 * sp['abf']['rel']:.2f} % | {100 * sp['bd']['rel']:.2f} % | "
                         f"{100 * sp['smc']['rel']:.2f} % | {q['ratio']:.2f} [{q['lo']:.2f}, {q['hi']:.2f}] |")
        L.append("")
    if summary["exploratory"]:
        L += ["## Exploratory SMC arms (block A, 16 seeds)", "",
              "| CV | SMC arm | I_F | e_F(100) | replaced per seed | min ESS_age | vs ABF: ΔI_F | vs ABF: Δe_F(100) | "
              "vs primary SMC: ΔI_F | vs primary SMC: Δe_F(100) | vs birth-death: ΔI_F |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for cv in ("phi", "2d"):
            base = summary["block_A"].get(cv)
            if base is None or cv not in summary["exploratory"]:
                continue
            x = base["arms"]["smc"]
            L.append(f"| {cv} | primary | {x['IF']:.2f} | {x['e100']:.3f} | {x['replaced_per_seed']:.0f} | {x['ess_age_min']:.2f} | "
                     f"{fmt(base['contrasts']['smc_vs_abf']['IF'])} | {fmt(base['contrasts']['smc_vs_abf']['e@100'])} | | | "
                     f"{fmt(base['contrasts']['smc_vs_bd']['IF'])} |")
            for lab, e in summary["exploratory"][cv].items():
                L.append(f"| {cv} | {lab} | {e['IF']:.2f} | {e['e100']:.3f} | {e['replaced_per_seed']:.0f} | {e['ess_age_min']:.2f} | "
                         f"{fmt(e['vs_abf']['IF'])} | {fmt(e['vs_abf']['e@100'])} | {fmt(e['vs_smc']['IF'])} | "
                         f"{fmt(e['vs_smc']['e@100'])} | {fmt(e['vs_bd']['IF'])} |")
        L.append("")
    if mech is not None:
        pm = summary["phi_mechanism"]
        L += ["## phi: where the walkers are (instantaneous walker histograms, 32 seeds)", "",
              f"Shoulder = phi cells {list(SHOULDER_CELLS)} (centres -104 to -93 deg); beta-type psi = psi >= 110 deg or "
              f"< -150 deg; target beta fraction for walkers flat in phi {BETA_TARGET}. Region masses are fractions of the "
              "2048 walkers.", "",
              "| quantity | ABF | birth-death | SMC-WFR | birth-death vs ABF | SMC vs ABF | SMC vs birth-death |",
              "|---|---|---|---|---|---|---|"]
        rows = [("beta_shoulder_15_30", "beta-psi fraction at the shoulder, 15-30 ps")]
        rows += [(f"mass_{r}_5_30", f"mass in {r}, mean 5-30 ps") for r in REGIONS]
        rows += [(f"mass_{r}_100", f"mass in {r} at 100 ps") for r in ("C7ax island", "C5")]
        for k, lab in rows:
            L.append(f"| {lab} | {pm['medians']['abf'][k]:.3f} | {pm['medians']['bd'][k]:.3f} | {pm['medians']['smc'][k]:.3f} | "
                     f"{fmt(pm['contrasts']['bd_vs_abf'][k])} | {fmt(pm['contrasts']['smc_vs_abf'][k])} | "
                     f"{fmt(pm['contrasts']['smc_vs_bd'][k])} |")
        L.append("")
    L += ["## Pairing checks", ""] + [f"* {n}" for n in notes] + [
        "", f"2-D endpoint floor (reference bootstrap noise): {floor2d:.3f} kJ/mol. Mean-force reference standard errors: "
        + ", ".join(f"{cv} {refs['mf'][cv]['se']:.3f}" for cv in refs["mf"]) + " kJ/mol/rad.", ""]
    open(os.path.join(OUT, "SCOREBOARD.md"), "w").write("\n".join(L))
    print("\n".join(L))
    if not a.no_figs and keys_p:
        figures(pooled, MP, keys_p, refs, floor2d, 32)
        figure_weighting(pooled, EU, keys_p, 32)


if __name__ == "__main__":
    main()
