#!/usr/bin/env python
"""Analysis of the alanine 1-D v2 audit (docs/ALANINE_1D_V2.md).  Safe on partial data.

    python scripts/analyze_alanine_1d_v2.py [--no-figs]

Reads the v1 arms (results/alanine_1d) and the v2 arms (results/alanine_1d_v2) and reports, per arm:
  e_F (full / phi<0-visited reference, equilibrium-weighted, aligned), e_xi (instantaneous walker
  marginal vs 1/2pi), walker mass at phi > 0 (psi CV), C7ax occupancy, the circular mean of the raw
  and of the APPLIED mean force (cumulative and per time window), the net CV current from the
  winding record (v2 only), e_F' (vs the central difference of the reference), D_cond per window.
Paired contrasts (same seeds and initial configurations): projected vs v1 ABF, FR vs matched
projected ABF (v1 statistics and verdict rules), forgetting vs projected ABF, oracle vs ABF.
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
from analyze_fr_start_timing import FLOORS, flat_stats, integrate, paired_stats, verdict  # noqa: E402
from alanine.metrics_ala import aligned_l2                                            # noqa: E402

ROOT = os.path.join(SCRIPTS, "..")
V1 = os.path.join(ROOT, "results/alanine_1d")
V2 = os.path.join(ROOT, "results/alanine_1d_v2")
OUT = os.path.join(V2, "analysis")
TWO_PI = 2.0 * math.pi
W0 = (1.0, 100.0)
CIRC_WINDOWS = ((0, 5), (5, 10), (10, 20), (20, 50), (50, 100), (90, 100))
CIRC_WINDOWS_LONG = ((0, 50), (50, 100), (100, 250), (250, 500), (500, 750), (750, 1000))
DCOND_WINDOWS_LONG = ((5.0, 20.0), (50.0, 100.0), (200.0, 300.0), (450.0, 500.0), (900.0, 1000.0))
EXI_FLOOR = math.sqrt(96.0 / (TWO_PI * 2048.0))      # multinomial floor of e_xi, K 2048, 97 bins


def load_dir(root, tag):
    runs = {}
    for f in sorted(glob.glob(os.path.join(root, "*", "raw", "*.npz"))):
        st = os.path.basename(os.path.dirname(os.path.dirname(f)))
        if st.startswith("repro_"):
            continue
        d = np.load(f, allow_pickle=True)
        if "final_pmf" not in d.files:
            continue
        meta = json.loads(str(d["meta"]))
        keep = [k for k in d.files if k not in ("meta",)]
        runs[f"{tag}:{st}"] = dict(data={k: np.asarray(d[k]) for k in keep}, meta=meta, path=f,
                                   t=np.asarray(d["times"], float), stage=st, tag=tag)
    return runs


def ref_derivs(refs):
    """Central-difference reference mean force per CV (periodic; NaN where a neighbour is not finite)."""
    out = {}
    dz = TWO_PI / refs["n"]
    for cv in ("phi", "psi"):
        F = refs[cv]["full"]
        G = (np.roll(F, -1) - np.roll(F, 1)) / (2 * dz)
        w = refs[cv]["pack"]["weights"]["equilibrium"]
        ok = np.isfinite(G) & (w > 0)
        out[cv] = (np.where(ok, G, np.nan), np.where(ok, w, 0.0) / np.where(ok, w, 0.0).sum())
    return out


def metrics(run, refs, G):
    d, m, t = run["data"], run["meta"], run["t"]
    cv = m["cv"]; N = int(m["n_replicas"]); n = refs["n"]; dz = TWO_PI / n
    pmf = d["pmf"]; T, R = pmf.shape[:2]
    pk, pv = refs[cv]["pack"], refs[cv]["pack_visited"]
    eF = np.array([[aligned_l2(pmf[i, r], pk["F"], pk["weights"]["equilibrium"]) for r in range(R)] for i in range(T)])
    eFv = np.array([[aligned_l2(pmf[i, r], pv["F"], pv["weights"]["equilibrium"]) for r in range(R)] for i in range(T)])
    mh = d["marg_hist"].astype(float)
    p = mh / mh.sum(-1, keepdims=True) / dz
    exi = np.sqrt(((p - 1.0 / TWO_PI) ** 2 * dz).sum(-1))
    mf = d["mean_force"].astype(float)
    Gr, ww = G[cv]
    ok = np.isfinite(Gr)
    eFp = np.sqrt(np.sum(ww * np.where(ok, mf - np.where(ok, Gr, 0.0), 0.0) ** 2, -1))
    mfc = mf - mf.mean(-1, keepdims=True)
    eFp_closed = np.sqrt(np.sum(ww * np.where(ok, mfc - np.where(ok, Gr, 0.0), 0.0) ** 2, -1))
    circ_raw = mf.mean(-1)
    steps = np.asarray(d["steps"], float)
    frozen = m.get("bias_mode", "adaptive") == "frozen"
    if "circ_applied" in d:
        circ_app = np.asarray(d["circ_applied"], float)
    else:                                                          # v1: the raw force, ramped
        ramp = np.minimum(1.0, steps / max(float(m.get("abf_warmup_steps", 5000)), 1.0))
        circ_app = ramp[:, None] * circ_raw
    rec = dict(eF=eF, eFv=eFv, exi=exi, eFp=eFp, eFp_closed=eFp_closed, circ_raw=circ_raw, circ_app=circ_app,
               c7ax=d["basin_frac"][:, :, 2].astype(float))
    if cv == "psi":
        jh = d["joint_hist"].astype(float)
        rec["mass_pos"] = jh[:, :, refs["grid"] > 0, :].sum((2, 3)) / N
    if "winding" in d:
        w = np.asarray(d["winding"], float)                         # (T, R) cumulative, summed over walkers
        J = np.diff(w, axis=0) / np.diff(t)[:, None] / N             # rad / ps per walker, per save interval
        rec["J"] = np.concatenate([np.full((1, R), np.nan), J], 0)
        rec["winding_per_walker"] = w / N
    # windowed (per-sample) circulation from the accumulators (not with forgetting)
    if "acc_fs" in d and float(m.get("abf_forget_rate", 0.0)) == 0.0:
        fs, cs = d["acc_fs"].astype(float), d["acc_cs"].astype(float)
        wins = CIRC_WINDOWS if t[-1] <= 100.5 else CIRC_WINDOWS_LONG
        wc = {}
        for a, b in wins:
            if b > t[-1] + 1e-9:
                continue
            ia, ib = int(np.argmin(np.abs(t - a))), int(np.argmin(np.abs(t - b)))
            dc = cs[ib] - cs[ia]
            if dc.min() <= 0:
                continue
            g = (fs[ib] - fs[ia]) / dc
            wc[f"[{a},{b}]"] = dict(circ=g.mean(-1), eFp=np.sqrt(np.nansum(ww * np.where(ok, g - np.where(ok, Gr, 0.0), 0.0) ** 2, -1)),
                                     eFp_closed=np.sqrt(np.nansum(ww * np.where(ok, g - g.mean(-1, keepdims=True) - np.where(ok, Gr, 0.0), 0.0) ** 2, -1)),
                                     g=g)
        rec["windowed"] = wc
    # D_cond per window (the v1 definition), with long-run windows where needed
    A1.WINDOWS = A1.WINDOWS if t[-1] <= 100.5 else DCOND_WINDOWS_LONG
    if t[-1] < 100.0 - 1e-9:
        A1.WINDOWS = tuple(w for w in ((1.0, 5.0), (5.0, 20.0), (20.0, 50.0)) if w[1] <= t[-1] + 1e-9)
    rr = dict(data=d, meta=m, t=t)
    rec["dcond"] = A1.cond_distance(rr, refs)
    A1.WINDOWS = ((1.0, 5.0), (5.0, 20.0), (20.0, 50.0), (50.0, 100.0))
    rec["frozen"] = frozen
    return rec


PSI_SECTORS = tuple((-180 + 30 * k, -150 + 30 * k) for k in range(12))


def pmf_from_force(g, dz):
    """The engine's periodic trapezoid integration (periodic.free_energy_from_mean_force), in numpy."""
    g0 = g - g.mean(-1, keepdims=True)
    F = np.cumsum(0.5 * (g0 + np.roll(g0, 1, -1)) * dz, -1)
    return F - F.mean(-1, keepdims=True)


def window_pmf_errors(run, refs, wins):
    """F(xi) rebuilt from the samples of one time window only (accumulator differences), scored against the full
    marginal and the phi < 0 conditional profile.  Tells a stale cumulative average apart from biased current samples.
    Only for runs without forgetting (with forgetting the accumulators are decayed sums)."""
    d, m, t = run["data"], run["meta"], run["t"]
    if "acc_fs" not in d or float(m.get("abf_forget_rate", 0.0)) != 0.0:
        return {}
    cv = m["cv"]; dz = TWO_PI / refs["n"]
    pk, pv = refs[cv]["pack"], refs[cv]["pack_visited"]
    fs, cs = d["acc_fs"].astype(float), d["acc_cs"].astype(float)
    out = {}
    for a, b in wins:
        if b > t[-1] + 1e-9:
            continue
        ib = int(np.argmin(np.abs(t - b)))
        if a <= 0:
            dfs, dcs = fs[ib], cs[ib]
        else:
            ia = int(np.argmin(np.abs(t - a))); dfs, dcs = fs[ib] - fs[ia], cs[ib] - cs[ia]
        if dcs.min() <= 0:
            continue
        F = pmf_from_force(dfs / dcs, dz)
        out[f"[{a},{b}]"] = dict(
            eF=q([aligned_l2(F[s], pk["F"], pk["weights"]["equilibrium"]) for s in range(F.shape[0])]),
            eFv=q([aligned_l2(F[s], pv["F"], pv["weights"]["equilibrium"]) for s in range(F.shape[0])]) if cv == "psi" else None,
            min_count=float(dcs.min()))
    return out


def hidden_fraction_profile(run, refs, win):
    """Per-psi-sector fraction of walkers at phi > 0, a(psi), pooled over the saves of a window (one value per seed),
    and the equilibrium a_eq(psi) from the 2-D reference.  At the ABF fixed point a(psi) = a_eq(psi) in every bin,
    whatever the bias; a(psi) < a_eq(psi) is what keeps E[f | psi] on the phi < 0 conditional."""
    d, t = run["data"], run["t"]
    g = refs["grid"]; P2 = refs["P2"]; pos = g > 0; deg = np.degrees(g)
    sel = (t >= win[0] - 1e-9) & (t <= win[1] + 1e-9)
    if not sel.any():
        return None
    J = d["joint_hist"].astype(float)[sel].sum(0)                  # (R, nphi, npsi)
    tot = J.sum(1); posn = J[:, pos].sum(1)
    w_eq = P2.sum(0); p_eq = P2[pos].sum(0)
    rows = []
    for a, b in PSI_SECTORS:
        s = (deg >= a) & (deg < b)
        rows.append(dict(sector=f"[{a},{b})", a_eq=float(p_eq[s].sum() / w_eq[s].sum()),
                         a=q(posn[:, s].sum(-1) / np.maximum(tot[:, s].sum(-1), 1.0)),
                         share=q(tot[:, s].sum(-1) / tot.sum(-1))))
    return dict(window=list(win), rows=rows)


def q(x):
    x = np.asarray(x, float)
    return float(np.nanmedian(x)), float(np.nanpercentile(x, 25)), float(np.nanpercentile(x, 75))


def at_t(t, X, tt):
    i = int(np.argmin(np.abs(t - tt)))
    return X[i] if abs(t[i] - tt) < 1e-6 else np.full(X.shape[1], np.nan)


def arm_summary(name, run, rec):
    t = run["t"]; m = run["meta"]
    times = [1, 5, 10, 20, 50, 100] + ([200, 300, 500, 750, 1000] if t[-1] > 100.5 else [])
    if t[-1] < 100 - 1e-9:
        times = [x for x in [1, 5, 10, 20, 30, 40, 50] if x <= t[-1] + 1e-9]
    out = dict(arm=name, cv=m["cv"], method=m["method"], n_seeds=int(len(m["seeds"])), T_ps=float(t[-1]),
               project=bool(m.get("abf_project_periodic", False)), bias_mode=m.get("bias_mode", "adaptive"),
               forget=float(m.get("abf_forget_rate", 0.0)), fr_rate=float(m.get("fr_rate", 0.0)) if m["method"] != "abf" else 0.0,
               ms_per_step=m.get("ms_per_step"), init=m.get("init"))
    for k in ("eF", "eFv", "exi", "eFp", "eFp_closed", "circ_raw", "circ_app", "c7ax", "mass_pos", "J"):
        if k not in rec:
            continue
        out[k] = {f"{tt:g}": q(at_t(t, rec[k], tt)) for tt in times}
    if "J" in rec:
        sel = t >= min(10.0, t[-1] / 2)
        out["J_mean_after10"] = q(np.nanmean(rec["J"][sel], 0))
        out["winding_per_walker_final"] = q(rec["winding_per_walker"][-1])
    if "windowed" in rec:
        out["windowed"] = {k: dict(circ=q(v["circ"]), eFp=q(v["eFp"]), eFp_closed=q(v["eFp_closed"])) for k, v in rec["windowed"].items()}
    out["dcond"] = {k: dict(dcond=q(v["dcond"]), floor=q(v["floor"]), mass_phi_pos=q(v["mass_phi_pos"]))
                    for k, v in rec["dcond"].items()}
    return out


def contrast(name, a, b, ra, rb, ta, tb, label):
    """Paired (b - a)/a over the common horizon (and the common saves)."""
    T = min(ta[-1], tb[-1])
    common = np.intersect1d(np.round(ta, 6), np.round(tb, 6))
    common = common[common <= T + 1e-9]
    ia = np.searchsorted(np.round(ta, 6), common); ib = np.searchsorted(np.round(tb, 6), common)
    rec = dict(contrast=name, a=label[0], b=label[1], T=float(T))
    w = (1.0, float(T))
    rec.update(flat_stats("dIF", paired_stats(integrate(common, ra["eF"][ia], *w), integrate(common, rb["eF"][ib], *w))))
    rec.update(flat_stats("final_eF", paired_stats(ra["eF"][ia[-1]], rb["eF"][ib[-1]])))
    rec.update(flat_stats("mean_exi", paired_stats(integrate(common, ra["exi"][ia], *w), integrate(common, rb["exi"][ib], *w))))
    rec.update(flat_stats("final_exi", paired_stats(ra["exi"][ia[-1]], rb["exi"][ib[-1]])))
    if "mass_pos" in ra and "mass_pos" in rb:
        rec.update(flat_stats("final_mass_pos", paired_stats(ra["mass_pos"][ia[-1]], rb["mass_pos"][ib[-1]])))
        rec.update(flat_stats("final_eFv", paired_stats(ra["eFv"][ia[-1]], rb["eFv"][ib[-1]])))
    la, lb = list(ra["dcond"]), list(rb["dcond"])
    last = [k for k in la if k in lb]
    if last:
        rec.update(flat_stats("dcond_last", paired_stats(ra["dcond"][last[-1]]["dcond"], rb["dcond"][last[-1]]["dcond"])))
        rec["dcond_last_window"] = last[-1]
    rec["final_eF_a"], rec["final_eF_b"] = float(np.median(ra["eF"][ia[-1]])), float(np.median(rb["eF"][ib[-1]]))
    rec["final_exi_a"], rec["final_exi_b"] = float(np.median(ra["exi"][ia[-1]])), float(np.median(rb["exi"][ib[-1]]))
    return rec, common, ia, ib


def fr_contrast(name, abf_run, fr_run, ra, rf):
    rec, common, ia, ib = contrast(name, abf_run, fr_run, ra, rf, abf_run["t"], fr_run["t"], (abf_run["stage"], fr_run["stage"]))
    d, m, t = fr_run["data"], fr_run["meta"], fr_run["t"]
    N = int(m["n_replicas"]); every = int(m["fr_every"]); start = int(m["fr_start_steps"])
    n_opp = max((int(m["n_steps"]) - start) // every + 1, 1)
    ev = d["total_events"].astype(float); sel = t >= 1.0 - 1e-9
    rec["events_per_opp_med"] = float(np.median(ev)) / n_opp
    rec["event_frac_per_opp_max"] = float(ev.max()) / N / n_opp
    rec["ess_age_min"] = float(np.nanmin(d["ess_age"][sel])); rec["wmax_max"] = float(np.nanmax(d["wmax"][sel]))
    floors_ok = rec["ess_age_min"] >= FLOORS["ess"] and rec["wmax_max"] <= FLOORS["wmax"] and rec["event_frac_per_opp_max"] < FLOORS["event_frac"]
    rec["floors_ok"] = bool(floors_ok)
    prim = dict(median=rec["dIF_median"], lo=rec["dIF_lo"], hi=rec["dIF_hi"])
    fin = dict(median=rec["final_eF_median"], lo=rec["final_eF_lo"], hi=rec["final_eF_hi"])
    rec["verdict"] = verdict(prim, fin, floors_ok)
    return rec


def pct(r, k):
    if f"{k}_median" not in r:
        return "--"
    return f"{100 * r[k + '_median']:+.1f} % [{100 * r[k + '_lo']:+.1f}, {100 * r[k + '_hi']:+.1f}] {int(round(r[k + '_win'] * r[k + '_n']))}/{r[k + '_n']}"


def fmt(x, nd=3):
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figs", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    refs = A1.references()
    G = ref_derivs(refs)
    runs = {}
    runs.update({k: v for k, v in load_dir(V1, "v1").items() if not k.endswith("_kernel")})
    runs.update(load_dir(V2, "v2"))
    print("arms:", sorted(runs))
    recs = {k: metrics(r, refs, G) for k, r in runs.items()}
    summ = {k: arm_summary(k, runs[k], recs[k]) for k in runs}
    for k, r in runs.items():                                     # targets for the hidden coordinate
        if r["meta"]["cv"] == "psi":
            rr = dict(data=r["data"], meta=r["meta"], t=r["t"]); A1.cond_distance(rr, refs)
            summ[k]["ref_mass_phi_pos_uniform"] = rr["ref_mass_phi_pos_uniform"]
    # ---------------------------------------------------------------- contrasts
    C = []
    pairs = [("projected vs v1 ABF (psi)", "v1:psi_abf", "v2:psi_pabf"),
             ("projected vs v1 ABF (phi)", "v1:phi_abf", "v2:phi_pabf"),
             ("oracle(C7eq) vs v1 ABF (psi)", "v1:psi_abf", "v2:psi_oracle_c7eq"),
             ("oracle(C7eq) vs projected ABF (psi)", "v2:psi_pabf", "v2:psi_oracle_c7eq"),
             ("oracle(C7eq) vs v1 ABF (phi)", "v1:phi_abf", "v2:phi_oracle_c7eq"),
             ("forget 10 ps vs projected ABF (psi)", "v2:psi_pabf", "v2:psi_pabf_forget10"),
             ("long: projected vs v1 ABF (psi)", "v2:psi_abf_long", "v2:psi_pabf_long"),
             ("long: forget 10 ps vs projected ABF (psi)", "v2:psi_pabf_long", "v2:psi_pabf_forget_long"),
             ("long: oracle vs projected ABF (psi)", "v2:psi_pabf_long", "v2:psi_oracle_c7eq_long")]
    for nm, x, y in pairs:
        if x in runs and y in runs:
            C.append(contrast(nm, runs[x], runs[y], recs[x], recs[y], runs[x]["t"], runs[y]["t"], (x, y))[0])
    FRc = []
    for cv in ("psi", "phi"):
        for rate in ("u02", "u15"):
            for base, fr in ((f"v2:{cv}_pabf", f"v2:{cv}_pabf_{rate}"), (f"v1:{cv}_abf", f"v1:{cv}_{rate}_t0")):
                if base in runs and fr in runs:
                    FRc.append(fr_contrast(f"{fr} vs {base}", runs[base], runs[fr], recs[base], recs[fr]))
    # ---------------------------------------------------------------- oracle estimator check
    orc = {}
    for k, r in runs.items():
        if not recs[k]["frozen"]:
            continue
        fz = r["meta"].get("frozen", {})
        cv = r["meta"]["cv"]
        grid = refs["grid"]
        kk = np.arange(1, int(fz["n_modes"]) + 1)
        Fp_or = (kk * (np.asarray(fz["b"]) * np.cos(np.outer(grid, kk)) - np.asarray(fz["a"]) * np.sin(np.outer(grid, kk)))).sum(-1)
        Gr, ww = G[cv]
        o = {}
        for wn, v in recs[k].get("windowed", {}).items():
            g = v["g"]
            o[wn] = dict(circ=q(v["circ"]),
                         rms_vs_oracle_force=q(np.sqrt(np.sum(ww * (g - Fp_or) ** 2, -1))),
                         rms_vs_central_diff=q(v["eFp"]))
        orc[k] = dict(windows=o, fit_residual_rms=fz.get("fit_residual_rms"),
                      oracle_force_vs_central_diff=float(np.sqrt(np.nansum(ww * np.where(np.isfinite(Gr), Fp_or - Gr, 0.0) ** 2))))
    # ---------------------------------------------------------------- hidden-coordinate audit (psi)
    hid, wpe = {}, {}
    for k, r in runs.items():
        if r["meta"]["cv"] != "psi":
            continue
        T = r["t"][-1]
        wins = ((0, 1000), (0, 100), (250, 500), (500, 750), (750, 1000), (900, 1000)) if T > 100.5 else \
               ((0, 100), (50, 100), (90, 100)) if T > 50.5 else ((0, 50), (40, 50))
        wpe[k] = window_pmf_errors(r, refs, wins)
        hw = [(450, 500), (900, 1000)] if T > 100.5 else [(90, 100)] if T > 50.5 else [(40, 50)]
        hid[k] = [h for h in (hidden_fraction_profile(r, refs, w) for w in hw) if h]
    res = dict(arms=summ, contrasts=C, fr=FRc, oracle_estimator=orc, exi_floor=EXI_FLOOR,
               window_pmf=wpe, hidden_fraction=hid)
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    # ---------------------------------------------------------------- scoreboard
    L = ["# Alanine 1-D v2 audit: scoreboard (generated by scripts/analyze_alanine_1d_v2.py)", "",
         f"e_xi floor (independent multinomial, K 2048, 97 bins) = {EXI_FLOOR:.4f}; psi hidden target (phi > 0 mass under a flat psi) = "
         f"{next((s['ref_mass_phi_pos_uniform'] for s in summ.values() if 'ref_mass_phi_pos_uniform' in s), float('nan')):.3f}", "",
         "## Arms (median [IQR] over seeds)", "",
         "| arm | seeds | T ps | e_F(T) | e_F vis(T) | e_xi(T) | phi>0 mass(T) | circ applied(T) | circ raw(T) | J after 10 ps (rad/ps) | ms/step |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(summ):
        s = summ[k]; T = f"{s['T_ps']:g}"
        g = lambda key: (fmt(s[key][T][0]) + f" [{fmt(s[key][T][1])}, {fmt(s[key][T][2])}]") if key in s and T in s[key] else "--"
        L.append(f"| {k} | {s['n_seeds']} | {T} | {g('eF')} | {g('eFv') if s['cv'] == 'psi' else '--'} | {g('exi')} | {g('mass_pos')} | "
                 f"{g('circ_app')} | {g('circ_raw')} | {fmt(s['J_mean_after10'][0], 4) if 'J_mean_after10' in s else '--'} | {fmt(s['ms_per_step'], 1)} |")
    L += ["", "## Windowed (per-sample) circulation of the raw bin mean force, kJ/mol/rad (median over seeds)", "",
          "| arm | " + " | ".join(w for w in [f"[{a},{b}]" for a, b in CIRC_WINDOWS]) + " |", "|---|" + "---|" * len(CIRC_WINDOWS)]
    for k in sorted(summ):
        wd = summ[k].get("windowed", {})
        if wd and summ[k]["T_ps"] <= 100.5:
            L.append(f"| {k} | " + " | ".join(fmt(wd[w]["circ"][0]) if w in wd else "--" for w in [f"[{a},{b}]" for a, b in CIRC_WINDOWS]) + " |")
    L += ["", "| long arm | " + " | ".join(f"[{a},{b}]" for a, b in CIRC_WINDOWS_LONG) + " |", "|---|" + "---|" * len(CIRC_WINDOWS_LONG)]
    for k in sorted(summ):
        wd = summ[k].get("windowed", {})
        if wd and summ[k]["T_ps"] > 100.5:
            L.append(f"| {k} | " + " | ".join(fmt(wd[w]["circ"][0]) if w in wd else "--" for w in [f"[{a},{b}]" for a, b in CIRC_WINDOWS_LONG]) + " |")
    L += ["", "## Paired contrasts ((b - a)/a per seed, median [BCa 95 %] wins)", "",
          "| contrast | T | dI_F | e_F(T) a -> b | d e_F(T) | mean e_xi | e_xi(T) a -> b | d phi>0 mass(T) | d D_cond (last window) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in C:
        L.append(f"| {r['contrast']} | {r['T']:g} | {pct(r, 'dIF')} | {r['final_eF_a']:.3f} -> {r['final_eF_b']:.3f} | {pct(r, 'final_eF')} | "
                 f"{pct(r, 'mean_exi')} | {r['final_exi_a']:.4f} -> {r['final_exi_b']:.4f} | {pct(r, 'final_mass_pos')} | {pct(r, 'dcond_last')} |")
    L += ["", "## FR vs matched ABF (v1 rules; own window [1, T])", "",
          "| contrast | dI_F | d e_F(T) | mean e_xi | d phi>0 mass(T) | d D_cond | events/opp | ESS min | verdict |", "|---|---|---|---|---|---|---|---|---|"]
    for r in FRc:
        L.append(f"| {r['contrast']} | {pct(r, 'dIF')} | {pct(r, 'final_eF')} | {pct(r, 'mean_exi')} | {pct(r, 'final_mass_pos')} | "
                 f"{pct(r, 'dcond_last')} | {r['events_per_opp_med']:.1f} | {r['ess_age_min']:.2f} | {r['verdict']} |")
    if orc:
        L += ["", "## Oracle runs: passive estimator vs the applied oracle force (kJ/mol/rad)", ""]
        for k, o in orc.items():
            L.append(f"* {k}: Fourier fit residual {fmt(o['fit_residual_rms'])} kJ/mol; oracle force vs central-difference "
                     f"reference {fmt(o['oracle_force_vs_central_diff'])}")
            for wn, v in o["windows"].items():
                L.append(f"  * window {wn}: circulation {fmt(v['circ'][0])} [{fmt(v['circ'][1])}, {fmt(v['circ'][2])}], "
                         f"rms vs oracle force {fmt(v['rms_vs_oracle_force'][0])}, vs central difference {fmt(v['rms_vs_central_diff'][0])}")
    L += ["", "## psi: F rebuilt from one time window only (accumulator differences; median over seeds)", "",
          "| arm | window ps | e_F vs full marginal | e_F vs phi<0 conditional | min bin count |", "|---|---|---|---|---|"]
    for k in sorted(wpe):
        for wn, v in wpe[k].items():
            L.append(f"| {k} | {wn} | {fmt(v['eF'][0])} | {fmt(v['eFv'][0])} | {v['min_count']:.3g} |")
    L += ["", "## psi: walker fraction at phi > 0 per psi sector, a(psi) (median over seeds), vs equilibrium a_eq(psi)", ""]
    cols_h = [(k, h) for k in sorted(hid) for h in hid[k]]
    if cols_h:
        L += ["| psi sector (deg) | a_eq | " + " | ".join(f"{k} {h['window']}" for k, h in cols_h) + " |",
              "|---|---|" + "---|" * len(cols_h)]
        for i, (a0, b0) in enumerate(PSI_SECTORS):
            L.append(f"| [{a0},{b0}) | {cols_h[0][1]['rows'][i]['a_eq']:.3f} | " +
                     " | ".join(f"{h['rows'][i]['a'][0]:.3f}" for _, h in cols_h) + " |")
    open(os.path.join(OUT, "SCOREBOARD.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    if not a.no_figs:
        figures(runs, recs, refs)


def figures(runs, recs, refs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"v1:psi_abf": "#444444", "v2:psi_pabf": "#1f77b4", "v2:psi_oracle_c7eq": "#d62728", "v2:psi_oracle_eq": "#ff9896",
            "v2:psi_pabf_forget10": "#9467bd", "v1:phi_abf": "#444444", "v2:phi_pabf": "#1f77b4", "v2:phi_oracle_c7eq": "#d62728",
            "v2:psi_abf_long": "#444444", "v2:psi_pabf_long": "#1f77b4", "v2:psi_oracle_c7eq_long": "#d62728",
            "v2:psi_pabf_forget_long": "#9467bd",
            "v2:psi_pabf_u02": "#2ca02c", "v2:psi_pabf_u15": "#bcbd22", "v2:phi_pabf_u02": "#2ca02c", "v2:phi_pabf_u15": "#bcbd22"}
    target = None
    for k, r in runs.items():
        if r["meta"]["cv"] == "psi":
            rr = dict(data=r["data"], meta=r["meta"], t=r["t"]); A1.cond_distance(rr, refs)
            target = rr["ref_mass_phi_pos_uniform"]; break
    panels = [("psi", ["v1:psi_abf", "v2:psi_pabf", "v2:psi_oracle_c7eq", "v2:psi_oracle_eq", "v2:psi_pabf_forget10"], "fig_psi_audit.png"),
              ("phi", ["v1:phi_abf", "v2:phi_pabf", "v2:phi_oracle_c7eq"], "fig_phi_audit.png"),
              ("psi", ["v2:psi_abf_long", "v2:psi_pabf_long", "v2:psi_oracle_c7eq_long", "v2:psi_pabf_forget_long"], "fig_psi_long.png"),
              ("psi", ["v2:psi_pabf", "v2:psi_pabf_u02", "v2:psi_pabf_u15"], "fig_psi_fr.png"),
              ("phi", ["v2:phi_pabf", "v2:phi_pabf_u02", "v2:phi_pabf_u15"], "fig_phi_fr.png")]
    for cv, arms, fn in panels:
        arms = [x for x in arms if x in runs]
        if not arms:
            continue
        keys = [("eF", "e_F vs full marginal (kJ/mol)"), ("exi", "e_xi (instantaneous marginal)"),
                ("circ_app", "applied circulation (kJ/mol/rad)"), ("J", "net CV current (rad/ps/walker)")]
        if cv == "psi":
            keys.insert(2, ("mass_pos", "walker mass at phi > 0"))
        fig, ax = plt.subplots(1, len(keys), figsize=(3.6 * len(keys), 3.0))
        for j, (key, lab) in enumerate(keys):
            for k in arms:
                if key not in recs[k]:
                    continue
                t = runs[k]["t"]; X = recs[k][key]
                med = np.nanmedian(X, 1)
                ax[j].plot(t, med, color=cols.get(k, None), lw=1.4, label=k.split(":")[0] + " " + runs[k]["stage"])
                if X.shape[1] > 1:
                    ax[j].fill_between(t, np.nanpercentile(X, 25, 1), np.nanpercentile(X, 75, 1), color=cols.get(k, None), alpha=0.15, lw=0)
            ax[j].set_title(lab, fontsize=8); ax[j].set_xlabel("t (ps)", fontsize=8); ax[j].tick_params(labelsize=7)
            if key == "exi":
                ax[j].axhline(EXI_FLOOR, ls=":", color="k", lw=0.8)
            if key == "mass_pos" and target is not None:
                ax[j].axhline(target, ls=":", color="k", lw=0.8)
            if key in ("circ_app", "J"):
                ax[j].axhline(0, ls=":", color="k", lw=0.8)
            if key == "eF":
                ax[j].set_yscale("log")
        ax[0].legend(fontsize=6)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, fn), dpi=110); plt.close(fig)
        print("wrote", fn)


if __name__ == "__main__":
    main()
