#!/usr/bin/env python
"""Analysis of docs/ALANINE_PHI_MARGINAL.md: exact bias +- FR (O_*) and the forgetting ladder (L_*).

Writes results/alanine_marginal/analysis/{SCOREBOARD.md, summary.json, fig_*.png}.  Missing stages are skipped.

    python scripts/analyze_alanine_marginal.py [--root results/alanine_marginal] [--n-boot 10000]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from alanine.core1d_ala import marginal_reference_1d          # noqa: E402
from alanine.metrics_ala import build_masks, paired_bootstrap  # noqa: E402

M_MAX = 8
TV_POOL = 4                                   # 97 bins -> 24 cells of ~15 deg (docs/ALANINE_BURNIN.md)
WINDOWS = {"I[5,25]": (5, 25), "I[30,60]": (30, 60), "I[60,100]": (60, 100), "I[1,100]": (1, 100)}
O_ARMS = {"A": ("O_A0", "O_A1", "O_A2"), "B": ("O_B0", "O_B1", "O_B2")}
O_RATES = (0.0, 0.05, 0.15)
L_ARMS = ("L_abf", "L_fr", "L_abf_m10", "L_fr_m10", "L_abf_m20", "L_fr_m20")
R_ARMS = ("D_abf", "D_fr", "P00", "P01", "P10", "P11")                 # amendment A1: prescribed-bias replay
R_CONTRASTS = (("D_abf", "P00"), ("D_fr", "P11"), ("P00", "P10"), ("P00", "P01"), ("P10", "P11"), ("P00", "P11"),
               ("D_abf", "D_fr"))
L_CONTRASTS = (("L_abf", "L_fr"), ("L_abf", "L_abf_m10"), ("L_abf_m10", "L_fr_m10"), ("L_fr", "L_fr_m10"),
               ("L_abf", "L_fr_m10"), ("L_abf", "L_abf_m20"), ("L_abf_m20", "L_fr_m20"), ("L_fr", "L_fr_m20"),
               ("L_abf", "L_fr_m20"))


# ----------------------------------------------------------------------------- loading
def load(root, stage, method=None):
    mp = os.path.join(root, stage, "run_manifest.json")
    if not os.path.exists(mp):
        return None
    for e in json.load(open(mp)):
        if e.get("status") in ("ok", "skipped") and (method is None or e["method"] == method):
            d = np.load(e["path"], allow_pickle=True)
            out = {k: d[k] for k in d.files if k not in ("meta", "joint_hist", "acc_fs", "acc_cs", "applied_hist")}
            out["meta"] = json.loads(str(d["meta"]))
            out["stage"] = stage
            return out
    return None


def reference(path="results/alanine/reference/reference.npz"):
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    kT = float(meta["kT_kJ"])
    F1 = marginal_reference_1d(d["F"], kT, 0)
    pk = build_masks(F1, kT)
    n = F1.size
    grid = -np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n
    return dict(F=pk["F"], kT=kT, grid=grid, n=n, w_eq=pk["weights"]["equilibrium"], w_u=np.full(n, 1.0 / n))


# ----------------------------------------------------------------------------- metrics
def fourier(h, grid):
    """h (..., n) normalised histograms -> a_m (..., M_MAX) complex, m = 1..M_MAX."""
    m = np.arange(1, M_MAX + 1)
    return h @ np.exp(1j * np.outer(grid, m))


def pooled_q(a):
    """a (T, R, M) -> Q (T, M): unbiased |E a|^2 over seeds (within-seed noise removed)."""
    R = a.shape[1]
    s = a.sum(1)
    return (np.abs(s) ** 2 - (np.abs(a) ** 2).sum(1)).real / (R * (R - 1))


def pool_cells(h, k=TV_POOL):
    n = h.shape[-1]; nb = n // k
    idx = np.minimum(np.arange(n) // k, nb - 1)
    out = np.stack([h[..., idx == b].sum(-1) for b in range(nb)], -1)
    return out, np.bincount(idx).astype(float)


def tv24(h, N):
    p, sizes = pool_cells(h)
    q = sizes / sizes.sum()
    p = p / p.sum(-1, keepdims=True)
    floor = 0.5 * np.sqrt(2 * q * (1 - q) / (math.pi * N)).sum()
    return 0.5 * np.abs(p - q).sum(-1), float(floor)


def tv24_between(p1, p2):
    a, _ = pool_cells(p1); b, _ = pool_cells(p2)
    return 0.5 * np.abs(a / a.sum(-1, keepdims=True) - b / b.sum(-1, keepdims=True)).sum(-1)


def aligned_l2(F, Fref, w):
    ok = (w > 0) & np.isfinite(Fref)
    d = F[..., ok] - Fref[ok]
    ww = w[ok] / w[ok].sum()
    c = (d * ww).sum(-1, keepdims=True)
    return np.sqrt(((d - c) ** 2 * ww).sum(-1))


def integ(t, y, lo, hi):
    """Trapezoid integral of y (T, ...) over [lo, hi] on the save times t."""
    s = (t >= lo - 1e-9) & (t <= hi + 1e-9)
    tt = t[s]; yy = y[s]
    return ((yy[1:] + yy[:-1]) * 0.5 * np.diff(tt).reshape((-1,) + (1,) * (yy.ndim - 1))).sum(0)


def contrast(a, b, n_boot):
    r = paired_bootstrap(np.asarray(a, float), np.asarray(b, float), n_boot=n_boot)
    if r["n"] == 0:
        return dict(median=float("nan"), lo=float("nan"), hi=float("nan"), wins=0, n=0)
    return dict(median=100 * r["median"], lo=100 * r["lo"], hi=100 * r["hi"], wins=int(round(r["win_rate"] * r["n"])),
                n=r["n"])


def fmt(c):
    return f"{c['median']:+.1f} % [{c['lo']:+.1f}, {c['hi']:+.1f}] {c['wins']}/{c['n']}"


# ----------------------------------------------------------------------------- O: exact bias +- FR
def fit_rate(t, abar, se, t0=0.0, nse=5.0):
    """-slope of ln|abar| on [t0, t_res), t_res = first time |abar| < nse * se; returns (kappa, t_res, n_points)."""
    amp = np.abs(abar)
    s = t >= t0 - 1e-9
    bad = np.nonzero(s & (amp < nse * se))[0]
    t_res = float(t[bad[0]]) if bad.size else float(t[-1])
    use = s & (t < t_res - 1e-9) & (amp > 0)
    if use.sum() < 3:
        return float("nan"), t_res, int(use.sum())
    slope = np.polyfit(t[use], np.log(amp[use]), 1)[0]
    return float(-slope), t_res, int(use.sum())


def slow_rate(t, abar, delta, lo=1.0, hi=10.0):
    """Post hoc (amendment A1): -slope of ln|abar - delta| on [lo, hi] ps."""
    use = (t >= lo - 1e-9) & (t <= hi + 1e-9)
    y = np.abs(abar[use] - delta)
    if use.sum() < 3 or (y <= 0).any():
        return float("nan")
    return float(-np.polyfit(t[use], np.log(y), 1)[0])


def analyze_o(root, ref, n_boot, rng):
    res = {}
    for init, stages in O_ARMS.items():
        runs = [load(root, s) for s in stages]
        if runs[0] is None:
            continue
        base = runs[0]
        t = np.asarray(base["times"], float)
        N = int(base["meta"]["n_replicas"]); R = base["marg_hist"].shape[1]
        blk = dict(stages=list(stages), arms={}, R=R, N=N)
        A = {}
        for st, lam, r in zip(stages, O_RATES, runs):
            if r is None:
                continue
            if not np.array_equal(np.asarray(r["times"], float), t):
                raise SystemExit(f"{st}: save times differ from {stages[0]}")
            h = r["marg_hist"].astype(float)                    # (T, R, n)
            a = fourier(h, ref["grid"])                         # (T, R, M)
            tv, floor = tv24(h, N)
            A[st] = dict(a=a, tv=tv, lam=lam, run=r)
            blk["tv_floor"] = floor
        # resolvable window and rates from the no-FR arm's mode amplitudes, per mode
        a0 = A[stages[0]]["a"]
        for st, d in A.items():
            a = d["a"]
            abar = a.mean(1)
            se = np.sqrt(a.real.var(1, ddof=1) + a.imag.var(1, ddof=1)) / math.sqrt(R)
            Q = pooled_q(a)
            arm = dict(rate=d["lam"], kappa={}, t_res={}, Q_int={}, tv_at={},
                       events=int(np.asarray(d["run"]["total_events"]).sum()),
                       ess_age_min=float(np.min(d["run"]["ess_age"])),
                       clip=float(d["run"]["meta"]["clip_fraction"]))
            for m in range(1, 5):
                k, tr, npnt = fit_rate(t, abar[:, m - 1], se[:, m - 1])
                arm["kappa"][m] = k; arm["t_res"][m] = tr
            # post hoc (amendment A1): slow phase on [1, 10] ps after subtracting the arm's late plateau ([15, 20] ps)
            late = (t >= 15 - 1e-9) & (t <= 20 + 1e-9)
            delta = abar[late, 0].mean() if late.any() else 0.0
            arm["plateau_a1"] = [float(np.real(delta)), float(np.imag(delta)), float(abs(delta))]
            arm["kappa_slow1"] = slow_rate(t, abar[:, 0], delta)
            for tt in (1, 2, 3, 5, 10, 20):
                if t[-1] >= tt - 1e-9:
                    arm["tv_at"][tt] = float(np.median(d["tv"][np.argmin(np.abs(t - tt))]))
            d.update(abar=abar, se=se, Q=Q, E4=Q[:, :4].sum(1))
            blk["arms"][st] = arm
        # common resolvable window = the no-FR arm's mode-1 window; integrals and paired contrasts on it
        t_res = blk["arms"][stages[0]]["t_res"][1]
        blk["t_res1"] = t_res
        lo = 0.5 if init == "A" else 0.0
        hi_tv = 10.0 if init == "A" else max(t_res, 1.0)
        for st, d in A.items():
            arm = blk["arms"][st]
            arm["E4_int"] = float(integ(t, d["E4"], 0.0, t_res))
            arm["tv_int"] = float(np.median(integ(t, d["tv"], lo, hi_tv)))
            if st != stages[0]:
                lam = d["lam"]
                arm["dkappa1"] = arm["kappa"][1] - blk["arms"][stages[0]]["kappa"][1]
                arm["ratio_a1"] = {}
                for tt in (1, 2, 3):
                    i = np.argmin(np.abs(t - tt))
                    if t[i] < t_res:
                        arm["ratio_a1"][tt] = dict(obs=float(np.abs(d["abar"][i, 0]) / np.abs(A[stages[0]]["abar"][i, 0])),
                                                   pred=math.exp(-lam * tt), band=(math.exp(-2 * lam * tt), math.exp(-lam * tt / 2)))
                arm["tv_contrast"] = contrast(integ(t, A[stages[0]]["tv"], lo, hi_tv), integ(t, d["tv"], lo, hi_tv), n_boot)
                # seed bootstrap of the rate difference (resample seeds jointly in both arms)
                boots = []
                for _ in range(min(n_boot, 2000)):
                    ix = rng.integers(0, R, R)
                    b0 = A[stages[0]]["a"][:, ix, 0]; b1 = d["a"][:, ix, 0]
                    s0 = np.sqrt(b0.real.var(1, ddof=1) + b0.imag.var(1, ddof=1)) / math.sqrt(R)
                    s1 = np.sqrt(b1.real.var(1, ddof=1) + b1.imag.var(1, ddof=1)) / math.sqrt(R)
                    k0 = fit_rate(t[t < t_res], b0.mean(1)[t < t_res], s0[t < t_res], nse=0)[0]
                    k1 = fit_rate(t[t < t_res], b1.mean(1)[t < t_res], s1[t < t_res], nse=0)[0]
                    boots.append(k1 - k0)
                boots = np.asarray(boots)
                arm["dkappa1_ci"] = [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))]
                # post hoc: slow-phase rate difference, plateau-subtracted, seed bootstrap
                late = (t >= 15 - 1e-9) & (t <= 20 + 1e-9)
                arm["dkappa_slow1"] = arm["kappa_slow1"] - blk["arms"][stages[0]]["kappa_slow1"]
                bs = []
                for _ in range(min(n_boot, 2000)):
                    ix = rng.integers(0, R, R)
                    m0 = A[stages[0]]["a"][:, ix, 0].mean(1); m1 = d["a"][:, ix, 0].mean(1)
                    bs.append(slow_rate(t, m1, m1[late].mean()) - slow_rate(t, m0, m0[late].mean()))
                arm["dkappa_slow1_ci"] = [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
                # plateau ratio r = |delta_FR| / |delta_0| = kappa / (kappa + lambda) -> kappa = lambda r / (1 - r)
                r0 = blk["arms"][stages[0]]["plateau_a1"][2]
                rr = arm["plateau_a1"][2] / r0 if r0 > 0 else float("nan")
                arm["plateau_ratio"] = rr
                arm["kappa_from_plateau"] = lam * rr / (1 - rr) if 0 < rr < 1 else float("nan")
        blk["_A"] = A; blk["_t"] = t
        res[init] = blk
    return res


# ----------------------------------------------------------------------------- L: adaptive ladder
def analyze_l(root, ref, n_boot, arms=L_ARMS, contrasts=L_CONTRASTS):
    runs = {s: load(root, s) for s in arms}
    runs = {s: r for s, r in runs.items() if r is not None}
    if not runs:
        return None
    out = dict(arms={}, contrasts={})
    D = {}
    for s, r in runs.items():
        t = np.asarray(r["times"], float)
        N = int(r["meta"]["n_replicas"])
        h = r["marg_hist"].astype(float)                                   # (T, R, n)
        pmf = np.asarray(r["pmf"], float)                                  # (T, R, n)
        steps = np.asarray(r["steps"], float)
        ramp = np.minimum(1.0, steps / max(int(r["meta"]["abf_warmup_steps"]), 1))
        eF = aligned_l2(pmf, ref["F"], ref["w_eq"])                         # (T, R)
        eFu = aligned_l2(pmf, ref["F"], ref["w_u"])
        tv, floor = tv24(h, N)
        # equilibrium of the applied bias, on the 97 bins: exp(-(F_ref - r F_t)/kT)
        Fr = np.where(np.isfinite(ref["F"]), ref["F"], np.inf)
        Bt = np.asarray(r["bias_pmf"], float) if "bias_pmf" in r else ramp[:, None, None] * pmf   # applied potential
        lw = -(Fr[None, None] - Bt) / ref["kT"]
        lw = lw - np.max(np.where(np.isfinite(lw), lw, -np.inf), -1, keepdims=True)
        peq = np.where(np.isfinite(lw), np.exp(lw), 0.0); peq /= peq.sum(-1, keepdims=True)
        u = np.full(ref["n"], 1.0 / ref["n"])
        rr = h - peq; bb = peq - u
        dec = dict(r2=(rr ** 2).sum(-1), b2=(bb ** 2).sum(-1), cross=2 * (rr * bb).sum(-1), tot=((h - u) ** 2).sum(-1))
        E_relax = tv24_between(h, peq); E_bias = tv24_between(peq, np.broadcast_to(u, peq.shape))
        a = fourier(h, ref["grid"])
        ev = np.asarray(r["events_cum"], float)[-1]
        n_opp = max(int(r["meta"]["n_steps"]) // int(r["meta"]["fr_every"]), 1)
        D[s] = dict(t=t, eF=eF, eFu=eFu, tv=tv, dec=dec, E_relax=E_relax, E_bias=E_bias, a=a,
                    Q=pooled_q(a), trust=np.asarray(r["trust_frac"], float))
        arm = dict(method=r["meta"]["method"], forget=float(r["meta"].get("abf_forget_rate", 0.0)), tv_floor=floor,
                   eF_100=float(np.median(eF[-1])), eFu_100=float(np.median(eFu[-1])), tv_100=float(np.median(tv[-1])),
                   I_F=float(np.median(integ(t, eF, 1, 100))), I_Fu=float(np.median(integ(t, eFu, 1, 100))),
                   ess_age_min=float(np.min(np.asarray(r["ess_age"])[t >= min(5.0, t[-1] / 2)])),
                   events_per_opp=float(np.median(ev) / n_opp), clip=float(r["meta"]["clip_fraction"]),
                   trust_min_after5=float(np.min(D[s]["trust"][t >= min(5.0, t[-1] / 2)])))
        for w, (lo, hi) in WINDOWS.items():
            arm[f"tv_{w}"] = float(np.median(integ(t, tv, lo, hi)))
            for k in ("r2", "b2", "cross", "tot"):
                arm[f"{k}_{w}"] = float(np.median(integ(t, dec[k], lo, hi)))
            arm[f"Erelax_{w}"] = float(np.median(integ(t, E_relax, lo, hi)))
            arm[f"Ebias_{w}"] = float(np.median(integ(t, E_bias, lo, hi)))
        out["arms"][s] = arm
    for a_, b_ in contrasts:
        if a_ in D and b_ in D:
            A, B = D[a_], D[b_]
            t = A["t"]
            c = {}
            c["I_F[1,100]"] = contrast(integ(t, A["eF"], 1, 100), integ(t, B["eF"], 1, 100), n_boot)
            c["e_F(100)"] = contrast(A["eF"][-1], B["eF"][-1], n_boot)
            c["I_Fu[1,100]"] = contrast(integ(t, A["eFu"], 1, 100), integ(t, B["eFu"], 1, 100), n_boot)
            c["e_Fu(100)"] = contrast(A["eFu"][-1], B["eFu"][-1], n_boot)
            for w, (lo, hi) in WINDOWS.items():
                c[f"TV {w}"] = contrast(integ(t, A["tv"], lo, hi), integ(t, B["tv"], lo, hi), n_boot)
            lo, hi = WINDOWS["I[30,60]"]
            c["E_bias I[30,60]"] = contrast(integ(t, A["E_bias"], lo, hi), integ(t, B["E_bias"], lo, hi), n_boot)
            c["E_relax I[30,60]"] = contrast(integ(t, A["E_relax"], lo, hi), integ(t, B["E_relax"], lo, hi), n_boot)
            out["contrasts"][f"{b_} vs {a_}"] = c
    out["_D"] = D
    return out


# ----------------------------------------------------------------------------- verdicts
def verdicts(O, L):
    v = {}
    if O and "B" in O:
        B = O["B"]["arms"]; k0 = B.get("O_B0", {}).get("kappa", {}).get(1, float("nan"))
        v["PB1 kappa1 (O_B0) > 0.2 /ps"] = dict(value=k0, holds=bool(k0 > 0.2))
        for st, band in (("O_B1", (0.025, 0.10)), ("O_B2", (0.075, 0.30))):
            if st in B:
                dk = B[st]["dkappa1"]
                v[f"PB2 dkappa1 {st} in {band}"] = dict(value=dk, ci=B[st]["dkappa1_ci"], holds=bool(band[0] <= dk <= band[1]))
        if all(s in B for s in O_ARMS["B"]):
            e = [B[s]["E4_int"] for s in O_ARMS["B"]]
            v["PB3 E4 integral O_B2 < O_B1 < O_B0"] = dict(value=e, holds=bool(e[2] < e[1] < e[0]))
        v["D1 kappa1 >= 0.5 /ps (replay not built)"] = dict(value=k0, holds=bool(k0 >= 0.5))
        # stride rule: fraction of a bias-induced deviation removed by FR, continuous vs every 0.5 ps, modes 1-4
        lam, Dl = 0.05, 0.5
        st = {}
        for m in range(1, 5):
            k = B.get("O_B0", {}).get("kappa", {}).get(m, float("nan"))
            cont = lam / (k + lam)
            disc = 1 - (1 - math.exp(-k * Dl)) / (1 - math.exp(-(k + lam) * Dl)) if k == k else float("nan")
            st[m] = dict(kappa=k, removed_continuous=cont, removed_every_0p5ps=disc, diff_pp=100 * (cont - disc))
        v["stride rule (add a 0.1 ps arm if any diff > 5 pp)"] = dict(value=st, holds=bool(
            any(abs(x["diff_pp"]) > 5 for x in st.values() if x["diff_pp"] == x["diff_pp"])))
    if O and "A" in O:
        A = O["A"]["arms"]
        if "O_A0" in A and 5 in A["O_A0"]["tv_at"]:
            v["PA1 TV24(5 ps) O_A0 <= 0.08"] = dict(value=A["O_A0"]["tv_at"][5], holds=bool(A["O_A0"]["tv_at"][5] <= 0.08))
        if "O_A1" in A:
            c = A["O_A1"]["tv_contrast"]
            v["PA2 O_A1 vs O_A0 dI TV[0.5,10] in [-15, 0] %"] = dict(value=c, holds=bool(-15 <= c["median"] <= 0))
        if "O_A1" in A and "O_A2" in A:
            v["PA2b O_A2 below O_A1"] = dict(value=[A["O_A1"]["tv_contrast"]["median"], A["O_A2"]["tv_contrast"]["median"]],
                                             holds=bool(A["O_A2"]["tv_contrast"]["median"] < A["O_A1"]["tv_contrast"]["median"]))
    if L:
        C, Ar = L["contrasts"], L["arms"]
        c = C.get("L_fr vs L_abf")
        if c:
            v["PL0 replication"] = dict(value=[c["I_F[1,100]"], c["TV I[30,60]"]],
                                        holds=bool(-18 <= c["I_F[1,100]"]["median"] <= -6 and c["TV I[30,60]"]["median"] > 10))
        if "L_abf" in Ar and "L_fr" in Ar:
            a, f = Ar["L_abf"], Ar["L_fr"]
            v["PL1 cross<0 (ABF), b2 FR > ABF, r2 FR < ABF over [30,60]"] = dict(
                value=dict(cross_abf=a["cross_I[30,60]"], b2=[a["b2_I[30,60]"], f["b2_I[30,60]"]],
                           r2=[a["r2_I[30,60]"], f["r2_I[30,60]"]]),
                holds=bool(a["cross_I[30,60]"] < 0 and f["b2_I[30,60]"] > a["b2_I[30,60]"] and f["r2_I[30,60]"] < a["r2_I[30,60]"]))
        for tau in ("m10", "m20"):
            c2 = C.get(f"L_fr_{tau} vs L_abf_{tau}")
            if c2:
                x = c2["TV I[30,60]"]
                pl2 = bool(x["median"] <= -10 and x["hi"] < 0)
                v[f"PL2 ({tau}) FR flattens: dI TV[30,60] <= -10 %, CI < 0"] = dict(value=x, holds=pl2)
                if f"L_fr_{tau}" in Ar and "L_fr" in Ar:
                    v[f"PL3 ({tau}) e_F(100) forget-FR >= cumulative FR"] = dict(
                        value=[Ar[f"L_fr_{tau}"]["eF_100"], Ar["L_fr"]["eF_100"]],
                        holds=bool(Ar[f"L_fr_{tau}"]["eF_100"] >= Ar["L_fr"]["eF_100"]))
                c3 = C.get(f"L_fr_{tau} vs L_abf")
                if c3 and f"L_fr_{tau}" in Ar:
                    ok = pl2 and c3["I_F[1,100]"]["median"] <= 5 and Ar[f"L_fr_{tau}"]["ess_age_min"] >= 0.3
                    v[f"SUCCESS ({tau}) forgetting restores FR's marginal gain without accuracy loss"] = dict(
                        value=dict(PL2=pl2, dI_F_vs_cum_ABF=c3["I_F[1,100]"], ess=Ar[f"L_fr_{tau}"]["ess_age_min"]), holds=bool(ok))
    return v


def verdicts_replay(Rp):
    v = {}
    if not Rp:
        return v
    C = Rp["contrasts"]
    for x, y in (("P00", "D_abf"), ("P11", "D_fr")):
        c = C.get(f"{x} vs {y}")
        if c:
            v[f"R0 {x} vs {y}: |dI TV[1,100]| <= 3 % and |dI_F[1,100]| <= 3 %"] = dict(
                value=[c["TV I[1,100]"], c["I_F[1,100]"]],
                holds=bool(abs(c["TV I[1,100]"]["median"]) <= 3 and abs(c["I_F[1,100]"]["median"]) <= 3))
    c1 = C.get("P10 vs P00"); c2 = C.get("P01 vs P00")
    if c1:
        v["R1 P10 vs P00: dI TV[30,60] > +15 %"] = dict(value=c1["TV I[30,60]"], holds=bool(c1["TV I[30,60]"]["median"] > 15))
    if c2:
        r2 = c2["TV I[30,60]"]["median"]
        v["R2 P01 vs P00: dI TV[30,60] <= 0 and |R2| < |R1|"] = dict(
            value=[c2["TV I[30,60]"], c1["TV I[30,60]"] if c1 else None],
            holds=bool(r2 <= 0 and (c1 is None or abs(r2) < abs(c1["TV I[30,60]"]["median"]))))
        v["R3 P01 vs P00: dI TV[5,25] < 0"] = dict(value=c2["TV I[5,25]"], holds=bool(c2["TV I[5,25]"]["median"] < 0))
        x = c2["I_F[1,100]"]
        v["R4 P01 vs P00: passive dI_F[1,100] < 0, CI < 0"] = dict(value=x, holds=bool(x["median"] < 0 and x["hi"] < 0))
    return v


# ----------------------------------------------------------------------------- figures
def figures(O, L, out, Rp=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {0.0: "#2f6db3", 0.05: "#d9622b", 0.15: "#7a3fb0"}
    if O:
        fig, ax = plt.subplots(len(O), 3, figsize=(15, 4.2 * len(O)), squeeze=False)
        for row, (init, blk) in enumerate(sorted(O.items())):
            t = blk["_t"]; A = blk["_A"]
            for st, d in A.items():
                lam = d["lam"]; c = col[lam]
                ax[row, 0].semilogy(t, np.abs(d["abar"][:, 0]), color=c, label=f"{st} (FR {lam:g})")
                ax[row, 0].fill_between(t, np.maximum(np.abs(d["abar"][:, 0]) - 2 * d["se"][:, 0], 1e-4),
                                        np.abs(d["abar"][:, 0]) + 2 * d["se"][:, 0], color=c, alpha=0.15, lw=0)
                ax[row, 1].semilogy(t, np.maximum(d["E4"], 1e-7), color=c, label=st)
                ax[row, 2].plot(t, np.median(d["tv"], 1), color=c, label=st)
                if lam > 0:
                    base = A[blk["stages"][0]]
                    ax[row, 0].semilogy(t, np.abs(base["abar"][:, 0]) * np.exp(-lam * 0.5 * np.floor(t / 0.5 + 1e-9)),
                                        color=c, ls=":", lw=1)
            ax[row, 0].axvline(blk["t_res1"], color="grey", lw=0.8, ls="--")
            ax[row, 0].set_title(f"init {init}: |mean a1| (dotted: no-FR x exp(-lambda t))")
            ax[row, 1].set_title("seed-pooled low-mode error E4 = sum_{m<=4} Q_m")
            ax[row, 2].axhline(blk.get("tv_floor", np.nan), color="grey", ls=":", lw=1)
            ax[row, 2].set_title("TV to uniform, 24 cells (median over seeds)")
            for k in range(3):
                ax[row, k].set_xlabel("t (ps)"); ax[row, k].legend(fontsize=8)
            if init == "B":
                for k in range(2):
                    ax[row, k].set_xlim(0, min(t[-1], 3 * max(blk["t_res1"], 1)))
            else:
                for k in range(3):
                    ax[row, k].set_xlim(0, 12)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig_oracle.png"), dpi=130); plt.close(fig)
    if L:
        D = L["_D"]
        lc = {"L_abf": ("#2f6db3", "-"), "L_fr": ("#d9622b", "-"), "L_abf_m10": ("#2f6db3", "--"),
              "L_fr_m10": ("#d9622b", "--"), "L_abf_m20": ("#2f6db3", ":"), "L_fr_m20": ("#d9622b", ":")}
        fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
        for s, d in D.items():
            c, ls = lc[s]; t = d["t"]
            ax[0, 0].semilogy(t, np.median(d["tv"], 1), color=c, ls=ls, label=s)
            ax[0, 1].semilogy(t, np.median(d["eF"], 1), color=c, ls=ls, label=s)
            ax[0, 2].semilogy(t, np.median(d["eFu"], 1), color=c, ls=ls, label=s)
            ax[1, 0].semilogy(t, np.median(d["E_bias"], 1), color=c, ls=ls, label=s)
            ax[1, 1].semilogy(t, np.median(d["E_relax"], 1), color=c, ls=ls, label=s)
            ax[1, 2].plot(t, np.median(d["dec"]["cross"], 1) * 1e3, color=c, ls=ls, label=s)
        titles = ["TV walkers vs uniform (24 cells)", "e_F equilibrium-weighted (kJ/mol)", "e_F uniform-weighted (kJ/mol)",
                  "TV bias equilibrium vs uniform", "TV walkers vs bias equilibrium", "2<r, b> x 1e3 (97 bins)"]
        for k, a_ in enumerate(ax.flat):
            a_.set_title(titles[k]); a_.set_xlabel("t (ps)"); a_.legend(fontsize=7); a_.set_xlim(1, 100)
        ax[1, 2].axhline(0, color="grey", lw=0.8)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig_ladder.png"), dpi=130); plt.close(fig)
    if Rp:
        D = Rp["_D"]
        lc = {"D_abf": ("#2f6db3", "-"), "D_fr": ("#d9622b", "-"), "P00": ("#2f6db3", "--"), "P01": ("#d9622b", "--"),
              "P10": ("#6a9f3a", "-"), "P11": ("#7a3fb0", "--")}
        fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
        for s, d in D.items():
            c, ls = lc[s]; t = d["t"]
            ax[0, 0].semilogy(t, np.median(d["tv"], 1), color=c, ls=ls, label=s)
            ax[0, 1].semilogy(t, np.median(d["eF"], 1), color=c, ls=ls, label=s)
            ax[0, 2].semilogy(t, np.median(d["eFu"], 1), color=c, ls=ls, label=s)
            ax[1, 0].semilogy(t, np.median(d["E_bias"], 1), color=c, ls=ls, label=s)
            ax[1, 1].semilogy(t, np.median(d["E_relax"], 1), color=c, ls=ls, label=s)
            ax[1, 2].plot(t, np.median(d["dec"]["cross"], 1) * 1e3, color=c, ls=ls, label=s)
        titles = ["TV walkers vs uniform (24 cells)", "e_F (passive in P**), equilibrium weight", "e_F uniform weight",
                  "TV applied-bias equilibrium vs uniform", "TV walkers vs applied-bias equilibrium", "2<r, b> x 1e3"]
        for k, a_ in enumerate(ax.flat):
            a_.set_title(titles[k]); a_.set_xlabel("t (ps)"); a_.legend(fontsize=7); a_.set_xlim(1, 100)
        ax[1, 2].axhline(0, color="grey", lw=0.8)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig_replay.png"), dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------- report
def strip(x):
    if isinstance(x, dict):
        return {str(k): strip(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [strip(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def set_tables(title, S):
    lines = [f"## {title}", "",
             "| arm | memory eta | I_F | e_F(100) | I_F^u | e_F^u(100) | TV I[5,25] | TV I[30,60] | TV I[60,100] | TV(100) | "
             "E_bias I[30,60] | E_relax I[30,60] | 2<r,b> I[30,60] | ESS min | ev/opp | trust min |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, a in S["arms"].items():
        lines.append(f"| {s} | {a['forget']:g} | {a['I_F']:.2f} | {a['eF_100']:.3f} | {a['I_Fu']:.2f} | {a['eFu_100']:.3f} | "
                     f"{a['tv_I[5,25]']:.3f} | {a['tv_I[30,60]']:.3f} | {a['tv_I[60,100]']:.3f} | {a['tv_100']:.3f} | "
                     f"{a['Ebias_I[30,60]']:.3f} | {a['Erelax_I[30,60]']:.3f} | {a['cross_I[30,60]']:.2e} | "
                     f"{a['ess_age_min']:.2f} | {a['events_per_opp']:.1f} | {a['trust_min_after5']:.2f} |")
    lines += ["", "| contrast | I_F[1,100] | e_F(100) | I_F^u[1,100] | TV I[5,25] | TV I[30,60] | TV I[60,100] | TV I[1,100] | "
              "E_bias I[30,60] | E_relax I[30,60] |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in S["contrasts"].items():
        lines.append(f"| {k} | {fmt(c['I_F[1,100]'])} | {fmt(c['e_F(100)'])} | {fmt(c['I_Fu[1,100]'])} | "
                     f"{fmt(c['TV I[5,25]'])} | {fmt(c['TV I[30,60]'])} | {fmt(c['TV I[60,100]'])} | {fmt(c['TV I[1,100]'])} | "
                     f"{fmt(c['E_bias I[30,60]'])} | {fmt(c['E_relax I[30,60]'])} |")
    return lines + [""]


def report(O, L, V, out, Rp=None):
    lines = ["# Alanine phi marginal study: scoreboard", "",
             "Generated by `scripts/analyze_alanine_marginal.py` (design: docs/ALANINE_PHI_MARGINAL.md). Medians over "
             "seeds unless stated; paired change = per-seed (b - a)/a, median [BCa 95 %] wins/n (win = b lower).", ""]
    if O:
        for init, blk in sorted(O.items()):
            lines += [f"## Exact bias +- FR, init {init} ({blk['R']} seeds x {blk['N']} walkers); mode-1 resolvable window "
                      f"[0, {blk['t_res1']:.2f}] ps; TV floor {blk.get('tv_floor', float('nan')):.3f}", "",
                      "| arm | FR rate | kappa_1 | kappa_2 | kappa_3 | kappa_4 (/ps) | dkappa_1 vs no FR [95 %] | int E4 | "
                      "TV at 1 / 2 / 5 / 10 ps | dI TV vs no FR | events | ESS min | clip |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for st, a in blk["arms"].items():
                k = a["kappa"]
                dk = (f"{a['dkappa1']:+.3f} [{a['dkappa1_ci'][0]:+.3f}, {a['dkappa1_ci'][1]:+.3f}]" if "dkappa1" in a else "")
                tvs = " / ".join(f"{a['tv_at'].get(x, float('nan')):.3f}" for x in (1, 2, 5, 10))
                lines.append(f"| {st} | {a['rate']:g} | {k[1]:.3f} | {k[2]:.3f} | {k[3]:.3f} | {k[4]:.3f} | {dk} | "
                             f"{a['E4_int']:.3e} | {tvs} | {fmt(a['tv_contrast']) if 'tv_contrast' in a else ''} | "
                             f"{a['events']} | {a['ess_age_min']:.2f} | {a['clip']:.1e} |")
            for st, a in blk["arms"].items():
                ph = (f"; post hoc slow phase [1, 10] ps minus plateau: kappa_slow = {a['kappa_slow1']:.3f} /ps"
                      + (f", dkappa_slow = {a['dkappa_slow1']:+.3f} [{a['dkappa_slow1_ci'][0]:+.3f}, {a['dkappa_slow1_ci'][1]:+.3f}]"
                         f", plateau ratio {a['plateau_ratio']:.3f} -> kappa {a['kappa_from_plateau']:.3f} /ps" if "dkappa_slow1" in a else ""))
                lines.append(f"* {st}: plateau a1 [15, 20] ps = {a['plateau_a1'][0]:+.4f}{a['plateau_a1'][1]:+.4f}i "
                             f"(|.| {a['plateau_a1'][2]:.4f}){ph}")
                for tt, r in a.get("ratio_a1", {}).items():
                    lines.append(f"* {st}: |a1| ratio to no FR at {tt} ps = {r['obs']:.3f} (exp(-lambda t) = {r['pred']:.3f}, "
                                 f"band [{r['band'][0]:.3f}, {r['band'][1]:.3f}])")
            lines.append("")
    if L:
        lines += ["## Adaptive ABF +- FR, cumulative vs forgetting estimator", "",
                  "| arm | memory eta | I_F | e_F(100) | I_F^u | e_F^u(100) | TV I[5,25] | TV I[30,60] | TV I[60,100] | TV(100) | "
                  "E_bias I[30,60] | E_relax I[30,60] | 2<r,b> I[30,60] | ESS min | ev/opp | trust min |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for s, a in L["arms"].items():
            lines.append(f"| {s} | {a['forget']:g} | {a['I_F']:.2f} | {a['eF_100']:.3f} | {a['I_Fu']:.2f} | {a['eFu_100']:.3f} | "
                         f"{a['tv_I[5,25]']:.3f} | {a['tv_I[30,60]']:.3f} | {a['tv_I[60,100]']:.3f} | {a['tv_100']:.3f} | "
                         f"{a['Ebias_I[30,60]']:.3f} | {a['Erelax_I[30,60]']:.3f} | {a['cross_I[30,60]']:.2e} | "
                         f"{a['ess_age_min']:.2f} | {a['events_per_opp']:.1f} | {a['trust_min_after5']:.2f} |")
        lines += ["", "| contrast | I_F[1,100] | e_F(100) | I_F^u[1,100] | TV I[5,25] | TV I[30,60] | TV I[60,100] | TV I[1,100] | "
                  "E_bias I[30,60] | E_relax I[30,60] |", "|---|---|---|---|---|---|---|---|---|---|"]
        for k, c in L["contrasts"].items():
            lines.append(f"| {k} | {fmt(c['I_F[1,100]'])} | {fmt(c['e_F(100)'])} | {fmt(c['I_Fu[1,100]'])} | "
                         f"{fmt(c['TV I[5,25]'])} | {fmt(c['TV I[30,60]'])} | {fmt(c['TV I[60,100]'])} | {fmt(c['TV I[1,100]'])} | "
                         f"{fmt(c['E_bias I[30,60]'])} | {fmt(c['E_relax I[30,60]'])} |")
        lines.append("")
    if Rp:
        lines += set_tables("Prescribed-bias replay (amendment A1; P** e_F = passive estimate, E_bias from the replayed field)", Rp)
    lines += ["## Frozen predictions", ""]
    for k, x in V.items():
        lines.append(f"* **{k}**: {'holds' if x['holds'] else 'FAILS'} ({json.dumps(strip(x['value']), default=float)[:300]})")
    open(os.path.join(out, "SCOREBOARD.md"), "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/alanine_marginal")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    out = os.path.join(a.root, "analysis"); os.makedirs(out, exist_ok=True)
    ref = reference()
    rng = np.random.default_rng(20261209)
    O = analyze_o(a.root, ref, a.n_boot, rng)
    L = analyze_l(a.root, ref, a.n_boot)
    Rp = analyze_l(a.root, ref, a.n_boot, arms=R_ARMS, contrasts=R_CONTRASTS)
    V = verdicts(O, L)
    V.update(verdicts_replay(Rp))
    figures(O, L, out, Rp)
    report(O, L, V, out, Rp)
    json.dump(strip(dict(oracle=O, ladder=L, replay=Rp, verdicts=V)), open(os.path.join(out, "summary.json"), "w"),
              indent=1, default=float)
    print(open(os.path.join(out, "SCOREBOARD.md")).read())


if __name__ == "__main__":
    main()
