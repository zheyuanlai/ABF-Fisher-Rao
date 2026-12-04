#!/usr/bin/env python
"""Score one block of the BAOAB WCA campaign against the exact (Metropolis) reference.

    python scripts/wca_baoab/analyze_arms.py --block primary_g1_K256 [--workers 16] [--arms abf,bd,smc]

Read-out: the accepted one (wca_numba.score_accumulators through wca_baoab_numba.score): e_F(t) = L2 error of the
free energy on the eval window [-0.1, 1.1] after alignment, own e_F' of the histogram.  Per seed and arm:
  I_F      = int_0^T e_F dt (accepted integral, trapezoid over the saves),
  I_post   = int_{t_reset}^T e_F dt (after the reported-estimator reset; excludes the warm-up transient),
  I_late   = int_{T/2}^T e_F dt,
  e_F(T), e_F'(T),
plus genealogy, turnover, establishment and transport diagnostics.  Contrasts are paired per seed (all arms of a
seed share initial state and noise): median % change, 10000-resample bootstrap CI of the median, wins.
Pooled long-run limits: the final accumulators of all seeds pooled per arm, D vs exact Gibbs and vs the pooled ABF
(the stationary tilt), with the 2026-10-09 debiased statistic.
"""
import argparse
import glob
import json

from common import CEN, NB, OUT, boot_median, mc_reference, np, os

import analyze_wca_validation as A

EVAL = (CEN >= -0.1) & (CEN <= 1.1)
COARSE = 12                                       # 0.1-wide bins of the eval window
CMAP = np.zeros((NB, COARSE))                     # fine bin -> coarse bin (bins outside the window: none)
CMAP[np.where(EVAL)[0], np.clip(np.floor((CEN[EVAL] + 0.1) / 0.1).astype(int), 0, COARSE - 1)] = 1.0


def establishment(zh, times, N):
    """zh: (saves, 160) walker counts.  TV distance of the eval-window marginal (12 coarse bins) to uniform, and
    the first time from which every coarse bin keeps at least half its uniform share."""
    w = np.asarray(zh, dtype=float)[:, :NB] @ CMAP
    p = w / np.maximum(w.sum(1, keepdims=True), 1.0)
    tv = 0.5 * np.abs(p - 1.0 / COARSE).sum(1)
    ok = (p >= 0.5 / COARSE).all(1)
    t_est = np.nan
    for k in range(len(times)):
        if ok[k:].mean() >= 0.9 and ok[k]:
            t_est = float(times[k])
            break
    return tv, t_est, float(w.sum(1).mean() / N)


def score_seed(args):
    path, arms_want = args
    import wca_baoab_numba as wb
    ref, _ = mc_reference()
    res = wb.load_result(path)
    meta = json.loads(str(res["meta_json"]))
    t = np.asarray(res["times"])
    T = float(t[-1])
    t_reset = float(res["cfg"]["estimator_burn_in_time"])
    out = {}
    sim = None
    for a, arm in enumerate(res["arms"]):
        if arms_want and arm not in arms_want:
            continue
        nb = int(res["arm_nbins"][a])
        if sim is None:
            sim = wb.readout_sim(res["cfg"], nb)
        sc = wb.score(res, arm, ref, sim=sim)
        e = np.asarray(sc["l2_f_t"])
        win = lambda lo: float(np.trapezoid(e[t >= lo - 1e-9], t[t >= lo - 1e-9]))
        tv, t_est, in_win = establishment(np.asarray(res["z_hist"])[a], t, res["N"])
        sel = int(res["arm_kind"][a]) in (1, 2)
        out[arm] = dict(
            I_F=float(sc["integrated_l2_f"]), I_post=win(t_reset), I_late=win(0.5 * T), e_F=float(sc["l2_f"]), e_Fp=float(sc["l2_fp"]),
            e_t=e.tolist(), ep_t=np.asarray(sc["l2_fp_t"]).tolist(),
            repl=float(res["repl_cumulative"][a, -1]), n_opp=float(res["n_opportunities"][a]),
            min_ess_w=float(res["min_ancestor_ess_window"][a]) / res["N"] if sel else np.nan,
            ess_run=float(res["ancestor_ess"][a, -1]) / res["N"] if sel else np.nan,
            wmax=float(np.nanmax(res["max_ancestor_frac"][a])) if sel else np.nan,
            cap_bind=float(res["n_cap_binding"][a]), crossings=float(res["n_c2s"][a, -1] + res["n_s2c"][a, -1]) / (res["N"] * T),
            clip=float(res["bias_clip_fraction"][a]), tv_mean=float(np.trapezoid(tv, t) / T), tv_t=tv.tolist(), t_est=t_est,
            frac_in_window=in_win, frac_stretched=float(np.mean(res["frac_regions"][a][:, 2])),
            nonfinite=int(res["nonfinite"][a]), p2=float(res["p2_mean"][a]),
            M=np.asarray(res["M_rep"])[a, -1, :NB].tolist(), C=np.asarray(res["C_rep"])[a, -1, :NB].tolist())
    return int(res["seed"]), t.tolist(), out, meta["wall_s"] / len(res["arms"])


class Pool:
    def __init__(self, label, M, C):
        self.label, self.n = label, len(M)
        self.Ms, self.Cs = np.asarray(M), np.asarray(C)
        self.kind = "mf"
        self.F = self.boot(np.arange(self.n))
        loo = np.array([self.boot(np.delete(np.arange(self.n), i)) for i in range(self.n)])
        self.se = np.sqrt((self.n - 1) / self.n * ((loo - loo.mean(0)) ** 2).sum(0))

    def boot(self, idx):
        return A.F_mf(self.Ms[idx].sum(0), self.Cs[idx].sum(0))


def contrast(x, y, seed):
    d = 100.0 * (np.asarray(x) / np.asarray(y) - 1.0)
    m, lo, hi = boot_median(d, seed)
    return dict(median=m, lo=lo, hi=hi, wins=int((d < 0).sum()), n=len(d))


def rule(c, margin):
    if c["hi"] < 0:
        return "BENEFICIAL"
    if c["lo"] > 0:
        return "HARMFUL"
    if c["lo"] >= -margin and c["hi"] <= margin:
        return "NEUTRAL"
    return "INCONCLUSIVE"


def fmt(c):
    return f"{c['median']:+.1f} % [{c['lo']:+.1f}, {c['hi']:+.1f}] ({c['wins']}/{c['n']})"


def analyze(block, workers=16, arms_want=None, base="abf", quiet=False, pairs=None):
    d = os.path.join(OUT, block)
    files = sorted(f for f in glob.glob(os.path.join(d, "raw", "s*.npz")) if ".tmp." not in f)
    assert files, f"no result in {d}"
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(min(workers, len(files))) as ex:
        rows = list(ex.map(score_seed, [(f, arms_want) for f in files]))
    rows.sort(key=lambda r: r[0])
    seeds = [r[0] for r in rows]
    times = np.array(rows[0][1])
    arms = list(rows[0][2])
    R = {arm: [r[2][arm] for r in rows] for arm in arms}
    keys = ("I_F", "I_post", "I_late", "e_F", "e_Fp", "repl", "min_ess_w", "ess_run", "wmax", "crossings", "clip", "tv_mean",
            "t_est", "frac_stretched", "cap_bind", "p2")
    S = dict(block=block, seeds=[seeds[0], seeds[-1]], n_seeds=len(seeds), arms=arms, times=times.tolist(),
             wall_s_per_arm=float(np.median([r[3] for r in rows])),
             nonfinite={arm: int(sum(x["nonfinite"] != 0 for x in R[arm])) for arm in arms})
    S["medians"] = {arm: {k: float(np.nanmedian([x[k] for x in R[arm]])) for k in keys} for arm in arms}
    S["median_curves"] = {arm: np.median(np.array([x["e_t"] for x in R[arm]]), 0).tolist() for arm in arms}
    S["q25_curves"] = {arm: np.quantile(np.array([x["e_t"] for x in R[arm]]), 0.25, 0).tolist() for arm in arms}
    S["q75_curves"] = {arm: np.quantile(np.array([x["e_t"] for x in R[arm]]), 0.75, 0).tolist() for arm in arms}
    S["median_tv"] = {arm: np.median(np.array([x["tv_t"] for x in R[arm]]), 0).tolist() for arm in arms}
    C = {}
    for i, arm in enumerate(arms):
        if arm == base:
            continue
        for j, k in enumerate(("I_F", "I_post", "I_late", "e_F", "e_Fp", "tv_mean")):
            C[f"{arm}_vs_{base}_{k}"] = contrast([x[k] for x in R[arm]], [x[k] for x in R[base]], 20261204 + 100 * i + j)
    for i, (x, y) in enumerate(pairs or []):
        if x in R and y in R:
            for j, k in enumerate(("I_F", "I_post", "I_late", "e_F", "e_Fp", "tv_mean")):
                C[f"{x}_vs_{y}_{k}"] = contrast([v[k] for v in R[x]], [v[k] for v in R[y]], 20270000 + 100 * i + j)
    S["contrasts"] = C
    S["verdicts"] = {arm: dict(I_F=rule(C[f"{arm}_vs_{base}_I_F"], 10.0), e_F=rule(C[f"{arm}_vs_{base}_e_F"], 25.0),
                               I_post=rule(C[f"{arm}_vs_{base}_I_post"], 10.0), I_late=rule(C[f"{arm}_vs_{base}_I_late"], 10.0))
                     for arm in arms if arm != base}
    for arm in S["verdicts"]:
        v = S["verdicts"][arm]
        v["R1_works"] = bool(v["I_F"] == "BENEFICIAL" and v["e_F"] != "HARMFUL" and v["I_post"] != "HARMFUL")
    S["pair_verdicts"] = {f"{x}_vs_{y}": dict(I_F=rule(C[f"{x}_vs_{y}_I_F"], 10.0), e_F=rule(C[f"{x}_vs_{y}_e_F"], 25.0))
                          for x, y in (pairs or []) if x in R and y in R}
    # pooled long-run limits
    mc = A.load_group("mc", "mc")
    E_mc = A.Ens("MC", mc, "density")
    P = {arm: Pool(arm, [x["M"] for x in R[arm]], [x["C"] for x in R[arm]]) for arm in arms}
    lim = {}
    for arm in arms:
        cm = A.compare(P[arm], E_mc, nboot=1000)
        lim[arm] = dict(D_vs_MC=cm["D"], up=cm["D_upper95"], noise=cm["noise"], rms=cm["rms_obs"])
        if arm != base:
            ct = A.compare(P[arm], P[base], nboot=1000, paired=True)
            lim[arm].update(tilt_vs_abf=ct["D"], tilt_up=ct["D_upper95"], tilt_noise=ct["noise"], tilt_rms=ct["rms_obs"])
    S["pooled_limits"] = lim
    S["pooled_profiles"] = {arm: A.centre(P[arm].F - E_mc.F).tolist() for arm in arms}
    json.dump(S, open(os.path.join(d, "summary.json"), "w"), indent=1, default=float)
    L = [f"# {block}: BAOAB WCA dimer, exact (MC) reference", "",
         f"seeds {seeds[0]}-{seeds[-1]} ({len(seeds)}); wall {S['wall_s_per_arm']:.0f} s per arm; non-finite arms: "
         f"{sum(S['nonfinite'].values())}", "",
         "| arm | I_F | I_F after reset | e_F(T) | e_F'(T) | replaced | min win. ESS/N | run ESS/N | max family | TV to uniform | t_est | crossings / replica / t.u. |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        m = S["medians"][arm]
        L.append(f"| {arm} | {m['I_F']:.3f} | {m['I_post']:.3f} | {m['e_F']:.4f} | {m['e_Fp']:.3f} | {m['repl']:.0f} | {m['min_ess_w']:.3f} | "
                 f"{m['ess_run']:.3f} | {m['wmax']:.3f} | {m['tv_mean']:.3f} | {m['t_est']:.1f} | {m['crossings']:.4f} |")
    L += ["", f"| contrast vs {base} | I_F | I_F after reset | I_F second half | e_F(T) | e_F'(T) | verdict I_F / e_F(T) |", "|---|---|---|---|---|---|---|"]
    for arm in arms:
        if arm == base:
            continue
        L.append(f"| {arm} | " + " | ".join(fmt(C[f"{arm}_vs_{base}_{k}"]) for k in ("I_F", "I_post", "I_late", "e_F", "e_Fp"))
                 + f" | {S['verdicts'][arm]['I_F']} / {S['verdicts'][arm]['e_F']} |")
    for x, y in (pairs or []):
        if f"{x}_vs_{y}_I_F" in C:
            L.append(f"| {x} vs {y} | " + " | ".join(fmt(C[f"{x}_vs_{y}_{k}"]) for k in ("I_F", "I_post", "I_late", "e_F", "e_Fp"))
                     + f" | {S['pair_verdicts'][f'{x}_vs_{y}']['I_F']} / {S['pair_verdicts'][f'{x}_vs_{y}']['e_F']} |")
    L += ["", "| pooled long-run limit | D vs exact (kT) [up] | noise | tilt vs pooled ABF [up] |", "|---|---|---|---|"]
    for arm in arms:
        v = lim[arm]
        tilt = f"{v['tilt_vs_abf']:.4f} [{v['tilt_up']:.4f}]" if "tilt_vs_abf" in v else "-"
        L.append(f"| {arm} | {v['D_vs_MC']:.4f} [{v['up']:.4f}] | {v['noise']:.4f} | {tilt} |")
    open(os.path.join(d, "scoreboard.md"), "w").write("\n".join(L) + "\n")
    if not quiet:
        print("\n".join(L))
    return S, R, P, E_mc


def figure(S, block, arms, labels=None, name="fig_convergence"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "pdf.fonttype": 42})
    cols = ["#2474AB", "#D55E00", "#009E73", "#8a5fb5", "#8a8984", "#b3261e"]
    t = np.array(S["times"])
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.0))
    for k, arm in enumerate(arms):
        lab = (labels or {}).get(arm, arm)
        axs[0].semilogy(t[1:], np.array(S["median_curves"][arm])[1:], color=cols[k % 6], lw=1.7, label=lab)
        axs[0].fill_between(t[1:], np.array(S["q25_curves"][arm])[1:], np.array(S["q75_curves"][arm])[1:], color=cols[k % 6], alpha=0.14, lw=0)
        axs[1].plot(t, S["median_tv"][arm], color=cols[k % 6], lw=1.5, label=lab)
        axs[2].plot(CEN[A.WIN], np.array(S["pooled_profiles"][arm])[A.WIN], color=cols[k % 6], lw=1.4, label=lab)
    axs[0].set(xlabel="time $t$", ylabel="$e_F(t)$ vs exact Gibbs (kT)", title="(a) free-energy error (median, IQR)")
    axs[1].set(xlabel="time $t$", ylabel="TV distance to uniform", title=r"(b) marginal of $\xi$ on the window")
    axs[2].axhline(0, color="k", lw=0.5)
    axs[2].set(xlabel="z", ylabel="pooled F - F_MC (kT)", title="(c) pooled long-run limit minus exact")
    axs[0].legend(fontsize=8)
    fig.suptitle(f"WCA dimer, BAOAB: {block} ({S['n_seeds']} paired seeds)", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, "figures", f"{name}_{block}.{ext}"), dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--arms", default="")
    ap.add_argument("--plot", default="")
    ap.add_argument("--pairs", default="", help="extra paired contrasts, e.g. smc:bd,smc_r1_s0:bd_r1_s0")
    a = ap.parse_args()
    want = [x for x in a.arms.split(",") if x] or None
    pairs = [tuple(x.split(":")) for x in a.pairs.split(",") if x]
    S, R, P, E = analyze(a.block, a.workers, want, pairs=pairs)
    plot = [x for x in a.plot.split(",") if x] or S["arms"][:6]
    figure(S, a.block, plot, labels={"abf": "ABF", "bd": "ABF + FR (birth-death)", "smc": "ABF + SMC-WFR"})


if __name__ == "__main__":
    main()
