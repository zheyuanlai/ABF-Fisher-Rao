#!/usr/bin/env python
"""Stationary Fisher-Rao tilt of the BAOAB WCA runs: where it sits, and where selection kills and clones.

    python scripts/wca_baoab/analyze_tilt.py --block openloop_g1 --pairs bd_fz:fz,smc_fz:fz,bd:abf,smc:abf

For every arm of the block (all seeds pooled, second half of the run = the stationary regime):
  * the long-run free energy from the reported accumulators (mean-force route) minus the exact Gibbs profile,
    its debiased distance D to exact and to the base arm of each pair (2026-10-09 statistic);
  * the difference of the sampled mean force to the base arm, averaged over z in [-0.1, 0.2] and [0.3, 1.1];
  * the marginal of z relative to uniform, the share of walker-steps outside the domain on either side;
  * the net birth rate per walker and unit time (clones minus deaths) in 0.1-wide bins of z.
Needs runs of the engine with the selection diagnostics (death_hist_late, ...); older files give the profiles only.
"""
import argparse
import glob
import json

from common import CEN, DZ, NB, OUT, np, os

import analyze_wca_validation as A

EDGES = np.round(np.arange(-0.2, 1.2001, 0.1), 10)
CMID = 0.5 * (EDGES[:-1] + EDGES[1:])
CIDX = np.clip(np.floor((CEN + 0.2) / 0.1 + 1e-9).astype(int), 0, len(CMID) - 1)


class Pool:
    def __init__(self, M, C, label=""):
        self.label = label
        self.n = len(M)
        self.Ms, self.Cs = np.asarray(M), np.asarray(C)
        self.kind = "mf"
        self.F = self.boot(np.arange(self.n))
        loo = np.array([self.boot(np.delete(np.arange(self.n), i)) for i in range(self.n)])
        self.se = np.sqrt((self.n - 1) / self.n * ((loo - loo.mean(0)) ** 2).sum(0))

    def boot(self, idx):
        return A.F_mf(self.Ms[idx].sum(0), self.Cs[idx].sum(0))


def coarse(x):
    return np.bincount(CIDX, weights=np.asarray(x, dtype=float)[:NB], minlength=len(CMID))


def load(block):
    import wca_baoab_numba as wb
    files = sorted(f for f in glob.glob(os.path.join(OUT, block, "raw", "s*.npz")) if ".tmp." not in f)
    assert files, block
    D = {}
    for f in files:
        r = wb.load_result(f)
        T = float(r["times"][-1])
        ih = int(np.searchsorted(r["save_at"], r["n_steps"] // 2))
        for a, arm in enumerate(r["arms"]):
            d = D.setdefault(arm, dict(M=[], C=[], Ml=[], Cl=[], dh=[], bh=[], so=[], oo=[], repl=[], kind=int(r["arm_kind"][a])))
            d["M"].append(r["M_prod"][a, -1, :NB]); d["C"].append(r["C_prod"][a, -1, :NB])
            d["Ml"].append(r["M_prod"][a, -1, :NB] - r["M_prod"][a, ih, :NB])
            d["Cl"].append(r["C_prod"][a, -1, :NB] - r["C_prod"][a, ih, :NB])
            d["repl"].append(float(r["repl_cumulative"][a, -1] - r["repl_cumulative"][a, ih]))
            if "death_hist_late" in r:
                d["dh"].append(r["death_hist_late"][a, :NB]); d["bh"].append(r["birth_hist_late"][a, :NB])
                d["so"].append(r["sel_outside_late"][a]); d["oo"].append(r["occ_outside_late"][a])
        meta = dict(N=int(r["N"]), T=T, dt=float(r["cfg"]["dt"]), gamma=float(r["cfg"]["gamma"]))
    meta["n_seeds"] = len(files)
    return D, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", required=True)
    ap.add_argument("--pairs", default="bd:abf,smc:abf")
    a = ap.parse_args()
    pairs = [tuple(x.split(":")) for x in a.pairs.split(",") if x]
    D, meta = load(a.block)
    mc = A.load_group("mc", "mc")
    E_mc = A.Ens("MC", mc, "density")
    arms = list(D)
    half_t = 0.5 * meta["T"]
    P, S = {}, dict(block=a.block, **meta, arms={})
    lo_w, hi_w = (CEN >= -0.1) & (CEN <= 0.2), (CEN >= 0.3) & (CEN <= 1.1)
    for arm in arms:
        d = D[arm]
        P[arm] = Pool(d["Ml"], d["Cl"], arm)                      # second half only: the stationary sampling
        cm = A.compare(P[arm], E_mc, nboot=1000)
        Cl = np.sum(d["Cl"], 0)
        occ = coarse(Cl)
        R = dict(D_vs_MC=cm["D"], up=cm["D_upper95"], noise=cm["noise"], repl_late_per_walker_tu=float(np.mean(d["repl"]) / (meta["N"] * half_t)),
                 marginal_rel=(occ / occ.sum() * len(CMID)).tolist(), profile=A.centre(P[arm].F - E_mc.F).tolist(),
                 mf=(np.sum(d["Ml"], 0) / np.maximum(Cl, 1.0)).tolist())
        if d["dh"]:
            wt = occ * meta["dt"]                              # walker-time per coarse bin (all seeds)
            dh, bh = coarse(np.sum(d["dh"], 0)), coarse(np.sum(d["bh"], 0))
            oo, so = np.sum(d["oo"], 0), np.sum(d["so"], 0)
            R.update(net_birth_rate=((bh - dh) / np.maximum(wt, 1e-300)).tolist(), death_rate=(dh / np.maximum(wt, 1e-300)).tolist(),
                     birth_rate=(bh / np.maximum(wt, 1e-300)).tolist(),
                     frac_out_lo=float(oo[0] / oo[2]), frac_out_hi=float(oo[1] / oo[2]),
                     deaths_out_lo=float(so[0] / max(dh.sum(), 1.0)), deaths_out_hi=float(so[1] / max(dh.sum(), 1.0)),
                     births_out_lo=float(so[2] / max(bh.sum(), 1.0)), births_out_hi=float(so[3] / max(bh.sum(), 1.0)))
        S["arms"][arm] = R
    S["pairs"] = {}
    for x, y in pairs:
        if x not in P or y not in P:
            continue
        ct = A.compare(P[x], P[y], nboot=1000, paired=True)
        dmf = np.array(S["arms"][x]["mf"]) - np.array(S["arms"][y]["mf"])
        # seed-jackknife of the window means of the mean-force difference
        def wmean(idx, w):
            mx = np.sum(np.asarray(D[x]["Ml"])[idx], 0) / np.maximum(np.sum(np.asarray(D[x]["Cl"])[idx], 0), 1.0)
            my = np.sum(np.asarray(D[y]["Ml"])[idx], 0) / np.maximum(np.sum(np.asarray(D[y]["Cl"])[idx], 0), 1.0)
            return float(np.mean((mx - my)[w]))
        n = meta["n_seeds"]
        jk = {k: np.array([wmean(np.delete(np.arange(n), i), w) for i in range(n)]) for k, w in (("lo", lo_w), ("hi", hi_w))}
        se = {k: float(np.sqrt((n - 1) / n * ((v - v.mean()) ** 2).sum())) for k, v in jk.items()}
        prof = np.array(S["arms"][x]["profile"]) - np.array(S["arms"][y]["profile"])
        S["pairs"][f"{x}_vs_{y}"] = dict(tilt=ct["D"], up=ct["D_upper95"], noise=ct["noise"],
                                        dmf_lo=float(np.mean(dmf[lo_w])), dmf_lo_se=se["lo"], dmf_hi=float(np.mean(dmf[hi_w])), dmf_hi_se=se["hi"],
                                        dF_span=float(prof[np.argmin(abs(CEN - 1.1))] - prof[np.argmin(abs(CEN - 0.0))]))
    d = os.path.join(OUT, a.block)
    json.dump(S, open(os.path.join(d, "tilt.json"), "w"), indent=1, default=float)
    L = [f"# {a.block}: stationary tilt (second half of the run, {meta['n_seeds']} seeds pooled; K {meta['N']}, dt {meta['dt']:g}, gamma {meta['gamma']:g})", "",
         "| arm | D vs exact (kT) [up] | noise | replaced / walker / t.u. | outside z<-0.2 | outside z>1.2 | deaths outside lo / hi | births outside lo / hi |",
         "|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        R = S["arms"][arm]
        ex = (f"{R['frac_out_lo']:.3f} | {R['frac_out_hi']:.3f} | {R['deaths_out_lo']:.2f} / {R['deaths_out_hi']:.2f} | "
              f"{R['births_out_lo']:.2f} / {R['births_out_hi']:.2f}") if "frac_out_lo" in R else "- | - | - | -"
        L.append(f"| {arm} | {R['D_vs_MC']:.4f} [{R['up']:.4f}] | {R['noise']:.4f} | {R['repl_late_per_walker_tu']:.4f} | {ex} |")
    L += ["", "| pair | tilt D (kT) [up] | noise | mean-force difference, z in [-0.1, 0.2] | z in [0.3, 1.1] | F(1.1) - F(0) difference |", "|---|---|---|---|---|---|"]
    for k, v in S["pairs"].items():
        L.append(f"| {k} | {v['tilt']:.4f} [{v['up']:.4f}] | {v['noise']:.4f} | {v['dmf_lo']:+.3f} +- {v['dmf_lo_se']:.3f} | "
                 f"{v['dmf_hi']:+.3f} +- {v['dmf_hi_se']:.3f} | {v['dF_span']:+.3f} |")
    L += ["", "marginal relative to uniform and net birth rate (clones - deaths per walker per t.u.), 0.1-wide bins from z = -0.2:", ""]
    L += ["| arm | " + " | ".join(f"{c:+.2f}" for c in CMID) + " |", "|---|" + "---|" * len(CMID)]
    for arm in arms:
        R = S["arms"][arm]
        L.append(f"| {arm} marginal | " + " | ".join(f"{v:.2f}" for v in R["marginal_rel"]) + " |")
        if "net_birth_rate" in R and D[arm]["kind"] in (1, 2):
            L.append(f"| {arm} net birth | " + " | ".join(f"{v:+.3f}" for v in R["net_birth_rate"]) + " |")
    open(os.path.join(d, "tilt.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})
    cols = ["#2474AB", "#D55E00", "#009E73", "#8a5fb5", "#8a8984", "#b3261e"]
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.0))
    W = A.WIN
    for k, arm in enumerate(arms):
        R = S["arms"][arm]
        axs[0].plot(CEN[W], np.array(R["profile"])[W], color=cols[k % 6], lw=1.5, label=arm)
        axs[1].plot(CMID, R["marginal_rel"], color=cols[k % 6], lw=1.5, marker="o", ms=3, label=arm)
        if "net_birth_rate" in R and D[arm]["kind"] in (1, 2):
            axs[2].plot(CMID, R["net_birth_rate"], color=cols[k % 6], lw=1.5, marker="o", ms=3, label=arm)
    axs[0].axhline(0, color="k", lw=0.5); axs[1].axhline(1, color="k", lw=0.5); axs[2].axhline(0, color="k", lw=0.5)
    axs[0].set(xlabel="z", ylabel="F - F_exact (kT)", title="(a) long-run free energy minus exact")
    axs[1].set(xlabel="z", ylabel="occupation / uniform", title="(b) marginal of z (edge bins include the walls)")
    axs[2].set(xlabel="z", ylabel="clones - deaths per walker per t.u.", title="(c) net birth rate of the selection")
    axs[0].legend(fontsize=8)
    fig.suptitle(f"WCA dimer, BAOAB, {a.block}: stationary regime (t > T/2)", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, "figures", f"fig_tilt_{a.block}.{ext}"), dpi=170)


if __name__ == "__main__":
    main()
