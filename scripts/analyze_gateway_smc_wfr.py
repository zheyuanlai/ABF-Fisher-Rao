#!/usr/bin/env python
"""Analysis of configs/gateway_smc_wfr/prereg.json: ABF vs ABF + birth-death FR vs ABF + SMC-WFR on the gateway.

    python scripts/analyze_gateway_smc_wfr.py

Scorer and bootstrap are the gateway replica ladder's (scripts/analyze_gateway_replica_ladder.py): analytic
reference, eval window [-1.5, 1.5].  Writes results/gateway_smc_wfr/summary.json, scoreboard.md and figures.
"""
import glob
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import analyze_gateway_replica_ladder as G  # noqa: E402

OUT = os.path.join(ROOT, "results", "gateway_smc_wfr")
SPAN = 3.6
LABEL = {"abf": "ABF", "bd": "ABF + FR (birth-death)", "smc45": "ABF + SMC-WFR"}
COL = {"abf": "#2474AB", "bd": "#D55E00", "smc45": "#009E73"}


def load_block(block):
    files = sorted(f for f in glob.glob(os.path.join(OUT, block, "raw", "s*.npz")) if ".tmp." not in f)
    if not files:
        return None
    meta0 = json.loads(str(np.load(files[0])["meta_json"]))
    sc = G.Scorer(meta0["cell"], "analytic")
    N = meta0["N"]
    rows, curves = {}, {}
    for f in files:
        z = np.load(f)
        meta = json.loads(str(z["meta_json"]))
        u, t = z["u"], z["times"]
        lin = np.isclose(u * 200, np.round(u * 200)) & (u > 0)
        assert lin.sum() == 200
        for a, arm in enumerate(meta["arms"]):
            nb = int(arm["n_bins"])
            eF, eFp = sc.score(z["M"][a, :, :nb], z["C"][a, :, :nb])
            marg = z["marg"][a]                                   # (saves, 45) walker counts
            eX = np.sqrt(np.mean((marg * marg.shape[1] / N - 1.0) ** 2, axis=1)) / SPAN
            rows[(meta["seed"], arm["name"])] = dict(
                Ibar=float(np.mean(eF[lin])), I_F=float(np.trapezoid(eF, t)), fin=float(eF[-1]), finp=float(eFp[-1]),
                eX=float(np.mean(eX[lin])), repl=float(z["repl"][a, -1]), ess_run=float(z["ess_run"][a, -1]),
                wmax_run=float(z["wmax_run"][a, -1]), ess_w_min=float(np.min(z["ess"][a])),
                events=float(z["n_events"][a]), right=float(np.mean(z["P"][a][lin, 2])), wall=meta["wall_s"] / len(meta["arms"]))
            curves[(meta["seed"], arm["name"])] = (eF[lin], eFp[lin], eX[lin])
    seeds = sorted({s for s, _ in rows})
    arms = [a["name"] for a in meta0["arms"]]
    return dict(N=N, seeds=seeds, arms=arms, rows=rows, curves=curves, t=t[lin], meta=meta0)


def contrast(B, x, y, key):
    d = [100.0 * (B["rows"][(s, x)][key] / B["rows"][(s, y)][key] - 1.0) for s in B["seeds"]]
    m, lo, hi = G.boot_median(d)
    return dict(median=m, lo=lo, hi=hi, wins=int(np.sum(np.array(d) < 0)), n=len(d))


def verdict_vs(c, margin):
    if c["hi"] < 0:
        return "BETTER"
    if c["lo"] > 0:
        return "WORSE"
    if c["lo"] >= -margin and c["hi"] <= margin:
        return "EQUIVALENT"
    return "UNRESOLVED"


def fmt(c):
    return f"{c['median']:+.1f} % [{c['lo']:+.1f}, {c['hi']:+.1f}] ({c['wins']}/{c['n']})"


def figure(B, block, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "pdf.fonttype": 42})
    fig, axs = plt.subplots(1, 3, figsize=(12.2, 4.0))
    names = ["(a) Free energy", "(b) Mean force", r"(c) Marginal of $\xi$"]
    ylab = [r"$e_F(t)$", r"$e_{F'}(t)$", r"$e_\xi(t)$"]
    for k, ax in enumerate(axs):
        for arm in ("abf", "bd", "smc45"):
            a = np.array([B["curves"][(s, arm)][k] for s in B["seeds"]])
            lo, med, hi = np.quantile(a, [0.25, 0.5, 0.75], axis=0)
            ax.plot(B["t"], med, color=COL[arm], lw=1.8, label=LABEL[arm])
            ax.fill_between(B["t"], lo, hi, color=COL[arm], alpha=0.15, lw=0)
        ax.set(title=names[k], xlabel="time $t$", ylabel=ylab[k], yscale="log", xlim=(0, 40))
        ax.grid(axis="y", color="#d9dfe3", lw=0.6)
    axs[2].axhline(np.sqrt(44.0 / B["N"]) / SPAN, color="#555555", ls="--", lw=1, label="iid uniform level")
    axs[0].legend(fontsize=9)
    fig.suptitle(f"Entropic gateway, K = {B['N']}, dt = 2.5e-5, {len(B['seeds'])} paired seeds (median, interquartile band)",
                 fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(path + "." + ext, dpi=170)
    plt.close(fig)


def main():
    S = dict(prereg="configs/gateway_smc_wfr/prereg.json")
    L = ["# Gateway: ABF vs ABF + birth-death FR vs ABF + SMC-WFR (analytic reference)", ""]
    for block in ("G1", "G2"):
        B = load_block(block)
        if B is None:
            continue
        R = dict(N=B["N"], n_seeds=len(B["seeds"]), seeds=[B["seeds"][0], B["seeds"][-1]], arms=B["arms"])
        R["medians"] = {arm: {k: float(np.median([B["rows"][(s, arm)][k] for s in B["seeds"]]))
                              for k in ("Ibar", "I_F", "fin", "finp", "eX", "repl", "ess_run", "wmax_run", "ess_w_min", "events", "right", "wall")}
                        for arm in B["arms"]}
        C = {}
        for x in B["arms"][1:]:
            for key in ("Ibar", "fin", "finp", "eX"):
                C[f"{x}_vs_abf_{key}"] = contrast(B, x, "abf", key)
        for x in B["arms"][2:]:
            for key in ("Ibar", "fin", "finp", "eX"):
                C[f"{x}_vs_bd_{key}"] = contrast(B, x, "bd", key)
        for x in B["arms"][3:]:
            C[f"{x}_vs_smc45_Ibar"] = contrast(B, x, "smc45", "Ibar")
            C[f"{x}_vs_smc45_fin"] = contrast(B, x, "smc45", "fin")
        R["contrasts"] = C
        c = C["smc45_vs_abf_Ibar"]
        R["R1_smc_vs_abf"] = "ACCELERATES" if c["hi"] < 0 else ("HARMFUL" if c["lo"] > 0 else "NOT_ESTABLISHED")
        v = verdict_vs(C["smc45_vs_bd_Ibar"], 10.0)
        R["R2_smc_vs_bd_Ibar"] = "SMC_" + v if v in ("BETTER", "WORSE") else v
        v = verdict_vs(C["smc45_vs_bd_fin"], 25.0)
        R["R2_smc_vs_bd_final"] = "SMC_" + v if v in ("BETTER", "WORSE") else v
        if block == "G2":
            cb, cs = C["bd_vs_abf_Ibar"], C["smc45_vs_bd_Ibar"]
            R["R3_pilot"] = "REPLICATES" if (c["hi"] < 0 and cb["hi"] < 0 and cs["lo"] >= -15 and cs["hi"] <= 15) else "DOES_NOT_REPLICATE"
        S[block] = R
        figure(B, block, os.path.join(OUT, "figures", f"fig_gateway_smc_wfr_{block}"))
        L += [f"## {block}: K = {B['N']}, seeds {B['seeds'][0]}-{B['seeds'][-1]} ({len(B['seeds'])})", "",
              "| arm | Ibar_F | final e_F | final e_F' | mean e_xi | replaced walkers | run-long ESS/N | min windowed ESS/N | max family |",
              "|---|---|---|---|---|---|---|---|---|"]
        for arm in B["arms"]:
            m = R["medians"][arm]
            L.append(f"| {arm} | {m['Ibar']:.5f} | {m['fin']:.5f} | {m['finp']:.4f} | {m['eX']:.4f} | {m['repl']:.0f} | {m['ess_run']:.3f} | "
                     f"{m['ess_w_min']:.3f} | {m['wmax_run']:.3f} |")
        L += ["", "| contrast | Ibar_F | final e_F | final e_F' | mean e_xi |", "|---|---|---|---|---|"]
        for x in B["arms"][1:]:
            L.append(f"| {x} vs abf | " + " | ".join(fmt(C[f"{x}_vs_abf_{k}"]) for k in ("Ibar", "fin", "finp", "eX")) + " |")
        for x in B["arms"][2:]:
            L.append(f"| {x} vs bd | " + " | ".join(fmt(C[f"{x}_vs_bd_{k}"]) for k in ("Ibar", "fin", "finp", "eX")) + " |")
        for x in B["arms"][3:]:
            L.append(f"| {x} vs smc45 | {fmt(C[f'{x}_vs_smc45_Ibar'])} | {fmt(C[f'{x}_vs_smc45_fin'])} | | |")
        L += ["", f"R1 (SMC-WFR vs ABF, Ibar_F): **{R['R1_smc_vs_abf']}**; R2 (SMC-WFR vs BD): Ibar_F **{R['R2_smc_vs_bd_Ibar']}**, "
                  f"final e_F **{R['R2_smc_vs_bd_final']}**" + (f"; R3 (pilot): **{R['R3_pilot']}**" if block == "G2" else ""), ""]
    os.makedirs(OUT, exist_ok=True)
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    open(os.path.join(OUT, "scoreboard.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
