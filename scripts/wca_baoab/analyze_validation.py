#!/usr/bin/env python
"""Analysis of configs/wca_baoab/validation_prereg.json: BAOAB time-step validation against exact Gibbs (MC).

    python scripts/wca_baoab/analyze_validation.py [--gamma 1.0]

Statistic and gate are the 2026-10-09 ones (analyze_wca_validation.Ens / compare / gate_level).
Writes results/wca_baoab/validation/summary_g<gamma>.json, a markdown table and a figure.
"""
import argparse
import glob
import json

from common import CEN, DZ, NB, OUT, bias_potential_at_centres, np, os

import analyze_wca_validation as A

ORDER = ["ADMISSIBLE", "MARGINAL", "FAIL"]


def load(gamma, dt):
    recs = {"unbiased": [], "flat": []}
    sec = []
    for f in sorted(glob.glob(os.path.join(OUT, "validation", f"g{gamma:g}_dt{dt:g}", "s*.npz"))):
        if ".tmp." in f:
            continue
        d = np.load(f)
        meta = json.loads(str(d["meta_json"]))
        Aw = np.exp(-bias_potential_at_centres(d["bias_table"]))
        for k, arm in enumerate(meta["arms"]):
            C = d["C_prod"][k, -1, :NB].astype(float)
            M = d["M_prod"][k, -1, :NB].astype(float)
            w = Aw if arm == "flat" else 1.0                      # density route under a known bias: -log C + A
            recs[arm].append(dict(C=C * w, M=M * w, C_raw=C))
        sec.append(dict(U=float(d["U_mean"][0]), p2=d["p2_mean"].astype(float), p4=d["p4_mean"].astype(float),
                        close=d["n_close"].astype(float) / float(d["n_force_evals"]), nonfinite=int(np.any(d["nonfinite"] != 0)),
                        cross=(d["n_c2s"][:, -1] + d["n_s2c"][:, -1]).astype(float) / (meta["N"] * meta["T"]),
                        rmin=d["rmin"].astype(float), flmax=d["fl_absmax"].astype(float), wall=meta["wall_s"]))
    return recs, sec


def jack(vals):
    v = np.asarray(vals, dtype=float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, default=1.0)
    a = ap.parse_args()
    mc = A.load_group("mc", "mc")
    ref = A.Ens("MC F_density", mc, "density")
    S = dict(prereg="configs/wca_baoab/validation_prereg.json", gamma=a.gamma, mc_chains=len(mc),
             mc_noise=float(np.sqrt(np.mean(ref.se[A.WIN] ** 2))), per_dt={})
    prof = {}
    dts = sorted((float(os.path.basename(p).split("_dt")[1]) for p in glob.glob(os.path.join(OUT, "validation", f"g{a.gamma:g}_dt*"))),
                 reverse=True)
    lines = ["| dt | arm | seeds | D(F_density, MC) [up] | D(F_MF, MC) [up] | noise dens / MF | gate |", "|---|---|---|---|---|---|---|"]
    for dt in dts:
        recs, sec = load(a.gamma, dt)
        n = len(sec)
        if n < 8:
            continue
        R = dict(n_seeds=n, blowups=int(sum(s["nonfinite"] for s in sec)))
        worst = 0
        for arm in ("unbiased", "flat"):
            Ed = A.Ens(f"{arm} density", recs[arm], "density")
            Em = A.Ens(f"{arm} MF", recs[arm], "mf")
            cd, cm = A.compare(Ed, ref), A.compare(Em, ref)
            lvl = max(ORDER.index(A.gate_level(cd["D"], cd["D_upper95"])), ORDER.index(A.gate_level(cm["D"], cm["D_upper95"])))
            worst = max(worst, lvl)
            R[arm] = dict(D_density=cd["D"], up_density=cd["D_upper95"], rms_density=cd["rms_obs"], noise_density=cd["noise"],
                          D_mf=cm["D"], up_mf=cm["D_upper95"], rms_mf=cm["rms_obs"], noise_mf=cm["noise"],
                          maxabs_mf=cm["maxabs"], gate=ORDER[lvl])
            prof[(dt, arm)] = (A.centre(Ed.F - ref.F), A.centre(Em.F - ref.F), Em.se)
            lines.append(f"| {dt:g} | {arm} | {n} | {cd['D']:.4f} [{cd['D_upper95']:.4f}] | {cm['D']:.4f} [{cm['D_upper95']:.4f}] | "
                         f"{cd['noise']:.4f} / {cm['noise']:.4f} | {ORDER[lvl]} |")
        R["gate"] = "FAIL" if R["blowups"] else ORDER[worst]
        # secondaries (unbiased arm = index 0)
        Cu = np.array([r["C_raw"] for r in recs["unbiased"]])
        pz = Cu[:, CEN > 0.5].sum(1) / Cu.sum(1)
        st = Cu[:, (CEN >= 0.75) & (CEN <= 1.1)].sum(1)
        co = Cu[:, (CEN >= -0.1) & (CEN <= 0.25)].sum(1)
        R["secondary"] = dict(
            U=jack([s["U"] for s in sec]), U_exact=11.0981,
            P_z_gt_half=jack(pz), P_exact=0.70525,
            dF_wells=[float(-np.log(st.sum() / co.sum())), float(np.std([-np.log((st.sum() - st[i]) / (co.sum() - co[i])) for i in range(n)]) * np.sqrt(n - 1))],
            dF_exact=-0.9673,
            p2=[jack([s["p2"][k] for s in sec]) for k in range(2)],
            kurtosis=[jack([s["p4"][k] / s["p2"][k] ** 2 for s in sec]) for k in range(2)],
            P_pair_inside_0865=[jack([s["close"][k] for s in sec]) for k in range(2)], P_pair_exact=2.5e-6,
            crossings_per_replica_per_tu=[jack([s["cross"][k] for s in sec]) for k in range(2)],
            rmin=float(min(s["rmin"].min() for s in sec)), f_local_absmax=float(max(s["flmax"].max() for s in sec)),
            core_hours=float(sum(s["wall"] for s in sec) / 3600.0))
        S["per_dt"][f"{dt:g}"] = R
    adm = [float(k) for k, v in S["per_dt"].items() if v["gate"] == "ADMISSIBLE"]
    S["largest_admissible_dt"] = max(adm) if adm else None
    g01 = S["per_dt"].get("0.01", {}).get("gate")
    S["dt_0.01_gate"] = g01
    path = os.path.join(OUT, "validation", f"summary_g{a.gamma:g}.json")
    json.dump(S, open(path, "w"), indent=1, default=float)
    lines += ["", f"MC noise {S['mc_noise']:.4f} kT; largest ADMISSIBLE dt: {S['largest_admissible_dt']}; dt 0.01: {g01}", ""]
    for dt, R in S["per_dt"].items():
        s = R["secondary"]
        lines.append(f"dt {dt}: gate {R['gate']}; <U> {s['U'][0]:.4f} +- {s['U'][1]:.4f} (exact 11.0981); P(z>0.5) {s['P_z_gt_half'][0]:.4f} +- "
                     f"{s['P_z_gt_half'][1]:.4f} (0.70525); dF_wells {s['dF_wells'][0]:.4f} +- {s['dF_wells'][1]:.4f} (-0.9673); <p^2> "
                     f"{s['p2'][0][0]:.5f}; kurtosis {s['kurtosis'][0][0]:.4f}; P(pair < 0.865) {s['P_pair_inside_0865'][0][0]:.2e} (2.5e-6); "
                     f"crossings/replica/t.u. unbiased {s['crossings_per_replica_per_tu'][0][0]:.4f}, flat {s['crossings_per_replica_per_tu'][1][0]:.4f}; "
                     f"closest pair {s['rmin']:.3f}; max |f| {s['f_local_absmax']:.0f}; {s['core_hours']:.1f} core-h")
    open(os.path.join(OUT, "validation", f"table_g{a.gamma:g}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0))
    cols = {0.02: "#b3261e", 0.01: "#D55E00", 0.005: "#2474AB", 0.0025: "#009E73"}
    W = A.WIN
    for k, (arm, route, title) in enumerate((("flat", 1, "(a) flat-bias arm, mean-force route"), ("unbiased", 1, "(b) unbiased arm, mean-force route"),
                                             ("flat", 0, "(c) flat-bias arm, density route"))):
        ax = axs[k]
        ax.fill_between(CEN[W], -2 * ref.se[W], 2 * ref.se[W], color="#dddddd", label="MC $\\pm$2 se")
        for dt in dts:
            if (dt, arm) in prof:
                ax.plot(CEN[W], prof[(dt, arm)][route][W], color=cols.get(dt, "k"), lw=1.3, label=f"dt {dt:g}")
        ax.axhline(0, color="k", lw=0.5)
        ax.set(xlabel="z", ylabel="F - F_MC (kT)", title=title)
        ax.set_ylim(-0.06, 0.06)
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle(f"WCA dimer, BAOAB (gamma = {a.gamma:g}), free energy minus exact Gibbs", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, "figures", f"fig_baoab_timestep_validation_g{a.gamma:g}.{ext}"), dpi=170)


if __name__ == "__main__":
    main()
