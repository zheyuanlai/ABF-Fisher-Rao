#!/usr/bin/env python
"""Alanine dipeptide, xi = phi: the SMC-WFR recorder run scored with the rules of the birth-death provenance study
(configs/alanine_smc_wfr/prereg_recorder.json; docs/ALANINE_SMC_WFR.md section 4.6).

    python scripts/analyze_alanine_smc_recorder.py [--no-fig]

Arms, all seeds 100-115 with the same initial ensemble and noise stream:
  ABF          results/alanine_movie_v2/V_phi_abf      (record_provenance)
  birth-death  results/alanine_movie_v2/V_phi_fr       (record_provenance)
               results/alanine_burnin/M_fr_rec_A       (record_fr_hist, 0-60 ps)
  SMC-WFR      results/alanine_smc_wfr/R_phi_smc_A     (both recorders)
P-V1..P-V3 are imported from scripts/analyze_alanine_provenance.py and applied to both schemes by the same code, so the
birth-death column reproduces results/alanine_movie_v2/provenance/PROVENANCE.md.  The pre/post-selection statistic is
the one of the FR-event recorder block of scripts/diag_alanine_phi_marginal.py.
Writes results/alanine_smc_wfr/analysis/{RECORDER.md, recorder.json, fig_recorder.png}.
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

import analyze_alanine_burnin as AB                                   # noqa: E402
import analyze_alanine_provenance as P                                # noqa: E402
import diag_alanine_phi_marginal as D                                 # noqa: E402
from analyze_fr_start_timing import integrate, paired_stats          # noqa: E402
from alanine.core1d_ala import PROV_REGIONS                           # noqa: E402

ROOT = P.ROOT
SM = os.path.join(ROOT, "results/alanine_smc_wfr")
BI = os.path.join(ROOT, "results/alanine_burnin")
OUT = os.path.join(SM, "analysis")
NAME = {"bd": "birth-death", "smc": "SMC-WFR"}
COL = {"abf": "#3a6ea5", "bd": "#d2691e", "smc": "#2e8b57"}
TV_MIN, KL_MIN = 0.90, 0.95                 # P-S4 thresholds (prereg)


def one_path(root, stage):
    f = sorted(glob.glob(os.path.join(root, stage, "raw", "*.npz")))
    if len(f) != 1:
        raise SystemExit(f"expected one raw file for {stage}, found {len(f)}")
    return f[0]


def errors(run):
    """Per-seed integrated free-energy error over [1, 100] ps under the equilibrium and the uniform weight."""
    F, wE = P._pack()
    wU = np.where(np.isfinite(F), 1.0, 0.0)
    pmf = run["pmf"].astype(float)
    return {k: integrate(run["t"], AB._aligned_l2_batch(pmf, F, w), 1, 100) for k, w in (("nu", wE), ("uni", wU))}


def one_step(path, R, lo, hi):
    """What one selection step does to the walker marginal, over the opportunities in (lo, hi] ps that replaced at least
    one walker: change of the 24-cell TV to uniform and of the engine's KDE KL across the step, and the change of TV
    between consecutive steps (dynamics only)."""
    d = np.load(path, allow_pickle=True)
    step = np.asarray(d["fr_hist_step"], float) * 1e-3
    pre, post = d["fr_hist_pre"].astype(float), d["fr_hist_post"].astype(float)
    pp = D.pool24(pre, R); pq = D.pool24(post, R)
    pp /= pp.sum(-1, keepdims=True); pq /= pq.sum(-1, keepdims=True)
    tv_pre = 0.5 * np.abs(pp - R["q24"]).sum(-1); tv_post = 0.5 * np.abs(pq - R["q24"]).sum(-1)
    dtv = tv_post - tv_pre
    dkl = np.asarray(d["fr_kl_post"], float) - np.asarray(d["fr_kl_pre"], float)
    ev = np.asarray(d["fr_events"], float)
    md = np.concatenate([np.zeros((1, tv_pre.shape[1])), tv_pre[1:] - tv_post[:-1]], 0)
    w = (step > lo) & (step <= hi + 1e-9)
    fired = ev[w] > 0
    return dict(window=[lo, hi], n_opportunities=int(fired.size), n_fired=int(fired.sum()),
                tv_down=float(np.mean(dtv[w][fired] < 0)), kl_down=float(np.mean(dkl[w][fired] < 0)),
                tv_same=float(np.mean(dtv[w][fired] == 0)),
                med_dtv=float(np.median(dtv[w][fired])), med_dkl=float(np.median(dkl[w][fired])),
                med_rel_dtv=float(np.median((dtv[w] / tv_pre[w])[fired])),
                med_rel_dkl=float(np.median((dkl[w] / np.asarray(d["fr_kl_pre"], float)[w])[fired])),
                med_events=float(np.median(ev[w])),
                cum_dtv=float(np.median(dtv[w].sum(0))), cum_md=float(np.median(md[w].sum(0))),
                md_up=float(np.mean(md[w] > 0)),
                series=dict(t=step.tolist(), dtv=np.median(dtv, 1).tolist(), md=np.median(md, 1).tolist(),
                            ev=np.median(ev, 1).tolist()))


def bitwise(path_a, path_b):
    a, b = np.load(path_a, allow_pickle=True), np.load(path_b, allow_pickle=True)
    out = {k: bool(np.array_equal(np.asarray(a[k]), np.asarray(b[k]))) for k in ("pmf", "events_cum", "marg_hist")}
    dd = np.abs(np.asarray(a["pmf"], float) - np.asarray(b["pmf"], float)).reshape(a["pmf"].shape[0], -1).max(1)
    out["max_abs_dpmf_at_1_10_100ps"] = [float(dd[1]), float(dd[10]), float(dd[-1])]
    return out


def score(fr, abf, R, sh):
    t = fr["t"]
    rows, v3 = P.pv2_rows(fr, abf, t, sh), P.pv3_rows(fr, abf, t, sh, R)
    m2 = [r for r in rows if r["window"] == list(P.WIN)][0]
    m3 = [r for r in v3 if r["window"] == list(P.WIN)][0]
    be = m2["B_over_E"]
    return dict(PV1=P.pv1(fr, t), PV2_context=rows, PV3_context=v3,
                PV2=dict(m2, verdict="PASS" if be >= 0.5 else ("FALSIFIED" if be < 0.25 else "INTERMEDIATE")),
                PV3=dict(m3, passed=bool(m3["moved"] >= 0.5)), tags=P.tag_census(fr, t))


def figure(J, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(17.5, 3.9), constrained_layout=True)
    x = np.arange(len(PROV_REGIONS)); wd = 0.38
    for ax, key, ttl in ((axs[0], "deaths", "deaths by region, 5-30 ps"), (axs[1], "births", "births by region, 5-30 ps")):
        for i, arm in enumerate(("bd", "smc")):
            ax.bar(x + (i - 0.5) * wd, [100 * J[arm]["PV1"][key][r] for r in PROV_REGIONS], wd, color=COL[arm], label=NAME[arm])
        ax.set_xticks(x); ax.set_xticklabels([r.replace(" ", "\n").replace("/", "/\n") for r in PROV_REGIONS], fontsize=8)
        ax.set_ylabel("share of the events (%)"); ax.set_title(ttl, fontsize=10)
    axs[0].legend(fontsize=8, frameon=False)
    ax = axs[2]
    wl = [f"{a:g}-{b:g}" for a, b in P.CONTEXT]; xx = np.arange(len(wl))
    ax.plot(xx, [r["f_abf"] for r in J["bd"]["PV2_context"]], "o-", color=COL["abf"], label="ABF")
    for arm in ("bd", "smc"):
        ax.plot(xx, [r["f_fr"] for r in J[arm]["PV2_context"]], "o-", color=COL[arm], label=f"{NAME[arm]}, all samples")
        ax.plot(xx, [r["f_fr_native"] for r in J[arm]["PV2_context"]], "s--", color=COL[arm], lw=1, ms=4,
                label=f"{NAME[arm]}, native walkers")
        ax.plot(xx, [r["f_born_c5"] for r in J[arm]["PV2_context"]], "^:", color=COL[arm], lw=1, ms=5,
                label=f"{NAME[arm]}, born in C5")
    ax.axhline(J["beta_target"], color="0.4", lw=0.8); ax.text(xx[-1], J["beta_target"] + 0.008, "target", ha="right", fontsize=8, color="0.3")
    ax.set_xticks(xx); ax.set_xticklabels(wl); ax.set_xlabel("window (ps)")
    ax.set_ylabel(r"$\beta$-type $\psi$ fraction of the shoulder samples")
    ax.set_ylim(0.25, 1.0)
    ax.set_title("who is sampled at the shoulder", fontsize=10); ax.legend(fontsize=6.8, frameon=False, ncol=2, loc="upper right")
    ax = axs[3]
    for arm, key in (("bd", "bd_5_60"), ("smc", "smc_5_100")):
        s = J["one_step"][key]["series"]; tt = np.array(s["t"]); keep = tt >= 15.0
        k = 10                                                    # 5 ps running median of the per-opportunity seed medians
        sm = lambda v: np.array([np.median(v[max(0, i - k + 1): i + 1]) for i in range(len(v))])   # noqa: E731
        ax.plot(tt[keep], 1e3 * sm(np.array(s["dtv"]))[keep], color=COL[arm], lw=1.6, label=f"{NAME[arm]}: across a selection step")
        ax.plot(tt[keep], 1e3 * sm(np.array(s["md"]))[keep], color=COL[arm], lw=1.1, ls="--",
                label=f"{NAME[arm]}: between steps (dynamics)")
    ax.axhline(0, color="0.4", lw=0.8); ax.set_xlabel("t (ps)"); ax.set_xlim(15, 100)
    ax.set_ylabel(r"change of TV ($\times 10^{-3}$), 5 ps running median")
    ax.set_title("one step and the dynamics between steps", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    fig.suptitle(r"Alanine dipeptide, $\xi=\phi$, seeds 100-115: selection events of birth-death and of SMC-WFR", fontsize=10.5)
    fig.savefig(path, dpi=150); plt.close(fig); print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fig", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    R = D.references()
    abf, bd = P.load("V_phi_abf"), P.load("V_phi_fr")
    smc = P.load("R_phi_smc_A", root=SM)
    for x in (bd, smc):
        assert (abf["seeds"] == x["seeds"]).all() and np.allclose(abf["t"], x["t"])
    assert smc["meta"]["method"] == "smc_uniform" and bd["meta"]["method"] == "fr_uniform"
    sh = (R["deg"] >= -105.0) & (R["deg"] < -90.0)
    assert np.array_equal(np.nonzero(sh)[0], np.arange(20, 24))
    J = dict(beta_target=D.target_beta_psi(R, 5), window=list(P.WIN), seeds=abf["seeds"].tolist(),
             paths={k: v["path"] for k, v in (("abf", abf), ("bd", bd), ("smc", smc))})
    # ---- recorders partition the estimator's samples
    for nm, x in (("abf", abf), ("bd", bd), ("smc", smc)):
        dev = float(np.abs(x["prov_cs"].sum(2) - x["counts"]).max() / max(x["counts"].max(), 1))
        assert dev < 1e-5, (nm, dev)
    # ---- P-S0: the run against the ABF recorder run, both weights
    E = {k: errors(v) for k, v in (("abf", abf), ("bd", bd), ("smc", smc))}
    J["PS0"] = {f"{b}_vs_{a_}": {w: paired_stats(E[a_][w], E[b][w]) for w in ("nu", "uni")}
                for a_, b in (("abf", "bd"), ("abf", "smc"), ("bd", "smc"))}
    s0 = J["PS0"]["smc_vs_abf"]
    J["PS0"]["passed"] = bool(-0.18 <= s0["nu"]["median"] <= -0.06 and s0["uni"]["median"] > 0)
    J["bitwise_vs_S_phi_smc_A"] = bitwise(smc["path"], one_path(SM, "S_phi_smc_A"))
    # ---- P-S1..P-S3, same code on both schemes
    for arm, x in (("bd", bd), ("smc", smc)):
        J[arm] = score(x, abf, R, sh)
    # ---- P-S4: one selection step
    p_bd, p_smc = one_path(BI, "M_fr_rec_A"), smc["path"]
    J["one_step"] = dict(bd_5_60=one_step(p_bd, R, 5, 60), smc_5_60=one_step(p_smc, R, 5, 60),
                         smc_5_100=one_step(p_smc, R, 5, 100))
    o = J["one_step"]["smc_5_100"]
    J["PS4"] = dict(tv_down=o["tv_down"], kl_down=o["kl_down"], passed=bool(o["tv_down"] >= TV_MIN and o["kl_down"] >= KL_MIN))
    J["PS1"] = dict(passed=J["smc"]["PV1"]["passed"]); J["PS2"] = dict(verdict=J["smc"]["PV2"]["verdict"])
    J["PS3"] = dict(passed=J["smc"]["PV3"]["passed"])
    J["RS"] = "REPRODUCES" if (J["PS1"]["passed"] and J["PS2"]["verdict"] == "PASS") else "DOES_NOT_REPRODUCE"
    json.dump(J, open(os.path.join(OUT, "recorder.json"), "w"), indent=1, default=float)

    f = AB.fmt
    yn = lambda b: "holds" if b else "FAILS"                                                   # noqa: E731
    L = ["# Alanine dipeptide, xi = phi: selection events of birth-death and of SMC-WFR", "",
         "Generated by `scripts/analyze_alanine_smc_recorder.py` (rules frozen in "
         "`configs/alanine_smc_wfr/prereg_recorder.json`). Seeds 100-115, 2048 walkers, 100 ps, rate 0.05 /ps. ABF and "
         "birth-death are the recorder runs of the movie study (`results/alanine_movie_v2/V_phi_{abf,fr}`); SMC-WFR is "
         "`results/alanine_smc_wfr/R_phi_smc_A`. Both Fisher-Rao columns come from the same scoring code.", "",
         f"Shoulder = phi cells 20-23 (centres -104 to -93 deg); target beta-psi fraction there {J['beta_target']:.3f}.", "",
         "## Verdicts", "",
         f"* P-S0 (the run replicates the SMC-WFR result): {yn(J['PS0']['passed'])}. Paired dI_F[1, 100] vs ABF: "
         f"equilibrium weight {f(s0['nu'])}, uniform weight {f(s0['uni'])}.",
         f"* P-S1 (deaths at phi in [-30, 135) deg and births in C5 + shoulder, both >= 60 %): {yn(J['PS1']['passed'])}, "
         f"{100 * J['smc']['PV1']['deaths_far']:.1f} % and {100 * J['smc']['PV1']['births_c5_shoulder']:.1f} %.",
         f"* P-S2 (B / E >= 0.5 in 15-30 ps): {J['PS2']['verdict']}, B / E = {J['smc']['PV2']['B_over_E']:.2f}.",
         f"* P-S3 (secondary; moved >= 0.5 in 15-30 ps): {yn(J['PS3']['passed'])}, moved = {J['smc']['PV3']['moved']:.2f}.",
         f"* P-S4 (a step lowers the 24-cell TV in >= {100 * TV_MIN:.0f} % and the KDE KL in >= {100 * KL_MIN:.0f} % of the "
         f"opportunities after 5 ps that replace a walker): {yn(J['PS4']['passed'])}, {100 * o['tv_down']:.1f} % and "
         f"{100 * o['kl_down']:.1f} %.",
         f"* **R-S: {J['RS']}**", "",
         "## The runs", "",
         "| contrast (paired, 16 seeds) | dI_F[1, 100], equilibrium weight | dI_F[1, 100], uniform weight |", "|---|---|---|"]
    for k, lab in (("bd_vs_abf", "birth-death vs ABF"), ("smc_vs_abf", "SMC-WFR vs ABF"), ("smc_vs_bd", "SMC-WFR vs birth-death")):
        L.append(f"| {lab} | {f(J['PS0'][k]['nu'])} | {f(J['PS0'][k]['uni'])} |")
    b = J["bitwise_vs_S_phi_smc_A"]
    L += ["", f"R_phi_smc_A against S_phi_smc_A (same knobs, recorders off): bitwise equal on pmf {b['pmf']}, events "
          f"{b['events_cum']}, walker histograms {b['marg_hist']}; max |pmf difference| at 1 / 10 / 100 ps "
          + " / ".join(f"{v:.2e}" for v in b["max_abs_dpmf_at_1_10_100ps"]) + " kJ/mol.", "",
          "## Where walkers die and are born, 5-30 ps (16 seeds pooled)", "",
          "| region | deaths: birth-death | deaths: SMC-WFR | births: birth-death | births: SMC-WFR |", "|---|---|---|---|---|"]
    for r in PROV_REGIONS:
        L.append(f"| {r} | " + " | ".join(f"{100 * J[arm]['PV1'][key][r]:.1f} %" for key in ("deaths", "births")
                                          for arm in ("bd", "smc")) + " |")
    L += [f"| events | {J['bd']['PV1']['n_deaths']:.0f} | {J['smc']['PV1']['n_deaths']:.0f} | | |", "",
          "## Who carries the excess beta-psi samples at the shoulder (16 seeds pooled)", "",
          "f = beta-psi fraction of the shoulder samples the estimator took in the window; B / E = share of the arm's excess "
          "beta samples over ABF carried by walkers born in C5.", "",
          "| window (ps) | f ABF | scheme | f all | f native | f born in C5 | sample share native / C5 / shoulder / other | "
          "samples / ABF's | B / E | per-seed B / E median |", "|---|---|---|---|---|---|---|---|---|---|"]
    for i, w in enumerate(P.CONTEXT):
        for arm in ("bd", "smc"):
            r = J[arm]["PV2_context"][i]
            bs = np.array(r["B_over_E_seeds"], float); ok = np.isfinite(bs) & (np.array(r["E_seeds"]) > 0)
            L.append(f"| {w[0]:g}-{w[1]:g} | {r['f_abf']:.3f} | {NAME[arm]} | {r['f_fr']:.3f} | {r['f_fr_native']:.3f} | "
                     f"{r['f_born_c5']:.3f} | " + " / ".join(f"{100 * v:.1f}" for v in r["share"]) + f" % | "
                     f"{r['n_ratio_fr_abf']:.2f} | **{r['B_over_E']:.2f}** | "
                     f"{np.median(bs[ok]) if ok.any() else float('nan'):.2f} ({int(ok.sum())}/16 seeds with E > 0) |")
    L += ["", "## Shoulder mean force of the samples taken inside the window (accounting)", "",
          "Segment error = integral over the shoulder cells of (window mean force - reference), kJ/mol, seeds pooled; "
          "moved = |native - all| / |ABF - all|.", "",
          "| window (ps) | ABF | scheme | all samples | native only | born in C5 only | moved |", "|---|---|---|---|---|---|---|"]
    for i, w in enumerate(P.CONTEXT):
        for arm in ("bd", "smc"):
            r = J[arm]["PV3_context"][i]
            L.append(f"| {w[0]:g}-{w[1]:g} | {r['e_abf']:+.2f} | {NAME[arm]} | {r['e_fr_all']:+.2f} | {r['e_fr_native']:+.2f} | "
                     f"{r['e_fr_born_c5']:+.2f} | {r['moved']:.2f} |")
    L += ["", "## Walkers by tag (seed median share of the 2048)", "",
          "| t (ps) | scheme | " + " | ".join(P.TAGS) + " |", "|---|---|" + "---|" * len(P.TAGS)]
    for tt in J["bd"]["tags"]:
        for arm in ("bd", "smc"):
            L.append(f"| {tt} | {NAME[arm]} | " + " | ".join(f"{100 * v:.1f} %" for v in J[arm]["tags"][tt]) + " |")
    L += ["", "## One selection step and the dynamics between steps", "",
          "Opportunities in the window that replaced at least one walker. TV = total variation of the 24-cell walker "
          "histogram from uniform; KL = the engine's KDE KL (bandwidth 0.15 rad). 'between steps' = change of TV from "
          "the end of one step to the start of the next (0.5 ps of dynamics). The birth-death recorder run ends at 60 ps.", "",
          "| scheme, window (ps) | opportunities that fired | step lowers TV | TV unchanged | step lowers KL | median change of "
          "TV per step (relative) | of KL (relative) | median walkers replaced | sum over the window: steps | between steps | "
          "dynamics raises TV |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, lab in (("bd_5_60", "birth-death, 5-60"), ("smc_5_60", "SMC-WFR, 5-60"), ("smc_5_100", "SMC-WFR, 5-100")):
        r = J["one_step"][key]
        L.append(f"| {lab} | {r['n_fired']} of {r['n_opportunities']} | {100 * r['tv_down']:.1f} % | {100 * r['tv_same']:.1f} % | "
                 f"{100 * r['kl_down']:.1f} % | {r['med_dtv']:+.5f} ({100 * r['med_rel_dtv']:+.2f} %) | "
                 f"{r['med_dkl']:+.5f} ({100 * r['med_rel_dkl']:+.2f} %) | {r['med_events']:.0f} | {r['cum_dtv']:+.3f} | "
                 f"{r['cum_md']:+.3f} | {100 * r['md_up']:.1f} % |")
    L.append("")
    open(os.path.join(OUT, "RECORDER.md"), "w").write("\n".join(L))
    print("\n".join(L))
    if not a.no_fig:
        figure(J, os.path.join(OUT, "fig_recorder.png"))


if __name__ == "__main__":
    main()
