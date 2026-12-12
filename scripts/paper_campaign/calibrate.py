#!/usr/bin/env python3
"""Phase 3 calibration of the paper campaign (docs/paper_campaign/EXPERIMENT_PLAN.md section 4.2), CPU benchmarks.

    python scripts/paper_campaign/calibrate.py jobs            # first pass -> configs/paper_campaign/jobs_pilot.json
    python scripts/paper_campaign/calibrate.py decide [--write-ext]
        # -> results/paper_campaign/calibration/<bench>/decision.json; with --write-ext, the edge-extension rungs the
        #    rule asks for -> configs/paper_campaign/jobs_pilot_ext<k>.json (k = 1, 2, ...); run, then decide again

The rule, applied identically to FR, Linear and Diffusion of every benchmark (SMC-FR is not tuned: it inherits the
frozen FR gamma):
  seeds      8 fresh pilot seeds per benchmark, every rung of every method and the ABF arm on the same seeds;
  first pass sigma in the benchmark's sigma rungs x kappa in {0.5, 1, 2} kappa_0;
  safety     median over seeds of the minimum windowed ancestor ESS/N >= 0.15 and of the maximum windowed family
             share <= 0.10; unsafe rungs are excluded;
  activity   a rung is inactive if its median realised turnover R = replaced / N is below 10 % of ABF-FR's median R at
             the anchor (kappa_0, sigma_0); inactive rungs are not eligible;
  objective  median over seeds of I_F(rung) / I_F(ABF), paired by seed; ties within 2 % of the best go to the lower
             median R;
  extension  at each sigma, if the best eligible kappa (by the objective) is the top rung, add 2 kappa (up to
             32 kappa_0); if it is the bottom rung, add kappa / 2 unless that rung is inactive; repeat until the best
             is interior;
  freeze     the safe, active rung with the lowest median ratio, whether or not it beats ABF.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "paper_campaign"))
import cells  # noqa: E402

PILOT_SEEDS = {"gateway": list(range(9800000, 9800008)), "b2": list(range(9810000, 9810008)),
               "lta": list(range(9820000, 9820008))}
TUNED = ("fr", "linear", "laplacian")
MULTS = (0.5, 1.0, 2.0)
MAX_MULT = 32.0
ESS_MIN, MAXFAM_MAX, ACTIVITY, TIE = 0.15, 0.10, 0.10, 0.02
OUT = os.path.join(ROOT, "results", "paper_campaign", "calibration")


def job(b, m, seed, mult, sigma, stage):
    j = dict(bench=b, method=m, seed=seed, mult=float(mult), sigma=float(sigma), stage=stage)
    name = "abf" if m == "abf" else f"{m}_m{mult:g}_s{sigma:g}"
    j["out"] = f"results/paper_campaign/pilot/{b}/{name}/s{seed}.npz"
    return j


def first_pass():
    B = cells.benchmarks()
    jobs = []
    for b, seeds in PILOT_SEEDS.items():
        s0 = B[b]["selection_anchor"]["sigma0"]
        for seed in seeds:
            jobs.append(job(b, "abf", seed, 1.0, s0, "pilot"))
            for m in TUNED:
                for s in B[b]["sigma_rungs"]:
                    for mu in MULTS:
                        jobs.append(job(b, m, seed, mu, s, "pilot"))
    return jobs


def _rung_rows(b):
    """{(method, mult, sigma): {seed: summary}} of every finished pilot run of benchmark b."""
    import metrics
    rows = {}
    for rp in glob.glob(os.path.join(ROOT, "results", "paper_campaign", "pilot", b, "*", "s*.json")):
        rec = json.load(open(rp))
        if rec.get("status") != "done":
            continue
        j = rec["job"]
        s, _, _, _ = metrics.run_summary(b, rp[:-5] + ".npz")
        key = (j["method"], float(j["mult"]), float(j["sigma"])) if j["method"] != "abf" else ("abf", 1.0, 0.0)
        rows.setdefault(key, {})[int(j["seed"])] = s
    return rows


def decide(b, write_ext=False):
    B = cells.benchmarks()[b]
    s0 = float(B["selection_anchor"]["sigma0"])
    seeds = PILOT_SEEDS[b]
    rows = _rung_rows(b)
    abf = rows.get(("abf", 1.0, 0.0), {})
    if set(abf) != set(seeds):
        raise SystemExit(f"{b}: ABF pilot arm incomplete ({len(abf)}/{len(seeds)})")
    anchor = rows.get(("fr", 1.0, s0), {})
    if set(anchor) != set(seeds):
        raise SystemExit(f"{b}: FR anchor rung incomplete ({len(anchor)}/{len(seeds)})")
    R_floor = ACTIVITY * float(np.median([anchor[s]["R"] for s in seeds]))
    rungs, incomplete = [], []
    for (m, mu, sg), per in sorted(rows.items()):
        if m == "abf":
            continue
        if set(per) != set(seeds):
            incomplete.append([m, mu, sg, len(per)])
            continue
        ratio = [per[s]["I_F"] / abf[s]["I_F"] for s in seeds]
        rec = dict(method=m, mult=mu, sigma=sg, ratio_median=float(np.median(ratio)), ratios=ratio,
                   wins=int(sum(r < 1.0 for r in ratio)), R_median=float(np.median([per[s]["R"] for s in seeds])),
                   ess_min_median=float(np.median([per[s]["ess_win_min"] for s in seeds])),
                   maxfam_max_median=float(np.median([per[s]["maxfam_win_max"] for s in seeds])),
                   e_F_T_ratio_median=float(np.median([per[s]["e_F_T"] / abf[s]["e_F_T"] for s in seeds])),
                   nearclip_median=float(np.median([per[s].get("nearclip_frac", np.nan) for s in seeds])),
                   kappa=cells.kappa_of(B, m, cells.dose_knobs(B, m, mu, sg)))
        if "unchosen_share" in per[seeds[0]]:
            rec["unchosen_share_median"] = float(np.median([per[s]["unchosen_share"] for s in seeds]))
        rec["safe"] = bool(rec["ess_min_median"] >= ESS_MIN and rec["maxfam_max_median"] <= MAXFAM_MAX)
        rec["active"] = bool(rec["R_median"] >= R_floor)
        rec["eligible"] = rec["safe"] and rec["active"]
        rungs.append(rec)
    out = dict(benchmark=b, rule=__doc__.split("The rule,")[1].strip(), pilot_seeds=seeds, activity_floor_R=R_floor,
               abf_I_F_median=float(np.median([abf[s]["I_F"] for s in seeds])), rungs=rungs, incomplete=incomplete,
               methods={})
    ext = []
    for m in TUNED:
        mr = [r for r in rungs if r["method"] == m]
        need = []
        for sg in sorted({r["sigma"] for r in mr}):
            at = sorted([r for r in mr if r["sigma"] == sg], key=lambda r: r["mult"])
            el = [r for r in at if r["eligible"]]
            if not el:
                continue
            best = min(el, key=lambda r: r["ratio_median"])
            mults = [r["mult"] for r in at]
            if best["mult"] == max(mults) and best["mult"] * 2 <= MAX_MULT:
                need.append((m, best["mult"] * 2, sg))
            elif best["mult"] == min(mults) and best["active"]:
                need.append((m, best["mult"] / 2, sg))
        ext += need
        el = [r for r in mr if r["eligible"]]
        if el:
            lo = min(r["ratio_median"] for r in el)
            tied = [r for r in el if r["ratio_median"] <= lo * (1 + TIE)]
            frz = min(tied, key=lambda r: r["R_median"])
        else:
            frz = None
        out["methods"][m] = dict(frozen=frz, pending_extension=[list(x) for x in need],
                                 final=bool(not need and not incomplete))
    os.makedirs(os.path.join(OUT, b), exist_ok=True)
    with open(os.path.join(OUT, b, "decision.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"{b}: activity floor R {R_floor:.4g}; ABF I_F median {out['abf_I_F_median']:.4g}")
    for m, d in out["methods"].items():
        fz = d["frozen"]
        best = "none" if fz is None else "mult %g sigma %g ratio %.3f R %.3g" % (fz["mult"], fz["sigma"],
                                                                                 fz["ratio_median"], fz["R_median"])
        print(f"  {m:10s} best {best}  pending {d['pending_extension']}")
    if write_ext and ext:
        k = 1 + len(glob.glob(os.path.join(ROOT, "configs", "paper_campaign", f"jobs_pilot_ext*_{b}.json")))
        jobs = [job(b, m, s, mu, sg, f"pilot_ext{k}") for (m, mu, sg) in ext for s in PILOT_SEEDS[b]]
        path = os.path.join(ROOT, "configs", "paper_campaign", f"jobs_pilot_ext{k}_{b}.json")
        with open(path, "w") as f:
            json.dump(dict(stage=f"pilot_ext{k}", generator="scripts/paper_campaign/calibrate.py decide --write-ext",
                           jobs=jobs), f, indent=1)
            f.write("\n")
        print(f"  wrote {os.path.relpath(path, ROOT)}: {len(jobs)} jobs")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["jobs", "decide"])
    ap.add_argument("--bench", nargs="*", default=list(PILOT_SEEDS))
    ap.add_argument("--write-ext", action="store_true")
    a = ap.parse_args()
    if a.what == "jobs":
        jobs = first_pass()
        path = os.path.join(ROOT, "configs", "paper_campaign", "jobs_pilot.json")
        with open(path, "w") as f:
            json.dump(dict(stage="pilot", generator="scripts/paper_campaign/calibrate.py jobs", jobs=jobs), f, indent=1)
            f.write("\n")
        print(f"wrote {os.path.relpath(path, ROOT)}: {len(jobs)} jobs")
    else:
        for b in a.bench:
            decide(b, a.write_ext)


if __name__ == "__main__":
    main()
