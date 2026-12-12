#!/usr/bin/env python3
"""Phase 2 smoke check of the CPU benchmarks (configs/paper_campaign/jobs_smoke.json).

Per (benchmark, seed):
  * every job finished (record status 'done'), its result loads through the accepted loader with every contract key
    and is finite;
  * pairing: equal force evaluations in every arm; equal selection opportunities in every fixed-schedule selection
    arm; every save before the arm's first replacement is bitwise equal to ABF's (M_all, C_all; LTA also
    M_prod, C_prod), and for LTA every save before the first opportunity (step 20 000) in every arm;
  * metrics: I_F (primary window), e_F(T), realised turnover R, score statistics, genealogy, throughput.
Gateway / B2 Linear convention (plan section 1): unchosen share and residual mean score, FR vs Linear, per rung.

    python scripts/paper_campaign/smoke_check.py            # -> results/paper_campaign/smoke/summary.{json,md}
"""
from __future__ import annotations

import collections
import json
import os
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "paper_campaign"))
import metrics  # noqa: E402

OUT = os.path.join(ROOT, "results", "paper_campaign", "smoke")


def arm_name(j):
    return os.path.basename(os.path.dirname(j["out"]))


def main():
    with open(os.path.join(ROOT, "configs", "paper_campaign", "jobs_smoke.json")) as f:
        jobs = json.load(f)["jobs"]
    groups = collections.defaultdict(list)
    for j in jobs:
        groups[(j["bench"], j["seed"])].append(j)
    rows, problems = [], []
    for (b, seed), js in sorted(groups.items()):
        loaded = {}
        for j in js:
            p = os.path.join(ROOT, j["out"])
            rp = p[:-4] + ".json"
            if not (os.path.exists(p) and os.path.exists(rp)):
                problems.append(f"{j['out']}: missing")
                continue
            rec = json.load(open(rp))
            if rec.get("status") != "done":
                problems.append(f"{j['out']}: status {rec.get('status')}")
                continue
            try:
                s, res, e, c = metrics.run_summary(b, p)
            except Exception as ex:  # noqa: BLE001
                problems.append(f"{j['out']}: {type(ex).__name__}: {ex}")
                continue
            for k in ("M_all", "C_all"):
                if not np.all(np.isfinite(res[k])):
                    problems.append(f"{j['out']}: non-finite {k}")
            if not (np.isfinite(e["e_F"]).all()):
                problems.append(f"{j['out']}: non-finite e_F")
            s.update(bench=b, seed=seed, arm=arm_name(j), method=j["method"], mult=j["mult"], sigma=j["sigma"],
                     r2=bool(j.get("r2")), us_per_walker_step=rec["us_per_walker_step"], wall_s=rec["wall_s"],
                     cpu=rec["cpu"], host=rec["host"], kappa=rec.get("kappa"), knobs=rec.get("knobs"))
            loaded[arm_name(j)] = (s, res, c)
            rows.append(s)
        if "abf" not in loaded:
            problems.append(f"{b} s{seed}: no ABF arm")
            continue
        sa, ra, _ = loaded["abf"]
        nfe = {a: v[0]["n_force_evals"] for a, v in loaded.items()}
        if len(set(nfe.values())) != 1:
            problems.append(f"{b} s{seed}: force evaluations differ {nfe}")
        opps = {a: v[0]["opps"] for a, v in loaded.items() if a != "abf" and not v[0]["r2"]}
        if len(set(opps.values())) != 1:
            problems.append(f"{b} s{seed}: opportunities differ {opps}")
        keys = ("M_all", "C_all") + (("M_prod", "C_prod") if b == "lta" else ())
        for a, (s, res, c) in loaded.items():
            if a == "abf":
                continue
            dc = c["deaths_cum"]
            i1 = int(np.argmax(dc > 0)) if np.any(dc > 0) else len(dc)
            if b == "lta":
                i_sel = int(np.searchsorted(np.asarray(res["save_step"]), 20000, side="left"))
                for k in keys:
                    if not np.array_equal(res[k][:i_sel], ra[k][:i_sel]):
                        problems.append(f"{b} s{seed} {a}: {k} differs from ABF before step 20000")
            for k in keys:
                if not np.array_equal(res[k][:i1], ra[k][:i1]):
                    problems.append(f"{b} s{seed} {a}: {k} differs from ABF before the first replacement "
                                    f"(save {i1})")
            s["pre_event_saves_identical"] = i1
    # tables
    tab = collections.defaultdict(list)
    for r in rows:
        tab[(r["bench"], r["arm"])].append(r)
    summary = []
    for (b, a), rs in sorted(tab.items()):
        abf = {r["seed"]: r for r in rows if r["bench"] == b and r["arm"] == "abf"}
        ratio = [r["I_F"] / abf[r["seed"]]["I_F"] for r in rs if r["seed"] in abf]
        med = lambda k: float(np.median([r[k] for r in rs if r.get(k) is not None]))  # noqa: E731
        d = dict(bench=b, arm=a, n=len(rs), I_F=med("I_F"), I_F_ratio_vs_abf=float(np.median(ratio)),
                 I_F_first_save_ratio=float(np.median([r["I_F_from_first_save"] / abf[r["seed"]]["I_F_from_first_save"]
                                                       for r in rs if r["seed"] in abf])),
                 e_F_T=med("e_F_T"), R=med("R"), opps=med("opps"), ess_win_min=med("ess_win_min"),
                 maxfam_win_max=med("maxfam_win_max"), us_per_walker_step=med("us_per_walker_step"),
                 wall_s=med("wall_s"), kappa=rs[0].get("kappa"), knobs=rs[0].get("knobs"))
        for k in ("unchosen_share", "mean_score", "nearclip_frac", "cap_bind_frac", "r2_t_stop"):
            if any(k in r for r in rs):
                d[k] = med(k)
        summary.append(d)
    cpu = sorted({r["cpu"] for r in rows})
    out = dict(problems=problems, n_runs=len(rows), cpu=cpu, summary=summary, rows=rows)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    lines = ["# Smoke summary (medians over the smoke seeds)", "", f"hardware: {', '.join(cpu)}; one single-threaded "
             f"process per run, all {len(rows)} runs of the job at once on one 128-core node", "",
             "| bench | arm | I_F | I_F / ABF | e_F(T) | R | ESS_w min | max fam | unchosen | mean S | near-clip | "
             "us / walker-step | wall s |", "|" + "---|" * 13]
    for d in summary:
        f = lambda k, fmt="{:.3g}": fmt.format(d[k]) if d.get(k) is not None and np.isfinite(d[k]) else "–"  # noqa: E731
        lines.append(f"| {d['bench']} | {d['arm']} | {f('I_F')} | {f('I_F_ratio_vs_abf')} | {f('e_F_T')} | {f('R')} | "
                     f"{f('ess_win_min')} | {f('maxfam_win_max')} | {f('unchosen_share')} | {f('mean_score')} | "
                     f"{f('nearclip_frac')} | {f('us_per_walker_step')} | {f('wall_s', '{:.0f}')} |")
    lines += ["", f"problems: {len(problems)}"] + [f"* {p}" for p in problems]
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("SMOKE_CHECK", "PASSED" if not problems else "FAILED", len(rows), "runs")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
