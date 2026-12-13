#!/usr/bin/env python3
"""Job files of the paper campaign's CPU benchmarks (configs/paper_campaign/jobs_<stage>.json).

    python scripts/paper_campaign/make_jobs.py smoke
    python scripts/paper_campaign/make_jobs.py prod     # only once every calibration decision is final

smoke (Phase 2, docs/paper_campaign/EXPERIMENT_PLAN.md sections 3 and 1): production size and horizon, 2 smoke seeds
per benchmark (never pilot or production seeds); all five methods at the anchor (kappa_0, sigma_0); FR and Linear
at the other sigma rungs (Linear-convention measurement); LTA Linear / Diffusion / SMC / FR under the R2 stop.

prod (Phase 4, PREREGISTRATION.md §4): the frozen configurations of results/paper_campaign/calibration/<b>/decision.json
(refused unless every tuned method there is final with a frozen rung), 32 production seeds, all five methods; SMC-FR
at gamma_SMC = gamma_FR (frozen, nominal); LTA also the four selection methods under the R2 stop; B2 also the
left-well init-sensitivity block (16 seeds, five methods).  Outputs results/paper_campaign/prod/<block>/<cell>/s<seed>.npz.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cells  # noqa: E402

SMOKE_SEEDS = {"gateway": [9700000, 9700001], "b2": [9710000, 9710001], "lta": [9720000, 9720001]}
PROD_SEEDS = {"gateway": list(range(9900000, 9900032)), "b2": list(range(9910000, 9910032)),
              "lta": list(range(9920000, 9920032))}
B2_LEFTWELL_SEEDS = list(range(9915000, 9915016))


def tag(j):
    t = f"m{j['mult']:g}_s{j['sigma']:g}"
    return t + ("_r2" if j.get("r2") else "")


def smoke():
    B = cells.benchmarks()
    jobs = []
    for b, seeds in SMOKE_SEEDS.items():
        s0 = B[b]["selection_anchor"]["sigma0"]
        cellsl = [(m, 1.0, s0, False) for m in cells.METHODS]
        cellsl += [(m, 1.0, s, False) for m in ("fr", "linear") for s in B[b]["sigma_rungs"][1:]]
        if b == "lta":
            cellsl += [(m, 1.0, s0, True) for m in ("fr", "linear", "laplacian", "smc")]
        for seed in seeds:
            for m, mult, s, r2 in cellsl:
                j = dict(bench=b, method=m, seed=seed, mult=mult, sigma=s, stage="smoke")
                if r2:
                    j["r2"] = True
                name = "abf" if m == "abf" else f"{m}_{tag(j)}"
                j["out"] = f"results/paper_campaign/smoke/{b}/{name}/s{seed}.npz"
                jobs.append(j)
    return jobs


def frozen_cells(b):
    """[(method, mult, sigma)] of the five production arms of benchmark b, from its final calibration decision."""
    B = cells.benchmarks()[b]
    p = os.path.join(ROOT, "results", "paper_campaign", "calibration", b, "decision.json")
    d = json.load(open(p))
    out = [("abf", 1.0, float(B["selection_anchor"]["sigma0"]))]
    for m in ("fr", "linear", "laplacian"):
        dm = d["methods"][m]
        if not dm.get("final") or dm.get("frozen") is None:
            raise SystemExit(f"{b} {m}: calibration not final or nothing frozen ({p})")
        out.append((m, float(dm["frozen"]["mult"]), float(dm["frozen"]["sigma"])))
    _, mu, sg = out[1]
    g_fr = cells.dose_knobs(B, "fr", mu, sg)[B["selection_anchor"]["gamma_knob"]]
    out.append(("smc", g_fr / float(B["selection_anchor"]["kappa0"]), float(B["selection_anchor"]["sigma0"])))
    return out


def prod():
    jobs = []
    for b, seeds in PROD_SEEDS.items():
        fc = frozen_cells(b)
        blocks = [(b, seeds, fc, {}, False)]
        if b == "lta":
            blocks.append(("lta_r2", seeds, [c for c in fc if c[0] != "abf"], {}, True))
        if b == "b2":
            blocks.append(("b2_leftwell", B2_LEFTWELL_SEEDS, fc, {"init": "left_well"}, False))
        for blk, sds, cl, ov, r2 in blocks:
            for seed in sds:
                for m, mult, s in cl:
                    j = dict(bench=b, method=m, seed=seed, mult=mult, sigma=s, stage="prod")
                    if ov:
                        j["cfg_overrides"] = dict(ov)
                    if r2:
                        j["r2"] = True
                    name = "abf" if m == "abf" else f"{m}_m{mult:.6g}_s{s:g}"
                    j["out"] = f"results/paper_campaign/prod/{blk}/{name}/s{seed}.npz"
                    jobs.append(j)
    return jobs


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    jobs = {"smoke": smoke, "prod": prod}[stage]()
    path = os.path.join(ROOT, "configs", "paper_campaign", f"jobs_{stage}.json")
    with open(path, "w") as f:
        json.dump(dict(stage=stage, generator="scripts/paper_campaign/make_jobs.py", jobs=jobs), f, indent=1)
        f.write("\n")
    print(f"wrote {os.path.relpath(path, ROOT)}: {len(jobs)} jobs")


if __name__ == "__main__":
    main()
