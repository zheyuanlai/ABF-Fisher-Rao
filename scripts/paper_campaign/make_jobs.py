#!/usr/bin/env python3
"""Job files of the paper campaign's CPU benchmarks (configs/paper_campaign/jobs_<stage>.json).

    python scripts/paper_campaign/make_jobs.py smoke

smoke (Phase 2, docs/paper_campaign/EXPERIMENT_PLAN.md sections 3 and 1): production size and horizon, 2 smoke seeds
per benchmark (never pilot or production seeds); all five methods at the anchor (kappa_0, sigma_0); FR and Linear
at the other sigma rungs (Linear-convention measurement); LTA Linear / Diffusion / SMC / FR under the R2 stop.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cells  # noqa: E402

SMOKE_SEEDS = {"gateway": [9700000, 9700001], "b2": [9710000, 9710001], "lta": [9720000, 9720001]}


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


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    jobs = {"smoke": smoke}[stage]()
    path = os.path.join(ROOT, "configs", "paper_campaign", f"jobs_{stage}.json")
    with open(path, "w") as f:
        json.dump(dict(stage=stage, generator="scripts/paper_campaign/make_jobs.py", jobs=jobs), f, indent=1)
        f.write("\n")
    print(f"wrote {os.path.relpath(path, ROOT)}: {len(jobs)} jobs")


if __name__ == "__main__":
    main()
