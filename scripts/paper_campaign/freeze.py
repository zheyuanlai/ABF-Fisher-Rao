#!/usr/bin/env python3
"""Freeze the calibrated configurations (PREREGISTRATION §3, Table 2) from the final calibration decisions.

    python scripts/paper_campaign/freeze.py            # check + write results/paper_campaign/calibration/frozen.json
                                                       # and fill the §3 table of docs/paper_campaign/PREREGISTRATION.md

Reads results/paper_campaign/calibration/<b>/decision.json for b in gateway, b2, lta, alanine_phi, alanine_psi,
alanine_2d; refuses unless every tuned method (FR, Linear, Diffusion) of every benchmark is final with a frozen rung.
SMC-FR gets gamma_SMC = gamma_FR (the frozen FR rate, nominal).  frozen.json records each decision file's sha256 and
the engine knobs of every production arm.  The commit that adds frozen.json is the freeze commit.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cells  # noqa: E402

BENCH = ("gateway", "b2", "lta", "alanine_phi", "alanine_psi", "alanine_2d")
TUNED = ("fr", "linear", "laplacian")
CAL = os.path.join(ROOT, "results", "paper_campaign", "calibration")
BEGIN, END = "<!-- FROZEN TABLE BEGIN -->", "<!-- FROZEN TABLE END -->"


def frozen_table(cal=CAL):
    out, problems = {}, []
    for b in BENCH:
        p = os.path.join(cal, b, "decision.json")
        if not os.path.exists(p):
            problems.append(f"{b}: no decision.json")
            continue
        raw = open(p, "rb").read()
        d = json.loads(raw)
        B = cells.benchmarks()["alanine" if b.startswith("alanine") else b]
        a = B["selection_anchor"]
        arms = {}
        for m in TUNED:
            dm = d["methods"].get(m, {})
            if not dm.get("final") or dm.get("frozen") is None:
                problems.append(f"{b} {m}: not final or nothing frozen")
                continue
            f = dm["frozen"]
            knobs = cells.dose_knobs(B, m, f["mult"], f["sigma"])
            arms[m] = dict(mult=f["mult"], sigma=f["sigma"], knobs=knobs, ratio_median=f["ratio_median"],
                           R_median=f["R_median"], ess_min_median=f["ess_min_median"],
                           maxfam_max_median=f["maxfam_max_median"], wins=f.get("wins"))
        if "fr" in arms:
            g = arms["fr"]["knobs"][a["gamma_knob"]]
            arms["smc"] = dict(mult=g / float(a["kappa0"]), sigma=None, knobs={a["gamma_knob"]: g},
                               inherits="fr")
        out[b] = dict(decision=os.path.relpath(p, ROOT), decision_sha256=hashlib.sha256(raw).hexdigest(),
                      activity_floor_R=d.get("activity_floor_R"), arms=arms)
    return out, problems


def markdown(fz):
    lines = ["| benchmark | method | κ / κ₀ | σ | knobs | pilot median ratio | R | ESS min | max family |",
             "|" + "---|" * 9]
    for b, d in fz.items():
        for m in ("fr", "linear", "laplacian", "smc"):
            if m not in d["arms"]:
                continue
            r = d["arms"][m]
            kn = ", ".join(f"{k} {v:.6g}" for k, v in r["knobs"].items())
            if m == "smc":
                lines.append(f"| {b} | smc | (γ_FR) | – | {kn} | – | – | – | – |")
                continue
            lines.append(f"| {b} | {m} | {r['mult']:.6g} | {r['sigma']:g} | {kn} | {r['ratio_median']:.3f} | "
                         f"{r['R_median']:.3g} | {r['ess_min_median']:.3f} | {r['maxfam_max_median']:.3f} |")
    return "\n".join(lines)


def main():
    fz, problems = frozen_table()
    if problems:
        for p in problems:
            print("  *", p)
        raise SystemExit(f"not frozen: {len(problems)} problems")
    with open(os.path.join(CAL, "frozen.json"), "w") as f:
        json.dump(dict(generator="scripts/paper_campaign/freeze.py", benchmarks=fz), f, indent=1)
        f.write("\n")
    pr = os.path.join(ROOT, "docs", "paper_campaign", "PREREGISTRATION.md")
    s = open(pr).read()
    i, j = s.index(BEGIN), s.index(END)
    s = s[:i + len(BEGIN)] + "\n" + markdown(fz) + "\n" + s[j:]
    open(pr, "w").write(s)
    print(markdown(fz))
    print("wrote results/paper_campaign/calibration/frozen.json and PREREGISTRATION §3; commit both: that commit is "
          "the freeze")


if __name__ == "__main__":
    main()
