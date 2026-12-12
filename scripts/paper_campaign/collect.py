#!/usr/bin/env python3
"""Experiment I collector: per-seed run summaries -> the preregistered statistics (stats.py) -> Table 1 rows.

    python scripts/paper_campaign/collect.py prod                 # production (after the freeze)
    python scripts/paper_campaign/collect.py pilot-anchor         # dry run on pilot data: anchor rungs vs ABF

Sources (one summary per seed: I_F, e_F_T, R, ess_win_min, maxfam_win_max, ...):
  CPU benchmarks  results/paper_campaign/<stage>/<block>/<cell>/s<seed>.{json,npz} via metrics.run_summary; the cell's
                  method, mult and sigma come from the job record inside the .json;
  alanine         results/paper_campaign/alanine/<stage>/raw/*.npz via calibrate_alanine.summarise (every seed of a
                  batch file), the method from the file's meta.
Statistics (PREREGISTRATION §5): family 1 = every selection method vs ABF on every benchmark, Holm; family 2 = FR vs
Diffusion, FR vs Linear, SMC-FR vs FR, Holm; equivalence SMC-FR vs FR (I_F +-10 %, e_F(T) +-25 %).  Seeds missing in
one arm of a comparison are reported, and the comparison uses the seeds present in both (production requires none
missing; see audit.py).
Outputs results/paper_campaign/analysis/<name>/table1.{json,md}.  Needs Python >= 3.12 (ltafl env).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats as S  # noqa: E402

SEL = ("fr", "linear", "laplacian", "smc")
CONTRASTS = (("fr", "laplacian"), ("fr", "linear"), ("smc", "fr"))
ALA_METHOD = {"abf": "abf", "fr_uniform": "fr", "linear_uniform": "linear", "diffusion_uniform": "laplacian",
              "smc_uniform": "smc"}


def cpu_runs(bench, stage_glob, pick=None):
    """{method: {seed: summary}} of the CPU runs matching results/paper_campaign/<stage_glob>/*/s*.json.
    pick(method, mult, sigma) -> bool keeps a cell (default: every cell; then one cell per method is required)."""
    import metrics
    out, cells = {}, {}
    for rp in sorted(glob.glob(os.path.join(ROOT, "results", "paper_campaign", stage_glob, "*", "s*.json"))):
        rec = json.load(open(rp))
        if rec.get("status") != "done":
            continue
        j = rec["job"]
        if pick is not None and not pick(j["method"], float(j["mult"]), float(j["sigma"])):
            continue
        cells.setdefault(j["method"], set()).add((float(j["mult"]), float(j["sigma"])))
        s, _, _, _ = metrics.run_summary(bench, rp[:-5] + ".npz")
        out.setdefault(j["method"], {})[int(j["seed"])] = s
    for m, c in cells.items():
        if len(c) != 1:
            raise SystemExit(f"{bench} {stage_glob}: method {m} has {len(c)} cells {sorted(c)}; pass a pick rule")
    return out


def alanine_runs(cv, stage_glob, pick=None):
    import calibrate_alanine as CA
    refs, l2 = CA._refs()
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "paper_campaign", "alanine", stage_glob, "raw", "*.npz"))):
        st = os.path.basename(os.path.dirname(os.path.dirname(f)))
        if pick is not None and not pick(st):
            continue
        per, meta = CA.summarise(f, refs[cv], l2)
        m = ALA_METHOD.get(meta["method"], meta["method"])
        for s, v in per.items():
            if s in out.get(m, {}):
                raise SystemExit(f"alanine {cv}: seed {s} of {m} twice")
            out.setdefault(m, {})[s] = v
    return out


def _paired(a, b, key):
    common = sorted(set(a) & set(b))
    return (np.array([a[s][key] for s in common]), np.array([b[s][key] for s in common]), common,
            sorted(set(a) ^ set(b)))


def table(data):
    """data: {benchmark: {method: {seed: summary}}} -> dict with family 1, family 2, equivalence rows."""
    fam1, fam2, eq = [], [], []
    for b, arms in data.items():
        if "abf" not in arms:
            continue
        for m in SEL:
            if m not in arms:
                continue
            x, y, seeds, miss = _paired(arms[m], arms["abf"], "I_F")
            fam1.append(dict(benchmark=b, method=m, ref="abf", missing=miss, **S.compare(x, y)))
        for m1, m2 in CONTRASTS:
            if m1 in arms and m2 in arms:
                x, y, seeds, miss = _paired(arms[m1], arms[m2], "I_F")
                fam2.append(dict(benchmark=b, method=m1, ref=m2, missing=miss, **S.compare(x, y)))
        if "smc" in arms and "fr" in arms:
            x, y, _, _ = _paired(arms["smc"], arms["fr"], "I_F")
            u, v, _, _ = _paired(arms["smc"], arms["fr"], "e_F_T")
            eq.append(dict(benchmark=b, I_F=S.equivalence(x, y, 0.10), e_F_T=S.equivalence(u, v, 0.25)))
    S.family(fam1)
    S.family(fam2)
    return dict(family1=fam1, family2=fam2, equivalence=eq)


def markdown(t):
    lines = ["| benchmark | method | vs | n | median G | 95 % CI | wins | p (Holm) | verdict |", "|" + "---|" * 9]
    for fam in ("family1", "family2"):
        for r in t[fam]:
            lines.append(f"| {r['benchmark']} | {r['method']} | {r['ref']} | {r['n']} | {r['median_G']:+.3f} | "
                         f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | {r['wins']}/{r['n']} | {r['p_holm']:.3g} | "
                         f"{r['verdict']} |")
    lines += ["", "| benchmark | SMC-FR vs FR: I_F median D [CI] | equivalent (±10 %) | e_F(T) median D [CI] | "
                  "equivalent (±25 %) |", "|---|---|---|---|---|"]
    for e in t["equivalence"]:
        a, b = e["I_F"], e["e_F_T"]
        lines.append(f"| {e['benchmark']} | {a['median_D']:+.3f} [{a['ci'][0]:+.3f}, {a['ci'][1]:+.3f}] | "
                     f"{a['equivalent']} | {b['median_D']:+.3f} [{b['ci'][0]:+.3f}, {b['ci'][1]:+.3f}] | "
                     f"{b['equivalent']} |")
    return "\n".join(lines) + "\n"


def pilot_anchor():
    """Dry run of the whole chain on pilot data: each tuned method at the anchor (kappa_0, sigma_0) vs ABF."""
    import cells
    data = {}
    for b in ("gateway", "b2", "lta"):
        s0 = float(cells.benchmarks()[b]["selection_anchor"]["sigma0"])
        keep = lambda m, mu, sg, s0=s0: m == "abf" or (mu == 1.0 and sg == s0)  # noqa: E731
        d = cpu_runs(b, f"pilot/{b}", keep)
        if d:
            data[b] = d
    for cv in ("phi", "psi", "2d"):
        keep = lambda st, cv=cv: st in (f"pilot_{cv}_abf", f"pilot_{cv}_fr_m1_s0.15", f"pilot_{cv}_linear_m1_s0.15",  # noqa: E731
                                        f"pilot_{cv}_laplacian_m1_s0.15")
        try:
            d = alanine_runs(cv, f"pilot_{cv}_*", keep)
        except SystemExit as e:
            print(f"alanine {cv}: {e}")
            continue
        if "abf" in d:
            data[f"alanine_{cv}"] = d
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("pilot-anchor", "prod"))
    a = ap.parse_args()
    if a.what == "prod":
        raise SystemExit("prod: written with the production stage layout, after the freeze")
    data = pilot_anchor()
    t = table(data)
    out = os.path.join(ROOT, "results", "paper_campaign", "analysis", a.what)
    os.makedirs(out, exist_ok=True)
    t["seeds"] = {b: {m: len(v) for m, v in arms.items()} for b, arms in data.items()}
    with open(os.path.join(out, "table1.json"), "w") as f:
        json.dump(t, f, indent=1, default=float)
    md = markdown(t)
    with open(os.path.join(out, "table1.md"), "w") as f:
        f.write(f"# {a.what}: EXPLORATORY dry run of the Experiment I chain (pilot seeds, anchor rungs)\n\n" + md)
    print(md)
    print("seeds per arm:", t["seeds"])


if __name__ == "__main__":
    main()
