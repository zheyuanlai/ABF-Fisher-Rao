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

prod reads results/paper_campaign/prod/<block>/<cell>/s<seed>.json (blocks gateway, b2, lta and the secondary
b2_leftwell, lta_r2) and results/paper_campaign/alanine/prod_<cv>_b<k>_<arm>/raw/*.npz (arm from the stage name;
abf_w10 is ABF with the 10 ps ramp).  Every arm must hold exactly the preregistered seeds; a seed declared failed
twice in results/paper_campaign/prod/failures.json ({benchmark: {method: [seeds]}}) enters every comparison it is in
as G = +inf (I_M = +inf against a finite reference), never dropped; any other missing seed stops the collector.
Primary: Table 1 (families 1 and 2, equivalence) on the six benchmarks.  Secondary, outside both families and
labelled descriptive: each selection method vs ABF-w10 and ABF-w10 vs ABF (alanine), the R2 block vs the
fixed-schedule ABF and vs the same method on the fixed schedule (LTA), the left-well start (B2), and the alanine
uniform-weight Ī_F (co-reported column).  Per-arm medians and IQRs of Ī_F and e_F(T) for every block.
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


ALA_ARMS = ("abf", "abf_w10", "fr", "linear", "laplacian", "smc")
CPU_BLOCKS = {"gateway": "gateway", "b2": "b2", "lta": "lta", "b2_leftwell": "b2", "lta_r2": "lta"}
FAILED = float("inf")


def alanine_prod_runs(cv):
    """{arm: {seed: summary}} of the production stages prod_<cv>_b<k>_<arm>; the arm comes from the stage name and is
    checked against the run file's engine method (and the 10 ps ramp for abf_w10)."""
    import calibrate_alanine as CA
    refs, l2 = CA._refs()
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "paper_campaign", "alanine", f"prod_{cv}_b*", "raw",
                                           "*.npz"))):
        st = os.path.basename(os.path.dirname(os.path.dirname(f)))
        arm = st.split("_", 3)[3]
        if arm not in ALA_ARMS:
            raise SystemExit(f"{st}: unknown arm {arm}")
        per, meta = CA.summarise(f, refs[cv], l2)
        m = ALA_METHOD.get(meta["method"], meta["method"])
        if m != (arm if arm != "abf_w10" else "abf") or (arm == "abf_w10") != (int(meta["abf_warmup_steps"]) == 10000):
            raise SystemExit(f"{st}: engine method {meta['method']} / warm-up {meta['abf_warmup_steps']} "
                             f"do not match the arm {arm}")
        for sd, v in per.items():
            if sd in out.get(arm, {}):
                raise SystemExit(f"alanine {cv}: seed {sd} of {arm} twice")
            out.setdefault(arm, {})[sd] = v
    return out


def complete(data, expected, failures):
    """Check every arm holds exactly the expected seeds; failed-twice seeds (failures[bench][method]) get I = +inf.
    data {bench: {method: {seed: summary}}} is completed in place."""
    for b, arms in data.items():
        for m, runs in arms.items():
            fl = set(failures.get(b, {}).get(m, []))
            want = set(expected[b])
            extra = set(runs) - want
            if extra:
                raise SystemExit(f"{b} {m}: unexpected seeds {sorted(extra)}")
            miss = want - set(runs) - fl
            if miss:
                raise SystemExit(f"{b} {m}: missing seeds {sorted(miss)} (not declared failed in failures.json)")
            for sd in fl:
                if sd in runs:
                    raise SystemExit(f"{b} {m}: seed {sd} declared failed but has a run")
                runs[sd] = {k: FAILED for k in ("I_F", "I_F_u", "e_F_T", "R")}
    return data


def _pair(a, b, key):
    """Paired arrays over the common seeds; a seed where either side failed is the worst case for the first arm
    (x = +inf against a finite reference, PREREGISTRATION §4)."""
    common = sorted(set(a) & set(b))
    if set(a) != set(b):
        raise SystemExit("paired arms hold different seeds")
    x = np.array([a[s][key] for s in common], float)
    y = np.array([b[s][key] for s in common], float)
    bad = ~np.isfinite(x) | ~np.isfinite(y)
    if bad.any():
        y = y.copy()
        y[~np.isfinite(y)] = 1.0
        x = np.where(bad, FAILED, x)
    return x, y


def prod_table(primary, secondary):
    """primary {bench: {method: runs}} (abf + the four selection methods); secondary {name: (arms, [(m, ref)])} where
    arms maps the labels used in the pairs to runs.  Returns Table 1 (as table()) plus the secondary rows."""
    fam1, fam2, eq = [], [], []
    for b, arms in primary.items():
        for m in SEL:
            x, y = _pair(arms[m], arms["abf"], "I_F")
            fam1.append(dict(benchmark=b, method=m, ref="abf", **S.compare(x, y)))
        for m1, m2 in CONTRASTS:
            x, y = _pair(arms[m1], arms[m2], "I_F")
            fam2.append(dict(benchmark=b, method=m1, ref=m2, **S.compare(x, y)))
        x, y = _pair(arms["smc"], arms["fr"], "I_F")
        u, v = _pair(arms["smc"], arms["fr"], "e_F_T")
        eq.append(dict(benchmark=b, I_F=S.equivalence(x, y, 0.10), e_F_T=S.equivalence(u, v, 0.25)))
    S.family(fam1)
    S.family(fam2)
    sec = []
    for name, (arms, pairs, key) in secondary.items():
        for m, ref in pairs:
            x, y = _pair(arms[m], arms[ref], key)
            r = dict(block=name, method=m, ref=ref, metric=key, **S.compare(x, y))
            r["p_unadjusted"] = r.pop("p")
            sec.append(r)
    return dict(family1=fam1, family2=fam2, equivalence=eq, secondary=sec)


def arm_quartiles(blocks):
    q = lambda a: [float(v) for v in np.percentile(a, [25, 50, 75])]  # noqa: E731
    out = []
    for b, arms in blocks.items():
        for m, runs in arms.items():
            I = np.array([v["I_F"] for v in runs.values()], float)
            e = np.array([v["e_F_T"] for v in runs.values()], float)
            out.append(dict(block=b, method=m, n=len(runs), failed=int(np.sum(~np.isfinite(I))),
                            I_F_quartiles=q(I), e_F_T_quartiles=q(e)))
    return out


def prod():
    import cells
    import make_jobs as MJ
    fp = os.path.join(ROOT, "results", "paper_campaign", "prod", "failures.json")
    failures = json.load(open(fp)) if os.path.exists(fp) else {}
    blocks, expected = {}, {}
    for blk, bench in CPU_BLOCKS.items():
        blocks[blk] = cpu_runs(bench, f"prod/{blk}")
        expected[blk] = MJ.B2_LEFTWELL_SEEDS if blk == "b2_leftwell" else MJ.PROD_SEEDS[bench]
    for cv in ("phi", "psi", "2d"):
        blocks[f"alanine_{cv}"] = alanine_prod_runs(cv)
        s0 = {"phi": 9930000, "psi": 9931000, "2d": 9932000}[cv]
        expected[f"alanine_{cv}"] = list(range(s0, s0 + 32))
    want = {b: set(cells.METHODS) for b in blocks}
    want["lta_r2"] = set(SEL)
    for cv in ("phi", "psi", "2d"):
        want[f"alanine_{cv}"] = set(ALA_ARMS)
    for b in blocks:
        if set(blocks[b]) != want[b]:
            raise SystemExit(f"{b}: arms {sorted(blocks[b])} != {sorted(want[b])}")
    complete(blocks, expected, failures)
    primary = {b: {m: blocks[b][m] for m in ("abf",) + SEL}
               for b in ("gateway", "b2", "lta", "alanine_phi", "alanine_psi", "alanine_2d")}
    secondary = {}
    for cv in ("phi", "psi", "2d"):
        a = blocks[f"alanine_{cv}"]
        secondary[f"alanine_{cv}_vs_w10"] = (a, [(m, "abf_w10") for m in SEL] + [("abf_w10", "abf")], "I_F")
        secondary[f"alanine_{cv}_uniform_weight"] = (a, [(m, "abf") for m in SEL], "I_F_u")
    r2 = {f"{m}_r2": v for m, v in blocks["lta_r2"].items()}
    r2.update(blocks["lta"])
    secondary["lta_r2"] = (r2, [(f"{m}_r2", "abf") for m in SEL] + [(f"{m}_r2", m) for m in SEL], "I_F")
    secondary["b2_leftwell"] = (blocks["b2_leftwell"], [(m, "abf") for m in SEL], "I_F")
    t = prod_table(primary, secondary)
    t["arms"] = arm_quartiles(blocks)
    t["failures"] = failures
    return t


def markdown_secondary(rows):
    lines = ["| block | method | vs | metric | n | median G | 95 % CI | wins | p (unadjusted) |", "|" + "---|" * 9]
    for r in rows:
        lines.append(f"| {r['block']} | {r['method']} | {r['ref']} | {r['metric']} | {r['n']} | {r['median_G']:+.3f} | "
                     f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | {r['wins']}/{r['n']} | {r['p_unadjusted']:.3g} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("pilot-anchor", "prod"))
    a = ap.parse_args()
    if a.what == "prod":
        t = prod()
        out = os.path.join(ROOT, "results", "paper_campaign", "analysis", "prod")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "table1.json"), "w") as f:
            json.dump(t, f, indent=1, default=float)
        md = ("# Experiment I (production): Table 1, PREREGISTRATION §5\n\n" + markdown(t)
              + "\n## Secondary comparisons (descriptive: outside both Holm families)\n\n" + markdown_secondary(t["secondary"]))
        with open(os.path.join(out, "table1.md"), "w") as f:
            f.write(md)
        print(md)
        return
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
