"""POST HOC, EXPLORATORY (not preregistered; added 2026-12-13 after the LTA law check came out "not shown" for FR).

The preregistered law check (PREREGISTRATION section 6.2, wc_cpu.law_summary) compares ONE counter-noise block (parallel
engine, seeds +400-463) with ONE validated-serial block (seeds +500-563).  This script asks whether a difference there
is an engine effect or block-to-block sampling spread, using only records already on disk (no new runs):

* every counter-noise block at the fixed-replica N and horizon: law counter (+400-463), the 16-seed fixed block
  (+000-015) and the fixed-replica arms of the 32-seed confirmation (+300-331), replicate 0 (counter noise makes
  repeats bitwise identical in science);
* the serial block: law production (+500-563);
* per method (ABF, FR) and endpoint (Experiment I Ibar_F, final e_F): ratio of medians with wc_cpu.boot_ratio (the law
  check's own bootstrap, 10 000 resamples, default_rng(20261213)) and the two-sample KS test, for
  (i) all counter blocks pooled vs serial and (ii) every pair of blocks, including SAME-engine pairs.

Reading rule (set before this comparison was first run, 2026-12-13 ~17:25 SGT; the LTA law summary itself had been
seen): if same-engine pairs differ as much as the cross-engine pair, the law check's difference is treated as
sampling spread; if the counter blocks agree with each other and all differ from serial, it is treated as a possible
engine effect.  Every pair here is unpaired (disjoint seeds), there are 6 pairs x 2 endpoints x 2 methods per system,
and nothing is corrected for multiplicity: individual intervals excluding 1 are expected by chance.

  python -s scripts/paper_campaign/law_pooled_posthoc.py --system lta      # writes <out>/<system>/law/posthoc_pooled.json
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wc_cpu as W  # noqa: E402

BLOCKS = ("law_counter", "fixed_counter", "confirm_counter", "law_serial")
METRICS = ("Ibar_F_exp1", "final_e_F")


def collect(system, X, out_root):
    S = W.scfg(system, X)
    N, n_steps = int(S["N_fixed"]), int(S["n_steps_fixed"])
    blocks = {}
    for kind in ("law", "fixed", "confirm"):
        for r in W.load_records(system, kind, out_root):
            j = r["job"]
            if r["N"] != N or int(j["n_steps"]) != n_steps or int(j.get("replicate", 0)) != 0:
                continue
            if kind == "confirm" and j.get("role") != "fixed":
                continue        # the fixed-replica arms only (no arm chose N_fixed on either system)
            eng = "serial" if j["impl"] == "serial" else "counter"
            ep = r["endpoints"]
            blocks.setdefault(r["method"], {}).setdefault(f"{kind}_{eng}", {})[int(r["seed"])] = \
                [W.num(ep[m]) for m in METRICS]
    return blocks


def compare(a, b):
    from scipy.stats import ks_2samp
    br = W.boot_ratio(list(a), list(b))
    fa, fb = np.asarray(a, float), np.asarray(b, float)
    ks = ks_2samp(fa[np.isfinite(fa)], fb[np.isfinite(fb)])
    return dict(n=[len(a), len(b)], median=[float(np.median(a)), float(np.median(b))], ratio=br["ratio"],
                lo=br["lo"], hi=br["hi"], ks=float(ks.statistic), ks_p=float(ks.pvalue))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--system", required=True, choices=("gateway", "lta"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    X = W.load_config()
    out_root = a.out or W.OUT_ROOT
    blocks = collect(a.system, X, out_root)
    res = dict(system=a.system, status="POST HOC, EXPLORATORY: not preregistered, not a gate",
               doc=__doc__, blocks={}, pooled={}, pairs={})
    for m in X["law"]["methods"]:
        bm = blocks[m]
        res["blocks"][m] = {k: len(v) for k, v in bm.items()}
        for i, met in enumerate(METRICS):
            pooled = [x[i] for k in BLOCKS[:3] if k in bm for x in bm[k].values()]
            serial = [x[i] for x in bm["law_serial"].values()]
            res["pooled"].setdefault(m, {})[met] = compare(pooled, serial)
            for p, q in itertools.combinations([k for k in BLOCKS if k in bm], 2):
                res["pairs"].setdefault(m, {}).setdefault(met, {})[f"{p} vs {q}"] = compare(
                    [x[i] for x in bm[p].values()], [x[i] for x in bm[q].values()])
    for m in res["pooled"]:
        for met, d in res["pooled"][m].items():
            print(f"POOLED {a.system} {m} {met}: counter n={d['n'][0]} vs serial n={d['n'][1]}: ratio {d['ratio']:.3f}"
                  f" [{d['lo']:.3f}, {d['hi']:.3f}] KS {d['ks']:.3f} p {d['ks_p']:.3g}")
            for pr, e in res["pairs"][m][met].items():
                print(f"    {pr}: {e['ratio']:.3f} [{e['lo']:.3f}, {e['hi']:.3f}] KS {e['ks']:.3f} p {e['ks_p']:.3g}")
    if not a.no_write:
        W.C.write_json(os.path.join(out_root, a.system, "law", "posthoc_pooled.json"), res)


if __name__ == "__main__":
    main()
