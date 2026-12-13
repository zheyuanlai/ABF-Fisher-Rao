#!/usr/bin/env python3
"""Experiment I statistics of the paper campaign, exactly as preregistered (docs/paper_campaign/PREREGISTRATION.md §5).

Per seed G = (I_M - I_ref) / I_ref.  Median G with a 95 % paired-bootstrap CI of the median (10 000 resamples over
seeds, numpy default_rng(20261213), percentile interval without interpolation), wins (G < 0).  Two-sided Wilcoxon
signed-rank test of log(I_M / I_ref) over seeds; Holm-Bonferroni within a family at familywise alpha 0.05; verdict
"better" (rejected, median G < 0), "worse" (rejected, median G > 0) or "unresolved".  Equivalence (SMC-FR vs FR only):
the bootstrap CI of median D = G inside +-margin.

A failed run (twice; PREREGISTRATION §4) enters as I = +inf and counts against the arm that failed, by the limit:
G = +inf if only the compared method failed (log ratio +inf), G = -1 if only the reference failed (log ratio -inf),
G = 0 if both failed (log ratio 0, a tie); infinite log ratios keep the largest |rank|.  Never dropped.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as st

BOOT_N, BOOT_SEED, ALPHA = 10000, 20261213, 0.05


def _check(I_m, I_ref):
    I_m, I_ref = np.asarray(I_m, float), np.asarray(I_ref, float)
    if I_m.shape != I_ref.shape:
        raise ValueError("paired arrays differ in shape")
    for a in (I_m, I_ref):
        if np.any(np.isnan(a)) or np.any(a == -np.inf) or np.any(a <= 0):
            raise ValueError("values must be positive (+inf marks a failed run)")
    return I_m, I_ref


def paired_G(I_m, I_ref):
    I_m, I_ref = _check(I_m, I_ref)
    fm, fr = np.isinf(I_m), np.isinf(I_ref)
    with np.errstate(invalid="ignore", divide="ignore"):
        G = (I_m - I_ref) / I_ref
    return np.where(fm & fr, 0.0, np.where(fm, np.inf, np.where(fr, -1.0, G)))


def boot_median_ci(x, n_boot=BOOT_N, seed=BOOT_SEED, level=0.95):
    """Percentile CI of the median over a paired-bootstrap resampling of seeds (inverted CDF: no interpolation, so a
    +inf entry gives an infinite bound instead of nan)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    med = np.median(x[idx], axis=1)
    a = (1 - level) / 2
    return (float(np.quantile(med, a, method="inverted_cdf")), float(np.quantile(med, 1 - a, method="inverted_cdf")))


def wilcoxon_logratio(I_m, I_ref):
    """Two-sided Wilcoxon signed-rank p of d = log(I_m / I_ref); an infinite d (failed run) keeps the largest rank."""
    I_m, I_ref = _check(I_m, I_ref)
    fm, fr = np.isinf(I_m), np.isinf(I_ref)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.log(I_m / I_ref)
    d = np.where(fm & fr, 0.0, np.where(fm, np.inf, np.where(fr, -np.inf, d)))
    fin = np.isfinite(d)
    if not fin.all():
        big = (np.abs(d[fin]).max() if fin.any() else 1.0) * 10 + 1
        d = np.where(fin, d, np.sign(d) * big)
    if np.all(d == 0):
        return 1.0
    return float(st.wilcoxon(d, alternative="two-sided").pvalue)


def holm(p):
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1), in the input order."""
    p = np.asarray(p, float)
    m = p.size
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def verdict(p_adj, median_G, alpha=ALPHA):
    if p_adj < alpha and median_G < 0:
        return "better"
    if p_adj < alpha and median_G > 0:
        return "worse"
    return "unresolved"


def compare(I_m, I_ref):
    """One paired comparison: the numbers of a Table 1 cell (before the family correction)."""
    G = paired_G(I_m, I_ref)
    lo, hi = boot_median_ci(G)
    I_m, I_ref = np.asarray(I_m, float), np.asarray(I_ref, float)
    q = lambda a: [float(v) for v in np.percentile(a, [25, 50, 75])]  # noqa: E731
    return dict(n=int(G.size), median_G=float(np.median(G)), ci=[lo, hi], wins=int(np.sum(G < 0)),
                p=wilcoxon_logratio(I_m, I_ref), I_m_quartiles=q(I_m), I_ref_quartiles=q(I_ref))


def family(rows):
    """Holm over a family: rows are dicts from compare(); adds p_holm and verdict in place."""
    adj = holm([r["p"] for r in rows])
    for r, a in zip(rows, adj):
        r["p_holm"] = float(a)
        r["verdict"] = verdict(a, r["median_G"])
    return rows


def equivalence(I_m, I_ref, margin):
    G = paired_G(I_m, I_ref)
    lo, hi = boot_median_ci(G)
    return dict(median_D=float(np.median(G)), ci=[lo, hi], margin=margin,
                equivalent=bool(-margin < lo and hi < margin))
