"""Paper campaign statistics (scripts/paper_campaign/stats.py; PREREGISTRATION §5).

  S1  Holm adjusted p-values on a textbook example; monotone, capped at 1, input order kept
  S2  bootstrap CI reproducible with the frozen seed, contains the sample median, +inf gives an infinite bound
  S3  Wilcoxon on log ratios matches scipy; a failed run (+inf) keeps the largest rank instead of raising
  S4  verdicts and equivalence follow the preregistered rules
"""
import os
import sys

import numpy as np
import pytest
from scipy import stats as sst

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts", "paper_campaign"))
import stats as S  # noqa: E402


def test_s1_holm():
    p = [0.01, 0.04, 0.03, 0.005]
    adj = S.holm(p)
    # sorted 0.005, 0.01, 0.03, 0.04 -> 4*0.005=0.02, 3*0.01=0.03, 2*0.03=0.06, 1*0.04=0.04 -> monotone 0.06
    assert adj.tolist() == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert S.holm([0.5, 0.9]).tolist() == pytest.approx([1.0, 1.0])


def test_s2_bootstrap():
    x = np.random.default_rng(1).normal(-0.2, 0.3, 32)
    a, b = S.boot_median_ci(x), S.boot_median_ci(x)
    assert a == b
    assert a[0] <= np.median(x) <= a[1]
    y = x.copy()
    y[:20] = np.inf
    lo, hi = S.boot_median_ci(y)
    assert np.isinf(hi) and not np.isnan(lo)


def test_s3_wilcoxon():
    rng = np.random.default_rng(2)
    ref = rng.uniform(1, 2, 32)
    m = ref * np.exp(rng.normal(-0.1, 0.2, 32))
    assert S.wilcoxon_logratio(m, ref) == pytest.approx(sst.wilcoxon(np.log(m / ref)).pvalue)
    m2 = m.copy()
    m2[0] = np.inf
    p = S.wilcoxon_logratio(m2, ref)
    assert 0 <= p <= 1
    assert S.wilcoxon_logratio(ref, ref) == 1.0


def test_s4_verdicts_and_equivalence():
    rng = np.random.default_rng(3)
    ref = rng.uniform(1, 2, 32)
    better = ref * 0.5 * np.exp(rng.normal(0, 0.05, 32))
    same = ref * np.exp(rng.normal(0, 0.02, 32))
    rows = S.family([S.compare(better, ref), S.compare(same, ref)])
    assert rows[0]["verdict"] == "better" and rows[0]["wins"] == 32
    assert rows[1]["verdict"] == "unresolved"
    assert S.equivalence(same, ref, 0.10)["equivalent"]
    assert not S.equivalence(better, ref, 0.10)["equivalent"]


def test_s5_prod_collector_failures_and_families():
    """collect.py prod on synthetic summaries: 6 benchmarks give 24 + 18 hypotheses; a seed declared failed counts
    against the arm that failed; undeclared gaps and extra seeds stop."""
    import collect as C
    rng = np.random.default_rng(4)
    seeds = list(range(100, 132))
    mk = lambda f: {s: {"I_F": float(f * rng.uniform(1, 2)), "I_F_u": 1.0, "e_F_T": 1.0, "R": 0.0} for s in seeds}  # noqa: E731
    benches = ("gateway", "b2", "lta", "alanine_phi", "alanine_psi", "alanine_2d")
    data = {b: {m: mk(0.5 if m != "abf" else 1.0) for m in ("abf",) + C.SEL} for b in benches}
    del data["lta"]["fr"][105]
    del data["lta"]["abf"][107]
    C.complete(data, {b: seeds for b in benches}, {"lta": {"fr": [105], "abf": [107]}})
    t = C.prod_table(data, {"x": (data["lta"], [("linear", "abf")], "I_F")})
    assert len(t["family1"]) == 24 and len(t["family2"]) == 18 and len(t["equivalence"]) == 6
    assert len(t["secondary"]) == 1 and "p" not in t["secondary"][0]
    fr = next(r for r in t["family1"] if r["benchmark"] == "lta" and r["method"] == "fr")
    assert fr["n"] == 32 and fr["wins"] == 31          # seed 105 (fr failed): G = +inf; 107 (abf failed): G = -1
    assert all(r["verdict"] == "better" for r in t["family1"])
    bad = {b: {m: dict(v) for m, v in a.items()} for b, a in data.items()}
    del bad["b2"]["smc"][110]
    with pytest.raises(SystemExit, match="missing seeds"):
        C.complete(bad, {b: seeds for b in benches}, {})
    bad["b2"]["smc"][999] = bad["b2"]["smc"][111]
    with pytest.raises(SystemExit, match="unexpected seeds"):
        C.complete(bad, {b: seeds for b in benches}, {})


def test_s6_failed_run_limits():
    """A failure counts against the arm that failed: G = +inf / -1 / 0, log ratio +inf / -inf / 0 (largest ranks)."""
    inf = np.inf
    G = S.paired_G([inf, 1.0, inf, 1.5], [1.0, inf, inf, 1.0])
    assert G[0] == inf and G[1] == -1.0 and G[2] == 0.0 and G[3] == pytest.approx(0.5)
    rng = np.random.default_rng(5)
    ref = rng.uniform(1, 2, 32)
    m = ref * np.exp(rng.normal(0, 0.1, 32))
    a, b = m.copy(), ref.copy()
    a[0] = inf
    p_m = S.wilcoxon_logratio(a, b)
    a, b = m.copy(), ref.copy()
    b[0] = inf
    p_r = S.wilcoxon_logratio(a, b)
    d = np.log(m / ref)
    big = np.abs(d[1:]).max() * 10 + 1
    assert p_m == pytest.approx(sst.wilcoxon(np.r_[big, d[1:]]).pvalue)
    assert p_r == pytest.approx(sst.wilcoxon(np.r_[-big, d[1:]]).pvalue)
    with pytest.raises(ValueError):
        S.paired_G([np.nan], [1.0])
