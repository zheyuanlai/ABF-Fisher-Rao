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
