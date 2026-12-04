"""gateway_smc_numba: the three-arm gateway engine (ABF, ABF + birth-death FR, ABF + SMC-WFR).

T1  with only ABF and BD arms the engine is BITWISE the accepted gateway_numba engine;
T2  adding SMC arms does not change the ABF / BD arms (separate random stream);
T3  grouped systematic resampling: offspring counts sum to K, each is floor or ceil of K w_i, the
    expectation is K w_i (unbiased), and a bin's population stays within one walker of its expectation;
T4  the weights are the exact Fisher-Rao solution on the histogram: w_k ~ H_{b_k}^(alpha-1), alpha = exp(-strength);
    strength 0 changes nothing, a large strength equalises the occupied bins;
T5  the gather index keeps survivors in place and realises exactly the offspring counts;
T6  multinomial resampling has the same expectation;
T7  repeated selection (no dynamics) drives a non-uniform sample to the uniform histogram at the FR rate.

Run on CPU:  CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_gateway_smc_numba.py -q
"""
import math
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import gateway_numba as gn            # noqa: E402
import gateway_smc_numba as gs        # noqa: E402

CELL = dict(beta=16.0, H=0.5, omega_out=1.0, omega_in=32.0, s=0.1, dt=4e-4)
FR = dict(gamma=1.5, eta=0.1, fr_every=10, score_clip=3.0, max_event_fraction=0.08, ramp_steps=500.0, cap_min=1,
          min_count=1.0)


def _work(n, nb):
    i64 = lambda m: np.empty(m, dtype=np.int64)
    return dict(bins=i64(n), H=np.zeros(nb), fac=np.zeros(nb), order=i64(n), sorted_idx=i64(n), start=i64(nb),
                off=i64(n), sel=i64(n), dead=i64(n), extra=i64(n), cum=np.empty(n))


def test_t1_abf_bd_bitwise_accepted_engine():
    N, n = 96, 4000
    ref = gn.run_ladder_point(31, N, n, [("abf", False, 180), ("fr", True, 180), ("abf45", False, 45), ("fr45", True, 45)],
                              CELL, FR, ess_window=1000)
    arms = [dict(name="abf", kind="abf", n_bins=180), dict(name="fr", kind="bd", n_bins=180),
            dict(name="abf45", kind="abf", n_bins=45), dict(name="fr45", kind="bd", n_bins=45)]
    out = gs.run(31, N, n, arms, CELL, FR, ess_window=1000)
    assert np.array_equal(out["save_at"], ref["save_at"])
    for k in ("M", "C", "ess", "wmax", "P"):
        assert np.array_equal(out[k], ref[k]), k
    assert np.array_equal(out["X_final"], ref["X_final"]) and np.array_equal(out["Y_final"], ref["Y_final"])
    assert out["repl"][1, -1] > 0 and out["repl"][0, -1] == 0


def test_t2_smc_arms_do_not_perturb_the_others():
    N, n = 96, 4000
    base = [dict(name="abf", kind="abf"), dict(name="bd", kind="bd")]
    extra = [dict(name="smc", kind="smc", fr_bins=45), dict(name="smc_post", kind="smc", fr_bins=45, predep=False),
             dict(name="smc_mn", kind="smc", fr_bins=20, resampler="multinomial")]
    a = gs.run(7, N, n, base, CELL, FR)
    b = gs.run(7, N, n, base + extra, CELL, FR)
    for k in ("M", "C", "ess", "repl"):
        assert np.array_equal(a[k], b[k][:2]), k
    assert np.array_equal(a["X_final"], b["X_final"][:2])
    # the SMC arms did something, and the total population is conserved
    assert np.all(b["repl"][2:, -1] > 0)
    assert np.allclose(b["marg"].sum(-1), N)
    # every completed step deposits N walkers
    assert np.allclose(b["C"][:, -1].sum(-1), N * n)


def test_t3_systematic_law():
    rng = np.random.Generator(np.random.PCG64(5))
    n, nb = 257, 12
    X = np.concatenate([rng.normal(-1.0, 0.25, 200), rng.uniform(-1.8, 1.8, 57)])
    X = np.clip(X, -1.79, 1.79)
    w = _work(n, nb)
    strength = 0.8
    tot = gs.smc_weights(X, n, nb, gs.XMIN, gs.XMAX, strength, w["bins"], w["H"], w["fac"])
    Kw = n * w["fac"][w["bins"]] / tot
    assert abs(Kw.sum() - n) < 1e-9
    bins, H = w["bins"].copy(), w["H"].copy()
    exp_bin = np.array([Kw[bins == j].sum() for j in range(nb)])
    acc = np.zeros(n)
    reps = 20000
    for _ in range(reps):
        gs.smc_offspring_systematic(bins, n, nb, H, w["fac"], tot, rng, w["order"], w["sorted_idx"], w["start"], w["off"])
        off = w["off"]
        assert off.sum() == n
        assert np.all(off >= np.floor(Kw + 1e-12)) and np.all(off <= np.ceil(Kw - 1e-12))
        got_bin = np.bincount(bins, weights=off, minlength=nb)
        assert np.all(np.abs(got_bin - exp_bin) < 1.0 + 1e-9)
        acc += off
    mean = acc / reps
    # offspring are in {floor, ceil}: Bernoulli around the mean, se <= 0.5 / sqrt(reps)
    assert np.max(np.abs(mean - Kw)) < 6 * 0.5 / math.sqrt(reps)
    # bin-level unbiasedness, much tighter (bin totals fluctuate by < 1)
    bm = np.array([mean[bins == j].sum() for j in range(nb)])
    assert np.max(np.abs(bm - exp_bin)) < 6 * 0.5 / math.sqrt(reps)


def test_t4_weights_are_the_exact_fr_solution():
    rng = np.random.Generator(np.random.PCG64(9))
    n, nb = 300, 9
    X = rng.normal(0.3, 0.5, n).clip(-1.79, 1.79)
    w = _work(n, nb)
    for strength in (1e-3, 0.3, 5.0):
        alpha = math.exp(-strength)
        tot = gs.smc_weights(X, n, nb, gs.XMIN, gs.XMAX, strength, w["bins"], w["H"], w["fac"])
        H = w["H"]
        occ = H > 0
        assert np.allclose(w["fac"][occ], H[occ] ** (alpha - 1.0), rtol=1e-12)
        assert abs(tot - (H[occ] ** alpha).sum()) < 1e-9 * tot
        # new expected bin masses  = H^alpha / sum H^alpha: the FR flow mu <- mu^alpha / Z on the histogram
        mass = H * w["fac"] / tot
        assert np.allclose(mass[occ], H[occ] ** alpha / (H[occ] ** alpha).sum(), rtol=1e-12)
    # strength 0: no replacement at all
    assert gs.smc_wfr_select(X, n, nb, gs.XMIN, gs.XMAX, 0.0, 0, rng, **w) == 0
    # huge strength: alpha -> 0, the occupied bins are equalised (within one walker)
    nrep = gs.smc_wfr_select(X, n, nb, gs.XMIN, gs.XMAX, 50.0, 0, rng, **w)
    assert nrep > 0
    newH = np.bincount(w["bins"][w["sel"]], minlength=nb)
    k = int((np.bincount(w["bins"], minlength=nb) > 0).sum())
    assert np.all(np.abs(newH[newH > 0] - n / k) < 1.0 + 1e-9) and (newH > 0).sum() == k


def test_t5_gather_keeps_survivors_and_realises_offspring():
    rng = np.random.Generator(np.random.PCG64(2))
    n, nb = 128, 7
    X = rng.normal(-0.5, 0.6, n).clip(-1.79, 1.79)
    w = _work(n, nb)
    for _ in range(200):
        nrep = gs.smc_wfr_select(X, n, nb, gs.XMIN, gs.XMAX, 1.0, 0, rng, **w)
        off, sel = w["off"], w["sel"]
        assert np.array_equal(np.bincount(sel, minlength=n), off)
        surv = off >= 1
        assert np.all(sel[surv] == np.arange(n)[surv])
        assert nrep == int((off == 0).sum())


def test_t6_multinomial_expectation():
    rng = np.random.Generator(np.random.PCG64(3))
    n, nb = 64, 5
    X = rng.normal(-0.5, 0.6, n).clip(-1.79, 1.79)
    w = _work(n, nb)
    tot = gs.smc_weights(X, n, nb, gs.XMIN, gs.XMAX, 0.7, w["bins"], w["H"], w["fac"])
    Kw = n * w["fac"][w["bins"]] / tot
    acc = np.zeros(n)
    reps = 20000
    for _ in range(reps):
        gs.smc_multinomial(w["bins"], n, w["fac"], tot, rng, w["sel"], w["cum"])
        acc += np.bincount(w["sel"], minlength=n)
    assert np.max(np.abs(acc / reps - Kw)) < 6 * np.sqrt(Kw.max() / reps)


def test_t7_repeated_selection_follows_the_fr_flow():
    """Without dynamics the bin masses obey m_j(t) ~ m_j(0)^exp(-g t) (up to resampling noise)."""
    rng = np.random.Generator(np.random.PCG64(4))
    n, nb = 20000, 6
    edges = np.linspace(gs.XMIN, gs.XMAX, nb + 1)
    m0 = np.array([0.40, 0.25, 0.15, 0.10, 0.06, 0.04])
    counts = np.round(m0 * n).astype(int)
    X = np.concatenate([rng.uniform(edges[j] + 1e-6, edges[j + 1] - 1e-6, c) for j, c in enumerate(counts)])
    n = X.size
    w = _work(n, nb)
    strength, k = 0.05, 30
    for _ in range(k):
        if gs.smc_wfr_select(X, n, nb, gs.XMIN, gs.XMAX, strength, 0, rng, **w) > 0:
            X = X[w["sel"]].copy()
    m = np.bincount(np.clip(((X - gs.XMIN) / (gs.XMAX - gs.XMIN) * nb).astype(int), 0, nb - 1), minlength=nb) / n
    a = math.exp(-strength * k)
    expect = (counts / n) ** a
    expect /= expect.sum()
    assert np.max(np.abs(m - expect)) < 5e-4 + 3.0 / n * k ** 0.5
