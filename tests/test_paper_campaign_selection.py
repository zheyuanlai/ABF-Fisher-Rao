"""Paper campaign (docs/paper_campaign/EXPERIMENT_PLAN.md section 3): selection-law and kernel tests of the five
methods in the numba engines (gateway, LTA, B2) and the torch periodic helpers of the alanine engines.

  T1  constant density -> zero score (FR, Linear, Diffusion; gateway, LTA, B2, alanine helpers)
  T2  Linear and FR scores agree to first order near uniform: |S_lin - S_FR| = O(eps^2)
  T3  Diffusion: a density maximum gets a positive (death) score; with the image kernel the first-mode score
      amplitude is a lambda_1 eps exp(-lambda_1 sigma^2 / 2) (gateway Neumann, LTA periodic, alanine periodic + torus)
  T4  empirically centred scores sum to zero (LTA FR / Linear / Diffusion, gateway Diffusion, alanine helper)
  T5  every selection step preserves the population (gateway FR / SMC, LTA SMC, B2 SMC)
  T6  image kernels: reflect-symmetric (gateway, B2) / circulant (LTA, alanine); a uniform sample stays uniform up to
      the walls; at narrow bandwidth they equal the historical kernels
  T7  zero strength reproduces ABF bitwise (gateway, LTA, B2 for every selection method)
  T9  full configurations are cloned: every post-selection (x, y) pair is a pre-selection pair (gateway, B2)
  T10 replacement counters agree with an independent recount (gateway histogram, LTA event log)
  T11 systematic offspring law: floor/ceil of N w per walker, every cell within one walker of its expectation,
      unbiased over the uniform draws (gateway, LTA, B2 SMC-FR kernels)
  T12 no reference leakage: the selection functions read no file and name no reference
  T13 continuum limit: repeated birth-death selection (no dynamics) damps the first Fourier mode at the linearised
      rate kappa = gamma m(sigma) (FR, Linear) / gamma a lambda_1 m(sigma) (Diffusion); with Brownian moves of
      diffusivity D the Diffusion arm damps it at (D + gamma a m(sigma)) lambda_1 (heat-equation acceleration)

Run (NSCC, scripts/laplacian_baselines/nscc/env.sh): python -m pytest tests/test_paper_campaign_selection.py -q
"""
import inspect
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import gateway_ladder_numba as gl  # noqa: E402
import lta_ladder_numba as E  # noqa: E402
import threewell_numba as TW  # noqa: E402

TWO_PI = 2.0 * math.pi


# ------------------------------------------------------------------------------------------------ helpers
def quantile_sample(pdf, lo, hi, N, ngrid=200001):
    """Deterministic sample (inverse CDF at the midpoints (i + 1/2) / N) of the density pdf on [lo, hi]."""
    x = np.linspace(lo, hi, ngrid)
    f = pdf(x)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))])
    cdf /= cdf[-1]
    return np.interp((np.arange(N) + 0.5) / N, cdf, x)


def lta_scores(phi, bw, method, scale=1.0, clip=50.0, kernel="images", ng=180):
    """LTA engine score functions on walkers phi in [-pi, pi)."""
    N = phi.size
    Kk, grid, dphi = (E.kde_matrix_images if kernel == "images" else E.kde_matrix)(ng, bw)
    jn = (np.floor((phi + math.pi) / dphi).astype(np.int64)) % ng
    grid0 = -math.pi + 0.5 * dphi
    qv = 1.0 / (ng * dphi)
    cnt = np.zeros(ng); pk = np.empty(ng); raw = np.empty(N); sc = np.empty(N)
    touched = np.empty(ng, np.int64); p2 = np.empty(ng)
    E._fr_score(phi, jn, N, ng, dphi, Kk, grid0, qv, math.log(qv), clip, cnt, pk, raw, sc, touched)
    if method == "linear":
        E._linear_score(phi, N, ng, dphi, pk, grid0, qv, clip, raw, sc)
    elif method == "laplacian":
        E._laplacian_score(phi, N, ng, dphi, pk, grid0, scale, clip, raw, sc, p2)
    return sc.copy(), pk.copy()


def gw_scores(X, bw, method, scale=1.0, clip=50.0, kernel="images"):
    dx = gl.grid_dx()
    p = np.zeros(gl.N_GRID); hist = np.zeros(gl.N_GRID); S = np.empty(X.size)
    if kernel == "images":
        gl.kde_density_mat(X, X.size, gl.neumann_image_kernel_matrix(bw, dx), dx, p, hist)
    else:
        kern, r = gl.gaussian_kernel_np(bw, dx)
        gl.kde_density(X, X.size, kern, r, dx, p, hist)
    if method == "fr":
        gl.uniform_scores(X, X.size, p, dx, clip, S)
    elif method == "linear":
        gl.linear_scores(X, X.size, p, dx, clip, S)
    else:
        gl.laplacian_scores(X, X.size, p, dx, scale, clip, S)
    return S, p


# ------------------------------------------------------------------------------------------------ T1
def test_t1_constant_density_zero_score():
    dx = gl.grid_dx()
    G = gl.N_GRID
    p = np.full(G, 1.0 / (dx * (G - 1)))
    X = np.linspace(gl.XMIN, gl.XMAX, 997)
    for fn in (gl.uniform_scores, gl.linear_scores):
        S = np.empty(X.size)
        fn(X, X.size, p, dx, 3.0, S)
        assert np.abs(S).max() < 1e-12
    S = np.empty(X.size)
    gl.laplacian_scores(X, X.size, p, dx, 1.0, 3.0, S)
    assert np.abs(S).max() < 1e-12
    # LTA: equally spaced walkers on the bin centres -> flat KDE (circulant kernel) -> zero scores
    ng = 180
    phi = -math.pi + (np.arange(ng * 8) + 0.5) * (TWO_PI / (ng * 8))
    for m in ("fr", "linear", "laplacian"):
        sc, _ = lta_scores(phi, 0.3, m)
        assert np.abs(sc).max() < 1e-9, m
    # alanine helpers
    torch = pytest.importorskip("torch")
    from alkanes import periodic as per
    from alkanes.core import _recentered_clipped_score
    grid, dphi = per.periodic_grid(97, dtype=torch.float64)
    p = torch.full((1, 97), 1.0 / TWO_PI, dtype=torch.float64)
    assert float(per.periodic_laplacian(p, dphi).abs().max()) < 1e-12
    raw = torch.zeros(1, 50, dtype=torch.float64)
    assert float(_recentered_clipped_score(raw, 2.0).abs().max()) == 0.0


# ------------------------------------------------------------------------------------------------ T2
def test_t2_linear_equals_log_to_first_order():
    diffs = []
    for eps in (0.08, 0.04, 0.02):
        phi = quantile_sample(lambda z: 1 + eps * np.cos(z), -math.pi, math.pi, 200000)
        s_fr, _ = lta_scores(phi, 0.3, "fr")
        s_li, _ = lta_scores(phi, 0.3, "linear")
        diffs.append(np.abs(s_li - s_fr).max())
    # second order: halving eps quarters the difference (allow sampling slack)
    assert diffs[1] / diffs[0] < 0.32 and diffs[2] / diffs[1] < 0.32, diffs
    # gateway, not recentred: same statement
    L = gl.XMAX - gl.XMIN
    gd = []
    for eps in (0.08, 0.04):
        X = quantile_sample(lambda x: 1 + eps * np.cos(math.pi * (x - gl.XMIN) / L), gl.XMIN, gl.XMAX, 200000)
        a, _ = gw_scores(X, 0.3, "fr")
        b, _ = gw_scores(X, 0.3, "linear")
        gd.append(np.abs(a - b).max())
    assert gd[1] / gd[0] < 0.32, gd


# ------------------------------------------------------------------------------------------------ T3
@pytest.mark.parametrize("bw", [0.5, 1.2, 2.0])
def test_t3_diffusion_first_mode_lta(bw):
    eps, a = 0.1, 1.0
    phi = quantile_sample(lambda z: 1 + eps * np.cos(z), -math.pi, math.pi, 200000)
    sc, _ = lta_scores(phi, bw, "laplacian", scale=a)
    m = math.exp(-bw * bw / 2)
    expect = a * eps * m * np.cos(phi) / (1 + eps * m * np.cos(phi))
    expect -= expect.mean()
    amp = a * eps * m
    assert np.sqrt(np.mean((sc - expect) ** 2)) < 0.03 * amp
    # sign: the density maximum (phi = 0) dies
    assert sc[np.argmin(np.abs(phi))] > 0
    # the historical single-image kernel is biased at 2 rad (documented defect, AUDIT.md section 7)
    if bw == 2.0:
        sh, _ = lta_scores(phi, bw, "laplacian", scale=a, kernel="historical")
        assert np.sqrt(np.mean((sh - expect) ** 2)) > 0.3 * amp


@pytest.mark.parametrize("bw", [0.5, 1.0])
def test_t3_diffusion_first_mode_gateway(bw):
    eps, a = 0.1, 1.0
    L = gl.XMAX - gl.XMIN
    k = math.pi / L
    X = quantile_sample(lambda x: 1 + eps * np.cos(k * (x - gl.XMIN)), gl.XMIN, gl.XMAX, 400000)
    S, _ = gw_scores(X, bw, "laplacian", scale=a)
    m = math.exp(-k * k * bw * bw / 2)
    c = np.cos(k * (X - gl.XMIN))
    expect = a * eps * m * k * k * c / (1 + eps * m * c)
    expect -= expect.mean()
    amp = a * eps * m * k * k
    assert np.sqrt(np.mean((S - expect) ** 2)) < 0.05 * amp
    assert S[np.argmin(np.abs(X - gl.XMIN))] > 0          # the maximum sits on the left wall


def test_t3_alanine_helpers():
    torch = pytest.importorskip("torch")
    from alkanes import periodic as per
    sys.path.insert(0, os.path.join(HERE, "..", "src"))
    from alanine.core2d_ala import torus_laplacian
    grid, dphi = per.periodic_grid(97, dtype=torch.float64)
    eps, bw = 0.1, 1.2
    phi = torch.as_tensor(quantile_sample(lambda z: 1 + eps * np.cos(z), -math.pi, math.pi, 100000))[None]
    p = per.kde_marginal(phi, per.kernel_matrix(grid, bw, "images"), 97, dphi)
    m = math.exp(-bw * bw / 2)
    target = (1 + eps * m * torch.cos(grid)) / TWO_PI
    assert float((p[0] - target).abs().max()) < 2e-3 * float(target.max())
    lap = per.periodic_laplacian(target[None], dphi)[0]
    assert float((lap + eps * m * torch.cos(grid) / TWO_PI).abs().max()) < 1e-3 * eps / TWO_PI
    g1, g2 = torch.meshgrid(grid, grid, indexing="ij")
    f = torch.cos(g1) * torch.cos(2 * g2)
    assert float((torus_laplacian(f, dphi, dphi) + 5 * f).abs().max()) < 5e-3 * 5


# ------------------------------------------------------------------------------------------------ T4
def test_t4_centred_scores_sum_to_zero():
    rng = np.random.default_rng(3)
    phi = rng.uniform(-math.pi, math.pi, 3000) ** 1                 # noisy marginal
    phi = np.concatenate([phi, rng.normal(0.5, 0.2, 1000)])
    phi = (phi + math.pi) % TWO_PI - math.pi
    for m in ("fr", "linear", "laplacian"):
        sc, _ = lta_scores(phi, 0.2, m, scale=0.5, clip=2.0)
        assert abs(sc.mean()) < 1e-12, m
    X = np.clip(rng.normal(-1.0, 0.1, 2000), gl.XMIN, gl.XMAX)
    S, _ = gw_scores(X, 0.1, "laplacian", scale=0.01, clip=3.0, kernel="historical")
    assert abs(S.mean()) < 1e-12


# ------------------------------------------------------------------------------------------------ T5 / T9 / T11
def _gw_smc(X, strength, nbs, u):
    N = X.size
    sel = np.empty(N, np.int64)
    w = [np.empty(N, np.int64), np.zeros(nbs), np.zeros(nbs), np.empty(N, np.int64), np.empty(N, np.int64),
         np.zeros(nbs, np.int64), np.empty(N, np.int64), np.empty(N, np.int64), np.empty(N, np.int64)]
    nrep, nu = gl.smc_select(X, N, nbs, strength, sel, *w, u, 0, False)
    off = np.bincount(sel, minlength=N)
    return sel, off, nrep, nu


def _lta_smc(phi, strength, nbs, u):
    N = phi.size
    dsel = np.empty(N, np.int64); ssel = np.empty(N, np.int64)
    n = E.smc_select_native(phi, N, nbs, strength, u, np.empty(N, np.int64), np.zeros(nbs), np.zeros(nbs),
                            np.empty(N, np.int64), np.empty(N, np.int64), np.zeros(nbs, np.int64),
                            np.empty(N, np.int64), np.empty(N, np.int64), np.empty(N, np.int64), dsel, ssel)
    sel = np.arange(N)
    sel[dsel[:n]] = ssel[:n]
    return sel, np.bincount(sel, minlength=N), n


def _check_offspring(off, cell, nbs, alpha):
    N = off.size
    H = np.bincount(cell, minlength=nbs).astype(float)
    w = H[cell] ** (alpha - 1.0)
    w /= w.sum()
    nw = N * w
    assert off.sum() == N
    assert np.all(off >= np.floor(nw - 1e-9)) and np.all(off <= np.ceil(nw + 1e-9))
    ecell = N * H ** alpha / (H[H > 0] ** alpha).sum()
    gcell = np.bincount(cell, weights=off, minlength=nbs)
    assert np.all(np.abs(gcell - ecell) < 1.0 + 1e-9)
    return nw


@pytest.mark.parametrize("engine", ["gateway", "lta", "b2"])
def test_t5_t11_smc_offspring_law(engine):
    rng = np.random.default_rng(11)
    N, nbs, strength = 2048, 45 if engine != "b2" else 30, 0.4
    alpha = math.exp(-strength)
    if engine == "gateway":
        X = np.clip(np.concatenate([rng.normal(-1.0, 0.1, 1600), rng.uniform(-1.8, 1.8, 448)]), -1.8, 1.8)
        cell = np.clip(np.floor((X - gl.XMIN) / (gl.XMAX - gl.XMIN) * nbs).astype(int), 0, nbs - 1)
    elif engine == "lta":
        X = (np.concatenate([rng.normal(0.0, 0.3, 1600), rng.uniform(-3, 3, 448)]) + math.pi) % TWO_PI - math.pi
        cell = np.clip(np.floor((X + math.pi) / TWO_PI * nbs).astype(int), 0, nbs - 1)
    else:
        X = np.clip(np.concatenate([rng.normal(-1.0, 0.2, 1600), rng.uniform(-3, 3, 448)]), -3.0, 3.0)
        cell = np.clip(np.floor((X - TW.XMIN) / (TW.XMAX - TW.XMIN) * nbs).astype(int), 0, nbs - 1)
    mean = np.zeros(N)
    n_rep = 300
    for r in range(n_rep):
        u = rng.random(2 * N)
        if engine == "gateway":
            sel, off, nrep, nu = _gw_smc(X, strength, nbs, u)
            assert nu <= 2 * N - 1 and nrep == int((off == 0).sum())
            assert np.all(sel[off > 0] == np.nonzero(off > 0)[0])          # survivors keep their slot
        elif engine == "lta":
            sel, off, nrep = _lta_smc(X, strength, nbs, u)
            assert np.all(off[sel] > 0)                                     # sources are survivors
        else:
            x = X.copy(); y = rng.normal(size=N); y0 = y.copy()
            anc = np.arange(N); ancw = np.arange(N); lab = np.zeros(N, np.int64); yg = y.copy()
            nrep = TW.select_smc(x, y, anc, ancw, lab, yg, strength, nbs, u)
            off = np.bincount(anc, minlength=N)                             # anc = original slot of each walker
            assert np.array_equal(x, X[anc]) and np.array_equal(y, y0[anc])   # T9: (x, y) copied together
        nw = _check_offspring(off, cell, nbs, alpha)
        mean += off
    mean /= n_rep
    assert np.abs(mean - nw).max() < 0.15                                  # unbiased over U (300 draws)


def test_t5_t9_gateway_birth_death_preserves_population_and_pairs():
    rng = np.random.default_rng(5)
    N = 1024
    X = np.clip(rng.normal(-1.0, 0.15, N), gl.XMIN, gl.XMAX)
    Y = rng.normal(size=N)
    for method in ("fr", "linear", "laplacian"):
        S, _ = gw_scores(X, 0.1, method, scale=0.01, clip=3.0, kernel="historical")
        cap = int(0.08 * N)
        sel = np.empty(N, np.int64); die = np.empty(N, np.int64); clo = np.empty(N, np.int64)
        pool = np.empty(2 * N, np.int64)
        u = rng.random(N + cap + max(N, cap))
        kd, kc, nu = gl.fr_resample(S, N, 6.0, 0.004 * 20, cap, sel, die, clo, pool, u, 0, False)
        assert kd + kc > 0 and kd <= cap and kc <= cap and nu <= u.size
        assert sel.min() >= 0 and sel.max() < N                      # N new slots, each a copy of an old walker
        Xn, Yn = X[sel], Y[sel]                                      # the engine's gather (T9: x and y together)
        pairs = set(zip(X.tolist(), Y.tolist()))
        assert all(pq in pairs for pq in zip(Xn.tolist(), Yn.tolist()))


# ------------------------------------------------------------------------------------------------ T6
def test_t6_image_kernels():
    dx = gl.grid_dx()
    K = gl.neumann_image_kernel_matrix(0.8, dx)
    assert np.allclose(K, K[::-1, ::-1], rtol=0, atol=1e-12 * K.max())
    # a uniform sample stays uniform up to the walls with the image kernel; the historical kernel does not double the
    # wall node's own image, which at sigma = 1.35 gives a spurious Laplacian score of ~ 2/3 of the eps = 0.1 mode
    X = quantile_sample(lambda x: np.ones_like(x), gl.XMIN, gl.XMAX, 200000)
    u = 1.0 / (gl.XMAX - gl.XMIN)
    k = math.pi / (gl.XMAX - gl.XMIN)
    for bw in (0.1, 0.8, 1.35):
        S_i, p_img = gw_scores(X, bw, "laplacian", kernel="images")
        assert np.abs(p_img / u - 1).max() < 1e-3
        amp = 0.1 * math.exp(-k * k * bw * bw / 2) * k * k
        assert np.sqrt(np.mean(S_i ** 2)) < 0.02 * amp
    S_h, _ = gw_scores(X, 1.35, "laplacian", kernel="historical")
    assert np.sqrt(np.mean(S_h ** 2)) > 0.3 * 0.1 * math.exp(-k * k * 1.35 ** 2 / 2) * k * k
    # narrow bandwidth: the image and historical kernels give the same density away from the wall nodes
    Xn = np.clip(np.random.default_rng(1).normal(-1, 0.1, 4000), gl.XMIN, gl.XMAX)
    _, a = gw_scores(Xn, 0.1, "fr", kernel="images")
    _, b = gw_scores(Xn, 0.1, "fr", kernel="historical")
    assert np.abs(a[1:-1] - b[1:-1]).max() < 1e-3 * a.max()
    # LTA / B2
    Kp = E.kde_matrix_images(180, 1.5)[0]
    assert np.allclose(Kp, np.roll(np.roll(Kp, 7, 0), 7, 1))
    assert np.abs(E.kde_matrix_images(180, 0.1)[0] - E.kde_matrix(180, 0.1)[0]).max() < 1e-200
    _, _, Kb = TW.kde_matrix(1.5, kind="images")
    assert np.allclose(Kb, Kb[::-1, ::-1], rtol=0, atol=1e-12 * Kb.max())
    assert np.abs(TW.kde_matrix(0.1, kind="images")[2] - TW.kde_matrix(0.1)[2]).max() < 1e-12


# ------------------------------------------------------------------------------------------------ T7
@pytest.mark.parametrize("method", ["fr", "laplacian", "linear", "smc"])
def test_t7_zero_strength_is_abf_gateway(method):
    sv = np.array([500, 1000, 2000])
    cfg = dict(h=2.5e-5, ramp_t=0.0, gamma=0.0)
    a = gl.run_arm(cfg, "abf", 32, 8100, 2000, sv, diagnostics=False)
    b = gl.run_arm(dict(cfg, kde_kernel="images"), method, 32, 8100, 2000, sv, diagnostics=False)
    assert np.array_equal(a["M_all"], b["M_all"]) and np.array_equal(a["X_final"], b["X_final"])
    assert int(b["fr_deaths_cum"][-1]) == 0


@pytest.mark.parametrize("method", ["fr", "laplacian", "linear", "smc"])
def test_t7_zero_strength_is_abf_lta(method):
    sv = np.array([0, 300, 600])
    base = dict(n_steps=600, warmup_steps=100, burn_in_steps=100, fr_start_steps=100, fr_rate=0.0)
    a = E.run_arm(E.make_cfg(150.0, 32, 4, **base), "abf", sv)
    b = E.run_arm(E.make_cfg(150.0, 32, 4, kde_kernel="images", **base), method, sv)
    assert np.array_equal(a["M_all"], b["M_all"]) and np.array_equal(a["q_final"], b["q_final"])


@pytest.mark.parametrize("method", ["fr", "laplacian", "linear", "smc"])
def test_t7_zero_strength_is_abf_b2(method):
    cfg = dict(T=2.0, h=2e-3, N=100, gamma=0.0, save_dt=0.5)
    a = TW.run_arm(cfg, "abf", 910000)
    b = TW.run_arm(dict(cfg, kde_kernel="images"), method, 910000)
    assert np.array_equal(a["M_all"], b["M_all"]) and np.array_equal(a["X_final"], b["X_final"])
    assert int(b["deaths_cum"][-1]) == 0


# ------------------------------------------------------------------------------------------------ T10
def test_t10_counters_recount():
    sv = np.array([1000, 2000, 4000])
    for m in ("fr", "linear", "laplacian", "smc"):
        r = gl.run_arm(dict(h=2.5e-5, ramp_t=0.0, gamma=6.0, laplacian_scale=0.05), m, 64, 8100, 4000, sv)
        h = r["fr_deaths_hist"]
        assert int((np.arange(h.size) * h).sum()) == int(r["fr_deaths_cum"][-1])
        assert int(h.sum()) == int(r["n_fr_steps"])
    base = dict(n_steps=1200, warmup_steps=200, burn_in_steps=200, fr_start_steps=200, fr_rate=20.0,
                max_event_fraction=0.1, record_events=True)
    for m in ("fr", "linear", "smc"):
        r = E.run_arm(E.make_cfg(150.0, 64, 3, **base), m, np.array([0, 600, 1200]))
        assert int(np.asarray(r["event_counts"]).sum()) == int(r["cum_deaths"][-1]), m


# ------------------------------------------------------------------------------------------------ T12
def test_t12_selection_code_reads_no_reference():
    fns = [gl.kde_density, gl.kde_density_mat, gl.uniform_scores, gl.linear_scores, gl.laplacian_scores,
           gl.fr_resample, gl.smc_select, E._fr_score, E._linear_score, E._laplacian_score, E.fr_select_native,
           E.smc_select_native, TW.select_bd, TW.select_smc]
    for f in fns:
        src = inspect.getsource(getattr(f, "py_func", f)).lower()
        body = src.split('"""')[-1] if src.count('"""') >= 2 else src
        for bad in ("np.load", "open(", "reference", "f_ref", "mbar"):
            assert bad not in body, (f.__name__, bad)


# ------------------------------------------------------------------------------------------------ T13
@pytest.mark.parametrize("method,D", [("fr", 0.0), ("linear", 0.0), ("laplacian", 0.0), ("laplacian", 0.5)])
def test_t13_continuum_mode_decay(method, D):
    rng = np.random.default_rng(13)
    N, eps, bw, a = 200000, 0.3, 0.5, 1.0
    gdt, n_steps = 0.05, 20                          # gamma dt per step; total gamma t = 1
    phi = quantile_sample(lambda z: 1 + eps * np.cos(z), -math.pi, math.pi, N)
    amp0 = 2.0 * np.mean(np.cos(phi))
    cap = N // 2
    for _ in range(n_steps):
        if D > 0:
            phi = (phi + math.sqrt(2.0 * D * gdt) * rng.standard_normal(N) + math.pi) % TWO_PI - math.pi
        sc, _ = lta_scores(phi, bw, method, scale=a, clip=50.0)
        u = rng.random(N + 2 * cap)
        cand = np.empty(N, np.int64); dsel = np.empty(N, np.int64); ssel = np.empty(N, np.int64)
        n = E.fr_select_native(sc, N, cap, 1.0, gdt, u, cand, dsel, ssel, np.empty(N), np.empty(N))
        phi[dsel[:n]] = phi[ssel[:n]]
    amp = 2.0 * np.mean(np.cos(phi))
    m = math.exp(-bw * bw / 2)
    kappa = (m if method != "laplacian" else a * m) + D
    expect = amp0 * math.exp(-kappa * gdt * n_steps)
    assert abs(amp / expect - 1.0) < 0.07, (method, D, amp, expect)
