"""B2 of the paper campaign (docs/paper_campaign/EXPERIMENT_PLAN.md): the MSVE three-hole potential, xi = x.

Promoted on 2026-12-13 from deliverables/UROPS_2026/scripts/meta_engine.py (``meta_engine/1``, the UROPS 2026
preregistered confirmation engine), which stays where it is, unchanged.  Physics, ABF estimator, the FR law, the
three random streams and the "mixed" initial ensemble are the same code; with methods 'abf' and 'fr', the default
kernel and the default start, this engine reproduces meta_engine.run_arm bitwise on the shared output keys
(tests/test_threewell_numba.py).

    V(x, y) = 3 e^{-x^2} (e^{-(y-1/3)^2} - e^{-(y-5/3)^2}) - 5 e^{-y^2} (e^{-(x-1)^2} + e^{-(x+1)^2})
              + 0.2 x^4 + 0.2 (y - 1/3)^4          (src/abffr/potentials.py),
box x in [-3, 3], y in [-2.5, 3.5], both specularly reflected; overdamped Euler-Maruyama, unit mobility.
Stationary points (Newton + Hessian, docs/paper_campaign/AUDIT.md section 5): deep minima (+-1.048, -0.042),
shallow minimum (0, 1.537), lower saddle (0, -0.316), upper saddles (+-0.617, 1.103), maximum (0, 0.519).

ABF: P0 histogram, nb equal bins on [-3, 3], deposit dV/dx at the pre-move state, bias M_j / (C_j + min_count) of the
walker's own pre-move bin read after all deposits; no ramp.

Selection (every fr_every steps on the post-move positions, rate r(t) = gamma (1 - exp(-t / ramp_t))):
  'fr'         meta_engine.fr_step: nearest-node binned KDE on the 601-node grid of [-3, 3], trapezoid-normalised;
               S = log p(x_i) - log q - KL(p || q) (q = 1/6), clipped at +-score_clip, NOT empirically recentred;
               death candidates u_i < 1 - exp(-r S_i^+ dt_fr), a uniformly random cap-subset when more than cap,
               every death replaced by a copy of a walker drawn proportionally to S^- among the S < 0 walkers.
  'linear'     the same with log(p/q) - KL replaced by (p/q - 1) - chi^2(p || q) (trapezoid), clipped, not recentred.
  'laplacian'  ABF-Diffusion (LRS): S = -a p''/p, Neumann ghost-node second differences on the KDE grid, linear
               interpolation, then the PR #8 centring (3 x (centre, clip), final centre); the same birth-death law.
  'smc'        ABF-SMC-FR: nbs equal cells of [-3, 3], w_i ~ H_{b_i}^(alpha - 1), alpha = exp(-r dt_fr), grouped
               systematic resampling (the law of src/gateway_smc_numba.py), survivors keep their slot, the extra
               copies fill the dead slots in random order; no KDE, clip or cap.
KDE kernel (cfg kde_kernel): 'historical' = meta_engine.kde_matrix (three images: direct and one reflection about
each wall); 'images' = the exact Neumann heat kernel of [-3, 3] by images (needed at bandwidths ~ 1).

RNG (unchanged): Langevin normals from numba's MT19937 seeded with noise_seed(seed, N) (N zx then N zy per step);
selection uniforms from Generator(PCG64(SeedSequence([seed, N, 7]))), opportunity k owning a fixed block of
N + 2 cap doubles (birth-death) or 2 N doubles ('smc'); initial ensemble from PCG64(SeedSequence([seed, N, 3])).

Diagnostics added (pure reads, no RNG): per save the per-ABF-bin sums of y and y^2 (conditional law of the hidden
coordinate), gate-channel fractions (upper: |x| <= 0.5 and y > 0.9 [meta_engine's frac_upper]; lower: |x| <= 0.5 and
y < 0.519, the y of the maximum), true well-to-well transitions under the hysteresis labels x < -0.5 / x > 0.5
between core sets (discs of radius 0.5 about the deep minima (+-1.048, -0.042): the shallow upper well reaches past
|x| = 0.5 at y ~ 1.3, so an x threshold would count rattling in it; labels travel with clones, so a clone never
counts as a crossing), split by the channel of the walker's last gate
passage (y at its last |x| < 0.1 visit above / below 0.519); per opportunity the score mean, near-clip fraction and
cap binding.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import time

import numpy as np
from numba import njit

XMIN, XMAX = -3.0, 3.0
YMIN, YMAX = -2.5, 3.5
YA, YB, YQ = 1.0 / 3.0, 5.0 / 3.0, 1.0 / 3.0
N_KDE = 601
ENGINE_VERSION = "threewell_numba/1"
METHODS = ("abf", "fr", "laplacian", "linear", "smc")
RULE = dict(fr=1, laplacian=2, linear=3)
X_BASIN = 0.5              # meta_engine's region convention for frac_left / frac_gate / frac_right (unchanged)
X_DEEP, Y_DEEP, R_CORE = 1.048, -0.042, 0.5   # transition core sets: discs of radius R_CORE about the deep minima
Y_CHANNEL = 0.519          # y of the maximum (0, 0.519) between the lower and upper gate channels
X_GATE = 0.1               # a walker with |x| < X_GATE is "in the gate"; its y there classifies the channel
SMC_BINS_DEFAULT = 30


# ------------------------------------------------------------------------------------------------ potential
@njit(cache=True)
def V(x, y):
    t1 = 3.0 * math.exp(-x * x) * (math.exp(-(y - YA) ** 2) - math.exp(-(y - YB) ** 2))
    t2 = -5.0 * math.exp(-y * y) * (math.exp(-(x - 1.0) ** 2) + math.exp(-(x + 1.0) ** 2))
    t3 = 0.2 * x ** 4 + 0.2 * (y - YQ) ** 4
    return t1 + t2 + t3


@njit(cache=True)
def grad(x, y):
    ex = math.exp(-x * x)
    ea = math.exp(-(y - YA) ** 2)
    eb = math.exp(-(y - YB) ** 2)
    ey = math.exp(-y * y)
    em = math.exp(-(x - 1.0) ** 2)
    ep = math.exp(-(x + 1.0) ** 2)
    A = ea - eb
    dx = 3.0 * (-2.0 * x) * ex * A - 5.0 * ey * ((-2.0 * (x - 1.0)) * em + (-2.0 * (x + 1.0)) * ep) + 0.8 * x ** 3
    dy = (3.0 * ex * ((-2.0 * (y - YA)) * ea - (-2.0 * (y - YB)) * eb)
          - 5.0 * (-2.0 * y) * ey * (em + ep) + 0.8 * (y - YQ) ** 3)
    return dx, dy


@njit(cache=True)
def reflect(v, lo, hi):
    L = hi - lo
    w = (v - lo) % (2.0 * L)
    if w > L:
        w = 2.0 * L - w
    return lo + w


@njit(cache=True)
def bin_of(x, nb, delta):
    j = int(math.floor((x - XMIN) / delta + 1e-9))
    if j < 0:
        j = 0
    elif j > nb - 1:
        j = nb - 1
    return j


@njit(cache=True)
def seed_numba(s):
    np.random.seed(s)


# ------------------------------------------------------------------------------------------------ dynamics
@njit(cache=True)
def advance(x, y, M, C, n_steps, h, beta, nb, min_count, zx, zy, jb, lab, yg, ctr):
    """meta_engine.advance (the same arithmetic and draws) plus read-only transition bookkeeping after each move:
    ctr[0] L->R, ctr[1] R->L, ctr[2] transitions whose last gate passage was in the upper channel, ctr[3] lower."""
    N = x.shape[0]
    delta = (XMAX - XMIN) / nb
    sig = math.sqrt(2.0 * h / beta)
    for _ in range(n_steps):
        for i in range(N):
            zx[i] = np.random.standard_normal()
        for i in range(N):
            zy[i] = np.random.standard_normal()
        for i in range(N):
            fx, fy = grad(x[i], y[i])
            j = bin_of(x[i], nb, delta)
            jb[i] = j
            C[j] += 1.0
            M[j] += fx
            zy[i] = -fy * h + sig * zy[i]
            zx[i] = -fx * h + sig * zx[i]
        for i in range(N):
            j = jb[i]
            b = M[j] / (C[j] + min_count)
            x[i] = reflect(x[i] + zx[i] + b * h, XMIN, XMAX)
            y[i] = reflect(y[i] + zy[i], YMIN, YMAX)
            xi = x[i]
            if xi > -X_GATE and xi < X_GATE:
                yg[i] = y[i]
            dyc = y[i] - Y_DEEP
            if (xi - X_DEEP) * (xi - X_DEEP) + dyc * dyc < R_CORE * R_CORE:
                if lab[i] == -1:
                    ctr[0] += 1
                    if yg[i] > Y_CHANNEL:
                        ctr[2] += 1
                    else:
                        ctr[3] += 1
                lab[i] = 1
            elif (xi + X_DEEP) * (xi + X_DEEP) + dyc * dyc < R_CORE * R_CORE:
                if lab[i] == 1:
                    ctr[1] += 1
                    if yg[i] > Y_CHANNEL:
                        ctr[2] += 1
                    else:
                        ctr[3] += 1
                lab[i] = -1


# ------------------------------------------------------------------------------------------------ KDE
def kde_matrix(eta, n=N_KDE, kind="historical", n_sigma=12.0):
    """Smoothing matrix on the n-node grid of [-3, 3] (nearest-node binned KDE).  'historical': meta_engine.kde_matrix
    (direct + one reflection about each wall); 'images': the Neumann heat kernel, every image within n_sigma eta."""
    g = np.linspace(XMIN, XMAX, n)
    d = g[1] - g[0]
    K = np.zeros((n, n))
    if kind == "historical":
        for img in (lambda c: c, lambda c: 2 * XMIN - c, lambda c: 2 * XMAX - c):
            c = img(g)
            K += np.exp(-0.5 * ((g[:, None] - c[None, :]) / eta) ** 2)
    elif kind == "images":
        L = XMAX - XMIN
        u = g - XMIN
        Mi = int(math.ceil((n_sigma * eta + L) / (2.0 * L))) + 1
        for m in range(-Mi, Mi + 1):
            K += np.exp(-0.5 * ((u[:, None] - u[None, :] - 2.0 * m * L) / eta) ** 2)
            K += np.exp(-0.5 * ((u[:, None] + u[None, :] - 2.0 * m * L) / eta) ** 2)
    else:
        raise ValueError(f"kde kernel must be 'historical' or 'images', not {kind!r}")
    K /= eta * math.sqrt(2.0 * math.pi)
    return g, d, np.ascontiguousarray(K)


# ------------------------------------------------------------------------------------------------ selection
@njit(cache=True)
def select_bd(x, y, anc, ancw, lab, yg, r, dt_fr, Kmat, gd, clip, cap, u, score_out, rule, lap_scale, stats):
    """One birth-death opportunity in place (rule 1 FR = meta_engine.fr_step, 2 Laplacian, 3 linear).
    u: N + 2 cap uniforms.  stats[0] += mean score, stats[1] += near-clip fraction.  Returns the number of deaths."""
    N = x.shape[0]
    n = Kmat.shape[0]
    cnt = np.zeros(n)
    for i in range(N):
        k = int(math.floor((x[i] - XMIN) / gd + 0.5))
        if k < 0:
            k = 0
        elif k > n - 1:
            k = n - 1
        cnt[k] += 1.0
    p = Kmat @ cnt
    for k in range(n):
        p[k] /= N
    m = 0.5 * (p[0] + p[n - 1])
    for k in range(1, n - 1):
        m += p[k]
    m *= gd
    q = 1.0 / (XMAX - XMIN)
    for k in range(n):
        p[k] = max(p[k] / m, 1e-300)
    if rule == 1:
        kl = 0.0
        for k in range(n):
            wk = 0.5 if (k == 0 or k == n - 1) else 1.0
            kl += wk * p[k] * math.log(p[k] / q)
        kl *= gd
        for i in range(N):
            t = (x[i] - XMIN) / gd
            k = int(math.floor(t))
            if k < 0:
                k = 0
            elif k > n - 2:
                k = n - 2
            w = t - k
            pi = (1.0 - w) * p[k] + w * p[k + 1]
            s = math.log(pi) - math.log(q) - kl
            if s > clip:
                s = clip
            elif s < -clip:
                s = -clip
            score_out[i] = s
    elif rule == 3:
        c2 = 0.0
        for k in range(n):
            wk = 0.5 if (k == 0 or k == n - 1) else 1.0
            c2 += wk * p[k] * (p[k] / q - 1.0)
        c2 *= gd
        for i in range(N):
            t = (x[i] - XMIN) / gd
            k = int(math.floor(t))
            if k < 0:
                k = 0
            elif k > n - 2:
                k = n - 2
            w = t - k
            pi = (1.0 - w) * p[k] + w * p[k + 1]
            s = pi / q - 1.0 - c2
            if s > clip:
                s = clip
            elif s < -clip:
                s = -clip
            score_out[i] = s
    else:
        curv = np.empty(n)
        inv = 1.0 / (gd * gd)
        for k in range(n):
            left = p[k - 1] if k > 0 else p[1]
            right = p[k + 1] if k < n - 1 else p[n - 2]
            curv[k] = -lap_scale * (left - 2.0 * p[k] + right) * inv / p[k]
        for i in range(N):
            t = (x[i] - XMIN) / gd
            k = int(math.floor(t))
            if k < 0:
                k = 0
            elif k > n - 2:
                k = n - 2
            w = t - k
            score_out[i] = (1.0 - w) * curv[k] + w * curv[k + 1]
        for _ in range(3):
            mean = 0.0
            for i in range(N):
                mean += score_out[i]
            mean /= N
            for i in range(N):
                v = score_out[i] - mean
                if v < -clip:
                    v = -clip
                elif v > clip:
                    v = clip
                score_out[i] = v
        mean = 0.0
        for i in range(N):
            mean += score_out[i]
        mean /= N
        for i in range(N):
            score_out[i] -= mean
    ms = 0.0
    nsat = 0
    for i in range(N):
        ms += score_out[i]
        if abs(score_out[i]) >= 0.99 * clip:
            nsat += 1
    stats[0] += ms / N
    stats[1] += nsat / N
    cand = np.empty(N, dtype=np.int64)
    nc = 0
    for i in range(N):
        s = score_out[i]
        if s > 0.0 and u[i] < 1.0 - math.exp(-r * s * dt_fr):
            cand[nc] = i
            nc += 1
    if nc == 0:
        return 0
    if nc > cap:
        for t_ in range(cap):
            jj = t_ + int(u[N + t_] * (nc - t_))
            if jj > nc - 1:
                jj = nc - 1
            tmp = cand[t_]
            cand[t_] = cand[jj]
            cand[jj] = tmp
        nc = cap
    neg = 0.0
    for i in range(N):
        if score_out[i] < 0.0:
            neg += -score_out[i]
    if neg <= 0.0:
        return 0
    xs = x.copy()
    ys = y.copy()
    an = anc.copy()
    aw = ancw.copy()
    ls = lab.copy()
    gs = yg.copy()
    for t_ in range(nc):
        target = u[N + cap + t_] * neg
        acc = 0.0
        src = -1
        for i in range(N):
            if score_out[i] < 0.0:
                acc += -score_out[i]
                src = i
                if acc >= target:
                    break
        d = cand[t_]
        x[d], y[d], anc[d], ancw[d] = xs[src], ys[src], an[src], aw[src]
        lab[d], yg[d] = ls[src], gs[src]
    return nc


@njit(cache=True)
def select_smc(x, y, anc, ancw, lab, yg, strength, nbs, u):
    """One SMC-FR opportunity in place (2 N uniforms).  Returns the number of replaced walkers."""
    N = x.shape[0]
    bins = np.empty(N, dtype=np.int64)
    H = np.zeros(nbs)
    fac = np.zeros(nbs)
    for i in range(N):
        j = int(math.floor((x[i] - XMIN) / (XMAX - XMIN) * nbs))
        if j < 0:
            j = 0
        elif j > nbs - 1:
            j = nbs - 1
        bins[i] = j
        H[j] += 1.0
    am1 = math.expm1(-strength)
    tot = 0.0
    for j in range(nbs):
        if H[j] > 0.0:
            fac[j] = math.exp(am1 * math.log(H[j]))
            tot += H[j] * fac[j]
    k = 0
    order = np.arange(N)
    for t in range(N - 1):
        j = t + int(u[k] * (N - t))
        k += 1
        if j > N - 1:
            j = N - 1
        tmp = order[t]
        order[t] = order[j]
        order[j] = tmp
    start = np.zeros(nbs, dtype=np.int64)
    acc = 0
    for j in range(nbs):
        start[j] = acc
        acc += int(H[j])
    sidx = np.empty(N, dtype=np.int64)
    for t in range(N):
        i = order[t]
        b = bins[i]
        sidx[start[b]] = i
        start[b] += 1
    U = u[k]
    k += 1
    off = np.zeros(N, dtype=np.int64)
    cdf = 0.0
    placed = 0
    for t in range(N):
        i = sidx[t]
        cdf += N * fac[bins[i]] / tot
        if t == N - 1:
            cdf = float(N)
        c = 0
        while placed < N and U + placed < cdf:
            c += 1
            placed += 1
        off[i] = c
    dead = np.empty(N, dtype=np.int64)
    extra = np.empty(N, dtype=np.int64)
    nd = 0
    ne = 0
    for i in range(N):
        if off[i] == 0:
            dead[nd] = i
            nd += 1
        else:
            for _ in range(off[i] - 1):
                extra[ne] = i
                ne += 1
    for t in range(ne - 1):
        j = t + int(u[k] * (ne - t))
        k += 1
        if j > ne - 1:
            j = ne - 1
        tmp = extra[t]
        extra[t] = extra[j]
        extra[j] = tmp
    for t in range(nd):                       # sources are survivors: in-place copies are safe
        d = dead[t]
        s = extra[t]
        x[d] = x[s]
        y[d] = y[s]
        anc[d] = anc[s]
        ancw[d] = ancw[s]
        lab[d] = lab[s]
        yg[d] = yg[s]
    return nd


def family_stats(labels, N):
    c = np.bincount(labels, minlength=N).astype(float) / N
    return 1.0 / np.sum(c * c) / N, float(c.max())


# ------------------------------------------------------------------------------------------------ driver
DEFAULT = dict(beta=4.0, h=5e-4, N=1000, T=200.0, nb=120, min_count=1.0, save_dt=0.5,
               fr_interval_t=0.01, gamma=0.2, eta=0.1, score_clip=2.0, max_event_fraction=0.02, ramp_t=20.0,
               genealogy_window_t=10.0)
OPTIONAL_KEYS = dict(kde_kernel="historical", laplacian_scale=1.0, smc_bins=SMC_BINS_DEFAULT, init="mixed")


def noise_seed(seed, N):
    return (1_000_003 * int(seed) + 7919 * int(N)) % (2 ** 31 - 1)


def init_ensemble(seed, N, mode="mixed"):
    """'mixed' = meta_engine.init_mixed; 'left_well' (campaign sensitivity block): x ~ U[-1.3, -0.8],
    y ~ U[-0.3, 0.2] for every walker, from the same stream."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), int(N), 3])))
    if mode == "mixed":
        h = N // 2
        x = np.empty(N)
        y = np.empty(N)
        x[:h] = rng.uniform(-2.4, -0.6, h)
        y[:h] = rng.uniform(-1.9, -0.1, h)
        x[h:] = rng.uniform(0.6, 2.4, N - h)
        y[h:] = rng.uniform(1.1, 2.9, N - h)
        return x, y
    if mode == "left_well":
        return rng.uniform(-1.3, -0.8, N), rng.uniform(-0.3, 0.2, N)
    raise ValueError(f"init must be 'mixed' or 'left_well', not {mode!r}")


def full_cfg(cfg=None):
    c = dict(DEFAULT)
    for k, v in (cfg or {}).items():
        if k not in DEFAULT and k not in OPTIONAL_KEYS:
            raise KeyError(f"unknown cfg key {k!r}")
        c[k] = v
    return c


def run_arm(cfg, method, seed, keep_traj=False):
    """One arm.  Returns a dict of numpy arrays (saves at every save_dt, t = 0 included)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    c = full_cfg(cfg)
    kde_kind = c.get("kde_kernel", "historical")
    lap_scale = float(c.get("laplacian_scale", 1.0))
    nbs = int(c.get("smc_bins", SMC_BINS_DEFAULT))
    init = c.get("init", "mixed")
    if method == "laplacian" and not lap_scale > 0:
        raise ValueError("laplacian_scale must be positive")
    h, N, nb = float(c["h"]), int(c["N"]), int(c["nb"])
    n_steps = int(round(c["T"] / h))
    fe = int(round(c["fr_interval_t"] / h))
    sv = int(round(c["save_dt"] / h))
    W = int(round(c["genealogy_window_t"] / h))
    assert abs(fe * h - c["fr_interval_t"]) < 1e-12 and sv % fe == 0 and n_steps % sv == 0 and W % fe == 0
    cap = max(1, int(math.floor(c["max_event_fraction"] * N)))
    blk = 2 * N if method == "smc" else N + 2 * cap
    x, y = init_ensemble(seed, N, init)
    x0_sha = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    seed_numba(noise_seed(seed, N))
    frg = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), N, 7])))
    _, gd, Kmat = kde_matrix(float(c["eta"]), kind=kde_kind)
    M = np.zeros(nb)
    C = np.zeros(nb)
    zx, zy, jb = np.zeros(N), np.zeros(N), np.zeros(N, np.int64)
    anc = np.arange(N, dtype=np.int64)
    ancw = np.arange(N, dtype=np.int64)
    r2l = (x + X_DEEP) ** 2 + (y - Y_DEEP) ** 2
    r2r = (x - X_DEEP) ** 2 + (y - Y_DEEP) ** 2
    lab = np.where(r2l < R_CORE ** 2, -1, np.where(r2r < R_CORE ** 2, 1, 0)).astype(np.int64)
    yg = y.copy()
    ctr = np.zeros(4, dtype=np.int64)
    stats = np.zeros(2)
    score = np.zeros(N)
    delta = (XMAX - XMIN) / nb
    n_save = n_steps // sv + 1
    out = dict(save_step=np.zeros(n_save, np.int64), M_all=np.zeros((n_save, nb)), C_all=np.zeros((n_save, nb)),
               hist_inst=np.zeros((n_save, nb), np.int64), deaths_cum=np.zeros(n_save, np.int64),
               ess_run=np.zeros(n_save), maxfam_run=np.zeros(n_save), ess_win=np.zeros(n_save),
               maxfam_win=np.zeros(n_save), frac_left=np.zeros(n_save), frac_gate=np.zeros(n_save),
               frac_right=np.zeros(n_save), frac_upper=np.zeros(n_save), frac_lower=np.zeros(n_save),
               y_sum_inst=np.zeros((n_save, nb)), y2_sum_inst=np.zeros((n_save, nb)),
               trans_cum=np.zeros((n_save, 4), np.int64), score_stats_cum=np.zeros((n_save, 2)),
               opp_cum=np.zeros(n_save, np.int64), cap_bind_cum=np.zeros(n_save, np.int64))
    deaths = 0
    min_ess_win, max_fam_win, max_ev_frac, n_opp, n_cap_bind = 1.0, 0.0, 0.0, 0, 0
    t0 = time.perf_counter()

    def save(isv, k):
        out["save_step"][isv] = k
        out["M_all"][isv] = M
        out["C_all"][isv] = C
        idx = np.clip(np.floor((x - XMIN) / delta + 1e-9).astype(np.int64), 0, nb - 1)
        out["hist_inst"][isv] = np.bincount(idx, minlength=nb)
        out["y_sum_inst"][isv] = np.bincount(idx, weights=y, minlength=nb)
        out["y2_sum_inst"][isv] = np.bincount(idx, weights=y * y, minlength=nb)
        out["deaths_cum"][isv] = deaths
        out["ess_run"][isv], out["maxfam_run"][isv] = family_stats(anc, N)
        out["ess_win"][isv], out["maxfam_win"][isv] = family_stats(ancw, N)
        out["frac_left"][isv] = np.mean(x < -0.5)
        out["frac_gate"][isv] = np.mean(np.abs(x) <= 0.5)
        out["frac_right"][isv] = np.mean(x > 0.5)
        out["frac_upper"][isv] = np.mean((np.abs(x) <= 0.5) & (y > 0.9))
        out["frac_lower"][isv] = np.mean((np.abs(x) <= 0.5) & (y < Y_CHANNEL))
        out["trans_cum"][isv] = ctr
        out["score_stats_cum"][isv] = stats
        out["opp_cum"][isv] = n_opp
        out["cap_bind_cum"][isv] = n_cap_bind

    save(0, 0)
    k = 0
    isv = 1
    is_sel = method != "abf"
    while k < n_steps:
        advance(x, y, M, C, fe, h, float(c["beta"]), nb, float(c["min_count"]), zx, zy, jb, lab, yg, ctr)
        k += fe
        if is_sel:
            r = float(c["gamma"]) * (1.0 - math.exp(-(k * h) / float(c["ramp_t"]))) if c["ramp_t"] > 0 else float(c["gamma"])
            u = frg.random(blk)
            if method == "smc":
                nd = select_smc(x, y, anc, ancw, lab, yg, r * h * fe, nbs, u)
            else:
                nd = select_bd(x, y, anc, ancw, lab, yg, r, h * fe, Kmat, gd, float(c["score_clip"]), cap, u, score,
                               RULE[method], lap_scale, stats)
                n_cap_bind += int(nd == cap)
            deaths += nd
            n_opp += 1
            max_ev_frac = max(max_ev_frac, nd / N)
            e_w, f_w = family_stats(ancw, N)
            min_ess_win = min(min_ess_win, e_w)
            max_fam_win = max(max_fam_win, f_w)
        if k % W == 0:
            ancw[:] = np.arange(N)
        if k % sv == 0:
            save(isv, k)
            isv += 1
    out["save_t"] = out["save_step"] * h
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise FloatingPointError("non-finite state")
    out.update(X_final=x.copy(), Y_final=y.copy(), n_force_evals=np.int64(N * n_steps), wall_s=time.perf_counter() - t0,
               min_ess_win=min_ess_win, max_fam_win=max_fam_win, max_event_fraction_realised=max_ev_frac,
               n_opportunities=n_opp, n_cap_binding=n_cap_bind, cap=cap)
    out["meta_json"] = json.dumps(dict(
        engine=ENGINE_VERSION, method=method, seed=int(seed), cfg=c, n_steps=n_steps, fr_every=fe, save_every=sv,
        window_steps=W, cap=cap, noise_seed=noise_seed(seed, N), fr_stream=[int(seed), N, 7],
        selection_block=blk, init_stream=[int(seed), N, 3], init=init, x0_sha256=x0_sha, kde_kernel=kde_kind,
        smc_bins=(nbs if method == "smc" else None), engine_sha256=_engine_sha(), host=platform.node(),
        trans_cum_columns=["L->R", "R->L", "via upper channel", "via lower channel"],
        score_stats_columns=["sum over opportunities of the mean score", "sum of the near-clip fraction"]),
        sort_keys=True)
    return out


def _engine_sha():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def save_npz(path, res):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **res)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ reference
def reference(beta=4.0, nx=12001, ny=4001):
    """Independent y-quadrature reference (src/abffr/reference.compute_reference) on a fine x grid."""
    from abffr.reference import compute_reference
    xg = np.linspace(XMIN, XMAX, nx)
    yg = np.linspace(YMIN, YMAX, ny)
    r = compute_reference(xg, yg, beta)
    return xg, r["F_ref"], r["Fprime_ref"], r["p_ref"]


class Scorer:
    """meta_engine.Scorer: e_F = centred domain-RMS on [-2.5, 2.5] of F_hat - F_ref (F_hat = exact integral of the
    piecewise-constant Gamma); e_F' = domain-RMS of Gamma(x) - F'_ref(x) (includes the piecewise-constant floor)."""

    def __init__(self, nb, min_count=1.0, beta=4.0, lo=-2.5, hi=2.5, n_eval=2001, ref=None):
        self.nb, self.min_count = nb, min_count
        xg, F, Fp, p = ref if ref is not None else reference(beta)
        self.xe = np.linspace(lo, hi, n_eval)
        self.F_ref = np.interp(self.xe, xg, F)
        self.Fp_ref = np.interp(self.xe, xg, Fp)
        self.delta = (XMAX - XMIN) / nb
        self.edges = XMIN + self.delta * np.arange(nb + 1)
        self.jx = np.clip(np.floor((self.xe - XMIN) / self.delta + 1e-9).astype(int), 0, nb - 1)
        self.width = hi - lo
        jf = np.clip(np.floor((xg - XMIN) / self.delta + 1e-9).astype(int), 0, nb - 1)
        fbar = np.bincount(jf, weights=Fp, minlength=nb) / np.maximum(np.bincount(jf, minlength=nb), 1)
        self.fbar = fbar
        self.floor_eFp = self._rms(fbar[self.jx] - self.Fp_ref)
        self.floor_eF = self.errors(fbar[None, :] * (1e12 + min_count), np.full((1, nb), 1e12))[0][0]

    def _rms(self, d):
        return float(np.sqrt(np.trapezoid(d * d, self.xe) / self.width))

    def gamma(self, M, C):
        return np.where(C > 0, M / (C + self.min_count), 0.0)

    def errors(self, M_all, C_all):
        G = self.gamma(np.asarray(M_all, float), np.asarray(C_all, float))
        Fe = np.concatenate([np.zeros((G.shape[0], 1)), np.cumsum(G * self.delta, axis=1)], axis=1)
        eF, eFp = np.zeros(G.shape[0]), np.zeros(G.shape[0])
        for s in range(G.shape[0]):
            Fh = np.interp(self.xe, self.edges, Fe[s])
            d = (Fh - Fh.mean()) - (self.F_ref - self.F_ref.mean())
            eF[s] = self._rms(d)
            eFp[s] = self._rms(G[s, self.jx] - self.Fp_ref)
        return eF, eFp
