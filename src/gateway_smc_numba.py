"""Entropic gateway: histogram ABF vs ABF + birth-death Fisher-Rao vs ABF + SMC-WFR (CPU, numba).

Added 2026-12-04.  The accepted engine ``gateway_numba`` is NOT modified; this module adds a third
kind of arm to the same loop and calls the accepted numba kernels for everything that already exists.

Arm kinds
---------
0  ABF       histogram (P0) ABF, bias = M_j / (C_j + min_count) of the walker's own bin.
1  BD        ABF + the accepted uniform-target birth-death Fisher-Rao: ``gateway_numba.kde_density`` /
             ``uniform_scores`` / ``fr_resample`` called as they are (binned Gaussian KDE at eta, score
             S = log p - log q - KL clipped, death/clone probabilities 1 - exp(-g |S| dt_fr), event cap,
             pool law).  With only kinds 0 and 1 present, ``simulate`` consumes numba's global generator
             in exactly the order ``gateway_numba.simulate`` does, so those arms are BITWISE the accepted
             engine (tests/test_gateway_smc_numba.py T1); SMC arms draw from a separate numpy Generator
             and therefore never perturb them (T2).
2  SMC-WFR   ABF + the histogram Fisher-Rao step of the ABF-SMC-WFR algorithm (Crucinio & Pathiraja,
             arXiv:2506.05905, specialised to a uniform target marginal):

                 b_k = FR bin of xi(q_k),  H_j = #{k: b_k = j},
                 alpha = exp(-g(t) n_FR dt),
                 w_k  proportional to  H_{b_k}^(alpha - 1),
                 (A_1..A_K) ~ Resampling(w),   q_k <- q_{A_k}.

             This is the exact solution over one FR interval of the Fisher-Rao flow of KL(. || uniform)
             applied to the piecewise-constant histogram density (mu <- mu^alpha / Z), followed by
             resampling.  No kernel density estimate, no score clip, no event cap.

             Resampling schemes (``arm_resampler``):
             0  grouped systematic (default): walkers are ordered by FR bin (random order inside a bin),
                one uniform U places the K points U, U+1, ..., and walker i receives as many offspring as
                points fall in its interval of the cumulative K w.  Walkers with >= 1 offspring keep their
                slot; the extra copies fill the slots of the walkers with 0 offspring in random order.
                Unbiased (E[offspring_i] = K w_i), and because the ordering follows the bins a bin's
                population changes by less than one walker beyond its expectation.
             1  multinomial: A_k iid ~ w (the textbook scheme; kept only to show why it is not used:
                every opportunity replaces ~ K/e walkers whatever the weights).

             ``arm_predep`` = 1 (default for SMC, the order written on the algorithm slide): at loop
             index ``step`` the propagated walkers first deposit into (C, M), THEN the selection acts on
             them.  ``arm_predep`` = 0 reproduces the accepted engine's order for the BD arm: selection on
             the post-move positions, deposit at the next loop index (i.e. after selection).  The same
             opportunities and the same rate g are used in both orders.

The FR opportunities, the rate ramp g(t) = gamma (1 - exp(-step / ramp_steps)) and dt_fr = fr_every dt
are shared by kinds 1 and 2, so the two selection schemes are compared at matched Fisher-Rao strength
(not matched realised turnover).

Outputs per arm and save: raw bin accumulators (M_j, C_j), windowed and run-long ancestor ESS / N and
largest family share, basin fractions, cumulative replaced walkers, the walker histogram on
``N_MARG`` equal bins (marginal diagnostics).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

import gateway_numba as gn

XMIN, XMAX, N_GRID, X_BASIN = gn.XMIN, gn.XMAX, gn.N_GRID, gn.X_BASIN
N_MARG = 45                    # walker histogram saved for the marginal diagnostic
ABF, BD, SMC = 0, 1, 2


@njit(cache=True)
def fr_bin(x, lo, hi, nb):
    j = int(math.floor((x - lo) / (hi - lo) * nb))
    if j < 0:
        j = 0
    elif j > nb - 1:
        j = nb - 1
    return j


@njit(cache=True)
def smc_weights(X, n, nb, lo, hi, strength, bins, H, fac):
    """FR bins, counts and the per-bin weight factor H_j^(alpha - 1), alpha = exp(-strength).
    Returns sum_k H_{b_k}^(alpha-1) = sum_j H_j^alpha (the normaliser)."""
    for j in range(nb):
        H[j] = 0.0
    for i in range(n):
        j = fr_bin(X[i], lo, hi, nb)
        bins[i] = j
        H[j] += 1.0
    am1 = -(-math.expm1(-strength))            # alpha - 1 = -(1 - exp(-strength))
    tot = 0.0
    for j in range(nb):
        if H[j] > 0.0:
            fac[j] = math.exp(am1 * math.log(H[j]))
            tot += H[j] * fac[j]
        else:
            fac[j] = 0.0
    return tot


@njit(cache=True)
def smc_offspring_systematic(bins, n, nb, H, fac, tot, rng, order, sorted_idx, start, off):
    """Grouped systematic resampling: offspring counts ``off[:n]`` (sum = n) for weights
    w_i = fac[bins[i]] / tot.  Walkers are sorted by bin, in random order inside each bin."""
    for i in range(n):                          # random permutation (Fisher-Yates)
        order[i] = i
    for t in range(n - 1):
        j = t + int(rng.random() * (n - t))
        if j > n - 1:
            j = n - 1
        tmp = order[t]; order[t] = order[j]; order[j] = tmp
    acc = 0
    for j in range(nb):                         # counting sort by bin, stable w.r.t. the random order
        start[j] = acc
        acc += int(H[j])
    for t in range(n):
        i = order[t]
        b = bins[i]
        sorted_idx[start[b]] = i
        start[b] += 1
    U = rng.random()
    cdf = 0.0
    placed = 0
    for t in range(n):
        i = sorted_idx[t]
        cdf += n * fac[bins[i]] / tot
        if t == n - 1:
            cdf = float(n)                      # guard the last interval against round-off
        c = 0
        while placed < n and U + placed < cdf:
            c += 1
            placed += 1
        off[i] = c


@njit(cache=True)
def offspring_to_gather(off, n, rng, sel, dead, extra):
    """Gather index (new = old[sel]) from offspring counts: survivors keep their slot, the extra
    copies fill the dead slots in random order.  Returns the number of replaced walkers."""
    nd = 0
    ne = 0
    for i in range(n):
        sel[i] = i
        if off[i] == 0:
            dead[nd] = i
            nd += 1
        else:
            for _ in range(off[i] - 1):
                extra[ne] = i
                ne += 1
    for t in range(ne - 1):                     # shuffle the extra copies
        j = t + int(rng.random() * (ne - t))
        if j > ne - 1:
            j = ne - 1
        tmp = extra[t]; extra[t] = extra[j]; extra[j] = tmp
    for t in range(nd):
        sel[dead[t]] = extra[t]
    return nd


@njit(cache=True)
def smc_multinomial(bins, n, fac, tot, rng, sel, cum):
    """A_k iid ~ w.  Returns the number of slots whose occupant changed."""
    c = 0.0
    for i in range(n):
        c += fac[bins[i]] / tot
        cum[i] = c
    nrep = 0
    for k in range(n):
        u = rng.random() * c
        lo = 0
        hi = n - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cum[mid] > u:
                hi = mid
            else:
                lo = mid + 1
        sel[k] = lo
        if lo != k:
            nrep += 1
    return nrep


@njit(cache=True)
def smc_wfr_select(X, n, nb, lo, hi, strength, resampler, rng,
                   bins, H, fac, order, sorted_idx, start, off, sel, dead, extra, cum):
    """One SMC-WFR selection on CV values X[:n]; writes the gather index ``sel``; returns the number of
    replaced walkers (0: nothing to do)."""
    if strength <= 0.0 or n < 2:
        return 0
    tot = smc_weights(X, n, nb, lo, hi, strength, bins, H, fac)
    if resampler == 1:
        return smc_multinomial(bins, n, fac, tot, rng, sel, cum)
    smc_offspring_systematic(bins, n, nb, H, fac, tot, rng, order, sorted_idx, start, off)
    return offspring_to_gather(off, n, rng, sel, dead, extra)


@njit(cache=True)
def _force_dep(a, N, X, Y, fx, fy, jb, Mh, Ch, nb, H, oout, dom_amp, two_s2, s2):
    """Force + deposit of every walker of arm a (the accepted deposit block, verbatim)."""
    delta = (XMAX - XMIN) / nb
    for i in range(N):
        x = X[a, i]; y = Y[a, i]
        e = math.exp(-x * x / two_s2)
        om = oout + dom_amp * e
        dom = -dom_amp * (x / s2) * e
        f = 4.0 * H * x * (x * x - 1.0) + om * dom * y * y
        fx[i] = f
        fy[i] = om * om * y
        j = int(math.floor((x - XMIN) / delta + 1e-9))
        if j < 0:
            j = 0
        elif j > nb - 1:
            j = nb - 1
        jb[i] = j
        Ch[a, j] += 1.0
        Mh[a, j] += f


@njit(cache=True)
def simulate(noise_seed, N, n_steps, dt, beta, H, oout, oin, s,
             arm_kind, arm_nbins, arm_frbins, arm_resampler, arm_predep, max_bins, min_count,
             gamma, ramp_steps, fr_every, score_clip, cap,
             kern, r_eta, dx, x0, y0, save_at, ess_window, rng_smc):
    """All arms on shared Langevin noise.  ``save_at``: sorted completed-step counts (>= 1).
    ``rng_smc``: numpy Generator used by SMC arms only."""
    A = arm_kind.shape[0]
    n_saves = save_at.shape[0]
    X = np.empty((A, N)); Y = np.empty((A, N))
    for a in range(A):
        for i in range(N):
            X[a, i] = x0[i]; Y[a, i] = y0[i]
    Mh = np.zeros((A, max_bins)); Ch = np.zeros((A, max_bins))
    anc = np.empty((A, N), dtype=np.int64); anc_run = np.empty((A, N), dtype=np.int64)
    for a in range(A):
        for i in range(N):
            anc_run[a, i] = i
    out_M = np.zeros((A, n_saves, max_bins)); out_C = np.zeros((A, n_saves, max_bins))
    out_ess = np.zeros((A, n_saves)); out_wmax = np.zeros((A, n_saves))
    out_ess_run = np.zeros((A, n_saves)); out_wmax_run = np.zeros((A, n_saves))
    out_P = np.zeros((A, n_saves, 3))
    out_repl = np.zeros((A, n_saves))
    out_marg = np.zeros((A, n_saves, N_MARG))
    out_maxbias = np.zeros(A)
    tot_repl = np.zeros(A); n_events = np.zeros(A)

    fx = np.empty(N); fy = np.empty(N); jb = np.empty(N, dtype=np.int64)
    zx = np.empty(N); zy = np.empty(N)
    p = np.zeros(N_GRID); hist = np.zeros(N_GRID); S = np.empty(N)
    sel = np.empty(N, dtype=np.int64); die_c = np.empty(N, dtype=np.int64)
    clone_c = np.empty(N, dtype=np.int64); pool = np.empty(2 * N, dtype=np.int64)
    tmpx = np.empty(N); tmpy = np.empty(N); tmpa = np.empty(N, dtype=np.int64); tmpb = np.empty(N, dtype=np.int64)
    tmpf = np.empty(N); tmpg = np.empty(N); tmpj = np.empty(N, dtype=np.int64)
    cnt = np.zeros(N)
    nbmax = 1
    for a in range(A):
        if arm_frbins[a] > nbmax:
            nbmax = arm_frbins[a]
    bins = np.empty(N, dtype=np.int64); Hc = np.zeros(nbmax); fac = np.zeros(nbmax)
    order = np.empty(N, dtype=np.int64); sorted_idx = np.empty(N, dtype=np.int64)
    start = np.empty(nbmax, dtype=np.int64); off = np.empty(N, dtype=np.int64)
    dead = np.empty(N, dtype=np.int64); extra = np.empty(N, dtype=np.int64); cum = np.empty(N)

    np.random.seed(noise_seed)
    amp = math.sqrt(2.0 * dt / beta)
    dt_fr = dt * fr_every
    two_s2 = 2.0 * s * s
    s2 = s * s
    dom_amp = oin - oout
    ptr = 0
    for step in range(n_steps):
        if ess_window > 0 and step % ess_window == 0:
            for a in range(A):
                for i in range(N):
                    anc[a, i] = i
        for i in range(N):
            zx[i] = np.random.standard_normal()
        for i in range(N):
            zy[i] = np.random.standard_normal()
        do_fr = (step % fr_every) == 0
        if ramp_steps > 0:
            g = gamma * (1.0 - math.exp(-step / ramp_steps))
        else:
            g = gamma
        # the opportunity a pre-deposit arm takes at THIS loop index is the one the accepted order
        # took at the end of the previous index (same state: `step` completed steps)
        do_fr_prev = step >= 1 and ((step - 1) % fr_every) == 0
        if ramp_steps > 0:
            g_prev = gamma * (1.0 - math.exp(-(step - 1) / ramp_steps))
        else:
            g_prev = gamma
        for a in range(A):
            nb = arm_nbins[a]
            # --- deposit (all walkers before any bias read) ---
            _force_dep(a, N, X, Y, fx, fy, jb, Mh, Ch, nb, H, oout, dom_amp, two_s2, s2)
            # --- SMC-WFR selection, slide order: after the deposit of the propagated walkers ---
            if arm_kind[a] == 2 and arm_predep[a] == 1 and do_fr_prev and N >= 2:
                nrep = smc_wfr_select(X[a], N, arm_frbins[a], XMIN, XMAX, g_prev * dt_fr, arm_resampler[a], rng_smc,
                                      bins, Hc, fac, order, sorted_idx, start, off, sel, dead, extra, cum)
                if nrep > 0:
                    for i in range(N):
                        tmpx[i] = X[a, sel[i]]; tmpy[i] = Y[a, sel[i]]; tmpa[i] = anc[a, sel[i]]
                        tmpb[i] = anc_run[a, sel[i]]; tmpf[i] = fx[sel[i]]; tmpg[i] = fy[sel[i]]; tmpj[i] = jb[sel[i]]
                    for i in range(N):
                        X[a, i] = tmpx[i]; Y[a, i] = tmpy[i]; anc[a, i] = tmpa[i]
                        anc_run[a, i] = tmpb[i]; fx[i] = tmpf[i]; fy[i] = tmpg[i]; jb[i] = tmpj[i]
                    tot_repl[a] += nrep
                    n_events[a] += 1.0
            # --- move ---
            mb = out_maxbias[a]
            for i in range(N):
                j = jb[i]
                den = Ch[a, j] + min_count
                bias = Mh[a, j] / den if den > 0.0 else 0.0
                if abs(bias) > mb:
                    mb = abs(bias)
                X[a, i] = gn._reflect(X[a, i] + (-fx[i] + bias) * dt + amp * zx[i], XMIN, XMAX)
                Y[a, i] = Y[a, i] - fy[i] * dt + amp * zy[i]
            out_maxbias[a] = mb
            # --- selection on the post-move positions (accepted order) ---
            if do_fr and N >= 2 and (arm_kind[a] == 1 or (arm_kind[a] == 2 and arm_predep[a] == 0)):
                xa = X[a]
                nrep = 0
                if arm_kind[a] == 1:
                    gn.kde_density(xa, N, kern, r_eta, dx, p, hist)
                    gn.uniform_scores(xa, N, p, dx, score_clip, S)
                    kd, kc = gn.fr_resample(S, N, g, dt_fr, cap, sel, die_c, clone_c, pool)
                    did = kd + kc > 0
                    if did:
                        # replaced walkers = slots lost by the dead + by survivors dropped from the pool:
                        # count walkers of the old population absent from the new one
                        for i in range(N):
                            cnt[i] = 0.0
                        for i in range(N):
                            cnt[sel[i]] += 1.0
                        for i in range(N):
                            if cnt[i] == 0.0:
                                nrep += 1
                else:
                    nrep = smc_wfr_select(xa, N, arm_frbins[a], XMIN, XMAX, g * dt_fr, arm_resampler[a], rng_smc,
                                          bins, Hc, fac, order, sorted_idx, start, off, sel, dead, extra, cum)
                    did = nrep > 0
                if did:
                    for i in range(N):
                        tmpx[i] = X[a, sel[i]]; tmpy[i] = Y[a, sel[i]]; tmpa[i] = anc[a, sel[i]]; tmpb[i] = anc_run[a, sel[i]]
                    for i in range(N):
                        X[a, i] = tmpx[i]; Y[a, i] = tmpy[i]; anc[a, i] = tmpa[i]; anc_run[a, i] = tmpb[i]
                    tot_repl[a] += nrep
                    n_events[a] += 1.0
        # --- saves, after `step + 1` completed steps ---
        while ptr < n_saves and save_at[ptr] == step + 1:
            for a in range(A):
                nb = arm_nbins[a]
                for j in range(nb):
                    out_M[a, ptr, j] = Mh[a, j]
                    out_C[a, ptr, j] = Ch[a, j]
                for i in range(N):
                    cnt[i] = 0.0
                for i in range(N):
                    cnt[anc[a, i]] += 1.0
                ss = 0.0; mx = 0.0
                for i in range(N):
                    ss += cnt[i] * cnt[i]
                    if cnt[i] > mx:
                        mx = cnt[i]
                out_ess[a, ptr] = (N * N / ss) / N
                out_wmax[a, ptr] = mx / N
                for i in range(N):
                    cnt[i] = 0.0
                for i in range(N):
                    cnt[anc_run[a, i]] += 1.0
                ss = 0.0; mx = 0.0
                for i in range(N):
                    ss += cnt[i] * cnt[i]
                    if cnt[i] > mx:
                        mx = cnt[i]
                out_ess_run[a, ptr] = (N * N / ss) / N
                out_wmax_run[a, ptr] = mx / N
                for i in range(N):
                    x = X[a, i]
                    if x < -X_BASIN:
                        out_P[a, ptr, 0] += 1.0 / N
                    elif x > X_BASIN:
                        out_P[a, ptr, 2] += 1.0 / N
                    else:
                        out_P[a, ptr, 1] += 1.0 / N
                    out_marg[a, ptr, fr_bin(x, XMIN, XMAX, N_MARG)] += 1.0
                out_repl[a, ptr] = tot_repl[a]
            ptr += 1
    return (out_M, out_C, out_ess, out_wmax, out_ess_run, out_wmax_run, out_P, out_repl, out_marg,
            out_maxbias, n_events, X, Y)


def default_noise_seed(seed, N):
    return int(1_000_003 * int(seed) + 7919 * int(N)) % (2 ** 31 - 1)


def run(seed, N, n_steps, arms, cell, fr, save_at=None, ess_window=4000, noise_seed=None):
    """One (seed, N) job.  ``arms``: list of dicts
        dict(name=..., kind='abf'|'bd'|'smc', n_bins=180, fr_bins=45, resampler='systematic'|'multinomial',
             predep=True)
    ``cell``: dict(beta, H, omega_out, omega_in, s, dt);  ``fr``: dict(gamma, eta, fr_every, ramp_steps,
    score_clip, max_event_fraction, min_count, cap_min) -- the accepted keys.  All arms start from
    ``gateway_numba.init_left(seed, N)`` and share the Langevin noise."""
    kinds = dict(abf=ABF, bd=BD, smc=SMC)
    dx = gn.grid_dx()
    kern, r = gn.gaussian_kernel_np(fr["eta"], dx)
    x0, y0 = gn.init_left(seed, N, cell["beta"], cell["omega_out"], cell["omega_in"], cell["s"])
    if save_at is None:
        save_at, _ = gn.budget_save_grid(n_steps)
    save_at = np.asarray(save_at, dtype=np.int64)
    cap = max(int(fr["cap_min"]), int(math.floor(fr["max_event_fraction"] * N)))
    names = [a["name"] for a in arms]
    assert len(set(names)) == len(names)
    arm_kind = np.array([kinds[a["kind"]] for a in arms], dtype=np.int64)
    arm_nb = np.array([int(a.get("n_bins", 180)) for a in arms], dtype=np.int64)
    arm_frb = np.array([int(a.get("fr_bins", 45)) for a in arms], dtype=np.int64)
    arm_res = np.array([dict(systematic=0, multinomial=1)[a.get("resampler", "systematic")] for a in arms], dtype=np.int64)
    arm_pre = np.array([1 if (a["kind"] == "smc" and a.get("predep", True)) else 0 for a in arms], dtype=np.int64)
    if noise_seed is None:
        noise_seed = default_noise_seed(seed, N)
    rng_smc = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(noise_seed), 20261204])))
    out = simulate(int(noise_seed), int(N), int(n_steps), float(cell["dt"]), float(cell["beta"]), float(cell["H"]),
                   float(cell["omega_out"]), float(cell["omega_in"]), float(cell["s"]),
                   arm_kind, arm_nb, arm_frb, arm_res, arm_pre, int(arm_nb.max()), float(fr["min_count"]),
                   float(fr["gamma"]), float(fr["ramp_steps"]), int(fr["fr_every"]), float(fr["score_clip"]), int(cap),
                   kern, int(r), float(dx), x0, y0, save_at, int(ess_window), rng_smc)
    (M, C, ess, wmax, ess_run, wmax_run, P, repl, marg, maxbias, n_events, X, Y) = out
    return dict(arms=names, arm_kind=arm_kind, arm_nbins=arm_nb, arm_frbins=arm_frb, arm_resampler=arm_res,
                arm_predep=arm_pre, save_at=save_at, u=save_at / float(n_steps), times=save_at * float(cell["dt"]),
                M=M, C=C, ess=ess, wmax=wmax, ess_run=ess_run, wmax_run=wmax_run, P=P, repl=repl, marg=marg,
                maxbias=maxbias, n_events=n_events, X_final=X, Y_final=Y, cap=cap, noise_seed=int(noise_seed))
