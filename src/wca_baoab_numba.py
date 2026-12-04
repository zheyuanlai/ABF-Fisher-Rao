"""WCA dimer under kinetic (underdamped) Langevin dynamics integrated by BAOAB:
histogram ABF, ABF + birth-death Fisher-Rao, ABF + SMC-WFR (CPU, numba).  Added 2026-12-04.

Why this exists
---------------
The overdamped WCA engine (``wca_numba``) needs dt = 0.000125 for its Euler-Maruyama step to reproduce
the exact Gibbs free energy (docs/numerical_validation/WCA_LANGEVIN_VALIDATION.md), and at that step
uniform Fisher-Rao is harmful.  The original benchmark (WCA_dimer/input/input_file_ABF) is a LANGEVIN
simulation, friction 1, dt = 0.01.  This module runs that dynamics with the BAOAB splitting on the
INTENDED potential -- no per-particle force clip, no min_r clamp, no mean-force sample clip -- so the
only numerical parameter is dt, validated against the exact Metropolis reference by
scripts/wca_baoab/run_validation.py.

Model (identical to src/wca_validation.py, whose pair kernel is imported)
-------------------------------------------------------------------------
    U(q)  = sum_{i<j, (i,j) != (0,1), r_ij < r_c} V_WCA(r_ij) + V_dim(r_01),   r_c = 2^(1/6) sigma,
    z     = xi(q) = (r_01 - r_c) / (2 w),
    f(q)  = (w / r_01) d . (F_1 - F_0) - 2 w / (beta r_01),   d = q_0 - q_1, F = -grad U
            (Lelievre-Rousset-Stoltz local mean force; E[f | z] = F'(z)),
    wall  : U_wall(z) = (k_w / 2) [(z - z_max)_+^2 + (z_min - z)_+^2], added to the transport only and
            never to f (the production convention: the wall confines, the bias does not fight it).

Dynamics (unit masses), one force evaluation per step:
    B  p += (dt/2) T(q)          T = F + Gamma_n(z) grad xi + F_wall
    A  q += (dt/2) p
    O  p  = e^(-gamma dt) p + sqrt((1 - e^(-2 gamma dt)) / beta) G
    A  q += (dt/2) p
    B  p += (dt/2) T(q)          with the bias Gamma_{n+1} read AFTER the new state's deposit
The total force at a state is evaluated once and used for the closing B of the step that ends there and
the opening B of the step that starts there.

Loop index ``step`` = number of completed steps.  At every index, in this order:
  1. force, CV and local mean force of every replica; every replica deposits (C_j += 1, M_j += f)
     -- the PROPAGATED walkers, before any selection (the order on the ABF-SMC-WFR slide);
  2. save (accumulators, walker histogram, genealogy, energies);
  3. Fisher-Rao selection (arms of kind BD / SMC) if ``step`` is an opportunity:
     step >= 1, step >= fr_start, (step - fr_start) % fr_every == 0, and step < fr_stop if set.
     A copy takes the whole phase-space point (q, p) -- or, with ``mom_refresh``, q and a fresh
     Maxwell momentum -- together with the cached force and the ancestor label;
  4. bias Gamma = ramp * clamp(M_j / (C_j + min_count), +-abf_force_clip) of the replica's own bin,
     closing B of the previous step, then (unless this is the last index) B-A-O-A of the next one.

Arm kinds
---------
0 ABF      histogram ABF only.
1 BD       + the accepted uniform-target birth-death law, called from ``wca_numba`` as it is
           (``fr_uniform_event``: reflected Gaussian KDE at kde_bandwidth, score log p - log q - KL,
           recentred and clipped, death probability 1 - exp(-rate S+ dt_fr), cap floor(max_event_fraction N),
           copies drawn proportionally to S-).
2 SMC      + the histogram Fisher-Rao step of ABF-SMC-WFR (``gateway_smc_numba.smc_wfr_select``):
           w_k ~ H_{b_k}^(alpha - 1), alpha = exp(-rate * fr_every * dt), grouped systematic resampling.
3 FROZEN   a fixed bias table instead of the adaptive one (validation: the zero table is the unbiased
           dynamics; the exact mean force flattens the marginal so the whole CV range is sampled).

All arms of a job start from the same positions and momenta and share the O-step noise slot by slot;
each selection arm has its own random stream, derived from the arm NAME (so it does not depend on which
other arms are present).  A job with only an ABF arm is therefore the same trajectory as the ABF arm of
any other job with the same seed (tests/test_wca_baoab_numba.py).
"""
from __future__ import annotations

import math
import os
import sys
import zlib

import numpy as np
from numba import njit

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))

import gateway_smc_numba as gs          # noqa: E402  (smc_wfr_select)
import wca_numba as wn                  # noqa: E402  (fr_uniform_event, lattice_init, read-out)
import wca_validation as wv             # noqa: E402  (wca_pair, mimg: the validated intended potential)

ABF, BD, SMC, FROZEN = 0, 1, 2, 3
KINDS = dict(abf=ABF, bd=BD, smc=SMC, frozen=FROZEN)

#: Default knobs.  Physics and the ABF / FR conventions are the accepted WCA cell (wca_numba.ACCEPTED_CFG)
#: with every time knob expressed in PHYSICAL time; the EM-era regularisations are absent.
DEFAULT_CFG = dict(
    n_dim=10, a=1.5, sigma=1.0, epsilon=1.0, h=2.0, w=2.0, beta=1.0,
    dt=0.01, gamma=1.0,
    z_min=-0.2, z_max=1.2, n_bins=160, boundary_wall_strength=80.0, abf_force_clip=40.0, hist_min_count=0.0,
    abf_warmup_time=20.0, estimator_burn_in_time=20.0,
    fr_rate=0.1, fr_start_time=40.0, fr_stop_time=-1.0, fr_interval=0.01,
    n_grid=160, kde_bandwidth=0.07, score_clip=2.0, max_event_fraction=0.02, cap_min=0,
    fr_bins=20,
    ess_window_time=8.0, transition_lo=0.25, transition_hi=0.75, eval_z_lo=-0.1, eval_z_hi=1.1)


# ---------------------------------------------------------------------------------------------
# Physical force (no wall, no clip): the arithmetic of wca_validation.energy_force with work buffers
# ---------------------------------------------------------------------------------------------
@njit(cache=True)
def phys_force(q, L, sig, eps, h, w, rc, F, r2b, dxb, dyb):
    """U(q) and F = -grad U (into F) of the intended potential WITHOUT the wall.  Returns
    (U, min solvent-pair distance^2).  Same pair order and arithmetic as wca_validation.energy_force."""
    P = q.shape[0]
    sig2 = sig * sig
    rc2 = rc * rc
    invL = 1.0 / L
    for p in range(P):
        F[p, 0] = 0.0
        F[p, 1] = 0.0
    Uw = 0.0
    m2 = 1e300
    for i in range(P - 1):
        xi = q[i, 0]
        yi = q[i, 1]
        for j in range(i + 1, P):
            dx = xi - q[j, 0]
            dx = dx - L * np.rint(dx * invL)
            dy = yi - q[j, 1]
            dy = dy - L * np.rint(dy * invL)
            dxb[j] = dx
            dyb[j] = dy
            r2b[j] = dx * dx + dy * dy
        j0 = 2 if i == 0 else i + 1
        for j in range(j0, P):
            r2 = r2b[j]
            if r2 < m2:
                m2 = r2
            if r2 < rc2:
                V, s = wv.wca_pair(r2, sig2, eps, rc2)
                dx = dxb[j]
                dy = dyb[j]
                Uw += V
                F[i, 0] += s * dx
                F[i, 1] += s * dy
                F[j, 0] -= s * dx
                F[j, 1] -= s * dy
    dx = wv.mimg(q[0, 0] - q[1, 0], L)
    dy = wv.mimg(q[0, 1] - q[1, 1], L)
    r = math.sqrt(dx * dx + dy * dy)
    u = (r - rc - w) / w
    Vd = h * (1.0 - u * u) ** 2
    dV = -4.0 * h * u * (1.0 - u * u) / w
    c = -dV / r
    F[0, 0] += c * dx
    F[0, 1] += c * dy
    F[1, 0] -= c * dx
    F[1, 1] -= c * dy
    return Uw + Vd, m2


@njit(cache=True)
def _wrap(x, L):
    if 0.0 <= x < L:
        return x
    return x - L * math.floor(x / L)


# ---------------------------------------------------------------------------------------------
# The sampler
# ---------------------------------------------------------------------------------------------
@njit(cache=True)
def simulate(N, n_steps, arm_kind, arm_nb, arm_frbins, arm_rate, arm_start, arm_stop, arm_every, arm_refresh,
             max_bins, physp, simp, intp, grid, q0, p0, save_at, rng_noise, rng_arms, bias_tab, arm_frozen,
             arm_inside):
    """All arms of one job.

    physp = [L, sigma, eps, h, w, beta, r_c]
    simp  = [dt, gamma, z_min, z_max, wall, abf_clip, min_count, kde_bw, score_clip, tr_lo, tr_hi]
    intp  = [warmup_steps, burn_in_steps, ess_window_steps, cap]
    arm_* : per-arm kind, estimator bins, FR bins (SMC), FR rate, first / last (exclusive, -1 = never)
            opportunity step, opportunity spacing in steps, clone-momentum refresh flag.
    rng_arms: tuple of Generators, one per arm (selection randomness; unused by ABF / FROZEN arms).
    bias_tab: (A, max_bins) frozen bias of FROZEN arms (ignored otherwise).
    arm_frozen: 1 = the arm is driven by bias_tab instead of its adaptive estimate (always for FROZEN arms;
            optional for BD / SMC arms: selection on top of a fixed bias, the open-loop diagnostic).  The
            accumulators are filled as usual, so M / C is the mean force SAMPLED under that fixed bias.
    arm_inside: 1 = the selection of a BD / SMC arm acts only among the walkers INSIDE the domain
            [z_min, z_max]; walkers beyond the restraint walls are neither killed nor cloned (they are outside
            the support of the uniform target).  0 = the accepted treatment: they count in the edge bins.
    """
    L, sig, eps, h, w, beta, rc = physp[0], physp[1], physp[2], physp[3], physp[4], physp[5], physp[6]
    dt, gamma, z_min, z_max, wall = simp[0], simp[1], simp[2], simp[3], simp[4]
    abf_clip, min_count, kde_bw, score_clip, tr_lo, tr_hi = simp[5], simp[6], simp[7], simp[8], simp[9], simp[10]
    warmup, burn_in, ess_window, cap = intp[0], intp[1], intp[2], intp[3]
    A = arm_kind.shape[0]
    P = q0.shape[1]
    S_n = save_at.shape[0]
    G = grid.shape[0]
    z_b = 0.5 * (tr_lo + tr_hi)
    sq_kT = math.sqrt(1.0 / beta)
    c1 = math.exp(-gamma * dt)
    c3 = math.sqrt(1.0 - c1 * c1) * sq_kT
    hdt = 0.5 * dt
    win = ess_window if ess_window > 1 else 1

    # ---- state ----
    q = np.empty((A, N, P, 2)); pm = np.empty((A, N, P, 2))
    for a in range(A):
        for i in range(N):
            for p in range(P):
                q[a, i, p, 0] = q0[i, p, 0]; q[a, i, p, 1] = q0[i, p, 1]
                pm[a, i, p, 0] = p0[i, p, 0]; pm[a, i, p, 1] = p0[i, p, 1]
    Mb = np.zeros((A, max_bins)); Cb = np.zeros((A, max_bins))
    Mp = np.zeros((A, max_bins)); Cp = np.zeros((A, max_bins))
    anc = np.empty((A, N), dtype=np.int64); anc_w = np.empty((A, N), dtype=np.int64)
    cnt_r = np.ones((A, N), dtype=np.int64); cnt_w = np.ones((A, N), dtype=np.int64)
    s2_r = np.full(A, N, dtype=np.int64); s2_w = np.full(A, N, dtype=np.int64)
    for a in range(A):
        for i in range(N):
            anc[a, i] = i
            anc_w[a, i] = i
    min_ess_w = np.full(A, float(N))
    side = np.zeros((A, N), dtype=np.bool_)
    tot_c2s = np.zeros(A, dtype=np.int64); tot_s2c = np.zeros(A, dtype=np.int64)
    tot_repl = np.zeros(A, dtype=np.int64); n_event_opp = np.zeros(A, dtype=np.int64); n_opp = np.zeros(A, dtype=np.int64)
    n_cap_bind = np.zeros(A, dtype=np.int64)
    bias_absmax = np.zeros(A); clip_n = np.zeros(A); eval_n = np.zeros(A)
    sumU = np.zeros(A); nU = np.zeros(A); sumK = np.zeros(A); nK = np.zeros(A)
    sum_p2 = np.zeros(A); sum_p4 = np.zeros(A); n_p = np.zeros(A)
    fl_absmax = np.zeros(A); rmin2 = np.full(A, 1e300); n_close = np.zeros(A)
    nonfinite = np.zeros(A, dtype=np.int64)
    # diagnostics of the second half of the run (the stationary regime): where selection kills and clones
    # (per estimator bin; walkers outside the domain fall in the edge bins and are also counted apart)
    half = n_steps // 2
    death_h = np.zeros((A, max_bins)); birth_h = np.zeros((A, max_bins))
    sel_out = np.zeros((A, 4))            # deaths z < z_min, deaths z > z_max, births z < z_min, births z > z_max
    occ_out = np.zeros((A, 3))            # walker-steps with z < z_min, with z > z_max, all

    # ---- outputs ----
    o_Mb = np.zeros((A, S_n, max_bins)); o_Cb = np.zeros((A, S_n, max_bins))
    o_Mp = np.zeros((A, S_n, max_bins)); o_Cp = np.zeros((A, S_n, max_bins))
    o_zhist = np.zeros((A, S_n, max_bins)); o_frac = np.zeros((A, S_n, 3))
    o_repl = np.zeros((A, S_n), dtype=np.int64); o_nev = np.zeros((A, S_n), dtype=np.int64)
    o_ess = np.full((A, S_n), np.nan); o_wmax = np.full((A, S_n), np.nan)
    o_ess_w = np.full((A, S_n), np.nan); o_min_ess_w = np.full((A, S_n), np.nan)
    o_c2s = np.zeros((A, S_n), dtype=np.int64); o_s2c = np.zeros((A, S_n), dtype=np.int64)
    o_U = np.zeros((A, S_n)); o_K = np.zeros((A, S_n))

    # ---- work ----
    Fph = np.empty((N, P, 2)); F = np.empty((P, 2))
    r2b = np.empty(P); dxb = np.empty(P); dyb = np.empty(P)
    zc = np.empty(N); jb = np.empty(N, dtype=np.int64)
    d0x = np.empty(N); d0y = np.empty(N); r01a = np.empty(N); Uc = np.empty(N)
    fresh = np.zeros(N, dtype=np.bool_)
    noise = np.empty(N * P * 2)
    pk = np.empty(G); qk = np.empty(G); Sc = np.empty(N)
    dprob = np.empty(N); bwt = np.empty(N); cum = np.empty(N)
    deaths = np.empty(N, dtype=np.int64); sources = np.empty(N, dtype=np.int64)
    nbmax = 1
    for a in range(A):
        if arm_frbins[a] > nbmax:
            nbmax = arm_frbins[a]
    s_bins = np.empty(N, dtype=np.int64); s_H = np.zeros(nbmax); s_fac = np.zeros(nbmax)
    s_order = np.empty(N, dtype=np.int64); s_sorted = np.empty(N, dtype=np.int64)
    s_start = np.empty(nbmax, dtype=np.int64); s_off = np.empty(N, dtype=np.int64)
    s_sel = np.empty(N, dtype=np.int64); s_dead = np.empty(N, dtype=np.int64); s_extra = np.empty(N, dtype=np.int64)
    zin = np.empty(N); idx_in = np.empty(N, dtype=np.int64)

    ptr = 0
    for step in range(n_steps + 1):
        last = step == n_steps
        if not last:
            for k in range(N * P * 2):
                noise[k] = rng_noise.standard_normal()
        ramp = step / (warmup if warmup > 1 else 1)
        if ramp > 1.0:
            ramp = 1.0
        is_save = ptr < S_n and save_at[ptr] == step
        for a in range(A):
            if nonfinite[a] != 0:
                continue
            kind = arm_kind[a]
            nb = arm_nb[a]
            delta = (z_max - z_min) / nb
            # ---------- 1. force, CV, local mean force, deposit ----------
            Usum = 0.0
            for i in range(N):
                U, m2 = phys_force(q[a, i], L, sig, eps, h, w, rc, F, r2b, dxb, dyb)
                if not math.isfinite(U):
                    nonfinite[a] = step + 1
                    break
                Uc[i] = U
                Usum += U
                if m2 < rmin2[a]:
                    rmin2[a] = m2
                if m2 < 0.7482:                   # a solvent pair closer than 0.865 sigma
                    n_close[a] += 1.0
                for p in range(P):
                    Fph[i, p, 0] = F[p, 0]
                    Fph[i, p, 1] = F[p, 1]
                dx = wv.mimg(q[a, i, 0, 0] - q[a, i, 1, 0], L)
                dy = wv.mimg(q[a, i, 0, 1] - q[a, i, 1, 1], L)
                r = math.sqrt(dx * dx + dy * dy)
                z = (r - rc) / (2.0 * w)
                d0x[i] = dx; d0y[i] = dy; r01a[i] = r; zc[i] = z
                cur = z > z_b
                if step == 0:
                    side[a, i] = cur
                else:
                    if cur and not side[a, i]:
                        tot_c2s[a] += 1
                    elif side[a, i] and not cur:
                        tot_s2c[a] += 1
                    side[a, i] = cur
                fl = (w / r) * (dx * (F[1, 0] - F[0, 0]) + dy * (F[1, 1] - F[0, 1])) - 2.0 * w / (beta * r)
                if abs(fl) > fl_absmax[a]:
                    fl_absmax[a] = abs(fl)
                j = wn.hist_bin(z, z_min, delta, nb)
                jb[i] = j
                if step >= half:
                    occ_out[a, 2] += 1.0
                    if z < z_min:
                        occ_out[a, 0] += 1.0
                    elif z > z_max:
                        occ_out[a, 1] += 1.0
                Cb[a, j] += 1.0
                Mb[a, j] += fl
                if step >= burn_in:
                    Cp[a, j] += 1.0
                    Mp[a, j] += fl
            if nonfinite[a] != 0:
                continue
            if step >= burn_in:
                sumU[a] += Usum
                nU[a] += N
            # ---------- 2. save ----------
            if is_save:
                for j in range(nb):
                    o_Mb[a, ptr, j] = Mb[a, j]; o_Cb[a, ptr, j] = Cb[a, j]
                    o_Mp[a, ptr, j] = Mp[a, j]; o_Cp[a, ptr, j] = Cp[a, j]
                for i in range(N):
                    z = zc[i]
                    if z < tr_lo:
                        o_frac[a, ptr, 0] += 1.0 / N
                    elif z <= tr_hi:
                        o_frac[a, ptr, 1] += 1.0 / N
                    else:
                        o_frac[a, ptr, 2] += 1.0 / N
                    o_zhist[a, ptr, jb[i]] += 1.0
                o_repl[a, ptr] = tot_repl[a]; o_nev[a, ptr] = n_event_opp[a]
                o_c2s[a, ptr] = tot_c2s[a]; o_s2c[a, ptr] = tot_s2c[a]
                o_U[a, ptr] = Usum / N
                if kind == 1 or kind == 2:
                    mx = 0
                    for i in range(N):
                        if cnt_r[a, i] > mx:
                            mx = cnt_r[a, i]
                    o_ess[a, ptr] = (float(N) * float(N)) / float(s2_r[a])
                    o_wmax[a, ptr] = mx / float(N)
                    o_ess_w[a, ptr] = (float(N) * float(N)) / float(s2_w[a])
                    o_min_ess_w[a, ptr] = min_ess_w[a]
            # ---------- 3. Fisher-Rao selection on the deposited state ----------
            k = 0
            if (kind == 1 or kind == 2) and step >= 1 and step >= arm_start[a] and not last:
                ev = arm_every[a] if arm_every[a] > 1 else 1
                if (step - arm_start[a]) % ev == 0 and (arm_stop[a] < 0 or step < arm_stop[a]):
                    n_opp[a] += 1
                    dt_eff = dt * ev
                    zsel = zc
                    nsel = N
                    if arm_inside[a] == 1:
                        nsel = 0
                        for i in range(N):
                            if zc[i] >= z_min and zc[i] <= z_max:
                                zin[nsel] = zc[i]
                                idx_in[nsel] = i
                                nsel += 1
                        zsel = zin
                    if nsel < 2:
                        k = 0
                    elif kind == 1:
                        k, n_cand = wn.fr_uniform_event(zsel, nsel, grid, kde_bw, z_min, z_max, score_clip, arm_rate[a],
                                                        dt_eff, cap, rng_arms[a], pk, qk, Sc, dprob, bwt,
                                                        deaths, sources, cum)
                        if n_cand > k:
                            n_cap_bind[a] += 1
                    else:
                        nrep = gs.smc_wfr_select(zsel, nsel, arm_frbins[a], z_min, z_max, arm_rate[a] * dt_eff, 0,
                                                 rng_arms[a], s_bins, s_H, s_fac, s_order, s_sorted, s_start,
                                                 s_off, s_sel, s_dead, s_extra, cum)
                        k = 0
                        if nrep > 0:
                            for i in range(nsel):
                                if s_sel[i] != i:
                                    deaths[k] = i
                                    sources[k] = s_sel[i]
                                    k += 1
                    if arm_inside[a] == 1:
                        for t in range(k):
                            deaths[t] = idx_in[deaths[t]]
                            sources[t] = idx_in[sources[t]]
                    if k > 0:
                        n_event_opp[a] += 1
                        for t in range(k):
                            d = deaths[t]
                            s = sources[t]
                            if step >= half:
                                death_h[a, jb[d]] += 1.0
                                birth_h[a, jb[s]] += 1.0
                                if zc[d] < z_min:
                                    sel_out[a, 0] += 1.0
                                elif zc[d] > z_max:
                                    sel_out[a, 1] += 1.0
                                if zc[s] < z_min:
                                    sel_out[a, 2] += 1.0
                                elif zc[s] > z_max:
                                    sel_out[a, 3] += 1.0
                            for p in range(P):
                                q[a, d, p, 0] = q[a, s, p, 0]; q[a, d, p, 1] = q[a, s, p, 1]
                                Fph[d, p, 0] = Fph[s, p, 0]; Fph[d, p, 1] = Fph[s, p, 1]
                            if arm_refresh[a] == 1:
                                for p in range(P):
                                    pm[a, d, p, 0] = sq_kT * rng_arms[a].standard_normal()
                                    pm[a, d, p, 1] = sq_kT * rng_arms[a].standard_normal()
                                fresh[d] = True
                            else:
                                for p in range(P):
                                    pm[a, d, p, 0] = pm[a, s, p, 0]; pm[a, d, p, 1] = pm[a, s, p, 1]
                                fresh[d] = fresh[s]
                            zc[d] = zc[s]; jb[d] = jb[s]; d0x[d] = d0x[s]; d0y[d] = d0y[s]; r01a[d] = r01a[s]
                            side[a, d] = side[a, s]
                            o = anc[a, d]; nw = anc[a, s]
                            s2_r[a] += 1 - 2 * cnt_r[a, o]
                            cnt_r[a, o] -= 1
                            s2_r[a] += 2 * cnt_r[a, nw] + 1
                            cnt_r[a, nw] += 1
                            anc[a, d] = nw
                            o = anc_w[a, d]; nw = anc_w[a, s]
                            s2_w[a] += 1 - 2 * cnt_w[a, o]
                            cnt_w[a, o] -= 1
                            s2_w[a] += 2 * cnt_w[a, nw] + 1
                            cnt_w[a, nw] += 1
                            anc_w[a, d] = nw
                        tot_repl[a] += k
                        e = (float(N) * float(N)) / float(s2_w[a])
                        if e < min_ess_w[a]:
                            min_ess_w[a] = e
                    if step % win == 0:
                        for i in range(N):
                            anc_w[a, i] = i
                            cnt_w[a, i] = 1
                        s2_w[a] = N
            # ---------- 4. bias, closing B, then B-A-O-A ----------
            Ksum = 0.0
            for i in range(N):
                j = jb[i]
                if kind == 3 or arm_frozen[a] == 1:
                    mfz = bias_tab[a, j]
                else:
                    den = Cb[a, j] + min_count
                    raw = Mb[a, j] / den if den > 0.0 else 0.0
                    ab = abs(raw)
                    if ab > bias_absmax[a]:
                        bias_absmax[a] = ab
                    if ab > abf_clip:
                        clip_n[a] += 1.0
                        raw = abf_clip if raw > 0.0 else -abf_clip
                    eval_n[a] += 1.0
                    mfz = ramp * raw
                z = zc[i]
                up = z - z_max
                if up < 0.0:
                    up = 0.0
                lo = z - z_min
                if lo > 0.0:
                    lo = 0.0
                tz = mfz - wall * (up + lo)              # force along grad xi: bias + wall
                den4 = 2.0 * w * r01a[i]
                gx = tz * d0x[i] / den4
                gy = tz * d0y[i] / den4
                Fph[i, 0, 0] += gx; Fph[i, 0, 1] += gy
                Fph[i, 1, 0] -= gx; Fph[i, 1, 1] -= gy
                base = i * P * 2
                for p in range(P):
                    px = pm[a, i, p, 0]
                    py = pm[a, i, p, 1]
                    if step > 0 and not fresh[i]:
                        px += hdt * Fph[i, p, 0]                         # closing B of the previous step
                        py += hdt * Fph[i, p, 1]
                    Ksum += 0.5 * (px * px + py * py)
                    if step >= burn_in:
                        p2 = px * px
                        sum_p2[a] += p2; sum_p4[a] += p2 * p2
                        p2 = py * py
                        sum_p2[a] += p2; sum_p4[a] += p2 * p2
                    if last:
                        pm[a, i, p, 0] = px; pm[a, i, p, 1] = py
                        continue
                    px += hdt * Fph[i, p, 0]                             # B
                    py += hdt * Fph[i, p, 1]
                    qx = q[a, i, p, 0] + hdt * px                        # A
                    qy = q[a, i, p, 1] + hdt * py
                    px = c1 * px + c3 * noise[base + 2 * p]              # O
                    py = c1 * py + c3 * noise[base + 2 * p + 1]
                    qx = qx + hdt * px                                   # A
                    qy = qy + hdt * py
                    q[a, i, p, 0] = _wrap(qx, L)
                    q[a, i, p, 1] = _wrap(qy, L)
                    pm[a, i, p, 0] = px; pm[a, i, p, 1] = py
                fresh[i] = False
            if step >= burn_in:
                sumK[a] += Ksum
                nK[a] += N
                n_p[a] += 2.0 * N * P
            if is_save:
                o_K[a, ptr] = Ksum / N
        if is_save:
            ptr += 1
    return (o_Mb, o_Cb, o_Mp, o_Cp, o_zhist, o_frac, o_repl, o_nev, o_ess, o_wmax, o_ess_w, o_min_ess_w,
            o_c2s, o_s2c, o_U, o_K, bias_absmax, clip_n, eval_n, sumU, nU, sumK, nK, sum_p2, sum_p4, n_p,
            fl_absmax, rmin2, n_close, nonfinite, min_ess_w, n_opp, n_cap_bind, q, pm, anc,
            death_h, birth_h, sel_out, occ_out)


# ---------------------------------------------------------------------------------------------
# Python wrappers
# ---------------------------------------------------------------------------------------------
def steps_of(t, dt):
    """Physical time -> step count (exact multiple required to 1e-9)."""
    s = int(round(float(t) / float(dt)))
    assert abs(s * float(dt) - float(t)) < 1e-9 * max(1.0, abs(float(t))), f"{t} is not a multiple of dt {dt}"
    return s


def arm_stream(noise_seed, name):
    """Selection stream of an arm: depends on (noise_seed, arm name) only."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(noise_seed), 7, zlib.crc32(name.encode())])))


def initial_state(seed, N, cfg):
    """Positions: the accepted lattice start of ``seed`` (all replicas compact, z = 0).  Momenta: Maxwell."""
    acc = dict(wn.ACCEPTED_CFG, n_dim=cfg["n_dim"], a=cfg["a"], sigma=cfg["sigma"], epsilon=cfg["epsilon"],
               h=cfg["h"], w=cfg["w"], beta=cfg["beta"])
    q0 = wn.lattice_init(seed, N, acc)
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), int(N), 11])))
    p0 = g.standard_normal(q0.shape) / math.sqrt(cfg["beta"])
    return np.ascontiguousarray(q0, dtype=np.float64), np.ascontiguousarray(p0, dtype=np.float64)


def run(seed, N, T, arms, cfg=None, save_every=5.0, q0=None, p0=None, noise_seed=None, bias_tables=None):
    """One job.  ``arms``: list of dicts
        dict(name=..., kind='abf'|'bd'|'smc'|'frozen', [n_bins], [fr_bins], [fr_rate], [fr_start_time],
             [fr_stop_time], [fr_interval], [mom_refresh])
    with per-arm overrides of the cfg values of the same name.  ``bias_tables``: {arm name: (n_bins,) array}
    for FROZEN arms (the bias force per estimator bin).  ``save_every`` in physical time (also saves at 0).
    Returns a dict of arrays; ``M_rep``/``C_rep`` are the reported accumulators (post burn-in once
    t >= estimator_burn_in_time, the all-steps ones before), as in wca_numba."""
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    assert set(cfg) == set(DEFAULT_CFG), sorted(set(cfg) ^ set(DEFAULT_CFG))
    dt = float(cfg["dt"])
    n_steps = steps_of(T, dt)
    every = steps_of(save_every, dt)
    save_at = np.arange(0, n_steps + 1, every, dtype=np.int64)
    if save_at[-1] != n_steps:
        save_at = np.append(save_at, n_steps)
    names = [a["name"] for a in arms]
    assert len(set(names)) == len(names), "arm names must be unique"
    A = len(arms)
    g = lambda a, k: a.get(k, cfg[k])
    arm_kind = np.array([KINDS[a["kind"]] for a in arms], dtype=np.int64)
    arm_nb = np.array([int(g(a, "n_bins")) for a in arms], dtype=np.int64)
    arm_frb = np.array([int(g(a, "fr_bins")) for a in arms], dtype=np.int64)
    arm_rate = np.array([float(g(a, "fr_rate")) for a in arms], dtype=np.float64)
    arm_start = np.array([steps_of(g(a, "fr_start_time"), dt) for a in arms], dtype=np.int64)
    arm_stop = np.array([(-1 if float(g(a, "fr_stop_time")) < 0 else steps_of(g(a, "fr_stop_time"), dt)) for a in arms],
                        dtype=np.int64)
    arm_every = np.array([max(1, steps_of(g(a, "fr_interval"), dt)) for a in arms], dtype=np.int64)
    arm_refresh = np.array([1 if a.get("mom_refresh", False) else 0 for a in arms], dtype=np.int64)
    L = cfg["n_dim"] * cfg["a"]
    rc = 2.0 ** (1.0 / 6.0) * cfg["sigma"]
    physp = np.array([L, cfg["sigma"], cfg["epsilon"], cfg["h"], cfg["w"], cfg["beta"], rc], dtype=np.float64)
    simp = np.array([dt, cfg["gamma"], cfg["z_min"], cfg["z_max"], cfg["boundary_wall_strength"], cfg["abf_force_clip"],
                     cfg["hist_min_count"], cfg["kde_bandwidth"], cfg["score_clip"], cfg["transition_lo"],
                     cfg["transition_hi"]], dtype=np.float64)
    cap = max(int(cfg["cap_min"]), int(math.floor(cfg["max_event_fraction"] * N)))
    intp = np.array([steps_of(cfg["abf_warmup_time"], dt), steps_of(cfg["estimator_burn_in_time"], dt),
                     steps_of(cfg["ess_window_time"], dt), cap], dtype=np.int64)
    grid = np.linspace(cfg["z_min"], cfg["z_max"], int(cfg["n_grid"]))
    if q0 is None or p0 is None:
        q0i, p0i = initial_state(seed, N, cfg)
        q0 = q0i if q0 is None else q0
        p0 = p0i if p0 is None else p0
    q0 = np.ascontiguousarray(q0, dtype=np.float64)
    p0 = np.ascontiguousarray(p0, dtype=np.float64)
    P = cfg["n_dim"] ** 2
    assert q0.shape == (N, P, 2) and p0.shape == (N, P, 2)
    if noise_seed is None:
        noise_seed = wn.default_noise_seed(seed, N)
    rng_noise = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(noise_seed), 3])))
    rng_arms = tuple(arm_stream(noise_seed, nm) for nm in names)
    max_bins = int(arm_nb.max())
    tab = np.zeros((A, max_bins))
    arm_frozen = np.array([1 if (a["kind"] == "frozen" or a.get("frozen_bias", False)) else 0 for a in arms], dtype=np.int64)
    arm_inside = np.array([1 if a.get("inside_only", False) else 0 for a in arms], dtype=np.int64)
    for i, a in enumerate(arms):
        if arm_frozen[i]:
            b = np.asarray((bias_tables or {}).get(a["name"], np.zeros(arm_nb[i])), dtype=np.float64)
            assert b.shape == (arm_nb[i],)
            tab[i, :arm_nb[i]] = b
    out = simulate(int(N), int(n_steps), arm_kind, arm_nb, arm_frb, arm_rate, arm_start, arm_stop, arm_every,
                   arm_refresh, max_bins, physp, simp, intp, grid, q0, p0, save_at, rng_noise, rng_arms, tab,
                   arm_frozen, arm_inside)
    (Mb, Cb, Mp, Cp, zhist, frac, repl, nev, ess, wmax, ess_w, min_ess_w_t, c2s, s2c, U_t, K_t, bias_absmax, clip_n,
     eval_n, sumU, nU, sumK, nK, sum_p2, sum_p4, n_p, fl_absmax, rmin2, n_close, nonfinite, min_ess_w, n_opp,
     n_cap_bind, q_fin, p_fin, anc, death_h, birth_h, sel_out, occ_out) = out
    prod = save_at >= intp[1]
    sel = (arm_kind == BD) | (arm_kind == SMC)
    return dict(arms=names, arm_kind=arm_kind, arm_nbins=arm_nb, arm_frbins=arm_frb, arm_rate=arm_rate,
                arm_start=arm_start, arm_stop=arm_stop, arm_every=arm_every, arm_refresh=arm_refresh,
                save_at=save_at, times=save_at * dt, N=int(N), n_steps=int(n_steps), seed=int(seed), cap=int(cap),
                noise_seed=int(noise_seed), cfg=cfg,
                M_bias=Mb, C_bias=Cb, M_prod=Mp, C_prod=Cp,
                M_rep=np.where(prod[None, :, None], Mp, Mb), C_rep=np.where(prod[None, :, None], Cp, Cb),
                rep_is_prod=prod, z_hist=zhist, frac_regions=frac, repl_cumulative=repl, n_event_opportunities=nev,
                ancestor_ess=ess, max_ancestor_frac=wmax, ancestor_ess_window=ess_w,
                min_ancestor_ess_window_t=min_ess_w_t, min_ancestor_ess_window=np.where(sel, min_ess_w, np.nan),
                n_c2s=c2s, n_s2c=s2c, U_mean_t=U_t, K_mean_t=K_t, bias_absmax=bias_absmax,
                bias_clip_fraction=clip_n / np.maximum(eval_n, 1.0),
                U_mean=sumU / np.maximum(nU, 1.0), K_mean=sumK / np.maximum(nK, 1.0),
                p2_mean=sum_p2 / np.maximum(n_p, 1.0), p4_mean=sum_p4 / np.maximum(n_p, 1.0),
                fl_absmax=fl_absmax, rmin=np.sqrt(rmin2), n_close=n_close,
                n_force_evals=float(N) * float(n_steps + 1),
                nonfinite=nonfinite, n_opportunities=n_opp, n_cap_binding=n_cap_bind,
                arm_frozen=arm_frozen, arm_inside=arm_inside, bias_table=tab, death_hist_late=death_h, birth_hist_late=birth_h,
                sel_outside_late=sel_out, occ_outside_late=occ_out,
                q_final=q_fin, p_final=p_fin, ancestors_final=anc)


def save_result(res, path, keep_state=False):
    import json
    drop = {"cfg", "arms"} | (set() if keep_state else {"q_final", "p_final", "ancestors_final"})
    arrays = {k: np.asarray(v) for k, v in res.items() if k not in drop}
    np.savez_compressed(path, cfg_json=json.dumps(res["cfg"]), arms_json=json.dumps(list(res["arms"])), **arrays)


def load_result(path):
    import json
    with np.load(path, allow_pickle=False) as d:
        res = {k: d[k] for k in d.files if k not in ("cfg_json", "arms_json")}
        res["cfg"] = json.loads(str(d["cfg_json"]))
        res["arms"] = json.loads(str(d["arms_json"]))
    return res


def readout_sim(cfg, n_bins=None):
    """The accepted SimConfig with this job's dt and bin count: what the accepted read-out needs."""
    nb = int(cfg["n_bins"] if n_bins is None else n_bins)
    acc = dict(wn.ACCEPTED_CFG, n_bins=nb)
    for k in ("z_min", "z_max", "n_grid", "eval_z_lo", "eval_z_hi", "transition_lo", "transition_hi"):
        assert float(cfg[k]) == float(wn.ACCEPTED_CFG[k]), k
    sim, _ = wn.setup_from_cfg(acc)
    return sim


def score(res, arm, reference, sim=None):
    """Accepted read-out (``wca_numba.score_accumulators``) of the REPORTED estimator of one arm against
    ``reference`` (the exact Metropolis profile: scripts/numerical_validation/rescore_wca_history.mc_reference)."""
    a = list(res["arms"]).index(arm) if isinstance(arm, str) else int(arm)
    nb = int(np.asarray(res["arm_nbins"])[a])
    if sim is None:
        sim = readout_sim(res["cfg"], nb)
    return wn.score_accumulators(np.asarray(res["M_rep"])[a, :, :nb], np.asarray(res["C_rep"])[a, :, :nb],
                                 np.asarray(res["save_at"]), dt=float(res["cfg"]["dt"]), n_bins=nb, sim=sim,
                                 reference=reference)
