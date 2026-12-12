"""Corrected 2-D ABF (+ oracle marginal Fisher--Rao) sampler for atomistic Ace-Ala-Nme.

Two arms only, and **the only difference between them is the birth--death step**:

    ``abf``        2-D ABF on (phi, psi)
    ``fr_oracle``  the same, plus mFR birth--death against the ACCEPTED reference target
                   ``q ~ exp(-beta (F_ref - B))``

Everything else is shared and frozen: force field, integrator, dt, gamma, temperature, dtype,
CV convention, grid parity, estimator settings, projection, warmup, clipping, initial ensemble,
and the per-step dynamical noise stream (so a paired seed sees *identical* Langevin noise in
both arms until a replacement actually occurs).

Deliberately absent -- these are separate future ``mFR-ABF-v2`` ablations, not part of the first
comparison: exponential forgetting, weighted projection, clone-discounted effective counts,
lagged targets, tempered targets.

Correctness properties enforced here
------------------------------------
* **Fixed-consumption RNG.** The dynamical noise is one fixed-shape draw per step from a
  method-independent generator.  The FR generator is per-seed and consumes a fixed number of
  values per FR *event opportunity*, independent of how many replacements fire, so changing one
  seed's event pattern cannot perturb any other seed.
* **Full-state cloning.** A birth copies the parent position and cached physical force, inherits
  both genealogy labels, and draws fresh Maxwell momenta; the parent is untouched.
* **Non-finite containment.** Every quantity feeding the accumulator is checked on-device.  Bad
  samples are masked out of *both* the force sums and the counts, so one bad replica can never
  contaminate a seed's global accumulator; the event is counted and the run aborts at the next
  save boundary with a full diagnostic dump.
* **Online/frozen consistency.** The projection asserts ``gB == spectral_gradient(B)``; the
  applied CV force is that same gradient, magnitude-clipped (never per-component, which would
  reintroduce the curl the projection exists to remove).
* **No host sync in the hot loop.** All diagnostics accumulate on device; transfers happen only
  at ``save_every``.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from alkanes import density2d as d2
from alkanes import periodic as per
from alkanes import poisson2d as ps

from .dynamics import KB, SeedFailure
from .projection import clip_magnitude, require_odd_grid

EPS = 1.0e-12
TWO_PI = 2.0 * math.pi

METHODS = ("abf", "fr_oracle", "fr_uniform", "fr_support", "smc_uniform", "linear_uniform", "diffusion_uniform")
FR_METHODS = ("fr_oracle", "fr_uniform", "fr_support", "smc_uniform", "linear_uniform", "diffusion_uniform")
# 'linear_uniform' / 'diffusion_uniform' and the options kde_kernel, laplacian_scale, bias_mode = "frozen":
# paper campaign (docs/paper_campaign/EXPERIMENT_PLAN.md, 2026-12-13)


@dataclass(frozen=True)
class AlaSimConfig:
    """Frozen configuration.  Estimator settings are the accepted shared values."""
    # --- dynamics (frozen physical model) ---
    dt: float = 0.001                      # ps  (1 fs)
    gamma: float = 1.0                     # ps^-1
    temperature: float = 300.0             # K
    n_steps: int = 100_000
    n_replicas: int = 2048
    save_every: int = 1_000
    rng_seed: int = 20260810
    # --- estimator (frozen, shared by both arms) ---
    n_grid: int = 97                       # ODD: no Nyquist row exists
    abf_bandwidth: float = 0.08            # rad
    kde_bandwidth: float = 0.15            # rad
    abf_min_count: float = 200.0
    abf_force_clip: float = 200.0          # kJ/mol/rad -- a GUARD, not a regulariser
    project_every: int = 50
    estimator_stride: int = 1
    abf_warmup_steps: int = 5_000
    estimator_burn_in_steps: int = 0
    # --- mean-force estimator (docs/ALANINE_HISTOGRAM_ABF.md) ---
    #   "kernel"     the accepted wrapped-Gaussian Nadaraya--Watson ratio at abf_bandwidth
    #   "histogram"  adaptive-box histogram: per cell the smallest centred (2k+1)^2 box of grid
    #                cells, k <= abf_hist_levels, whose count reaches abf_min_count; a cell with
    #                no such box gets zero force (the kernel's trust rule on the pooled count)
    abf_estimator: str = "kernel"
    abf_hist_levels: int = 4
    abf_hist_fixed: bool = False           # True: always the (2L+1)^2 box = one fixed bin size
    # record the raw accumulators (csum, f1s, f2s; float32) at every save so ANY estimator
    # rule can be re-scored offline at fixed data.  Pure output: bit-inert on the trajectory.
    store_accumulators: bool = False
    # movie record (docs/ALANINE_MOVIES.md): every ``store_snapshots`` steps (0 = off) the walker angles,
    # persistent walker ids, basin labels and live PMF of ONE seed (``snapshot_seed_index``), plus the
    # realised FR deaths / births at their pre-replacement angles.  Pure output: consumes no RNG.
    store_snapshots: int = 0
    snapshot_seed_index: int = 0
    # --- Fisher--Rao (oracle arm only) ---
    fr_rate: float = 0.05
    score_clip: float = 2.0
    fr_start_steps: int = 20_000           # 20 ps
    fr_every: int = 500                    # 0.5 ps
    max_event_fraction: float = 0.05
    lineage_reset_steps: int = 6_000       # 6 ps age-aware genealogy window
    fr_support_min_count: float = 1.0      # fr_support only: a cell is "visited" at this count
    fr_stop_steps: int = 0                 # FR events only at nxt < fr_stop_steps; 0 = never stop
    # smc_uniform only (docs/ALANINE_SMC_WFR.md): selection cells per axis on the torus (12 = 30 deg cells)
    smc_bins: int = 12
    # paper campaign (2026-12-13), dropped from the hash at their defaults:
    #   kde_kernel "images": wrapped Gaussian summed over all 2 pi images (exact at wide bandwidths)
    #   laplacian_scale: a of ABF-Diffusion, raw score -a (p_11 + p_22)/p (diffusion_uniform only)
    #   bias_mode "frozen" (method 'abf' only): the caller's periodic potential frozen_potential (n, n) on the torus
    #       grid -- the smoothed, capped reference free energy -- is applied through ps.spectral_gradient, the operator
    #       the adaptive path uses for gB = grad B, at full strength from step 0; the field is conservative by
    #       construction (curl checked at start-up), the estimator keeps accumulating (method-neutral mean-force
    #       reference runs); frozen_label names the potential and enters the hash
    kde_kernel: str = "historical"
    laplacian_scale: float = 1.0
    bias_mode: str = "adaptive"
    frozen_label: str = ""

    _HASH_DEFAULT_DROP = ("abf_estimator", "abf_hist_levels", "abf_hist_fixed",
                          "fr_support_min_count", "fr_stop_steps", "smc_bins", "kde_kernel", "laplacian_scale",
                          "bias_mode", "frozen_label")
    _HASH_ALWAYS_DROP = ("store_accumulators", "store_snapshots", "snapshot_seed_index")   # output-only

    def config_hash(self):
        """Fields added after the accepted runs are dropped at their defaults, so every legacy
        ``config_hash`` / run id is unchanged (tests/fixtures/ala_pre_histogram_hashes.json);
        output-only flags are dropped unconditionally."""
        import hashlib, json
        d = asdict(self)
        for k in self._HASH_DEFAULT_DROP:
            if d[k] == getattr(type(self), k):
                d.pop(k)
        for k in self._HASH_ALWAYS_DROP:
            d.pop(k)
        return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def assert_no_reference_leakage(method, reference_F):
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    if method == "fr_oracle":
        if reference_F is None:
            raise ValueError("fr_oracle requires the reference free energy.")
        return
    if reference_F is not None:
        raise AssertionError(
            f"NO-REFERENCE-LEAKAGE VIOLATION: method={method!r} received a reference free "
            "energy; only fr_oracle may.")


def _box_sum_1d(x, k, dim):
    """Periodic sum of ``x`` over offsets ``-k..k`` along ``dim`` (box of ``2k+1`` cells)."""
    out = x
    for s in range(1, int(k) + 1):
        out = out + torch.roll(x, s, dims=dim) + torch.roll(x, -s, dims=dim)
    return out


def box_sum2(x, k):
    """Periodic ``(2k+1) x (2k+1)`` box sum of ``x (..., n1, n2)``; ``k = 0`` returns ``x``."""
    if int(k) == 0:
        return x
    return _box_sum_1d(_box_sum_1d(x, k, -2), k, -1)


def adaptive_box_mean_force(f1s, f2s, csum, levels, min_count, fixed=False):
    """Adaptive-box histogram mean force on the native grid (docs/ALANINE_HISTOGRAM_ABF.md).

    For every cell, the smallest level ``k in 0..levels`` whose periodic ``(2k+1)^2`` box count
    reaches ``min_count`` supplies ``M_k / C_k`` (force-sum box over count box); a cell with no
    such level gets zero force and reports the coarsest box count (< ``min_count``), so the
    caller's trust test ``den >= min_count`` stays consistent.  ``fixed=True`` uses the level
    ``levels`` box for every cell (one fixed bin size).  Returns ``(g1, g2, den, level)`` with
    ``level = -1`` where untrusted.  No smoothing, no interpolation: the bin size IS the
    adaptivity.
    """
    g1 = torch.zeros_like(csum)
    g2 = torch.zeros_like(csum)
    den = torch.zeros_like(csum)
    chosen = torch.zeros_like(csum, dtype=torch.bool)
    level = torch.full_like(csum, -1, dtype=torch.long)
    ks = [int(levels)] if fixed else range(int(levels) + 1)
    C = csum
    for k in ks:
        C, M1, M2 = box_sum2(csum, k), box_sum2(f1s, k), box_sum2(f2s, k)
        ok = (~chosen) & (C >= min_count)
        safe = C.clamp_min(EPS)
        g1 = torch.where(ok, M1 / safe, g1)
        g2 = torch.where(ok, M2 / safe, g2)
        den = torch.where(ok, C, den)
        level = torch.where(ok, torch.full_like(level, int(k)), level)
        chosen = chosen | ok
    den = torch.where(chosen, den, C)
    return g1, g2, den, level


def _project(f1s, f2s, csum, K1, K2, dz1, dz2, min_count, check=True, tol=1e-9,
             estimator="kernel", hist_levels=4, hist_fixed=False):
    """Mean-force sums -> conservative bias ``B`` and its spectral gradient.

    ``estimator="kernel"`` is the accepted path, op for op.  ``"histogram"`` replaces ONLY the
    smoothed ratio by the adaptive-box histogram ratio; the trust test, the projection and the
    applied field are the same code.  The trailing ``level`` map is ``None`` for the kernel.
    """
    level = None
    if estimator == "kernel":
        g1, g2, den = d2.mean_force_fields(f1s, f2s, csum, K1, K2)
    elif estimator == "histogram":
        g1, g2, den, level = adaptive_box_mean_force(f1s, f2s, csum, hist_levels, min_count,
                                                     fixed=hist_fixed)
    else:
        raise ValueError(f"unknown abf_estimator {estimator!r}; expected 'kernel' or 'histogram'")
    trust = den >= min_count
    g1 = torch.where(trust, g1, torch.zeros_like(g1))
    g2 = torch.where(trust, g2, torch.zeros_like(g2))
    B, gB1, gB2 = ps.poisson_projection(g1, g2, dz1, dz2)
    resid = 0.0
    if check:
        s1, s2 = ps.spectral_gradient(B, dz1, dz2)
        resid = float(max((gB1 - s1).abs().max(), (gB2 - s2).abs().max()))
        if resid > tol:
            raise AssertionError(
                f"projection returned gB != grad(B) (max abs {resid:.3e} > {tol:.1e}); the "
                "online and frozen runs would apply different fields")
    return B, gB1, gB2, g1, g2, float(trust.to(B.dtype).mean()), resid, level


def sanitize_reference(F_ref, kT, cap_kT=30.0):
    """Make the reference FES usable as an oracle target.

    The accepted reference stores ``+inf`` in bins no umbrella window ever visited (they are
    excluded by the evaluation mask).  Feeding that straight in is fatal and *silent*:
    ``F - F.mean()`` becomes ``inf - inf = NaN`` over the whole grid, so the target is NaN, the
    Fisher-Rao score is NaN, no death or birth weight is ever positive, and ``fr_oracle``
    degenerates into ``abf`` while reporting zero events.  That would have been read as
    "mFR is EQUIVALENT to ABF" when in fact the mechanism was never switched on.

    Unvisited cells are therefore pinned to ``F_min + cap_kT * kT``, i.e. a region the oracle
    target treats as essentially unpopulated (``exp(-30) ~ 1e-13``), and the zero of the scale is
    set from the FINITE cells only.
    """
    F = torch.as_tensor(F_ref)
    finite = torch.isfinite(F)
    if not bool(finite.any()):
        raise ValueError("reference FES has no finite cells")
    fmin = F[finite].min()
    F = torch.where(finite, F, fmin + cap_kT * kT)
    return F - F.mean()


def _oracle_target(F_ref, B, beta, dz1, dz2):
    """``q ~ exp(-beta (F_ref - B))`` normalised on the torus.  ``F_ref`` must be finite."""
    log_q = -beta * (F_ref[None] - B)
    log_q = log_q - log_q.amax(dim=(-2, -1), keepdim=True)
    q = d2.normalize2(torch.exp(log_q), dz1, dz2)
    if not bool(torch.isfinite(q).all()):
        raise AssertionError("oracle target is non-finite; the reference FES was not sanitised")
    return q


def _support_target(csum, min_count, dz1, dz2):
    """Uniform on the VISITED support: ``q ~ 1[csum >= min_count]`` normalised on the torus
    (docs/ALANINE_LOWT.md).  Consults only the ABF count accumulator -- no reference, no bias, no
    EMA -- and equals the torus-uniform target exactly once every cell has been visited."""
    ind = (csum >= min_count).to(csum.dtype)
    ok = ind.sum(dim=(-2, -1), keepdim=True) > 0
    ind = torch.where(ok, ind, torch.ones_like(ind))        # nothing visited yet: fall back to uniform
    return d2.normalize2(ind, dz1, dz2)


def _uniform_target(R, n, dz1, dz2, device, dtype):
    """``q = 1/(2 pi)^2`` on the torus grid, ``(R, n, n)``.  Consults nothing: no reference,
    no bias, no estimator state -- the uniform-FR campaign's whole point is that this target
    is a constant of the algorithm (docs/UNIFORM_FR_CAMPAIGN.md)."""
    return d2.normalize2(torch.ones(R, n, n, device=device, dtype=dtype), dz1, dz2)


def _ancestor_stats_t(labels, N):
    """ESS / n_unique / max-fraction per seed, computed ON DEVICE (labels ``(R,N)``)."""
    R = labels.shape[0]
    oh = torch.zeros(R, N, device=labels.device, dtype=torch.float64)
    oh.scatter_add_(1, labels, torch.ones_like(labels, dtype=torch.float64))
    w = oh / oh.sum(1, keepdim=True).clamp_min(1.0)
    ess = 1.0 / (w * w).sum(1).clamp_min(EPS)
    return ess, (oh > 0).sum(1), w.amax(1)


def _dihedral_iupac_t(x, idx):
    """IUPAC signed dihedral of ``x (B,A,3)`` for one atom 4-tuple.  Used only for the optional
    omitted-coordinate recorder below, never in the estimator path."""
    p0, p1, p2, p3 = (x[:, i] for i in idx)
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / b1.norm(dim=-1, keepdim=True)
    v = b0 - (b0 * b1n).sum(-1, keepdim=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdim=True) * b1n
    return torch.atan2((torch.linalg.cross(b1n, v, dim=-1) * w).sum(-1), (v * w).sum(-1))


def run_sampler_ala(method, tff, cv, sim: AlaSimConfig, seeds, init_positions, basin_labels,
                    device, dtype=torch.float64, reference_F=None, dump_dir=None,
                    force_fn=None, rare_basin=2, extra_angle_atoms=None,
                    checkpoint_path=None, checkpoint_every=0, verbose=True, frozen_potential=None):
    """Run ``R = len(seeds)`` matched-seed replicas of ``method``.

    ``init_positions``  ``(R, N, A, 3)`` -- identical across arms for a given seed.
    ``basin_labels``    ``(n_grid, n_grid)`` long tensor from the reference watershed.
    ``force_fn``        optional compiled physical-force callable ``(B,A,3)->(B,A,3)``.
    ``rare_basin``      index of the basin whose in-basin genealogy is tracked separately.
                        Defaults to 2, which is C7ax for alanine's prominence ordering
                        (C7eq=0, C5=1, C7ax=2) -- but the ordering is by DEPTH and is therefore
                        system-specific, so any other system must pass its own index
                        (e.g. ``basins.index["<name>"]``). Hardcoding it silently reports the
                        wrong basin's ancestor statistics.
    ``extra_angle_atoms`` optional atom 4-tuple of a dihedral that is NOT in the CV, recorded at
                        every save as ``extra_angle`` ``(T, R, N)``.  This is how the OMITTED
                        coordinate is checked: a 2-D CV can look perfectly converged while the
                        coordinate it hides is not equilibrated, and nothing else in this
                        sampler would notice.  ``None`` (the default) reproduces the accepted
                        alanine behaviour exactly -- no extra evaluation, no extra output key.
    ``checkpoint_path`` / ``checkpoint_every``
                        write the diagnostics accumulated SO FAR to an ``.npz`` every this many
                        steps.  Purely additive: it reads state and writes a file, touching no
                        sampler variable, so the trajectory is bit-identical with it on or off.
                        It exists because a multi-hour run that dies near the end otherwise
                        yields nothing at all, while a partial record still shows whether
                        discovery and establishment had happened.  ``0`` (default) disables it.
    """
    if not (0 <= int(rare_basin) <= int(basin_labels.max())):
        raise ValueError(f"rare_basin={rare_basin} outside the basin labels present "
                         f"(0..{int(basin_labels.max())})")
    assert_no_reference_leakage(method, reference_F)
    require_odd_grid(sim.n_grid)
    is_fr = method in FR_METHODS
    if sim.kde_kernel not in ("historical", "images"):
        raise ValueError(f"kde_kernel must be 'historical' or 'images', not {sim.kde_kernel!r}")
    if method == "diffusion_uniform" and not (sim.laplacian_scale > 0.0):
        raise ValueError("diffusion_uniform needs laplacian_scale > 0")
    if sim.bias_mode not in ("adaptive", "frozen"):
        raise ValueError(f"unknown bias_mode {sim.bias_mode!r}")
    is_frozen = sim.bias_mode == "frozen"
    if is_frozen != (frozen_potential is not None):
        raise ValueError("frozen_potential must be given exactly when bias_mode == 'frozen'")
    if is_frozen and not sim.frozen_label:
        raise ValueError("bias_mode 'frozen' needs a frozen_label (it is part of the config hash)")
    if is_frozen and method != "abf":
        raise ValueError("bias_mode 'frozen' is for method 'abf' only (mean-force reference runs)")
    R, N = len(seeds), sim.n_replicas
    A = tff.n_atoms
    beta = 1.0 / (KB * sim.temperature)
    n = sim.n_grid
    g1c, g2c, dz1, dz2 = d2.torus_grid(n, n, device=device, dtype=dtype)
    K1, K2 = d2.kernels(g1c, g2c, sim.abf_bandwidth, sim.abf_bandwidth)
    if sim.kde_kernel == "historical":
        Kk1, Kk2 = d2.kernels(g1c, g2c, sim.kde_bandwidth, sim.kde_bandwidth)
    else:
        Kk1 = per.kernel_matrix(g1c, sim.kde_bandwidth, sim.kde_kernel)
        Kk2 = per.kernel_matrix(g2c, sim.kde_bandwidth, sim.kde_kernel)
    frozen_curl = float("nan")
    if is_frozen:
        Bf = torch.as_tensor(np.asarray(frozen_potential, dtype=np.float64), device=device, dtype=dtype)
        if tuple(Bf.shape) != (n, n) or not bool(torch.isfinite(Bf).all()):
            raise ValueError(f"frozen_potential must be a finite ({n}, {n}) array")
        s1, s2 = ps.spectral_gradient(Bf[None], dz1, dz2)
        frozen_curl = float(ps.curl_norm(s1, s2, dz1, dz2).max())
        if not frozen_curl < 1e-8:
            raise AssertionError(f"frozen field is not conservative (curl norm {frozen_curl:.3e})")
        fz1 = s1.expand(R, n, n).contiguous()
        fz2 = s2.expand(R, n, n).contiguous()

    # --- RNG: method-independent dynamics, per-seed FR ---
    gen_dyn = torch.Generator(device=device).manual_seed(int(sim.rng_seed))
    gens_fr = [torch.Generator(device=device).manual_seed(int(sim.rng_seed) + 987654321 + 1000 * r)
               for r in range(R)]

    F_ref_t = None
    if method == "fr_oracle":
        F_ref_t = sanitize_reference(
            torch.as_tensor(reference_F, device=device, dtype=dtype), KB * sim.temperature)

    q = torch.as_tensor(init_positions, device=device, dtype=dtype).reshape(R, N, A, 3).contiguous()
    m = tff.masses.reshape(-1, 1)
    kT = KB * sim.temperature
    sigma_v = math.sqrt(kT) / m.sqrt()
    c1 = math.exp(-sim.gamma * sim.dt)
    c2 = math.sqrt(1.0 - c1 * c1)
    v = torch.randn(q.shape, generator=gen_dyn, device=device, dtype=dtype) * sigma_v
    phys = force_fn or (lambda x: tff.forces(x))

    # --- accumulators ---
    f1s = torch.zeros(R, n, n, device=device, dtype=dtype)
    f2s = torch.zeros(R, n, n, device=device, dtype=dtype)
    csum = torch.zeros(R, n, n, device=device, dtype=dtype)
    B = torch.zeros(R, n, n, device=device, dtype=dtype)
    gB1 = torch.zeros(R, n, n, device=device, dtype=dtype)
    gB2 = torch.zeros(R, n, n, device=device, dtype=dtype)
    anc = torch.arange(N, device=device).expand(R, N).contiguous()      # permanent
    anc_age = anc.clone()                                              # age-aware (6 ps window)

    # device-side diagnostics (no host sync in the loop)
    n_nonfinite = torch.zeros(R, device=device, dtype=torch.long)
    n_clip = torch.zeros((), device=device, dtype=torch.long)
    n_force_eval = torch.zeros((), device=device, dtype=torch.long)
    n_events = torch.zeros(R, device=device, dtype=torch.long)
    Tsum = torch.zeros((), device=device, dtype=dtype)
    n_T = 0
    first_hit = torch.full((R, int(basin_labels.max().item()) + 1), -1,
                           device=device, dtype=torch.long)
    n_basins = first_hit.shape[1]
    prev_basin = None
    trans = torch.zeros(R, n_basins, n_basins, device=device, dtype=torch.long)

    # ``*_rare`` are the in-basin genealogy diagnostics for basin ``rare_basin``.  They were
    # once named ``*_c7ax``, which was true only for alanine's depth ordering and would have
    # silently mislabelled every other system's tracked basin; the artifact now records
    # ``rare_basin`` explicitly so the name cannot drift from the index.
    diag = {k: [] for k in ("steps", "times", "pmf", "basin_frac", "ess_perm", "ess_age",
                            "n_unique", "wmax", "wmax_rare", "events_cum", "trust_frac",
                            "clip_frac", "temperature", "proj_resid", "curl_pre",
                            "score_std", "score_absmax", "ess_age_rare", "wmax_age",
                            # uniform-FR campaign instrumentation: the walker marginal on the
                            # (phi, psi) bin grid and its KL to the uniform torus density.
                            # Pure reads of state already computed each step -- no RNG.
                            "marg_hist", "kl_uniform",
                            # histogram-estimator diagnostics (NaN for the kernel arm): mean
                            # pooling level over trusted cells, fraction of untrusted cells
                            "hist_level_mean", "hist_untrusted_frac",
                            # KL of the walker histogram to the visited-support uniform target
                            # (fr_support's target; recorded for every arm)
                            "kl_support")}
    if sim.store_accumulators:
        for k in ("acc_csum", "acc_f1s", "acc_f2s"):
            diag[k] = []
    if extra_angle_atoms is not None:
        # The per-walker basin label is saved alongside, so the omitted coordinate can be
        # checked CONDITIONALLY on the state.  Globally it is nearly useless: two states can
        # each have the wrong psi distribution in opposite directions and still sum to the
        # right one.  ``cur`` is already computed every step, so this costs a cast.
        diag["extra_angle"] = []
        diag["walker_basin"] = []
    trust_frac = 0.0
    proj_resid = 0.0
    hist_untrusted = torch.full((R,), float("nan"), device=device, dtype=dtype)
    hist_level_mean = torch.full((R,), float("nan"), device=device, dtype=dtype)
    curl_pre = torch.zeros(R, device=device, dtype=dtype)
    score_std = torch.zeros(R, device=device, dtype=dtype)
    score_absmax = torch.zeros(R, device=device, dtype=dtype)
    # paper campaign diagnostics (pure reads): near-clip fraction summed over scored opportunities, cap hits
    sel_nearclip = torch.zeros(R, device=device, dtype=dtype)
    sel_caphit = torch.zeros(R, device=device, dtype=torch.long)
    n_sel_scored = 0
    n_sel_opps = 0
    max_ev_cap = int(sim.max_event_fraction * N)
    snap_every = int(sim.store_snapshots or 0)
    if snap_every > 0:
        r0 = int(sim.snapshot_seed_index)
        if not (0 <= r0 < R):
            raise ValueError(f"snapshot_seed_index {r0} outside 0..{R - 1}")
        sn = {k: [] for k in ("step", "phi", "psi", "wid", "pmf", "basin")}
        sn_die, sn_birth = [], []
        wid = torch.arange(N, device=device, dtype=torch.long)
        next_id = N
    t0 = time.perf_counter()

    # BAOAB needs the force at the CURRENT position on entry, and the loop is arranged so that
    # exactly ONE physical-force evaluation and ONE CV-geometry evaluation happen per step: the
    # pair computed after the position update is carried into the next iteration's estimator.
    qf = q.reshape(R * N, A, 3)
    f_phys = phys(qf).reshape(R, N, A, 3)
    floc, phi, gfull, geo = cv.local_mean_force(qf, f_phys.reshape(R * N, A, 3), beta)
    n_force_eval += R * N

    def _abort(step, why):
        path = None
        if dump_dir is not None:
            os.makedirs(dump_dir, exist_ok=True)
            bad = int(torch.argmax(n_nonfinite).item())
            path = os.path.join(dump_dir, f"FAILED_{method}_seed{bad}_step{step}.npz")
            np.savez_compressed(
                path, step=step, method=method, seed_index=bad, reason=why,
                q=q[bad].detach().cpu().numpy(), v=v[bad].detach().cpu().numpy(),
                f=f_phys[bad].detach().cpu().numpy(), B=B[bad].detach().cpu().numpy(),
                f1s=f1s[bad].detach().cpu().numpy(), csum=csum[bad].detach().cpu().numpy(),
                n_nonfinite=n_nonfinite.detach().cpu().numpy())
        raise SeedFailure(f"{why} in method={method} at step {step}; dump -> {path}",
                          int(torch.argmax(n_nonfinite).item()), step, path)

    # A union-block CV (``FastBackboneCV2D``) returns its per-CV gradient in the COMPACT
    # ``(B, 2, n_union, 3)`` layout instead of the full ``(B, 2, A, 3)`` one, and supplies
    # ``scatter_bias`` to push a CV-space bias back out to full Cartesian coordinates.  The two
    # layouts are not interchangeable, so dispatch on the method rather than on the shape; the
    # dense path below is untouched when it is absent.  The two agree bitwise -- see
    # ``test_union_block_mean_force_matches_dense``.
    scatter = getattr(cv, "scatter_bias", None)

    def _bias_at(phi_t, gfull_t, ramp):
        """Magnitude-clipped gradient of the saved potential, pushed to Cartesian."""
        a1 = torch.nan_to_num(phi_t[:, 0].reshape(R, N), 0.0, 0.0, 0.0)
        a2 = torch.nan_to_num(phi_t[:, 1].reshape(R, N), 0.0, 0.0, 0.0)
        G1, G2 = (fz1, fz2) if is_frozen else (gB1, gB2)
        c_1 = d2.bilinear_interp2(ramp * G1, g1c, g2c, dz1, dz2, a1, a2)
        c_2 = d2.bilinear_interp2(ramp * G2, g1c, g2c, dz1, dz2, a1, a2)
        nclip = ((c_1 * c_1 + c_2 * c_2) > sim.abf_force_clip ** 2).sum()
        c_1, c_2 = clip_magnitude(c_1, c_2, sim.abf_force_clip)
        if scatter is not None:
            cart = scatter(gfull_t, c_1.reshape(R * N), c_2.reshape(R * N), A).reshape(
                R, N, A, 3)
        else:
            cart = (c_1.reshape(R * N)[:, None, None] * gfull_t[:, 0]
                    + c_2.reshape(R * N)[:, None, None] * gfull_t[:, 1]).reshape(R, N, A, 3)
        return cart, a1, a2, nclip

    for step in range(sim.n_steps + 1):
        # ---- non-finite containment: mask BEFORE anything reaches the accumulator ----
        okm = (torch.isfinite(floc).all(-1) & torch.isfinite(phi).all(-1)
               & torch.isfinite(geo["lam_min"]) & (geo["lam_min"] > 0)).reshape(R, N)
        okm = okm & torch.isfinite(f_phys.reshape(R, N, -1)).all(-1)
        n_nonfinite += (~okm).sum(1)
        okd = okm.to(dtype)
        f1 = torch.nan_to_num(floc[:, 0].reshape(R, N), 0.0, 0.0, 0.0) * okd
        f2 = torch.nan_to_num(floc[:, 1].reshape(R, N), 0.0, 0.0, 0.0) * okd

        ramp = 1.0 if is_frozen else min(1.0, step / max(sim.abf_warmup_steps, 1))
        bias_cart, p1s, p2s, nc = _bias_at(phi, gfull, ramp)
        n_clip += nc

        if step % sim.estimator_stride == 0 and step >= sim.estimator_burn_in_steps:
            f1s += d2.scatter_sum(p1s, p2s, f1, n, n, dz1, dz2)
            f2s += d2.scatter_sum(p1s, p2s, f2, n, n, dz1, dz2)
            csum += d2.scatter_sum(p1s, p2s, okd, n, n, dz1, dz2)   # bad samples add no count

        if step % sim.project_every == 0:
            B, gB1, gB2, g1f, g2f, trust_frac, proj_resid, level_map = _project(
                f1s, f2s, csum, K1, K2, dz1, dz2, sim.abf_min_count,
                estimator=sim.abf_estimator, hist_levels=sim.abf_hist_levels,
                hist_fixed=sim.abf_hist_fixed)
            curl_pre = ps.curl_norm(g1f, g2f, dz1, dz2)
            if level_map is not None:          # adaptive-bin diagnostics (device-side)
                tr = level_map >= 0
                hist_untrusted = 1.0 - tr.to(dtype).mean(dim=(-2, -1))
                hist_level_mean = ((level_map.to(dtype) * tr.to(dtype)).sum(dim=(-2, -1))
                                   / tr.to(dtype).sum(dim=(-2, -1)).clamp_min(1.0))
            bias_cart, p1s, p2s, _ = _bias_at(phi, gfull, ramp)     # refresh with the new field

        # ---- basin bookkeeping (device-side) ----
        dzc = TWO_PI / n
        bi = torch.floor((p1s + math.pi) / dzc).long().clamp(0, n - 1)
        bj = torch.floor((p2s + math.pi) / dzc).long().clamp(0, n - 1)
        cur = basin_labels[bi, bj]
        for k in range(n_basins):
            seen = (cur == k).any(1)
            fh = first_hit[:, k]
            first_hit[:, k] = torch.where((fh < 0) & seen, torch.full_like(fh, step), fh)
        if prev_basin is not None:
            ch = (cur != prev_basin) & (cur >= 0) & (prev_basin >= 0)
            lin = (torch.arange(R, device=device)[:, None].expand(R, N) * n_basins * n_basins
                   + prev_basin.clamp_min(0) * n_basins + cur.clamp_min(0))
            trans.view(-1).scatter_add_(0, lin.reshape(-1), ch.reshape(-1).long())
        prev_basin = cur

        if snap_every > 0 and (step % snap_every == 0 or step == sim.n_steps):
            sn["step"].append(step)
            sn["phi"].append(p1s[r0].detach().clone()); sn["psi"].append(p2s[r0].detach().clone())
            sn["wid"].append(wid.clone()); sn["pmf"].append(B[r0].detach().clone())
            sn["basin"].append(cur[r0].clone())

        # ---- save ----
        if step % sim.save_every == 0 or step == sim.n_steps:
            if int(n_nonfinite.sum().item()) > 0:
                _abort(step, "non-finite local mean force / CV / physical force")
            ess_p, nuq, wmx = _ancestor_stats_t(anc, N)
            ess_a, _, wmx_a = _ancestor_stats_t(anc_age, N)   # wmx_a: windowed max family share
            in_rare = (cur == int(rare_basin))
            frac = torch.stack([(cur == k).to(dtype).mean(1) for k in range(n_basins)], -1)
            wmax_rare = torch.zeros(R, device=device, dtype=torch.float64)
            ess_a_rare = torch.zeros(R, device=device, dtype=torch.float64)
            for r in range(R):
                sel = anc_age[r][in_rare[r]]
                if sel.numel() > 0:
                    cnt = torch.bincount(sel, minlength=N).to(torch.float64)
                    w = cnt / cnt.sum()
                    wmax_rare[r] = w.max()
                    ess_a_rare[r] = 1.0 / (w * w).sum().clamp_min(EPS)
            Tnow = float(Tsum / max(n_T, 1)) if n_T else float("nan")
            diag["steps"].append(step); diag["times"].append(step * sim.dt)
            diag["pmf"].append(B.detach().cpu().numpy())
            diag["basin_frac"].append(frac.detach().cpu().numpy())
            diag["ess_perm"].append((ess_p / N).cpu().numpy())
            diag["ess_age"].append((ess_a / N).cpu().numpy())
            diag["ess_age_rare"].append((ess_a_rare / N).cpu().numpy())
            diag["wmax_age"].append(wmx_a.cpu().numpy())
            diag["n_unique"].append(nuq.cpu().numpy())
            diag["wmax"].append(wmx.cpu().numpy())
            diag["wmax_rare"].append(wmax_rare.cpu().numpy())
            diag["events_cum"].append(n_events.cpu().numpy().copy())
            diag["trust_frac"].append(trust_frac)
            diag["clip_frac"].append(float(n_clip.item()) / max(float(n_force_eval.item()), 1.0))
            diag["temperature"].append(Tnow)
            diag["proj_resid"].append(proj_resid)
            diag["curl_pre"].append(curl_pre.detach().cpu().numpy())
            diag["score_std"].append(score_std.detach().cpu().numpy())
            diag["score_absmax"].append(score_absmax.detach().cpu().numpy())
            hist = torch.zeros(R, n * n, device=device, dtype=torch.float64)
            hist.scatter_add_(1, (bi * n + bj).reshape(R, N),
                              torch.ones(R, N, device=device, dtype=torch.float64))
            p_bin = hist / hist.sum(1, keepdim=True).clamp_min(1.0)
            kl_u = (p_bin * (torch.log(p_bin.clamp_min(EPS))
                             + math.log(float(n * n)))).sum(1)
            diag["marg_hist"].append(p_bin.reshape(R, n, n).to(torch.float32).cpu().numpy())
            diag["kl_uniform"].append(kl_u.cpu().numpy())
            q_sup = (_support_target(csum, sim.fr_support_min_count, dz1, dz2) * dz1 * dz2).reshape(R, n * n)
            kl_s = (p_bin * (torch.log(p_bin.clamp_min(EPS)) - torch.log(q_sup.clamp_min(EPS)))).sum(1)
            diag["kl_support"].append(kl_s.cpu().numpy())
            diag["hist_level_mean"].append(hist_level_mean.detach().cpu().numpy())
            diag["hist_untrusted_frac"].append(hist_untrusted.detach().cpu().numpy())
            if sim.store_accumulators:
                diag["acc_csum"].append(csum.detach().to(torch.float32).cpu().numpy())
                diag["acc_f1s"].append(f1s.detach().to(torch.float32).cpu().numpy())
                diag["acc_f2s"].append(f2s.detach().to(torch.float32).cpu().numpy())
            if extra_angle_atoms is not None:
                diag["extra_angle"].append(
                    _dihedral_iupac_t(q.reshape(R * N, A, 3), extra_angle_atoms)
                    .reshape(R, N).to(torch.float32).cpu().numpy())
                diag["walker_basin"].append(cur.to(torch.int16).cpu().numpy())
            Tsum = torch.zeros((), device=device, dtype=dtype); n_T = 0

        if (checkpoint_every and checkpoint_path and step > 0
                and step % checkpoint_every == 0 and step < sim.n_steps):
            tmp = checkpoint_path + ".tmp.npz"
            np.savez_compressed(
                tmp, step=step, method=method, seeds=np.asarray(seeds),
                n_replicas=N, rare_basin=int(rare_basin),
                first_hit=first_hit.cpu().numpy(), trans_matrix=trans.cpu().numpy(),
                total_events=n_events.cpu().numpy(),
                clip_fraction=float(n_clip.item()) / max(float(n_force_eval.item()), 1.0),
                **{k: np.asarray(v) for k, v in diag.items()})
            os.replace(tmp, checkpoint_path)
            if verbose:
                print(f"    checkpoint @ step {step} ({step * sim.dt:.0f} ps) -> "
                      f"{checkpoint_path}", flush=True)

        if step == sim.n_steps:
            break

        # ---- BAOAB: one physical-force and one CV-geometry evaluation per step ----
        v = v + (0.5 * sim.dt) * (f_phys + bias_cart) / m
        q = q + (0.5 * sim.dt) * v
        v = c1 * v + c2 * torch.randn(v.shape, generator=gen_dyn, device=device,
                                      dtype=dtype) * sigma_v
        q = q + (0.5 * sim.dt) * v
        qf = q.reshape(R * N, A, 3)
        f_phys = phys(qf).reshape(R, N, A, 3)
        n_force_eval += R * N
        floc, phi, gfull, geo = cv.local_mean_force(qf, f_phys.reshape(R * N, A, 3), beta)
        bias_new, _, _, nc2 = _bias_at(phi, gfull, ramp)
        n_clip += nc2
        v = v + (0.5 * sim.dt) * (f_phys + bias_new) / m
        Tsum = Tsum + (m * v * v).sum() / (3.0 * R * N * A * KB); n_T += 1

        # ---- age-aware genealogy window ----
        if sim.lineage_reset_steps > 0 and (step + 1) % sim.lineage_reset_steps == 0:
            anc_age = torch.arange(N, device=device).expand(R, N).contiguous()

        # ---- Fisher--Rao birth--death (the ONLY difference between the arms) ----
        if is_fr:
            nxt = step + 1
            if (nxt >= sim.fr_start_steps and (nxt - sim.fr_start_steps) % sim.fr_every == 0
                    and (sim.fr_stop_steps <= 0 or nxt < sim.fr_stop_steps)):
                z1 = torch.nan_to_num(phi[:, 0].reshape(R, N), 0.0, 0.0, 0.0)
                z2 = torch.nan_to_num(phi[:, 1].reshape(R, N), 0.0, 0.0, 0.0)
                rec = [] if snap_every > 0 else None
                if method == "smc_uniform":
                    # SMC-WFR: exact Fisher--Rao step towards the uniform marginal on the cell histogram,
                    # w_k = H_cell(k)^(alpha - 1), then grouped systematic resampling (no KDE, clip or cap)
                    nb = int(sim.smc_bins)
                    cell = smc_cell_index(z1, nb) * nb + smc_cell_index(z2, nb)
                    q, v, f_phys, anc, anc_age, ne, lw = _smc_wfr_ala(
                        q, v, f_phys, cell, nb * nb, anc, anc_age, gens_fr, sim, sigma_v, record=rec)
                    score_std = lw.std(1)              # log(N w_k): the SMC analogue of the birth-death score
                    score_absmax = lw.abs().amax(1)
                else:
                    p_hat = d2.kde2(z1, z2, Kk1, Kk2, n, n, dz1, dz2)
                    if method == "fr_oracle":
                        q_tgt = _oracle_target(F_ref_t, B, beta, dz1, dz2)
                    elif method == "fr_support":
                        q_tgt = _support_target(csum, sim.fr_support_min_count, dz1, dz2)
                    else:
                        q_tgt = _uniform_target(R, n, dz1, dz2, device, dtype)
                    if method == "linear_uniform":
                        score = _linear_score_2d(z1, z2, p_hat, q_tgt, g1c, g2c, dz1, dz2, sim.score_clip)
                    elif method == "diffusion_uniform":
                        score = _diffusion_score_2d(z1, z2, p_hat, g1c, g2c, dz1, dz2, sim.laplacian_scale,
                                                    sim.score_clip)
                    else:
                        score, _ = d2.fr_score_2d(z1, z2, p_hat, q_tgt, g1c, g2c, dz1, dz2, sim.score_clip)
                    score_std = score.std(1)
                    score_absmax = score.abs().amax(1)
                    sel_nearclip += (score.abs() >= 0.99 * sim.score_clip).to(dtype).mean(1)
                    n_sel_scored += 1
                    q, v, f_phys, anc, anc_age, ne = _birth_death_ala(
                        q, v, f_phys, score, anc, anc_age, gens_fr, sim, sigma_v, record=rec)
                    sel_caphit += (ne.to(sel_caphit.device) >= max(max_ev_cap, 1)).to(torch.long)
                n_sel_opps += 1
                n_events += ne.to(n_events.device)
                if rec:
                    for (rr, di, src) in rec:
                        if rr != r0:
                            continue
                        slot = torch.full((di.numel(),), float(len(sn["step"])), device=device, dtype=dtype)
                        sn_die.append(torch.stack([slot, z1[r0, di], z2[r0, di]], dim=1))
                        sn_birth.append(torch.stack([slot, z1[r0, src], z2[r0, src]], dim=1))
                        wid = wid.clone()
                        wid[di] = next_id + torch.arange(di.numel(), device=device, dtype=torch.long)
                        next_id += int(di.numel())
                if int(ne.sum()) > 0:      # state changed: refresh the cached geometry
                    qf = q.reshape(R * N, A, 3)
                    floc, phi, gfull, geo = cv.local_mean_force(
                        qf, f_phys.reshape(R * N, A, 3), beta)

    if int(n_nonfinite.sum().item()) > 0:
        _abort(sim.n_steps, "non-finite detected")
    wall = time.perf_counter() - t0
    out = dict(method=method, seeds=np.asarray(seeds), n_replicas=N, n_steps=sim.n_steps,
               grid=g1c.cpu().numpy(), dz=float(dz1), n_grid=n,
               rare_basin=int(rare_basin),
               final_pmf=B.detach().cpu().numpy(),
               final_f1s=f1s.detach().cpu().numpy(), final_f2s=f2s.detach().cpu().numpy(),
               final_csum=csum.detach().cpu().numpy(),
               first_hit=first_hit.cpu().numpy(), trans_matrix=trans.cpu().numpy(),
               total_events=n_events.cpu().numpy(),
               sel_n_opps=int(n_sel_opps), sel_n_scored=int(n_sel_scored),
               sel_nearclip_frac=(sel_nearclip / max(n_sel_scored, 1)).cpu().numpy(),
               sel_caphit_frac=(sel_caphit.to(torch.float64) / max(n_sel_opps, 1)).cpu().numpy(),
               kde_kernel=sim.kde_kernel, bias_mode=sim.bias_mode, frozen_curl_norm=frozen_curl,
               clip_fraction=float(n_clip.item()) / max(float(n_force_eval.item()), 1.0),
               force_evaluations=int(n_force_eval.item()),
               aggregate_simulated_ps=float(sim.n_steps * sim.dt * R * N),
               wall_seconds=wall, ms_per_step=wall / max(sim.n_steps, 1) * 1e3,
               peak_cuda_gib=(torch.cuda.max_memory_allocated() / 2 ** 30
                              if device != "cpu" else 0.0),
               n_nonfinite=n_nonfinite.cpu().numpy(), config_hash=sim.config_hash())
    for k in diag:
        out[k] = np.asarray(diag[k])
    if snap_every > 0:
        out["snap_every"] = snap_every
        out["snap_seed"] = int(seeds[r0])
        out["snap_steps"] = np.asarray(sn["step"], dtype=np.int64)
        out["snap_times"] = out["snap_steps"] * float(sim.dt)
        out["snap_phi"] = torch.stack(sn["phi"]).to(torch.float32).cpu().numpy()
        out["snap_psi"] = torch.stack(sn["psi"]).to(torch.float32).cpu().numpy()
        out["snap_wid"] = torch.stack(sn["wid"]).to(torch.int32).cpu().numpy()
        out["snap_pmf"] = torch.stack(sn["pmf"]).to(torch.float32).cpu().numpy()
        out["snap_basin"] = torch.stack(sn["basin"]).to(torch.int8).cpu().numpy()
        out["snap_ev_die"] = (torch.cat(sn_die).cpu().numpy() if sn_die else np.zeros((0, 3))).astype(np.float32)
        out["snap_ev_birth"] = (torch.cat(sn_birth).cpu().numpy() if sn_birth else np.zeros((0, 3))).astype(np.float32)
    if verbose:
        print(f"  {method:10s} R={R} N={N}: {wall:.1f}s  {out['ms_per_step']:.2f} ms/step  "
              f"events={int(n_events.sum())}  clip={out['clip_fraction']:.2e}  "
              f"peak={out['peak_cuda_gib']:.2f} GiB", flush=True)
    return out


def _linear_score_2d(phi1, phi2, p_grid, q_grid, g1, g2, dz1, dz2, clip):
    """ABF-Linear on the torus (paper campaign 2026-12-13): d2.fr_score_2d with log(p/q) - KL replaced by
    (p/q - 1) - chi^2(p || q); the same bilinear interpolation, centring and 3 x (clip, recentre)."""
    from alkanes.core import _recentered_clipped_score
    p_at = d2.bilinear_interp2(p_grid, g1, g2, dz1, dz2, phi1, phi2)
    q_at = d2.bilinear_interp2(q_grid, g1, g2, dz1, dz2, phi1, phi2)
    chi2 = (p_grid * (p_grid / q_grid.clamp_min(EPS) - 1.0)).sum(dim=(-2, -1)) * dz1 * dz2
    raw = p_at / q_at.clamp_min(EPS) - 1.0 - chi2[:, None]
    return _recentered_clipped_score(raw, clip)


def torus_laplacian(p, dz1, dz2):
    """Five-point periodic Laplacian p_11 + p_22 of fields (..., n1, n2)."""
    return ((torch.roll(p, 1, -2) - 2.0 * p + torch.roll(p, -1, -2)) / (dz1 * dz1)
            + (torch.roll(p, 1, -1) - 2.0 * p + torch.roll(p, -1, -1)) / (dz2 * dz2))


def _diffusion_score_2d(phi1, phi2, p_grid, g1, g2, dz1, dz2, scale, clip):
    """ABF-Diffusion (LRS Laplacian) on the torus (paper campaign 2026-12-13): raw = -a Lap p / p (positive ->
    death) with the five-point periodic Laplacian of the KDE, bilinearly interpolated, then the FR pipeline."""
    from alkanes.core import _recentered_clipped_score
    p_at = d2.bilinear_interp2(p_grid, g1, g2, dz1, dz2, phi1, phi2)
    lap_at = d2.bilinear_interp2(torus_laplacian(p_grid, dz1, dz2), g1, g2, dz1, dz2, phi1, phi2)
    raw = -float(scale) * lap_at / p_at.clamp_min(EPS)
    return _recentered_clipped_score(raw, clip)


def _birth_death_ala(q, v, f, score, anc, anc_age, gens, sim, sigma_v, record=None):
    """Fixed-population full-state kill-and-clone; fixed RNG consumption per seed.
    ``record`` (optional list) receives ``(r, death_idx, birth_src)`` per seed with events;
    it changes no arithmetic and no RNG draw."""
    R, N = score.shape
    dt_eff = sim.dt * sim.fr_every
    max_ev = int(sim.max_event_fraction * N)
    qn, vn, fn = q.clone(), v.clone(), f.clone()
    an, ag = anc.clone(), anc_age.clone()
    ne = torch.zeros(R, dtype=torch.long, device=q.device)
    if max_ev < 1 or sim.fr_rate <= 0.0:
        return qn, vn, fn, an, ag, ne
    death_w = torch.clamp(score, min=0.0)
    birth_w = torch.clamp(-score, min=0.0)
    p_die = torch.where(death_w > 0, 1.0 - torch.exp(-sim.fr_rate * death_w * dt_eff),
                        torch.zeros_like(death_w))
    A = q.shape[-2]
    for r in range(R):
        g = gens[r]
        # FIXED consumption per opportunity, independent of the number of events
        u_fire = torch.rand(N, generator=g, device=q.device, dtype=q.dtype)
        u_pick = torch.rand(N, generator=g, device=q.device, dtype=q.dtype)
        vfresh = torch.randn((N, A, 3), generator=g, device=q.device, dtype=q.dtype) * sigma_v
        if float(birth_w[r].sum()) <= 0.0 or float(death_w[r].sum()) <= 0.0:
            continue
        fire = u_fire < p_die[r]
        di = torch.nonzero(fire, as_tuple=False).flatten()
        if di.numel() == 0:
            continue
        if di.numel() > max_ev:
            di = di[torch.argsort(score[r, di], descending=True)[:max_ev]]
        k = int(di.numel())
        cdf = torch.cumsum(birth_w[r], 0)
        cdf = cdf / cdf[-1].clamp_min(1e-30)
        src = torch.searchsorted(cdf, u_pick[:k].clamp(0, 1 - 1e-12)).clamp_(0, N - 1)
        if record is not None:
            record.append((r, di.clone(), src.clone()))
        qn[r, di] = q[r, src]
        fn[r, di] = f[r, src]                 # cached PHYSICAL force follows the position
        an[r, di] = anc[r, src]
        ag[r, di] = anc_age[r, src]
        vn[r, di] = vfresh[:k]                # fresh Maxwell momenta for the child
        ne[r] = k
    return qn, vn, fn, an, ag, ne


# ----------------------------------------------------------------------------- SMC-WFR selection
def smc_cell_index(z, n_bins):
    """Equal cells on the circle: angle ``z`` in [-pi, pi) -> index 0..n_bins-1."""
    return torch.floor((z + math.pi) / (TWO_PI / n_bins)).long().clamp_(0, n_bins - 1)


def smc_wfr_offspring(cell, n_cells, alpha, u0, keys):
    """Offspring counts of one SMC-WFR selection step for one population.

    ``cell`` (N,) long: selection cell of every walker; ``H_j`` = its occupation.  The exact solution over one
    interval of the Fisher--Rao flow ``dp/dt = -rate p (log(p/u) - KL(p|u))`` towards the uniform law ``u`` on
    the occupied cells is ``p_j -> p_j^alpha / sum_i p_i^alpha`` with ``alpha = exp(-rate * interval)``, i.e.
    walker weights ``w_k ~ H_cell(k)^(alpha - 1)``.  Resampling is systematic on walkers ordered by cell (random
    order inside a cell, ``keys`` (N,) uniform): one uniform number ``u0`` places N equally spaced points on the
    cumulative weights, so every walker gets floor(N w_k) or ceil(N w_k) copies and every cell stays within one
    walker of its expected population.  Returns ``(counts (N,) long, log(N w) (N,))``.
    """
    N = cell.numel()
    H = torch.bincount(cell, minlength=n_cells).to(keys.dtype)
    w = H[cell] ** (alpha - 1.0)
    w = w / w.sum()
    order = torch.argsort(cell.to(keys.dtype) + keys)
    c = torch.cumsum(w[order], 0)
    c = c * (N / c[-1])
    m = (torch.floor(c - u0).long() + 1).clamp_(0, N)     # number of points u0 + k (k = 0..N-1) at or below c_i
    m[-1] = N
    cnt = torch.zeros(N, dtype=torch.long, device=cell.device)
    cnt[order] = torch.diff(m, prepend=m.new_zeros(1))
    return cnt, torch.log(N * w)


def _smc_wfr_ala(q, v, f, cell, n_cells, anc, anc_age, gens, sim, sigma_v, record=None):
    """SMC-WFR selection of the full state (the counterpart of ``_birth_death_ala``; same clone convention:
    the child takes the parent's position, cached physical force and genealogy, and fresh Maxwell momenta).
    A walker with at least one copy keeps its slot and its momenta; extra copies overwrite the slots of the
    walkers with no copy.  Fixed RNG consumption per opportunity and seed (1 + N uniforms, N x A x 3 normals).
    Returns ``(q, v, f, anc, anc_age, n_replaced (R,), log(N w) (R, N))``."""
    R, N = cell.shape
    alpha = math.exp(-sim.fr_rate * sim.dt * sim.fr_every)
    qn, vn, fn = q.clone(), v.clone(), f.clone()
    an, ag = anc.clone(), anc_age.clone()
    ne = torch.zeros(R, dtype=torch.long, device=q.device)
    lw = torch.zeros(R, N, device=q.device, dtype=q.dtype)
    A = q.shape[-2]
    idx = torch.arange(N, device=q.device)
    for r in range(R):
        g = gens[r]
        u0 = torch.rand(1, generator=g, device=q.device, dtype=q.dtype)
        keys = torch.rand(N, generator=g, device=q.device, dtype=q.dtype)
        vfresh = torch.randn((N, A, 3), generator=g, device=q.device, dtype=q.dtype) * sigma_v
        if sim.fr_rate <= 0.0:
            continue
        cnt, lw[r] = smc_wfr_offspring(cell[r], n_cells, alpha, u0, keys)
        di = torch.nonzero(cnt == 0, as_tuple=False).flatten()
        k = int(di.numel())
        if k == 0:
            continue
        src = torch.repeat_interleave(idx, (cnt - 1).clamp_min(0))
        if record is not None:
            record.append((r, di.clone(), src.clone()))
        qn[r, di] = q[r, src]
        fn[r, di] = f[r, src]
        an[r, di] = anc[r, src]
        ag[r, di] = anc_age[r, src]
        vn[r, di] = vfresh[:k]
        ne[r] = k
    return qn, vn, fn, an, ag, ne, lw
