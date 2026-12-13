"""1-D ABF (+ uniform-target Fisher--Rao) sampler for Ace-Ala-Nme with an INCOMPLETE CV.

The reaction coordinate is ONE backbone dihedral, ``phi`` or ``psi``; the other one is the
hidden coordinate and is recorded at every save (joint walker histogram on the 97 x 97 grid,
basin labels from the accepted 2-D watershed) so the conditional distribution of the omitted
angle can be checked against the reference (docs/ALANINE_1D_CV.md).

Everything that is not the CV dimension is the accepted 2-D engine's code or convention:
force field, BAOAB, dt, gamma, temperature, dtype, IUPAC angles, the initial ensemble, the
fixed-consumption RNG streams, the full-state kill-and-clone step (imported from
``core2d_ala``), the age-aware genealogy window, the non-finite containment.

Estimator (1-D, periodic, cell-centred 97-bin grid, ``alkanes.periodic``):
  * ``histogram``  adaptive-box P0: per bin the smallest periodic box of ``2k+1`` bins
                   (k <= abf_hist_levels) whose count reaches ``abf_min_count`` gives
                   ``M_k / C_k``; no such box -> zero force.  The walker feels its OWN bin's
                   value (textbook piecewise-constant bias); the reported PMF is the exact
                   integral of that piecewise-constant force (trapezoid between bin centres
                   is exact for it) with the circular mean of F' removed (periodicity).
  * ``kernel``     the alkanes/alanine wrapped-Gaussian ratio at ``abf_bandwidth``, trust on
                   the smoothed count, linearly interpolated (the alkanes convention).
The mean force itself is den Otter's 1-D instantaneous force for a single dihedral
(``alkanes.cv.DihedralCV``): NOT the phi-component of the 2-D vector mean force, because the
two dihedrals share three atoms and their gradients are not orthogonal.

v2 options (2026-12, docs/ALANINE_1D_V2.md).  Every default reproduces the v1 engine bit for bit
and is left out of ``config_hash`` at its default, so v1 run ids are unchanged:
  * ``abf_project_periodic``  apply the 1-D Poisson (Helmholtz) projection of the trust-masked
                   mean force, ``g - mean(g)``, so the APPLIED force is the derivative of the
                   reported periodic PMF (v1 removed the circular mean only when reconstructing
                   the PMF and applied the raw force, whose circulation is a constant torque);
  * ``abf_forget_rate``       per-step exponential forgetting of the (fs, cs) accumulators;
  * ``bias_mode="frozen"``    no adaptation: the caller's ``frozen_bias(z)`` (e.g. the Fourier fit
                   of the reference F'(xi)) is applied at full strength from step 0, while the
                   estimator keeps accumulating passively (an oracle / estimator check);
  * bit-inert diagnostics: the net winding of the CV (sum over walkers of the wrapped CV
    increment of every dynamics step; FR relocations are not steps) and the circular mean of
    the raw and of the applied mean force, at every save.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from alkanes import periodic as per
from alkanes.core import _recentered_clipped_score
from alkanes.cv import DihedralCV

from .core2d_ala import (EPS, _ancestor_stats_t, _birth_death_ala, _dihedral_iupac_t, _smc_wfr_ala,
                         smc_cell_index)
from .cv2d import rb_to_iupac
from .dynamics import KB, SeedFailure

TWO_PI = 2.0 * math.pi
METHODS = ("abf", "fr_uniform", "smc_uniform", "linear_uniform", "diffusion_uniform")   # last two: paper campaign
CV_ATOMS = {"phi": (4, 6, 8, 14), "psi": (6, 8, 14, 16)}


class BackboneCV1D(DihedralCV):
    """One backbone dihedral with IUPAC values; geometry inherited unchanged."""

    def __init__(self, name):
        if name not in CV_ATOMS:
            raise ValueError(f"cv must be one of {tuple(CV_ATOMS)}, got {name!r}")
        super().__init__(CV_ATOMS[name])
        self.name = name
        self.hidden = "psi" if name == "phi" else "phi"

    def value(self, q):
        return rb_to_iupac(super().value(q))

    def _idx(self, device):
        # cached DEVICE index tensor: indexing with the Python tuple builds a CPU index tensor on
        # every call, which is a host->device copy and is illegal inside CUDA-graph capture (the
        # 2-D FastBackboneCV2D caches its indices for the same reason)
        t = self.__dict__.get("_idx_t")
        if t is None or t.device != device:
            t = torch.tensor(self.atoms, dtype=torch.long, device=device)
            self.__dict__["_idx_t"] = t
        return t

    def geometry(self, q):
        """As ``DihedralCV.geometry`` (same arithmetic), with cached index tensors."""
        from alkanes.cv import _grad_phi4, _hess_phi4
        B, n_atoms, _ = q.shape
        idx = self._idx(q.device)
        sub = q.index_select(1, idx).reshape(B, 12).detach()
        g = _grad_phi4(sub)
        H = _hess_phi4(sub)
        gg = (g * g).sum(-1)
        lap = torch.diagonal(H, dim1=-2, dim2=-1).sum(-1)
        gHg = torch.einsum("bi,bij,bj->b", g, H, g)
        div_v = lap / gg.clamp_min(EPS) - 2.0 * gHg / gg.clamp_min(EPS) ** 2
        phi = self.value(q)
        grad_full = q.new_zeros(B, n_atoms, 3)
        grad_full.index_copy_(1, idx, g.reshape(B, 4, 3))
        return phi.detach(), grad_full.detach(), div_v.detach()


@dataclass(frozen=True)
class Ala1DSimConfig:
    cv: str = "phi"
    # --- dynamics (frozen physical model, = 2-D) ---
    dt: float = 0.001
    gamma: float = 1.0
    temperature: float = 300.0
    n_steps: int = 100_000
    n_replicas: int = 2048
    save_every: int = 1_000
    rng_seed: int = 20260903
    # --- estimator ---
    n_grid: int = 97
    abf_estimator: str = "histogram"
    abf_hist_levels: int = 4
    abf_hist_fixed: bool = False
    abf_min_count: float = 800.0
    abf_bandwidth: float = 0.08
    abf_force_clip: float = 200.0
    abf_warmup_steps: int = 5_000
    # --- Fisher--Rao (object B, = 2-D) ---
    kde_bandwidth: float = 0.15
    fr_rate: float = 0.02
    score_clip: float = 2.0
    fr_start_steps: int = 0
    fr_every: int = 500
    max_event_fraction: float = 0.05
    lineage_reset_steps: int = 6_000
    store_accumulators: bool = False
    store_snapshots: int = 0               # movie record (see core2d_ala); 0 = off
    snapshot_seed_index: int = 0
    # --- v2 options (defaults = v1, dropped from the hash at their defaults) ---
    abf_project_periodic: bool = False     # apply g - mean(g) (1-D Poisson projection)
    abf_forget_rate: float = 0.0           # per-step exponential forgetting of fs, cs
    bias_mode: str = "adaptive"            # "adaptive" | "frozen" (caller supplies frozen_bias)
    frozen_label: str = ""                 # names the frozen bias (e.g. "ref_fourier24")
    # --- burn-in study (docs/ALANINE_BURNIN.md): FR stops at this step (events at nxt < stop); 0 = never ---
    fr_stop_steps: int = 0
    # --- marginal diagnostic (docs/ALANINE_BURNIN.md section 10): one-time discount of the ABF accumulators fs, cs by
    #     abf_discount_factor at step abf_discount_steps (before that step's sample; the mean force fs/cs is unchanged
    #     at that instant, only the weight of the older samples drops); 0 = never ---
    abf_discount_steps: int = 0
    abf_discount_factor: float = 1.0
    record_fr_hist: bool = False           # bin counts of the CV just before / after every FR opportunity (no RNG)
    # --- walker provenance (docs/ALANINE_BURNIN.md section 11; cv = phi only): every walker carries a tag, 0 = never
    #     replaced by FR, else the phi region where FR gave birth to it (1 = C5, 2 = shoulder/C7eq, 3 = elsewhere).
    #     Per-step ABF-sample accumulators split by tag (count, force sum, count with beta-type hidden psi) and the
    #     regions of every death / birth.  Pure output: no RNG draw, no state change. ---
    record_provenance: bool = False
    # --- marginal study (docs/ALANINE_PHI_MARGINAL.md): return the final walker positions (R, N, A, 3) as
    #     ``final_q``, so a run can seed another run's initial ensemble (pure output) ---
    store_final_positions: bool = False
    # --- prescribed-bias replay (docs/ALANINE_PHI_MARGINAL.md, amendment A1).  record_applied_every = k > 0 records the
    #     field the walkers feel (ramp x applied, after projection) at every step s with s % k == 0 as ``applied_hist``
    #     (n_steps // k + 1, R, n) (pure output).  bias_mode = "replay" applies a caller-supplied history instead of the
    #     adaptive estimate: at step s the field H[min(s // replay_every, n_rec - 1)] at full strength (the ramp is in
    #     the record), at both half-kicks; the estimator keeps accumulating passively.  replay_source names the donor. ---
    record_applied_every: int = 0
    replay_source: str = ""
    replay_every: int = 0
    # --- smc_uniform only (docs/ALANINE_SMC_WFR.md): number of equal selection bins on the circle (24 = 15 deg) ---
    smc_bins: int = 24
    # --- paper campaign (docs/paper_campaign/EXPERIMENT_PLAN.md, 2026-12-13); dropped from the hash at their defaults:
    #     kde_kernel "images" sums the wrapped Gaussian over all 2 pi images (exact at wide bandwidths);
    #     laplacian_scale = a of ABF-Diffusion, raw score -a p''/p (diffusion_uniform only) ---
    kde_kernel: str = "historical"
    laplacian_scale: float = 1.0
    # --- wall-clock study (docs/vanda_a40/ALANINE_PREREGISTRATION.md).  Run control only: the engine always stamps
    #     the wall-clock at every save ("wall_s_at_save"); with wall_cap_s > 0 it also stops after the first save
    #     whose stamp exceeds the cap ("steps_done" < n_steps, "truncated" = 1).  Up to that save the run is the
    #     uncapped one (no RNG draw, no state change), so the field is left out of the hash. ---
    wall_cap_s: float = 0.0

    _HASH_ALWAYS_DROP = ("store_accumulators", "store_snapshots", "snapshot_seed_index", "record_fr_hist",
                         "record_provenance", "wall_cap_s", "store_final_positions", "record_applied_every")
    _V2_DEFAULTS = dict(abf_project_periodic=False, abf_forget_rate=0.0, bias_mode="adaptive",
                        frozen_label="", fr_stop_steps=0, abf_discount_steps=0, abf_discount_factor=1.0,
                        smc_bins=24, replay_source="", replay_every=0, kde_kernel="historical",
                        laplacian_scale=1.0)

    def config_hash(self):
        import hashlib, json
        d = asdict(self)
        for k in self._HASH_ALWAYS_DROP:
            d.pop(k)
        for k, v in self._V2_DEFAULTS.items():
            if d[k] == v:
                d.pop(k)
        return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


# ----------------------------------------------------------------------------- estimators
def box_sum1(x, k):
    """Periodic sum over offsets ``-k..k`` along the last dim (box of ``2k+1`` bins)."""
    out = x
    for s in range(1, int(k) + 1):
        out = out + torch.roll(x, s, dims=-1) + torch.roll(x, -s, dims=-1)
    return out


def adaptive_box_mean_force_1d(fs, cs, levels, min_count, fixed=False):
    """1-D analogue of ``core2d_ala.adaptive_box_mean_force``: ``(g, den, level)``."""
    g = torch.zeros_like(cs)
    den = torch.zeros_like(cs)
    chosen = torch.zeros_like(cs, dtype=torch.bool)
    level = torch.full_like(cs, -1, dtype=torch.long)
    C = cs
    for k in ([int(levels)] if fixed else range(int(levels) + 1)):
        C, M = box_sum1(cs, k), box_sum1(fs, k)
        ok = (~chosen) & (C >= min_count)
        g = torch.where(ok, M / C.clamp_min(EPS), g)
        den = torch.where(ok, C, den)
        level = torch.where(ok, torch.full_like(level, int(k)), level)
        chosen = chosen | ok
    return g, torch.where(chosen, den, C), level


def mean_force_1d(fs, cs, sim, K_abf):
    """``(profile (R,n), den, level|None)`` with the engine's trust rule applied."""
    if sim.abf_estimator == "histogram":
        g, den, level = adaptive_box_mean_force_1d(fs, cs, sim.abf_hist_levels,
                                                   sim.abf_min_count, sim.abf_hist_fixed)
    elif sim.abf_estimator == "kernel":
        den = per.smooth(cs, K_abf)
        g = torch.where(den > EPS, per.smooth(fs, K_abf) / den.clamp_min(EPS), torch.zeros_like(den))
        level = None
    else:
        raise ValueError(f"unknown abf_estimator {sim.abf_estimator!r}")
    trust = den >= sim.abf_min_count
    return torch.where(trust, g, torch.zeros_like(g)), den, level, trust


def bias_value_at(profile, grid, dphi, phi, estimator):
    """Applied CV-space bias at the walkers: own bin (histogram) or linear interpolation (kernel)."""
    if estimator == "histogram":
        n = grid.shape[0]
        idx = torch.floor((phi + math.pi) / dphi).long() % n
        return torch.gather(profile, -1, idx)
    return per.circular_interp(profile, grid, phi)


def project_periodic(profile):
    """1-D Poisson (Helmholtz) projection of a periodic force field on a uniform grid.

    ``argmin_{A periodic} int |A' - g|^2`` gives ``A' = g - mean(g)``: the unique gradient field
    closest to ``g``.  Untrusted bins enter as zeros (the 2-D engine's convention before its FFT
    projection), so they carry ``-mean(g)``; once every bin is trusted this is plain mean removal.
    ``free_energy_from_mean_force`` performs the same subtraction, so the projected field is the
    exact derivative of the reported PMF.
    """
    return profile - profile.mean(-1, keepdim=True)


class FourierBias:
    """Smooth periodic fit ``F(z) = a0 + sum_k a_k cos kz + b_k sin kz`` of a profile on the grid.

    ``derivative(z)`` is the exact ``F'(z)`` at arbitrary angles; it has zero circular mean by
    construction, so the frozen bias it defines is conservative.  ``__call__`` = ``derivative``.
    """

    def __init__(self, F, grid, n_modes):
        F = np.asarray(F, float); z = np.asarray(grid, float)
        if not np.isfinite(F).all():
            raise ValueError("FourierBias needs a finite profile on every grid cell")
        K = int(n_modes)
        if not (1 <= K <= (len(z) - 1) // 2):
            raise ValueError(f"n_modes must be in 1..{(len(z) - 1) // 2}, got {K}")
        k = np.arange(1, K + 1)
        X = np.concatenate([np.ones((len(z), 1)), np.cos(np.outer(z, k)), np.sin(np.outer(z, k))], 1)
        coef, *_ = np.linalg.lstsq(X, F, rcond=None)
        self.n_modes = K
        self.a0, self.a, self.b = float(coef[0]), coef[1:K + 1], coef[K + 1:]
        self.fit_residual_rms = float(np.sqrt(np.mean((X @ coef - F) ** 2)))
        self._t = None

    def _tensors(self, like):
        if self._t is None or self._t[0].device != like.device or self._t[0].dtype != like.dtype:
            mk = lambda x: torch.as_tensor(np.asarray(x, float), device=like.device, dtype=like.dtype)
            self._t = (mk(np.arange(1, self.n_modes + 1)), mk(self.a), mk(self.b))
        return self._t

    def value(self, z):
        k, a, b = self._tensors(z)
        kz = z[..., None] * k
        return self.a0 + (a * torch.cos(kz) + b * torch.sin(kz)).sum(-1)

    def derivative(self, z):
        k, a, b = self._tensors(z)
        kz = z[..., None] * k
        return (k * (b * torch.cos(kz) - a * torch.sin(kz))).sum(-1)

    __call__ = derivative


class TiltedBias:
    """Frozen bias ``B(z) = F_fit(z) + kT log(1 + a cos z)`` (docs/ALANINE_PHI_MARGINAL.md, init B).

    Under the biased potential ``V - B(xi)`` the equilibrium xi-marginal is ``exp(-(F - B)/kT)``, i.e.
    ``(1 + a cos z) / 2 pi`` up to the Fourier fit residual of ``F_fit``, while the hidden conditional stays the
    reference one.  ``derivative = F_fit' - kT a sin z / (1 + a cos z)``; requires ``|a| < 1``.
    """

    def __init__(self, base, a, kT):
        if not (abs(float(a)) < 1.0):
            raise ValueError(f"tilt amplitude must satisfy |a| < 1, got {a}")
        self.base, self.a, self.kT = base, float(a), float(kT)
        self.n_modes = getattr(base, "n_modes", None)
        self.fit_residual_rms = getattr(base, "fit_residual_rms", float("nan"))

    def value(self, z):
        return self.base.value(z) + self.kT * torch.log1p(self.a * torch.cos(z))

    def derivative(self, z):
        return self.base.derivative(z) - self.kT * self.a * torch.sin(z) / (1.0 + self.a * torch.cos(z))

    __call__ = derivative


# ----------------------------------------------------------------------------- sampler
def run_sampler_ala1d(method, tff, cv: BackboneCV1D, sim: Ala1DSimConfig, seeds, init_positions,
                      basin_labels, device, dtype=torch.float64, dump_dir=None, force_fn=None,
                      rare_basin=2, verbose=True, frozen_bias=None, replay_hist=None):
    """``R = len(seeds)`` matched-seed replicas of ``method`` with the 1-D CV ``cv``.

    ``frozen_bias`` (required iff ``sim.bias_mode == "frozen"``): callable ``z (R, N) -> F'(z)``,
    applied at full strength from step 0 instead of the adaptive estimate.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    if sim.bias_mode not in ("adaptive", "frozen", "replay"):
        raise ValueError(f"unknown bias_mode {sim.bias_mode!r}")
    is_frozen = sim.bias_mode == "frozen"
    is_replay = sim.bias_mode == "replay"
    if is_replay != (replay_hist is not None):
        raise ValueError("replay_hist must be given exactly when bias_mode == 'replay'")
    if is_replay and (sim.replay_every <= 0 or not sim.replay_source):
        raise ValueError("bias_mode 'replay' needs replay_every > 0 and a replay_source (part of the config hash)")
    if sim.record_applied_every < 0 or (sim.record_applied_every > 0 and is_frozen):
        raise ValueError("record_applied_every must be >= 0 and is not defined for a frozen bias")
    if is_frozen != (frozen_bias is not None):
        raise ValueError("frozen_bias must be given exactly when bias_mode == 'frozen'")
    if is_frozen and not sim.frozen_label:
        raise ValueError("bias_mode 'frozen' needs a frozen_label (it is part of the config hash)")
    if not (0.0 <= sim.abf_forget_rate < 1.0):
        raise ValueError(f"abf_forget_rate must be in [0, 1), got {sim.abf_forget_rate}")
    base_cv = getattr(cv, "cv", cv)            # GraphedCV wraps the CV; read names from the base
    if getattr(base_cv, "name", None) != sim.cv:
        raise ValueError(f"cv object is {getattr(base_cv, 'name', None)!r} but the config says {sim.cv!r}")
    is_smc = method == "smc_uniform"
    is_fr = method in ("fr_uniform", "smc_uniform", "linear_uniform", "diffusion_uniform")
    if sim.kde_kernel not in ("historical", "images"):
        raise ValueError(f"kde_kernel must be 'historical' or 'images', not {sim.kde_kernel!r}")
    if method == "diffusion_uniform" and not (sim.laplacian_scale > 0.0):
        raise ValueError("diffusion_uniform needs laplacian_scale > 0")
    R, N = len(seeds), sim.n_replicas
    A = tff.n_atoms
    beta = 1.0 / (KB * sim.temperature)
    n = sim.n_grid
    grid, dphi = per.periodic_grid(n, device=device, dtype=dtype)
    K_abf = per.wrapped_gaussian_kernel_matrix(grid, sim.abf_bandwidth)
    K_kde = per.kernel_matrix(grid, sim.kde_bandwidth, sim.kde_kernel)
    q_uniform = torch.full((R, n), 1.0 / TWO_PI, device=device, dtype=dtype)
    if is_replay:
        H = torch.as_tensor(replay_hist, device=device, dtype=dtype)
        if H.ndim != 3 or tuple(H.shape[1:]) != (R, n) or H.shape[0] < sim.n_steps // sim.replay_every + 1:
            raise ValueError(f"replay_hist shape {tuple(H.shape)} does not cover {sim.n_steps} steps of (R={R}, n={n}) "
                             f"at replay_every={sim.replay_every}")
    rec_applied = int(sim.record_applied_every)
    hidden_atoms = CV_ATOMS[base_cv.hidden]
    cv_is_phi = base_cv.name == "phi"

    gen_dyn = torch.Generator(device=device).manual_seed(int(sim.rng_seed))
    gens_fr = [torch.Generator(device=device).manual_seed(int(sim.rng_seed) + 987654321 + 1000 * r)
               for r in range(R)]

    q = torch.as_tensor(init_positions, device=device, dtype=dtype).reshape(R, N, A, 3).contiguous()
    m = tff.masses.reshape(-1, 1)
    kT = KB * sim.temperature
    sigma_v = math.sqrt(kT) / m.sqrt()
    c1 = math.exp(-sim.gamma * sim.dt)
    c2 = math.sqrt(1.0 - c1 * c1)
    v = torch.randn(q.shape, generator=gen_dyn, device=device, dtype=dtype) * sigma_v
    phys = force_fn or (lambda x: tff.forces(x))

    fs = torch.zeros(R, n, device=device, dtype=dtype)
    cs = torch.zeros(R, n, device=device, dtype=dtype)
    anc = torch.arange(N, device=device).expand(R, N).contiguous()
    anc_age = anc.clone()
    n_nonfinite = torch.zeros(R, device=device, dtype=torch.long)
    n_clip = torch.zeros((), device=device, dtype=torch.long)
    n_force_eval = torch.zeros((), device=device, dtype=torch.long)
    n_events = torch.zeros(R, device=device, dtype=torch.long)
    Tsum = torch.zeros((), device=device, dtype=dtype); n_T = 0
    n_basins = int(basin_labels.max().item()) + 1
    first_hit = torch.full((R, n_basins), -1, device=device, dtype=torch.long)
    prev_basin = None
    trans = torch.zeros(R, n_basins, n_basins, device=device, dtype=torch.long)
    score_std = torch.zeros(R, device=device, dtype=dtype)
    score_absmax = torch.zeros(R, device=device, dtype=dtype)
    # paper campaign diagnostics (pure reads): per replica, the sum over scored opportunities of the fraction of
    # walkers with |S| >= 0.99 clip, and the number of opportunities whose events hit the cap
    sel_nearclip = torch.zeros(R, device=device, dtype=dtype)
    sel_caphit = torch.zeros(R, device=device, dtype=torch.long)
    n_sel_scored = 0
    n_sel_opps = 0
    max_ev_cap = int(sim.max_event_fraction * N)
    hist_untrusted = torch.full((R,), float("nan"), device=device, dtype=dtype)
    hist_level_mean = torch.full((R,), float("nan"), device=device, dtype=dtype)
    diag = {k: [] for k in ("steps", "times", "pmf", "mean_force", "counts", "basin_frac",
                            "ess_perm", "ess_age", "n_unique", "wmax", "wmax_rare", "ess_age_rare", "wmax_age",
                            "events_cum", "trust_frac", "clip_frac", "temperature",
                            "score_std", "score_absmax", "marg_hist", "kl_uniform",
                            "joint_hist", "hist_level_mean", "hist_untrusted_frac",
                            "winding", "circ_raw", "circ_applied", "wall_s_at_save")}
    if sim.store_accumulators:
        diag["acc_fs"] = []; diag["acc_cs"] = []
    if rec_applied > 0:
        diag["applied_hist"] = []
    if rec_applied > 0 or is_replay:
        diag["bias_pmf"] = []
    if sim.record_fr_hist and is_fr:
        diag["fr_hist_step"] = []; diag["fr_hist_pre"] = []; diag["fr_hist_post"] = []
        diag["fr_kl_pre"] = []; diag["fr_kl_post"] = []; diag["fr_events"] = []
    prov = bool(sim.record_provenance)
    if prov:
        if not cv_is_phi:
            raise ValueError("record_provenance is defined for cv = phi (hidden psi) only")
        ptag = torch.zeros(R, N, device=device, dtype=torch.long)
        pcs = torch.zeros(R, 4, n, device=device, dtype=dtype); pfs = torch.zeros_like(pcs); pcb = torch.zeros_like(pcs)
        pdie = torch.zeros(R, 5, device=device, dtype=torch.float64); pbirth = torch.zeros_like(pdie)
        tag_of_region = torch.tensor(PROV_TAG_OF_REGION, device=device, dtype=torch.long)
        beta_lo, beta_hi = (math.radians(x) for x in PSI_BETA_DEG)
        for k in ("prov_cs", "prov_fs", "prov_cb", "prov_die", "prov_birth", "prov_ntag"):
            diag[k] = []
    snap_every = int(sim.store_snapshots or 0)
    if snap_every > 0:
        r0 = int(sim.snapshot_seed_index)
        if not (0 <= r0 < R):
            raise ValueError(f"snapshot_seed_index {r0} outside 0..{R - 1}")
        sn = {k: [] for k in ("step", "cv", "hidden", "wid", "pmf", "basin") + (("tag",) if prov else ())}
        sn_die, sn_birth = [], []
        wid = torch.arange(N, device=device, dtype=torch.long)
        next_id = N
    t0 = time.perf_counter(); t0_epoch = time.time()
    steps_done = sim.n_steps

    qf = q.reshape(R * N, A, 3)
    f_phys = phys(qf).reshape(R, N, A, 3)
    floc, phi, gfull = cv.local_mean_force(qf, f_phys.reshape(R * N, A, 3), beta)
    n_force_eval += R * N

    def _abort(step, why):
        import os
        path = None
        if dump_dir is not None:
            os.makedirs(dump_dir, exist_ok=True)
            bad = int(torch.argmax(n_nonfinite).item())
            path = os.path.join(dump_dir, f"FAILED_{method}_{sim.cv}_seed{bad}_step{step}.npz")
            np.savez_compressed(path, step=step, method=method, seed_index=bad, reason=why,
                                q=q[bad].detach().cpu().numpy(), fs=fs[bad].cpu().numpy(),
                                cs=cs[bad].cpu().numpy(), n_nonfinite=n_nonfinite.cpu().numpy())
        raise SeedFailure(f"{why} in method={method} cv={sim.cv} at step {step}; dump -> {path}",
                          int(torch.argmax(n_nonfinite).item()), step, path)

    def _applied(profile):
        return project_periodic(profile) if sim.abf_project_periodic else profile

    def _bias(profile, phi_t, gfull_t, ramp):
        z = torch.nan_to_num(phi_t.reshape(R, N), 0.0, 0.0, 0.0)
        if is_frozen:
            c = frozen_bias(z)
        else:
            c = ramp * bias_value_at(profile, grid, dphi, z, sim.abf_estimator)
        nclip = (c.abs() > sim.abf_force_clip).sum()
        c = c.clamp(-sim.abf_force_clip, sim.abf_force_clip)
        cart = (c.reshape(R * N)[:, None, None] * gfull_t).reshape(R, N, A, 3)
        return cart, z, nclip

    profile = torch.zeros(R, n, device=device, dtype=dtype)
    wind = torch.zeros(R, device=device, dtype=torch.float64)       # net CV winding (bit-inert)
    circ_frozen = (float(frozen_bias(grid[None]).mean()) if is_frozen else 0.0)
    trust_frac = 0.0
    for step in range(sim.n_steps + 1):
        okm = (torch.isfinite(floc) & torch.isfinite(phi)).reshape(R, N)
        okm = okm & torch.isfinite(f_phys.reshape(R, N, -1)).all(-1)
        n_nonfinite += (~okm).sum(1)
        okd = okm.to(dtype)
        f1 = torch.nan_to_num(floc.reshape(R, N), 0.0, 0.0, 0.0) * okd
        z = torch.nan_to_num(phi.reshape(R, N), 0.0, 0.0, 0.0)
        if sim.abf_forget_rate > 0.0:
            fs.mul_(1.0 - sim.abf_forget_rate); cs.mul_(1.0 - sim.abf_forget_rate)
        if sim.abf_discount_steps > 0 and step == sim.abf_discount_steps:
            fs.mul_(sim.abf_discount_factor); cs.mul_(sim.abf_discount_factor)
        fs += per.bin_sum(z, f1, n)
        cs += per.bin_sum(z, okd, n)
        profile, den, level_map, trust = mean_force_1d(fs, cs, sim, K_abf)
        applied = _applied(profile)
        trust_frac = float(trust.to(dtype).mean())
        if level_map is not None:
            tr = level_map >= 0
            hist_untrusted = 1.0 - tr.to(dtype).mean(-1)
            hist_level_mean = ((level_map.to(dtype) * tr.to(dtype)).sum(-1)
                               / tr.to(dtype).sum(-1).clamp_min(1.0))
        ramp = min(1.0, step / max(sim.abf_warmup_steps, 1))
        if is_replay:
            bias_prof, bias_ramp = H[min(step // sim.replay_every, H.shape[0] - 1)], 1.0
        else:
            bias_prof, bias_ramp = applied, ramp
        if rec_applied > 0 and step % rec_applied == 0:
            diag["applied_hist"].append((bias_ramp * bias_prof).detach().cpu().numpy())
        bias_cart, z, nc = _bias(bias_prof, phi, gfull, bias_ramp)
        n_clip += nc

        # ---- basin bookkeeping on the FULL (phi, psi) grid: the hidden angle is measured ----
        hid = _dihedral_iupac_t(q.reshape(R * N, A, 3), hidden_atoms).reshape(R, N)
        a_phi, a_psi = (z, hid) if cv_is_phi else (hid, z)
        if prov:                                   # the same samples fs, cs just took, split by walker tag
            hb = ((hid >= beta_lo) | (hid < beta_hi)).to(dtype)
            for c in range(4):
                mc = (ptag == c).to(dtype) * okd
                pcs[:, c] += per.bin_sum(z, mc, n); pfs[:, c] += per.bin_sum(z, f1 * mc, n)
                pcb[:, c] += per.bin_sum(z, mc * hb, n)
        bi = torch.floor((a_phi + math.pi) / dphi).long().clamp(0, n - 1)
        bj = torch.floor((a_psi + math.pi) / dphi).long().clamp(0, n - 1)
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
            sn["cv"].append(z[r0].detach().clone()); sn["hidden"].append(hid[r0].detach().clone())
            sn["wid"].append(wid.clone())
            sn["pmf"].append(per.free_energy_from_mean_force(profile[r0:r0 + 1], grid, dphi)[0].detach().clone())
            sn["basin"].append(cur[r0].clone())
            if prov:
                sn["tag"].append(ptag[r0].clone())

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
                    wmax_rare[r] = w.max(); ess_a_rare[r] = 1.0 / (w * w).sum().clamp_min(EPS)
            pmf = per.free_energy_from_mean_force(profile, grid, dphi)
            diag["steps"].append(step); diag["times"].append(step * sim.dt)
            diag["pmf"].append(pmf.detach().cpu().numpy())
            diag["mean_force"].append(profile.detach().cpu().numpy())
            diag["counts"].append(cs.detach().to(torch.float32).cpu().numpy())
            diag["basin_frac"].append(frac.cpu().numpy())
            diag["ess_perm"].append((ess_p / N).cpu().numpy()); diag["ess_age"].append((ess_a / N).cpu().numpy())
            diag["ess_age_rare"].append((ess_a_rare / N).cpu().numpy())
            diag["wmax_age"].append(wmx_a.cpu().numpy())
            diag["n_unique"].append(nuq.cpu().numpy()); diag["wmax"].append(wmx.cpu().numpy())
            diag["wmax_rare"].append(wmax_rare.cpu().numpy()); diag["events_cum"].append(n_events.cpu().numpy().copy())
            diag["trust_frac"].append(trust_frac)
            diag["clip_frac"].append(float(n_clip.item()) / max(float(n_force_eval.item()), 1.0))
            diag["temperature"].append(float(Tsum / max(n_T, 1)) if n_T else float("nan"))
            diag["score_std"].append(score_std.cpu().numpy()); diag["score_absmax"].append(score_absmax.cpu().numpy())
            p_bin = per.bin_counts(z, n); p_bin = p_bin / p_bin.sum(-1, keepdim=True).clamp_min(1.0)
            kl_u = (p_bin * (torch.log(p_bin.clamp_min(EPS)) + math.log(float(n)))).sum(-1)
            diag["marg_hist"].append(p_bin.to(torch.float32).cpu().numpy())
            diag["kl_uniform"].append(kl_u.cpu().numpy())
            jh = torch.zeros(R, n * n, device=device, dtype=torch.float32)
            jh.scatter_add_(1, (bi * n + bj).reshape(R, N), torch.ones(R, N, device=device, dtype=torch.float32))
            diag["joint_hist"].append(jh.reshape(R, n, n).cpu().numpy())
            diag["hist_level_mean"].append(hist_level_mean.cpu().numpy())
            diag["hist_untrusted_frac"].append(hist_untrusted.cpu().numpy())
            diag["winding"].append(wind.cpu().numpy().copy())
            diag["circ_raw"].append(profile.mean(-1).cpu().numpy())
            diag["circ_applied"].append(np.full(R, circ_frozen) if is_frozen
                                        else (bias_ramp * bias_prof.mean(-1)).cpu().numpy())
            if "bias_pmf" in diag:
                diag["bias_pmf"].append(per.free_energy_from_mean_force(bias_ramp * bias_prof, grid, dphi).cpu().numpy())
            if sim.store_accumulators:
                diag["acc_fs"].append(fs.to(torch.float32).cpu().numpy()); diag["acc_cs"].append(cs.to(torch.float32).cpu().numpy())
            if prov:
                diag["prov_cs"].append(pcs.to(torch.float32).cpu().numpy())
                diag["prov_fs"].append(pfs.to(torch.float32).cpu().numpy())
                diag["prov_cb"].append(pcb.to(torch.float32).cpu().numpy())
                diag["prov_die"].append(pdie.cpu().numpy().copy()); diag["prov_birth"].append(pbirth.cpu().numpy().copy())
                diag["prov_ntag"].append(torch.stack([(ptag == c).sum(1) for c in range(4)], 1).cpu().numpy())
            Tsum = torch.zeros((), device=device, dtype=dtype); n_T = 0
            # the .cpu() copies above have drained the device queue: this stamp is the completed wall-clock of the save
            diag["wall_s_at_save"].append(time.perf_counter() - t0)
            if sim.wall_cap_s > 0.0 and diag["wall_s_at_save"][-1] > sim.wall_cap_s and step < sim.n_steps:
                steps_done = step
                break
        if step == sim.n_steps:
            break

        # ---- BAOAB (= 2-D engine) ----
        phi_before = phi
        v = v + (0.5 * sim.dt) * (f_phys + bias_cart) / m
        q = q + (0.5 * sim.dt) * v
        v = c1 * v + c2 * torch.randn(v.shape, generator=gen_dyn, device=device, dtype=dtype) * sigma_v
        q = q + (0.5 * sim.dt) * v
        qf = q.reshape(R * N, A, 3)
        f_phys = phys(qf).reshape(R, N, A, 3)
        n_force_eval += R * N
        floc, phi, gfull = cv.local_mean_force(qf, f_phys.reshape(R * N, A, 3), beta)
        wind += per.circular_distance(torch.nan_to_num(phi.reshape(R, N), 0.0, 0.0, 0.0),
                                      torch.nan_to_num(phi_before.reshape(R, N), 0.0, 0.0, 0.0)
                                      ).to(torch.float64).sum(1)
        bias_new, _, nc2 = _bias(bias_prof, phi, gfull, bias_ramp)
        n_clip += nc2
        v = v + (0.5 * sim.dt) * (f_phys + bias_new) / m
        Tsum = Tsum + (m * v * v).sum() / (3.0 * R * N * A * KB); n_T += 1

        if sim.lineage_reset_steps > 0 and (step + 1) % sim.lineage_reset_steps == 0:
            anc_age = torch.arange(N, device=device).expand(R, N).contiguous()

        # ---- Fisher--Rao birth--death on the 1-D marginal (uniform target on the circle) ----
        if is_fr:
            nxt = step + 1
            if (nxt >= sim.fr_start_steps and (nxt - sim.fr_start_steps) % sim.fr_every == 0
                    and (sim.fr_stop_steps <= 0 or nxt < sim.fr_stop_steps)):
                z1 = torch.nan_to_num(phi.reshape(R, N), 0.0, 0.0, 0.0)
                p_hat = per.kde_marginal(z1, K_kde, n, dphi)
                p_at = per.circular_interp(p_hat, grid, z1)
                q_at = per.circular_interp(q_uniform, grid, z1)
                log_ratio = torch.log(p_hat.clamp_min(EPS)) - torch.log(q_uniform.clamp_min(EPS))
                kl = (p_hat * log_ratio).sum(-1) * dphi
                rec = [] if (snap_every > 0 or prov) else None
                hid_ev = (_dihedral_iupac_t(q.reshape(R * N, A, 3), hidden_atoms).reshape(R, N)
                          if snap_every > 0 else None)
                if is_smc:
                    # SMC-WFR: exact Fisher--Rao step towards uniform on the walker histogram, w_k =
                    # H_bin(k)^(alpha - 1), grouped systematic resampling.  The KDE above only feeds the
                    # diagnostics (kl, record_fr_hist); the selection uses no KDE, no clip and no cap.
                    q, v, f_phys, anc, anc_age, ne, lw = _smc_wfr_ala(
                        q, v, f_phys, smc_cell_index(z1, int(sim.smc_bins)), int(sim.smc_bins), anc, anc_age,
                        gens_fr, sim, sigma_v, record=rec)
                    score_std = lw.std(1); score_absmax = lw.abs().amax(1)
                else:
                    if method == "linear_uniform":
                        # ABF-Linear: (p/q - 1) - chi^2(p || q), then the FR pipeline (centre, 3 x clip/recentre)
                        chi2 = (p_hat * (p_hat / q_uniform.clamp_min(EPS) - 1.0)).sum(-1) * dphi
                        raw = p_at / q_at.clamp_min(EPS) - 1.0 - chi2[:, None]
                    elif method == "diffusion_uniform":
                        # ABF-Diffusion (LRS Laplacian): -a p''/p from the periodic 3-point second difference
                        lap_at = per.circular_interp(per.periodic_laplacian(p_hat, dphi), grid, z1)
                        raw = -float(sim.laplacian_scale) * lap_at / p_at.clamp_min(EPS)
                    else:
                        raw = torch.log(p_at.clamp_min(EPS)) - torch.log(q_at.clamp_min(EPS)) - kl[:, None]
                    score = _recentered_clipped_score(raw, sim.score_clip)
                    score_std = score.std(1); score_absmax = score.abs().amax(1)
                    sel_nearclip += (score.abs() >= 0.99 * sim.score_clip).to(dtype).mean(1)
                    n_sel_scored += 1
                    q, v, f_phys, anc, anc_age, ne = _birth_death_ala(
                        q, v, f_phys, score, anc, anc_age, gens_fr, sim, sigma_v, record=rec)
                    sel_caphit += (ne.to(sel_caphit.device) >= max(max_ev_cap, 1)).to(torch.long)
                n_sel_opps += 1
                n_events += ne.to(n_events.device)
                if rec and snap_every > 0:
                    for (rr, di, src) in rec:
                        if rr != r0:
                            continue
                        slot = torch.full((di.numel(),), float(len(sn["step"])), device=device, dtype=dtype)
                        sn_die.append(torch.stack([slot, z1[r0, di], hid_ev[r0, di]], dim=1))
                        sn_birth.append(torch.stack([slot, z1[r0, src], hid_ev[r0, src]], dim=1))
                        wid = wid.clone()
                        wid[di] = next_id + torch.arange(di.numel(), device=device, dtype=torch.long)
                        next_id += int(di.numel())
                if prov and rec:                       # read-only bookkeeping of where each death / birth happened
                    for (rr, di, src) in rec:
                        reg_b = prov_region5(z1[rr, src]); reg_d = prov_region5(z1[rr, di])
                        ptag[rr, di] = tag_of_region[reg_b]
                        pdie[rr] += torch.bincount(reg_d, minlength=5).to(pdie.dtype)
                        pbirth[rr] += torch.bincount(reg_b, minlength=5).to(pbirth.dtype)
                if int(ne.sum()) > 0:
                    qf = q.reshape(R * N, A, 3)
                    floc, phi, gfull = cv.local_mean_force(qf, f_phys.reshape(R * N, A, 3), beta)
                if sim.record_fr_hist:                 # read-only: no RNG draw, no state change
                    z2 = torch.nan_to_num(phi.reshape(R, N), 0.0, 0.0, 0.0)
                    p2 = per.kde_marginal(z2, K_kde, n, dphi)
                    kl2 = (p2 * (torch.log(p2.clamp_min(EPS)) - torch.log(q_uniform.clamp_min(EPS)))).sum(-1) * dphi
                    diag["fr_hist_step"].append(nxt)
                    diag["fr_hist_pre"].append(per.bin_counts(z1, n).to(torch.float32).cpu().numpy())
                    diag["fr_hist_post"].append(per.bin_counts(z2, n).to(torch.float32).cpu().numpy())
                    diag["fr_kl_pre"].append(kl.cpu().numpy()); diag["fr_kl_post"].append(kl2.cpu().numpy())
                    diag["fr_events"].append(ne.cpu().numpy().copy())

    if int(n_nonfinite.sum().item()) > 0:
        _abort(steps_done, "non-finite detected")
    wall = time.perf_counter() - t0
    out = dict(method=method, cv=sim.cv, seeds=np.asarray(seeds), n_replicas=N, n_steps=sim.n_steps,
               steps_done=int(steps_done), truncated=int(steps_done < sim.n_steps), timed_start_epoch=t0_epoch,
               grid=grid.cpu().numpy(), dphi=float(dphi), n_grid=n, rare_basin=int(rare_basin),
               final_pmf=per.free_energy_from_mean_force(profile, grid, dphi).cpu().numpy(),
               final_mean_force=profile.cpu().numpy(), final_fs=fs.cpu().numpy(), final_cs=cs.cpu().numpy(),
               final_applied_mean_force=(frozen_bias(grid[None].expand(R, n)).cpu().numpy() if is_frozen
                                         else (bias_prof if is_replay else applied).cpu().numpy()),
               first_hit=first_hit.cpu().numpy(), trans_matrix=trans.cpu().numpy(),
               total_events=n_events.cpu().numpy(),
               sel_n_opps=int(n_sel_opps), sel_n_scored=int(n_sel_scored),
               sel_nearclip_frac=(sel_nearclip / max(n_sel_scored, 1)).cpu().numpy(),
               sel_caphit_frac=(sel_caphit.to(torch.float64) / max(n_sel_opps, 1)).cpu().numpy(),
               kde_kernel=sim.kde_kernel,
               clip_fraction=float(n_clip.item()) / max(float(n_force_eval.item()), 1.0),
               force_evaluations=int(n_force_eval.item()),
               aggregate_simulated_ps=float(steps_done * sim.dt * R * N),
               wall_seconds=wall, ms_per_step=wall / max(steps_done, 1) * 1e3,
               peak_cuda_gib=(torch.cuda.max_memory_allocated() / 2 ** 30 if device != "cpu" else 0.0),
               n_nonfinite=n_nonfinite.cpu().numpy(), config_hash=sim.config_hash())
    if sim.store_final_positions:
        out["final_q"] = q.detach().cpu().numpy()
    for k in diag:
        out[k] = np.asarray(diag[k])
    if snap_every > 0:
        out["snap_every"] = snap_every
        out["snap_seed"] = int(seeds[r0])
        out["snap_steps"] = np.asarray(sn["step"], dtype=np.int64)
        out["snap_times"] = out["snap_steps"] * float(sim.dt)
        out["snap_cv"] = torch.stack(sn["cv"]).to(torch.float32).cpu().numpy()
        out["snap_hidden"] = torch.stack(sn["hidden"]).to(torch.float32).cpu().numpy()
        out["snap_wid"] = torch.stack(sn["wid"]).to(torch.int32).cpu().numpy()
        out["snap_pmf"] = torch.stack(sn["pmf"]).to(torch.float32).cpu().numpy()
        out["snap_basin"] = torch.stack(sn["basin"]).to(torch.int8).cpu().numpy()
        if prov:
            out["snap_tag"] = torch.stack(sn["tag"]).to(torch.int8).cpu().numpy()
        out["snap_ev_die"] = (torch.cat(sn_die).cpu().numpy() if sn_die else np.zeros((0, 3))).astype(np.float32)
        out["snap_ev_birth"] = (torch.cat(sn_birth).cpu().numpy() if sn_birth else np.zeros((0, 3))).astype(np.float32)
    if verbose:
        print(f"  {method:10s} cv={sim.cv} R={R} N={N}: {wall:.1f}s  {out['ms_per_step']:.2f} ms/step  "
              f"events={int(n_events.sum())}  clip={out['clip_fraction']:.2e}  peak={out['peak_cuda_gib']:.2f} GiB",
              flush=True)
    return out


# ----------------------------------------------------------------------------- provenance (section 11)
PROV_EDGES_DEG = (-105.0, -30.0, 45.0, 90.0, 135.0)   # C5 | shoulder/C7eq | barrier0 | C7ax island | barrier120 | C5
PROV_REGIONS = ("C5", "shoulder/C7eq", "barrier0", "C7ax island", "barrier120")
PROV_TAG_OF_REGION = (1, 2, 3, 3, 3)                   # tag of a walker born in that region
PSI_BETA_DEG = (110.0, -150.0)                         # beta-type psi: psi >= 110 deg or psi < -150 deg


def prov_region5(phi):
    """phi (rad) -> region index 0..4 of PROV_REGIONS (phi > 135 deg wraps to C5)."""
    edges = torch.tensor(PROV_EDGES_DEG, device=phi.device, dtype=phi.dtype) * (math.pi / 180.0)
    k = torch.bucketize(phi, edges, right=True)
    return torch.where(k == 5, torch.zeros_like(k), k)


# ----------------------------------------------------------------------------- reference
def marginal_reference_1d(F2, kT, axis_keep, mask=None):
    """``F1(xi) = -kT log sum_hidden exp(-F2/kT)`` over the OTHER axis of the 97 x 97 reference;
    non-finite (unvisited) cells contribute nothing; ``mask`` (bool, 97 x 97) restricts the sum
    (e.g. the phi < 0 half, for the visited-side conditional reference).  ``axis_keep`` 0 = phi."""
    F = np.asarray(F2, float)
    ok = np.isfinite(F) if mask is None else (np.isfinite(F) & mask)
    w = np.where(ok, np.exp(-(np.where(ok, F, 0.0) - np.nanmin(F[np.isfinite(F)])) / kT), 0.0)
    s = w.sum(axis=1 - axis_keep)
    F1 = np.where(s > 0, -kT * np.log(np.where(s > 0, s, 1.0)), np.inf)
    return F1 - np.nanmin(F1[np.isfinite(F1)])
