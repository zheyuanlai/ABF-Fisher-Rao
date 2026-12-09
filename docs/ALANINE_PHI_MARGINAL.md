# Alanine dipeptide, ξ = φ: why does Fisher-Rao not make the φ marginal converge faster?

Opened 2026-12-09 (UTC) on NSCC. Follow-up to `docs/ALANINE_BURNIN.md` §10–11 and `docs/ALANINE_SMC_WFR.md`.
Sections 1–7 were written and committed **before any run of this study**; results are appended in §8.

## 1. Question

With ξ = φ, ABF + FR (0.05 ps⁻¹) beats ABF on the equilibrium-weighted free energy (−13 %, 32/32), but the walker
φ marginal is not closer to uniform: TV −7 % over 5–25 ps, +25 % over 30–60 ps, +0.9 % integrated. The user asked
whether the cause is the FR step. Two external reviews (ChatGPT, pasted 2026-12-09) agreed that the FR step itself is
correct and proposed mechanism experiments.

## 2. What is already established, and what is not

Established (December runs, 32 seeds):
* One FR step contracts the marginal as the exact Fisher-Rao solution says: −2.0 % (birth-death) and −2.3 % (SMC-WFR)
  of the TV per step, against 1 − e^(−λΔ) = 2.5 %; the KDE KL by 4.1 % and 4.7 %, against 4.9 %.
* Between steps the dynamics gives back about 73 % of what the steps remove (5–60 ps sums).
* Over 30–60 ps FR's walkers are closer to the equilibrium of their own bias (TV −30 %), and that equilibrium is
  further from uniform (+45 %). The gap sits at the two barriers around the φ > 0 island, which the cumulative
  estimator remembers from the 0–10 ps flood.
* A higher rate does not flatten the marginal: TV at 100 ps 0.051 / 0.050 / 0.056 / 0.076 / 0.092 at
  0 / 0.02 / 0.05 / 0.10 / 0.15 ps⁻¹ (seeds 0–15).
* Under the exact bias from the C7eq start (`phi_oracle_c7eq`, no FR) the 97-bin marginal is at its floor by 5 ps.

Corrections to the answer given in this session before this study (the reviews were right on these points):
* The relaxation rate κ ≈ 2.6 ps⁻¹ was inferred from the 73 % give-back. That statistic does not identify κ: in a
  stationary splitting cycle the dynamics gives back 100 % of the FR push whatever κ is. κ is measured here (§4, O_B).
* "A stronger FR step pins the walkers closer to the equilibrium of the current bias" is wrong as a statement about
  the step. Under a fixed bias, uniform-target FR pushes the walkers *away* from that equilibrium, towards uniform.
  Any harm of a higher rate must come through the learned bias, clone correlation, or kinetics. O_*2 tests this.
* "Both arms share the integrator, so the time step cannot produce the contrast" is not a proof: discretisation
  errors of two different adaptive dynamics need not cancel. It is a robustness check that this study defers (§6).
* "The oracle run already answers the frozen-bias question" overstated it: that run had no FR arm. O_A runs it.

## 3. Model under test

For a Fourier mode m of the walker φ marginal, x_m(t) = (1/K) Σ_i e^{imφ_i}, linearised about uniform:

  dx/dt = −κ_m (x − δ_m) − λ x,

where δ_m is the mode's value at the equilibrium of the current bias (0 under the exact bias) and κ_m the rate at
which the dynamics relaxes that mode. Consequences:
* exact bias (δ = 0): FR multiplies the mode by e^{−λ t} relative to no FR; its share of the decay rate is
  λ / (κ_m + λ);
* fixed wrong bias: the quasi-steady deviation is κ_m / (κ_m + λ) · δ_m (continuous FR) or
  (1 − e^{−κΔ}) / (1 − e^{−(κ+λ)Δ}) · δ_m (FR every Δ). FR removes only a fraction λ / (κ_m + λ) of a bias-induced
  deviation, so it cannot make the marginal uniform while the bias is wrong unless λ ≳ κ_m.

## 4. Experiments (16 seeds, 2048 walkers, Stage C block A: seeds 100–115, init_seed 5151, rng 20261203)

Config `configs/alanine_marginal/alanine_marginal.yaml`; engine `src/alanine/core1d_ala.py` (projected histogram ABF,
c_min 800, 5 ps ramp; FR every 0.5 ps from 0.5 ps, KDE 0.15 rad, clip 2, cap 5 %); runner
`scripts/run_alanine_1d_study.py`; PBS tasks `scripts/alanine_marginal/tasks/`; NSCC A100s, env `deca26`.

**O: exact bias ± FR** (20 ps, saves every 0.05 ps). The bias is the frozen 12-mode Fourier fit of the reference φ
marginal (`ref1d_fourier12`, as `phi_oracle_c7eq`); the estimator accumulates passively and is not used.

| stage | init | FR rate (ps⁻¹) |
|---|---|---|
| O_A0 / O_A1 / O_A2 | A: C7eq ensemble (20 ps unbiased) | 0 / 0.05 / 0.15 |
| P_tilt | C7eq, 20 ps under F_fit + kT log(1 + 0.8 cos φ) | 0 (pre-equilibration, output = init B) |
| O_B0 / O_B1 / O_B2 | B: P_tilt's final positions | 0 / 0.05 / 0.15 |

Init B is an equilibrium sample of the tilted bias: φ marginal (1 + 0.8 cos φ)/2π (a₁ = 0.4), the reference hidden
ψ conditional, thermal fast degrees of freedom, fresh Maxwell momenta. Under the untilted exact bias it relaxes to
uniform with no discovery step, so O_B measures κ_m and the FR effect cleanly. O_A adds the discovery of the φ > 0
side from C7eq.

**L: adaptive ABF ± FR, cumulative vs forgetting estimator** (100 ps, saves every 1 ps). Forgetting multiplies the
accumulators by (1 − η) every step, memory τ = dt/η.

| stage | method | memory |
|---|---|---|
| L_abf / L_fr | ABF / ABF + FR 0.05 | cumulative (replicates C_phi_abf_w5_A / C_phi_fr_A on NSCC) |
| L_abf_m10 / L_fr_m10 | ABF / ABF + FR 0.05 | τ = 10 ps (η = 1e-4) |
| L_abf_m20 / L_fr_m20 | ABF / ABF + FR 0.05 | τ = 20 ps (η = 5e-5) |

No sham or count-balancing arm (standing rule); every contrast is ABF vs ABF + FR under one bias regime.

## 5. Metrics (`scripts/analyze_alanine_marginal.py`)

* Fourier modes a_m(t), m = 1..8, of each seed's 97-bin walker histogram. Seed-pooled squared signal
  Q_m(t) = (|Σ_r a_{m,r}|² − Σ_r |a_{m,r}|²) / (R(R − 1)), an unbiased estimate of |E a_m|² that removes the
  within-seed sampling noise, clone correlation included. Also the per-seed mean |a_m|² and the independent-walker
  floor 1/K. Low-mode error E₄ = Σ_{m≤4} Q_m.
* Decay rate κ_m: least-squares slope of ln |ā_m(t)| (ā = seed mean) over the resolvable window, the times before
  |ā_m| first falls below 5 standard errors of the seed mean.
* TV of the walker histogram from uniform on 24 cells of ~15° (the earlier studies' definition), floor 0.042.
* L only: e_F (equilibrium-weighted aligned L2 against the full 1-D reference on its 8 kT mask) and e_F^u (uniform
  weight on all 97 bins). Bias equilibrium ψ_eq,t ∝ exp(−(F_ref − r(t) F_t)/kT) from the saved PMF F_t and the ramp
  r(t). With r = p̂ − ψ_eq and b = ψ_eq − u on the 97 bins: ‖p̂ − u‖² = ‖r‖² + ‖b‖² + 2⟨r, b⟩. The cross term
  measures how much the walkers' lag behind their bias cancels the bias error.
* Paired change per seed (b − a)/a, median, BCa 95 % CI, wins (`alanine.metrics_ala.paired_bootstrap`). Windows
  [5, 25], [30, 60], [60, 100], [1, 100] ps for L; [0, t_res] for O.
* Monitors: ancestor ESS, events per opportunity, clip fraction, trust fraction, temperature.
* e_F′ (mean-force error) is not computed: its reference was the 100 ps `phi_oracle_c7eq` raw run, which is not on
  NSCC.

## 6. Predictions and decision rules (frozen before any run)

O_B (exact bias, tilted start):
* **PB1.** κ₁ (from O_B0) is reported; prior: κ₁ > 0.2 ps⁻¹ (the C7eq oracle reached its floor by 5 ps).
* **PB2.** FR adds λ to the decay rate: κ₁(O_B1) − κ₁(O_B0) ∈ [0.025, 0.10] ps⁻¹ and κ₁(O_B2) − κ₁(O_B0) ∈
  [0.075, 0.30] ps⁻¹; equivalently the seed-mean ratio ā₁^FR / ā₁^0 at 1, 2, 3 ps lies in [e^{−2λt}, e^{−λt/2}].
* **PB3.** Under a correct bias a higher rate flattens more: integrated E₄ over the resolvable window O_B2 < O_B1 <
  O_B0. If it holds, the harm of 0.15 ps⁻¹ in the adaptive runs is feedback through the learned bias, not an
  intrinsic cost of the FR step.
* **D1 (decision).** If κ₁ ≥ 10 λ = 0.5 ps⁻¹, FR's direct share of the relaxation under a correct bias is ≤ 10 %, the
  late adaptive gap is attributed to the learned bias (already measured, +45 %), and the prescribed-bias replay
  experiment is not built. If κ₁ < 0.5 ps⁻¹, the replay is built and run.
* **Stride.** With the measured κ_m, the fraction of a bias-induced deviation that FR removes is computed for
  Δ = 0.5 ps and Δ → 0 (§3). If the two differ by more than 5 percentage points for m ≤ 4, an FR-stride arm
  (Δ = 0.1 ps) is added to L.

O_A (exact bias, C7eq start):
* **PA1.** O_A0 reproduces the earlier oracle: TV₂₄ at 5 ps ≤ 0.08 (the 97-bin e_ξ was 0.097 at 5 ps, floor 0.086).
* **PA2.** FR shortens the approach to the floor only a little: ΔI TV₂₄ over [0.5, 10] ps for O_A1 vs O_A0 in
  [−15 %, 0 %], and O_A2 below O_A1.

L (adaptive):
* **PL0 (replication on NSCC).** L_fr vs L_abf: ΔI e_F [1, 100] in [−18 %, −6 %]; ΔI TV₂₄ [30, 60] > +10 %
  (Stage C block A: −12.0 %, +26.3 %).
* **PL1 (decomposition).** Over [30, 60] ps: 2⟨r, b⟩ < 0 for L_abf (its lag cancels its bias error); ‖b‖² larger for
  L_fr than for L_abf; ‖r‖² smaller for L_fr.
* **PL2 (main).** With τ = 10 ps, FR flattens the marginal: L_fr_m10 vs L_abf_m10, ΔI TV₂₄ [30, 60] ≤ −10 % with the CI
  below 0 (the abrupt discount of `docs/ALANINE_BURNIN.md` §10.3 gave −33 %).
* **PL3 (cost).** Forgetting costs accuracy at the end: e_F(100) of L_fr_m10 ≥ that of L_fr.
* **Success rule** for "a forgetting estimator restores FR's marginal acceleration without an accuracy loss":
  PL2 holds, L_fr_m10 vs L_abf ΔI e_F [1, 100] ≤ +5 %, and ancestor ESS ≥ 0.3 K. The same rule is applied to τ = 20
  and reported.

Deferred, not ruled out: the BAOAB time-step refinement (0.5 fs), the FR stride (unless the stride rule above fires)
and the prescribed-bias replay (unless D1 fires).

## 6a. Amendment A1 (2026-12-09 ~10:55 UTC, after O_A0–2, P_tilt and O_B0; before O_B1/O_B2 were read and before any L or replay run)

**D1 fired.** The preregistered fit gives κ₁(O_B0) = 0.093 ps⁻¹ < 0.5. It fires for a real reason, not because of a
fitting artefact: O_B0's mode 1 falls from 0.41 to 0.26 within 1 ps (fast phase) and then decays at about 0.12 ps⁻¹
from 1 to 10 ps, well above the late plateau. The plateau (|ā₁| ≈ 0.04 from 10 to 20 ps in O_A0, about 8 standard
errors) is the frozen bias being slightly off the true F (~0.2 kJ/mol, the reference noise level; the bias's
equilibrium against the reference itself gives |a₁| = 2e-4). So the exact bias leaves a slow component with a rate
comparable to λ, and the earlier claim that a correct bias leaves only a ~5 ps process for FR was wrong. Init A hid
the slow mode; init B isolates it.

**Stride rule did not fire.** With κ₁ = 0.093 ps⁻¹, FR removes 35.1 % (continuous) vs 34.3 % (every 0.5 ps) of a
bias-induced deviation: 0.8 points.

**Analysis notes fixed now.** The prereg rate fit assumed relaxation to zero. It is reported as written; a labelled
post-hoc fit is added: each arm's slow phase on [1, 10] ps with that arm's late plateau ([15, 20] ps mean) subtracted.
For init A the κ columns are not meaningful (mixed modes plus plateau); init A is reported through TV and the
plateau. For the PB2 band, both fits are shown.

**Replay experiment (prescribed bias), now built.** The applied bias of a donor run is recorded every 10 steps
(`record_applied_every`, the ramped, projected field the walkers feel) and replayed in another run (`bias_mode:
replay`), held constant between records. In a replay run the estimator accumulates passively and does not act. Arms,
all block A (16 seeds, same init cache and rng), 100 ps:

| stage | applied bias | FR 0.05 |
|---|---|---|
| D_abf / D_fr | own (adaptive), recorded: L_abf / L_fr re-run with the recorder | no / yes |
| P00 | D_abf's history | no |
| P01 | D_abf's history | yes |
| P10 | D_fr's history | no |
| P11 | D_fr's history | yes |

P01 − P00 is FR's direct effect under a fixed bias history (the two arms share the applied bias, so E_bias is
identical and the contrast is pure relaxation error). P10 − P00 is the effect of the bias history FR's feedback
produced, without any reallocation: a bias-history control, not a reallocation baseline or sham.
For the replay arms the bias equilibrium uses the replayed field (`bias_pmf`), not the passive estimate.

Predictions (frozen now):
* **R0 (validation of the 0.01 ps hold).** P00 vs D_abf and P11 vs D_fr: |ΔI TV₂₄ [1, 100]| ≤ 3 % and |ΔI_F [1, 100]|
  ≤ 3 % (passive estimate of the replay arm vs the donor's estimate).
* **R1 (bias-history effect).** P10 vs P00: ΔI TV₂₄ [30, 60] > +15 %.
* **R2 (direct effect, late).** P01 vs P00: ΔI TV₂₄ [30, 60] ≤ 0, and |R2| < |R1|.
* **R3 (direct effect, early).** P01 vs P00: ΔI TV₂₄ [5, 25] < 0 (the island-drain window).
* **R4 (FR's samples under the same bias).** P01 vs P00: passive ΔI_F [1, 100] < 0 with the CI below 0.

## 7. Compute

NSCC ASPIRE 2A A100-40GB, `qsub -P personal-e1297740 ... scripts/deca_fr_2026/pbs/gpu_task.pbs` with
`TASK=scripts/alanine_marginal/tasks/{smoke,oracle,stages}.sh`; job ids in `docs/experiments.md`. The reference npz
is rebuilt from the committed CSV (`scripts/alanine_marginal/rebuild_reference.py`; the 1-D marginals match
`reference_1d.json` to 1e-15 kJ/mol). Raw `.npz` outputs stay on scratch; summaries and figures go to git.

## 8. Results

Scoreboard `results/alanine_marginal/analysis/SCOREBOARD.md`, numbers in `summary.json`, figures `fig_oracle.png`,
`fig_ladder.png`, `fig_replay.png` (`scripts/analyze_alanine_marginal.py`). 16 paired seeds; paired change = per-seed
(b − a)/a, median [BCa 95 %], wins.

### 8.1 Exact bias ± FR (O; job 26441922, 2026-12-09 09:53–10:40 UTC)

**Init B (tilted equilibrium start, a₁ = 0.41).** Mode 1 relaxes in two phases: 0.41 → 0.26 within 1 ps, then a slow
phase, then a plateau |ā₁| ≈ 0.05 from ~15 ps (the frozen bias is slightly off the true F; amendment A1).

| arm | FR rate | prereg κ₁ (single exp., [0, 20] ps) | post hoc slow phase κ (plateau removed, [1, 10] ps) | Δκ slow vs no FR [95 %] | plateau |ā₁| | ∫E₄ | ΔI TV₂₄ [0, 20] |
|---|---|---|---|---|---|---|---|
| O_B0 | 0 | 0.093 | 0.184 | | 0.055 | 0.409 | |
| O_B1 | 0.05 | 0.102 | 0.216 | +0.032 [+0.026, +0.039] | 0.044 | 0.341 | −9.5 % [−9.9, −8.5] 16/16 |
| O_B2 | 0.15 | 0.101 | 0.307 | +0.123 [+0.102, +0.145] | 0.038 | 0.260 | −20.1 % [−21.6, −19.0] 16/16 |

* Under a correct bias FR does accelerate the marginal. The FR arms follow the no-FR curve times e^{−λt} for the first
  several picoseconds (ratio of |ā₁| to no FR at 1 / 2 / 3 ps: 0.973 / 0.944 / 0.914 at 0.05, 0.908 / 0.821 / 0.744 at
  0.15; e^{−λt} = 0.951 / 0.905 / 0.861 and 0.861 / 0.741 / 0.638), and FR adds 0.6–0.8 λ to the slow-phase rate.
* At the plateau the walkers sit at the equilibrium of a slightly wrong bias, and FR lowers it only by the factor
  κ/(κ + λ) of §3: plateau ratios 0.81 and 0.70, which imply κ = 0.21 and 0.34 ps⁻¹, consistent with the slow phase.
* A higher rate flattens more (∫E₄ 0.41 → 0.34 → 0.26). Under a fixed bias the FR step has no intrinsic cost to the
  marginal at 0.15 ps⁻¹; the adaptive harm at that rate must come through the learned bias.
* Prereg verdicts: PB1 fails (κ₁ = 0.093, prior was > 0.2); PB2 fails in its rate form (Δκ₁ = +0.009 for both rates:
  the single-exponential fit over [0, 20] ps is dominated by the two-phase shape and the plateau), holds in its ratio
  form (all six ratios inside [e^{−2λt}, e^{−λt/2}]); PB3 holds; D1 fired (replay built, A1); the stride rule did not
  fire.

**Init A (C7eq start).** TV₂₄ at 5 ps 0.065 (PA1 holds). FR lowers ΔI TV₂₄ [0.5, 10] by −4.2 % [−4.9, −3.7] (0.05) and
−11.5 % [−12.2, −9.8] (0.15), 16/16 (PA2 holds). Plateau |ā₁| 0.045 / 0.042 / 0.038. The κ columns of the scoreboard
are not meaningful for init A (several modes start large and the slow mode is not isolated).

### 8.2 Adaptive ABF ± FR, cumulative vs 10 ps forgetting (L; jobs 26442026–28, 2026-12-09 09:57–11:15 UTC)

| arm | I_F | e_F(100) | I_F^u | TV₂₄ I[5,25] | TV₂₄ I[30,60] | TV₂₄ I[60,100] | E_bias I[30,60] | E_relax I[30,60] | ESS min |
|---|---|---|---|---|---|---|---|---|---|
| L_abf (cumulative) | 93.5 | 0.288 | 158.2 | 9.04 | 2.49 | 2.25 | 2.49 | 2.34 | 1.00 |
| L_fr (cumulative) | 82.8 | 0.222 | 173.8 | 8.48 | 3.04 | 2.39 | 3.52 | 1.64 | 0.79 |
| L_abf_m10 (τ = 10 ps) | 75.8 | 0.137 | 138.1 | 6.84 | 2.07 | 1.73 | 1.99 | 1.86 | 1.00 |
| L_fr_m10 (τ = 10 ps) | 69.0 | 0.133 | 133.5 | 6.62 | 1.36 | 1.69 | 1.46 | 1.70 | 0.78 |

| contrast | ΔI_F | Δe_F(100) | ΔI_F^u | ΔI TV₂₄ [5,25] | ΔI TV₂₄ [30,60] | ΔI TV₂₄ [1,100] | ΔE_bias [30,60] | ΔE_relax [30,60] |
|---|---|---|---|---|---|---|---|---|
| L_fr vs L_abf | −12.7 % [−15.2, −10.5] 16/16 | −24.2 % 15/16 | +8.7 % 0/16 | −6.5 % 16/16 | **+22.1 % [+15.4, +27.6] 0/16** | +0.5 % [−1.1, +1.4] | +41.1 % 0/16 | −30.5 % 16/16 |
| L_abf_m10 vs L_abf | −18.8 % 16/16 | −51.2 % 16/16 | −12.9 % 16/16 | −24.6 % 16/16 | −19.6 % 16/16 | −23.7 % 16/16 | −20.8 % 16/16 | −21.1 % 16/16 |
| L_fr_m10 vs L_abf_m10 | −10.2 % [−11.3, −7.5] 16/16 | −4.1 % [−15.8, +1.3] 9/16 | −3.3 % 13/16 | −3.5 % 15/16 | **−34.6 % [−35.8, −30.4] 16/16** | −7.4 % [−8.3, −6.4] 16/16 | −25.2 % 15/16 | −9.6 % 15/16 |
| L_fr_m10 vs L_abf | −26.8 % 16/16 | −52.7 % 16/16 | −16.0 % 16/16 | −27.2 % 16/16 | −45.4 % 16/16 | −29.1 % 16/16 | −41.5 % 16/16 | −28.4 % 16/16 |

* **PL0 holds** (replication on NSCC A100s of Stage C block A: −12.7 % and +22.1 %, against −12.0 % and +26.3 %).
* **PL1 holds.** Over 30–60 ps the walkers' lag cancels part of the bias error in ABF (2⟨r, b⟩ < 0). FR's bias
  equilibrium is further from uniform (‖b‖² 0.026 vs 0.012) and its walkers are closer to it (‖r‖² 0.018 vs 0.024).
* **PL2 holds: with a 10 ps memory, FR makes the marginal converge faster** (TV over 30–60 ps −35 %, over the whole run
  −7 %, 16/16). FR's bias equilibrium is now *closer* to uniform than ABF's (E_bias −25 %), the reverse of the
  cumulative case (+41 %).
* **PL3 fails, in the favourable direction.** Forgetting does not cost accuracy at 100 ps: it halves ABF's endpoint
  error (0.288 → 0.137) and lowers FR's from 0.222 to 0.133. The cumulative estimator's memory of the 0–10 ps flood is
  the largest error in φ-ABF itself.
* **Success rule met (τ = 10 ps).** PL2, ΔI_F vs cumulative ABF −26.8 % (≤ +5 %), ancestor ESS 0.78 K.
* FR's added value on top of forgetting: −10.2 % on I_F, endpoint not resolved (−4.1 %, 9/16). FR's uniform-weight
  penalty (+8.7 % cumulative) is gone (−3.3 %).

**τ = 20 ps (jobs 26442497 / 26442498, 10:45–11:47 UTC; first attempt failed on the YAML typo).** The same picture:

| contrast | ΔI_F | Δe_F(100) | ΔI_F^u | ΔI TV₂₄ [30,60] | ΔI TV₂₄ [1,100] | ΔE_bias [30,60] |
|---|---|---|---|---|---|---|
| L_abf_m20 vs L_abf | −14.0 % 16/16 | −52.3 % 16/16 | −9.5 % 16/16 | −21.1 % 15/16 | −15.5 % 16/16 | +0.7 % 8/16 |
| L_fr_m20 vs L_abf_m20 | −12.0 % [−17.3, −9.6] 16/16 | +4.1 % [−0.6, +13.8] 4/16 | −1.0 % 11/16 | **−24.1 % [−30.9, −22.2] 16/16** | −7.1 % 16/16 | −41.4 % 16/16 |
| L_fr_m20 vs L_abf | −24.5 % 16/16 | −47.6 % 16/16 | −11.0 % 16/16 | −40.5 % 16/16 | −21.9 % 16/16 | −43.3 % 16/16 |

PL2 holds, PL3 fails (e_F(100) 0.151 vs cumulative FR 0.222), success rule met (ESS 0.80 K). The longer memory gives a
slightly worse I_F than τ = 10 for both arms; the endpoint of FR is not resolved from ABF's at either memory.

### 8.3 Prescribed-bias replay (amendment A1; jobs 26442486–91, 26443201, 2026-12-09 10:45–13:23 UTC)

Donors D_abf / D_fr are L_abf / L_fr re-run with the applied-field recorder; each replay arm feels a donor's recorded
field (held for 0.01 ps between records) and its estimator only watches. e_F of a replay arm is that passive estimate.

| arm | applied bias | FR | I_F | e_F(100) | I_F^u | TV₂₄ I[5,25] | TV₂₄ I[30,60] | TV₂₄ I[60,100] | E_bias I[30,60] | E_relax I[30,60] |
|---|---|---|---|---|---|---|---|---|---|---|
| D_abf | own | no | 94.6 | 0.295 | 158.4 | 9.06 | 2.56 | 2.24 | 2.51 | 2.40 |
| D_fr | own | yes | 82.8 | 0.213 | 173.8 | 8.51 | 3.08 | 2.32 | 3.54 | 1.64 |
| P00 | D_abf's | no | 92.8 | 0.295 | 158.8 | 8.98 | 2.47 | 2.23 | 2.51 | 2.39 |
| P01 | D_abf's | yes | 84.9 | 0.258 | 166.7 | 7.90 | 2.10 | 2.10 | 2.51 | 1.91 |
| P10 | D_fr's | no | 91.8 | 0.285 | 162.6 | 9.52 | 4.29 | 2.74 | 3.54 | 2.09 |
| P11 | D_fr's | yes | 82.7 | 0.212 | 173.8 | 8.43 | 3.02 | 2.32 | 3.54 | 1.63 |

| contrast | what it isolates | ΔI TV₂₄ [5,25] | ΔI TV₂₄ [30,60] | ΔI TV₂₄ [1,100] | ΔI_F | Δe_F(100) | ΔI_F^u |
|---|---|---|---|---|---|---|---|
| P00 vs D_abf | replay validation | −0.5 % | −2.4 % | −0.7 % [−1.1, +0.0] | −0.2 % [−1.4, +0.5] | −0.3 % | +0.2 % |
| P11 vs D_fr | replay validation | −1.1 % | −0.8 % | −1.0 % [−1.5, +0.0] | −0.5 % [−1.6, +0.0] | −1.9 % | +0.4 % |
| P01 vs P00 | FR, ABF's bias history | −12.1 % 16/16 | **−14.2 % [−15.5, −13.3] 16/16** | −11.3 % 16/16 | −9.3 % 16/16 | −12.5 % 16/16 | +4.2 % 0/16 |
| P11 vs P10 | FR, FR's bias history | −11.4 % 16/16 | **−28.5 % [−30.4, −26.2] 16/16** | −14.9 % 16/16 | −9.7 % 16/16 | −25.2 % 16/16 | +6.8 % 0/16 |
| P10 vs P00 | FR's bias history, no FR | +6.1 % 1/16 | **+77.8 % [+60.2, +81.2] 0/16** | +18.3 % 0/16 | −3.2 % 12/16 | −3.2 % 10/16 | +1.4 % 4/16 |
| P11 vs P00 | both (= the normal comparison) | −6.1 % 16/16 | +23.1 % [+14.5, +31.4] 0/16 | −0.1 % | −12.9 % 16/16 | −28.3 % 16/16 | +9.1 % 0/16 |

* **R0 holds** for both validations (within 1 % on TV and I_F; identical E_bias by construction).
* **R1–R4 hold.** Under a fixed bias history FR flattens the marginal in every window (−11 to −15 % over the whole run,
  16/16). The bias history FR's feedback produces, applied without FR, makes the marginal 78 % less flat over 30–60 ps.
  The normal comparison (+23 %) is the sum of a large harmful bias-history effect and a smaller helpful direct effect.
* **Where FR's free-energy gain comes from.** Under the same bias, FR's samples alone give −9 % on I_F (−12 to −25 % at
  100 ps); the bias-history change adds −3 %. Most of the gain is the samples, not the feedback.
* **Cancellation.** The cross term 2⟨r, b⟩ over 30–60 ps is negative in every arm except P10 (+0.003): ABF-only walkers
  under FR's bias history lag in the direction that adds to the bias error instead of cancelling it, which is why the
  marginal penalty (+78 %) exceeds the change of the bias equilibrium itself (+46 %).
* **Where the uniform-weight penalty comes from.** Also mostly the samples (+4.2 % and +6.8 % under the same bias,
  +1.4 % from the history): FR's walkers leave the island quickly, so its later barrier samples do not cancel the
  0–10 ps transient that the cumulative estimator keeps.

## 9. Answer

**Is it the FR step?** No.
* One step contracts the marginal as the exact Fisher-Rao solution says (−2.0 / −2.3 % of the TV per step against
  2.5 %), and the stride is immaterial: with the measured slow-mode rate, FR every 0.5 ps removes 34.3 % of a
  bias-induced deviation against 35.1 % for continuous FR.
* Under the exact bias FR accelerates the marginal as the linear model predicts: the slow mode of the φ marginal
  (κ ≈ 0.18 ps⁻¹, the transfer between the φ > 0 island and the rest) speeds up by 0.6–0.8 λ, the integrated TV falls
  by 9.5 % at 0.05 ps⁻¹ and 20 % at 0.15 ps⁻¹, and a higher rate flattens more (§8.1).
* Under a fixed (replayed) adaptive bias history FR flattens the marginal at every stage of the run (§8.3).

**Why ABF + FR's marginal is still not flatter.** The bias FR's walkers teach the cumulative estimator is less uniform.
The 0–10 ps flood leaves ±12 kJ/mol errors at the two barriers around the φ > 0 island. ABF's walkers lag their bias
while they drain the island, and their later barrier samples are biased in the direction that cancels that error. FR
drains the island directly, so its later samples are nearly unbiased and the error only dilutes as 1/t. The bias
history this produces, replayed without FR, makes the marginal 78 % less flat over 30–60 ps; FR's direct action
(−14 to −29 %) recovers only part of it, leaving +23 % (§8.3). The same unbiased barrier samples give FR's
uniform-weight penalty (+8 %), while FR's equilibrium-weighted gain (−12 % I_F) comes mostly from its better samples
in C5 and the shoulder (−9 % under an identical bias).

**What fixes it.** A responsive estimator. With exponential forgetting (memory 10 or 20 ps) FR's marginal converges
faster than ABF's (TV over 30–60 ps −35 % / −24 %, whole run −7 %, 16/16), its bias equilibrium is the more uniform
one, its uniform-weight penalty disappears, and FR still lowers the integrated free-energy error by 10–12 %. Forgetting
also halves plain ABF's error at 100 ps (0.288 → 0.137 kJ/mol). ABF + FR with a 10 ps memory against the original
cumulative ABF: I_F −27 %, e_F(100) −53 %, marginal TV −29 %, all 16/16 (§8.2).

**Corrections to what this session said before the study.**
* κ ≈ 2.6 ps⁻¹ from the 73 % give-back was not a measurement; the slow marginal mode under the exact bias is 0.18 ps⁻¹.
* "A correct bias leaves at most a ~5 ps process for FR to accelerate" was wrong: init A hid a slow mode that init B
  exposes, and FR accelerates it.
* "A stronger FR step pins the walkers closer to the bias equilibrium" was wrong as a statement about the step; under a
  fixed bias a higher rate flattens more. The harm of high rates in the adaptive runs goes through the learned bias.
* "The oracle run already answered the frozen-bias question" overstated it; O and the replay were needed.

**Limits.** One system, one block of 16 seeds, 100 ps, one FR rate in the adaptive arms. The forgetting arms' e_F
flattens at 0.13–0.15 kJ/mol after ~50 ps. This is not per-seed variance: the PMF averaged over the 16 seeds has the
same error (0.13–0.15; likewise 0.29 / 0.22 for the cumulative arms at 100 ps), so it is an offset shared by every seed,
and it lies below the reference's own noise level (median e_F 0.20 kJ/mol between bootstrap replicates of the
reference, `reference_1d.json`). Those arms are at the resolution of the reference, so whether a cumulative estimator
or a memory growing with time would end lower cannot be decided against it. The BAOAB time-step refinement was not
run. The exact-bias arms carry the same ~0.2 kJ/mol reference error (the plateau of §8.1).
