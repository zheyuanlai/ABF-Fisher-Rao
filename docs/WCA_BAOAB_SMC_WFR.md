# WCA dimer under BAOAB: ABF vs ABF + birth-death Fisher-Rao vs ABF + SMC-WFR

*2026-12-04. Preregistrations `configs/wca_baoab/validation_prereg.json` (time step) and
`configs/wca_baoab/campaign_prereg.json` (three-arm comparison), both frozen before the runs they govern.
Engine `src/wca_baoab_numba.py`, tests `tests/test_wca_baoab_numba.py` (10 pass), runners and analyzers in
`scripts/wca_baoab/`, outputs in `results/wca_baoab/`. CPU only (numba), about 90 core-hours.*

## 1. Result

* **The requested step is valid.** BAOAB with friction 1 at dt = 0.01 reproduces the exact Gibbs free energy
  of the WCA dimer to 0.002 kT (upper bound 0.004 kT), on both the density and the mean-force route, with and
  without a flattening bias. Gate: ADMISSIBLE. dt = 0.02 fails (one of 64 runs blows up).
* **BAOAB does not make the WCA dimer a positive example.** At the accepted Fisher-Rao schedule both selection
  schemes are **harmful** against ABF, on every seed:

  | K | contrast | integrated error I_F | final error e_F(T) |
  |---|---|---|---|
  | 256 | birth-death vs ABF | +42.0 % [+35.2, +45.4] (0/32) | +612 % [+463, +703] (0/32) |
  | 256 | SMC-WFR vs ABF | +44.5 % [+39.0, +49.6] (0/32) | +659 % [+479, +692] (0/32) |
  | 1024 | birth-death vs ABF | +44.3 % [+41.5, +48.3] (0/32) | +822 % [+712, +988] (0/32) |
  | 1024 | SMC-WFR vs ABF | +48.0 % [+46.3, +51.9] (0/32) | +875 % [+770, +1052] (0/32) |

* **The two selection schemes behave alike.** SMC-WFR vs birth-death on I_F: +0.0 % [-2.6, +5.9] at K = 256 and
  +2.5 % [-0.2, +4.9] at K = 1024 (inside the frozen ±10 % margin).
* **The harm is a stationary tilt, not noise.** With Fisher-Rao on, the estimate stops improving at
  e_F ≈ 0.09 kT while ABF goes on to 0.012 kT. The tilt has the same size at K = 256 and 1024, at dt = 0.01,
  0.005 and 0.0025, and with or without momentum refresh of the clones. It grows with the Fisher-Rao rate and
  disappears when Fisher-Rao is switched off.
* **One schedule survives the fresh-seed confirmation, but only before production.** Birth-death Fisher-Rao
  applied during the 20 t.u. warm-up and then stopped lowers I_F by 10.4 % [-13.7, -5.9] (25/32). The whole gain
  lies before the estimator reset at t = 20; after the reset the arms are not separated
  (-1.5 % [-19.5, +5.9]), nor is the final error (-6.7 % [-31.6, +32.3]).
* ABF alone under BAOAB at dt = 0.01 reaches a final error of 0.012 to 0.017 kT (K = 256, T = 240) with 80 times
  fewer force evaluations than the validated overdamped step dt = 0.000125 needs for 0.0095 kT.

## 2. Setup

Cell: the accepted WCA-dimer cell on the intended potential (100 particles, box 15 × 15, WCA σ = ε = 1, dimer
double well h = 2, w = 2, β = 1). CV z = (r - r_c)/(2w), ABF domain [-0.2, 1.2] with 160 histogram bins, bias
clamp ±40, harmonic wall 80 outside the domain. No force clip, no distance clamp, no sample clip.

Dynamics: BAOAB, unit masses, friction γ = 1, dt = 0.01 (the step of the original benchmark input
`WCA_dimer/input/input_file_ABF`), one force evaluation per step.

One step of every arm, in the order of the ABF-SMC-WFR algorithm (propagate, update, reweight, resample):

1. force, CV and local mean force of the propagated walkers; deposit into (M_j, C_j);
2. at a Fisher-Rao opportunity (every 0.01 t.u.; from t = 40 at rate 0.1 in the accepted schedule), selection
   on the deposited state;
3. bias = ramp(t) × clamp(M_j / C_j) of the walker's own bin, then B-A-O-A.

| arm | selection |
|---|---|
| ABF | none |
| ABF + birth-death (`bd`) | the accepted law `wca_numba.fr_uniform_event`: KDE of bandwidth 0.07, uniform target, score clip 2, at most ⌊0.02 K⌋ events per opportunity |
| ABF + SMC-WFR (`smc`) | 20 FR bins on the domain, α = exp(-rate × 0.01), weights w_k ∝ H_{b_k}^(α-1), grouped systematic resampling (as on the gateway, `docs/GATEWAY_SMC_WFR.md`) |

A clone copies the full phase-space point (q, p). All arms of a seed share the initial state and the O-step
noise of every slot. The reported estimator is reset at t = 20 (accepted protocol). Read-out: the accepted one
(`wca_numba.score_accumulators`): e_F is the L2 error of the aligned free energy on z ∈ [-0.1, 1.1] against the
exact Metropolis reference (64 chains × 3e7 sweeps, noise 0.0007 kT), I_F its time integral over [0, 240].
I_post is the integral over [20, 240], after the reset. Statistics: per-seed paired % change, median, 95 %
bootstrap CI of the median, wins. No sham / matched-turnover arm is run.

Engine checks: the physical force is bitwise the validated `wca_validation.energy_force`; a zero-bias arm
equals the validated BAOAB chain to 1e-7 over 150 steps; arms do not influence each other; at γ = 0 a clone
and its parent stay bitwise identical; momentum refresh keeps the Maxwellian. The diagnostics added after the
primary block (Section 5) are bit-inert: a rerun of primary seed 6100 with the extended engine is bitwise
identical to the stored run.

## 3. Time-step validation (frozen gate, independent of any ABF / FR outcome)

Frozen-bias arms of the production code path, 64 seeds × 16 replicas × 10 000 t.u. per dt after a 100 t.u.
burn-in. `unbiased`: the physical dynamics. `flat`: bias = the exact mean force per bin, so every bin of the
window is sampled. D is the debiased RMS distance to the exact profile, in kT, with its 95 % upper bound.

| dt | arm | D, density route | D, mean-force route | gate |
|---|---|---|---|---|
| 0.02 | unbiased | 0.0008 [0.0041] | 0.0037 [0.0064] | **FAIL**: one of 64 runs produces non-finite values |
| 0.02 | flat | 0.0000 [0.0028] | 0.0006 [0.0028] | |
| **0.01** | unbiased | 0.0000 [0.0031] | 0.0000 [0.0024] | **ADMISSIBLE** |
| **0.01** | flat | 0.0019 [0.0041] | 0.0014 [0.0033] | |
| 0.005 | unbiased | 0.0000 [0.0035] | 0.0005 [0.0037] | ADMISSIBLE |
| 0.005 | flat | 0.0000 [0.0026] | 0.0000 [0.0028] | |

Gate (the 2026-10-09 thresholds): ADMISSIBLE needs D ≤ 0.005 and upper bound ≤ 0.0075 on both routes of both
arms and no non-finite value. Secondary checks at dt = 0.01: ⟨U⟩ = 11.1041 ± 0.0005 (exact 11.0981;
11.0979 at dt = 0.005), P(z > 0.5) = 0.7063 ± 0.0010 (0.70525),
ΔF_wells = -0.9650 ± 0.0052 (-0.9673), ⟨p²⟩ = 0.9984, kurtosis 3.000.

By the frozen rule the campaign runs at dt = 0.01 and no replication at a smaller step is required.

![validation](../results/wca_baoab/figures/fig_baoab_timestep_validation_g1.png)

## 4. Primary comparison (preregistered)

T = 240, accepted schedule, 32 fresh seeds per block (6100-6131 and 6300-6331). Medians:

| K | arm | I_F | I_post | e_F(T) | own e_F′(T) | replaced walkers | min windowed ESS/K |
|---|---|---|---|---|---|---|---|
| 256 | ABF | 31.57 | 10.15 | 0.0123 | 0.284 | 0 | |
| 256 | birth-death | 44.65 | 23.53 | 0.0918 | 0.397 | 706 | 0.713 |
| 256 | SMC-WFR | 44.58 | 24.21 | 0.0969 | 0.416 | 990 | 0.660 |
| 1024 | ABF | 30.72 | 8.00 | 0.0094 | 0.178 | 0 | |
| 1024 | birth-death | 43.46 | 21.34 | 0.0841 | 0.311 | 2637 | 0.730 |
| 1024 | SMC-WFR | 45.68 | 22.85 | 0.0913 | 0.339 | 3572 | 0.693 |

| K | contrast | I_F | I_post | e_F(T) | verdict I_F / e_F(T) |
|---|---|---|---|---|---|
| 256 | birth-death vs ABF | +42.0 % [+35.2, +45.4] (0/32) | +133 % [+115, +155] | +612 % [+463, +703] | HARMFUL / HARMFUL |
| 256 | SMC-WFR vs ABF | +44.5 % [+39.0, +49.6] (0/32) | +144 % [+121, +167] | +659 % [+479, +692] | HARMFUL / HARMFUL |
| 256 | SMC-WFR vs birth-death | +0.0 % [-2.6, +5.9] (16/32) | -0.0 % [-5.2, +11.0] | +3.9 % [-1.1, +15.2] | EQUIVALENT / EQUIVALENT |
| 1024 | birth-death vs ABF | +44.3 % [+41.5, +48.3] (0/32) | +178 % [+163, +185] | +822 % [+712, +988] | HARMFUL / HARMFUL |
| 1024 | SMC-WFR vs ABF | +48.0 % [+46.3, +51.9] (0/32) | +182 % [+172, +204] | +875 % [+770, +1052] | HARMFUL / HARMFUL |
| 1024 | SMC-WFR vs birth-death | +2.5 % [-0.2, +4.9] (11/32) | +5.0 % [-0.4, +9.4] | +6.8 % [+3.6, +15.7] | EQUIVALENT / SMC WORSE |

Frozen rules: **R1** (a scheme WORKS iff beneficial on I_F and not harmful on e_F(T) and I_post): fails for both
schemes at both populations. **R2**: the schemes are equivalent on I_F; at K = 1024 SMC-WFR is slightly worse
on the final error.

Pooled long-run limits (final accumulators of the 32 seeds pooled, D to the exact profile in kT):

| K | ABF | birth-death | SMC-WFR | tilt of birth-death vs ABF | tilt of SMC-WFR vs ABF |
|---|---|---|---|---|---|
| 256 | 0.0026 [0.0066] | 0.0888 | 0.0952 | 0.0923 [0.0975] | 0.0987 [0.1037] |
| 1024 | 0.0051 [0.0070] | 0.0863 | 0.0939 | 0.0914 [0.0947] | 0.0991 [0.1028] |

![primary](../results/wca_baoab/figures/fig_convergence_primary_g1_K256.png)

Predictions written before the runs: P1 (birth-death not beneficial) held, it is harmful. P2 (schemes within
±10 % on I_F) held. P3 (FR limits tilted by more than ABF's own distance to exact) held, 0.09 against 0.003.
P4 (an early start gains only before the reset) held, Section 6. P5 (momentum refresh makes no resolvable
difference) held for the accepted start (+2.5 % [-4.5, +7.7]); with start 0 the interval is slightly wider
than the margin (-3.2 % [-12.0, +10.6]). P6 (K = 1024 does not turn the verdict) held.

## 5. Why Fisher-Rao hurts here (exploratory diagnostics, run after the primary block was read)

With Fisher-Rao on, the estimated free energy of the stretched side is raised: F(1.1) - F(0) is too large by
0.28 kT (birth-death) and 0.33 kT (SMC-WFR). The sampled mean force is shifted by +0.32 and +0.38 kT per unit
z on z ∈ [0.3, 1.1] and not at all on z ∈ [-0.1, 0.2] (-0.02 ± 0.02). z = 0.2 is r = 1.92 σ, the separation
from which a solvent particle fits between the two dimer atoms.

What the tilt does not depend on (tilt = D between the FR and ABF pooled limits, kT, birth-death / SMC-WFR):

| varied | tilt |
|---|---|
| population | K 256: 0.092 / 0.099; K 1024: 0.091 / 0.099 |
| time step (32 seeds at dt 0.01, 16 at the others) | dt 0.01: 0.092 / 0.099; dt 0.005: 0.100 / 0.105; dt 0.0025: 0.091 / 0.100 |
| momentum of the clone | copied: 0.096; refreshed: 0.101 (SMC-WFR, calibration seeds) |
| selection scheme | birth-death and SMC-WFR agree within 10 % everywhere |

What it does depend on:

| varied | tilt |
|---|---|
| Fisher-Rao rate (from t = 40) | 0.1: 0.088 / 0.096; 0.3: 0.153 / 0.161; 1.0: 0.211 / 0.206 |
| Fisher-Rao switched off at t = 20 | 0.000 to 0.007 in the second half of the run |
| friction (second half) | γ 0.1: 0.080 / 0.089; γ 1: 0.083 / 0.093; γ 10: 0.186 / 0.182 |
| ABF feedback | adaptive bias: 0.086 / 0.092; frozen exact bias (open loop): 0.014 / 0.018 |
| selection beyond the walls | accepted: 0.083 / 0.093; walkers outside the domain left alone: 0.030 / 0.035 |

Where the selection acts (second half of the runs, `results/wca_baoab/openloop_g1/tilt.md`,
`results/wca_baoab/inside_g1/tilt.md`):

* Under ABF the walkers are not uniform on the Fisher-Rao domain. 4.5 % of the walker-time is spent beyond
  the left wall and 11 % beyond the right wall (the edge bin's bias is applied outside the domain, where only
  the harmonic wall holds the walkers), and inside the domain the occupation rises by about 20 % from the
  compact to the stretched side.
* The uniform target reads both as excess. 55 % (birth-death) and 58 % (SMC-WFR) of all deaths are of walkers
  beyond the walls, 45 to 48 % beyond the right one, although only 15 % of the walkers are there. Clones are
  taken from the interior: the net birth rate is +0.02 per walker per t.u. in the interior and -0.05 to -0.08
  in the last 0.1 of the domain.
* Leaving the walkers outside the domain alone (`inside_only`) removes these deaths, cuts the tilt by about
  two thirds and the harm on I_F from +41 % / +42 % to +11.5 % [+4.5, +21.0] / +15.0 % [+12.2, +27.7]. It is
  still harmful. What remains is births on the compact side and deaths on the stretched side inside the domain.
* On top of a frozen exact bias the same selection gives a five to six times smaller tilt. There the pile beyond the
  right wall is 5 % instead of 11 %, and the shift of the sampled force is not fed back into the bias.

![tilt](../results/wca_baoab/figures/fig_tilt_inside_g1.png)

Reading. Fisher-Rao towards a uniform marginal keeps removing walkers from the stretched end and replaces them
by copies from elsewhere. Walkers with a recent history at large separation are then under-represented at
every z > 0.2, the conditional law of the solvent given z is no longer the Gibbs one, and ABF averages its
mean force over that law. The tilt is a mean-field property of the scheme (same at K = 256 and 1024), set by
the selection rate against the relaxation of the solvent (larger at γ = 10, where everything relaxes more
slowly). That the hidden variable is the solvent between the two dimer atoms is inferred from where the tilt
sits; it was not measured.

## 6. Schedules: calibration and fresh-seed confirmation

Calibration (exploratory, 16 seeds 6000-6015, K = 256): 19 Fisher-Rao arms, {birth-death, SMC-WFR} × start
{40, 0} × rate {0.1, 0.3, 1.0}, 10 and 40 FR bins, stop at t = 20, momentum refresh.

| arm family | I_F vs ABF (median) | reading |
|---|---|---|
| continuous, start 40, rate 0.1 / 0.3 / 1.0 | +35 % / +64 to +67 % / +93 to +96 % | harmful, more so at higher rate |
| continuous, start 0, rate 0.1 / 0.3 / 1.0 | +51 to +52 % / +79 to +84 % / +115 to +117 % | an early start is worse |
| SMC-WFR with 10 / 40 FR bins | +33.7 % / +44.8 % | no useful dependence |
| momentum refresh (SMC-WFR, start 40 / 0) | +37.2 % / +41.7 % | no resolvable effect |
| start 0, **stop at t = 20**: birth-death 0.1, SMC-WFR 0.1, SMC-WFR 1.0 | -16.4 % / -16.1 % / -22.2 % | candidates |

Frozen selection rule R3 (lowest median I_F change per scheme, plus the lowest-I_post arm where it differs;
`results/wca_baoab/calib_g1/selection.json`) picked the three stop-at-20 arms. Confirmation on 32 fresh seeds
6200-6231:

| arm | I_F | I_post (after the reset) | e_F(T) | rule R3 |
|---|---|---|---|---|
| birth-death, rate 0.1, t ∈ [0, 20) | **-10.4 % [-13.7, -5.9]** (25/32) | -1.5 % [-19.5, +5.9] (17/32) | -6.7 % [-31.6, +32.3] | CONFIRMED |
| SMC-WFR, rate 1.0, t ∈ [0, 20) | -22.6 % [-27.1, -17.2] (32/32) | **+14.9 % [+2.9, +32.4]** (10/32) | +11.2 % [-12.7, +51.9] | not confirmed (harmful after the reset) |
| SMC-WFR, rate 0.1, t ∈ [0, 20) (secondary) | -10.1 % [-16.3, -6.1] (26/32) | +2.9 % [-17.4, +9.9] (15/32) | +1.6 % [-24.3, +27.6] | meets the rule |

Fisher-Rao during the warm-up spreads the walkers sooner, so the warm-up estimate is better, and stopping it
before production avoids the tilt (0.000 to 0.007 kT in the second half). The production estimate, the one that
would be reported, is not improved: I_post and e_F(T) are unresolved, and the post-reset gains of the
calibration (-24 % and -31 % for the birth-death arm) did not replicate. The Fisher-Rao arms had 19
configurations to choose from, the ABF protocol was not tuned.

## 7. Friction ladder (exploratory, 16 seeds each, K = 256)

| γ | ABF e_F(T) | birth-death vs ABF, I_F | SMC-WFR vs ABF, I_F | rate 1.0 (bd / smc) | walkers outside left alone (bd / smc) |
|---|---|---|---|---|---|
| 0.1 | 0.0188 | +23.1 % [+21.3, +26.8] (0/16) | +22.5 % [+19.8, +34.5] (0/16) | +110 % / +107 % | +7.5 % [-1.2, +16.7] / +7.4 % [+1.9, +11.2] |
| 1 | 0.0123 | +42.0 % (Section 4) | +44.5 % | +96 % / +93 % (calibration) | +11.5 % / +15.0 % (Section 5) |
| 10 | 0.104 | +16.4 % [+14.3, +18.8] (0/16) | +14.4 % [+9.7, +17.6] (0/16) | +23.7 % / +21.2 % | +9.8 % [+6.1, +13.0] / +11.6 % [+7.3, +14.8] |

Fisher-Rao is harmful at every friction. At γ = 10 ABF itself is far from converged at T = 240 (final error
0.10 kT, pooled limit 0.11 kT from exact; its second half alone is within noise of exact) and Fisher-Rao
still does not help.

Time-step check at dt = 0.01 for these two frictions (same gate, 64 seeds): the `flat` arm, which is the
situation of the ABF and FR arms, is ADMISSIBLE at both (γ 0.1: 0.0000 [0.0017] and 0.0000 [0.0016];
γ 10: 0.0000 [0.0042] and 0.0017 [0.0049]). The `unbiased` arm is MARGINAL at γ = 0.1 (0.0040 [0.0079],
0.0039 [0.0072]) and FAILS on its density route at γ = 10 (0.0116 [0.0171]; mean-force route
0.0000 [0.0065]). By the gate, which needs both arms, dt = 0.01 is therefore not validated at γ = 0.1 and
γ = 10. The Fisher-Rao effects in this table (tilts of 0.08 to 0.19 kT) are ten times larger than these
deviations, but the ladder stays exploratory.

## 8. Against the overdamped study (`docs/numerical_validation/WCA_CONFIRMATORY.md`)

| | overdamped Euler-Maruyama, dt = 0.000125 | BAOAB, γ = 1, dt = 0.01 |
|---|---|---|
| steps for T = 240 | 1 920 000 | 24 000 |
| ABF final error, K = 256 | 0.0095 kT | 0.012 to 0.017 kT (four blocks) |
| birth-death FR vs ABF, I_F | +9.9 % [+2.3, +13.2] (4/16) | +42.0 % [+35.2, +45.4] (0/32) |
| stationary FR tilt | 0.017 kT | 0.092 kT |

The change of integrator makes ABF 80 times cheaper per unit time and the Fisher-Rao penalty larger, with the
tilt in the same place (the stretched side). Why the tilt is five times larger under the kinetic dynamics at
the same Fisher-Rao schedule was not isolated.

## 9. Limits

* One cell (a 2 kT barrier that ABF crosses within a few t.u.), one horizon T = 240, equal K and equal force
  evaluations per arm. The WCA dimer is not establishment-limited, so there was no deficit for Fisher-Rao to
  repair; the gateway (`docs/GATEWAY_SMC_WFR.md`) is the system where the same SMC-WFR code gives -32 %.
* Sections 5 and 7 are exploratory and were designed after the primary result was read. The mechanism is
  supported by interventions (rate, stop, walls, open loop) but the hidden solvent variable is not measured.
* ABF's own pooled limit over [20, 240] sits 0.000 to 0.009 kT from exact across the blocks (noise 0.002 to
  0.005), at the edge of the 0.005 kT gate; the frozen-bias validation shows this is not a time-step error.
* The confirmed warm-up gain is measured on I_F, which integrates the warm-up interval where the error is of
  order 1 kT. It is not a gain of the production estimate.

## 10. Reproduce

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_wca_baoab_numba.py -q
python scripts/wca_baoab/run_validation.py --workers 64
python scripts/wca_baoab/analyze_validation.py
python scripts/wca_baoab/run_arms.py --block primary_g1_K256 --workers 32
python scripts/wca_baoab/analyze_arms.py --block primary_g1_K256 --pairs smc:bd
python scripts/wca_baoab/analyze_tilt.py --block inside_g1 --pairs bd:abf,smc:abf,bd_in:abf,smc_in:abf
```

Blocks are defined in `scripts/wca_baoab/blocks.py`: `primary_g1_K256`, `primary_g1_K1024`, `calib_g1`,
`confirm_g1`, `tilt_dt0.005`, `tilt_dt0.0025`, `openloop_g1`, `inside_g1`, `fric_g0.1`, `fric_g10`. Each block
has `summary.json`, `scoreboard.md` and, where analysed, `tilt.md` under `results/wca_baoab/<block>/`. Raw
per-seed files are not tracked by git.
