# Paper campaign: experiment plan

*2026-12-13, branch `paper-campaign-20261213`. Built on the Phase 0 audit (`AUDIT.md`). This is the design. The
frozen numbers (calibrated hyperparameters, seeds, thresholds) go into `PREREGISTRATION.md` and
`configs/paper_campaign/*.yaml` before any production run is read. A change to this plan after a calibration
outcome has been read is recorded as a dated amendment at the end, never as an in-place edit.*

## 0. Questions and claim types

Scientific questions (from the brief):

* **Q1.** How does ABF-FR compare with ABF, ABF-Diffusion and ABF-Linear?
* **Q2.** When does marginal selection improve free-energy and mean-force estimation, and when does it fail?
* **Q3.** Do birth–death FR and SMC-FR give the same conclusions?
* **Q4.** Does acceleration in simulation time become acceleration in wall-clock time?

Claims are kept apart throughout (brief §6.3, §13):

* (a) a faster reaction-coordinate marginal;
* (b) better conditional mean force;
* (c) better free energy;
* (d1) acceleration at fixed replica count, (d2) at a fixed force-evaluation budget, (d3) at fixed hardware and
  wall-clock budget;
* (e) final-estimator accuracy.

Every reported number is labelled **confirmatory** (frozen configuration, fresh production seeds, predeclared
statistic) or **exploratory** (anything else).

## 1. Methods: one selection step, five score functions

All four selection methods act at the same opportunities, on the same post-move state, with the same rate schedule
g(t), and the same full-configuration cloning convention of the engine. They differ only in the per-walker death score.

Notation: p̂ is the KDE of the walkers' ξ; u = 1/|M| is the uniform density on the CV domain; r̂ = p̂/u. Positive
score means death.

| method | raw score | then | selection law |
|---|---|---|---|
| ABF | — | — | none |
| ABF-Diffusion | −a Δp̂(Z_i) / max(p̂(Z_i), ε) | empirical centring, clip, recentre (3 passes: the PR #8 code) | the engine's birth–death law |
| ABF-Linear | r̂(Z_i) − 1 | **exactly the engine's FR pipeline with log r̂ replaced by r̂ − 1** (see below) | the engine's birth–death law |
| ABF-FR | log r̂(Z_i) | the engine's accepted pipeline, unchanged | the engine's birth–death law |
| ABF-SMC-FR | w_i ∝ H_{b_i}^{α−1}, α = exp(−g(t)τ) | none (no KDE, clip or cap) | grouped systematic resampling |

**Centring conventions per engine (deliberate, recorded).**

* LTA, alanine FR: centred over the walkers, 3 × (clip, recentre). Linear uses the same.
* Gateway FR (accepted law): KL-centred, S = log r̂ − ∫p̂ log r̂, clipped at ±3, **not** empirically recentred. Its
  pool law balances deaths and clones itself.
  * Linear in the gateway uses the same structure: S = (r̂ − 1) − ∫p̂ (r̂ − 1), clipped at ±3, not recentred. FR and
    Linear then differ only in the function of r̂.
  * B2 (`meta_engine.fr_step`) has the same convention: KL-centred, clipped at ±2, not recentred, with one death
    replaced by one clone drawn ∝ S⁻. (Corrected 2026-12-13 while porting the engine. The first version of this plan
    grouped B2 with LTA and alanine.) Linear in B2: (r̂ − 1) − χ²(p̂ ‖ u), clipped, not recentred.
  * The engine records the realised mean score of every selection arm at every opportunity, so the size of the
    non-recentred mean is measured, not assumed.
  * Validation test 4 ("centred scores sum to zero") applies to the empirically centred pipelines only; the accepted
    gateway FR is not altered to pass it.
* Diffusion keeps the PR #8 code (empirically centred) in every engine.
* **Open until the Phase 2 smoke (gateway and B2 Linear).** Without recentring, the gateway Linear score had a
  residual mean of +1.36 per opportunity at clip 3, with ~25 % of walkers near the clip (N 64, active rate). The
  gateway pool law refills surplus deaths with uniform survivor copies, or displaces survivors with surplus clones.
  The engines now record, per arm, the residual mean score and Σ|kd − kc| (pool-law replacements not chosen by
  score). At production settings (N 2048, the anchor κ and σ rungs) the smoke measures, for FR and Linear:
  * the residual mean;
  * the share of replacements that were not chosen by score.

  Decision rule, written before the numbers: if Linear's unchosen share exceeds FR's by more than 10 percentage
  points at the anchor rung, Linear in the gateway and B2 is empirically recentred (centre, 3 × (clip, recentre),
  as in LTA and alanine) and FR is left as accepted. Otherwise the mirror convention stays. The decision and its
  numbers go into `VALIDATION.md`.
  * B2 (amended 2026-12-13, before any smoke number): B2's law replaces each death by one clone drawn ∝ S⁻, so it
    has no pool-law surplus and the unchosen share is 0 there by construction for every arm. The **gateway**
    measurement therefore decides for both engines, which share the KL-centred convention. B2's residual mean score
    (FR and Linear, anchor rung) is reported next to it.

**Common clip and cap.** The clip value and event cap of each engine's accepted FR are used unchanged by FR,
Linear and Diffusion:

| benchmark | clip | cap per opportunity |
|---|---|---|
| gateway | ±3 | 8 % |
| B2 | ±2 | 2 % |
| LTA | ±2 | 2 % |
| alanine | ±2 | 5 % |

The fraction of clip-saturated walkers and of cap-bound opportunities is recorded per arm. A method whose scores
saturate the clip is labelled as such.

**KDE kernel.** The historical kernels have a wide-bandwidth defect (Phase 0 test, `AUDIT.md` addendum):

* periodic engines use a single-image wrapped Gaussian;
* the gateway uses a 4σ-truncated, once-reflected Gaussian.

At σ = 2 rad the single image gives the Laplacian score a 46 % noise fraction against 4 % for the image sum, and
biases its amplitude by +68 %. The campaign therefore adds an opt-in knob `kde_kernel = "images"`:

* periodic CVs: wrapped Gaussian summed over all images;
* the reflecting gateway / B2 intervals: the Neumann heat kernel by the method of images.

Every KDE-based arm (FR, Linear, Diffusion) of every benchmark uses it. At the historical bandwidths it differs from
the old kernel:
* periodic engines: below float64 resolution;
* gateway: in the 4σ tail, and at the wall node, whose own image the historical kernel does not double. For a
  uniform sample that is a 3.7 % density dip at the wall node at σ = 0.1. At σ = 1.35 it gives a spurious Laplacian
  score of about 2/3 of the ε = 0.1 first-mode amplitude. The walls carry ~e⁻⁴⁰ of the gateway's mass, so no
  historical gateway result is affected. The default (`"historical"`) stays bitwise unchanged, so all archived runs and tests are reproducible.

**Laplacian discretisation.** Three-point periodic (alanine 1-D, LTA) or Neumann ghost-node (gateway, B2) second
differences of p̂ on the engine's KDE grid; five-point periodic stencil on the alanine 97 × 97 torus
(Δp = ∂φφ p + ∂ψψ p). Because the image kernel is the exact heat kernel, a test checks that the score of
p = u(1 + ε φ₁) is a λ₁ ε e^{−λ₁σ²/2} φ₁ to discretisation accuracy.

**SMC-FR cells (fixed, not tuned):**

| benchmark | cells | source |
|---|---|---|
| gateway | 45 on [−1.8, 1.8] | the historical study |
| alanine φ, ψ | 24 | historical |
| alanine (φ, ψ) | 12 × 12 | historical |
| LTA | 45 | rule: ABF bins / 4, as the gateway's 180 / 4 and alanine's 97 / 4 |
| B2 | 30 | same rule, 120 / 4 |

SMC-FR uses the calibrated **nominal** FR rate γ_FR and FR's schedule (brief §2.4). It selects at the same point of
the step as birth–death (post-move). The historical gateway primary SMC arm selected before the deposit
(`arm_predep = 1`); the historical study found no difference (+0.9 % [−3.0, +5.3]), and the order is recorded.

## 2. Benchmarks (exactly six)

| ID | system, ξ | engine | N | step | horizon | selection schedule (common to all four selection methods) | reference, error |
|---|---|---|---|---|---|---|---|
| B1 | gateway, x | `gateway_ladder_numba` (+ linear, SMC, image KDE, conditional-y recorder) | 2048 | EM h 2.5e-5 | T 40 | every 0.004 t.u. from t = 0, ramp g = γ(1 − e^{−t/4}) | analytic; e_F RMS on [−1.5, 1.5] (uniform), e_F′ (floor 0.0323) |
| B2 | MSVE three-hole, x | new `src/threewell_numba.py` (from `meta_engine.py`, unchanged copy kept) | 1000 | EM h 2e-3 (validated) | T 200 | every 0.01 t.u. from t = 0, ramp τ 20 | y-quadrature; centred RMS on [−2.5, 2.5], e_F′ |
| B3 | ethane / LTA 150 K, cage-axis angle | `lta_ladder_numba` (+ linear, SMC, image KDE) | 1024 | EM h 2e-4 | 300 000 steps (60 t.u.) | every 5 steps from step 20 000 **to the end** (fixed; see §4.3) | exact MC; RMS over 180 bins, e_F′ |
| B4 | alanine, φ | `core1d_ala` (+ linear, diffusion, image KDE) | 2048 | BAOAB 1 fs | 100 ps | every 0.5 ps from 0.5 ps, no rate ramp | MBAR marginal; equilibrium-weighted and uniform; e_F′ vs exact-bias reference |
| B5 | alanine, ψ | `core1d_ala` | 2048 | same | 100 ps | same | same + hidden φ > 0 mass, transitions into φ > 0 |
| B6 | alanine, (φ, ψ) | `core2d_ala` (+ linear, diffusion, image KDE, frozen-bias mode) | 2048 | same | 100 ps | same | 2-D MBAR (8 kT mask), full 2-D e_F and vector e_F′, 1-D marginals |

**Physical settings are the validated ones and are not changed:**

* gateway: β 16, H 0.5, ω 1 → 32, s 0.1, 180 ABF bins, init_left;
* LTA: TraPPE-UA, 180 bins, warm-up and burn-in 20 000 steps;
* alanine: 97 bins per angle, adaptive histogram c_min 800, ABF ramp 5 ps, C7eq start after 20 ps thermalisation,
  periodic projection (1-D), Poisson projection (2-D), fresh Maxwell momenta for clones;
* B2: β 4, box [−3, 3] × [−2.5, 3.5] reflecting, 120 bins, "mixed" start.

**B2 initialisation.** The archived "mixed" start is primary: half the walkers in [−2.4, −0.6] × [−1.9, −0.1], half
in [0.6, 2.4] × [1.1, 2.9]. It was fixed before any FR result, and it is what the brief's legacy settings describe.
It loads the upper region at t = 0. A sensitivity block (16 fresh seeds, all five methods at their frozen
configurations) starts every walker in the left deep well, x ~ U[−1.3, −0.8], y ~ U[−0.3, 0.2].

**Alanine strong-ABF configuration.** ABF with the 10 ps ramp (`w10`) runs on all three CVs as a sixth production arm.
It is a hyperparameter of ABF, not a method, and it enters only the practical-efficiency contrasts and the wall-clock
allocation. Since 2026-12-13 it is reported in the supplementary material only (PREREGISTRATION §8 item 3).

**Alanine mean-force references (rebuilt on NSCC, method-neutral).**

* Principle: any frozen bias that depends on ξ only leaves the conditional law of the other coordinates exact. The
  histogram mean force of such a run therefore converges to the conditional mean force whatever the bias.
* φ and ψ: the 1-D engine's existing `bias_mode = "frozen"` with a Fourier-smoothed reference bias, as historically
  (`phi_oracle_c7eq` window [20, 100] ps, 16 seeds; ψ started at equilibrium, window [5, 50] ps).
* (φ, ψ): a new frozen-bias mode in the 2-D engine (method ABF only), late window, adaptive box c_min 800 on pooled
  sums, Poisson-projected.
  * The bias is the spectral gradient of a periodic potential, the smoothed and capped 2-D MBAR free energy, through
    the same operator the adaptive path uses (`ps.spectral_gradient`). It is therefore conservative; the engine
    checks the curl at start-up.
  * The reference build requires the run's force-clip fraction to be 0. A sign check must pass: the frozen run's
    `kl_uniform` falls below a zero-field run's on the same seeds. This replaces the old 2-D reference, which pooled two FR
  runs (`hu02_t5`, `hu02_t20`).
* These runs use reference-construction seeds that are never scored. Their noise (weighted RMS standard error) is
  reported as each error's floor.

## 3. Validation (Phase 2) before any calibration run

Unit and law tests, run on a compute node (the numba compile target of login and compute nodes differ):

1. Constant density → zero score (every method, every engine).
2. Linear and log scores agree to first order near uniform: ‖s_lin − s_FR‖ = O(ε²) for p = u(1 + ε φ₁).
3. Diffusion curvature sign: a local density maximum gets a positive (death) score. The exact first-mode amplitude is
   a λ₁ ε e^{−λ₁σ²/2} with the image kernel.
4. Empirically centred scores sum to zero (LTA and alanine FR / Linear / Diffusion; gateway and B2 Diffusion). The
   gateway and B2 FR / Linear mean score is reported, not tested.
5. Population size preserved by every selection step.
6. Periodic and Neumann boundary conditions: image kernels are periodic / reflect-symmetric; a mode on the boundary
   gives the analytic score.
7. Zero strength reproduces ABF bitwise (rate 0, scale 0).
8. Adding the new methods changes no existing arm bitwise. Same PBS job: the old commit's engine and the new engine,
   on the same compile target, for ABF / FR / Laplacian of gateway, LTA and B2 (meta_engine) and ABF / FR / SMC of
   alanine (statistical on the GPU: same config hash and ≤ 1e-10 relative at the first save).
9. Complete microscopic configurations are cloned:
   * gateway and B2: x, y;
   * LTA: both beads;
   * alanine: all atoms, cached force, fresh Maxwell momenta.
10. Genealogy and replacement counters equal an independent recount from the event log.
11. Systematic resampling: offspring ∈ {⌊N w⌋, ⌈N w⌉}, unbiased over draws, cells within one walker of expectation.
12. No reference leakage: the selection code imports no reference and reads no file (AST / import test).
13. Continuum check: repeated selection without dynamics on a synthetic marginal converges to the reaction equation
    ∂ₜp = −κ(…)p. The exact unclipped diffusion step coupled to heat-equation marginal dynamics gives
    ∂ₜp = (β⁻¹ + γ_D)Δp. This is checked on a 1-D grid model as N and the KDE resolution grow; the clipped
    finite-N implementation is not claimed to reproduce it.

Physical validation:

* Reuse the frozen timestep gates: gateway h 2.5e-5, LTA h 2e-4, B2 h 2e-3, alanine dt 1 fs.
* New only:
  * the B2 promoted engine reproduces `meta_engine.py` bitwise (ABF / FR);
  * the gateway conditional-variance recorder reproduces the closed-form Var(Y | x) of the validation harness under
    the exact bias;
  * the alanine frozen-bias 2-D mode reproduces a known flat-bias marginal.
* **Smoke:** every (benchmark, method) runs end to end at reduced size and horizon, and every output key and
  counter is checked.

## 4. Calibration (Phase 3): fresh pilot seeds, common axis, frozen rule

### 4.1 Common dose axis

Linearised about the uniform marginal, selection acts on the first Laplacian eigenmode φ₁ (−Δφ₁ = λ₁φ₁, with the
benchmark's boundary condition) at the **effective first-mode rate**:

* FR and Linear: κ = γ m(σ), with m(σ) = e^{−λ₁σ²/2};
* Diffusion: κ = γ a λ₁ m(σ).

The image KDE is exactly the heat kernel, so m(σ) is exact. λ₁ by benchmark:

| benchmark | domain and boundary | λ₁ |
|---|---|---|
| gateway | [−1.8, 1.8], Neumann | 0.7615 |
| B2 | [−3, 3], Neumann | (π/6)² = 0.2742 |
| LTA, alanine 1-D | circle | 1 |
| alanine 2-D | torus | 1 |

The brief's initial diffusion scale γ_D = γ/λ₁ (a = 1/λ₁) is exactly κ_D = κ_FR at equal σ.

* **Anchor κ₀** = the accepted FR configuration: gateway 1.5 (σ 0.1), B2 0.2 (σ 0.1), LTA 0.2 (σ 0.1 rad), alanine
  0.05 ps⁻¹ (σ 0.15 rad).
* **Bandwidth rungs, shared by FR, Linear and Diffusion:** σ₀ (the anchor) plus the σ with m(σ) = 0.9, 0.7, 0.5.

| benchmark | σ rungs (m = 1, 0.9, 0.7, 0.5) |
|---|---|
| gateway | 0.1, 0.53, 0.97, 1.35 |
| B2 | 0.1, 0.88, 1.61, 2.25 |
| LTA | 0.1, 0.46, 0.84, 1.18 rad |
| alanine | 0.15, 0.67 (m = 0.8), 1.18 rad: three rungs, for cost |

  The historical best LTA diffusion bandwidths (0.8–1.2 rad) are inside this range.
* For Diffusion, γ stays at the anchor value, which sets the ramp and the clock, and a carries the dose.
* For FR and Linear, γ carries the dose.

### 4.2 Search rule (identical for the three KDE methods)

1. **Seeds.** 8 fresh pilot seeds per benchmark, used for every rung of every method, with the ABF arm on the same
   seeds. Pilot seeds are never production seeds.
2. **First pass.** For each σ rung, κ ∈ {1/64, 1/16, 1/4, 1, 4} κ₀ (factor 4; amended 2026-12-13 before any
   pilot, from {0.5, 1, 2} κ₀). Why: on the common axis, the historical Diffusion doses lie far below the old bottom
   rung (gateway frozen LRS scale 0.01: κ₀/131; the PR #8 LTA scale ladder 0.003–0.3: 0.0015–0.3 κ₀), and the smoke
   shows Diffusion at κ₀, σ₀ noise-dominated and unsafe. A ladder reaching both regions, identical for the three
   methods, keeps the tuning budgets comparable without favouring FR's anchor.
3. **Edge extension (symmetric, factor 4; corrected 2026-12-13, before any pilot).** At each σ: if the best eligible
   κ is the top rung, add 4κ, up to 64 κ₀. If it is the bottom rung, add κ/4 (an eligible bottom rung is active by
   definition). If no rung at that σ is eligible and its lowest rung is still active (every rung unsafe), add the
   lowest κ/4. Repeat until none applies. A rung is **inactive** if its median realised turnover R = replaced / N
   over the run is below the activity floor, 10 % of ABF-FR's median R at the anchor (κ₀, σ₀) on the same pilot
   seeds. Inactive rungs are not eligible. Each method's extra rungs are reported (they depend on where its optimum
   lies, not on a privilege).

   **Refinement.** At each σ, once no extension is pending, add the factor-2 neighbours κ_best/2 and 2κ_best of the
   best eligible rung (within the cap) if absent. The rule is implemented in `scripts/paper_campaign/calibrate.py`
   and tested on synthetic rung tables (`tests/test_paper_campaign_calibrate.py`).

   Why the correction: at equal nominal κ, Linear replaces more walkers than FR in every engine smoke (LTA 82 vs 46,
   alanine 1-D ≈ 40 vs 24, 2-D ≈ 31 vs 10). With an upward-only extension and a fixed floor, an optimum below the
   floor would have been unreachable.
4. **Safety.** Median over seeds of the minimum windowed ancestor ESS/N ≥ 0.15, and of the maximum windowed family
   share ≤ 0.10 (the R2 / PR #8 thresholds; windows as in each engine). Unsafe rungs are excluded.
   Alanine: the engine's age-aware genealogy (lineage labels reset every 6 ps, saves every 1 ps), over the saves in
   [1, 100] ps: ESS = `ess_age`, family share = `wmax_age`. `wmax_age` is a diagnostic added 2026-12-13 before any
   pilot (the engines already computed it and discarded it); trajectories are unchanged, and the bitwise
   regression against the base commit is re-run at the start of the reference job.
5. **Objective.** The median over pilot seeds of I_F(config) / I_F(ABF), paired by seed.
   * Alanine is tuned on the **equilibrium-weighted** I_F (the historical primary). The uniform-weighted ratio is
     reported for every rung and enters the sensitivity figure.
   * Ties within 2 % of the best go to the lower realised turnover R.
6. **Negative-benchmark rule.** The frozen configuration is the safe, active rung with the lowest median pilot
   I_F ratio, whether or not it beats ABF. The activity floor (step 3) is what prevents tuning a harmful method into
   inactivity. The rule is the same for every method and benchmark.
7. **SMC-FR.** Not tuned: γ_SMC = γ_FR (nominal), fixed cells (§1).

**Pruning (reference-free, before the ladders).** On the ABF pilot runs' saved instantaneous histograms, the score
noise fraction of each method is computed at each σ rung (`score_noise_diagnostic` extended). A σ rung whose noise
fraction exceeds 0.95 for a method is still run (the sensitivity figure needs it), but it is flagged.

**Alanine pilot.** `scripts/paper_campaign/calibrate_alanine.py` applies the same functions (`calibrate.pending_rungs`,
`calibrate.freeze`) to GPU stage files, one stage per (CV, method, rung), 8 pilot seeds per CV (φ 9830000–07,
ψ 9831000–07, 2-D 9832000–07). All rungs of a CV load one initial ensemble, built once beforehand (GPU runs are not
bitwise reproducible, so separately built ensembles would break the pairing), and share one Langevin stream.
Stages run as a work queue (`scripts/paper_campaign/nscc/tasks/ala_worker.sh`) on any number of 1-GPU jobs.

**Output.** `results/paper_campaign/calibration/<benchmark>/decision.json`: every rung's medians, the safety
verdicts, realised R, clip and cap fractions and the chosen configuration. The frozen table goes into
`PREREGISTRATION.md` (Table 2 of the paper) before production starts.

### 4.3 LTA selection schedule (decided now, before calibration)

* **Primary:** a common fixed schedule. Selection is active from step 20 000 to the end of the run for every
  selection method, in calibration and in production. This matches B1, B2 and the alanine cases, and gives no method
  a stopping rule of its own.
* **Secondary robustness block:** the same four frozen selection configurations under the accepted, reference-free R2
  online stop (`src/eri/fr_controller.py` R2 spec, unchanged), applied identically to every selection method on the
  production seeds. Each method's stop time and its "never stopped" count are reported.

## 5. Experiment I: main comparison (Phase 4)

* 32 fresh paired production seeds per benchmark. Ranges are chosen when frozen and checked unused with `git grep`.
* 5 methods × 6 benchmarks = 960 seed-runs. Additional arms:
  * alanine ABF-w10 on 3 CVs: 96 runs;
  * LTA R2 block: 4 × 32 runs;
  * B2 init sensitivity: 5 × 16 runs.
* Pairing: the arms of a seed share the initial ensemble and the Langevin noise stream; selection draws come from a
  separate stream.
  * CPU engines: bitwise identical until the first selection event (tested).
  * Alanine: statistical pairing only (GPU nondeterminism), documented as such.
* **Primary metric:** Ī_F = (T − t₀)⁻¹ ∫_{t₀}^{T} e_F(t) dt over the saved grid.

  | benchmark | t₀ | T | weighting |
  |---|---|---|---|
  | gateway | 0.2 (first save of the uniform budget grid) | 40 | uniform on [−1.5, 1.5] |
  | LTA | step 20 000 (4 t.u.: end of burn-in = first selection opportunity) | 60 | uniform over 180 bins |
  | B2 | 0 | 200 | uniform on [−2.5, 2.5] |
  | alanine | 1 ps | 100 ps | equilibrium (8 kT mask) and uniform, both prominent |

  Also e_F(T), Ī_F′, e_F′(T).
  * Integration: trapezoid in physical time over every save of the run's grid inside [t₀, T]. Gateway and LTA use
    the accepted budget save grid (200 uniform + 24 log-spaced in u; gateway plus the physical checkpoints, LTA plus
    step 20 000 itself, so that t₀ is a save: the budget grid alone saves every 1500 steps); B2 saves every 0.5;
    alanine every 1 ps.
  * LTA t₀ (decided 2026-12-13, before any campaign run): every arm is identical up to step 20 000 (no selection),
    and the reported estimator switches from the all-steps to the production accumulators there. Integrating from
    the first save would add a common term to every I and compress every G toward 0. The window [first save, T] is
    reported as a secondary column.
* **Secondary (mechanism, never the quality claim):**
  * marginal TV and KL from uniform, with finite-N floors;
  * minimum marginal density (smoothing and floor documented);
  * first discovery, establishment, true physical transitions (never clones);
  * realised R = replacements / N;
  * windowed genealogical ESS, largest lineage share;
  * regional / conditional accuracy:
    * gateway: Var(Y | x) in the gate bins, gateway population;
    * B2: channel populations (upper / lower) and the y-conditional in the barrier bins;
    * LTA: window occupancy, cage-to-cage translocations, barrier height, window mean force;
    * alanine: C7ax / C5 occupancy, hidden φ > 0 mass and transitions (ψ case);
  * force evaluations.
* **Statistics.**
  * Per seed, G = (I_M − I_ABF) / I_ABF. Report the median, a 95 % paired-bootstrap CI (10 000 resamples, seed
    20261213), wins / 32, absolute medians and IQRs.
  * Direct contrasts: FR vs Diffusion, FR vs Linear, SMC-FR vs FR.
  * Superiority claims vs ABF: Holm over the 6 benchmarks × 4 methods on the primary metric.
  * Equivalence language only with predeclared margins: SMC-FR vs FR within ±10 % on Ī_F and ±25 % on e_F(T)
    (the historical margins), requiring the 95 % CI inside. A non-significant difference is reported as
    "unresolved", never as "equivalent".

## 6. Experiment II: wall-clock (Phase 5), gateway, LTA 150 K, alanine φ

### 6.1 Backends

* **Gateway and LTA: CPU, EPYC 7713.** Use the existing walker-parallel backends (`src/parallel/`) with selection
  executed by the same numba functions as the production engine, extended to the five methods. The CUDA engines in
  `src/gpu/` are not extended.
* **Alanine φ: one A100-40GB + 2 pinned host cores.** One seed per process (`scripts/nscc_a100_alanine/`, extended
  from three to five methods plus ABF-w10).

### 6.2 Backend validation (lesson from the historical V-B4 FAIL)

Identity gates:

* replay-mode bitwise identity with the production engine for all five methods (threads 1, 4, 16);
* counter-mode thread invariance;
* RNG tests.

The law check (counter vs production engine) is **descriptive**, with a margin and sample size fixed in advance (64
vs 64 seeds at the fixed-replica N, where block-to-block spread is small). It is not a stopping gate. The historical
gate failed the validated engine against itself, so it could not discriminate. The wall-clock claims rest on the
timed runs' own error curves, so they do not depend on the noise source.

### 6.3 Fixed replica (claim d1 + measured wall-clock)

* Gateway N 2048 and LTA N 1024: each run on 16 threads, two dedicated CCDs of an exclusive EPYC 7713 node.
* Alanine N 2048: on the A100.
* Five methods × 16 fresh seeds. Method order rotated per seed (`default_rng(20261213 + seed)`).
* Errors and wall time are recorded at every save. Timing uses device synchronisation; compilation and
  initialisation are reported separately and excluded from the steady-state clock.
* Heavy diagnostics are off identically for all methods.

### 6.4 Best allocation (claims d2, d3)

* **Throughput benchmark.** Short windows for every (method, N, t):
  * CPU: N ∈ {16, …, 2048}, t ∈ {1, 2, 4, 8, 16} ≤ N, plus the serial engine;
  * GPU: N ∈ {16, 64, 128, 256, 512, 1024, 2048}.

  The historical A100 study found ABF's best rung at N = 16, which justifies the small rungs.
* **Allocation pilot.** 8 pilot seeds, the fastest implementation per N. Each method picks its own N minimising the
  median wall time to sustained mid accuracy under the same resource cap (≤ 16 cores, or one A100). Small-N
  degeneracy is tracked explicitly: inactive selection (cap 0, R = 0) and KDE noise.
* **Confirmation.** Each method's frozen best arm plus the fixed-replica arms, 32 fresh seeds.

### 6.5 Outcomes

* **Thresholds:** gateway 0.02 / 0.0055 / 0.002 and LTA 0.5 / 0.13 / 0.03 kJ/mol, both historical.
* **Alanine thresholds** are frozen in Phase 3. Candidates are 1.0 / 0.5 / 0.25 kJ/mol. A threshold is admissible
  only if it is at least 1.5 × the reference noise floor of the metric (0.20 kJ/mol → ≥ 0.30) and is reached
  persistently by at least half of the historical NSCC ABF φ runs (`results/alanine_marginal/L_abf`, 16 seeds). If
  0.25 fails, the next admissible value (0.35, the A100 study's strict) replaces it.
* **W_ε:** the wall time of the first save after which e_F ≤ ε at every later save. Censored runs stay censored.
  Report the fraction reaching, censoring counts, force evaluations to accuracy, and speed-up with CIs; a median
  hidden by censoring is reported as not identifiable.
* **Ī_F over a common wall-clock budget.**
* **Timers:**
  * dynamics, ABF update, KDE + score, selection, saves;
  * peak memory, device utilisation, contention telemetry;
  * hardware facts in every record (CPU model and cores, or A100 UUID).

## 7. Figures and tables

Figures 1–6 and Tables 1–4 as in the brief §8–9, produced by `scripts/paper_campaign/plot.py` /
`analyze.py` from the run records only (vector PDF + PNG). Palette: ABF #333333, Diffusion orange, Linear green,
FR blue, SMC-FR purple. Hardware is taken from the records into every wall-clock caption.

## 8. Layout and provenance

* `configs/paper_campaign/`: `benchmark_definitions.yaml`, `calibration.yaml`, `production.yaml`, `wallclock.yaml`.
* `scripts/paper_campaign/`: `validate.py`, `calibrate.py`, `run_production.py`, `run_wallclock.py`, `analyze.py`,
  `plot.py`, `audit.py`, plus PBS wrappers and task scripts.
* `results/paper_campaign/`: raw npz on scratch only; JSON / MD summaries, figures and tables tracked.
* Every run record stores: git commit, engine sha256, config hash, seeds, reference sha256, env versions, compile
  target / GPU, hardware.
* Every job is logged in `docs/experiments.md`; cost goes to `COMPUTE_LEDGER.md`.
* Jobs run from the live tree and pool workers re-import modules: no edit to `src/`, `scripts/paper_campaign/cells.py`
  or `metrics.py` while a pool of a stage runs, and `audit.py` asserts one engine sha256 and one commit per stage.
* Historical directories are read-only.

## 9. Order of work and gates

1. Phase 1: implementation (engines, tests).
2. Phase 2: validation job (tests + bitwise regression + smoke of 6 × 5) → `VALIDATION.md`. A benchmark failing a
   gate stops there.
3. Workload inventory from measured smoke throughput → `COMPUTE_LEDGER.md` before any pilot qsub.
4. Phase 3: rebuild the alanine mean-force references. Run the calibration pilots. Freeze configurations and
   thresholds. Write `PREREGISTRATION.md`.
5. Phase 4: production → `audit.py` (missing data, pairing, force-evaluation parity, provenance) → analysis.
6. Phase 5: wall-clock (validation → throughput → allocation pilot → confirmation).
7. Phase 6: figures, tables and `RESULTS.md` / `LIMITATIONS.md`, separating verified, exploratory, unresolved and
   negative findings.

## 10. Initial cost estimate (to be replaced by measured smoke throughput)

| block | runs | unit cost (historical) | total |
|---|---|---|---|
| gateway calibration + production + extras | ≈ 450 + 160 | ≈ 5 core-min (3.3e9 walker-steps × 0.09 µs) | ≈ 50 core-h |
| LTA calibration + production + R2 | ≈ 450 + 290 | ≈ 11 core-min on NSCC | ≈ 140 core-h |
| B2 all | ≈ 600 | < 1 core-min | < 10 core-h |
| alanine mean-force references | 3 | ≈ 40 GPU-min | ≈ 2 GPU-h |
| alanine calibration (3 CVs, 8-seed batches) | ≈ 100 | ≈ 25 GPU-min | ≈ 40 GPU-h |
| alanine production (6 arms × 3 CVs × 2 batches of 16) | 36 | ≈ 40 GPU-min | ≈ 25 GPU-h |
| wall-clock (CPU nodes exclusive; A100) | | historical studies: ≈ 50 core-h, ≈ 50 A100-h | ≈ 100 core-h, ≈ 50 A100-h |
