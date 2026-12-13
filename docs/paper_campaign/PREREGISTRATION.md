# Paper campaign: preregistration

**Status: DRAFT, not frozen.** Everything below except §3 (the frozen configurations) is fixed as of 2026-12-13.
The file is frozen by the commit that fills §3 and adds `results/paper_campaign/calibration/frozen.json` (the
freeze commit); the next commit records its hash in §9. No production seed is run before the freeze commit. Later changes go to §8 (deviations), never
into the text above it.

Design and reasons: `EXPERIMENT_PLAN.md`. Validation evidence: `VALIDATION.md`. Costs: `COMPUTE_LEDGER.md`.

## 1. Claims

Confirmatory claims are made only from the frozen configurations on the production seeds below, with the statistics
of §5. Everything else is labelled exploratory. Claim types are kept apart (plan §0):

* (a) faster reaction-coordinate marginal;
* (b) better conditional mean force;
* (c) better free energy;
* (d1) acceleration at fixed replica count, (d2) at fixed force evaluations, (d3) at fixed hardware and wall clock;
* (e) final-estimator accuracy.

The primary claim of Experiment I is (c), on the primary metric Ī_F.

## 2. Methods and benchmarks

Five methods: ABF, ABF-Diffusion (s = −a Δp̂ / max(p̂, ε)), ABF-Linear (s = r̂ − 1), ABF-FR (s = log r̂), ABF-SMC-FR
(weights H^(α−1), α = exp(−γτ), grouped systematic resampling). Six benchmarks: B1 gateway, B2 three-well
bi-channel, B3 LTA 150 K, B4 alanine φ, B5 alanine ψ, B6 alanine (φ, ψ). Engines, physics, horizons and save grids:
plan §1–2 and `configs/paper_campaign/benchmarks.json`. Within a benchmark every arm shares physics, initial
ensemble, N, integrator, horizon, ABF estimator, reference, metrics, save grid and selection opportunities.

Alanine additionally runs ABF with the 10 ps ramp (ABF-w10) as a strong-ABF arm. LTA additionally runs the four
frozen selection configurations under the R2 online stop (secondary robustness block, plan §4.3).

## 3. Frozen configurations (Table 2)

To be filled from `results/paper_campaign/calibration/<benchmark>/decision.json` (rule: plan §4.2, implemented in
`scripts/paper_campaign/calibrate.py` and `calibrate_alanine.py`). One row per benchmark and tuned method: κ / κ₀,
σ, the engine knobs, pilot median I_F ratio, realised R, safety numbers. SMC-FR inherits the frozen FR γ.

<!-- FROZEN TABLE BEGIN -->
| benchmark | method | κ / κ₀ | σ | knobs | pilot median ratio | R | ESS min | max family |
|---|---|---|---|---|---|---|---|---|
| gateway | fr | 2 | 1.35 | gamma 5.9818, eta 1.35 | 0.602 | 2.06 | 0.271 | 0.014 |
| gateway | linear | 2 | 0.1 | gamma 3, eta 0.1 | 0.570 | 4.21 | 0.255 | 0.020 |
| gateway | laplacian | 4 | 0.97 | gamma 1.5, eta 0.97, laplacian_scale 7.48724 | 0.605 | 1.96 | 0.193 | 0.018 |
| gateway | smc | (γ_FR) | – | gamma 5.9818 | – | – | – | – |
| b2 | fr | 0.125 | 0.88 | gamma 0.0277618, eta 0.88 | 1.028 | 0.224 | 0.940 | 0.003 |
| b2 | linear | 0.25 | 2.25 | gamma 0.099945, eta 2.25 | 1.037 | 0.281 | 0.895 | 0.004 |
| b2 | laplacian | 0.000488281 | 0.1 | gamma 0.2, eta 0.1, laplacian_scale 0.00178101 | 1.004 | 0.292 | 0.957 | 0.003 |
| b2 | smc | (γ_FR) | – | gamma 0.0277618 | – | – | – | – |
| lta | fr | 8 | 1.18 | fr_rate 3.19378, kde_bandwidth 1.18 | 0.195 | 0.911 | 0.252 | 0.020 |
| lta | linear | 8 | 1.18 | fr_rate 3.19378, kde_bandwidth 1.18 | 0.208 | 0.942 | 0.252 | 0.019 |
| lta | laplacian | 4 | 1.18 | fr_rate 0.2, kde_bandwidth 1.18, laplacian_scale 7.98444 | 0.296 | 0.861 | 0.376 | 0.012 |
| lta | smc | (γ_FR) | – | fr_rate 3.19378 | – | – | – | – |
| alanine_phi | fr | 1 | 0.15 | fr_rate 0.05, kde_bandwidth 0.15 | 0.858 | 0.697 | 0.811 | 0.003 |
| alanine_phi | linear | 1 | 0.67 | fr_rate 0.0618816, kde_bandwidth 0.67 | 0.855 | 0.682 | 0.806 | 0.003 |
| alanine_phi | laplacian | 1 | 0.67 | fr_rate 0.05, kde_bandwidth 0.67, laplacian_scale 1.23763 | 0.865 | 0.861 | 0.782 | 0.003 |
| alanine_phi | smc | (γ_FR) | – | fr_rate 0.05 | – | – | – | – |
| alanine_psi | fr | 0.125 | 0.67 | fr_rate 0.0077352, kde_bandwidth 0.67 | 1.003 | 0.0317 | 0.991 | 0.001 |
| alanine_psi | linear | 0.125 | 0.15 | fr_rate 0.00625, kde_bandwidth 0.15 | 1.003 | 0.0457 | 0.981 | 0.001 |
| alanine_psi | laplacian | 0.125 | 1.18 | fr_rate 0.05, kde_bandwidth 1.18, laplacian_scale 0.247959 | 1.001 | 0.0334 | 0.991 | 0.001 |
| alanine_psi | smc | (γ_FR) | – | fr_rate 0.0077352 | – | – | – | – |
| alanine_2d | fr | 0.25 | 1.18 | fr_rate 0.0247959, kde_bandwidth 1.18 | 1.004 | 0.0854 | 0.971 | 0.001 |
| alanine_2d | linear | 2 | 1.18 | fr_rate 0.198367, kde_bandwidth 1.18 | 0.978 | 0.902 | 0.713 | 0.003 |
| alanine_2d | laplacian | 0.25 | 1.18 | fr_rate 0.05, kde_bandwidth 1.18, laplacian_scale 0.495918 | 1.001 | 0.103 | 0.965 | 0.001 |
| alanine_2d | smc | (γ_FR) | – | fr_rate 0.0247959 | – | – | – | – |
<!-- FROZEN TABLE END -->

Filled by `scripts/paper_campaign/freeze.py`, which also writes `results/paper_campaign/calibration/frozen.json`
(the knobs of every production arm and the sha256 of each decision file).

## 4. Production seeds and runs

Chosen 2026-12-13 and checked unused in the repository (`git grep`; matches are float substrings only):

| benchmark | seeds | batches |
|---|---|---|
| B1 gateway | 9900000–9900031 | one process per seed |
| B2 | 9910000–9910031; init-sensitivity block 9915000–9915015 | one process per seed |
| B3 LTA | 9920000–9920031 (fixed schedule and R2 block) | one process per seed |
| B4 alanine φ | 9930000–9930031 | 2 batches of 16 |
| B5 alanine ψ | 9931000–9931031 | 2 batches of 16 |
| B6 alanine (φ, ψ) | 9932000–9932031 | 4 batches of 8 |
| wall-clock (Experiment II) | 9940000 onward, fixed in the Phase 5 job files | |

Pairing: the arms of a seed share the initial ensemble and the Langevin noise stream; selection draws come from a
separate stream. CPU engines are bitwise identical until the first selection event.

Alanine: the seed numbers are labels. A batch's Langevin stream is seeded by its `rng_seed`, the selection stream
of its r-th walker set by `rng_seed + 987654321 + 1000 r`, and its initial ensemble by `init_seed`. Every arm of a
batch loads one initial-ensemble file and uses the same `rng_seed`. Production batch b (0-based) of each case uses
rng_seed = 93 000 000 (φ), 94 000 000 (ψ), 95 000 000 (2-D) + 100 000 b and init_seed = 99 300 (φ), 99 310 (ψ),
99 320 (2-D) + b, so no two batches or cases share a Langevin, selection or initial-ensemble stream. GPU reductions
are not bitwise reproducible, so alanine pairing is statistical only.

Failed runs: a run that stops (non-finite state, crash, walltime) is rerun once with the same seed and inputs. A run
that fails twice is reported, listed in `results/paper_campaign/prod/failures.json`, and enters the statistics as
Ī_F = +∞ for its arm. It counts against the arm that failed, by the limit: in a comparison of M against a reference,
G = +∞ if only M failed, G = −1 if only the reference failed, and G = 0 if both failed. In the Wilcoxon test the
log ratio is +∞, −∞ or 0, and an infinite log ratio takes the largest rank. A failed run is never dropped.

## 5. Metrics and statistics (Experiment I)

* **Primary metric** Ī_F = (T − t₀)⁻¹ ∫ e_F dt, trapezoid over the saves in [t₀, T]: gateway [0.2, 40]; LTA
  [step 20 000, step 300 000]; B2 [0, 200]; alanine [1, 100] ps, equilibrium weight (8 kT mask) as the primary and
  the uniform weight as a co-reported column. e_F as in plan §5 (aligned L2 against the reference).
* **Per seed** G_M = (Ī_F(M) − Ī_F(ABF)) / Ī_F(ABF).
* **Summary per benchmark and method:** median G, 95 % paired-bootstrap CI of the median (10 000 resamples over
  seeds, numpy default_rng seed 20261213), wins out of 32 (G < 0), absolute medians and IQRs of Ī_F.
* **Tests vs ABF (family 1, 24 hypotheses = 6 benchmarks × 4 selection methods):** two-sided Wilcoxon signed-rank
  test of log(Ī_F(M) / Ī_F(ABF)) over the 32 seeds, Holm–Bonferroni at familywise α = 0.05. "Better than ABF" requires
  rejection and median G < 0; "worse" requires rejection and median G > 0; otherwise "unresolved".
* **Direct contrasts (family 2, 18 hypotheses):** FR vs Diffusion, FR vs Linear, SMC-FR vs FR on each benchmark,
  same test and correction, G computed against the second method of the pair.
* **Equivalence (SMC-FR vs FR only):** per seed D = (Ī_F(SMC) − Ī_F(FR)) / Ī_F(FR); equivalent if the 95 %
  paired-bootstrap CI of median D lies inside ±10 %, and the same for e_F(T) inside ±25 %. A difference that is
  neither significant nor equivalent is reported as unresolved, never as equivalence.
* **Secondary comparisons** (outside both families; median G, its bootstrap CI and wins, no test):
  * alanine: each selection method vs ABF-w10, and ABF-w10 vs ABF;
  * alanine: the four selection methods vs ABF on the uniform-weight Ī_F (the co-reported column);
  * LTA R2 block: each method under R2 vs the fixed-schedule ABF, and vs the same method on the fixed schedule;
  * B2 left-well start (16 seeds): each selection method vs ABF.
* **Secondary metrics** (plan §5) are reported with medians and IQRs and no tests; they explain, they do not claim.
* Implementation: `scripts/paper_campaign/collect.py prod` (tests S5, S6 in `tests/test_paper_campaign_stats.py`).

## 6. Experiment II thresholds

W_ε = wall time of the first save after which e_F ≤ ε at every later save; censored runs stay censored.

* gateway ε = 0.02 / 0.0055 / 0.002; LTA ε = 0.5 / 0.13 / 0.03 kJ/mol (historical).
* alanine φ (equilibrium-weighted e_F): **1.0 / 0.5 / 0.35 kJ/mol, frozen 2026-12-13** by the predeclared rule
  (`scripts/paper_campaign/alanine_thresholds.py` → `results/paper_campaign/alanine/thresholds.json`). A candidate
  is admissible if it is ≥ 1.5 × the reference noise floor (0.20 kJ/mol) and is reached persistently by at least half of
  the 16 historical NSCC ABF φ runs. 1.0 and 0.5 pass (16/16). 0.25 fails both conditions (below 0.30; 1/16
  persistent), so 0.35 replaces it (16/16). The rule needs only the MBAR free-energy reference, not the rebuilt
  mean-force references.

## 7. Exclusions

No seed, run or benchmark is excluded after the freeze. Diagnostics that fail (for example a safety threshold
exceeded in production) are reported next to the result they qualify.

## 8. Deviations

None yet.

## 9. Freeze record

* freeze commit: **2cbc77e7e6d08c2d9f8082bc4dff6e2eade01d61** (2026-12-13 11:15 SGT), adding
  `results/paper_campaign/calibration/frozen.json` (sha256 f4d659f252d37436f8818708da03745892218b8a5517c7b930c9f55007b8c447)
  and the §3 table. Every tuned method of all six benchmarks was final with a frozen rung (safe, active).
* production job files, generated from frozen.json after the freeze commit and before any production run:
  `configs/paper_campaign/jobs_prod.json` (688 CPU runs, `make_jobs.py prod`) and
  `configs/paper_campaign/alanine_prod_{1d,2d}.yaml` (48 stages, `make_alanine.py prod`); every alanine stage was
  checked against frozen.json (knobs, ABF-w10 warm-up, RNG bases of §4, shared seed list per batch).
* Experiment II (Phase 5) configurations, `configs/paper_campaign/wallclock_{cpu,alanine}.json`, are still DRAFT;
  they are frozen in their own commit, recorded here, before any Phase 5 timed run.
* analysis code: `scripts/paper_campaign/` at the freeze commit; the §5 statistics are `scripts/paper_campaign/stats.py`
  (tests `tests/test_paper_campaign_stats.py`)
* calibration decisions: `results/paper_campaign/calibration/*/decision.json` (sha256 recorded at freeze)
