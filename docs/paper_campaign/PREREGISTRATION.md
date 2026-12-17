# Paper campaign: preregistration

**Status: frozen** (§9): §1–§7 except §6.1–§6.5 by the freeze commit 2cbc77e7 (2026-12-13 11:15 SGT); §6.1–§6.5 and §8 items 1–2
by the Phase 5 freeze commit (2026-12-13). The freeze commit filled §3 and added
`results/paper_campaign/calibration/frozen.json`; the commit after each freeze records its hash in §9. No production seed is run before the freeze commit. Later changes go to §8 (deviations), never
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

> **§6.1–6.5 are binding from the Phase 5 freeze commit** (§9). They were added on 2026-12-13 after the freeze commit,
> as §9 provides for Experiment II. The Phase 5 freeze commit sets both configurations to `frozen`. No Phase 5 timed
> run other than a smoke happened before it.

### 6.1 Experiment II: rules common to both systems

* **Configurations and code.** `configs/paper_campaign/wallclock_cpu.json` (gateway, LTA 150 K; generator
  `scripts/paper_campaign/wc_cpu.py`) and `configs/paper_campaign/wallclock_alanine.json` (alanine φ; generator
  `scripts/paper_campaign/wc_alanine.py`). Every number below is read from them.
* **Arms.** The §3 frozen knobs, carried unchanged to every N (no retuning per N). CPU: ABF, ABF-Diffusion,
  ABF-Linear, ABF-FR, ABF-SMC-FR. Alanine: the same five plus ABF-w10; every selection arm targets the uniform
  reaction-coordinate marginal (engine methods `*_uniform`).
* **Clock.** The engine's timed clock: seconds from the timed start, with device synchronisation at each save.
  Compilation, warm-up, process start and initialisation are reported separately and excluded.
* **W_ε** (thresholds above) is the timed wall at the first save after which e_F ≤ ε at every later save. A run
  that never gets there is censored (+∞) and stays censored. Medians use `eqb_metrics.quantile_inf`, so a median
  hidden by censoring is +∞ and is reported as not identifiable. Also reported per run:
  * W_ε^interp (log-linear between the last failing save and the first persistent save);
  * force evaluations to accuracy (N × steps at the W_ε save);
  * final e_F.
* **Allocation horizon.** Each pilot run, and each method's chosen run in the confirmation, runs for
  n_steps = B / N walker-steps or the common wall cap W_cap, whichever ends first. B is the force-evaluation budget
  of the system's fixed-replica arm. A W_ε above W_cap is censored, for every (method, N) alike.
* **Allocation rule** (each method separately, `wc_cpu.choose_N` for both systems):
  * the method takes the N in its pilot grid that minimises the median, over the pilot seeds, of W_mid;
  * Ns whose medians lie within 3 % of the smallest are tied. A tie goes to the most seeds reaching mid, then the
    smaller median force evaluations to mid, then the smaller N;
  * an N whose median W_mid is +∞ is not identifiable and is never chosen;
  * if no N of a method is identifiable, the allocation is reported as **"not identifiable at mid"**. Its
    confirmation arm is then the N with the most seeds reaching mid, then the smaller median W_loose, then the
    smaller N. With no seed reaching mid or loose anywhere, this is the smallest N. The case is flagged.
* **Confirmation.** Fresh seeds. Per seed: each method's chosen arm plus the fixed-replica arms, in the order
  `default_rng(20261213 + seed).permutation`. An arm that appears twice (chosen = fixed) runs once.
* **W\*** is an analysis output, never a run input:
  * W\* = floor(min over the arms of the median over seeds of the fixed-replica runs' completion wall time), in
    whole seconds;
  * completeness guard: every arm must have every fixed-replica seed, scored with the config's thresholds;
    otherwise W\* is undefined;
  * Ī_F^wall(W\*) = (1/W\*) ∫₀^{W\*} e_F(w) dw for every confirmation run. Here e_F(w) is the error at the latest
    save at or before w; before the first save it is the error of the flat estimate.
* **Experiment I's Ī_F** (§5 windows) is reported for every fixed-replica run.
* **Scoring.** Endpoints are computed after the run from the stored error and wall arrays and carry the thresholds
  they used; the analyses refuse other thresholds. A threshold change is re-scored, never re-run.
* **Signatures.** A run's signature covers only its run inputs: job fields, engine and frozen knobs, engine sources
  and the run-path source. Editing analysis values never invalidates a finished run.
* **Hardware.** Every record names its hardware: CPU model, cores and pinning, or the A100 with its UUID.
* **Failed runs.** As in §4: rerun once; a second failure enters as +∞ against its arm and is never dropped.
* **Reported, per system, arm and threshold** (confirmation; for both the chosen and the fixed-replica view):
  * fraction reaching ε and censoring counts;
  * median W_ε with quartiles, W_ε^interp, and force evaluations;
  * Ī_F^wall(W\*) and Experiment I's Ī_F;
  * hosts and flagged seeds.
* **Speed-up** (`wc_cpu.speedup_paired`, one function for both systems; the CPU and alanine `summarize-confirm`
  commands). For method M against ABF at threshold ε, on the timed W_ε of the confirmation seeds (CPU 32, alanine 16):
  S = median(W_M) / median(W_ABF), so S < 1 means M reaches ε sooner. Medians are `quantile_inf`; censored and
  twice-failed runs are +∞ and are never dropped.
  * Two views on the same seeds: the fixed replica, M vs ABF (claim d1), and each method's chosen arm, M vs ABF
    (claims d2, d3). On CPU the fixed view is the confirmation's own fixed-replica arm. When a method's chosen arm
    is the fixed arm (planned and run once), its fixed view is that run re-scored without the pilot cap.
  * 95 % CI: paired bootstrap of seeds (one index draw for both arms), 10 000 resamples, numpy
    `default_rng(20261213)`, the 2.5 and 97.5 percentiles (`quantile_inf`) of the resampled ratios.
  * Not identifiable (reported as such, never as a number):
    * S, when both medians are +∞ (+∞ / finite is reported as +∞, finite / +∞ as 0);
    * the lower bound when it is 0;
    * the upper bound when it is +∞;
    * both bounds if any resample has both medians +∞.
  * A seed missing from an arm enters as +∞ only if declared failed twice in the layer's
    `confirm/failures.json`. Any other gap leaves that speed-up "incomplete".
  * Alanine also reports each selection arm against ABF-w10 (secondary).
  * Descriptive: no test, outside both §5 families.

### 6.2 CPU: gateway and LTA 150 K (`wallclock_cpu.json`)

* **Hardware.** One exclusive ASPIRE 2A CPU node, 2 × AMD EPYC 7713. The CCD layout is verified from sysfs at
  every start. A run with t ≤ 8 threads gets one CCD to itself; 8 < t ≤ 16 gets a CCD pair (one NPS4 node). Runs
  are pinned to their cores; SMT siblings stay idle. CCD 15 is reserved for the driver and the monitor.
* **Implementations.** The walker-parallel engines (`src/parallel/`) in counter noise (Philox, bitwise invariant in
  the thread count), and the validated serial engine. Experiment I's own code path is used only for the equality
  check.
* **Fixed replica** (16 threads, 16 seeds):

  | | gateway | LTA 150 K |
  |---|---|---|
  | N | 2048 | 1024 |
  | horizon | 1.6 × 10⁶ steps | 3 × 10⁵ steps |
  | seeds | 9941000–9941015 | 9942000–9942015 |
  | expected W\* (not an input) | ≈ 29 s | ≈ 44 s |

* **Throughput benchmark** (descriptive; it also fixes each (method, N)'s implementation):
  * N ∈ {16, 32, …, 2048}, t ∈ {1, 2, 4, 8, 16} ≤ N, plus the serial engine;
  * 3 repeats in rotated order (seeds +100–102);
  * windows of 10 % of B, after step 20 000 for LTA;
  * the fastest implementation of (method, N) is the smallest median wall per walker-step. Within 3 % counts as
    tied, and a tie goes to fewer cores (serial = 1 core, winning a tie with parallel t = 1).
* **Pilot.** Every (method, N), each at its fastest implementation, 8 seeds (+200–207).
  * W_cap = 60 s.
  * B: gateway 3.2768 × 10⁹, LTA 3.072 × 10⁸ walker-steps.
  * n_steps = max(n_min, min(⌈B / N⌉, ⌈1.15 W_cap / (N c\*)⌉)), with c\* the bench's median wall per
    walker-step. n_min is 1000 for gateway and 25 000 for LTA.
* **Confirmation.** 32 seeds (+300–331): each method's chosen arm plus the five fixed-replica arms. A chosen arm
  equal to the fixed arm (same N, implementation, threads and horizon; at N_fixed the pilot horizon is B / N_fixed,
  the fixed horizon) runs once and serves both views.
* **Which block feeds what (CPU).**
  * The 16-seed fixed block (`fixed`, +0–15) feeds W\* only, plus a descriptive Experiment I Ī_F.
  * The 32-seed confirmation feeds:
    * every reported W_ε, force evaluation and Ī_F^wall(W\*), in both views;
    * Experiment I's Ī_F of the fixed view;
    * both speed-up views (§6.1).
* **Contention** (the net rule):
  * Telemetry: per-cpu /proc/stat at 1 Hz.
  * Window verdict:
    * a run's window of ≥ 8 s is contended if, on any of its cpus, the net foreign busy fraction exceeds 0.10. The
      fraction is max(Σ (busy − own), 0) / Σ total over the window's 1 s intervals;
    * it is also contended above 5 involuntary context switches per thread-second;
    * missing telemetry counts as contended.
  * Windows below 8 s:
    * an endpoint window shorter than 8 s inherits the whole run's verdict;
    * a whole run shorter than 8 s is "short", never contended.
  * Repeats:
    * a timed run is repeated, up to 2 times, if any window assessed on its own is contended or unknown;
    * the analysis takes, per seed and endpoint, the first acceptable replicate. If there is none, it takes the last
      replicate, flags it and keeps it;
    * every summary reports flagged_seeds;
    * counter-noise repeats must reproduce the science bitwise.
* **Law check** (descriptive, never a gate):
  * ABF and FR at the fixed-replica N and horizon;
  * counter noise (parallel engine, 1 thread, seeds +400–463) against the validated serial engine (seeds
    +500–563): 64 vs 64;
  * per method: the ratio of medians of Experiment I's Ī_F and of e_F(T), with a 95 % bootstrap CI (10 000
    resamples of each sample, `default_rng(20261213)`). "Consistent" if the CI lies within [0.90, 1.10], otherwise
    "not shown";
  * also reported: the two-sample KS statistic and the fraction reaching mid.

### 6.3 Alanine φ on one A100 (`wallclock_alanine.json`; option (b), §8)

* **Hardware and software.** One NVIDIA A100-SXM4-40GB per run (ASPIRE 2A gdev). One seed per process, pinned to
  two cores of the job's cpuset. Env deca26, torch 2.6.0+cu124. Every record stores the GPU UUID.
* **Throughput benchmark** (descriptive): every arm × N ∈ {16, 64, 128, 256, 512, 1024, 2048}, 2000-step windows,
  3 seeds (9940100–9940102).
* **Pilot.**
  * Grid: every arm × N ∈ {16, 128, 1024, 2048}, 4 seeds (9940200–9940203).
  * Horizon: B = 2048 × 100 000 walker-steps; W_cap = 480 s; saves every 1000 steps (1 ps) at every N.
  * W_cap is 1.15 × the ≈ 400 s fixed run at N 2048, rounded up. The largest historical per-seed W_mid at these N
    is 329 s (`results/nscc_a100_alanine/prod`).
  * The engine stops a run after the first save past W_cap.
* **Confirmation, which is also the fixed-replica block of plan §6.3.** 16 seeds (9940300–9940315). Per seed:
  * the six fixed-replica arms: N 2048, 100 ps, with a 600 s guard cap that is not a horizon;
  * each arm's chosen (N, horizon);
  * an arm whose chosen N is 2048 has the same horizon as its fixed arm and runs once. Its fixed view is the whole
    run. Its chosen view is the prefix up to the first save past W_cap, censored at W_cap; the engine's cap is run
    control only, so that prefix is exactly the capped run.
* **W\*.** From the fixed-replica runs as in §6.1. Expected ≈ 400 s, below W_cap, so every chosen run covers
  [0, W\*].
* **Endpoints.**
  * W_ε at 1.0 / 0.5 / 0.35 kJ/mol on the timed clock, plus "e2e" (from process launch) and "full" (also the
    measured cost of the run's initial ensemble);
  * W_ε^interp, force evaluations, Ī_F^wall(W\*);
  * on the fixed-replica runs, Experiment I's Ī_F over [1, 100] ps: equilibrium weight (primary) and uniform weight.
* **Failed runs.** A fixed-replica run stopped by the guard cap keeps its outputs as attempt 1 and is rerun once.
  A second stop counts as a failure: completion and Ī_F are +∞.
* **Contention.** Covariates only, no repeats: each run has its own A100 and an exclusive cpuset, and GPU runs are
  not bitwise reproducible, so a repeat would be a new draw. Recorded per run:
  * the net foreign busy fraction of its two pinned cpus over the engine call;
  * the other compute processes on its GPU;
  * its steady-state ms/step against the bench.

  A run is flagged if another process shares its GPU or the foreign busy fraction exceeds 0.10. Flagged runs are
  kept and counted.
* **Selection inactivity.** A chosen N at which a selection arm made no event (median over its pilot seeds) is
  flagged "selection inactive": there the arm is ABF.
* **Jobs and cost.**
  * One 2 h gdev job per pilot part (one seed × N {16, 2048} or {128, 1024}) and per confirmation seed. The runner
    starts a run only if its cap + 300 s fits before the walltime.
  * Cost model: A100 ms/step per N from the historical bench, 4.0 ms/step at N 2048. Estimate: bench 0.6, pilot
    12.6, confirmation 11.0–24.4 (depending on the allocation), smoke 0.5, so at most 38 GPU-h. The cap is 45.

### 6.4 Order of operations (both systems)

1. smoke;
2. Phase 5 freeze commit (§9);
3. bench, plus the fixed-replica runs on CPU (alanine's are part of its confirmation);
4. pilot;
5. `decide` once, on the complete pilot (it refuses an incomplete one);
6. confirmation;
7. `w-star` and the summaries;
8. the law check (CPU).

The decision file (`allocation.json`) is committed and pushed before the first confirmation job is submitted. Compute
nodes have no git, so no job chains a decision into a confirmation:
* CPU: `decide-allocation` runs at the end of the pilot job (`wc_cpu.sh`, WC_KIND=pilot), and confirmation is a
  separate job (WC_KIND=confirm).
* Alanine: `wc_alanine.py decide` runs on the login node after the whole pilot.

The smoke tasks alone run pilot → decide → confirm in one job.

### 6.5 What Experiment II does not claim

Wall-clock results hold for the named hardware only. On the A100 the step is host-bound below N ≈ 1500, and the
historical host spread between nodes is ±10–15 % at N ≤ 128 and ±3 % at N ≥ 1024. That spread is part of every W
and is not corrected.

## 7. Exclusions

No seed, run or benchmark is excluded after the freeze. Diagnostics that fail (for example a safety threshold
exceeded in production) are reported next to the result they qualify.

## 8. Deviations

1. **Experiment II, alanine φ: reduced allocation design (option (b)).** Binding from the Phase 5 freeze (§9).
   * **Reason.** The user's scope decision of 2026-12-13. The plan's design would cost about 106 GPU-h under the
     §6.3 cost model; option (b) costs at most 38 GPU-h, within a 45 GPU-h cap.
   * **Plan §6.4.** 8 pilot seeds over the GPU grid N ∈ {16, 64, 128, 256, 512, 1024, 2048}; a 32-seed
     confirmation; a separate 16-seed fixed-replica block (§6.3).
   * **Option (b).**
     * Pilot: 4 seeds × N ∈ {16, 128, 1024, 2048}.
     * Confirmation: 16 seeds. These are also the fixed-replica block, so there is no separate fixed block.
     * Unchanged: the throughput benchmark (full grid, descriptive), the allocation rule, W\* and the endpoints.
   * **Consequences, reported with the results.**
     * No method can be allocated N 64, 256 or 512. The grid keeps the two regimes the historical A100 study found:
       ABF's best rung at N = 16, and the selection methods' flat W_mid over N 64–2048. It also keeps a point in
       between and the fixed N.
     * With 4 seeds, a median W_mid is the mean of the 2nd and 3rd values. It is not identifiable as soon as 2
       seeds are censored.
     * The confirmation has 16 seeds instead of 32, so its intervals are wider than the CPU systems'.
     * Chosen and fixed-replica arms share seeds, so their comparison is paired.
2. **Experiment II, alanine φ: no per-phase timers or per-run device utilisation** (plan §6.5).
   * The alanine engine (`src/alanine/core1d_ala.py`, frozen) replays CUDA graphs and stamps the wall clock only at
     saves.
   * Reported instead: the steady-state ms/step, graph-capture time, process start and initial-ensemble cost per
     run, peak GPU memory, and the job's `nvidia-smi` state at start (PBS log).
   * The contention record is a covariate (§6.3), not the CPU repeat rule.
3. **Reporting: ABF-w10 moved to the supplementary material** (user decision, 2026-12-13 21:45 SGT, after every run
   and every analysis was complete).
   * **Change.**
     * Every main figure, main table and the main text compare the selection methods with ABF only, at the matched
       5 ps ramp.
     * ABF-w10 (the 10 ps-ramp strong-ABF configuration, alanine only) and its comparisons go to supplementary
       Tables S1–S2, Figure S1, the supplementary convergence figures and RESULTS §S.
   * **Unchanged.** Every analysis, run and summary:
     * The confirmatory families (§5) never contained ABF-w10.
     * The secondary comparisons with ABF-w10 (§5, §6.1) are still computed and reported in full, only in a
       different place.
     * ABF-w10 still enters the alanine wall-clock allocation as before.
   * **Reason.** ABF is the baseline the campaign's questions name. ABF-w10 changes the ramp as well as the method,
     so its contrasts with the selection methods are not matched.
4. **Reporting: the reaction-coordinate marginal error is read out with a KDE** (2026-12-17, after every run and
   every analysis was complete; exploratory metric, no confirmatory statistic involved). The user decided to use a
   KDE. The bandwidth rule below (h = σ₀ for every benchmark, hence h = 0.1 on B1–B3) was chosen by the analyst
   (Claude). After the B4 diagnosis (`docs/paper_campaign/B4_MARGINAL.md`) the user decided to keep the read-out as it
   is ("we keep as it", 2026-12-17).
   * **Change.** Convergence panel (c) and Figure 2 column 3 show e_ξ(t) = ‖p̂_t − u‖_{L²}, where p̂_t is the binned
     Gaussian KDE of the walkers' instantaneous histogram (exact heat kernel of the domain at the cell centres:
     periodic images on the circle, their product on the torus, Neumann images on the reflecting intervals). The
     evaluation bandwidth is the benchmark's calibration anchor σ₀ (`benchmarks.json` `selection_anchor.sigma0`:
     B1, B2, B3 0.1; alanine 0.15 rad), the same for every arm. Code: `scripts/paper_campaign/marginal.py`.
     * Before: panel (c) used the raw-histogram L2 (97 bins on alanine, 97 × 97 in 2-D), and Figure 2 column 3 the
       coarse-cell TV of the raw histogram.
     * Both are kept: the raw-histogram L2 as `exi_hist` (and the TV as `tv`) in the supplementary data, together
       with the KDE at (2/3)σ₀ and (4/3)σ₀ (`exi_kde_lo`, `exi_kde_hi`) and a supplementary figure that shows all
       four read-outs (`convergence/figures/supplementary/exi_estimators`).
   * **Unchanged.** Every run, Ī_F, e_F(T), every Table 1 statistic, every Experiment II quantity, and e_F, e_F′
     and the TV curves. No frozen calibration decision, confirmatory statistic or wall-clock quantity reads a
     marginal metric (checked in the code).
   * **Reason.** The raw-histogram estimator's sampling term (1 − 1/K)/(N w) is as large as the signal at the
     campaign's N and cell widths: 0.086 on alanine φ / ψ (N = 2048, 97 bins) and 0.341 on the 97 × 97 grid, against
     final medians of 0.09–0.10 and 0.341. The KDE's iid-uniform level at σ₀ is 0.029 (1-D) and 0.041 (2-D). The FR,
     Linear and Diffusion arms also act on a binned KDE; on B4 the FR arm's own selection bandwidth is σ₀, so there
     its selection estimator and the read-out coincide.
   * **Order of decisions (disclosed).** The KDE was proposed by the user. Before the bandwidth rule was fixed, the
     analyst looked at B4 under h ∈ {0.10, 0.15, 0.20, 0.67} rad and at B5 under h ∈ {0.15, 0.67} rad, each also
     with the raw histogram, in the windows 1–10, 10–30, 30–60, 60–100 and 1–100 ps. On B4 every sub-window
     comparison with ABF had the same sign at every h; B5's differences were within noise, so its signs carry no
     information. The σ₀ rule was then fixed, before B1–B3, B6 and the supplementary blocks were computed under any
     KDE. The windows of the reported sensitivity tables ([t₀, T/4], [T/4, T/2], [T/2, T], [t₀, T]; on alanine
     1–25, 25–50, 50–100, 1–100 ps) were set after that peek; they follow the campaign's existing check fractions
     rather than the peek's windows.
   * **Reference level.** The dotted line is the exact RMS of e_ξ for N independent uniform walkers under the same
     estimator (`marginal.iid_level`). It is not a bound: walkers that share ancestry after selection are not
     independent.

## 9. Freeze record

* freeze commit: **2cbc77e7e6d08c2d9f8082bc4dff6e2eade01d61** (2026-12-13 11:15 SGT), adding
  `results/paper_campaign/calibration/frozen.json` (sha256 f4d659f252d37436f8818708da03745892218b8a5517c7b930c9f55007b8c447)
  and the §3 table. Every tuned method of all six benchmarks was final with a frozen rung (safe, active).
* production job files, generated from frozen.json after the freeze commit and before any production run:
  `configs/paper_campaign/jobs_prod.json` (688 CPU runs, `make_jobs.py prod`) and
  `configs/paper_campaign/alanine_prod_{1d,2d}.yaml` (48 stages, `make_alanine.py prod`); every alanine stage was
  checked against frozen.json (knobs, ABF-w10 warm-up, RNG bases of §4, shared seed list per batch).
* Experiment II (Phase 5) configurations, `configs/paper_campaign/wallclock_{cpu,alanine}.json`: frozen by the Phase 5
  freeze commit (2026-12-13 13:48 SGT), which also makes §6.1–§6.5 and §8 items 1–2 binding. Only smokes ran before
  it (CPU 26478847, alanine 26479616). Phase 5 freeze commit **e641434b46494b7b97f2091252a8e67285be4bac**; sha256 `wallclock_cpu.json`
  136686e2e888d5f596746a4aa525a75f72c9affc236e80e7e767c169540c4a18, `wallclock_alanine.json`
  81585b9e28378db62ff0eaa254694865f44804dd0a3fd6db2450765c4cc29eea.
* analysis code: `scripts/paper_campaign/` at the freeze commit; the §5 statistics are `scripts/paper_campaign/stats.py`
  (tests `tests/test_paper_campaign_stats.py`)
* calibration decisions: `results/paper_campaign/calibration/*/decision.json` (sha256 recorded at freeze)
