# Wall-clock study on one A40: alanine dipeptide, ξ = φ, from N × T to 1 × NT (preregistration)

*Written 2026-12-05 and frozen (sha256 manifest `results/vanda_a40_alanine/freeze/design.json`), together with
`configs/vanda_a40_alanine/campaign.json`, after the A40 throughput probe and before any benchmark or production
run. Changes after the freeze are dated amendments at the end of this file.*

## 0. Why, and what was seen before writing

The Vanda A40 study of the gateway and LTA 150 K (`PREREGISTRATION.md`, `RESULTS.md`) measured wall-clock time to a
frozen accuracy over a ladder of walker counts at one sampling budget. Alanine dipeptide now has an accepted 1-D
configuration (ξ = φ, projected histogram ABF; `docs/ALANINE_BURNIN.md`), on which both Fisher-Rao schemes
accelerate ABF at N = 2048 and 100 ps (`docs/ALANINE_SMC_WFR.md`). This study applies the same recipe to it, with
three arms: ABF, ABF + birth-death, ABF + SMC-WFR.

Seen before writing:
* everything in `docs/ALANINE_BURNIN.md` and `docs/ALANINE_SMC_WFR.md` (N = 2048, 100 ps, 32 seeds per arm: the
  median e_F is 0.84 / 0.55 / 0.29 kJ/mol at 20 / 50 / 100 ps for ABF and 0.85 / 0.33 / 0.21 for both selection
  arms);
* the throughput probe, PBS job 1696320 (`results/vanda_a40_alanine/dev_probe/`): one 2000-step window per method
  and N from 1 to 8192, seed 0. A step costs 2.4-2.8 ms for N ≤ 128 (launch-bound) and 2.9 / 3.1 / 3.6 / 4.65 /
  7.2 / 13.1 ms at N = 256 / 512 / 1024 / 2048 / 4096 / 8192. The three methods cost the same within 1 %.

None of these contains a free-energy accuracy of a run of this study's ladder other than N = 2048.

## 1. Question

At a fixed sampling budget N × T_N = 204.8 walker-ns on one A40:
* which allocation (N, T_N), from many short walkers to one long walker, brings F(φ) to a given accuracy first in
  measured wall-clock time;
* how the three methods compare at every allocation, and at their own best allocations.

Everything here is **exploratory**: 8 seeds per arm, the best rung of a method is chosen and estimated on the same
seeds, and there is no confirmation stage. The first deliverable is the set of convergence curves.

## 2. Science (frozen, read programmatically)

* **System and engine.** Ace-Ala-Nme in vacuum, 300 K, BAOAB with 1 fs and friction 1 ps⁻¹, float64,
  `src/alanine/core1d_ala.py`. The engine keywords are those of `configs/alanine_smc_wfr/alanine_smc_wfr.yaml`,
  base + stage `S_phi_smc_A`, read by `ala_common.engine_base`:
  * histogram ABF with 97 bins, adaptive box with c_min 800, projected bias, 5 ps ramp;
  * selection every 0.5 ps from 0.5 ps at rate 0.05 ps⁻¹;
  * birth-death: KDE bandwidth 0.15 rad, score clip 2, at most 5 % of the walkers per opportunity;
  * SMC-WFR: 24 selection bins.
* **Budget and ladder.** B = 204 800 000 walker-steps (2048 walkers × 100 ps, the accepted configuration).
  N ∈ {1, 4, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192}, n_steps(N) = B / N, so T_N runs from 204.8 ns
  (N = 1) to 25 ps (N = 8192). The ladder is sparser below N = 64 because those rungs stop at the wall cap.
* **What is held fixed along the ladder.** Every engine keyword, in physical units: the 5 ps ramp, the 0.5 ps
  selection interval, the rate, c_min. Nothing is retuned per N.
* **Methods.** ABF at every N; the two selection arms at N ≥ 4.
  * Birth-death replaces at most ⌊0.05 N⌋ walkers per opportunity. That is 0 at N = 4 and N = 16, so the
    birth-death arm cannot act there. It is run anyway and reported as it falls.
  * SMC-WFR has no cap.
* **Initial ensemble.** N walkers thermalised independently for 20 ps in C7eq (`init_c7eq`), one ensemble per
  (N, seed), shared by the three methods of that seed. It is built once, in its own process, and its wall time is
  recorded.
* **Seeds.** The engine's dynamics seed and the initial-ensemble seed are the run seed. Benchmark 651000-651002,
  production 652000-652007 (fresh: neither range appears in any config, script or result path of the repository).
  The GPU engine is not bitwise reproducible across processes, so the methods of a seed share the initial ensemble
  but are otherwise paired only statistically.
* **Error.** e_F: the equilibrium-weighted, aligned L2 distance (kJ/mol) of the estimated F(φ) from the φ marginal
  of the accepted 2-D reference, on the cells within 8 kT (`ala_common.Scorer`, the metric of
  `docs/ALANINE_BURNIN.md` §5). The reference's own noise floor on this metric is 0.20 kJ/mol.
* **Thresholds.** loose 0.8, **mid 0.5**, strict 0.35 kJ/mol. At N = 2048 ABF passes them near 20, 55 and 85 ps.
  The strict threshold is 1.7 times the reference floor.
* **Saves.** 200 per budget at equal walker-step intervals (every 1 024 000 walker-steps), at every rung.

**The reference on Vanda.** `results/alanine/reference/reference.npz` is gitignored. It was rebuilt by
`scripts/vanda_a40_alanine/build_reference.py` from the tracked, float64-exact export
`deliverables/UROPS_2026_Alanine_CV/data/reference/reference_F2_kJ.csv` (sha256 checked). The φ and ψ marginals of
the rebuilt file equal the tracked `reference_1d.json` profiles exactly (max difference 0.0).

## 3. Timing

* **Unit.** One run = one seed = one fresh process on one A40. Runs go one at a time on the job's A40, the child
  pinned to two cores. The force and CV kernels are replayed as CUDA graphs, as in every alanine study.
* **Wall cap.** A run stops at the first save whose wall-clock stamp exceeds **900 s**. From the probe, the rungs
  N ≥ 1024 complete their budget (5.5-12 min) and the rungs N ≤ 512 stop at the cap, after about 290-360 ps per
  walker. A capped run's curve ends at the cap and is not extrapolated. An N = 1 run of the whole budget would
  take about 6.5 days.
* **Engine change.** `core1d_ala.py` gained the wall-clock stamp at every save (`wall_s_at_save`) and the opt-in
  `wall_cap_s`. Both are run control: no RNG draw and no state change. `wall_cap_s` is left out of the config
  hash. The 1-D, sampler and SMC-WFR tests pass with the change (37 tests).
* **Clocks.**
  * *timed*: from the engine's timed start;
  * *e2e*: from the launch of the process (imports, CUDA context, graph capture, loading the initial ensemble);
  * *full*: e2e plus the measured wall time of building the run's initial ensemble. This cost grows with N (about
    50 s at N = 2048 and 190 s at N = 8192 in the probe), so the full clock is the one that charges large N for
    its equilibration.
* **W.** For a threshold ε, W is the wall-clock at the first save after which e_F ≤ ε at every later save of the
  run. A run that ends above ε is censored (W = ∞, never imputed). For a capped run, "every later save" ends at
  the cap.

## 4. Stages

1. **Benchmark.** 2000-step windows, 3 repeats (the bench seeds), every method and N. Reported: steady-state cost
   per step over the second half of the window.
2. **Production.** Every rung and method, 8 seeds. Seed-major order; within a seed the arms are permuted by
   `default_rng(20261205 + seed)`. Two PBS jobs share the job list through atomic claims.
3. **Analysis** (`analyze.py`, `plot.py`).
   * Per arm: median and quartiles of W at the three thresholds on the three clocks, censored counts, final e_F.
   * Best rung per method: argmin over N of the median W_mid (censored = ∞, ties to the smaller N).
   * Ratios of the best rungs (birth-death / ABF, SMC-WFR / ABF, SMC-WFR / birth-death) with an unpaired
     10 000-resample percentile bootstrap (seed 20261205). With 8 seeds and selection on the same seeds these
     intervals are descriptive.
   * Threshold sweep on 25 log-spaced thresholds from strict / 1.25 to 2 × loose.
   * Figures: e_F against wall-clock at every rung with the three methods (three clocks); one curve per rung in
     one panel per method; the same against the simulated time per walker and against N × t; W against N;
     throughput.

## 5. Stopping rules

* A run is killed after 1800 s (twice the cap) and listed as missing.
* Cap: 70 A40 card-hours.
* Nothing is stopped, extended or re-selected because of which method is ahead.

## Amendments

**Amendment 1 (2026-12-07, after the first production pass, PBS jobs 1698269 and 1698270).** The save grid of
section 2 (200 saves at equal walker-step intervals) is too coarse in wall-clock at small N, where a step costs the
same 2.3-2.7 ms whatever N is. The interval was 8 000 steps (21 s) at N = 128, 16 000 (42 s) at N = 64, 64 000
(164 s) at N = 16, 256 000 (640 s) at N = 4 and 1 024 000 (47 min) at N = 1.

* **What went wrong.**
  * N = 1: the wall cap is checked at a save, and the first save lay beyond it. All 8 runs were killed by the
    1800 s guard and left no record.
  * N = 4 to 128: the runs completed, but W is only known to within one save interval. N = 4 stopped at its second
    save, 1250 s, past the cap.
* **Seen before this amendment:** the complete first pass (`results/vanda_a40_alanine/superseded/amendment_1/` for
  the rungs replaced, `prod/` for N ≥ 256), including its tables. In it the wall time to mid accuracy is about
  100 s for both selection arms and 165-190 s for ABF at every N from 64 to 1024.
* **Change.** The save interval is at most 4 000 steps, the value N = 256 already had (about 11 s of wall-clock):
  `amendment_1.max_save_steps` in `campaign.json`, applied by `plan.py` to production jobs. It changes the rungs
  N ≤ 128 and nothing at N ≥ 256.
* **Re-run.** N = 1, 4, 16, 64, 128, every method, the same 8 seeds and initial ensembles: 104 runs, about 27
  card-hours. The first-pass records of N = 4 to 128 were moved to `superseded/amendment_1/` and are not used. The
  records of N ≥ 256 are kept (their job signatures are unchanged).
* **Not changed:** the engine, its configuration, the budget, the cap, the thresholds, the seeds and every analysis
  rule. A save draws no random number and changes no state, so a re-run rung differs from its first pass only as
  two processes of the GPU engine differ.
* **Consequence for W.** W is read on the save grid, so the rungs now differ in resolution by at most a factor of
  about 6 (1.6 s at N = 8192 to 11 s at N ≤ 256) instead of 400.
* **Card-hours.** The first pass used about 62 card-hours, of which 8 were the killed N = 1 runs and their retries
  and several were a job waiting at the barrier. With the re-run the total is about 90, over the 70 of section 5.
  The cap is raised to 100 for this amendment.
* **Runner.** A run whose initial ensemble is still being built by the other job is now left for the next pass. In
  the first pass three such runs failed once and were retried.
