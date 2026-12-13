# Paper campaign: validation (Phase 2)

Status of every check of `EXPERIMENT_PLAN.md` §3, with the job that produced it. Hardware of every job below:
one NSCC ASPIRE 2A CPU node (`normal` queue, 128 cores, 2 × AMD EPYC 7713 64-core), numba envs `ltafl`
(Python 3.12.15) and the alanine env `deca26` (Python 3.11.17, torch CPU path, `CUDA_VISIBLE_DEVICES=""`).
Evidence: `results/paper_campaign/validation/<job>/` (regression JSON, one pytest log per file).

## 1. Bitwise regression: the new methods change no existing arm (plan check 8)

Job 26477310 (commit 92af57c0), `scripts/paper_campaign/validate.py regress`: the engines of the pre-campaign commit
1b98401a (extracted by `validate.py extract`) and the current engines run the same requests in one process on the
compute node's compile target.

| engine | arm | bitwise | selection events in the compared run |
|---|---|---|---|
| gateway (N 64, 4000 steps, γ 6, no ramp) | ABF | yes | 0 |
| | FR | yes | 20 |
| | Laplacian | yes | 33 |
| LTA 150 K (N 64, 1500 steps, rate 20, cap 0.1) | ABF | yes | 0 |
| | FR | yes | 46 |
| | Laplacian | yes | 292 |
| B2 (`threewell_numba` vs `meta_engine`, N 200, T 5) | ABF | yes | 0 |
| | FR | yes | 501 |
| alanine φ (CPU, 2 seeds × 16 walkers, rate 200) | ABF / FR / SMC | yes, config hash unchanged | 0 / [23, 25] / [16, 20] |
| alanine ψ | ABF / FR / SMC | yes, hash unchanged | 0 / [27, 31] / [21, 15] |
| alanine 2-D, kernel estimator | ABF / FR / SMC | yes, hash unchanged | 0 / [7, 13] / [3, 1] |
| alanine 2-D, histogram estimator | ABF / FR / SMC | yes, hash unchanged | 0 / [3, 13] / [0, 1] |

Every compared selection arm made events, so no pass is vacuous. The new arms (Linear, SMC, image kernel at wide
bandwidths, Diffusion in the alanine engines) ran in the same job, made events and stayed finite: gateway Linear 75,
SMC 10; LTA Linear 82, SMC 66; B2 Linear 536, Laplacian 3180, SMC 606; alanine φ Linear [37, 43], Diffusion [61, 61].

**Re-run after the alanine diagnostic `wmax_age` (2026-12-13).** The alanine engines now also record the windowed
family share (`wmax_age`, plan §4.2 step 4), which they computed and discarded before. Job 26477627 (commit 7edc6169,
A100 node's CPU, 53 s) re-ran the alanine regression against the same base: every row bitwise, config hashes
unchanged, the same event counts as above (`results/paper_campaign/validation/regress_alanine_7edc6169.json`).

## 2. Test suites (plan checks 1–7, 9–13 and the existing suites of every touched module)

Jobs 26477310 (commit 92af57c0) and 26477325 (commit fe57c60c), one process per test file.

| file | result | note |
|---|---|---|
| `test_paper_campaign_selection.py` (T1–T7, T9–T13) | 32 passed | new |
| `test_paper_campaign_alanine.py` (A1–A4) | 5 passed | new |
| `test_gateway_ladder_numba.py` | 37 passed, 1 skipped | |
| `test_lta_ladder_numba.py` | 39 passed, 1 skipped | |
| `test_parallel_lta.py` | 37 passed (26477325) | 26477310: 1 failure, the new key `fr_score_nearclip_frac`, now diagnostics-only |
| `test_parallel_gateway.py` | 35 passed, 1 failed (26477325) | 26477310: 12 more failures, the new key `sel_score_stats_cum`, now diagnostics-only; the remaining failure is pre-existing (below) |
| `test_gateway_numba.py`, `test_gateway_smc_numba.py`, `test_lrs_laplacian.py`, `test_lta_fr_stop.py`, `test_lta_validation.py`, `test_eqb_metrics.py`, `test_meta_engine.py` | all passed | |
| `test_alanine_1d.py`, `test_alanine_sampler.py`, `test_alanine_smc_wfr.py`, `test_alanine_marginal.py`, `test_alkanes_periodic.py`, `test_alkanes_density2d.py` | all passed | |
| `test_alanine_histogram.py` | 9 passed, 2 failed | pre-existing (below) |
| `test_parallel_benchmark.py` | 20 passed, 4 skipped, 2 failed | pre-existing (below) |
| `test_fr_controller.py` | 17 passed, 9 errors | **not run** (below) |

**Pre-existing failures.** Job 26477325 re-ran each remaining failure on the untouched base commit 1b98401a
(`git archive` of `src`, `tests`, `scripts`, `configs` with the data directories symlinked). Each fails identically
there, so none comes from the campaign code:

* `test_parallel_gateway::test_box_muller_bitwise_and_thread_invariance`: the numba Box–Muller normals differ from
  the pure-Python reference on this node's compile target. This matters for the Phase 5 wall-clock backend
  validation, which must be run, and pass, on the node type that runs the timing.
* `test_alanine_histogram` (two fixture tests): the kernel and histogram paths are not bit-identical to fixtures
  generated on another platform (differences of order 1 in the potential, i.e. diverged trajectories, not rounding).
  The same-process old-vs-new comparison of section 1 is the bitwise check that applies here.
* `test_parallel_benchmark` (two GPU-guard tests): they need `nvidia-smi` and a CUDA torch; this is a CPU node.

**Not run.** `test_fr_controller.py` errors at set-up on both trees: `cache/eri/framework_gard_tait.npz` (ERI
framework cache) is missing from scratch. The R2 controller is still covered for LTA FR by `test_lta_fr_stop.py`
(7 passed). The campaign's secondary LTA block runs R2 on Linear, Diffusion and SMC as well, so the Phase 2 smoke
includes those three arms under R2.

## 3. Smoke of the CPU benchmarks (gateway, B2, LTA)

Job 26477393 (commit bef58a93): `configs/paper_campaign/jobs_smoke.json`, 74 runs at production size and horizon
(gateway N 2048, T 40; B2 N 1000, T 200; LTA N 1024, 300 000 steps), smoke seeds 9700000-1 / 9710000-1 / 9720000-1
(never pilot or production seeds), all five methods at the anchor (FR with the accepted knobs γ₀, σ₀, clip and cap,
and the campaign's image KDE kernel; Diffusion a = 1/λ₁; SMC at γ₀), FR and Linear at every σ rung, LTA FR / Linear / Diffusion / SMC also under the R2 stop. Hardware:
one node of 2 × AMD EPYC 7713, 74 single-threaded processes at once. 74/74 finished, 0 failed, 537 s wall, 7.46 core-h.

`scripts/paper_campaign/smoke_check.py` → `results/paper_campaign/smoke/summary.{json,md}`: **PASSED, 0 problems.**
For every (benchmark, seed):
* every result loads through the accepted loader with all contract keys, and M, C and e_F(t) are finite;
* force evaluations are equal in all arms, and selection opportunities are equal in every fixed-schedule arm;
* every save before an arm's first replacement is bitwise equal to the ABF arm's (M_all, C_all; LTA also M_prod,
  C_prod), and for LTA every save before step 20 000, in every arm (pairing up to the first selection event). The
  number of saves this covers (minimum / median over arms and seeds): gateway 11 / 16 (early log-spaced saves), LTA
  37 / 37, but B2 only 1 / 2 (saves every 0.5 with selection from t = 0, so the first replacement comes before the
  second save). For B2 the pairing evidence is therefore T7 (zero strength reproduces ABF bitwise over a whole run)
  and the bitwise regression of section 1, not this check.

Two seeds per cell is a smoke, not a comparison; the numbers below are recorded only to show every arm is alive and
to size the calibration. Medians over the 2 seeds:

| benchmark | ABF I_F | FR (anchor) I_F / ABF | Linear (anchor) | Diffusion (anchor, a = 1/λ₁) | SMC-FR | FR R | Diffusion R, near-clip |
|---|---|---|---|---|---|---|---|
| gateway | 0.0216 | 0.915 | 1.34 | 1.02 | 0.683 | 2.59 | 65.2, 0.27 |
| B2 | 0.0760 | 1.59 | 1.61 | 1.32 | 1.50 | 2.25 | 33.7, 0.48 |
| LTA 150 K | 0.283 kJ/mol | 0.468 | 0.405 | 1.19 | 0.431 | 0.77 | 10.1, 0.43 |

At the anchor bandwidth (0.1) the Diffusion score is noise-dominated (near-clip fraction 0.27 to 0.48, turnover 13 to
25 times FR's, gateway windowed ESS 0.135 < 0.15). The calibration's wider σ rungs are where its optimum can lie.

**Linear convention (plan §1, rule fixed before these numbers): the mirror convention stays.** At the gateway anchor
rung, the share of replacements not chosen by score is 0.837 for Linear and 0.848 for FR (−1.1 percentage points;
the rule recentres Linear only above +10). At the other σ rungs it is 0.835 / 0.839 / 0.865 for Linear against
0.837 / 0.852 / 0.886 for FR. The high share for both is a property of the accepted gateway pool law: most
opportunities have one-sided events (a death with a uniform survivor copy, or a clone displacing a uniform survivor).
Any arm with sparse events has a share near 0.84, so the rule had little power to separate FR from Linear
(recorded in LIMITATIONS.md); the decision stands as predeclared.
At N 2048 the residual mean score is small for both: gateway 0.0048 (FR) and 0.0104 (Linear) per opportunity; B2
0.0078 and 0.0078.

**R2 arms (LTA).** FR, Linear, Diffusion and SMC run under the R2 stop end to end. Every run stopped with reason
"established": FR at t = 18.5 / 20.5, Linear 19.0 / 19.5, SMC 18.5 / 19.5, Diffusion 41.0 / 38.5 (of 60), and
turnover falls accordingly (FR 0.77 → 0.38, Linear 0.80 → 0.41, SMC 1.06 → 0.42, Diffusion 10.1 → 6.4). Together with `test_lta_fr_stop.py` this covers the secondary LTA block, since
`test_fr_controller.py` cannot run (section 2).

## 4. Physical checks

* **Gateway Var(Y | x) recorder** (`scripts/paper_campaign/phys_check.py` → `results/paper_campaign/smoke/phys_check.json`):
  pooled over both smoke seeds and every save at t ≥ 10, per x-bin variance of y against the Euler–Maruyama closed
  form at h of `src/gateway_validation.bin_averages` (independent harness). All 180 bins have ≥ 1836 samples.
  **PASSED for all 11 arms:** median |relative error| 1.3–2.2 %, RMS z 0.91–1.39 (flat within-bin weight; Gibbs
  weight within 0.04 of it), RMS z of the conditional mean 0.93–1.28. RMS z slightly above 1 is expected from
  correlation between saves. Cloning copies (x, y) together, so every arm reproduces the conditional law.
* B2 engine = `meta_engine.py` bitwise (section 1).
* Alanine 2-D frozen mode: zero-field guard and curl checks in A4; the sign check and the clip-fraction-0 requirement
  run with the reference build (Phase 3).

## 5. Smoke of the alanine cases (A100)

Jobs 26477408 (φ, ψ: 16 seeds × 2048 walkers per process) and 26477434 (2-D: 8 × 2048), 10 ps, all five methods at
the anchor (fr_rate 0.05, bandwidth 0.15 rad, Diffusion a = 1, image kernel), CUDA-graph replay, one A100-SXM4-40GB
each. Check: `scripts/paper_campaign/alanine_smoke_check.py` (run in the `ltafl` env: the historical analysis helpers
need Python ≥ 3.12) → `results/paper_campaign/alanine/smoke_summary.{json,md}`. **ALANINE_SMOKE_CHECK PASSED, 0
problems**:

* every run file loads with finite PMFs; force evaluations are equal across the five methods of each stage;
* every selection arm made events on every seed; near-clip and cap-hit fractions lie in [0, 1]; no force clipping;
* medians at 10 ps (events / N; near-clip fraction; windowed ancestor ESS minimum):

  | stage | FR | Linear | Diffusion | SMC-FR |
  |---|---|---|---|---|
  | φ | 0.14; 0.03; 0.85 | 0.28; 0.15; 0.75 | 0.35; 0.29; 0.72 | 0.17; –; 0.84 |
  | ψ | 0.07; 0.005; 0.92 | 0.09; 0.002; 0.88 | 0.36; 0.27; 0.72 | 0.07; –; 0.91 |
  | 2-D | 0.15; 0.03; 0.86 | 0.32; 0.23; 0.72 | 0.41; 0.40; 0.71 | 0.18; –; 0.85 |

* as on the CPU benchmarks, Diffusion at the anchor (σ₀, a = 1/λ₁) has 27–40 % of its walkers at the clip and the
  highest turnover: its score is noise-dominated there, which the calibration ladder (down to κ₀/64 and up to
  σ = 1.18 rad) is built to reach;
* I_F over [1, 10] ps differs by at most a few per cent between methods (10 ps is far too short to rank them; the
  smoke checks plumbing, not performance);
* cost: 23.2 ms per step (1-D, 16 × 2048), 18.1 ms (2-D, 8 × 2048); peak GPU memory 1.06 / 2.27 GiB.

The φ and 2-D smoke run files record no commit (`git=` empty): compute nodes have no git binary. Fixed during the
smoke: `git_provenance` now reads `.git` directly (commit 1359ae41); the ψ stage, which started after the fix,
records 2206c445, and every later run records its commit. `scripts/paper_campaign/audit.py alanine` also recomputes
each run's engine config hash from the stage file (the hash covers every knob at a non-default value): it matches for
the smoke ψ stage and the first pilot stages.

All smoke stages ran before the alanine engines gained the `wmax_age` key (a diagnostic; bitwise regression in §1),
so the smoke run files do not carry it; every Phase 3 run does.

## 6. Open items of Phase 2

None. The alanine mean-force references and the 2-D sign check run in Phase 3 (job 26477627), with the acceptance
rules of `scripts/paper_campaign/make_alanine.py` evaluated by `scripts/paper_campaign/alanine_reference.py`.

## 7. Alanine mean-force references (Phase 3, job 26477627)

**Initial ensembles of the reference runs.** `ref_phi` and `ref_psi` start from `reference_tilted`: walkers drawn from
the 2-D reference density tilted by the frozen bias, F_ref − V_frozen, so that the run starts near its own
stationary law. The init is then thermalised for 2 ps without bias (`init_equil_ps`, the engine's init routine).
Measured on the saved init files:

* `ref_psi`: P(φ > 0) = 0.321 against 0.321 for the tilted target. The hidden φ mode is slow and survives the
  thermalisation.
* `ref_phi`: P(φ > 0) = 0.335 against 0.495, and the φ marginal has holes near the barriers. The unbiased 2 ps
  moves walkers placed on the flattened barrier regions down into the basins.

Consequence: `ref_phi` starts further from its stationary law than intended. The run then relaxes under the frozen
bias, and the accumulators pool only [10, 100] ps. The acceptance rules (`alanine_reference.py`: half-window RMS
z < 1.5, ψ's hidden φ > 0 flat, no clipping) detect any non-stationarity left in that window. Decision: recorded, not rerun.

**1-D references: accepted** (16 seeds × 2048 walkers, 100 ps, frozen bias; pooled over [10, 100] ps; commit 8626adb6):

| reference | half-window RMS z (accept < 1.5) | bins | clip | hidden φ > 0 (ψ only) | median / max SE of the mean force |
|---|---|---|---|---|---|
| φ | 1.06 | 97 / 97 | 0 | — | 0.020 / 0.052 kJ mol⁻¹ rad⁻¹ |
| ψ | 0.91 | 97 / 97 | 0 | 0.3211 → 0.3210 (diff −0.00009 ± 0.00007, within 3 SE) | 0.030 / 0.114 kJ mol⁻¹ rad⁻¹ |

**2-D reference: accepted** (8 seeds × 2048 walkers, 100 ps, frozen bias `ref2d_cap10kT_sm0.15`: the 2-D reference
F capped at 10 kT and smoothed at 0.15 rad, so 70 % of the cells sit at the cap; commit decc6687): half-window
RMS z 1.08 (∂_φ) and 1.08 (∂_ψ) over the 4864 of 9409 bins with ≥ 1000 counts in both halves; no clipping. The
2-D mean-force reference is defined on those bins only.

**2-D bias sign: pass.** 8 seeds × 10 ps from the reference equilibrium, once under the frozen bias and once at zero
bias: median KL of the (φ, ψ) histogram from uniform over [5, 10] ps 1.995 (frozen) against 2.991 (zero), frozen
lower in 8 / 8 seeds.

`scripts/paper_campaign/alanine_reference.py` → `results/paper_campaign/alanine/reference/{mean_force_ref.npz,
summary.json}`: **ALANINE_REFERENCE ACCEPTED** (job 26477627 ended 05:04, rc 0).

Cost: the two runs shared one A100 at 51.0 ms/step each (1.59 ms per seed-step, against 1.46 for one 16-seed
process alone), so two processes per GPU give no throughput; production runs one batch per GPU. The 2-D sign pair
confirms it for 8-seed 2-D processes (40.4 ms/step each while sharing, against 18.0 alone).

## 8. Phase 5 CPU wall-clock backends (plan §6.2 identity gates)

`src/parallel/gateway_parallel.py` and `src/parallel/lta_parallel.py` run all five methods with either KDE kernel
(merge 3acf3f88 of branch `paper-campaign-phase5-backends`, code commit ab0b2d02). Defaults (abf / fr, historical
kernel) are unchanged.

* Job 26477834 (`phase5_backend_validation.sh`, AMD EPYC 7713, 16 dedicated cores per process): **PASSED 32/32**.
  Gateway N 2048, 160 000 steps, 1000 opportunities; LTA N 1024, 12 000 steps, 2341 opportunities; production
  doses; 5 methods × 2 kernels (× 2 bandwidths for the KDE methods). Replay mode is bitwise identical to the
  production `run_arm` at threads 1, 4 and 16, and counter mode is bitwise identical across threads 1, 4 and 16.
  Every selection arm made ≥ 20 events (gateway 745–5641, LTA 47–415). Per-case record:
  `results/paper_campaign/validation/26477834/backend_validation_summary.json`.
* Suites: `tests/test_paper_campaign_parallel.py` 44 passed (login node, threads 1 and 4: it needs
  `NUMBA_NUM_THREADS` and `OMP_NUM_THREADS` ≥ 4, which `scripts/laplacian_baselines/nscc/env.sh` sets to 1, and
  fails rather than skips otherwise); `test_parallel_lta.py` 37/37; `test_parallel_gateway.py` 35/36 on the changed
  tree (job 26477833) and on a snapshot of the base f3bf9d7e (job 26477793): the same Box–Muller test fails at the
  same assertion on both, the pre-existing failure of §2.
* The LTA backend now refuses the R2 stop and the FR controller (it never supported them); the R2 block is not a
  wall-clock arm.
* The timing runs in these jobs shared a node (eight cases at once), so they are not Experiment II numbers.

## 9. Smoke of the production alanine path (job 26477842)

`make_alanine.py prod-smoke` → `configs/paper_campaign/alanine_psmoke_{1d,2d}.yaml`: the φ and 2-D batch-0 stages
of the production generator (`prod_stages`, the same code `make_alanine.py prod` uses on frozen.json) at synthetic
knobs (tuned methods at the anchor, SMC at the FR rate), 2 ps, unused labels and streams. **PASSED.**

* `ala_inits.sh` built one init file per batch; `ala_queue.sh` ran all 12 stages (6 arms × 2 cases, rc 0), and
  every arm of a batch loaded that batch's one file (runner log).
* Every selection arm made events (φ: FR 812, Linear 2105, Diffusion 2194, SMC 1148; 2-D: 648, 1511, 1272, 893);
  no clipping; 1.05 GiB (φ, 16 seeds) and 2.27 GiB (2-D, 8 seeds) peak.
* `audit.py alanine` passed on both stage files (manifests, seeds, horizon, engine method, config hash, commits with
  no engine diff between them).
* `collect.alanine_prod_runs(cv, "psmoke")` mapped the six arms from the stage names, checked them against the
  engine method and the ABF-w10 warm-up, and gave 16 (φ) / 8 (2-D) seeds per arm with finite Ī_F.

## 10. Alanine wall-clock layer (Phase 5; job 26478169)

`scripts/paper_campaign/wc_alanine.py` (run by the historical runner with `ALA_COMMON=wc_alanine`): the campaign's
Experiment I engine settings with the arm's knobs, one seed per process. Checks:

* Its scorer (`ala_common.Scorer`) equals the campaign e_F that froze the Experiment II thresholds
  (`calibrate_alanine._refs` + `analyze_alanine_burnin._aligned_l2_batch`) bitwise: maximum difference 0.0 over
  101 saves × 8 seeds of a φ pilot file.
* Smoke (2 seeds × 6 arms, N 2048, 3 ps, synthetic anchor knobs, output root `results/paper_campaign/wallclock/
  alanine_smoke`): **12/12 runs complete**, every arm of a seed from one initial ensemble; selection arms made
  80–245 events. Steady-state cost on NVIDIA A100-SXM4-40GB + 2 pinned host cores of an AMD EPYC 7713 node:
  3.96–4.08 ms/step for all six arms (ABF 3.97), so selection at N 2048 costs within noise on the A100. A 100 ps
  fixed-replica run takes ≈ 7 min.
* The first smoke (job 26478028) ran only its initial ensembles: the runner reserves the wall cap + 300 s per run, and
  the smoke had inherited the 3600 s fixed cap. Caps are now 1500 s (fixed) and 300 s (smoke).

## 11. CPU wall-clock layer (Phase 5; job 26478847) — DRAFT

`scripts/paper_campaign/wc_cpu.py` with `configs/paper_campaign/wallclock_cpu.json` (status DRAFT): Experiment II
on CPU for gateway and LTA 150 K. Job kinds: fixed, bench, pilot, confirm, law and equal. The engine is Experiment
I's `engine_cfg` plus the arm's frozen knobs, carried unchanged to every N. From the historical Experiment B code it
imports leaves only:

* `expB_common`: save grid, run adapters with a hand-built spec, persistent W / W_interp / Ibar_F^wall, host info,
  run files, and a ledger with an explicit path.
* `expB_alloc`: registry with an explicit root, idle sample, `taskset` launch, the 1 Hz monitor, contention.

It uses no Experiment B configuration, scheduler or gate. Results go to `results/paper_campaign/wallclock/cpu`, and
caches go to scratch outside `$HOME`.

Hardware. One exclusive NSCC node, x1001c1s3b1n1 (queue qdev):

* 2 × AMD EPYC 7713 64-Core, 256 logical cpus (SMT 2, sibling = c + 128).
* NPS4: 8 NUMA nodes of 16 cores. L3 group of cpu 0 = 0-7,128-135.
* `wc_cpu.py topology`: **matches** the config's CCD layout (CCD i = cores 8i..8i+7 + siblings).
* The driver and the monitor run on the reserved CCD 15.
* Every timing number below is from this node.

Commit b471f520. Node time 10 min 54 s (≈ 23 core-hours). **WC_CPU_SMOKE PASSED.**

* **Tests**: `tests/test_paper_campaign_wc_cpu.py` 16/16 on the node. They cover:
  * plan sizes and seed blocks (disjoint, and disjoint from the alanine blocks);
  * per-seed order `default_rng(20261213 + seed)`;
  * endpoints on synthetic curves;
  * default paths (nothing under `results/final_campaign`, `configs/final_campaign` or `$HOME`);
  * frozen knobs == Experiment I's builder for 5 arms × 2 systems.
* **Provisional frozen file**: `freeze.frozen_table`, gateway + LTA only, written under the smoke output directory
  (never at `calibration/frozen.json`).
* **Runs**: 0 failed.
  * Tiny fixed: 20/20 (gateway 160 000 / LTA 40 000 steps, N_fixed, 16 threads on a CCD pair, counter noise).
  * Tiny bench: 60/60 (N 16 and 256; serial, t 1, t 16).
  * Equality: 10/10 replay runs plus 2 Experiment I references.
* **Contention** (expB rule `expB_alloc.contention`, scope own, threshold 0.10, 1 Hz monitor): it flagged 22 of the
  94 monitored windows.

  | kind | gateway | LTA |
  |---|---|---|
  | fixed | 4/10 | 0/10 |
  | repeats of the 4 flagged fixed runs | 0/4 | — |
  | bench | 11/30 | 5/30 |
  | replay (equality) | 2/5 | 0/5 |

  By window length the counts are: under 5 s 18/64; 5-20 s 2/20; 20 s or more 2/10. The repeats reproduced the first
  runs' science bitwise, which checks counter-mode reproducibility.

  The flags come from the telemetry, not from foreign load on this exclusive node:
  * The run's own ticks exceed what its cores can supply in one interval and fall short by the same amount in the next.
    In gateway FR s9941901, the 16 run cores showed own 1982 against busy 1604 jiffies (1600 possible), then own 1220
    against busy 1598.
  * The rule sums max(busy - own, 0) per interval, so this phase skew adds up to foreign busy.
  * The net per-cpu foreign busy over the window, max(Σ(busy - own), 0) / Σ total, is ≤ 0.007 on all four flagged
    windows of 5 s or more:
    * the two 353-s gateway replays: 0.007 net (expB 0.115 and 0.149);
    * the two 11-s LTA serial bench windows: ≤ 0.005 net (expB 0.11-0.14).
  * Under 5 s the 1 Hz telemetry cannot resolve 0.10 either way. The net statistic still reaches 0.14 on the 3-s fixed
    windows (skew at t0 on the run's first core, which carries the main thread) and 0.68 on a 0.2-s bench window.

  **Consequence for production had the expB rule been kept** (superseded by the decision below):
  * Fixed runs (30-49 s) are unaffected.
  * Bench windows at large N with 16 threads (about 3 s for gateway at N 2048) and short endpoint windows (W_loose)
    will be flagged at about the smoke's rate.
  * Bench is not repeated: it takes the median of 3 over all windows and records the uncontended count.
  * Pilot and confirmation runs are repeated up to twice. Here the repeats cleared 4 of 4.

  **Decision (2026-12-13, final): the net rule with an 8-s minimum window** (`wc_cpu.net_contention` and
  `window_verdicts`; config `contention`):
  * A window is contended iff, on any of the run's cpus (cores and their SMT siblings), the net foreign busy over the
    window exceeds 0.10: max(Σ(busy - own), 0) / Σ total. Summing over the window lets the own-tick skew between
    adjacent intervals cancel.
  * The context-switch criterion (> 5 involuntary switches per thread-second) is unchanged for assessed windows.
  * **Minimum window: 8 s.** A shorter window is never assessed on its own and never contended; a context-switch rate
    above 5 is only recorded in its reasons.
  * **Endpoint windows inherit.** Each window carries its source:
    * The whole run is assessed over [t0, t0 + wall_total] (source *own*).
    * An endpoint window [t0, t0 + W_eps] of 8 s or more gets its own verdict (*own*); a censored W_eps means the
      whole run.
    * A shorter endpoint window takes the whole run's verdict (*inherited*). Fixed, pilot and confirmation runs last
      about 30 s or more, so their whole run is always assessable.
    * If the whole run itself lasts under 8 s (bench windows, a pilot run that ends early), every window is *short*:
      not contended and never repeated.
    * Records store `contention_status` and `contention_source`.
  * **Repeats:** a fixed, pilot or confirmation run is repeated (up to 2 times) if any window assessed on its own (the
    whole run, or an endpoint window of 8 s or more) is contended or unknown (`needs_repeat`).
  * **Replicate choice:** per seed and endpoint, the analysis takes the first replicate whose verdict (own or
    inherited) is uncontended or short. If none is, it uses the last replicate and flags it; the seed is never
    dropped. Every summary reports `flagged_seeds` (allocation, W\*, bench; law runs are untimed, so 0).
  * Every record keeps the expB per-interval verdict as the covariate `contention_expB`.

  **Why 8 s.** The warm-up leaves an own-tick skew across the window's leading edge, which the window sum does not
  cancel. On the 14 gateway fixed smoke windows (3 s) the largest per-cpu net foreign was median 20 and max 58
  jiffies (1 jiffy = 0.01 s). Taking that skew as a fixed amount, the projected net would be:
  * at 5 s: max 0.116, 3 of 14 runs above 0.10;
  * at 6 s: max 0.097;
  * at 8 s: max 0.072;
  * at 10 s: max 0.058.

  LTA (26-29 jiffies) stays ≤ 0.06 at 5 s.

  **Re-score of the smoke with the final rule**, offline on the login node from the node's saved telemetry and the
  records' stored endpoints. The records are unchanged.
  * output: `results/paper_campaign/wallclock/cpu_smoke/26478847/contention_rescore.json`;
  * command: `wc_cpu.py --out-root <smoke> rescore-contention`.

  | 94 whole-run windows | final rule | expB covariate |
  |---|---|---|
  | contended | **0** | 22 |
  | unknown | 0 | 0 |
  | short (< 8 s) | **74** | — |
  | uncontended | 20 | 72 |
  | repeats triggered | **0** | (22 under the old trigger) |

  * The 74 short windows are the 14 gateway fixed (3 s), 10 LTA fixed (6 s), 30 gateway bench and 20 of the LTA
    bench windows: the smoke's fixed horizons are 10-13 % of the production ones.
  * The 20 uncontended windows are the 10 LTA bench windows of 11 s and the 10 replays (89-353 s). Their largest net
    foreign busy is 0.018.
  * Endpoint windows (34 records with endpoints):
    * W_loose: 7 own, 3 inherited and 24 short, giving 10 uncontended and 24 short;
    * W_mid and W_strict: 10 own and 24 short each, giving 10 uncontended and 24 short;
    * the expB covariate would have flagged 5, 4 and 5 of them.
  * Production fixed runs (30-49 s) are assessable on their own. Bench windows at large N with 16 threads (about 3 s
    for gateway at N 2048) are short, which is harmless: bench takes the median of its 3 repeats and records
    `n_uncontended`, `n_short` and its count of not-acceptable windows.

**Equality check (a)**. Each method at the frozen rung runs through the layer in replay mode (8 threads, one CCD):

* same seed, horizon and save grid as the pilot record `results/paper_campaign/pilot/<bench>/<cell>/s<seed>.npz`
  (gateway s9800000, 1.6e6 steps; LTA s9820000, 300 000 steps; 225 saves each);
* SMC-FR has no pilot cell: its reference is a fresh `cells.run` (Experiment I's path, diagnostics on) at the frozen
  SMC knobs, same seed and horizon.

Every science key of the layer's result is bitwise equal (dtype, shape, bytes): 20 keys for gateway, 24 for LTA. So
are e_F (layer scorer vs `metrics.errors` on the reference) and Experiment I's Ibar_F: maximum |difference| 0.0 in
each case.

| system | ABF | Diffusion | Linear | FR | SMC-FR |
|---|---|---|---|---|---|
| gateway: selection events | 0 | 4 022 | 8 484 | 3 987 | 22 734 |
| gateway: Ibar_F (Exp I) | 0.020700 | 0.016404 | 0.019728 | 0.014811 | 0.009024 |
| LTA: selection events | 0 | 871 | 998 | 976 | 13 113 |
| LTA: Ibar_F (Exp I, kJ/mol) | 0.3361 | 0.0848 | 0.0636 | 0.0718 | 0.0770 |

**Check (b)**. The layer's scorer equals `metrics.errors` on the four pilot records per system (ABF and the three
tuned rungs, 225 saves each): maximum |difference| **0.0** for e_F and e_Fp.

**Throughput** (wall per walker-step after the warm-up, second half of the run; AMD EPYC 7713, 16 threads on one CCD
pair, counter noise, two seeds each):

| system (N, steps) | ABF | Diffusion | Linear | FR | SMC-FR |
|---|---|---|---|---|---|
| gateway (2048, 160 000) µs | 0.0090, 0.0091 | 0.0092, 0.0093 | 0.0095, 0.0094 | 0.0097, 0.0096 | 0.0090, 0.0094 |
| LTA (1024, 40 000) µs | 0.142, 0.146 | 0.156, 0.155 | 0.160, 0.156 | 0.157, 0.153 | 0.145, 0.153 |

So a full Experiment I horizon takes 29.6-31.8 s (gateway) and 44.9-49.1 s (LTA) per run on 16 cores. This is
extrapolated from 10 % (gateway) and 13 % (LTA) of the horizon, with two seeds. Selection adds about 7 % (gateway) and
10 % (LTA) to ABF's cost at N_fixed on the two-seed means; the worst seed pair adds 8 % (FR) and 13 % (Linear).

**W\* (decided 2026-12-13: by rule, an analysis output, never an input)**. W\* is the smallest, over the five arms,
of the median completion wall time of the 16 fixed-replica runs, floored to whole seconds. Per seed it uses the first
replicate that is uncontended or short for the whole run. If there is none, it uses the last replicate, flagged and
counted in `flagged_seeds` (the smoke: 0 for both systems).
* Command: `wc_cpu.py w-star --system <s>`, which writes `<out>/<system>/fixed/w_star.json` with every arm's walls,
  replicates and verdicts, the argmin arm, and Ibar_F^wall(W\*) of every fixed and confirmation run.
* Expected from the throughput above: about 29 s (gateway) and 44 s (LTA).
* As a check of the code on the smoke's short fixed runs (10 % and 13 % of the horizon), it gives 2 s for gateway
  (ABF median 2.97 s) and 5 s for LTA (ABF median 5.87 s); AMD EPYC 7713.

**Run signature (2026-12-13)**. A record's signature covers only what changes the run (`wc_cpu.signature_inputs`):
* every job field except the analysis-only censoring cap (N, n_steps, seed, replicate, implementation, threads,
  noise, mode, timeout, grid, n_pre);
* the save grid;
* the engine spec (Experiment I's engine_cfg with the frozen knobs, T_K, backend);
* the engine sources, `benchmarks.json`, `cells.py`, `expB_common.py` and `expB_alloc.py`;
* the source text of the layer's run-path functions.

The config file, thresholds, W\*, the allocation and law rules and the docs are not included. Editing them never
stales a finished run (tests W9).

Two guards keep this safe (tests W10):
* Endpoints are computed at finalize with the thresholds of that time, and every record now stores them.
  `decide-allocation` and `law-summary` refuse records scored with other thresholds. Such records are re-scored with
  `wc_cpu.py rescore-endpoints --system <s> --kind <k>`, with no rerun (tests W12):
  * it recomputes W, W_interp, force evaluations and censoring from each record's stored e_F and wall arrays
    (`<base>.ef.npz`), keeping the threshold-independent keys;
  * for timed records with telemetry it also recomputes the window verdicts;
  * each rewritten record gets a `rescored` history entry.

  Run dry with `--force` on the smoke's 34 records that have endpoints, it reproduced every stored endpoint exactly
  (34/34) and wrote nothing.
* `w-star` sets `problem` and exits nonzero unless every arm accounts for the whole fixed seed block at N_fixed and
  the fixed horizon. It still keeps the computed value.

The signature still changes if the source of a run-path function in `wc_cpu.py`, or `expB_common.py`,
`expB_alloc.py`, `cells.py` or `benchmarks.json`, is edited. None of them may change after the first production run.

The smoke's records carry signatures of the old scheme, so the new code reads them as stale. That matters only for
resuming in that directory.

A login-node end-to-end check exercised the new run-time code: 2 timed gateway runs (N 16, 3200 steps, 2 threads;
AMD EPYC-Milan VM).
* The child's signature matched the driver's.
* Under the 5-s rule, the shared login node once pushed a short window over the context-switch criterion (6.5
  involuntary switches per thread-second), which queued a repeat.
* Under the final 8-s rule, short windows are never contended. In the final pass both runs' windows were short, and
  no repeat was queued.
* `contention_expB` was recorded. The endpoints store their thresholds and no longer carry W\*.

No PBS re-check was needed: every verdict change was re-scored on the node's own telemetry, and no engine code
changed.

**Bench smoke** (one repeat, N 16 and 256; median µs per walker-step of the fastest implementation; AMD EPYC 7713):

* Gateway N 16: t 1 0.091-0.109 and t 16 0.099-0.104 (within 10 % of each other; t 1 is the fastest or wins the 3 % tie for FR, Linear and SMC-FR); the serial engine is 0.115-0.141.
* Gateway N 256: 0.013-0.014 (t 16); parallel t 1 0.080-0.094; serial 0.12-0.18. These are short windows (62 500 steps); production windows are 10 % of B.
* LTA N 16: 0.54-0.64 (t 16); the serial engine 1.43-1.65 is faster than parallel t 1 (1.80-2.05).
* LTA N 256: 0.16-0.19 (t 16).

**Other timings**:

* Replay mode is bound by its serial noise generation: 353 s for gateway at 1.6e6 steps (any thread count), 89-96 s
  for LTA at 8 threads.
* The SMC-FR references took 437 s (gateway) and 499 s (LTA): serial, diagnostics on.
* The uniform-draw timer of the selection, `t_sel_uniform_draw_s`, was 0.0006-0.0011 s per run on the node (gateway,
  N 16) and 0.017 s at N 2048. The 0.05 s once seen on the login node was a cold-numba-cache artefact; the tasks warm
  the cache first.

Provenance:
* The smoke ran the worktree at commit b471f520, recorded in every run record. The PBS wrapper log's "commit
  8bd7a7f8" is the main tree's HEAD.
* No file was written under `results/final_campaign`, `configs/final_campaign` (main tree and worktree) or
  `~/.cache` (checked with `find -newermt`).

Decided 2026-12-13, recorded in the config's doc fields:
* the pilot cap of 60 s, horizon factor 1.15 and cap at B;
* the seed blocks;
* the tie rules of `allocation_rule`;
* the law check on ABF and FR only. Every method's selection path is already bitwise-validated in replay mode (job
  26477834 and equality check (a) above);
* W\* by rule;
* the net contention rule: an 8-s minimum window, endpoint windows inheriting the whole run's verdict, a repeat on any
  contended window assessed on its own, and flagged (never dropped) seeds;
* the threshold re-score command.

Not run (config still DRAFT until the freeze): bench, pilot, fixed, confirm and law. The pilot → allocation → confirmation → law-summary chain was exercised only at toy sizes, on the login node
(plumbing, no timing).

## 12. Alanine wall-clock layer, option (b) (Phase 5) — DRAFT

`scripts/paper_campaign/wc_alanine.py` v2 with `configs/paper_campaign/wallclock_alanine.json` (status DRAFT), run by
the historical runner with `ALA_COMMON=wc_alanine`. Blocks: bench, pilot, decide, confirm, w-star. The design is
PREREGISTRATION §6.3 and §8.1.

**Runner path checks** (code reading, then the smoke below):

* **`wall_cap_s` stops the run.** The runner passes the job to `child.py`, which calls `wc_alanine.run_child`. That
  puts `wall_cap_s` into `Ala1DSimConfig`, and `core1d_ala` (line 605) stops after the first save whose
  timed-clock stamp exceeds the cap. `steps_done < n_steps` and `truncated = 1`.
  * The cap is run control only: no RNG draw and no state change, and it is not in the config hash. So a capped run
    is a prefix of the uncapped one. The 'shared' role relies on this.
  * The overshoot is at most one save interval: ≈ 3.3–4.2 s at 1000 steps per save.
* **Runner reservation.** The runner starts a job only if (`wall_cap_s` + 300 s) fits before the walltime minus
  120 s. Initial ensembles reserve 600 s and bench windows 340 s.
  * In a 2 h gdev job that leaves 7080 s. A pilot or chosen run reserves 780 s at W_cap 480; a fixed run reserves
    900 s at the 600 s guard (1800 s at the earlier 1500 s cap).
  * The runner makes one pass over its list and **exits 0 when it skips jobs** that do not fit or whose initial
    ensemble is missing. This is why smoke 26478028 ran only its initial ensembles. So every task now ends with
    `wc_alanine.py check-list`, which exits nonzero on a gap.
  * Jobs are sized so that one job finishes one part:
    * pilot parts: one seed × N {16, 2048} (≈ 5400 s) or one seed × N {128, 1024} (≈ 5900 s);
    * confirmation parts: one seed (6–12 runs, ≤ 5500 s);
    * the parts' (N, seed) initial ensembles are disjoint, so no two jobs build the same one. GPU builds are not
      bitwise reproducible, so a second build could differ.
* **A worktree smoke must re-point the tree.** `gpu_task.pbs` sources the main tree's `env.sh`, which sets
  `ABFFR_ROOT` and `PYTHONPATH` to the main tree. `wc_alanine_smoke.sh` re-points both to `WC_ROOT`. The commit is
  passed as `ABFFR_GIT_COMMIT`, because a worktree's `.git` is a file that `ala_common.git_commit` cannot read.

**Login-node checks** (`tests/test_paper_campaign_wc_alanine.py`, 14 tests, ltafl env with CPU torch):

* The pilot plan: 96 runs and 16 initial ensembles in 8 parts. n_steps = B / N, W_cap 480 s, saves every 1000 steps,
  and the order rotated per seed.
* The confirmation plan with shared runs. Seed blocks are disjoint from each other, from the retired blocks and from
  the CPU blocks.
* Endpoints on the prefix at W_cap: the prefix scores bitwise like the truncated arrays, and a failure after the
  capped horizon does not count there.
* The allocation rule through `wc_cpu.choose_N`, case by case:
  * a clear winner;
  * a 3 % tie resolved by force evaluations;
  * a median made +∞ by 2 censored seeds out of 4;
  * all censored with loose reached at one N;
  * all censored everywhere, falling to N 16 and flagged selection-inactive;
  * an incomplete pilot, which is refused.
* W\* = floor(min median) with its coverage and the guard.
* The signature covers run inputs only.
* The timed child imports neither `wc_cpu` nor `expB_*`.
* Cost and job sizing fit the 2 h jobs and the 45 GPU-h cap.
* The scorer: `e_F` and the new uniform-weight `e_F_u` equal `calibrate_alanine._refs` + `_aligned_l2_batch`
  **bitwise** (7 random PMFs).
* `ala_common.persistent_index` equals `expB_common.persistent_index` on 200 random series with NaNs.
* `rescore` is idempotent, and the runner's reserve is cap + 300 s.
* The analysis imports (`wc_cpu.choose_N`, `expB_common`) also load in the GPU env deca26.

**GPU smoke 26479616** (gdev, 13:37–13:39 SGT, x1000c0s3b0n0, NVIDIA A100-SXM4-40GB GPU-ebe591c8 + 2 pinned cores of
an AMD EPYC 7713; commit 9ce5684a run from the worktree): **PASSED**, 8 of 8 checks
(`results/paper_campaign/wallclock/alanine_smoke/26479616/smoke_report.json`).

* Plan: pilot abf, fr × N 16, 2048 (seed 9940900; W_cap 3 s; a save every 50 steps) → `decide` → confirmation
  (seed 9940901) → `w-star`, all through the real runner. 8 runs and 4 initial ensembles, 0 failures, every list
  complete.
* **Wall-cap stop.** Every N 16 run (64 000 planned steps) stopped at 900 steps, at the first save past 3 s:
  * last save at 3.06–3.10 s, the previous one at 2.89–2.93 s;
  * overshoot 0.06–0.10 s.
* **Completion at N 2048.** Every N 2048 run completed its 500 steps, in 2.17–2.34 s.
* **Allocation.** Every run was censored at every threshold, as expected after ≤ 900 steps. `decide` took the
  all-censored branch: N 16 for both arms, flagged "not identifiable at mid". FR was also flagged
  "selection inactive" (0 events at N 16). The confirmation followed the decision: 2 fixed runs and 2 chosen runs.
* **W\*.** 2 s (argmin fr); Ī_F^wall(W\*) was computed for all 4 confirmation runs.
* **Cost.**

  | quantity | value |
  |---|---|
  | steady state at N 16 | 3.33–3.37 ms/step |
  | steady state at N 2048, ABF | 4.17–4.20 ms/step |
  | steady state at N 2048, FR | 4.19–4.87 ms/step (4.87: the pilot run with 18 events in 500 steps) |
  | process start overhead | 3.8–4.6 s |
  | initial ensembles | 13.8 s (N 16), 27.7–28.4 s (N 2048) |

* **Covariates.** Pinned-cpu net foreign busy fraction ≤ 0.0064. Each run's own PID was the only compute process
  on its GPU. No run was flagged.
* Not exercised on the GPU: the shared role (a chosen N 2048), because the smoke's decision was N 16. It is covered
  by tests A3 and A5.

## 13. The Experiment II speed-up statistic (PREREGISTRATION §6.1), both layers

One function, `wc_cpu.speedup_paired`, serves both layers:
* `wc_cpu.py summarize-confirm --system <s>` (new; it also runs at the end of every `wc_cpu.sh` confirm job);
* `wc_alanine.py summarize-confirm` (`speedups`).

Tests (login node, ltafl; `tests/test_paper_campaign_wc_cpu.py` W13, `tests/test_paper_campaign_wc_alanine.py` A15;
both files 43/43 pass after the merge of `paper-campaign-wc-ala`):
* **Point and CI.** The point ratio equals median / median. The CI equals a brute-force loop over the same 10 000
  index draws with `quantile_inf` per resample.
* **Pairing.** W_M = 2 W_ABF seed by seed gives exactly [2, 2]; an unpaired bootstrap would spread.
* **Censoring.** Censored seeds are kept as +∞. M censored on more than half the seeds gives S = +∞ with the upper
  bound not identifiable. The same for the reference gives S = 0 with the lower bound not identifiable. Both give
  nothing identifiable. NaN and length mismatches raise.
* **CPU summary.**
  * Both views on 32 synthetic seeds.
  * A dual-role run (chosen = fixed arm) is censored at the 60 s pilot cap in the chosen view and re-scored without
    it in the fixed view (strict 70 s).
  * A missing seed makes that arm's speed-ups "incomplete"; declaring it in `confirm/failures.json` makes it +∞.
* **Alanine summary.**
  * Every arm against ABF, and every selection arm against ABF-w10.
  * The same gap and failure rules.
  * Run on the real smoke-26479616 records: all censored, so not identifiable; arms absent from the smoke are
    "incomplete".
