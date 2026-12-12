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

## 3. Open items of Phase 2

* Smoke of the 6 × 5 cells at production size (CPU benchmarks) and production batch (alanine, A100): output keys,
  counters, pairing (equal opportunities and force evaluations, ABF-identical saves before the first selection),
  scorers, throughput.
* Gateway and B2 Linear convention: decided on the gateway smoke (plan §1).
* Physical checks: gateway conditional variance vs the closed form; alanine 2-D frozen mode vs a known flat-bias
  marginal (the zero-field guard runs in A4; the sign check runs with the reference build).
