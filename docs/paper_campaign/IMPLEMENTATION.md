# Paper campaign: implementation

Where each method and each step of the campaign lives in the code, which knobs select it, and how to rebuild every
result from git. The design and its reasons are in `EXPERIMENT_PLAN.md`; this file is the code map.

## 1. Engines and methods

Every new method or option is opt-in: the defaults reproduce the pre-campaign engines bitwise (VALIDATION.md §1, base
commit 1b98401a).

| benchmark | engine | ABF / FR (accepted) | Linear | Diffusion (Laplacian) | SMC-FR |
|---|---|---|---|---|---|
| B1 gateway | `src/gateway_ladder_numba.py`, `run_job` | `uniform_scores` + `fr_resample` (pool law) | `linear_scores` | `laplacian_scores` | `smc_select` |
| B2 three-well | `src/threewell_numba.py`, `run_arm` (promoted from `meta_engine.py`, which stays unchanged) | `select_bd` (rule fr) | `select_bd` (rule linear) | `select_bd` (rule laplacian) | `select_smc` |
| B3 LTA 150 K | `src/lta_ladder_numba.py`, `run_arm` | `_fr_score` + `fr_select_native` | `_linear_score` | `_laplacian_score` | `smc_select_native` |
| B4, B5 alanine φ, ψ | `src/alanine/core1d_ala.py`, `run_sampler_ala1d` | `fr_uniform` | `linear_uniform` | `diffusion_uniform` | `smc_uniform` |
| B6 alanine (φ, ψ) | `src/alanine/core2d_ala.py`, `run_sampler_ala` | `fr_uniform` | `linear_uniform` (`_linear_score_2d`) | `diffusion_uniform` (`_diffusion_score_2d`, `torus_laplacian`) | `smc_uniform` (`_smc_wfr_ala`) |

Knob names on the common dose axis (`configs/paper_campaign/benchmarks.json`, `selection_anchor`):

| benchmark | rate γ | bandwidth σ | Diffusion scale a |
|---|---|---|---|
| gateway | `gamma` | `eta` | `laplacian_scale` |
| B2 | `gamma` | `eta` | `laplacian_scale` |
| LTA | `fr_rate` | `kde_bandwidth` | `laplacian_scale` |
| alanine | `fr_rate` | `kde_bandwidth` | `laplacian_scale` |

Opt-in options added for the campaign:

* `kde_kernel = "images"` (every engine): the image-sum (periodic) or Neumann-image (interval) Gaussian kernel. Every
  KDE arm of the campaign uses it; the default `"historical"` is unchanged.
* `smc_bins` (gateway, LTA, B2): SMC-FR cells (45 / 45 / 30); alanine keeps its historical 24 and 12 × 12.
* B2 `init = "left_well"`: the init-sensitivity block.
* Alanine 2-D `bias_mode = "frozen"` with `frozen_label` (`zero` or `ref2d_cap<c>kT_sm<s>`): ABF with a fixed bias
  potential, for the mean-force references (`scripts/run_alanine_study.py: build_frozen_potential`).
* Alanine inits `reference_equilibrium` and `reference_tilted` (`init_reference_equilibrium`): walkers drawn from the
  2-D reference law, or from the frozen-bias run's stationary law exp(−(F − B)/kT).

Diagnostics added for the campaign (outputs only; trajectories unchanged; listed in the engines' `DIAG_ONLY_KEYS`
where an engine has one):

* gateway `sel_score_stats_cum` (5 entries: residual mean score, Σ|kd − kc| for the unchosen share, …);
* LTA `fr_score_nearclip_frac`;
* alanine `wmax_age` (windowed family share; the age-aware genealogy resets every 6 ps).

## 2. Campaign harness (`scripts/paper_campaign/`)

| file | role |
|---|---|
| `cells.py` | one job → engine config (`build`, `dose_knobs`, `kappa_of`) → run → `.npz` + `.json` record (knobs, κ, wall, µs per walker-step, commit read from `.git`, engine sha256, host, CPU model) |
| `run_cpu.py` | runs job files on one node with a process pool, longest first; ledger `results/paper_campaign/ledger.jsonl` |
| `make_jobs.py` | CPU job files: `smoke`, `prod` (from final calibration decisions) |
| `make_alanine.py` | alanine stage files: smoke, references, sign check |
| `metrics.py` | scorers of the CPU benchmarks (historical scorers, not re-implemented), e_F(t), Ī_F, counters, run summaries |
| `calibrate.py` | CPU pilot job files and the frozen rule (`pending_rungs`, `freeze`, `decide`) |
| `calibrate_alanine.py` | the same rule on alanine GPU stages; pilot stage files, decisions per CV |
| `stats.py` | the preregistered Experiment I statistics |
| `validate.py` | bitwise regression against the base commit (`extract`, `regress`) |
| `smoke_check.py`, `alanine_smoke_check.py` | Phase 2 smoke summaries and checks |
| `phys_check.py` | gateway Var(Y \| x) against the physical reference |

Job and stage files are generated, never edited by hand: `configs/paper_campaign/jobs_*.json`,
`alanine_*.yaml`, `alanine_pilot_rungs.json`.

## 3. Running on NSCC

* Environments: CPU engines `source scripts/laplacian_baselines/nscc/env.sh` (env `ltafl`); alanine
  `source scripts/nscc_a100_alanine/env.sh` (env `deca26`, the default of `ALA_ENV`).
* CPU jobs: `qsub -P personal-e1297740 -l walltime=HH:MM:SS -v TASK=scripts/paper_campaign/nscc/tasks/<task>.sh
  scripts/paper_campaign/nscc/cpu_task.pbs` (128 cores of one EPYC 7713 node).
* GPU jobs: `... scripts/nscc_a100_alanine/pbs/gpu_task.pbs` (one A100-40GB; more with `-l select=…:ngpus=n`).
* Tasks: `phase2_tests.sh`, `phase2_rerun.sh`, `smoke_cpu.sh`, `smoke_gpu.sh` (Phase 2); `pilot_cpu.sh` (CPU
  calibration loop: first pass, rule, extension / refinement rounds); `ala_ref.sh` (alanine regression, pilot inits,
  references, sign check); `ala_worker.sh` (alanine work queue: claims stages, any number of jobs and GPUs).
* A run that exists and is complete is skipped, so every task resumes after a resubmission.
* Do not edit `src/`, `cells.py`, `metrics.py` or a task script while a job uses it.

## 4. Rebuilding from git

1. Environments: `scripts/lta_loading/setup_env.sh` (uv env `ltafl`: numpy, scipy, numba, pytest; the CPU engines) and
   `scripts/deca_fr_2026/setup_env.sh` (env `deca26`: Python 3.11, torch 2.6.0+cu124, OpenMM 8.3.1; alanine), both
   under `/scratch/users/nus/e1297740/envs`.
2. Base engines for the regression: `python scripts/paper_campaign/validate.py extract --base 1b98401a --out
   results/paper_campaign/validation/base`.
3. Phase 2: the task scripts above, then `smoke_check.py`, `alanine_smoke_check.py`, `phys_check.py`.
4. Phase 3: `calibrate.py jobs` and `pilot_cpu.sh`; `calibrate_alanine.py stages`, `ala_ref.sh`, then
   `ala_worker.sh` jobs and `calibrate_alanine.py decide --write` rounds.
5. Phase 4: `make_jobs.py prod` and the alanine production stages (after the freeze commit of PREREGISTRATION.md).

Every result file records its commit, engine hash and configuration, so a result can be traced to the code that made
it without this list.
