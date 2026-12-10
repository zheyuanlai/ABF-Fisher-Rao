# Wall-clock study on one A100: alanine dipeptide, ξ = φ, from N × T to 1 × NT (preregistration)

*Written 2026-12-10 (SGT) and frozen (sha256 manifest `results/nscc_a100_alanine/freeze/design.json`), together with
`configs/nscc_a100_alanine/campaign.json`, after the A100 smoke and throughput probe and before any benchmark or
production run. Changes after the freeze are dated amendments at the end of this file.*

## 0. Why, and what was seen before writing

The A100 study of the entropic gateway and ethane / LTA (`PREREGISTRATION.md`, `RESULTS.md` in this folder) measured,
on NSCC ASPIRE2A, the wall-clock time to a frozen accuracy over a ladder of walker counts at one sampling budget.
This study does the same for alanine dipeptide with ξ = φ and three arms: ABF, ABF + birth-death and ABF + SMC-WFR.
It is a port of the Vanda A40 alanine study (`docs/vanda_a40/ALANINE_PREREGISTRATION.md`, results in
`docs/vanda_a40/ALANINE_RESULTS.md`) to one A100, with the same science, so that the two GPU nodes can be compared
(the card together with its host CPU and software stack, section 3).

Seen before writing:
* everything of the A40 alanine study, its results included: the selection arms reach mid and strict accuracy in
  about 60 % of ABF's wall time at their best rungs; ABF's median W_mid is flat from N = 16 to 1024; N = 8192 never
  reaches mid accuracy; the three methods cost the same per step;
* `docs/ALANINE_BURNIN.md`, `docs/ALANINE_SMC_WFR.md`, `docs/ALANINE_PHI_MARGINAL.md`;
* the A100 smoke and probe, PBS job 26444232 (`results/nscc_a100_alanine/dev_smoke/`, `dev_probe/`): 60 s-capped runs
  at N = 64 and 2048 (seed 1) and one 2000-step window per method and N (seed 0), env `deca26` (torch 2.6.0). A step
  costs 3.32-3.48 ms for every N ≤ 256 (host-bound), then 3.59 / 3.79 / 4.17 / 5.13 / 7.45 ms at N = 512 / 1024 /
  2048 / 4096 / 8192; the three methods cost the same within 2 %. The A40 numbers were 2.32-2.83, 3.06, 3.53, 4.59,
  7.22 and 13.07 ms: the A100 node is about 1 ms slower per step at small N and up to 1.75 times faster at N = 8192.
  Initial ensembles: 12 s (N = 1) to 85 s (N = 8192);
* the second probe, PBS job 26444530 (`dev_probe_ala214/`), env `ala214` (torch 2.14.1, the A40 study's build), on
  another node: 2.79-3.25 ms for N ≤ 256, 3.36-6.84 ms above, 39 tests passed, every parameter hash matched. Its
  median over the N ≤ 256 windows is 8.9 % below `deca26`'s, under the 10 % of the rule in section 3 (written and
  committed, 16b6c099, before this probe returned), so the study runs on `deca26`.

This is therefore a replication on other hardware, not a blind test: the A40 outcome is known.

## 1. Question

At a fixed sampling budget N × T_N = 204.8 walker-ns on one NVIDIA A100-SXM4-40GB:
* which allocation (N, T_N), from many short walkers to one long walker, brings F(φ) to a given accuracy first in
  measured wall-clock time;
* how the three methods compare at every allocation, and at their own best allocations;
* how the answer differs from the A40 (descriptive only: different cards, different torch builds, different seeds;
  no run is paired across the two studies).

Everything here is **exploratory**: 8 seeds per arm, the best rung of a method is chosen and estimated on the same
seeds, and there is no confirmation stage.

## 2. Science (frozen, read programmatically; identical to the A40 study)

* **System and engine.** Ace-Ala-Nme in vacuum, 300 K, BAOAB with 1 fs and friction 1 ps⁻¹, float64,
  `src/alanine/core1d_ala.py`. The engine keywords are those of `configs/alanine_smc_wfr/alanine_smc_wfr.yaml`, base +
  stage `S_phi_smc_A`, read by `ala_common.engine_base`:
  * histogram ABF with 97 bins, adaptive box with c_min 800, projected bias, 5 ps ramp;
  * selection every 0.5 ps from 0.5 ps at rate 0.05 ps⁻¹;
  * birth-death (engine method `fr_uniform`): KDE bandwidth 0.15 rad, score clip 2, at most 5 % of the walkers per
    opportunity;
  * SMC-WFR (engine method `smc_uniform`): 24 selection bins.

  The engine gained opt-in replay / recorder options after the A40 study (commit ad62c279, the φ-marginal study);
  none is used here. Check made before writing: the current engine configuration reproduces the `config_hash` of all
  62 A40 records checked (every benchmark window of seed 651000 and every production arm of seed 652000), and the
  scorer reproduces the A40 records' e_flat (2.52698 kJ/mol) exactly.
* **Budget and ladder.** B = 204 800 000 walker-steps; N ∈ {1, 4, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192},
  n_steps(N) = B / N, so T_N runs from 204.8 ns (N = 1) to 25 ps (N = 8192).
* **Held fixed along the ladder:** every engine keyword in physical units (ramp, selection interval, rate, c_min).
  Nothing is retuned per N.
* **Methods.** ABF at every N; the two selection arms at N ≥ 4. Birth-death replaces at most ⌊0.05 N⌋ walkers per
  opportunity, 0 at N = 4 and 16, so it cannot act there; it is run anyway. SMC-WFR has no cap.
* **Initial ensemble.** N walkers thermalised independently for 20 ps in C7eq (`init_c7eq`), one ensemble per
  (N, seed), shared by the three methods of that seed, built once in its own process, its wall time recorded.
* **Seeds (fresh).** Benchmark 661000-661002, production 662000-662007, smoke 1, probe 0; none of these ranges
  appears in any config, script or result path of the repository (checked with `git grep`). The GPU engine is not
  bitwise reproducible across processes: the methods of a seed share the initial ensemble and are otherwise paired
  only statistically.
* **Error.** e_F: the equilibrium-weighted, aligned L2 distance (kJ/mol) of the estimated F(φ) from the φ marginal
  of the accepted 2-D reference, on the cells within 8 kT (`ala_common.Scorer`). The reference's own noise floor on
  this metric is 0.20 kJ/mol. On NSCC the reference npz is rebuilt from the tracked float64 CSV by
  `scripts/alanine_marginal/rebuild_reference.py` (marginals checked against `reference_1d.json`).
* **Thresholds.** loose 0.8, **mid 0.5**, strict 0.35 kJ/mol.
* **Saves.** 200 per budget at equal walker-step intervals, but never more than 4000 steps apart
  (`science.max_save_steps`; the A40 study's Amendment 1, here part of the design from the start). This sets the
  interval to 4000 steps for N ≤ 256 and leaves N ≥ 512 at B / (200 N).

## 3. Hardware and timing

* **Hardware (stated with every number).** One NVIDIA A100-SXM4-40GB of an NSCC ASPIRE2A GPU node per run (host CPU
  AMD EPYC 7713). PBS job shape `select=1:ncpus=16:ngpus=1:mem=110gb`. The engine runs on the GPU; the host process
  (Python, kernel launches, CUDA-graph replay of the force and CV kernels) is pinned to two cores of the job's cpuset,
  with `OMP_NUM_THREADS=1`. Every record stores what it actually ran on: GPU model, UUID, memory, SM count, driver,
  host name, CPU model, the PBS job's cores and the pinned cores, torch and CUDA versions
  (`ala_common.hardware_facts`). Tables and figure titles take the hardware from the records, and the analysis stops
  if one table mixes GPU models or torch builds. No CPU route is run in this study (the gateway / LTA A100 study
  routed small N to CPU cores; the engine has a CPU code path, but it is not benchmarked or used here).
* **Software, and the rule that picks it.** The step at small N is host-bound (the probe of job 26444232: 3.3-3.5
  ms per step for every N ≤ 256 on the A100 with torch 2.6.0, against 2.3-2.8 ms on the A40 with torch 2.14.1), so the
  torch build may matter. Two envs were prepared: `deca26` (Python 3.11, torch 2.6.0+cu124, OpenMM 8.3.1; tested,
  probed) and `ala214` (`scripts/nscc_a100_alanine/setup_env.sh`: the A40 study's Python 3.12, torch 2.14.1+cu126,
  numpy 2.5.5, with OpenMM 8.3.1 because the 8.6.1 wheels need glibc 2.34 and these nodes have 2.28). **Rule, written
  and committed before the `ala214` probe returned:** the study runs on `ala214` iff, on the A100, the 39 alanine tests
  pass there, every run's force-field parameter hash matches the reference, and its median ms per step over the
  probe windows with N ≤ 256 is more than 10 % below `deca26`'s; otherwise it runs on `deca26`. The chosen env and
  its torch version are written into `campaign.json` (`software`) before the freeze; every benchmark and production
  child refuses to run under another env or torch build, and the analysis stops if the records mix torch builds.
  Neither env isolates the card from the A40: the host CPUs differ (AMD EPYC 7713 here, Xeon Platinum 8452Y on
  Vanda), and so does OpenMM (8.3.1 vs 8.6.1; it only supplies the force-field parameters, whose hash is checked).
  Small-N differences from the A40 are therefore node plus software, not the GPU alone.
* **Unit.** One run = one seed = one fresh process on one A100; runs go one at a time on a job's A100. Several PBS
  jobs (lanes) run at once on different A100s, possibly on different nodes, sharing the job lists through atomic
  claims. Other users' jobs may share a node (not its GPU); the node and GPU UUID of every run are recorded.
* **Wall cap.** A run stops at the first save whose wall-clock stamp exceeds **900 s** (as on the A40). From the
  probe, the rungs N ≥ 1024 complete their budget (3-13 min: 760 s at N = 1024, 418 s at 2048, 257 s at 4096, 186 s
  at 8192) and the rungs N ≤ 512 stop at the cap after about 250-265 ps per walker (A40: 290-390 ps). An N = 1 run
  of the whole budget would take about 8 days.
  A capped run's curve ends at the cap and is not extrapolated.
* **Clocks.** *timed*: from the engine's timed start; *e2e*: from the launch of the process (imports, CUDA context,
  graph capture, loading the initial ensemble); *full*: e2e plus the measured wall time of building the run's
  initial ensemble.
* **W.** For a threshold ε, W is the wall-clock at the first save after which e_F ≤ ε at every later save of the run.
  A run that ends above ε is censored (W = ∞, never imputed). For a capped run, "every later save" ends at the cap.

## 4. Stages

1. **Benchmark.** 2000-step windows, 3 repeats (the bench seeds), every method and N; steady-state cost per step over
   the second half of the window.
2. **Production.** Every rung and method, 8 seeds, 248 runs. Seed-major order; within a seed the arms are permuted by
   `default_rng(20261210 + seed)`.
3. **Analysis** (`analyze.py`, `plot.py`), as in the A40 study:
   * per arm: median and quartiles of W at the three thresholds on the three clocks, censored counts, final e_F, and
     the hardware;
   * best rung per method: argmin over N of the median W_mid (censored = ∞, ties to the smaller N);
   * ratios of the best rungs (birth-death / ABF, SMC-WFR / ABF, SMC-WFR / birth-death) with an unpaired
     10 000-resample percentile bootstrap (seed 20261210); descriptive with 8 seeds and selection on the same seeds;
   * threshold sweep on 25 log-spaced thresholds from strict / 1.25 to 2 × loose;
   * figures: e_F against wall-clock at every rung with the three methods (three clocks), one curve per rung per
     method, the same against simulated time per walker and against N × t, W against N, throughput.
   * A100 vs A40: the same tables side by side in the results, descriptively.

**NSCC execution (not science).** Lanes are PBS jobs running `tasks/stage.sh`: 1-GPU gdev jobs of ≤ 2 h, one 1-GPU
g1 job and, if a node with two free A100s appears, one 2-GPU g2 job. A k-GPU job runs k runners, one per GPU, each
in its own slice of whole physical cores (no two runs share a core or its SMT sibling); the job's core count
(`job_ncpus`: 16 per GPU) is in every record. A lane claims a run only if it can finish before the job's walltime (cap + 300 s; 600 s for an initial
ensemble), and releases at start the claims of lanes no longer running, so a walltime kill never cuts a run short and
never blocks one. The analysis runs once, when every benchmark and production record is complete.

## 5. Stopping rules

* A run is killed after 1800 s (twice the cap) and retried once by the next pass; a run that fails twice is listed
  as missing.
* Cap: 80 A100 card-hours. From the probe, the 248 production runs need about 54 card-hours (176 capped runs of
  about 920 s, 72 complete runs at N ≥ 1024 of 3-13 min), the initial ensembles 0.6 and the benchmark 0.8, about 57
  in all before lane overheads.
* Nothing is stopped, extended or re-selected because of which method is ahead.

## Amendments

None yet.
