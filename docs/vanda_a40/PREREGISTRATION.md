# Wall-clock replication on NUS HPC Vanda (A40 + Xeon): ABF vs ABF + FR, gateway and LTA 150 K (preregistration)

*Written 2026-12-02 and frozen in git, together with `configs/vanda_a40/campaign.json` and
`configs/vanda_a40/gpu_launch.json`, after the A40 launch-tuning sweep and the LTA 150 K Stage I gates, and before any
benchmark, reproduction, production or confirmation run. The gateway Stage I gates run at the start of the pipeline,
before any benchmark (section 4). Changes after the freeze are dated amendments at the end of this file.*

## 0. Why, and what was seen before writing

The NSCC A100 study (`docs/nscc_a100/`) found, after each method picked its best deployment (any N, CPU cores or one
A100):

* **ethane / LTA 150 K:** ABF + FR faster to mid accuracy, R_W = 0.72 [0.64, 0.83] (Holm-significant);
* **entropic gateway:** unresolved, R_W = 0.87 [0.65, 1.23] (FR ahead only at the loose threshold).

This study asks whether that observation survives a change of machine. Vanda differs from NSCC ASPIRE2A in the two
ways that matter for wall-clock:

* **GPU: an NVIDIA A40 instead of an A100.** The engines are float64. The A40 runs FP64 at 1/64 of its FP32 rate
  (about 0.6 TFLOP/s), the A100 at 1/2 (9.7 TFLOP/s). The A40 also has 84 SMs (A100: 108) and 100 KB of shared memory
  per SM (A100: 164 KB).
* **CPU: Intel Xeon Platinum 8452Y cores (Sapphire Rapids) instead of AMD EPYC 7713 cores** (`campaign.json`
  `hardware`).

Seen before writing:
* everything of the NSCC study (results, tables, figures);
* the discovery jobs 1676042 (A40 node) and 1676050 (free CPU pool): hardware facts and a few short benchmark windows,
  development only, nothing under `results/`;
* the A40 launch-tuning sweeps (`results/vanda_a40/bench/tune_*.jsonl`): ABF, 0.25-scaled windows. The A40 is
  1.4-2x slower than the A100 on the gateway at large N (2.65 vs 1.8 ns per walker-step at N = 2048), and about 11x
  slower on LTA (161 vs 14.7 ns at N = 1024);
* the LTA 150 K Stage I record on the A40 (`results/vanda_a40/validation/lta150_validation.json`): all gates pass;
* the first gateway Stage I attempt, which stopped at the FR gate because the FR test kernel at N = 2048 does not fit
  the A40's shared memory (section 4).

None of these contains a free-energy accuracy of a production configuration or a timing of a production run.

## 1. Question and claims

Primary (as NSCC C4): on Vanda, is the best ABF + FR deployment (any N of the ladder on any eligible backend: one
core S1, the walker-parallel CPU engine P_t on up to 16 cores, one A40 G1) faster in measured wall-clock time to the
frozen mid accuracy than the best ABF deployment, on fresh confirmation seeds?

Secondary (descriptive):
* the A40 / CPU throughput crossover per N and the resulting routing, against NSCC's;
* the wall time to persistent accuracy over a grid of thresholds (the threshold sweep), best arm per method and the
  confirmatory ratio R(eps);
* per-N medians and best allocations side by side with NSCC (different machines and seeds, never paired);
* the convergence curves e_F vs wall-clock at every rung of the ladder (NSCC Figure F).

**What would count as "robust".** The NSCC LTA 150 K result is reproduced if the Vanda confirmation decides "FR faster"
for LTA 150 K. It is not reproduced if the decision is "unresolved" or "ABF faster". For the gateway, NSCC was
unresolved; any decision here is reported as it falls.

## 2. Science (frozen, programmatic, identical to NSCC)

Systems, budgets B, ladders, thresholds, save grids, benchmark windows, engine algorithms and the e_F scorer are those
of the hybrid short-T study, read through `hst_common.system_spec`:

| system | h | B | ladder | e_F strict / **mid** / loose |
|---|---|---|---|---|
| entropic gateway | 2.5e-5 | 1 032 192 000 | 2048 ... 1 | 0.002 / **0.0055** / 0.02 |
| ethane / LTA 150 K | 2e-4 | 118 272 000 | 1024 ... 1 | 0.03 / **0.13** / 0.5 kJ/mol |

n_steps(N) = B / N; ABF at every N, FR at N >= 2. LTA 300 K is not part of this study.

**Engine identity.** `src/gpu/*`, `src/parallel/*`, `cache/lta/framework.npz` and the references are byte-identical
to the NSCC selection freeze (`results/nscc_a100/freeze/selection.json`; checked 2026-12-02). The validated engines
`src/gateway_ladder_numba.py` and `src/lta_ladder_numba.py` gained an opt-in `laplacian` method after that freeze
(commits 46986e4d, faabe29a, the LRS baseline). Their `abf` and `fr` code paths are unchanged (the new parameters are
appended at the end of the parameter arrays). The Stage I gates and the reproduction check (section 4) test this.

## 3. Backends on Vanda

**The deployment unit is one Vanda GPU-node socket: one A40 + the 36 Xeon Platinum 8452Y cores it is attached to.**
A PBS job of the free `gpu` queue holds exactly that (cpuset enforced). Every timed run, CPU or GPU, runs inside such
a job. This differs from NSCC, where CPU arms ran on separate CPU nodes. The free CPU pool here was found unsuitable
for timing (discovery job 1676050). It is mostly shared Xeon Gold 6438N nodes, with load average ~53 of 64 cores,
whose cpusets scatter a job's cores over both sockets. The CPU model and the neighbours of a run would then vary
between benchmark, production and confirmation.

* **G1:** the NSCC GPU engine, built with nvcc 12.9 for sm_86 with the NSCC flags (`-O3 --fmad=false`), one A40. The
  launch configuration (blocks / threads per walker / walkers per block) is a timing-only knob. It is tuned for the
  A40 (section 5) and passed explicitly with every job, so the engine never uses its built-in A100 table. Runs go one
  at a time on the job's A40, each child pinned to two cores of the socket. No CPU run of the same job runs meanwhile.
* **S1, P_t (t in 1, 2, 4, 8, 16):** the validated CPU engines, unchanged (`gcc -march=native` gateway kernel and
  numba caches built on the 8452Y). Each timed run holds an exclusive slot of 8 consecutive cores of the job's socket
  (two slots for t = 16), pinned to the first t cores, with at most 4 concurrent CPU runs per job (32 of 36 cores).
  The A40 is idle meanwhile. Unlike NSCC's EPYC CCDs, the slots of one socket share its L3 and memory bandwidth.
* **Two pipeline jobs** (the free queue's limit) share every stage's job list through atomic per-run claims, so no
  run is done twice. They wait for each other at each stage barrier. The frozen decisions (routing, selection) are
  taken once, mechanically, by the preregistered rules (`route.py freeze`, `analyze.py select`), by whichever job
  reaches them first (`scripts/vanda_a40/tasks/pipeline.sh`).

## 4. Correctness on the A40

* **Stage I gates** (`scripts/vanda_a40/validate_gpu.py`): the NSCC gates RNG1, RNG2, FORCE (LTA), FR, TRAJ, INV, DET
  and CTR, with unchanged tolerances, on the A40. TRAJ is the pathwise coupling of the GPU run to the CPU
  walker-parallel engine from identical initial conditions, keys and FR streams. A failing gate removes G1 for that
  system. LTA 150 K passed in job 1676042. The gateway gates run first in the pipeline job, before any benchmark;
  the pipeline stops if they fail.
* **What the A40 cannot run.** The gateway engine keeps the FR working area in every block's shared memory. At
  N = 2048 that is 111 712 bytes, over the A40's 101 376-byte limit (the A100 allows 163 840). So gateway FR at
  N = 2048 cannot run on the A40. Every other (system, method, N) fits. Since ABF and FR at a rung share one backend,
  **G1 is eligible at a rung only if both of its methods run on it**: gateway N = 2048 is routed among the CPU
  backends, and its FR arm is not benchmarked on G1. The gateway FR and TRAJ gates use N = 1024 where NSCC used
  2048 (`campaign.json` `g1_infeasible`).
* **Cross-hardware reproduction** (replaces NSCC's V4 law check): 32 NSCC A100 production G1 jobs re-run on the A40
  with the same seed, N, budget and save grid (gateway N 256 and 1024; LTA N 128 and 256; ABF and FR; 4 seeds each).
  Gateway uses the A40 launch (gateway results are bitwise launch-invariant). LTA uses NSCC's threads per walker G
  (LTA results are bitwise invariant to walkers per block at fixed G). Reported: the fraction of runs whose every
  scored array is bitwise identical to the NSCC record, and the max relative e_F difference. This check is reported,
  not gating. Bitwise identity means the A40 computes exactly the A100's free-energy estimates, so the two machines
  differ only in wall-clock.

## 5. Launch tuning, benchmark and routing (NSCC rules, A40 hardware)

* **Launch tuning (before the freeze; timing only).** For each N and each candidate launch, the ABF c_ss on the
  0.25-scaled benchmark window, on the A40. LTA candidates are capped at 84 blocks (one per SM). The fastest launch
  per N is frozen in `configs/vanda_a40/gpu_launch.json`. Untuned rungs are interpolated by the NSCC rule (84 SMs in
  place of 108).
* **Benchmark.** The hybrid short-T windows, 3 repeats with the bench seeds, ABF and FR, every N, on G1, S1 and P_t
  (t <= min(16, N)).
* **Routing (NSCC rule unchanged).** The CPU route is P* (the fastest thread count, ties within 3 % to fewer threads)
  if it is at least 5 % faster than S1 in median and faster in every repeat, else S1. G1 replaces the CPU route iff
  median c_ss(G1) <= median c_ss(CPU route) / 1.05 and every G1 repeat is faster than every CPU-route repeat. The rule
  uses the ABF benchmark; ABF and FR at that N use the routed backend. G1 is considered only where it is eligible
  (section 4). The routing is frozen (`results/vanda_a40/routing/`) before production.

## 6. Production, selection, confirmation (NSCC design)

* **Production (exploration):**
  * every N on its routed backend, 24 fresh seeds per arm (gateway 612000-612023, LTA 632000-632023);
  * seed-major order, arms within a seed permuted by `default_rng(20261202 + seed)`;
  * every run is a fresh process (W_e2e includes imports, JIT / cache loads and, for G1, CUDA context creation).
* **Selection (frozen before confirmation):** best ABF arm and best FR arm = argmin of the median W_mid (censored =
  inf, ties to the smaller N). The selected arm keeps its N and routed backend.
* **Confirmation:** 128 fresh seeds per arm (gateway 613000-613127, LTA 633000-633127).
  * R_W = median W_mid(best FR) / median W_mid(best ABF), and R_e2e the same on W_mid_e2e;
  * unpaired 10 000-resample bootstrap (seed 20261202), 95 % percentile CIs.
* **Decision:** 'FR faster' iff both CIs lie below 1; 'ABF faster' iff both lie above 1; otherwise 'unresolved'. Holm
  across the two systems (both primary). Censored runs count as inf, never imputed.

## 7. Secondary outputs

* Throughput crossover per backend and N (Figure A), A40 phase split (B), median W_mid vs N (C), confirmation ratios
  (D), selected-arm e_F vs wall (E), e_F vs wall at every rung (F).
* **Threshold sweep (Figure G).** The same persistent-accuracy wall time on 25 log-spaced thresholds from strict / 2 to
  2 x loose, plus the three frozen thresholds:
  * per arm over the production seeds, with the best arm per method at each threshold (exploratory);
  * R(eps) with 95 % CIs on the frozen confirmation arms (descriptive: the decision is made at mid only).
* **Vanda vs NSCC (Figure H, tables).** Median W_mid vs N for both machines and both methods.
* W_loose, W_strict, GPU card-seconds and CPU core-seconds to accuracy.

## 8. Stopping rules

* A failing Stage I gate removes G1 for that system.
* Caps: 60 A40 card-hours and 1 500 CPU core-hours; a run is aborted after 2 h.
* Missing runs are listed.
* Nothing is stopped, extended or re-selected because of which method is winning.

## Amendments

**Amendment 1 (2026-12-02, 15:43 UTC, during the benchmark, before the routing freeze).** Every gateway ABF + FR
benchmark run on S1 failed within one second (ValueError, no result written). Cause: the save-clock hook in
`scripts/mechanism/parallel_benchmark.py`, which splits the gateway serial kernel `_advance` at the save steps to
stamp the wall clock, unpacked the kernel's arguments by position. The LRS commit 46986e4d inserted two parameters
(`selection_rule`, `laplacian_scale`) after `is_fr`. For ABF the hook passed every argument through unchanged
(correct results). For FR it read an array as `fr_internal` and crashed. So section 2's "the new parameters are
appended at the end of the parameter arrays" holds for the LTA engine and the gateway parameter arrays, but not for
the gateway `_advance` signature.

* **Fix:** the hook finds its arguments by name in the kernel's signature, and passes every argument through
  unchanged except step0 / step1 and the FR-uniform offset. No other file changed.
* **Check** (`scripts/vanda_a40/check_s1_hook.py`, output in `results/vanda_a40/validation/s1_hook_check.txt`):
  bitwise on 5 long runs (FR at N = 2, 64, 512, 2048 with 116-546 FR events each; ABF at N = 16), 40 save splits:
  * fixed hook == plain `run_arm`;
  * current engine == the NSCC-freeze engine (git a8173fef).
* **Records:** the job signature hashes `parallel_benchmark.py`. So the 40 S1 benchmark records written before the
  fix (36 gateway ABF, 4 LTA) were moved to `results/vanda_a40/superseded/s1_hook_fix/` and re-run with the fixed
  hook in the same jobs. All gateway FR S1 benchmark runs ran after the fix.
* **Not affected:** the design, the rules and every threshold. No production or confirmation run had started. Only
  ABF benchmark results existed, none of which had been looked at.
