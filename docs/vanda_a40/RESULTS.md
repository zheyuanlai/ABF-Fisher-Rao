# A40 wall-clock replication on NUS HPC Vanda: results

*2026-12-02 to 2026-12-03, NUS HPC Vanda, free queue (`auto_free` -> `gpu`): two PBS jobs, each holding one NVIDIA
A40 and the 36 Xeon Platinum 8452Y cores of its socket.*
* Design: `PREREGISTRATION.md`, frozen before any benchmark (`results/vanda_a40/freeze/design.json`), with
  Amendment 1.
* How to run, resume or audit: `HANDOFF.md`.
* Generated tables, the source of every number below:
  * `results/vanda_a40/bench/tables.md`;
  * `results/vanda_a40/analysis/{validation,repro,prod,confirm}_tables.md`;
  * `results/vanda_a40/analysis/threshold_sweep.json`.
* Figures: `figures/vanda_a40/A-E, G, H`, and Figure F in `figures/vanda_a40/all_N_T_wallclock/`.

**Claim labels.**
* **[measured]**: timings on Vanda hardware.
* **[exploratory]**: selection and estimation on the same 24 production seeds.
* **[confirmatory]**: 128 fresh seeds per arm, with the selection frozen beforehand.

## 1. Answer

**Is the NSCC observation robust to the machine? For ethane / LTA 150 K, yes.** On Vanda the best ABF + FR deployment
again reaches mid accuracy faster in wall-clock time than the best ABF deployment, and the result is
Holm-significant. The entropic gateway is again unresolved at mid accuracy, as on NSCC.

**[confirmatory] Best FR deployment vs best ABF deployment, wall-clock to sustained mid accuracy:**

| system | best ABF (frozen) | best FR (frozen) | median W_mid ABF / FR | **R_W [95 % CI]** | **R_e2e [95 % CI]** | p (Holm alpha) | **decision** |
|---|---|---|---|---|---|---|---|
| ethane / LTA 150 K | N 64, 16 Xeon cores | N 64, 16 Xeon cores | 5.59 s / 4.55 s | **0.81 [0.68, 0.94]** | **0.84 [0.73, 0.95]** | 0.012 (0.025) | **FR faster** |
| entropic gateway | N 32, 4 Xeon cores | N 128, 16 Xeon cores | 2.27 s / 1.77 s | 0.78 [0.63, 1.002] | 0.89 [0.81, 1.003] | 0.059 (0.05) | **unresolved** |

* R = median wall seconds to sustained mid accuracy of the best FR deployment / the same for the best ABF deployment.
  R < 1 favours FR.
* W counts from the engine's timed start. W_e2e counts from process start (imports, JIT and cache loads included).
* Unpaired 10 000-resample bootstrap. Holm across the two primary systems.
* Censored runs (mid accuracy never sustained within the budget) count as infinitely slow: 3 of 128 gateway FR runs,
  none otherwise.

**Side by side with NSCC (A100 + EPYC 7713, `docs/nscc_a100/RESULTS.md`):**

| system | NSCC best ABF / best FR | NSCC R_W [CI], decision | Vanda best ABF / best FR | Vanda R_W [CI], decision |
|---|---|---|---|---|
| LTA 150 K | N 128 A100 / N 256 A100 | 0.72 [0.64, 0.83], FR faster | N 64 P16 / N 64 P16 | 0.81 [0.68, 0.94], FR faster |
| gateway | N 32 P4 / N 32 P4 | 0.87 [0.65, 1.23], unresolved | N 32 P4 / N 128 P16 | 0.78 [0.63, 1.002], unresolved |

**What the change of machine did.**
* **LTA 150 K.** The deployments changed completely, and the conclusion held:
  * NSCC: both best arms ran on the A100, at N = 128 (ABF) and N = 256 (FR).
  * Vanda: the A40 never beats the Xeon cores on LTA (section 2), so both best arms run on 16 cores at N = 64.
  * FR stays about 20 % faster (R_W 0.81 on Vanda, 0.72 on NSCC). The two CIs overlap.
* **Gateway.** Unresolved on both machines, but closer to "FR faster" on Vanda:
  * the point estimate is lower (0.78 vs 0.87) and the CI much narrower (upper ends 1.002 and 1.003 vs 1.23);
  * at both the loose and the strict threshold, R's CI lies below 1 (section 4, secondary);
  * the best FR deployment moved to N = 128 on 16 cores. On NSCC that rung ran on the A100; here it runs on the
    Xeon cores, which are faster per core than the EPYC 7713.

## 2. Throughput: A40 vs Xeon 8452Y (Figure A, `results/vanda_a40/bench/tables.md`)

Steady-state ns per walker-step, median of 3 repeats on the hybrid short-T benchmark windows (FR active).
* "Best CPU" is the fastest of S1 and P_t (t <= 16) on the job's socket.
* Speed-up = best CPU / GPU (> 1: the GPU is faster). The routing used the ABF rows.

| system | N | Vanda best CPU (ABF) | A40 | **A40 speed-up** | route | NSCC A100 speed-up |
|---|---|---|---|---|---|---|
| gateway | 128 | P16 12.8 | 42.6 | 0.30x | P16 | 1.26x |
| gateway | 512 | P16 8.1 | 10.4 | 0.78x | P16 | 1.50x |
| gateway | 1024 | P16 7.0 | 5.2 | **1.34x** | **G1** | 2.64x |
| gateway | 2048 | P16 6.3 | 2.6 | 2.38x (FR does not fit) | P16 | 4.75x |
| LTA 150 K | 64 | P16 218 | 337 | 0.65x | P16 | 1.83x |
| LTA 150 K | 256 | P16 140 | 208 | 0.67x | P16 | 4.06x |
| LTA 150 K | 1024 | P16 114 | 162 | 0.71x | P16 | 10.3x |

* **[measured] The A40 is a weak device for these float64 engines.** It runs FP64 at 1/64 of its FP32 rate. In
  the reproduction runs (the same jobs on both GPUs, section 5) the A40 took 1.5-2.2x as long as the A100 on the
  gateway and 3.1-5.1x as long on LTA.
* **The A40 is routed at one rung only:** gateway N = 1024 (1.34x ABF, 1.22x FR).
  * At gateway N = 2048 the A40 would be 2.4x faster for ABF. But the gateway FR kernel needs 111 712 bytes of
    shared memory per block there, over the A40's 101 376-byte limit. ABF and FR at a rung share one backend
    (preregistered), so that rung runs on 16 cores.
  * On LTA 150 K the best the A40 reaches is 0.75x of the CPU route, at every N.
* **The Xeon 8452Y cores are faster than NSCC's EPYC 7713 in most configurations:**
  * gateway S1: 76-83 vs 115-138 ns; gateway P16 at N = 2048: 6.3 vs 8.4 ns;
  * LTA S1: 1270-1310 vs 1510-1600 ns; LTA P16 at N = 1024: 114 vs 152 ns.
  * An exception is LTA P8 at N = 8 (822 vs 645 ns). The Xeon slots share one L3 per socket (EPYC: one per CCD).
* Routing (frozen in `results/vanda_a40/routing/routing.json`):
  * gateway: P1 for N <= 8, then P2, P4, P8, P16 up to N = 512; G1 at N = 1024; P16 at N = 2048;
  * LTA 150 K: S1 for N <= 4, P8 for N = 8-16, P16 for N >= 32.

## 3. Exploration (24 seeds per arm, `results/vanda_a40/analysis/prod_tables.md`, Figures C, F)

Median W_mid (s) on the routed backend; "cens" = runs that never sustained mid accuracy.

| N | gateway ABF | gateway FR | LTA ABF | LTA FR |
|---|---|---|---|---|
| 1 | 3.76 | - | 14.6 | - |
| 2 | 2.60 | 4.54 | 16.1 | 16.9 |
| 4 | 2.63 | 3.21 | 14.1 | 13.8 |
| 8 | 2.33 | 3.73 | 6.83 | 11.5 |
| 16 | 2.42 | 2.35 | 6.22 | 5.86 |
| 32 | **2.21** | 2.43 | 5.98 | 4.32 |
| 64 | 2.93 | 1.33 | **5.92** | **3.90** |
| 128 | 3.22 | **1.03** | 7.78 | 4.06 |
| 256 | 4.56 | 2.21 (1 cens) | 12.0 (1 cens) | 6.79 |
| 512 | 7.85 (4 cens) | 3.32 (1 cens) | censored (23) | 9.80 (2 cens) |
| 1024 | censored (24), A40 | 3.24, A40 | censored (24) | censored (17) |
| 2048 | censored (24) | censored (15) | - | - |

* Bold: the frozen selection (argmin median W_mid).
* **[exploratory]** best-allocation ratios on these seeds:
  * gateway: R = 0.47 [0.36, 0.84];
  * LTA: R = 0.66 [0.46, 1.02].

  As expected, the confirmation on fresh seeds shrank both toward 1 (0.78 and 0.81).
* At large N, ABF stalls above the mid threshold: its finite-N bias at a short per-replica time T_N. FR keeps
  converging further (Figure F). This is the same pattern as on NSCC.
* **Convergence plots (Figure F):** `figures/vanda_a40/all_N_T_wallclock/{gateway,lta150}_all_N_T_eF_vs_wallclock_{timed,e2e}.png`
  show e_F vs measured wall-clock at every (N, T_N), median and interquartile band over the 24 seeds, with the median
  W_mid marked. The data are in the CSV files next to them.

## 4. Time to a given accuracy (threshold sweep, Figure G)

The same persistent-accuracy wall time on 25 log-spaced thresholds from strict / 2 to 2 x loose
(`results/vanda_a40/analysis/threshold_sweep.json`, `figures/vanda_a40/G_threshold_sweep.{png,csv}`).

**[confirmatory arms, descriptive] R(eps) = median W(best FR) / median W(best ABF), 128 seeds each:**

| system | strict | mid | loose | where the CI of R_W lies below 1 |
|---|---|---|---|---|
| gateway (0.002 / 0.0055 / 0.02) | 0.65 [0.49, 0.83] | 0.78 [0.63, 1.002] | 0.72 [0.62, 0.82] | 0.0014 <= eps <= 0.0029 and eps >= 0.0063 |
| LTA 150 K (0.03 / 0.13 / 0.5 kJ/mol) | censored (both arms) | 0.81 [0.68, 0.94] | 0.68 [0.56, 0.83] | 0.12 <= eps <= 0.70 |

* **Gateway:**
  * R < 1 at every threshold from 0.0012 to 0.04 (point estimates 0.58-0.83).
  * The CI includes 1 on 0.0034 <= eps <= 0.0055, which contains the preregistered mid threshold.
  * At eps = 0.001 (strict / 2), 65 of 128 runs of the FR arm (N = 128) never get there, against 40 of the ABF arm
    (N = 32), so the FR median and R are infinite.
* **LTA 150 K:**
  * R < 1 from eps = 1 down to 0.086. The CI lies below 1 on 0.12-0.70, where R is 0.56-0.83.
  * On 0.043-0.072 the order turns (R 1.10-1.13, CI including 1).
  * At strict (0.03), most runs of both N = 64 arms never get there (FR 104, ABF 95 of 128 censored).
* The exploratory best arm per method at each eps (top panels of Figure G) moves with eps: small N for loose
  accuracy, large N for tight accuracy.

## 5. Validity

* **Stage I gates on the A40** (`results/vanda_a40/analysis/validation_tables.md`): all gates pass for both systems.
  The gates are RNG, forces (LTA), FR selection, pathwise coupling to the CPU walker-parallel engine, launch
  invariance, determinism and the result contract. The gateway FR and coupling gates use N <= 1024 (N = 2048 does
  not fit, section 2).
* **Cross-hardware reproduction** (`results/vanda_a40/analysis/repro_tables.md`): 32 NSCC A100 production runs
  re-run on the A40 with the same seed, N, budget and save grid. **32 / 32 are bitwise identical** in every scored
  array. The two GPUs compute the same free-energy estimates, so they differ only in wall-clock.
* **Amendment 1** (`PREREGISTRATION.md`):
  * The gateway S1 save-clock hook was broken by the LRS change to the kernel's signature (FR runs crashed; no wrong
    results). It was fixed during the benchmark, before the routing freeze.
  * `results/vanda_a40/validation/s1_hook_check.txt`: bitwise, fixed hook == plain run and current serial engine ==
    the NSCC-freeze engine.
  * The 40 S1 records written before the fix were re-run.
* **Engine identity:** `src/gpu/*` and `src/parallel/*` are byte-identical to the NSCC freeze. The serial engines
  produce bitwise-identical ABF and FR results to the NSCC-freeze versions.
* **Completeness:** 825 / 825 benchmark, 1056 / 1056 production, 512 / 512 confirmation and 32 / 32 reproduction
  runs. No missing or failed run in production or confirmation.
* **Differences from NSCC by design:**
  * CPU and GPU arms run in the same PBS allocation (one socket = one A40 + 36 cores);
  * CPU slots share the socket's L3;
  * fresh seeds.
  Timing noise from co-located jobs of other users on the node's other socket cannot be excluded.

## 6. Resources

* About 5 h of wall time (Stage I at 14:58 UTC to analysis at 20:04 UTC, 2026-12-02), on two concurrent free-queue
  jobs.
* 1.56 A40 card-hours (cap 60) and 129 CPU core-hours (cap 1500), from the records' child wall times. The longest
  single run took 225 s (cap 7200 s).

## 7. Interpretation

* The NSCC finding for ethane / LTA 150 K, "the best ABF + FR deployment beats the best ABF deployment in
  wall-clock to mid accuracy", **is reproduced on a different machine**. That machine has a much weaker FP64 GPU, a
  different CPU architecture, a different routing and fresh seeds. The FR advantage is about 20 % in both studies.
* The gateway stays **unresolved** at the frozen mid threshold, as on NSCC. On Vanda, though:
  * the point estimate favours FR more;
  * the CI only just reaches 1;
  * FR is significantly faster at the loose and strict thresholds (secondary, not part of the decision).
* The GPU is not what makes FR win. On Vanda both LTA arms and both confirmed gateway arms run on CPU cores. The
  advantage comes from FR's faster convergence at moderate-to-large N (Figure F), on whichever backend is fastest
  there.
