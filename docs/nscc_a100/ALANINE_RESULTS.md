# Wall-clock study on one A100: alanine dipeptide, ξ = φ, from N × T to 1 × NT (results)

*2026-12-09 18:13 UTC to 2026-12-10 01:53 UTC, NSCC ASPIRE2A, project personal-e1297740.*
* Design: `ALANINE_PREREGISTRATION.md`, frozen before any benchmark or production run
  (`results/nscc_a100_alanine/freeze/design.json`, commit eba16dd6); no amendment.
* Generated tables, the source of the per-arm and best-rung numbers below (equal-N ratios, the node spread and
  per-seed values were computed from the per-run JSON records):
  * `results/nscc_a100_alanine/analysis/bench_tables.md`;
  * `results/nscc_a100_alanine/analysis/prod_tables.md`;
  * `results/nscc_a100_alanine/analysis/threshold_sweep.json`.
* Figures: `figures/nscc_a100_alanine/` (same set as the A40 study's).
* Code: `scripts/nscc_a100_alanine/`; job log: `docs/experiments.md` (section of 2026-12-09).
* A40 counterpart: `docs/vanda_a40/ALANINE_RESULTS.md`.

**Hardware of every number in this file** (read from the 248 production and 93 benchmark records):
* one NVIDIA A100-SXM4-40GB per run (driver 580.178.04), 16 distinct cards on 12 GPU nodes;
* the host process (Python, kernel launches, CUDA-graph replay) pinned to 2 physical cores of an AMD EPYC 7713
  (64-core) of the same node, `OMP_NUM_THREADS=1`;
* PBS jobs of 16 cores and 1 GPU (gdev: 135 runs, g1: 37) or of 32 cores and 2 GPUs (g2: 76 runs, one runner per
  GPU, each in its own slice of whole physical cores);
* software: torch 2.6.0+cu124, Python 3.11, OpenMM 8.3.1 (env `deca26`), float64.

No CPU-only route was run. Everything here is **exploratory**: 8 seeds per arm; the best rung of a method is chosen
and estimated on the same seeds; there is no confirmation stage.

## 1. Answer

At a fixed budget of 204.8 walker-ns (N × T_N) and a 900 s cap per run on one A100:

* **Preregistered contrast (each method at its own best rung): the three methods tie on this card.** Median W_mid is
  108 / 109 / 119 s for ABF / birth-death / SMC-WFR. The ratios to ABF are 1.01 [0.72, 1.47] and 1.11 [0.72, 1.53],
  descriptive 95 % intervals. On the A40 the same contrast gave 0.60 and 0.62, and the A100 intervals exclude both.
  The difference sits in **ABF's best rung, N = 16**:
  * here its 8 seeds (662000-662007) reached mid accuracy in 91-177 s, quartiles [96, 129], while every ABF rung
    from N = 64 to 2048 needed 209-240 s. On the A40 (seeds 652000-652007) the same rung took 73-579 s;
  * counted in steps, ABF at N = 16 converged in 33 k steps here against 62 k on the A40. At N = 64-2048 the two
    cards agree within 0.98-1.21 (54-71 k against 55-63 k). Only this rung changed, not the step cost;
  * birth-death made no event at N = 4 or 16 (0 in all 16 runs). At N = 16 its e_F matches ABF's save for save on
    every seed, and only the wall times differ, by up to 13 s of timing noise. So its "best rung" at mid is ABF
    itself, and the contrast compares ABF with itself.

  The likeliest reading is a fast draw of 8 seeds at N = 16, picked by the best-rung rule on the same seeds it is
  estimated on, but this has not been tested. The direct test would be to rerun the A40's seeds 652000-652007 at
  N = 16 on the A100 (8 runs of 15 min). Until then the best-rung result is **unresolved**, not evidence that
  selection stops helping.
* **At equal N, both selection schemes reach mid and strict accuracy in 49-68 % of ABF's wall time, at every N from
  64 to 2048** (descriptive ratios of medians, no intervals). The quartiles of W_mid are disjoint from ABF's at
  N = 64, 256, 512, 1024 and 2048. At N = 4096 ABF does not reach mid accuracy in 7 of 8 runs; both selection arms do,
  in 156-158 s. The A40 study gave 54-83 % at mid on the same rungs.
* **For the selection arms the allocation hardly matters between N = 64 and N = 2048** (median W_mid 119-163 s), and
  both extremes lose: N = 8192 (25 ps per walker) reaches mid accuracy with no method; with ABF, N = 1 reaches it in
  4 of 8 runs within the cap.
* **At loose accuracy the three methods are equal** (best rungs 78-80 s).
* **Selection costs nothing per step** (within 1.7 % of ABF at every N).
* **The A100 node is slower than the A40 node below N ≈ 1500 and faster above.** The step is host-bound up to
  N ≈ 1024 (3.3-3.8 ms on the A100 node, 2.3-3.5 ms on the A40 node), so the same arm takes 5-53 % longer here in
  14 of the 15 arms with N = 64-1024, and 12-30 % less at N = 2048 and 4096.

## 2. Throughput (Figure A, `bench_tables.md`)

Hardware: one A100-SXM4-40GB + 2 cores of AMD EPYC 7713 per run; torch 2.6.0. Steady-state cost of one step of all
N walkers, ABF, median of 3 repeats [min, max]; the three methods differ by at most 1.7 %.

| N | 1 | 4 | 16 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A100, ms / step | 3.35 | 3.32 | 3.32 | 3.36 | 3.40 | 3.47 | 3.55 | 3.78 | 4.21 | 5.14 | 7.40 |
| A100, µs / walker-step | 3354 | 829 | 207 | 52.5 | 26.6 | 13.6 | 6.94 | 3.69 | 2.06 | 1.25 | 0.90 |
| A40 + 2 cores Xeon Platinum 8452Y (Vanda), ms / step | 2.32 | 2.47 | 2.56 | 2.64 | 2.69 | 2.83 | 3.06 | 3.52 | 4.59 | 7.22 | 13.07 |
| A100, initial ensemble (s) | 12 | 13 | 14 | 14 | 15 | 16 | 18 | 21 | 28 | 44 | 85 |

* **Flat up to N ≈ 512.** 512 walkers cost 6 % more per step than one. The step is bounded by the host: the
  Python loop and kernel launches on one EPYC 7713 core. Only from N ≈ 1024 does the GPU's work show.
* **Crossover with the A40 node near N = 1500.** The A40 node (Xeon Platinum 8452Y host, torch 2.14.1) is
  0.5-1.0 ms faster per step at N ≤ 512 (0.26 ms at 1024); the A100 is 8 % faster at N = 2048, 29 % at 4096 and 43 % at 8192.
* **Node-to-node spread** (production records, 4-10 nodes per rung): ±10-15 % at N ≤ 128 (for example 3.09-3.96
  ms at N = 64), ±3 % at N ≥ 1024. The runs of the 2-GPU g2 job were 3-9 % faster than the median at N ≤ 128.
  This is host noise on shared nodes, and it is part of every W in this file.
* **Software.** A torch 2.14.1 build on the A100 (development probe, `dev_probe_ala214/`) was 8.9 % cheaper per step
  at N ≤ 256, under the 10 % that the preregistered rule required to switch builds. So the host-bound floor is
  mostly the node, not the torch build.
* With the 900 s cap, the rungs N ≤ 512 stop at 255-288 ps per walker (A40: 296-394 ps); only N ≥ 1024 spend
  their budget (whole runs of 730-779 / 396-424 / 246-258 / 180-187 s at N = 1024 / 2048 / 4096 / 8192).

## 3. Per rung (Figure F, `prod_tables.md`)

Hardware: one A100-SXM4-40GB + 2 cores of AMD EPYC 7713 per run. Median wall seconds to persistent accuracy on the
timed clock, 8 seeds; "not reached (k)": the median is censored, k of 8 runs never got there within the run.

| N | T_N | per walker reached | ABF, mid | birth-death, mid | SMC-WFR, mid | ABF, strict | birth-death, strict | SMC-WFR, strict |
|---|---|---|---|---|---|---|---|---|
| 1 | 204.8 ns | 284 ps (cap) | not reached (4) | - | - | not reached (6) | - | - |
| 4 | 51.2 ns | 272-288 ps (cap) | 328 | 389 | 208 (1) | 581 (1) | 653 (2) | 404 (1) |
| 16 | 12.8 ns | 274-280 ps (cap) | **108** | **109** | 183 | **194** | 188 | 276 (1) |
| 64 | 3.2 ns | 268-280 ps (cap) | 219 | 133 | **119** | 325 | 197 | **161** |
| 128 | 1.6 ns | 270-278 ps (cap) | 240 | 163 | 132 | 370 | 228 | 218 |
| 256 | 800 ps | 264 ps (cap) | 209 | 132 | 125 | 297 | 199 | 167 |
| 512 | 400 ps | 255-264 ps (cap) | 224 | 125 | 127 | 332 | 184 | 188 |
| 1024 | 200 ps | 200 ps | 225 | 128 | 122 | 337 | 184 | 182 |
| 2048 | 100 ps | 100 ps | 224 | 122 | 128 | 335 | **179** | 190 |
| 4096 | 50 ps | 50 ps | not reached (7) | 156 | 158 | not reached (8) | 231 | 233 |
| 8192 | 25 ps | 25 ps | not reached (8) | not reached (8) | not reached (8) | not reached (8) | not reached (8) | not reached (8) |

Bold: the best rung of the method at that threshold. Thresholds: loose 0.8, mid 0.5, strict 0.35 kJ/mol; the
reference's own noise floor on e_F is 0.20 kJ/mol.

**Equal N, selection / ABF** (ratio of median W; timed clock):

| N | birth-death, mid | SMC-WFR, mid | birth-death, strict | SMC-WFR, strict | W_mid quartiles disjoint from ABF's |
|---|---|---|---|---|---|
| 64 | 0.61 | 0.55 | 0.61 | 0.49 | both |
| 128 | 0.68 | 0.55 | 0.62 | 0.59 | neither |
| 256 | 0.63 | 0.60 | 0.67 | 0.56 | both |
| 512 | 0.56 | 0.57 | 0.55 | 0.57 | both |
| 1024 | 0.57 | 0.54 | 0.55 | 0.54 | both |
| 2048 | 0.55 | 0.57 | 0.53 | 0.57 | both |

What the curves show (Figure F and `N_configurations_vs_wallclock.png`):
* **Same shape at every N ≥ 64, as on the A40.** The error rises while the bias ramps in (to 5-7 kJ/mol near
  15-40 s), then falls; the three methods coincide down to about 0.8 kJ/mol, which is why they tie at the loose
  threshold.
* **ABF then stalls on a shoulder near 0.7-0.8 kJ/mol; the selection arms do not.** The shoulder costs ABF about
  75-110 s at every N from 64 to 2048, and at 4096 ABF does not get past it within the run; it is the whole of the selection gain. After it the curves run parallel, ABF
  higher.
* **At N = 16 the ABF curve has no shoulder** in this seed set, and SMC-WFR's has one: at that N SMC-WFR acts
  (35-51 events per run) on 16 walkers, and its median W_mid is 69 % above ABF's.

## 4. Best rung of each method (`prod_tables.md`)

Hardware: every rung below ran on one A100-SXM4-40GB + 2 cores of AMD EPYC 7713. Median W of the best rungs and their
ratio (unpaired bootstrap, 10 000 resamples; descriptive, see section 6). A40 ratios for comparison.

| threshold | clock | ABF | birth-death | SMC-WFR | birth-death / ABF [95 % CI] | SMC-WFR / ABF [95 % CI] | SMC-WFR / birth-death [95 % CI] | A40: birth-death / ABF, SMC-WFR / ABF |
|---|---|---|---|---|---|---|---|---|
| loose | timed | N 16: 79 s | N 512: 80 s | N 64: 78 s | 1.02 [0.78, 1.16] | 0.99 [0.75, 1.19] | 0.97 [0.86, 1.15] | 1.00, 1.00 |
| mid | timed | N 16: 108 s | N 16: 109 s | N 64: 119 s | 1.01 [0.72, 1.47] | 1.11 [0.72, 1.53] | 1.10 [0.71, 1.49] | 0.60, 0.62 |
| mid | e2e | N 16: 112 s | N 16: 113 s | N 64: 124 s | 1.01 [0.73, 1.46] | 1.11 [0.73, 1.52] | 1.10 [0.72, 1.47] | 0.62, 0.63 |
| mid | full | N 16: 125 s | N 16: 126 s | N 64: 139 s | 1.01 [0.75, 1.40] | 1.11 [0.76, 1.46] | 1.10 [0.75, 1.43] | 0.65, 0.70 |
| strict | timed | N 16: 194 s | N 2048: 179 s | N 64: 161 s | 0.92 [0.39, 1.70] | 0.83 [0.31, 1.92] | 0.90 [0.69, 1.44] | 0.59, 0.57 |
| strict | e2e | N 16: 198 s | N 512: 187 s | N 64: 165 s | 0.94 [0.39, 1.71] | 0.83 [0.32, 1.90] | 0.88 [0.68, 1.43] | 0.60, 0.58 |
| strict | full | N 16: 212 s | N 512: 205 s | N 64: 179 s | 0.97 [0.42, 1.67] | 0.85 [0.34, 1.80] | 0.88 [0.69, 1.37] | 0.64, 0.61 |

* Clocks: *timed* from the engine's timed start; *e2e* from process launch (adds about 4 s); *full* adds the
  measured cost of the run's initial ensemble (14 s at N = 16, 14 s at 64).
* Every interval includes 1. ABF's best rung is N = 16 at every threshold. At mid, birth-death's best rung is the
  same N = 16, where it is ABF (section 1).
* Per seed, W_mid at N = 16 (s): ABF 177, 93, 110, 91, 97, 119, 106, 160 here, against 579, 295, 73, 153, 163, 82, 92,
  308 on the A40 (other seeds). None of the A100 seeds is slow; whether that is the draw is untested (section 1).
* Excluding the rungs where birth-death cannot act (N = 4, 16) is not part of the frozen rule and is not done here.
  On the ladder from N = 64 up, ABF's best W_mid would be 209 s (N = 256), and both selection arms' best is
  119-122 s.

## 5. A100 node vs A40 node (descriptive)

Different cards, host CPUs, torch builds and seeds; no run is paired across the studies.

| hardware | software | ABF, best W_mid | birth-death, best | SMC-WFR, best | equal-N selection / ABF, W_mid (N 64-2048) |
|---|---|---|---|---|---|
| A100-SXM4-40GB + 2 cores AMD EPYC 7713 (NSCC) | torch 2.6.0 | N 16: 108 s | N 16: 109 s | N 64: 119 s | 0.54-0.68 |
| A40 + 2 cores Xeon Platinum 8452Y (Vanda) | torch 2.14.1 | N 128: 157 s | N 64: 95 s | N 512: 98 s | 0.54-0.83 |

* Same rung, same method: the A100 node takes 5-53 % longer in 14 of the 15 arms with N = 64-1024 (SMC-WFR at
  N = 64 is 12 % faster; the per-step cost is 7-29 % higher there), and 12-15 % less at N = 2048 and 29-30 % less at N = 4096 (per step 10 % and 29 % cheaper).
* The selection gain at equal N is similar on both nodes. The best-rung results differ through one rung, ABF at
  N = 16, which converged in about half the A40's step count (section 1).

## 6. Caveats

* **Exploratory.** 8 seeds per arm; the best rung is picked on the seeds it is estimated on. The bootstrap intervals
  ignore that selection, and the N = 16 rung shows how much that matters.
* **The cap shapes the left half of the ladder.** For N ≤ 512, W is conditional on a 900 s run, "persistent" means
  until the cap, and these rungs spent 0.1-66 % of the budget.
* **W is read on the save grid**: about 13-14 s at N ≤ 256 (4000 steps), 0.9-7 s above.
* **Shared nodes.** The per-step cost varies ±10-15 % between nodes at small N, and it is in W.
* **One engine, one host-bound regime.** Up to N ≈ 1024 the A100 is mostly idle; a faster host core or a fused
  kernel would move every small-N number. The gateway / LTA A100 study routed small N to CPU cores; no CPU route was
  measured here.
* **One threshold metric and one reference** (noise floor 0.20 kJ/mol; strict is 1.7 times that).

## 7. What was run

* Benchmark: 93 windows of 2000 steps (3 repeats) + 33 initial ensembles. Production: 248 runs (31 arms × 8 seeds)
  + 88 initial ensembles. No missing record, no failed run, no run killed by a timeout or walltime.
* 25 lane jobs, 2026-12-09 18:13 to 2026-12-10 01:53 UTC: a g1 lane (1 GPU, 24 h; its resubmitted second job found
  no work left), one g2 job (2 GPUs), four gdev chains (1 GPU, 2 h each, resubmitting themselves; 5-6 jobs each). The last job to finish wrote the tables and figures.
* A100 card-hours: 51.4 allocated to the lane jobs (from their start and exit stamps; 49.6 of them inside runs),
  plus the short development jobs below. Preregistered cap: 80.
* Development, before the freeze: smoke + probe (job 26444232), torch 2.14.1 env built and probed inside a job
  (26444530; the login node could not unpack the torch wheel), qsub-from-a-compute-node check (26444571).
* The `.npz` curves and the initial ensembles are on NSCC scratch only (`results/nscc_a100_alanine/{prod,bench}/**/*.npz`,
  `init/`; about 60 MB); the per-run JSON records (with the hardware), tables and figures are tracked.
