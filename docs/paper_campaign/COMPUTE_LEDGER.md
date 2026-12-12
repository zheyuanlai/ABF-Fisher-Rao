# Paper campaign: compute ledger

Every job of the campaign, its allocation and what it used, plus the workload inventory that sizes each phase before
its first submission (plan §9: no pilot is submitted before this inventory exists). Unit costs are measured, not
historical.

## 1. Hardware

* CPU: NSCC ASPIRE 2A, `normal` queue (routes to qdev / q4), one node = 2 × AMD EPYC 7713 64-core (128 cores),
  numba env `ltafl` (Python 3.12.15), one single-threaded process per run.
* GPU: NSCC ASPIRE 2A, one NVIDIA A100-SXM4-40GB per job (gdev ≤ 2 h, g1 > 2 h), 16 host cores of an AMD EPYC 7713,
  env `deca26` (torch 2.6.0+cu124, CUDA 12.4), float64, CUDA-graph replay.

## 2. Measured unit costs (Phase 2 smoke)

CPU, job 26477393: 74 runs at once on one node (production size and horizon).

| benchmark | run | walker-steps | wall per run | µs / walker-step | core-h per run |
|---|---|---|---|---|---|
| gateway | N 2048, T 40 (1.6 M steps) | 3.28e9 | 459 s | 0.140 | 0.128 |
| LTA 150 K | N 1024, 300 000 steps | 3.07e8 | 532 s | 1.73 | 0.148 |
| B2 | N 1000, T 200 (100 000 steps) | 1.0e8 | 36 s | 0.36 | 0.010 |

The method changes the cost by less than 2 % in the gateway and LTA engines; in B2 the selection arms cost up to 8 % more
than ABF (0.34 vs 0.36 µs), since its step is cheap.

GPU (alanine): pending jobs 26477408 / 26477434.

## 3. Jobs

| job | phase | queue, resources | wall | used | outcome |
|---|---|---|---|---|---|
| 26477310 | 2 validation | normal, 128 cores | 3 min | 6.4 core-h allocated | regressions PASS, suites (VALIDATION.md §1–2) |
| 26477325 | 2 validation rerun | normal, 128 cores | 3 min | 6.4 core-h allocated | failures classified pre-existing |
| 26477393 | 2 CPU smoke | normal, 128 cores | 10 min | 21 core-h allocated, 7.46 in runs | 74/74, check PASSED |
| 26477408 | 2 alanine smoke φ, ψ | gdev, 1 A100 | | | running |
| 26477409, 26477429 | duplicates of the GPU smoke | gdev / g1 | 0 | 0 | cancelled before work (dual submission) |
| 26477434 | 2 alanine smoke 2-D | g1, 1 A100 | | | running |

## 4. Workload inventory (before submission)

### Phase 3, CPU calibration (`configs/paper_campaign/jobs_pilot.json`, first pass)

Per benchmark: 8 pilot seeds × (ABF + 3 tuned methods × 4 σ rungs × 3 κ rungs) = 296 runs.

| benchmark | runs | core-h | wall on one 128-core node |
|---|---|---|---|
| gateway | 296 | 38 | ≈ 8 min per round of 128 |
| LTA | 296 | 44 | ≈ 9 min per round of 128 |
| B2 | 296 | 3 | < 1 min per round |
| total first pass | 888 | 85 | ≈ 1 h if packed longest first (gateway and LTA mixed: 592 long runs ≈ 4.6 rounds of ≈ 9 min) |

Edge extensions add 8 runs per extra rung; at most (32 κ₀ cap) 4 per σ upward. Budget allowance: +50 % (≈ 43 core-h).

### Phase 4, CPU production (estimate from the unit costs)

| block | runs | core-h |
|---|---|---|
| gateway: 32 seeds × 5 methods | 160 | 20 |
| LTA: 32 × 5 + R2 block 32 × 4 | 288 | 43 |
| B2: 32 × 5 + init sensitivity 16 × 5 | 240 | 2.4 |
| total | 688 | ≈ 65 |
