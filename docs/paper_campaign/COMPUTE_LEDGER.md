# Paper campaign: compute ledger

Every job of the campaign, its allocation and what it used, plus the workload inventory that sizes each phase before
its first submission (plan §9: no pilot is submitted before this inventory exists). Unit costs are measured, not
historical.

## 1. Hardware

* CPU: NSCC ASPIRE 2A, `normal` queue (routes to qdev / q4), one node = 2 × AMD EPYC 7713 64-core (128 cores),
  numba env `ltafl` (Python 3.12.15), one single-threaded process per run.
* GPU: NSCC ASPIRE 2A, one NVIDIA A100-SXM4-40GB per job (gdev ≤ 2 h, g1 > 2 h), 16 host cores of an AMD EPYC 7713,
  env `deca26` (torch 2.6.0+cu124, CUDA 12.4), float64, CUDA-graph replay.

## 1b. Allocation

Project `personal-e1297740` (`myprojects`, 2026-12-12 23:21 SGT): grant 100 000 SU, used 82 272, **balance 17 728 SU**.
1 CPU core-hour = 1 SU, 1 GPU-hour = 64 SU. A CPU job is charged for its whole allocation (128 cores × wall), a
GPU job per A100-hour. The campaign's planned total must fit this balance with a margin; the alanine GPU blocks
are the large items (section 4).

## 2. Measured unit costs (Phase 2 smoke)

CPU, job 26477393: 74 runs at once on one node (production size and horizon).

| benchmark | run | walker-steps | wall per run | µs / walker-step | core-h per run |
|---|---|---|---|---|---|
| gateway | N 2048, T 40 (1.6 M steps) | 3.28e9 | 459 s | 0.140 | 0.128 |
| LTA 150 K | N 1024, 300 000 steps | 3.07e8 | 532 s | 1.73 | 0.148 |
| B2 | N 1000, T 200 (100 000 steps) | 1.0e8 | 36 s | 0.36 | 0.010 |

The method changes the cost by less than 2 % in the gateway and LTA engines; in B2 the selection arms cost up to 8 % more
than ABF (0.34 vs 0.36 µs), since its step is cheap.

GPU (alanine), jobs 26477408 / 26477434, one A100-SXM4-40GB, float64, CUDA graphs, N = 2048 walkers per seed:

| case | batch (seeds × N) | ms / step | 100 ps (100 000 steps) | per seed | peak GPU memory |
|---|---|---|---|---|---|
| 1-D (φ) | 16 × 2048 | 23.3 | 39 min | 2.4 min | 1.06 GiB |
| 2-D | 8 × 2048 | 18.1 | 30 min | 3.8 min | 2.27 GiB |

Two 16-seed 1-D processes on one A100 (ref_phi ‖ ref_psi, job 26477627): 51.0 ms/step each, 1.59 ms per
seed-step against 1.46 for one 16-seed process alone: sharing a GPU gives no throughput at 16 seeds, so production
runs one 16-seed batch per GPU (23.3 ms/step, 39 min per 100 ps batch).

Pilot stages (8 seeds × 2048, 100 ps), measured 2026-12-13: 1-D with two processes sharing one A100 25.96 ms/step,
43.3 min per stage (1.62 ms per seed-step, against 1.46 for one 16-seed process); 2-D one process per A100 18.0
ms/step, 30.0 min per stage. First pass: 92 1-D stages ≈ 33 GPU-h, 46 2-D stages ≈ 23 GPU-h, ≈ 3600 SU.

The 2-D runner's memory guard estimates 1.35e-3 GiB per walker (22 GiB at 8 × 2048) against the measured 1.4e-4; the
batch stays at 8 seeds (a larger batch would need the guard changed, for about 20 % less cost per seed).

## 3. Jobs

| job | phase | queue, resources | wall | used | outcome |
|---|---|---|---|---|---|
| 26477310 | 2 validation | normal, 128 cores | 3 min | 6.4 core-h allocated | regressions PASS, suites (VALIDATION.md §1–2) |
| 26477325 | 2 validation rerun | normal, 128 cores | 3 min | 6.4 core-h allocated | failures classified pre-existing |
| 26477393 | 2 CPU smoke | normal, 128 cores | 10 min | 21 core-h allocated, 7.46 in runs | 74/74, check PASSED |
| 26477408 | 2 alanine smoke φ, ψ | gdev, 1 A100 | | | finished (docs/experiments.md) |
| 26477409, 26477429 | duplicates of the GPU smoke | gdev / g1 | 0 | 0 | cancelled before work (dual submission) |
| 26477434 | 2 alanine smoke 2-D | g1, 1 A100 | | | finished (docs/experiments.md) |

Rows from Phase 3 onward: section 5 (PBS history) and `docs/experiments.md` (every job id with what it did).

## 4. Workload inventory (before submission)

### Phase 3, CPU calibration (`configs/paper_campaign/jobs_pilot.json`, first pass)

Per benchmark (amended ladder, plan §4.2): 8 pilot seeds × (ABF + 3 tuned methods × 4 σ rungs × 5 κ rungs) = 488
runs, 1464 in all. Round times at 128 processes per node are **extrapolated** from the smoke's 74 at once (memory
bandwidth may slow a full node); the first pilot round re-measures them. Measured in job 26477558 (128 processes on
one EPYC 7713 node): an LTA run takes ≈ 650 s, 23 % longer than at the smoke's 74 at once.

| benchmark | runs | core-h | wall on one 128-core node (extrapolated) |
|---|---|---|---|
| gateway | 488 | 63 | ≈ 8 min per round of 128 |
| LTA | 488 | 72 | ≈ 9 min per round of 128 |
| B2 | 488 | 5 | < 1 min per round |
| total first pass | 1464 | 140 | ≈ 1.2 h on one node packed longest first (976 long runs ≈ 7.6 rounds of ≈ 9 min) |

Extensions and refinement add 8 runs per extra rung: refinement 2 rungs per σ and method (192 runs per benchmark,
≈ 55 core-h for all three), edges at most 2 upward per σ (cap 64 κ₀). Budget allowance for the calibration: ≈ 250 core-h.

### Phase 4, CPU production (estimate from the unit costs)

| block | runs | core-h |
|---|---|---|
| gateway: 32 seeds × 5 methods | 160 | 20 |
| LTA: 32 × 5 + R2 block 32 × 4 | 288 | 43 |
| B2: 32 × 5 + init sensitivity 16 × 5 | 240 | 2.4 |
| total | 688 | ≈ 65 |

### Phase 3–5, alanine on the A100 (estimate from the measured unit costs, section 2)

Per seed and 100 ps: 1-D 2.4 GPU-min in a batch of 16 (a batch of 8 is assumed 1.5× dearer per seed until measured),
2-D 3.8 GPU-min in a batch of 8. 1 GPU-h = 64 SU.

| block | arms × seeds | GPU-h | SU |
|---|---|---|---|
| references: ref_phi, ref_psi (16 seeds), ref_2d (8), sign pair (8 × 10 ps × 2) | | ≈ 2 | ≈ 130 |
| calibration first pass, per CV: ABF + 3 methods × 3 σ × 5 κ = 46 arms × 8 seeds | 1-D 2 × 368, 2-D 368 | 30–44 + 23 | 3400–4300 |
| calibration refinement / edges (≈ +40 %) | | ≈ 21–27 | ≈ 1300–1700 |
| production: 6 arms (5 methods + ABF-w10) × 32 seeds × 3 CVs | 576 | ≈ 28 | ≈ 1800 |
| wall-clock alanine φ (Phase 5), allocation sweep | | ≈ 20 | ≈ 1300 |
| **alanine total** | | **≈ 125–145** | **≈ 8000–9200** |

With the CPU blocks (calibration ≈ 250 core-h, production ≈ 65, wall-clock ≈ 100, all charged per node) the campaign
plans ≈ 9000–10 500 SU against the 17 728 SU balance, a margin of about 40 %. The alanine calibration is the largest
item. Its first pass (fixed by the rule) starts as soon as the pilot initial ensembles exist; the rounds after it
are sized by what the rule asks for. Queue limit: one running job per GPU queue (g1, gdev), so ≈ 60–70 h of wall time at two jobs at once,
less if a 4-GPU g3 job (four processes) starts.

## 5. Actual use (PBS job history, 2026-12-13)

Charged SU here are computed from PBS's own `resources_used.walltime` (`qstat -xf`, read 2026-12-13 22:21 SGT):
1 GPU-h = 64 SU for GPU jobs, ncpus × wall for CPU jobs (a CPU job is charged for its whole allocation). The project
balance below (`myprojects`) is authoritative; these sums explain it. The PBS history on the login node starts at job
26478750, so the Phase 2–3 jobs (and the CPU wall-clock smoke) are in `docs/experiments.md` only.

| block | jobs | GPU-h | CPU core-h allocated | SU (computed) |
|---|---|---|---|---|
| Phase 4, alanine production (2-D, ψ, φ batches + initial ensembles) | 29 (26478750–26480114) | 35.3 | 0 | 2260 |
| Phase 4, CPU production (688 runs) | 1 (26479307–26479307) | 0.0 | 82 | 82 |
| Phase 5, CPU wall-clock: gateway + LTA bench / fixed / pilot / confirmation / law | 10 (26480155–26482415) | 0.0 | 608 | 608 |
| Phase 5, alanine φ wall-clock: smoke, bench, 8 pilot parts, 16 confirmation parts | 26 (26479616–26483131) | 37.8 | 0 | 2421 |
| Phase 6, analysis (figure reduction, convergence export) | 2 (26481989–26484933) | 0.0 | 1 | 1 |
| Raw-data uploads to Hugging Face | 5 (26479560–26489740) | 0.0 | 8 | 8 |
| **total in the history window** | 73 | 73.1 | 699 | **5380** |

**Against the estimates (§4).**
* Phase 5 alanine: 37.8 GPU-h by the job walltimes. The deviation's cap was 45 GPU-h (PREREGISTRATION §8 item 1); the
  plan's full design was ≈ 106 GPU-h.
* Phase 5 CPU: the estimate was ≈ 100 core-h of runs. The jobs were charged as whole 128-core nodes, which is why the
  allocated core-hours are several times the run time.
* Every Phase 5 job exited 0.

**Failed or wasted jobs.**
* 26479061 (pc_ala_psR) never ran: it has no walltime.
* 26479560 (first upload) exited 3 after 3 min: `git` is missing on compute nodes, fixed in `hf_upload.py`.
* 26489359 (third upload, 21:37) was sent to node x1001c2s3b0n0 and never started: it stayed in PBS pre-run, with
  substate 41 and no stime. `qdel` and `qdel -W force` hung. It was replaced by 26489740 (22:20, node
  x1002c2s2b0n0).

**Project balance** (`myprojects`, personal-e1297740, grant 100 000 SU):

| time | used | balance | in doubt |
|---|---|---|---|
| 2026-12-12 23:21 SGT | 82 272 | 17 728 | – |
| 2026-12-13 08:24 SGT | – | 11 929 | – |
| 2026-12-13 17:11 SGT | 91 594 | 7 126 | 1 280 |
