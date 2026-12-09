# Alanine dipeptide (xi = phi) on one A100: smoke tables

**Hardware (smoke, from the 6 records):** NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713 (16-core PBS job).  Driver 580.178.04; torch 2.6.0+cu124; 1 GPU node(s), 1 distinct A100 card(s).  The engine runs on the GPU; the host process (Python, kernel launches, CUDA-graph replay) is pinned to 2 CPU core(s).

Budget B = 204,800,000 walker-steps (N x T = 204.8 walker-ns), wall cap 900 s per run.  W = wall seconds from the engine's timed start to persistent accuracy (e_F <= threshold at every later save); thresholds loose 0.8, mid 0.5, strict 0.35 kJ/mol.  Median [25 %, 75 %] over the seeds; a run that never reaches the threshold counts as infinitely slow.

| N | T_N (ps) | method | hardware | seeds | capped runs | simulated per walker (ps) | run wall (s) | ms / step | final e_F | W_loose | **W_mid** | W_strict | censored (loose / mid / strict) | events |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 3200 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 1 | 20 | 69 | 3.40 | 0.880 | not reached [not reached, not reached] | **not reached [not reached, not reached]** | not reached [not reached, not reached] | 1 / 1 / 1 | 0 |
| 64 | 3200 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 1 | 20 | 66 | 3.27 | 0.753 | 65.7 [65.7, 65.7] | **not reached [not reached, not reached]** | not reached [not reached, not reached] | 0 / 1 / 1 | 18 |
| 64 | 3200 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 1 | 20 | 67 | 3.33 | 0.847 | not reached [not reached, not reached] | **not reached [not reached, not reached]** | not reached [not reached, not reached] | 1 / 1 / 1 | 20 |
| 2048 | 100 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 1 | 14.5 | 61 | 4.18 | 1.503 | not reached [not reached, not reached] | **not reached [not reached, not reached]** | not reached [not reached, not reached] | 1 / 1 / 1 | 0 |
| 2048 | 100 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 1 | 14.5 | 61 | 4.21 | 1.425 | not reached [not reached, not reached] | **not reached [not reached, not reached]** | not reached [not reached, not reached] | 1 / 1 / 1 | 470 |
| 2048 | 100 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 1 | 14.5 | 61 | 4.19 | 1.467 | not reached [not reached, not reached] | **not reached [not reached, not reached]** | not reached [not reached, not reached] | 1 / 1 / 1 | 507 |

## Best rung per method (exploratory: chosen and estimated on the same seeds)

| threshold | clock | ABF | ABF + birth-death | ABF + SMC-WFR |
|---|---|---|---|---|
| loose | timed | none | N = 64, A100-SXM4-40GB, 2 host cores: 65.66 s | none |
| loose | e2e | none | N = 64, A100-SXM4-40GB, 2 host cores: 70.05 s | none |
| loose | full | none | N = 64, A100-SXM4-40GB, 2 host cores: 86.85 s | none |
| mid | timed | none | none | none |
| mid | e2e | none | none | none |
| mid | full | none | none | none |
| strict | timed | none | none | none |
| strict | e2e | none | none | none |
| strict | full | none | none | none |

## Ratios of the best rungs (median W of the first / median W of the second; < 1: the first is faster)

| contrast | threshold | clock | rungs | ratio [95 % CI] | bootstrap p |
|---|---|---|---|---|---|
