# A100 throughput of the alanine engine (benchmark windows)

**Hardware (benchmark, from the 31 records):** NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713 (16-core PBS job).  Driver 580.178.04; torch 2.6.0+cu124; 1 GPU node(s), 1 distinct A100 card(s).  The engine runs on the GPU; the host process (Python, kernel launches, CUDA-graph replay) is pinned to 2 CPU core(s).

Steady-state cost per step over the second half of a 2000-step window, one seed per process (median over the repeats; min-max in brackets).  'full run' = c_ss x n_steps(N), the wall time the whole budget would take at that rung.

| N | method | hardware | repeats | ms / step | us / walker-step | full run | start overhead (s) | graph capture (s) | initial ensemble (s) | peak GPU GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 3.358 [3.358, 3.358] | 3358.34 | 191.1 h | 4.4 | 0.6 | 11.6 | 0.02 |
| 4 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 3.424 [3.424, 3.424] | 855.91 | 48.7 h | 4.3 | 0.5 | 13.2 | 0.02 |
| 4 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 3.342 [3.342, 3.342] | 835.55 | 47.5 h | 4.1 | 0.5 | 13.2 | 0.02 |
| 4 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 3.398 [3.398, 3.398] | 849.56 | 48.3 h | 3.8 | 0.5 | 13.2 | 0.02 |
| 16 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 3.368 [3.368, 3.368] | 210.50 | 12.0 h | 4.0 | 0.6 | 13.7 | 0.02 |
| 16 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 3.419 [3.419, 3.419] | 213.67 | 12.2 h | 4.1 | 0.7 | 13.7 | 0.02 |
| 16 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 3.342 [3.342, 3.342] | 208.89 | 11.9 h | 4.1 | 0.7 | 13.7 | 0.02 |
| 64 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 3.322 [3.322, 3.322] | 51.90 | 3.0 h | 4.3 | 0.8 | 14.1 | 0.02 |
| 64 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 3.355 [3.355, 3.355] | 52.42 | 3.0 h | 4.1 | 0.7 | 14.1 | 0.02 |
| 64 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 3.331 [3.331, 3.331] | 52.05 | 3.0 h | 3.8 | 0.5 | 14.1 | 0.02 |
| 128 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 3.404 [3.404, 3.404] | 26.59 | 91 min | 3.8 | 0.5 | 14.5 | 0.02 |
| 128 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 3.428 [3.428, 3.428] | 26.78 | 91 min | 3.8 | 0.5 | 14.5 | 0.03 |
| 128 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 3.371 [3.371, 3.371] | 26.34 | 90 min | 3.8 | 0.5 | 14.5 | 0.03 |
| 256 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 3.473 [3.473, 3.473] | 13.56 | 46 min | 3.8 | 0.5 | 15.7 | 0.02 |
| 256 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 3.469 [3.469, 3.469] | 13.55 | 46 min | 4.4 | 0.5 | 15.7 | 0.03 |
| 256 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 3.476 [3.476, 3.476] | 13.58 | 46 min | 3.8 | 0.5 | 15.7 | 0.03 |
| 512 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 3.587 [3.587, 3.587] | 7.01 | 24 min | 3.8 | 0.5 | 17.6 | 0.02 |
| 512 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 3.593 [3.593, 3.593] | 7.02 | 24 min | 3.9 | 0.5 | 17.6 | 0.03 |
| 512 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 3.599 [3.599, 3.599] | 7.03 | 24 min | 3.9 | 0.5 | 17.6 | 0.03 |
| 1024 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 3.792 [3.792, 3.792] | 3.70 | 13 min | 3.8 | 0.5 | 21.1 | 0.03 |
| 1024 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 3.801 [3.801, 3.801] | 3.71 | 13 min | 3.9 | 0.5 | 21.1 | 0.03 |
| 1024 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 3.818 [3.818, 3.818] | 3.73 | 13 min | 3.9 | 0.5 | 21.1 | 0.03 |
| 2048 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 4.170 [4.170, 4.170] | 2.04 | 417 s | 3.9 | 0.5 | 27.7 | 0.07 |
| 2048 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 4.191 [4.191, 4.191] | 2.05 | 419 s | 3.8 | 0.5 | 27.7 | 0.07 |
| 2048 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 4.194 [4.194, 4.194] | 2.05 | 419 s | 3.9 | 0.5 | 27.7 | 0.07 |
| 4096 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 5.132 [5.132, 5.132] | 1.25 | 257 s | 3.9 | 0.5 | 44.4 | 0.14 |
| 4096 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 5.123 [5.123, 5.123] | 1.25 | 256 s | 3.9 | 0.5 | 44.4 | 0.14 |
| 4096 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 5.119 [5.119, 5.119] | 1.25 | 256 s | 3.9 | 0.5 | 44.4 | 0.14 |
| 8192 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 7.456 [7.456, 7.456] | 0.91 | 186 s | 3.9 | 0.5 | 85.2 | 0.26 |
| 8192 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 7.419 [7.419, 7.419] | 0.91 | 185 s | 3.9 | 0.5 | 85.2 | 0.26 |
| 8192 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 7.426 [7.426, 7.426] | 0.91 | 186 s | 3.9 | 0.5 | 85.2 | 0.26 |
