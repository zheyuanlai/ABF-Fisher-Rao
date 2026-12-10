# A100 throughput of the alanine engine (benchmark windows)

**Hardware (benchmark, from the 93 records):** NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713 (16-core PBS job); NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713 (32-core PBS job).  Driver 580.178.04; torch 2.6.0+cu124; 5 GPU node(s), 6 distinct A100 card(s).  The engine runs on the GPU; the host process (Python, kernel launches, CUDA-graph replay) is pinned to 2 CPU core(s).

Steady-state cost per step over the second half of a 2000-step window, one seed per process (median over the repeats; min-max in brackets).  'full run' = c_ss x n_steps(N), the wall time the whole budget would take at that rung.

| N | method | hardware | repeats | ms / step | us / walker-step | full run | start overhead (s) | graph capture (s) | initial ensemble (s) | peak GPU GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ABF | A100-SXM4-40GB + 2 host cores | 3 | 3.354 [3.297, 3.723] | 3353.88 | 190.8 h | 4.0 | 0.5 | 11.5 | 0.02 |
| 4 | ABF | A100-SXM4-40GB + 2 host cores | 3 | 3.316 [3.298, 3.456] | 828.92 | 47.2 h | 4.1 | 0.5 | 13.2 | 0.02 |
| 4 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 3 | 3.362 [3.283, 3.446] | 840.52 | 47.8 h | 3.9 | 0.6 | 13.2 | 0.02 |
| 4 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 3 | 3.344 [3.280, 3.380] | 836.05 | 47.6 h | 3.8 | 0.5 | 13.2 | 0.02 |
| 16 | ABF | A100-SXM4-40GB + 2 host cores | 3 | 3.317 [3.288, 3.426] | 207.32 | 11.8 h | 3.8 | 0.5 | 13.7 | 0.02 |
| 16 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 3 | 3.324 [3.311, 3.352] | 207.77 | 11.8 h | 3.9 | 0.5 | 13.7 | 0.02 |
| 16 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 3 | 3.262 [3.023, 3.375] | 203.86 | 11.6 h | 3.8 | 0.6 | 13.7 | 0.02 |
| 64 | ABF | A100-SXM4-40GB + 2 host cores | 3 | 3.361 [3.331, 3.377] | 52.51 | 3.0 h | 3.8 | 0.5 | 14.3 | 0.02 |
| 64 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 3 | 3.339 [3.297, 3.398] | 52.17 | 3.0 h | 4.2 | 0.7 | 14.3 | 0.02 |
| 64 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 3 | 3.335 [3.334, 3.406] | 52.11 | 3.0 h | 3.8 | 0.5 | 14.3 | 0.02 |
| 128 | ABF | A100-SXM4-40GB + 2 host cores | 3 | 3.398 [3.355, 3.450] | 26.55 | 91 min | 3.8 | 0.5 | 14.6 | 0.02 |
| 128 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 3 | 3.342 [3.295, 3.376] | 26.11 | 89 min | 3.8 | 0.5 | 14.6 | 0.03 |
| 128 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 3 | 3.365 [3.349, 3.427] | 26.29 | 90 min | 4.1 | 0.7 | 14.6 | 0.03 |
| 256 | ABF | A100-SXM4-40GB + 2 host cores | 3 | 3.468 [3.415, 3.493] | 13.55 | 46 min | 3.9 | 0.6 | 15.8 | 0.02 |
| 256 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 3 | 3.444 [3.437, 3.455] | 13.45 | 46 min | 3.8 | 0.5 | 15.8 | 0.03 |
| 256 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 3 | 3.415 [3.256, 3.464] | 13.34 | 46 min | 4.0 | 0.6 | 15.8 | 0.03 |
| 512 | ABF | A100-SXM4-40GB + 2 host cores | 3 | 3.552 [3.545, 3.573] | 6.94 | 24 min | 3.9 | 0.5 | 17.8 | 0.02 |
| 512 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 3 | 3.579 [3.565, 3.596] | 6.99 | 24 min | 3.9 | 0.5 | 17.8 | 0.03 |
| 512 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 3 | 3.581 [3.538, 3.587] | 7.00 | 24 min | 3.9 | 0.5 | 17.8 | 0.03 |
| 1024 | ABF | A100-SXM4-40GB + 2 host cores | 3 | 3.781 [3.780, 3.827] | 3.69 | 13 min | 4.5 | 0.7 | 21.2 | 0.03 |
| 1024 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 3 | 3.813 [3.768, 3.822] | 3.72 | 13 min | 3.8 | 0.6 | 21.2 | 0.03 |
| 1024 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 3 | 3.790 [3.770, 3.790] | 3.70 | 13 min | 3.8 | 0.5 | 21.2 | 0.03 |
| 2048 | ABF | A100-SXM4-40GB + 2 host cores | 3 | 4.209 [4.206, 4.222] | 2.06 | 421 s | 3.8 | 0.5 | 27.7 | 0.07 |
| 2048 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 3 | 4.209 [4.198, 4.216] | 2.06 | 421 s | 4.0 | 0.5 | 27.7 | 0.07 |
| 2048 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 3 | 4.186 [4.175, 4.209] | 2.04 | 419 s | 3.9 | 0.5 | 27.7 | 0.07 |
| 4096 | ABF | A100-SXM4-40GB + 2 host cores | 3 | 5.139 [4.942, 5.174] | 1.25 | 257 s | 4.1 | 0.5 | 44.4 | 0.14 |
| 4096 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 3 | 5.112 [5.110, 5.133] | 1.25 | 256 s | 4.0 | 0.6 | 44.4 | 0.14 |
| 4096 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 3 | 5.132 [5.121, 5.147] | 1.25 | 257 s | 4.1 | 0.6 | 44.4 | 0.14 |
| 8192 | ABF | A100-SXM4-40GB + 2 host cores | 3 | 7.402 [7.392, 7.444] | 0.90 | 185 s | 3.9 | 0.6 | 85.1 | 0.26 |
| 8192 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 3 | 7.444 [7.427, 7.454] | 0.91 | 186 s | 3.9 | 0.5 | 85.1 | 0.26 |
| 8192 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 3 | 7.423 [7.407, 7.433] | 0.91 | 186 s | 3.8 | 0.5 | 85.1 | 0.26 |
