# A100 throughput of the alanine engine (benchmark windows)

**Hardware (benchmark, from the 31 records):** NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713 (16-core PBS job).  Driver 580.178.04; torch 2.14.1+cu126; 1 GPU node(s), 1 distinct A100 card(s).  The engine runs on the GPU; the host process (Python, kernel launches, CUDA-graph replay) is pinned to 2 CPU core(s).

Steady-state cost per step over the second half of a 2000-step window, one seed per process (median over the repeats; min-max in brackets).  'full run' = c_ss x n_steps(N), the wall time the whole budget would take at that rung.

| N | method | hardware | repeats | ms / step | us / walker-step | full run | start overhead (s) | graph capture (s) | initial ensemble (s) | peak GPU GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 2.791 [2.791, 2.791] | 2790.85 | 158.8 h | 5.3 | 2.7 | 12.5 | 0.02 |
| 4 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 2.958 [2.958, 2.958] | 739.55 | 42.1 h | 4.4 | 1.9 | 13.0 | 0.02 |
| 4 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 3.029 [3.029, 3.029] | 757.33 | 43.1 h | 4.1 | 1.7 | 13.0 | 0.02 |
| 4 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 2.970 [2.970, 2.970] | 742.40 | 42.2 h | 3.8 | 1.7 | 13.0 | 0.02 |
| 16 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 3.009 [3.009, 3.009] | 188.03 | 10.7 h | 3.5 | 1.5 | 13.7 | 0.02 |
| 16 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 3.076 [3.076, 3.076] | 192.24 | 10.9 h | 4.8 | 2.0 | 13.7 | 0.02 |
| 16 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 2.990 [2.990, 2.990] | 186.85 | 10.6 h | 3.4 | 1.4 | 13.7 | 0.02 |
| 64 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 3.076 [3.076, 3.076] | 48.06 | 2.7 h | 3.8 | 1.4 | 14.1 | 0.02 |
| 64 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 3.112 [3.112, 3.112] | 48.63 | 2.8 h | 3.4 | 1.4 | 14.1 | 0.02 |
| 64 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 3.095 [3.095, 3.095] | 48.35 | 2.8 h | 4.2 | 1.7 | 14.1 | 0.02 |
| 128 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 3.115 [3.115, 3.115] | 24.34 | 83 min | 3.9 | 1.5 | 14.3 | 0.02 |
| 128 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 3.155 [3.155, 3.155] | 24.65 | 84 min | 3.7 | 1.5 | 14.3 | 0.03 |
| 128 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 3.090 [3.090, 3.090] | 24.14 | 82 min | 3.4 | 1.4 | 14.3 | 0.03 |
| 256 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 3.231 [3.231, 3.231] | 12.62 | 43 min | 3.5 | 1.4 | 15.5 | 0.02 |
| 256 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 3.248 [3.248, 3.248] | 12.69 | 43 min | 4.6 | 1.4 | 15.5 | 0.03 |
| 256 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 3.228 [3.228, 3.228] | 12.61 | 43 min | 3.9 | 1.5 | 15.5 | 0.03 |
| 512 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 3.357 [3.357, 3.357] | 6.56 | 22 min | 3.6 | 1.4 | 17.0 | 0.02 |
| 512 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 3.378 [3.378, 3.378] | 6.60 | 23 min | 3.4 | 1.4 | 17.0 | 0.03 |
| 512 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 3.361 [3.361, 3.361] | 6.56 | 22 min | 3.3 | 1.4 | 17.0 | 0.03 |
| 1024 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 3.575 [3.575, 3.575] | 3.49 | 12 min | 3.8 | 1.4 | 20.1 | 0.03 |
| 1024 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 3.538 [3.538, 3.538] | 3.46 | 12 min | 3.4 | 1.4 | 20.1 | 0.03 |
| 1024 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 3.571 [3.571, 3.571] | 3.49 | 12 min | 4.0 | 1.6 | 20.1 | 0.03 |
| 2048 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 3.879 [3.879, 3.879] | 1.89 | 388 s | 3.4 | 1.4 | 26.2 | 0.07 |
| 2048 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 3.909 [3.909, 3.909] | 1.91 | 391 s | 3.7 | 1.4 | 26.2 | 0.07 |
| 2048 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 3.866 [3.866, 3.866] | 1.89 | 387 s | 3.3 | 1.4 | 26.2 | 0.07 |
| 4096 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 4.739 [4.739, 4.739] | 1.16 | 237 s | 3.8 | 1.4 | 41.2 | 0.13 |
| 4096 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 4.684 [4.684, 4.684] | 1.14 | 234 s | 3.5 | 1.4 | 41.2 | 0.13 |
| 4096 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 4.750 [4.750, 4.750] | 1.16 | 237 s | 4.2 | 1.8 | 41.2 | 0.13 |
| 8192 | ABF | A100-SXM4-40GB + 2 host cores | 1 | 6.836 [6.836, 6.836] | 0.83 | 171 s | 3.4 | 1.4 | 78.9 | 0.26 |
| 8192 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 1 | 6.836 [6.836, 6.836] | 0.83 | 171 s | 3.8 | 1.4 | 78.9 | 0.26 |
| 8192 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 1 | 6.840 [6.840, 6.840] | 0.83 | 171 s | 3.4 | 1.4 | 78.9 | 0.26 |
