# Table 4a. Experiment II: measured timing, force evaluations and computational overhead (AMD EPYC 7713 CPU runs for B1 and B3; NVIDIA A100-SXM4-40GB + 2 host cores for B4)

| system | view | method | N | hardware per run | seeds | completion wall (s) median [IQR] | ÷ ABF | bench µs / walker-step | overhead vs ABF (bench) | selection share (bench) | force evals to mid | $\bar I_F^{wall}(W^*)$ median [IQR] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 entropic gateway | fixed replica | ABF | 2048 | EPYC 7713, 16 cores | 32/32 | 29.9 [29, 30.5] | 1.000 | 0.00834 | +0.0 % | 0.0 % | 3.2e9 | 0.0239 [0.0225, 0.0248] (8 runs ended before $W^*$) |
|  |  | ABF-Diffusion | 2048 | EPYC 7713, 16 cores | 32/32 | 30.6 [29.9, 31.4] | 1.023 | 0.00864 | +3.6 % | 2.9 % | 7.5e8 | 0.016 [0.0149, 0.0168] (1 run ended before $W^*$) |
|  |  | ABF-Linear | 2048 | EPYC 7713, 16 cores | 32/32 | 30.6 [30.1, 31.3] | 1.024 | 0.00868 | +4.0 % | 2.8 % | 9.2e8 | 0.0164 [0.0148, 0.0177] |
|  |  | ABF-FR | 2048 | EPYC 7713, 16 cores | 32/32 | 31.5 [30.3, 31.9] | 1.052 | 0.00879 | +5.4 % | 4.0 % | 7.4e8 | 0.017 [0.016, 0.0182] (2 runs ended before $W^*$) |
|  |  | ABF-SMC-FR | 2048 | EPYC 7713, 16 cores | 32/32 | 30.2 [29.6, 30.9] | 1.010 | 0.00851 | +2.0 % | 1.6 % | 8.2e8 | 0.0136 [0.0119, 0.0151] (5 runs ended before $W^*$) |
|  | best allocation | ABF | 64 | EPYC 7713, 8 cores | 32/32 | 72.4 [71.4, 74.7] | – | 0.0208 | +0.0 % | 0.0 % | 1.3e8 | 0.00484 [0.00382, 0.00552] |
|  |  | ABF-Diffusion | 64 | EPYC 7713, 8 cores | 32/32 | 73.3 [72.5, 75.9] | – | 0.022 | +5.7 % | 3.8 % | 5.4e7 | 0.00345 [0.00287, 0.00447] |
|  |  | ABF-Linear | 128 | EPYC 7713, 8 cores | 32/32 | 65.8 [63.3, 67.2] | – | 0.0186 | +5.2 % | 3.5 % | 1e8 | 0.00453 [0.00376, 0.00548] |
|  |  | ABF-FR | 128 | EPYC 7713, 8 cores | 32/32 | 65.5 [64.3, 67] | – | 0.0187 | +5.9 % | 4.5 % | 7.2e7 | 0.00366 [0.00334, 0.00461] |
|  |  | ABF-SMC-FR | 64 | EPYC 7713, 8 cores | 32/32 | 73.6 [72.3, 75.5] | – | 0.0213 | +2.3 % | 1.1 % | 9.3e7 | 0.00351 [0.00294, 0.00502] |
| B3 ethane / LTA 150 K | fixed replica | ABF | 1024 | EPYC 7713, 16 cores | 32/32 | 44.8 [42.7, 45.7] | 1.000 | 0.138 | +0.0 % | 0.0 % | ∞ | 0.482 [0.456, 0.522] (10 runs ended before $W^*$) |
|  |  | ABF-Diffusion | 1024 | EPYC 7713, 16 cores | 32/32 | 49.8 [47.5, 50.9] | 1.113 | 0.156 | +13.4 % | 7.1 % | 5.9e7 | 0.289 [0.271, 0.311] |
|  |  | ABF-Linear | 1024 | EPYC 7713, 16 cores | 32/32 | 49.5 [47.5, 50.8] | 1.106 | 0.155 | +12.4 % | 6.9 % | 3.9e7 | 0.268 [0.257, 0.279] |
|  |  | ABF-FR | 1024 | EPYC 7713, 16 cores | 32/32 | 48 [46.6, 49.8] | 1.073 | 0.157 | +13.7 % | 5.8 % | 3.6e7 | 0.271 [0.256, 0.285] |
|  |  | ABF-SMC-FR | 1024 | EPYC 7713, 16 cores | 32/32 | 46.4 [43.9, 47.2] | 1.037 | 0.143 | +3.9 % | 1.5 % | 3.9e7 | 0.276 [0.265, 0.291] |
|  | best allocation | ABF | 32 | EPYC 7713, 16 cores | 32/32 | 73 [71.4, 74] | – | 0.332 | +0.0 % | 0.0 % | 1.2e7 | 0.112 [0.0923, 0.137] |
|  |  | ABF-Diffusion | 256 | EPYC 7713, 16 cores | 32/32 | 60.7 [58.5, 62.1] | – | 0.191 | +14.9 % | 10.9 % | 2e7 | 0.138 [0.128, 0.148] |
|  |  | ABF-Linear | 256 | EPYC 7713, 16 cores | 32/32 | 60.4 [58.3, 62.6] | – | 0.188 | +12.9 % | 10.8 % | 1.9e7 | 0.134 [0.121, 0.147] |
|  |  | ABF-FR | 128 | EPYC 7713, 16 cores | 32/32 | 68.5 [66.9, 70.2] | – | 0.214 | +13.0 % | 10.5 % | 1.5e7 | 0.11 [0.1, 0.117] |
|  |  | ABF-SMC-FR | 128 | EPYC 7713, 16 cores | 32/32 | 61.9 [60.2, 63.8] | – | 0.195 | +2.6 % | 3.3 % | 2.2e7 | 0.117 [0.107, 0.138] |
| B4 alanine dipeptide, $\xi=\phi$ | fixed replica | ABF | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 3/16 | 398 [397, 404] | 1.000 | 2.04 | +0.0 % | – | 1.2e8 | pending ($W^*$) |
|  |  | ABF-w10 | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | 398 [398, 404] | 1.002 | 2.06 | +1.0 % | – | 6e7 | pending ($W^*$) |
|  |  | ABF-Diffusion | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | 399 [398, 400] | 1.004 | 2.04 | -0.1 % | – | 6.5e7 | pending ($W^*$) |
|  |  | ABF-Linear | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | 403 [401, 408] | 1.015 | 2.05 | +0.6 % | – | 6.5e7 | pending ($W^*$) |
|  |  | ABF-FR | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | 399 [398, 403] | 1.004 | 2.03 | -0.4 % | – | 6.7e7 | pending ($W^*$) |
|  |  | ABF-SMC-FR | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | 404 [398, 412] | 1.016 | 2.05 | +0.3 % | – | 6.6e7 | pending ($W^*$) |
|  | best allocation | ABF | 16 | A100-SXM4-40GB + 2 EPYC 7713 cores | 5/16 | 482 [482, 483] | – | 206 | +0.0 % | – | 6.4e5 | pending ($W^*$) |
|  |  | ABF-w10 | 128 | A100-SXM4-40GB + 2 EPYC 7713 cores | 3/16 | 481 [481, 482] | – | 26 | -1.9 % | – | 3.5e6 | pending ($W^*$) |
|  |  | ABF-Diffusion | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | 483 [483, 483] | – | 3.72 | +0.7 % | – | 3.1e7 | pending ($W^*$) |
|  |  | ABF-Linear | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 1/16 | 481 [481, 481] | – | 3.71 | +0.3 % | – | 3.3e7 | pending ($W^*$) |
|  |  | ABF-FR | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 3/16 | 483 [482, 483] | – | 3.71 | +0.3 % | – | 3.3e7 | pending ($W^*$) |
|  |  | ABF-SMC-FR | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 1/16 | 481 [481, 481] | – | 3.73 | +0.9 % | – | 3.3e7 | pending ($W^*$) |

* Hardware (from the run records): B1, B3: one NSCC ASPIRE 2A CPU node, 2 × AMD EPYC 7713 64-Core Processor, each run pinned to whole 8-core CCDs, parallel (OpenMP, counter-noise) engine on every confirmation run (cores per run as listed; best allocation: the bench's fastest implementation and thread count at the chosen N); B4: NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713 (16-core PBS job) per run (NVIDIA A100-SXM4-40GB, torch 2.6.0+cu124, CUDA 12.4, driver 580.178.04, env deca26).
* Fixed replica: $N_{fixed}$ walkers over the Experiment I horizon (B1 N 2048 × 1.6e6 steps, B3 N 1024 × 3e5 steps, B4 N 2048 × 100 ps); best allocation: each method at its pilot-chosen N (smallest pilot median $W_{mid}$) for B / N walker-steps or about 1.15 × $W_{cap}$, whichever is shorter, $W_\epsilon$ above $W_{cap}$ censored ($W_{cap}$ 60 s CPU, 480 s A100).  Completion wall: timed wall at the run's last save; ÷ ABF: ratio of median completion walls in the fixed view (same N and horizon).
* Bench: median wall per walker-step of the method at the run's (N, cores) over 3 bench repeats (CPU) or 3 bench seeds (A100); overhead vs ABF: that ÷ ABF's at the same N and cores, minus 1; selection share: KDE scoring + selection time over the bench window's total (CPU timer split).  On the A100 the arms differ by at most 3.1 % at any bench N (3 seeds): no measurable overhead.
* Force evals to mid: N × steps at the $W_{mid}$ save, median over seeds (∞: the median is censored).
* $\bar I_F^{wall}(W^*)$ = $(1/W^*)\int_0^{W^*} e_F(w)\,dw$ ($e_{flat}$ before the first save), $W^*$ = floor(min over methods of the median fixed-replica completion wall): B1 29 s (argmin abf); B3 43 s (argmin abf); B4 pending (all 16 confirmation seeds needed).
* B4 provisional: fixed 3–4/16, best 1–5/16 seeds: the confirmation was still running when this table was made (summary source: wc_alanine.summarize_confirm(write=False): confirm/summary.json not written yet).
* A run that ended before $W^*$ holds its final error up to $W^*$ (expB_common.ibar_wall).
