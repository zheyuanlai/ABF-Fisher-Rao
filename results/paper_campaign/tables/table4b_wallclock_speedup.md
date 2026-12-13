# Table 4b. Experiment II: time to accuracy and speed-up against ABF (AMD EPYC 7713 CPU runs for B1 and B3; NVIDIA A100-SXM4-40GB + 2 host cores for B4)

| system (ε loose / mid / strict) | view | method | N | hardware per run | seeds | $W_{loose}$ (s) | $W_{mid}$ (s) | $W_{strict}$ (s) | S loose [95 % CI] | S mid [95 % CI] | S strict [95 % CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 entropic gateway (ε 0.02 / 0.0055 / 0.002) | fixed replica | ABF | 2048 | EPYC 7713, 16 cores | 32/32 | 4.39 [3.73, 4.88] | 28.9 [27.7, ∞] (20/32) | ∞ [∞, ∞] (0/32) | 1 (reference) | 1 (reference) | 1 (reference) |
|  |  | ABF-Diffusion | 2048 | EPYC 7713, 16 cores | 32/32 | 2.29 [2.18, 2.35] | 7.04 [6.26, 8.16] | 25.6 [21.6, ∞] (23/32) | 0.521 [0.489, 0.584] | 0.243 [n.i., 0.258] | 0‡ [n.i., n.i.] |
|  |  | ABF-Linear | 2048 | EPYC 7713, 16 cores | 32/32 | 2.29 [2.16, 2.56] | 8.57 [7.24, 10.5] | 30.4 [26.1, ∞] (19/32) | 0.522 [0.494, 0.586] | 0.296 [n.i., 0.336] | 0‡ [n.i., n.i.] |
|  |  | ABF-FR | 2048 | EPYC 7713, 16 cores | 32/32 | 2.64 [2.47, 2.8] | 6.95 [6.39, 8.05] | 23.8 [20, ∞] (24/32) | 0.601 [0.559, 0.681] | 0.240 [n.i., 0.256] | 0‡ [n.i., n.i.] |
|  |  | ABF-SMC-FR | 2048 | EPYC 7713, 16 cores | 32/32 | 1.84 [1.54, 2.06] | 7.46 [5.51, 10.1] | 28.1 [21, ∞] (19/32) | 0.420 [0.372, 0.468] | 0.258 [n.i., 0.330] | 0‡ [n.i., n.i.] |
|  | best allocation | ABF | 64 | EPYC 7713, 8 cores | 32/32 | 0.523 [0.438, 0.678] | 2.77 [1.43, 4.19] | 15.6 [7.75, 22.2] | 1 (reference) | 1 (reference) | 1 (reference) |
|  |  | ABF-Diffusion | 64 | EPYC 7713, 8 cores | 32/32 | 0.298 [0.259, 0.446] | 1.36 [0.841, 3.37] | 10.2 [5.34, 16.6] | 0.569 [0.482, 0.651] | 0.491 [0.321, 1.038] | 0.656 [0.387, 0.990] |
|  |  | ABF-Linear | 128 | EPYC 7713, 8 cores | 32/32 | 0.445 [0.39, 0.633] | 2.04 [1.23, 4.18] | 9.25 [7.22, 15.7] | 0.852 [0.703, 1.078] | 0.737 [0.466, 1.243] | 0.592 [0.457, 0.929] |
|  |  | ABF-FR | 128 | EPYC 7713, 8 cores | 32/32 | 0.427 [0.349, 0.492] | 1.38 [0.893, 2.65] | 5.2 [2.82, 10] | 0.816 [0.626, 0.986] | 0.498 [0.302, 1.004] | 0.333 [0.219, 0.523] |
|  |  | ABF-SMC-FR | 64 | EPYC 7713, 8 cores | 32/32 | 0.33 [0.273, 0.534] | 2.03 [1.12, 4.1] | 10.3 [6.47, 19.4] (31/32) | 0.631 [0.510, 0.832] | 0.731 [0.504, 1.564] | 0.662 [0.464, 1.172] |
| B3 ethane / LTA 150 K (ε 0.5 / 0.13 / 0.03 kJ/mol) | fixed replica | ABF | 1024 | EPYC 7713, 16 cores | 32/32 | 7.13 [5.6, 9.38] | ∞ [41, ∞] (12/32) | ∞ [∞, ∞] (0/32) | 1 (reference) | 1 (reference) | 1 (reference) |
|  |  | ABF-Diffusion | 1024 | EPYC 7713, 16 cores | 32/32 | 3.99 [3.59, 4.47] | 9.47 [8.24, 12.1] | ∞ [39.7, ∞] (11/32) | 0.561 [0.447, 0.623] | 0‡ [n.i., 0.215] | n.i. [n.i., n.i.] |
|  |  | ABF-Linear | 1024 | EPYC 7713, 16 cores | 32/32 | 3.31 [3.17, 3.52] | 5.87 [4.99, 7.08] | ∞ [∞, ∞] (8/32) | 0.465 [0.375, 0.515] | 0‡ [n.i., 0.134] | n.i. [n.i., n.i.] |
|  |  | ABF-FR | 1024 | EPYC 7713, 16 cores | 32/32 | 3.35 [3.19, 3.48] | 5.42 [4.94, 6.29] | ∞ [46.5, ∞] (9/32) | 0.470 [0.374, 0.520] | 0‡ [n.i., 0.127] | n.i. [n.i., n.i.] |
|  |  | ABF-SMC-FR | 1024 | EPYC 7713, 16 cores | 32/32 | 3.18 [3.08, 3.31] | 5.85 [4.54, 6.84] | ∞ [∞, ∞] (1/32) | 0.446 [0.354, 0.491] | 0‡ [n.i., 0.131] | n.i. [n.i., n.i.] |
|  | best allocation | ABF | 32 | EPYC 7713, 16 cores | 32/32 | 0.955 [0.623, 1.49] | 4.01 [3.17, 9.09] | ∞ [49.3, ∞] (15/32) | 1 (reference) | 1 (reference) | 1 (reference) |
|  |  | ABF-Diffusion | 256 | EPYC 7713, 16 cores | 32/32 | 1.41 [1.27, 1.5] | 3.87 [3.21, 4.59] | ∞ [30.4, ∞] (15/32) | 1.478 [1.057, 2.086] | 0.965 [0.534, 1.188] | n.i. [n.i., n.i.] |
|  |  | ABF-Linear | 256 | EPYC 7713, 16 cores | 32/32 | 1.11 [1.02, 1.21] | 3.46 [2.42, 5.21] | 57.9 [34.7, ∞] (17/32) | 1.160 [0.834, 1.646] | 0.862 [0.418, 1.330] | 0‡ [n.i., n.i.] |
|  |  | ABF-FR | 128 | EPYC 7713, 16 cores | 32/32 | 0.68 [0.613, 0.802] | 3.34 [2.08, 5.56] | 57.4 [42.1, ∞] (18/32) | 0.711 [0.491, 1.038] | 0.832 [0.428, 1.071] | 0‡ [n.i., n.i.] |
|  |  | ABF-SMC-FR | 128 | EPYC 7713, 16 cores | 32/32 | 0.617 [0.578, 0.729] | 4.34 [2.47, 6.87] | ∞ [56.1, ∞] (9/32) | 0.646 [0.462, 0.945] | 1.081 [0.551, 1.552] | n.i. [n.i., n.i.] |
| B4 alanine dipeptide, $\xi=\phi$ (ε 1 / 0.5 / 0.35 kJ/mol) | fixed replica | ABF | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 3/16 | 74 [72.6, 75] | 229 [215, 230] | 322 [305, 327] | 1 (reference) | 1 (reference) | 1 (reference) |
|  |  | ABF-w10 | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | 83.5 [82.5, 84.9] | 121 [117, 123] | 197 [170, 220] | incomplete | incomplete | incomplete |
|  |  | ABF-Diffusion | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | 74.3 [72.6, 75.9] | 126 [123, 129] | 184 [181, 185] | incomplete | incomplete | incomplete |
|  |  | ABF-Linear | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | 75.5 [75.3, 76] | 127 [123, 132] | 188 [185, 200] | incomplete | incomplete | incomplete |
|  |  | ABF-FR | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | 75.1 [74.1, 75.6] | 132 [130, 134] | 198 [196, 203] | incomplete | incomplete | incomplete |
|  |  | ABF-SMC-FR | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | 77.2 [76.3, 78.7] | 132 [129, 133] | 188 [183, 195] | incomplete | incomplete | incomplete |
|  | best allocation | ABF | 16 | A100-SXM4-40GB + 2 EPYC 7713 cores | 5/16 | 58.1 [53.7, 80.7] | 133 [114, 134] | 277 [178, 284] (4/5) | 1 (reference) | 1 (reference) | 1 (reference) |
|  |  | ABF-w10 | 128 | A100-SXM4-40GB + 2 EPYC 7713 cores | 3/16 | 66.3 [64.7, 75.5] | 85.2 [85.1, 102] | 123 [112, 137] | incomplete | incomplete | incomplete |
|  |  | ABF-Diffusion | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | 69.6 [68.1, 70.6] | 110 [108, 111] | 152 [151, 155] | incomplete | incomplete | incomplete |
|  |  | ABF-Linear | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 1/16 | 69.1 [69.1, 69.1] | 116 [116, 116] | 160 [160, 160] | incomplete | incomplete | incomplete |
|  |  | ABF-FR | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 3/16 | 72.5 [70.3, 72.7] | 122 [111, 130] | 191 [167, 216] | incomplete | incomplete | incomplete |
|  |  | ABF-SMC-FR | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 1/16 | 71.9 [71.9, 71.9] | 121 [121, 121] | 178 [178, 178] | incomplete | incomplete | incomplete |

* $W_\epsilon$: timed wall-clock seconds at the first save after which $e_F$ ≤ ε at every later save (process start-up and the initial ensemble excluded); median [IQR] over seeds by quantile_inf (censored seeds = +∞; (reached/n) when some are censored).  Fixed replica: censored at the end of the horizon; best allocation: censored at $W_{cap}$.
* S = median $W_\epsilon$(method) / median $W_\epsilon$(ABF) over the paired confirmation seeds (< 1: the method reaches ε sooner), 95 % percentile CI from a paired bootstrap (10 000 resamples, numpy default_rng(20261213)); PREREGISTRATION §6.1.  Copied as written by wc_cpu.speedup_paired / wc_alanine.speedups in the layers' confirm/summary.json; n.i. = not identifiable (a censored median in the ratio or in the bootstrap); ‡ ratio 0: the method's median is finite and ABF's is +∞; 'incomplete': seeds still missing (the layer computes no speed-up then).
* Hardware as in Table 4a: AMD EPYC 7713 (B1, B3; cores per run in Table 4a), NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713 per run (B4).
* B4 provisional: fixed 3–4/16, best 1–5/16 seeds: still running; speed-ups not yet computed by the layer.
