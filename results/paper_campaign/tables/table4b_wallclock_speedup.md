# Table 4b. Experiment II: time to accuracy and speed-up against ABF

| system (ε loose / mid / strict) | view | method | N | hardware per run | seeds | $W_{loose}$ (s) | $W_{mid}$ (s) | $W_{strict}$ (s) | S loose [95 % CI] | S mid [95 % CI] | S strict [95 % CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 entropic gateway (ε 0.02 / 0.0055 / 0.002) | fixed replica | ABF | 2048 | EPYC 7713, 16 cores | 32/32 | 4.39 [3.73, 4.88] | 28.9 [27.7, ∞] (20/32) | ∞ [∞, ∞] (0/32) | 1 (reference) | 1 (reference) | 1 (reference) |
|  |  | ABF-Diffusion | 2048 | EPYC 7713, 16 cores | 32/32 | 2.29 [2.18, 2.35] | 7.04 [6.26, 8.16] | 25.6 [21.6, ∞] (23/32) | 0.521 [0.489, 0.584] | 0.243 [n.i., 0.258] | 0‡ [n.i., n.i.] |
|  |  | ABF-Linear | 2048 | EPYC 7713, 16 cores | 32/32 | 2.29 [2.16, 2.56] | 8.57 [7.24, 10.5] | 30.4 [26.1, ∞] (19/32) | 0.522 [0.494, 0.586] | 0.296 [n.i., 0.336] | 0‡ [n.i., n.i.] |
|  |  | ABF-FR | 2048 | EPYC 7713, 16 cores | 32/32 | 2.64 [2.47, 2.8] | 6.95 [6.39, 8.05] | 23.8 [20, ∞] (24/32) | 0.601 [0.559, 0.681] | 0.24 [n.i., 0.256] | 0‡ [n.i., n.i.] |
|  |  | ABF-SMC-FR | 2048 | EPYC 7713, 16 cores | 32/32 | 1.84 [1.54, 2.06] | 7.46 [5.51, 10.1] | 28.1 [21, ∞] (19/32) | 0.42 [0.372, 0.468] | 0.258 [n.i., 0.33] | 0‡ [n.i., n.i.] |
|  | best allocation | ABF | 64 | EPYC 7713, 8 cores | 32/32 | 0.523 [0.438, 0.678] | 2.77 [1.43, 4.19] | 15.6 [7.75, 22.2] | 1 (reference) | 1 (reference) | 1 (reference) |
|  |  | ABF-Diffusion | 64 | EPYC 7713, 8 cores | 32/32 | 0.298 [0.259, 0.446] | 1.36 [0.841, 3.37] | 10.2 [5.34, 16.6] | 0.569 [0.482, 0.651] | 0.491 [0.321, 1.04] | 0.656 [0.387, 0.99] |
|  |  | ABF-Linear | 128 | EPYC 7713, 8 cores | 32/32 | 0.445 [0.39, 0.633] | 2.04 [1.23, 4.18] | 9.25 [7.22, 15.7] | 0.852 [0.703, 1.08] | 0.737 [0.466, 1.24] | 0.592 [0.457, 0.929] |
|  |  | ABF-FR | 128 | EPYC 7713, 8 cores | 32/32 | 0.427 [0.349, 0.492] | 1.38 [0.893, 2.65] | 5.2 [2.82, 10] | 0.816 [0.626, 0.986] | 0.498 [0.302, 1] | 0.333 [0.219, 0.523] |
|  |  | ABF-SMC-FR | 64 | EPYC 7713, 8 cores | 32/32 | 0.33 [0.273, 0.534] | 2.03 [1.12, 4.1] | 10.3 [6.47, 19.4] (31/32) | 0.631 [0.51, 0.832] | 0.731 [0.504, 1.56] | 0.662 [0.464, 1.17] |
| B3 ethane / LTA 150 K (ε 0.5 / 0.13 / 0.03 kJ/mol) | fixed replica | ABF | 1024 | EPYC 7713, 16 cores | 25/32 | 7.13 [4.22, 9.32] | ∞ [41.1, ∞] (8/25) | ∞ [∞, ∞] (0/25) | 1 (reference) | 1 (reference) | 1 (reference) |
|  |  | ABF-Diffusion | 1024 | EPYC 7713, 16 cores | 25/32 | 3.97 [3.6, 4.66] | 9.42 [8.18, 12.1] | ∞ [47.3, ∞] (8/25) | incomplete | incomplete | incomplete |
|  |  | ABF-Linear | 1024 | EPYC 7713, 16 cores | 26/32 | 3.35 [3.18, 3.53] | 6.08 [5.11, 7.2] | ∞ [47.3, ∞] (8/26) | incomplete | incomplete | incomplete |
|  |  | ABF-FR | 1024 | EPYC 7713, 16 cores | 26/32 | 3.38 [3.2, 3.51] | 5.7 [5.15, 6.78] | ∞ [46.2, ∞] (8/26) | incomplete | incomplete | incomplete |
|  |  | ABF-SMC-FR | 1024 | EPYC 7713, 16 cores | 25/32 | 3.19 [3.09, 3.3] | 6 [4.72, 7.5] | ∞ [∞, ∞] (0/25) | incomplete | incomplete | incomplete |
|  | best allocation | ABF | 32 | EPYC 7713, 16 cores | 25/32 | 1.15 [0.704, 1.64] | 4.49 [3.22, 9.14] | ∞ [45.6, ∞] (12/25) | 1 (reference) | 1 (reference) | 1 (reference) |
|  |  | ABF-Diffusion | 256 | EPYC 7713, 16 cores | 26/32 | 1.41 [1.3, 1.52] | 4 [3.13, 4.72] | ∞ [29.8, ∞] (11/26) | incomplete | incomplete | incomplete |
|  |  | ABF-Linear | 256 | EPYC 7713, 16 cores | 26/32 | 1.12 [1.03, 1.26] | 3.08 [2.37, 5.14] | 55.6 [30, ∞] (14/26) | incomplete | incomplete | incomplete |
|  |  | ABF-FR | 128 | EPYC 7713, 16 cores | 25/32 | 0.686 [0.612, 0.802] | 3.48 [2.2, 5.6] | 56.8 [43.2, ∞] (14/25) | incomplete | incomplete | incomplete |
|  |  | ABF-SMC-FR | 128 | EPYC 7713, 16 cores | 25/32 | 0.616 [0.574, 0.716] | 4.53 [2.53, 6.86] | ∞ [57.7, ∞] (7/25) | incomplete | incomplete | incomplete |
| B4 alanine dipeptide, $\xi=\phi$ (ε 1 / 0.5 / 0.35 kJ/mol) | fixed replica | ABF | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 3/16 | 74 [72.6, 75] | 229 [215, 230] | 322 [305, 327] | 1 (reference) | 1 (reference) | 1 (reference) |
|  |  | ABF-w10 | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 2/16 | 84.1 [81.9, 86.3] | 117 [114, 120] | 199 [187, 211] | incomplete | incomplete | incomplete |
|  |  | ABF-Diffusion | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 2/16 | 72.3 [72, 72.6] | 122 [121, 123] | 182 [179, 185] | incomplete | incomplete | incomplete |
|  |  | ABF-Linear | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 3/16 | 75.5 [75.2, 76.5] | 124 [123, 127] | 185 [184, 188] | incomplete | incomplete | incomplete |
|  |  | ABF-FR | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 1/16 | 76.7 [76.7, 76.7] | 128 [128, 128] | 196 [196, 196] | incomplete | incomplete | incomplete |
|  |  | ABF-SMC-FR | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 2/16 | 78.7 [77.6, 79.8] | 134 [133, 135] | 193 [189, 198] | incomplete | incomplete | incomplete |
|  | best allocation | ABF | 16 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | 69.4 [56.9, 81] | 124 [106, 149] | 228 [156, 279] | 1 (reference) | 1 (reference) | 1 (reference) |
|  |  | ABF-w10 | 128 | A100-SXM4-40GB + 2 EPYC 7713 cores | 1/16 | 63 [63, 63] | 85 [85, 85] | 123 [123, 123] | incomplete | incomplete | incomplete |
|  |  | ABF-Diffusion | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 0/16 | – | – | – | incomplete | incomplete | incomplete |
|  |  | ABF-Linear | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 0/16 | – | – | – | incomplete | incomplete | incomplete |
|  |  | ABF-FR | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 1/16 | 72.5 [72.5, 72.5] | 122 [122, 122] | 191 [191, 191] | incomplete | incomplete | incomplete |
|  |  | ABF-SMC-FR | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 0/16 | – | – | – | incomplete | incomplete | incomplete |

* $W_\epsilon$: timed wall-clock seconds at the first save after which $e_F$ ≤ ε at every later save (process start-up and the initial ensemble excluded); median [IQR] over seeds by quantile_inf (censored seeds = +∞; (reached/n) when some are censored).  Fixed replica: censored at the end of the horizon; best allocation: censored at W_cap.
* S = median $W_\epsilon$(method) / median $W_\epsilon$(ABF) over the paired confirmation seeds (< 1: the method reaches ε sooner), 95 % percentile CI from a paired bootstrap (10 000 resamples, numpy default_rng(20261213)); PREREGISTRATION §6.1.  Copied as written by wc_cpu.speedup_paired / wc_alanine.speedups in the layers' confirm/summary.json; n.i. = not identifiable (a censored median in the ratio or in the bootstrap); ‡ ratio 0: the method's median is finite and ABF's is +∞; 'incomplete': seeds still missing (the layer computes no speed-up then).
* Hardware as in Table 4a: AMD EPYC 7713 (B1, B3; cores per run in Table 4a), NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713 per run (B4).
* B3 provisional: fixed 25–26/32, best 25–26/32 seeds: still running; speed-ups not yet computed by the layer.
* B4 provisional: fixed 1–3/16, best 0–4/16 seeds: still running; speed-ups not yet computed by the layer.
