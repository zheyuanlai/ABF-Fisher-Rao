# Table 4c. Experiment II, alanine φ: speed-up against the strong-ABF arm ABF-w10 (secondary; NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713)

| system | view | contrast | N | hardware per run | seeds | S loose [95 % CI] | S mid [95 % CI] | S strict [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| B4 alanine dipeptide, $\xi=\phi$ | fixed replica | ABF-Diffusion vs ABF-w10 | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 0.883 [0.865, 0.910] | 1.046 [1.011, 1.075] | 0.911 [0.786, 1.130] |
|  |  | ABF-Linear vs ABF-w10 | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 0.888 [0.869, 0.915] | 1.075 [1.016, 1.112] | 0.943 [0.826, 1.153] |
|  |  | ABF-FR vs ABF-w10 | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 0.883 [0.867, 0.908] | 1.064 [1.031, 1.092] | 0.958 [0.819, 1.171] |
|  |  | ABF-SMC-FR vs ABF-w10 | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 0.885 [0.869, 0.911] | 1.073 [1.036, 1.104] | 0.949 [0.823, 1.164] |
|  | best allocation | ABF-Diffusion vs ABF-w10 | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 0.990 [0.937, 1.038] | 1.142 [1.028, 1.277] | 0.902 [0.640, 0.998] |
|  |  | ABF-Linear vs ABF-w10 | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 0.989 [0.934, 1.058] | 1.190 [1.061, 1.328] | 0.947 [0.657, 1.093] |
|  |  | ABF-FR vs ABF-w10 | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 0.994 [0.961, 1.043] | 1.215 [1.108, 1.360] | 0.981 [0.690, 1.109] |
|  |  | ABF-SMC-FR vs ABF-w10 | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 1.023 [0.968, 1.070] | 1.231 [1.128, 1.367] | 0.978 [0.705, 1.125] |

* S as in Table 4b with ABF-w10 as the reference (wc_alanine.SPEEDUP_REFS, secondary, descriptive); hardware: NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713 per run.
