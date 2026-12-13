# Table S2a. Supplementary: ABF-w10 in Experiment II, B4 alanine dipeptide φ (ε 1 / 0.5 / 0.35 kJ/mol; NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713)

| view | N | hardware per run | seeds | completion wall (s) median [IQR] | ÷ ABF | overhead vs ABF (bench) | force evals to mid | $\bar I_F^{wall}(W^*)$ median [IQR] | $W_{loose}$ (s) | $W_{mid}$ (s) | $W_{strict}$ (s) | S loose vs ABF [95 % CI] | S mid vs ABF [95 % CI] | S strict vs ABF [95 % CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed replica | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 408 [398, 416] | 1.020 | +1.0 % | 6.1e7 | 0.98 [0.956, 1.01] (7 runs ended before $W^*$) | 85.9 [83.6, 87.3] | 121 [119, 124] | 203 [166, 233] | 1.136 [1.105, 1.162] | 0.527 [0.504, 0.560] | 0.628 [0.492, 0.727] |
| best allocation | 128 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 482 [481, 483] | – | -1.9 % | 3.9e6 | 0.796 [0.74, 0.864] | 69.5 [65.5, 74.2] | 98.7 [88.4, 108] | 186 [167, 255] | 0.846 [0.597, 1.045] | 0.525 [0.279, 0.653] | 0.662 [n.i., 0.913] |

* Supplementary: strong-ABF configuration ABF-w10 (secondary, descriptive; an ABF hyperparameter, not a method; every selection method uses the 5 ps ramp, so a comparison with ABF-w10 changes two things at once).
* Columns as in Tables 4a and 4b; S = median $W_\epsilon$(ABF-w10) / median $W_\epsilon$(ABF) over the 16 paired confirmation seeds with its 95 % paired-bootstrap CI, copied from results/paper_campaign/wallclock/alanine/confirm/summary.json (wc_alanine.speedups).  W* 400 s for every arm.

# Table S2b. Supplementary: speed-up of each selection method against ABF-w10 (formerly Table 4c)

| view | contrast | N | hardware per run | seeds | S loose [95 % CI] | S mid [95 % CI] | S strict [95 % CI] |
|---|---|---|---|---|---|---|---|
| fixed replica | ABF-Diffusion vs ABF-w10 | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 0.883 [0.865, 0.910] | 1.046 [1.011, 1.075] | 0.911 [0.786, 1.130] |
|  | ABF-Linear vs ABF-w10 | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 0.888 [0.869, 0.915] | 1.075 [1.016, 1.112] | 0.943 [0.826, 1.153] |
|  | ABF-FR vs ABF-w10 | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 0.883 [0.867, 0.908] | 1.064 [1.031, 1.092] | 0.958 [0.819, 1.171] |
|  | ABF-SMC-FR vs ABF-w10 | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 0.885 [0.869, 0.911] | 1.073 [1.036, 1.104] | 0.949 [0.823, 1.164] |
| best allocation | ABF-Diffusion vs ABF-w10 | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 0.990 [0.937, 1.038] | 1.142 [1.028, 1.277] | 0.902 [0.640, 0.998] |
|  | ABF-Linear vs ABF-w10 | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 0.989 [0.934, 1.058] | 1.190 [1.061, 1.328] | 0.947 [0.657, 1.093] |
|  | ABF-FR vs ABF-w10 | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 0.994 [0.961, 1.043] | 1.215 [1.108, 1.360] | 0.981 [0.690, 1.109] |
|  | ABF-SMC-FR vs ABF-w10 | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 16/16 | 1.023 [0.968, 1.070] | 1.231 [1.128, 1.367] | 0.978 [0.705, 1.125] |

* S as in Table 4b with ABF-w10 as the reference (wc_alanine.SPEEDUP_REFS; secondary, descriptive); hardware: NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713 (16-core PBS job) per run.
