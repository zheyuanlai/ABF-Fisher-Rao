# Table S1. Supplementary: strong-ABF configuration ABF-w10, Experiment I (B4–B6)

| benchmark | row | n | $\bar I_F$ median [IQR] | $e_F(T)$ median [IQR] | median G [95 % CI] | wins |
|---|---|---|---|---|---|---|
| B4 alanine dipeptide, $\xi=\phi$ (kJ/mol) | ABF-w10 (vs ABF) | 32 | 0.939 [0.923, 0.953] | 0.233 [0.223, 0.241] | -0.039 [-0.049, -0.017] | 27/32 |
|  | ABF-Diffusion vs ABF-w10 | 32 | – | – | -0.119 [-0.126, -0.105] | 31/32 |
|  | ABF-Linear vs ABF-w10 | 32 | – | – | -0.106 [-0.116, -0.100] | 31/32 |
|  | ABF-FR vs ABF-w10 | 32 | – | – | -0.107 [-0.120, -0.098] | 32/32 |
|  | ABF-SMC-FR vs ABF-w10 | 32 | – | – | -0.111 [-0.127, -0.092] | 32/32 |
| B5 alanine dipeptide, $\xi=\psi$ (kJ/mol) | ABF-w10 (vs ABF) | 32 | 2.22 [2.21, 2.22] | 2.16 [2.15, 2.16] | -0.002 [-0.003, +0.001] | 20/32 |
|  | ABF-Diffusion vs ABF-w10 | 32 | – | – | +0.001 [-0.000, +0.004] | 12/32 |
|  | ABF-Linear vs ABF-w10 | 32 | – | – | +0.002 [+0.000, +0.004] | 10/32 |
|  | ABF-FR vs ABF-w10 | 32 | – | – | +0.001 [-0.000, +0.003] | 11/32 |
|  | ABF-SMC-FR vs ABF-w10 | 32 | – | – | +0.001 [-0.000, +0.003] | 11/32 |
| B6 alanine dipeptide, $\xi=(\phi,\psi)$ (kJ/mol) | ABF-w10 (vs ABF) | 32 | 1.03 [1.02, 1.04] | 0.539 [0.537, 0.546] | +0.073 [+0.066, +0.086] | 0/32 |
|  | ABF-Diffusion vs ABF-w10 | 32 | – | – | -0.070 [-0.078, -0.062] | 32/32 |
|  | ABF-Linear vs ABF-w10 | 32 | – | – | -0.087 [-0.095, -0.078] | 32/32 |
|  | ABF-FR vs ABF-w10 | 32 | – | – | -0.069 [-0.081, -0.059] | 32/32 |
|  | ABF-SMC-FR vs ABF-w10 | 32 | – | – | -0.069 [-0.079, -0.060] | 32/32 |

* Supplementary: strong-ABF configuration ABF-w10 (secondary, descriptive; an ABF hyperparameter, not a method; every selection method uses the 5 ps ramp, so a comparison with ABF-w10 changes two things at once).
* ABF-w10: ABF with a 10 ps ramp (abf_warmup_steps 10,000 at Δt 1 fs) instead of 5 ps, otherwise the production configuration; 32 paired production seeds (the same seeds as every other arm).
* $\bar I_F$ and $e_F(T)$ quartiles: results/paper_campaign/analysis/prod/table1.json → arms (equal to the per-seed values of summaries/per_seed.json, checked).
* G = ($\bar I_F$(row method) − $\bar I_F$(reference)) / $\bar I_F$(reference) per paired seed; median G, its 95 % paired-bootstrap CI (10 000 resamples) and wins (seeds with G < 0, i.e. the row method lower) copied from table1.json → secondary (blocks alanine_*_vs_w10).  Preregistered secondary comparisons: descriptive, no test, no Holm adjustment.
