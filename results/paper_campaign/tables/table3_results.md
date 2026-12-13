# Table 3. Experiment I: main convergence results

| benchmark | method | n | $\bar I_F$ median [IQR] | $\bar I_F/\bar I_F$(ABF): median [95 % CI] | wins | p (Holm) | verdict | $e_F(T)$ median [IQR] | $\bar I_F^u/\bar I_F^u$(ABF) [95 % CI] | R | ESS min / max family |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 entropic gateway (reduced) | ABF | 32 | 0.0219 [0.0208, 0.0234] | 1 | – | – | reference | 0.00558 [0.00514, 0.00586] |  | – | – |
| B1 entropic gateway (reduced) | ABF-Diffusion | 32 | 0.0143 [0.0134, 0.016] | 0.634 [0.614, 0.690] | 31/32 | 1.7e-08 | better | 0.00175 [0.0013, 0.00213] |  | 1.97 | 0.163 / 0.021 (8/32 seeds ESS < 0.15) |
| B1 entropic gateway (reduced) | ABF-Linear | 32 | 0.0143 [0.0131, 0.0156] | 0.650 [0.610, 0.688] | 32/32 | 1.1e-08 | better | 0.00223 [0.00171, 0.00264] |  | 4.2 | 0.267 / 0.017 |
| B1 entropic gateway (reduced) | ABF-FR | 32 | 0.0148 [0.0141, 0.0157] | 0.678 [0.622, 0.722] | 32/32 | 1.1e-08 | better | 0.00176 [0.0011, 0.00211] |  | 2.04 | 0.266 / 0.013 (1/32 seeds ESS < 0.15) |
| B1 entropic gateway (reduced) | ABF-SMC-FR | 32 | 0.0118 [0.0108, 0.0131] | 0.542 [0.515, 0.559] | 32/32 | 1.1e-08 | better | 0.00165 [0.00141, 0.00218] |  | 11 | 0.052 / 0.074 (32/32 seeds ESS < 0.15, 3 family > 0.10) |
| B2 three-well bi-channel (reduced) | ABF | 32 | 0.0815 [0.0794, 0.0853] | 1 | – | – | reference | 0.0132 [0.011, 0.0149] |  | – | – |
| B2 three-well bi-channel (reduced) | ABF-Diffusion | 32 | 0.0827 [0.08, 0.0872] | 1.012 [1.002, 1.020] | 9/32 | 0.0012 | worse | 0.0142 [0.0127, 0.0169] |  | 0.283 | 0.958 / 0.003 |
| B2 three-well bi-channel (reduced) | ABF-Linear | 32 | 0.0875 [0.0814, 0.0923] | 1.054 [1.037, 1.074] | 3/32 | 3.3e-07 | worse | 0.0149 [0.0128, 0.0186] |  | 0.304 | 0.889 / 0.004 |
| B2 three-well bi-channel (reduced) | ABF-FR | 32 | 0.086 [0.081, 0.0894] | 1.032 [1.024, 1.050] | 4/32 | 2.2e-07 | worse | 0.0156 [0.0106, 0.0175] |  | 0.214 | 0.938 / 0.003 |
| B2 three-well bi-channel (reduced) | ABF-SMC-FR | 32 | 0.0883 [0.0836, 0.0943] | 1.072 [1.057, 1.096] | 0/32 | 1.1e-08 | worse | 0.021 [0.0163, 0.0234] |  | 0.451 | 0.929 / 0.003 |
| B3 ethane / LTA 150 K (kJ/mol) | ABF | 32 | 0.312 [0.294, 0.326] | 1 | – | – | reference | 0.14 [0.128, 0.154] |  | – | – |
| B3 ethane / LTA 150 K (kJ/mol) | ABF-Diffusion | 32 | 0.0881 [0.0785, 0.0999] | 0.286 [0.265, 0.315] | 32/32 | 1.1e-08 | better | 0.031 [0.0257, 0.0362] |  | 0.893 | 0.360 / 0.013 |
| B3 ethane / LTA 150 K (kJ/mol) | ABF-Linear | 32 | 0.0687 [0.0575, 0.0799] | 0.220 [0.193, 0.236] | 32/32 | 1.1e-08 | better | 0.0372 [0.0246, 0.0499] |  | 0.927 | 0.235 / 0.022 |
| B3 ethane / LTA 150 K (kJ/mol) | ABF-FR | 32 | 0.0682 [0.0583, 0.0759] | 0.211 [0.197, 0.238] | 32/32 | 1.1e-08 | better | 0.0331 [0.0229, 0.0526] |  | 0.915 | 0.228 / 0.023 |
| B3 ethane / LTA 150 K (kJ/mol) | ABF-SMC-FR | 32 | 0.081 [0.0754, 0.0882] | 0.263 [0.247, 0.281] | 32/32 | 1.1e-08 | better | 0.0474 [0.0422, 0.0543] |  | 13.1 | 0.151 / 0.036 (15/32 seeds ESS < 0.15) |
| B4 alanine dipeptide, $\xi=\phi$ (kJ/mol) | ABF | 32 | 0.977 [0.952, 0.991] | 1 | – | – | reference | 0.306 [0.292, 0.319] | 1 | – | – |
| B4 alanine dipeptide, $\xi=\phi$ (kJ/mol) | ABF-w10 | 32 | 0.939 [0.923, 0.953] | 0.961 [0.951, 0.983] | 27/32 | – | descriptive | 0.233 [0.223, 0.241] |  | – | – |
| B4 alanine dipeptide, $\xi=\phi$ (kJ/mol) | ABF-Diffusion | 32 | 0.832 [0.809, 0.84] | 0.855 [0.837, 0.874] | 32/32 | 1.1e-08 | better | 0.212 [0.207, 0.219] | 1.093 [1.083, 1.111] | 0.86 | 0.781 / 0.003 |
| B4 alanine dipeptide, $\xi=\phi$ (kJ/mol) | ABF-Linear | 32 | 0.837 [0.819, 0.851] | 0.861 [0.854, 0.868] | 32/32 | 1.1e-08 | better | 0.211 [0.207, 0.217] | 1.091 [1.066, 1.102] | 0.652 | 0.809 / 0.003 |
| B4 alanine dipeptide, $\xi=\phi$ (kJ/mol) | ABF-FR | 32 | 0.834 [0.824, 0.855] | 0.860 [0.851, 0.879] | 32/32 | 1.1e-08 | better | 0.216 [0.212, 0.225] | 1.076 [1.068, 1.098] | 0.688 | 0.806 / 0.003 |
| B4 alanine dipeptide, $\xi=\phi$ (kJ/mol) | ABF-SMC-FR | 32 | 0.833 [0.816, 0.849] | 0.853 [0.844, 0.874] | 32/32 | 1.1e-08 | better | 0.213 [0.207, 0.219] | 1.099 [1.088, 1.102] | 0.751 | 0.796 / 0.003 |
| B5 alanine dipeptide, $\xi=\psi$ (kJ/mol) | ABF | 32 | 2.22 [2.21, 2.22] | 1 | – | – | reference | 2.15 [2.15, 2.16] | 1 | – | – |
| B5 alanine dipeptide, $\xi=\psi$ (kJ/mol) | ABF-w10 | 32 | 2.22 [2.21, 2.22] | 0.998 [0.997, 1.001] | 20/32 | – | descriptive | 2.16 [2.15, 2.16] |  | – | – |
| B5 alanine dipeptide, $\xi=\psi$ (kJ/mol) | ABF-Diffusion | 32 | 2.22 [2.22, 2.22] | 1.000 [0.999, 1.001] | 14/32 | 1 | unresolved | 2.15 [2.15, 2.16] | 1.002 [1.000, 1.002] | 0.0356 | 0.990 / 0.001 |
| B5 alanine dipeptide, $\xi=\psi$ (kJ/mol) | ABF-Linear | 32 | 2.22 [2.22, 2.22] | 1.001 [1.000, 1.002] | 13/32 | 0.45 | unresolved | 2.16 [2.15, 2.16] | 1.001 [1.000, 1.003] | 0.0469 | 0.983 / 0.001 |
| B5 alanine dipeptide, $\xi=\psi$ (kJ/mol) | ABF-FR | 32 | 2.22 [2.21, 2.22] | 1.000 [0.999, 1.002] | 17/32 | 1 | unresolved | 2.15 [2.15, 2.16] | 1.000 [0.998, 1.002] | 0.0339 | 0.989 / 0.001 |
| B5 alanine dipeptide, $\xi=\psi$ (kJ/mol) | ABF-SMC-FR | 32 | 2.22 [2.21, 2.22] | 1.000 [0.999, 1.002] | 16/32 | 1 | unresolved | 2.15 [2.15, 2.16] | 1.000 [0.998, 1.002] | 0.0581 | 0.985 / 0.001 |
| B6 alanine dipeptide, $\xi=(\phi,\psi)$ (kJ/mol) | ABF | 32 | 0.962 [0.954, 0.97] | 1 | – | – | reference | 0.546 [0.542, 0.548] | 1 | – | – |
| B6 alanine dipeptide, $\xi=(\phi,\psi)$ (kJ/mol) | ABF-w10 | 32 | 1.03 [1.02, 1.04] | 1.073 [1.066, 1.086] | 0/32 | – | descriptive | 0.539 [0.537, 0.546] |  | – | – |
| B6 alanine dipeptide, $\xi=(\phi,\psi)$ (kJ/mol) | ABF-Diffusion | 32 | 0.962 [0.951, 0.973] | 1.003 [0.996, 1.006] | 14/32 | 1 | unresolved | 0.544 [0.539, 0.547] | 1.005 [1.000, 1.014] | 0.0959 | 0.964 / 0.001 |
| B6 alanine dipeptide, $\xi=(\phi,\psi)$ (kJ/mol) | ABF-Linear | 32 | 0.943 [0.932, 0.95] | 0.978 [0.975, 0.989] | 29/32 | 1.3e-05 | better | 0.538 [0.535, 0.541] | 1.007 [1.001, 1.019] | 0.883 | 0.705 / 0.003 |
| B6 alanine dipeptide, $\xi=(\phi,\psi)$ (kJ/mol) | ABF-FR | 32 | 0.962 [0.951, 0.971] | 0.999 [0.997, 1.006] | 18/32 | 1 | unresolved | 0.546 [0.54, 0.549] | 0.999 [0.992, 1.014] | 0.0884 | 0.968 / 0.001 |
| B6 alanine dipeptide, $\xi=(\phi,\psi)$ (kJ/mol) | ABF-SMC-FR | 32 | 0.962 [0.95, 0.97] | 1.001 [0.990, 1.009] | 16/32 | 1 | unresolved | 0.544 [0.54, 0.547] | 1.010 [1.004, 1.016] | 0.364 | 0.912 / 0.002 |

* $\bar I_F$: time-averaged free-energy error over the primary window (Table 1); $e_F(T)$: final error.  Medians and IQRs over the 32 paired production seeds (analyze.py; identical to collect.py's arm quartiles).
* Ratio, 95 % CI (paired bootstrap of the median G, 10 000 resamples), wins (seeds with G < 0), Holm-adjusted two-sided Wilcoxon p (family of 24) and verdict: copied from results/paper_campaign/analysis/prod/table1.json (PREREGISTRATION §5), ratio = 1 + median G.  ABF-w10 vs ABF: secondary, descriptive (no test).
* $\bar I_F^u$: the alanine uniform-weight $\bar I_F$ (co-reported; secondary, descriptive).
* R: median realised turnover (replacements / N, final save); ESS min / max family: medians of the minimum windowed ancestor ESS/N and maximum windowed family share (safety thresholds 0.15 / 0.10).
* Production safety (PREREGISTRATION §7, reported next to the result): B1 ABF-Diffusion: 8/32 seeds with min windowed ESS/N < 0.15, 0 with max family share > 0.10 (median ESS 0.163); B1 ABF-FR: 1/32 seeds with min windowed ESS/N < 0.15, 0 with max family share > 0.10 (median ESS 0.266); B1 ABF-SMC-FR: 32/32 seeds with min windowed ESS/N < 0.15, 3 with max family share > 0.10 (median ESS 0.052); B3 ABF-SMC-FR: 15/32 seeds with min windowed ESS/N < 0.15, 0 with max family share > 0.10 (median ESS 0.151).
