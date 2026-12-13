# Table 3b. Experiment I: direct contrasts and SMC-FR vs FR equivalence

| benchmark | contrast | median G [95 % CI] | wins | p (Holm) | verdict | SMC-FR vs FR: $\bar I_F$ median D [CI], ±10 % | $e_F(T)$ median D [CI], ±25 % |
|---|---|---|---|---|---|---|---|
| B1 entropic gateway | ABF-FR vs ABF-Diffusion | +0.029 [-0.036, +0.057] | 13/32 | 1 | unresolved |  |  |
| B1 entropic gateway | ABF-FR vs ABF-Linear | +0.092 [-0.027, +0.117] | 12/32 | 1 | unresolved |  |  |
| B1 entropic gateway | ABF-SMC-FR vs ABF-FR | -0.186 [-0.275, -0.131] | 26/32 | 2.5e-05 | better | -0.186 [-0.275, -0.131]: not shown | +0.017 [-0.112, +0.383]: not shown |
| B2 three-well bi-channel | ABF-FR vs ABF-Diffusion | +0.022 [+0.015, +0.031] | 5/32 | 0.0012 | worse |  |  |
| B2 three-well bi-channel | ABF-FR vs ABF-Linear | -0.017 [-0.023, -0.012] | 24/32 | 0.0026 | better |  |  |
| B2 three-well bi-channel | ABF-SMC-FR vs ABF-FR | +0.036 [+0.027, +0.049] | 3/32 | 1.4e-06 | worse | +0.036 [+0.027, +0.049]: equivalent | +0.395 [+0.318, +0.506]: not shown |
| B3 ethane / LTA 150 K | ABF-FR vs ABF-Diffusion | -0.255 [-0.380, -0.196] | 27/32 | 7.3e-05 | better |  |  |
| B3 ethane / LTA 150 K | ABF-FR vs ABF-Linear | -0.046 [-0.089, +0.034] | 18/32 | 1 | unresolved |  |  |
| B3 ethane / LTA 150 K | ABF-SMC-FR vs ABF-FR | +0.189 [+0.092, +0.292] | 6/32 | 6.9e-05 | worse | +0.189 [+0.092, +0.292]: not shown | +0.359 [+0.001, +0.835]: not shown |
| B4 alanine dipeptide, $\xi=\phi$ | ABF-FR vs ABF-Diffusion | +0.014 [+0.001, +0.021] | 11/32 | 0.57 | unresolved |  |  |
| B4 alanine dipeptide, $\xi=\phi$ | ABF-FR vs ABF-Linear | -0.000 [-0.005, +0.011] | 16/32 | 1 | unresolved |  |  |
| B4 alanine dipeptide, $\xi=\phi$ | ABF-SMC-FR vs ABF-FR | -0.011 [-0.014, +0.008] | 19/32 | 1 | unresolved | -0.011 [-0.014, +0.008]: equivalent | -0.033 [-0.048, +0.002]: equivalent |
| B5 alanine dipeptide, $\xi=\psi$ | ABF-FR vs ABF-Diffusion | +0.001 [-0.001, +0.002] | 14/32 | 1 | unresolved |  |  |
| B5 alanine dipeptide, $\xi=\psi$ | ABF-FR vs ABF-Linear | -0.001 [-0.002, +0.000] | 21/32 | 1 | unresolved |  |  |
| B5 alanine dipeptide, $\xi=\psi$ | ABF-SMC-FR vs ABF-FR | -0.000 [-0.001, +0.000] | 19/32 | 1 | unresolved | -0.000 [-0.001, +0.000]: equivalent | +0.001 [-0.002, +0.003]: equivalent |
| B6 alanine dipeptide, $\xi=(\phi,\psi)$ | ABF-FR vs ABF-Diffusion | -0.003 [-0.008, +0.001] | 19/32 | 1 | unresolved |  |  |
| B6 alanine dipeptide, $\xi=(\phi,\psi)$ | ABF-FR vs ABF-Linear | +0.023 [+0.012, +0.029] | 7/32 | 5.6e-05 | worse |  |  |
| B6 alanine dipeptide, $\xi=(\phi,\psi)$ | ABF-SMC-FR vs ABF-FR | +0.004 [-0.009, +0.008] | 14/32 | 1 | unresolved | +0.004 [-0.009, +0.008]: equivalent | +0.001 [-0.008, +0.005]: equivalent |

* Family 2 (18 contrasts, Holm): G is computed against the second method of the pair; equivalence only for SMC-FR vs FR with the predeclared margins (95 % CI of median D inside the margin).  All numbers from results/paper_campaign/analysis/prod/table1.json.
