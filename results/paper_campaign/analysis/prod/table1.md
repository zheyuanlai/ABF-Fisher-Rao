# Experiment I (production): Table 1, PREREGISTRATION §5

| benchmark | method | vs | n | median G | 95 % CI | wins | p (Holm) | verdict |
|---|---|---|---|---|---|---|---|---|
| gateway | fr | abf | 32 | -0.322 | [-0.378, -0.278] | 32/32 | 1.12e-08 | better |
| gateway | linear | abf | 32 | -0.350 | [-0.390, -0.312] | 32/32 | 1.12e-08 | better |
| gateway | laplacian | abf | 32 | -0.366 | [-0.386, -0.310] | 31/32 | 1.68e-08 | better |
| gateway | smc | abf | 32 | -0.458 | [-0.485, -0.441] | 32/32 | 1.12e-08 | better |
| b2 | fr | abf | 32 | +0.032 | [+0.024, +0.050] | 4/32 | 2.2e-07 | worse |
| b2 | linear | abf | 32 | +0.054 | [+0.037, +0.074] | 3/32 | 3.26e-07 | worse |
| b2 | laplacian | abf | 32 | +0.012 | [+0.002, +0.020] | 9/32 | 0.00118 | worse |
| b2 | smc | abf | 32 | +0.072 | [+0.057, +0.096] | 0/32 | 1.12e-08 | worse |
| lta | fr | abf | 32 | -0.789 | [-0.803, -0.762] | 32/32 | 1.12e-08 | better |
| lta | linear | abf | 32 | -0.780 | [-0.807, -0.764] | 32/32 | 1.12e-08 | better |
| lta | laplacian | abf | 32 | -0.714 | [-0.735, -0.685] | 32/32 | 1.12e-08 | better |
| lta | smc | abf | 32 | -0.737 | [-0.753, -0.719] | 32/32 | 1.12e-08 | better |
| alanine_phi | fr | abf | 32 | -0.140 | [-0.149, -0.121] | 32/32 | 1.12e-08 | better |
| alanine_phi | linear | abf | 32 | -0.139 | [-0.146, -0.132] | 32/32 | 1.12e-08 | better |
| alanine_phi | laplacian | abf | 32 | -0.145 | [-0.163, -0.126] | 32/32 | 1.12e-08 | better |
| alanine_phi | smc | abf | 32 | -0.147 | [-0.156, -0.126] | 32/32 | 1.12e-08 | better |
| alanine_psi | fr | abf | 32 | -0.000 | [-0.001, +0.002] | 17/32 | 1 | unresolved |
| alanine_psi | linear | abf | 32 | +0.001 | [-0.000, +0.002] | 13/32 | 0.455 | unresolved |
| alanine_psi | laplacian | abf | 32 | +0.000 | [-0.001, +0.001] | 14/32 | 1 | unresolved |
| alanine_psi | smc | abf | 32 | +0.000 | [-0.001, +0.002] | 16/32 | 1 | unresolved |
| alanine_2d | fr | abf | 32 | -0.001 | [-0.003, +0.006] | 18/32 | 1 | unresolved |
| alanine_2d | linear | abf | 32 | -0.022 | [-0.025, -0.011] | 29/32 | 1.35e-05 | better |
| alanine_2d | laplacian | abf | 32 | +0.003 | [-0.004, +0.006] | 14/32 | 1 | unresolved |
| alanine_2d | smc | abf | 32 | +0.001 | [-0.010, +0.009] | 16/32 | 1 | unresolved |
| gateway | fr | laplacian | 32 | +0.029 | [-0.036, +0.057] | 13/32 | 1 | unresolved |
| gateway | fr | linear | 32 | +0.092 | [-0.027, +0.117] | 12/32 | 1 | unresolved |
| gateway | smc | fr | 32 | -0.186 | [-0.275, -0.131] | 26/32 | 2.54e-05 | better |
| b2 | fr | laplacian | 32 | +0.022 | [+0.015, +0.031] | 5/32 | 0.00118 | worse |
| b2 | fr | linear | 32 | -0.017 | [-0.023, -0.012] | 24/32 | 0.00257 | better |
| b2 | smc | fr | 32 | +0.036 | [+0.027, +0.049] | 3/32 | 1.42e-06 | worse |
| lta | fr | laplacian | 32 | -0.255 | [-0.380, -0.196] | 27/32 | 7.34e-05 | better |
| lta | fr | linear | 32 | -0.046 | [-0.089, +0.034] | 18/32 | 1 | unresolved |
| lta | smc | fr | 32 | +0.189 | [+0.092, +0.292] | 6/32 | 6.89e-05 | worse |
| alanine_phi | fr | laplacian | 32 | +0.014 | [+0.001, +0.021] | 11/32 | 0.573 | unresolved |
| alanine_phi | fr | linear | 32 | -0.000 | [-0.005, +0.011] | 16/32 | 1 | unresolved |
| alanine_phi | smc | fr | 32 | -0.011 | [-0.014, +0.008] | 19/32 | 1 | unresolved |
| alanine_psi | fr | laplacian | 32 | +0.001 | [-0.001, +0.002] | 14/32 | 1 | unresolved |
| alanine_psi | fr | linear | 32 | -0.001 | [-0.002, +0.000] | 21/32 | 1 | unresolved |
| alanine_psi | smc | fr | 32 | -0.000 | [-0.001, +0.000] | 19/32 | 1 | unresolved |
| alanine_2d | fr | laplacian | 32 | -0.003 | [-0.008, +0.001] | 19/32 | 1 | unresolved |
| alanine_2d | fr | linear | 32 | +0.023 | [+0.012, +0.029] | 7/32 | 5.62e-05 | worse |
| alanine_2d | smc | fr | 32 | +0.004 | [-0.009, +0.008] | 14/32 | 1 | unresolved |

| benchmark | SMC-FR vs FR: I_F median D [CI] | equivalent (±10 %) | e_F(T) median D [CI] | equivalent (±25 %) |
|---|---|---|---|---|
| gateway | -0.186 [-0.275, -0.131] | False | +0.017 [-0.112, +0.383] | False |
| b2 | +0.036 [+0.027, +0.049] | True | +0.395 [+0.318, +0.506] | False |
| lta | +0.189 [+0.092, +0.292] | False | +0.359 [+0.001, +0.835] | False |
| alanine_phi | -0.011 [-0.014, +0.008] | True | -0.033 [-0.048, +0.002] | True |
| alanine_psi | -0.000 [-0.001, +0.000] | True | +0.001 [-0.002, +0.003] | True |
| alanine_2d | +0.004 [-0.009, +0.008] | True | +0.001 [-0.008, +0.005] | True |

## Secondary comparisons (descriptive: outside both Holm families)

| block | method | vs | metric | n | median G | 95 % CI | wins |
|---|---|---|---|---|---|---|---|
| alanine_phi_vs_w10 | fr | abf_w10 | I_F | 32 | -0.107 | [-0.120, -0.098] | 32/32 |
| alanine_phi_vs_w10 | linear | abf_w10 | I_F | 32 | -0.106 | [-0.116, -0.100] | 31/32 |
| alanine_phi_vs_w10 | laplacian | abf_w10 | I_F | 32 | -0.119 | [-0.126, -0.105] | 31/32 |
| alanine_phi_vs_w10 | smc | abf_w10 | I_F | 32 | -0.111 | [-0.127, -0.092] | 32/32 |
| alanine_phi_vs_w10 | abf_w10 | abf | I_F | 32 | -0.039 | [-0.049, -0.017] | 27/32 |
| alanine_phi_uniform_weight | fr | abf | I_F_u | 32 | +0.076 | [+0.068, +0.098] | 0/32 |
| alanine_phi_uniform_weight | linear | abf | I_F_u | 32 | +0.091 | [+0.066, +0.102] | 0/32 |
| alanine_phi_uniform_weight | laplacian | abf | I_F_u | 32 | +0.093 | [+0.083, +0.111] | 0/32 |
| alanine_phi_uniform_weight | smc | abf | I_F_u | 32 | +0.099 | [+0.088, +0.102] | 0/32 |
| alanine_psi_vs_w10 | fr | abf_w10 | I_F | 32 | +0.001 | [-0.000, +0.003] | 11/32 |
| alanine_psi_vs_w10 | linear | abf_w10 | I_F | 32 | +0.002 | [+0.000, +0.004] | 10/32 |
| alanine_psi_vs_w10 | laplacian | abf_w10 | I_F | 32 | +0.001 | [-0.000, +0.004] | 12/32 |
| alanine_psi_vs_w10 | smc | abf_w10 | I_F | 32 | +0.001 | [-0.000, +0.003] | 11/32 |
| alanine_psi_vs_w10 | abf_w10 | abf | I_F | 32 | -0.002 | [-0.003, +0.001] | 20/32 |
| alanine_psi_uniform_weight | fr | abf | I_F_u | 32 | +0.000 | [-0.002, +0.002] | 16/32 |
| alanine_psi_uniform_weight | linear | abf | I_F_u | 32 | +0.001 | [-0.000, +0.003] | 11/32 |
| alanine_psi_uniform_weight | laplacian | abf | I_F_u | 32 | +0.002 | [-0.000, +0.002] | 13/32 |
| alanine_psi_uniform_weight | smc | abf | I_F_u | 32 | +0.000 | [-0.002, +0.002] | 16/32 |
| alanine_2d_vs_w10 | fr | abf_w10 | I_F | 32 | -0.069 | [-0.081, -0.059] | 32/32 |
| alanine_2d_vs_w10 | linear | abf_w10 | I_F | 32 | -0.087 | [-0.095, -0.078] | 32/32 |
| alanine_2d_vs_w10 | laplacian | abf_w10 | I_F | 32 | -0.070 | [-0.078, -0.062] | 32/32 |
| alanine_2d_vs_w10 | smc | abf_w10 | I_F | 32 | -0.069 | [-0.079, -0.060] | 32/32 |
| alanine_2d_vs_w10 | abf_w10 | abf | I_F | 32 | +0.073 | [+0.066, +0.086] | 0/32 |
| alanine_2d_uniform_weight | fr | abf | I_F_u | 32 | -0.001 | [-0.008, +0.014] | 18/32 |
| alanine_2d_uniform_weight | linear | abf | I_F_u | 32 | +0.007 | [+0.001, +0.019] | 9/32 |
| alanine_2d_uniform_weight | laplacian | abf | I_F_u | 32 | +0.005 | [-0.000, +0.014] | 11/32 |
| alanine_2d_uniform_weight | smc | abf | I_F_u | 32 | +0.010 | [+0.004, +0.016] | 9/32 |
| lta_r2 | fr_r2 | abf | I_F | 32 | -0.809 | [-0.827, -0.788] | 32/32 |
| lta_r2 | linear_r2 | abf | I_F | 32 | -0.803 | [-0.825, -0.786] | 32/32 |
| lta_r2 | laplacian_r2 | abf | I_F | 32 | -0.711 | [-0.730, -0.678] | 32/32 |
| lta_r2 | smc_r2 | abf | I_F | 32 | -0.793 | [-0.799, -0.781] | 32/32 |
| lta_r2 | fr_r2 | fr | I_F | 32 | -0.100 | [-0.194, +0.025] | 21/32 |
| lta_r2 | linear_r2 | linear | I_F | 32 | -0.118 | [-0.200, -0.003] | 22/32 |
| lta_r2 | laplacian_r2 | laplacian | I_F | 32 | +0.017 | [-0.007, +0.031] | 13/32 |
| lta_r2 | smc_r2 | smc | I_F | 32 | -0.225 | [-0.280, -0.177] | 30/32 |
| b2_leftwell | fr | abf | I_F | 16 | +0.063 | [+0.052, +0.069] | 0/16 |
| b2_leftwell | linear | abf | I_F | 16 | +0.010 | [+0.005, +0.025] | 2/16 |
| b2_leftwell | laplacian | abf | I_F | 16 | +0.023 | [+0.017, +0.032] | 1/16 |
| b2_leftwell | smc | abf | I_F | 16 | +0.169 | [+0.153, +0.177] | 0/16 |
