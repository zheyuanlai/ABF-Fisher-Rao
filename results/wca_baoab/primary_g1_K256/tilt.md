# primary_g1_K256: stationary tilt (second half of the run, 32 seeds pooled; K 256, dt 0.01, gamma 1)

| arm | D vs exact (kT) [up] | noise | replaced / walker / t.u. | outside z<-0.2 | outside z>1.2 | deaths outside lo / hi | births outside lo / hi |
|---|---|---|---|---|---|---|---|
| abf | 0.0028 [0.0078] | 0.0037 | 0.0000 | - | - | - | - |
| bd | 0.0861 [0.0906] | 0.0040 | 0.0130 | - | - | - | - |
| smc | 0.0951 [0.1001] | 0.0043 | 0.0191 | - | - | - | - |

| pair | tilt D (kT) [up] | noise | mean-force difference, z in [-0.1, 0.2] | z in [0.3, 1.1] | F(1.1) - F(0) difference |
|---|---|---|---|---|---|
| bd_vs_abf | 0.0903 [0.0956] | 0.0048 | -0.022 +- 0.020 | +0.324 +- 0.011 | +0.280 |
| smc_vs_abf | 0.0992 [0.1065] | 0.0058 | -0.018 +- 0.023 | +0.377 +- 0.014 | +0.326 |

marginal relative to uniform and net birth rate (clones - deaths per walker per t.u.), 0.1-wide bins from z = -0.2:

| arm | -0.15 | -0.05 | +0.05 | +0.15 | +0.25 | +0.35 | +0.45 | +0.55 | +0.65 | +0.75 | +0.85 | +0.95 | +1.05 | +1.15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| abf marginal | 1.38 | 0.80 | 0.73 | 0.81 | 0.77 | 0.87 | 0.81 | 0.82 | 0.91 | 0.85 | 0.94 | 0.87 | 0.96 | 2.48 |
| bd marginal | 1.40 | 0.83 | 0.77 | 0.85 | 0.80 | 0.91 | 0.85 | 0.85 | 0.93 | 0.86 | 0.93 | 0.85 | 0.91 | 2.26 |
| smc marginal | 1.39 | 0.84 | 0.78 | 0.86 | 0.82 | 0.92 | 0.86 | 0.87 | 0.94 | 0.86 | 0.93 | 0.84 | 0.90 | 2.19 |
