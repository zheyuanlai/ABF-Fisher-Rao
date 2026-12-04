# primary_g1_K1024: stationary tilt (second half of the run, 32 seeds pooled; K 1024, dt 0.01, gamma 1)

| arm | D vs exact (kT) [up] | noise | replaced / walker / t.u. | outside z<-0.2 | outside z>1.2 | deaths outside lo / hi | births outside lo / hi |
|---|---|---|---|---|---|---|---|
| abf | 0.0043 [0.0080] | 0.0026 | 0.0000 | - | - | - | - |
| bd | 0.0843 [0.0864] | 0.0021 | 0.0125 | - | - | - | - |
| smc | 0.0944 [0.0967] | 0.0020 | 0.0173 | - | - | - | - |

| pair | tilt D (kT) [up] | noise | mean-force difference, z in [-0.1, 0.2] | z in [0.3, 1.1] | F(1.1) - F(0) difference |
|---|---|---|---|---|---|
| bd_vs_abf | 0.0891 [0.0938] | 0.0036 | +0.011 +- 0.009 | +0.328 +- 0.009 | +0.283 |
| smc_vs_abf | 0.0993 [0.1039] | 0.0036 | +0.005 +- 0.011 | +0.375 +- 0.009 | +0.324 |

marginal relative to uniform and net birth rate (clones - deaths per walker per t.u.), 0.1-wide bins from z = -0.2:

| arm | -0.15 | -0.05 | +0.05 | +0.15 | +0.25 | +0.35 | +0.45 | +0.55 | +0.65 | +0.75 | +0.85 | +0.95 | +1.05 | +1.15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| abf marginal | 1.38 | 0.80 | 0.73 | 0.81 | 0.77 | 0.87 | 0.81 | 0.82 | 0.92 | 0.85 | 0.94 | 0.87 | 0.95 | 2.48 |
| bd marginal | 1.39 | 0.83 | 0.77 | 0.85 | 0.81 | 0.91 | 0.85 | 0.86 | 0.94 | 0.86 | 0.93 | 0.84 | 0.90 | 2.25 |
| smc marginal | 1.40 | 0.84 | 0.78 | 0.86 | 0.82 | 0.92 | 0.85 | 0.86 | 0.95 | 0.86 | 0.94 | 0.84 | 0.90 | 2.17 |
