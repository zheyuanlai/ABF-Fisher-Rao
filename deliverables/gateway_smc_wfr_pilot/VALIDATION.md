# Gateway three-arm pilot (standalone C++): validation record

Added 2026-12-04. The files `gateway.cpp`, `plot.py`, `README.txt`, `fine/` and `coarse/` are the contents of
`gateway-SMC.zip` unchanged (`SHA256SUMS.txt`). The pilot compares pure ABF, ABF + birth-death Fisher-Rao and
ABF + SMC-WFR on the entropic gateway with 512 replicas. It is a standalone program, not a run of the repo engine.
Its validation has three parts.

## 1. The shipped data are what the shipped code produces

`gateway.cpp` was recompiled (g++ 13.3, `-O3 -march=native -fopenmp -std=c++17`) and rerun with the two command
lines of `README.txt`. All 12 shipped CSV files are reproduced byte for byte. `reproduction/` holds the per-seed
summaries and the two figures that `plot.py` makes from the rerun.

## 2. What the pilot itself shows

Paired per seed, median % change (range over seeds, wins):

| contrast | dt 2.5e-5, 4 seeds: integrated e_F | final e_F | dt 1e-4, 8 seeds: integrated e_F | final e_F |
|---|---|---|---|---|
| birth-death vs ABF | -32.8 % (-38.1 .. -26.2, 4/4) | -80.7 % (4/4) | -29.4 % (-39.6 .. -18.6, 8/8) | -55.3 % (8/8) |
| SMC-WFR vs ABF | -31.5 % (-37.6 .. -27.8, 4/4) | -70.5 % (4/4) | -26.3 % (-32.6 .. -12.2, 8/8) | -51.9 % (8/8) |
| SMC-WFR vs birth-death | +2.9 % (-15.5 .. +15.8, 2/4) | +50.5 % (1/4) | +6.7 % (-8.3 .. +19.8, 2/8) | +28.6 % (2/8) |

Both selection schemes cut the integrated free-energy error by about 30 % against ABF on every seed. The pilot
does not separate the two schemes: SMC-WFR is ahead on 2 of 4 and 2 of 8 seeds. The two studies reuse seeds
9100-9103 and must not be pooled; with 4 and 8 seeds no interval is quoted.

## 3. Independent replication in the repo engine

The three arms were re-implemented in `src/gateway_smc_numba.py` (tests `tests/test_gateway_smc_numba.py`; with
only ABF and birth-death arms the engine is bitwise the accepted `src/gateway_numba.py`) and run under a design
frozen beforehand (`configs/gateway_smc_wfr/prereg.json`). Block G2 is the pilot's setting (K = 512,
dt = 2.5e-5, T = 40) on 32 fresh seeds 9700-9731, scored against the analytic reference:

| contrast (G2, 32 seeds) | time-averaged e_F | final e_F |
|---|---|---|
| birth-death vs ABF | -31.9 % [-36.9, -27.9] (31/32) | -58.0 % [-68.3, -49.2] (32/32) |
| SMC-WFR vs ABF | -31.0 % [-33.4, -28.0] (32/32) | -54.6 % [-61.4, -38.2] (32/32) |
| SMC-WFR vs birth-death | +1.5 % [-5.0, +14.6] (16/32) | -2.3 % [-17.6, +78.3] (17/32) |

Frozen rule R3: the pilot **REPLICATES**. Turnover and genealogy also agree with the pilot (median replaced
walkers 2446 vs 2470 for birth-death and 2958 vs 3005 for SMC-WFR; run-long ancestor ESS/K 0.04 in both).
The random streams differ (C++ `mt19937_64` vs numba / numpy), so the agreement is statistical, not bitwise.

The full report, including the K = 2048 block and the resampler / FR-bin / deposit-order sensitivity, is
`docs/GATEWAY_SMC_WFR.md`.

## Differences between the pilot and the repo engine

- Metric: the pilot integrates e_F by the trapezoid rule over saves every 0.1 t.u.; the repo scorer averages
  e_F over 200 equally spaced saves (time-averaged e_F = integral / 40). Both use the window [-1.5, 1.5].
- Reference: both use the closed-form free energy of the gateway.
- The pilot's SMC arm has no turnover cap; the repo SMC arm has none either. The birth-death arm keeps the
  accepted cap of 0.08 K events per opportunity in both.
