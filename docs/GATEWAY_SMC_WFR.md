# Entropic gateway: ABF vs ABF + birth-death Fisher-Rao vs ABF + SMC-WFR

*2026-12-04. Design frozen in `configs/gateway_smc_wfr/prereg.json` before any campaign run. Engine
`src/gateway_smc_numba.py`, tests `tests/test_gateway_smc_numba.py` (7 pass), runner
`scripts/run_gateway_smc_wfr.py`, analyzer `scripts/analyze_gateway_smc_wfr.py`, outputs under
`results/gateway_smc_wfr/` (`scoreboard.md`, `summary.json`, `figures/`). The user-supplied standalone C++
pilot and its validation record are in `deliverables/gateway_smc_wfr_pilot/`. CPU only, 64 seed-runs.*

## 1. Result

* **SMC-WFR accelerates histogram ABF on the gateway.** At K = 2048 the time-averaged free-energy error falls by
  32.0 % [-34.1, -29.7] (32 of 32 seeds) and the final error by 66.0 % [-69.7, -60.1] (32 of 32).
* **It is equivalent to the accepted birth-death scheme on the time-averaged error**: SMC-WFR vs birth-death
  +0.7 % [-3.6, +3.8] at K = 2048 (frozen margin ±10 %). The final error is unresolved between the two
  (-16.7 % [-28.0, +13.2]).
* **The C++ pilot replicates** in the repo engine at its own setting (K = 512, 32 fresh seeds): birth-death
  -31.9 %, SMC-WFR -31.0 % against ABF, the two schemes not separated (+1.5 % [-5.0, +14.6]).
* **The resampler matters more than the weights.** With multinomial resampling the same weights make ABF worse
  (+28.7 % [+19.8, +49.3]) because the genealogy collapses to one ancestor.

## 2. Algorithm as implemented

One step of every arm: Euler-Maruyama move under the ABF bias, then deposit of the local mean force of the
propagated walkers into the 180-bin histogram (M_j, C_j), bias Γ_j = M_j / (C_j + 1). At a Fisher-Rao
opportunity (every 0.004 t.u. = 160 steps) the SMC-WFR arm then does

1. b_k = FR bin of ξ(q_k) (45 equal bins on [-1.8, 1.8]), H_j = number of walkers in bin j;
2. α = exp(-g(t) · 0.004), g(t) = 1.5 (1 - exp(-t/4));
3. w_k ∝ H_{b_k}^(α-1). This is the exact solution over the interval of the Fisher-Rao flow towards the uniform
   marginal on the histogram: the new expected bin masses are H_j^α / Σ_i H_i^α;
4. grouped systematic resampling: walkers are ordered by FR bin with a random order inside each bin, one
   uniform number places K equally spaced points on the cumulative weights. Each walker gets ⌊K w_k⌋ or ⌈K w_k⌉
   copies, each bin's population stays within one walker of its expectation, and a walker with at least one
   copy keeps its slot (extra copies overwrite the dead slots).

There is no KDE, no score clip and no event cap. The birth-death arm is the accepted law
(`gateway_numba.fr_resample`: reflected KDE of bandwidth 0.1, score log p - log u - KL clipped at 3, at most
0.08 K events per opportunity) at the same g(t) and the same opportunities. The two schemes are therefore
compared at **matched Fisher-Rao strength, not matched turnover**.

Engine checks: with only ABF and birth-death arms the engine is bitwise the accepted `gateway_numba` engine
(T1); adding SMC arms does not change the other arms (T2); the systematic law is unbiased with offspring in
{⌊K w⌋, ⌈K w⌉} (T3); the weights are H^(α-1) and a large strength equalises the occupied bins (T4); repeated
selection without dynamics follows m_j(t) ∝ m_j(0)^exp(-gt) (T7).

## 3. Design

Cell: the frozen gateway anchor (β 16, H 0.5, ω 1 → 32, s 0.1) at dt = 2.5e-5, the finest step of the
2026-10-09 refinement. T = 40, all walkers start in the left basin. Reference: the analytic free energy, scored
on [-1.5, 1.5] by the replica-ladder scorer. All arms of a seed share initial conditions and Langevin noise
slot by slot. Statistics: per-seed paired % change, median, 95 % bootstrap CI of the median, wins.

| block | K | seeds | arms |
|---|---|---|---|
| G1 | 2048 | 9600-9631 (32) | abf, bd, smc45 (primary), smc45_post, smc18, smc90, smc180, smc45_mn |
| G2 | 512 | 9700-9731 (32) | abf, bd, smc45, smc45_post |

`smc45_post` selects before the deposit (the accepted engine's order), `smc18/90/180` vary the FR bins,
`smc45_mn` uses multinomial resampling. No sham / matched-turnover arm is run.

## 4. Results

![G1](../results/gateway_smc_wfr/figures/fig_gateway_smc_wfr_G1.png)

**G1, K = 2048** (medians over 32 seeds)

| arm | time-avg e_F | final e_F | mean e_ξ | replaced walkers | run-long ESS/K | min windowed ESS/K |
|---|---|---|---|---|---|---|
| ABF | 0.02230 | 0.00554 | 0.1356 | 0 | 1 | 1 |
| ABF + birth-death | 0.01542 | 0.00206 | 0.0644 | 5351 | 0.032 | 0.347 |
| ABF + SMC-WFR (45 bins) | 0.01511 | 0.00192 | 0.0635 | 6596 | 0.030 | 0.370 |
| SMC-WFR, select before deposit | 0.01533 | 0.00208 | 0.0635 | 6541 | 0.027 | 0.345 |
| SMC-WFR, 18 FR bins | 0.01494 | 0.00198 | 0.0636 | 4088 | 0.031 | 0.346 |
| SMC-WFR, 90 FR bins | 0.01561 | 0.00238 | 0.0637 | 9106 | 0.029 | 0.381 |
| SMC-WFR, 180 FR bins | 0.01591 | 0.00232 | 0.0643 | 12438 | 0.033 | 0.412 |
| SMC-WFR, multinomial | 0.02940 | 0.00362 | 0.1886 | (every slot) | 0.000 | 0.002 |

| contrast (G1) | time-avg e_F | final e_F |
|---|---|---|
| birth-death vs ABF | -31.5 % [-35.6, -28.4] (31/32) | -60.9 % [-64.6, -54.3] (32/32) |
| SMC-WFR vs ABF | -32.0 % [-34.1, -29.7] (32/32) | -66.0 % [-69.7, -60.1] (32/32) |
| SMC-WFR vs birth-death | +0.7 % [-3.6, +3.8] (15/32) | -16.7 % [-28.0, +13.2] (21/32) |
| select-before-deposit vs SMC-WFR | +0.9 % [-3.0, +5.3] (14/32) | +16.6 % [-8.4, +34.8] (14/32) |
| 18 bins vs 45 bins | -1.1 % [-3.6, +2.6] (18/32) | +6.8 % [-4.1, +12.2] (14/32) |
| 90 bins vs 45 bins | +1.9 % [-2.8, +5.8] (14/32) | +12.2 % [+2.4, +32.1] (11/32) |
| 180 bins vs 45 bins | +4.7 % [+2.0, +8.5] (7/32) | +18.3 % [+2.5, +29.6] (8/32) |
| multinomial vs ABF | +28.7 % [+19.8, +49.3] (5/32) | -33.7 % [-38.9, -21.2] (26/32) |

**G2, K = 512** (the pilot's population)

| contrast (G2) | time-avg e_F | final e_F |
|---|---|---|
| birth-death vs ABF | -31.9 % [-36.9, -27.9] (31/32) | -58.0 % [-68.3, -49.2] (32/32) |
| SMC-WFR vs ABF | -31.0 % [-33.4, -28.0] (32/32) | -54.6 % [-61.4, -38.2] (32/32) |
| SMC-WFR vs birth-death | +1.5 % [-5.0, +14.6] (16/32) | -2.3 % [-17.6, +78.3] (17/32) |

Frozen verdicts:

| rule | G1 | G2 |
|---|---|---|
| R1, SMC-WFR vs ABF on the time-averaged error | **ACCELERATES** | ACCELERATES |
| R2, SMC-WFR vs birth-death, time-averaged error (±10 %) | **EQUIVALENT** | UNRESOLVED |
| R2, SMC-WFR vs birth-death, final error (±25 %) | UNRESOLVED | UNRESOLVED |
| R3, pilot replication (G2, ±15 %) | | **REPLICATES** |

Predictions written before the runs: P1 (birth-death about -30 %) held, -31.5 %. P2 (the two schemes within
±10 %) held at K = 2048. P3 (deposit order within ±3 %) is met by the point estimate (+0.9 %) but not by the
interval ([-3.0, +5.3]); no effect of the deposit order is detected. P4 (18 to 90 FR bins within 10 % of 45
bins, 180 bins noisier but still better than ABF) held. P5 (multinomial resampling harmful) held.

## 5. Reading

* Both schemes fill the right basin at the same speed: the marginal error e_ξ reaches the sampling floor at
  t ≈ 6 in both, against t > 40 for ABF (panel c). The gain in e_F follows from that, as in every earlier
  gateway study.
* SMC-WFR replaces 23 % more walkers than birth-death at K = 2048 (6596 vs 5351) and 21 % more at K = 512, for
  the same error and the same genealogy (run-long ancestor ESS/K 0.03, minimum windowed ESS/K 0.35 to 0.37).
  Birth-death replaces at least one walker at 43 % of the 10 000 opportunities (1.2 walkers at a time),
  SMC-WFR at 25 % (2.6 at a time). SMC-WFR needs no KDE, no clip and no cap, and one uniform number per
  opportunity.
* The FR-bin count is a weak knob between 18 and 90 bins. At 180 bins (11 walkers per bin) the occupation
  noise enters the weights and the time-averaged error is 4.7 % worse than with 45 bins.
* Multinomial resampling redraws every slot at every opportunity. After 10 000 opportunities all walkers
  descend from one initial walker, the marginal is noisier than under plain ABF (e_ξ +38 %) and the
  time-averaged error is 29 % worse than ABF. Low-variance (systematic, bin-grouped) resampling is part of the
  method, not an implementation detail.

## 6. Limits

* One system, one cell, one FR schedule (the accepted one). The gateway is the constructed
  establishment-limited regime where uniform Fisher-Rao was already known to help; this study adds the SMC
  selection scheme, it does not widen that regime.
* Equal K and equal T. The equal-force-evaluation question (few long replicas vs many short ones,
  `docs/GATEWAY_REPLICA_LADDER.md`) is not re-opened here.
* The final-error contrast between the two schemes is unresolved at both populations, and the time-averaged
  contrast is unresolved at K = 512 (upper limit +14.6 %).

## 7. Reproduce

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_gateway_smc_numba.py -q
python scripts/run_gateway_smc_wfr.py --block G1 --workers 32
python scripts/run_gateway_smc_wfr.py --block G2 --workers 32
python scripts/analyze_gateway_smc_wfr.py
```

Raw per-seed files (`results/gateway_smc_wfr/<block>/raw/s<seed>.npz`) are not tracked by git.
