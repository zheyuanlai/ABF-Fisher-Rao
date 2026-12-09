# Wall-clock study on one A40: alanine dipeptide, ξ = φ, from N × T to 1 × NT (results)

*2026-12-05 to 2026-12-08, NUS HPC Vanda, free queue (`auto_free` -> `gpu`): two PBS jobs at a time, each holding
one NVIDIA A40.*
* Design: `ALANINE_PREREGISTRATION.md`, frozen before any benchmark
  (`results/vanda_a40_alanine/freeze/design.json`), with Amendment 1 (`freeze/amendment_1.json`).
* Generated tables, the source of every number below:
  * `results/vanda_a40_alanine/analysis/bench_tables.md`;
  * `results/vanda_a40_alanine/analysis/prod_tables.md`;
  * `results/vanda_a40_alanine/analysis/threshold_sweep.json`.
* Figures: `figures/vanda_a40_alanine/`.
* Code: `scripts/vanda_a40_alanine/` (`tasks/pipeline.sh` runs everything; `analyze.py` and `plot.py` regenerate
  the tables and figures from the records).

Everything here is **exploratory**: 8 seeds per arm, the best rung of a method is chosen and estimated on the same
seeds, and there is no confirmation stage.

## 1. Answer

At a fixed budget of 204.8 walker-ns (N × T_N) and a 900 s cap per run on one A40:

* **The allocation hardly matters between N = 64 and N = 1024, and both extremes lose.** In that range a step
  costs 2.6-3.5 ms whatever N is, and ABF reaches mid accuracy (e_F ≤ 0.5 kJ/mol) in 157-193 s.
  * Many short walkers: N = 4096 reaches mid accuracy only with selection, and N = 8192 (25 ps per walker) never
    does.
  * Few long walkers: N = 1 and N = 4 take 640-830 s for ABF, and 2 of 8 seeds do not get there within the cap.
* **Both selection schemes reach mid and strict accuracy in about 60 % of ABF's wall time**, comparing each
  method at its own best N (timed clock). At the loose threshold the three methods are equal.
* **Birth-death and SMC-WFR are indistinguishable** for N ≥ 128. They differ only at small N, where birth-death
  cannot act (N = 4, 16) and SMC-WFR is noisy.
* **Selection costs nothing per step** (within 1 % of ABF at every N), so the gain is statistical.

Median wall seconds to persistent accuracy, timed clock, 8 seeds (`prod_tables.md` has the quartiles):

| N | T_N | per-walker time reached | ABF, mid | birth-death, mid | SMC-WFR, mid | ABF, strict | birth-death, strict | SMC-WFR, strict |
|---|---|---|---|---|---|---|---|---|
| 1 | 204.8 ns | 394 ps (cap) | 638 (2/8 not reached) | - | - | not reached (4/8) | - | - |
| 4 | 51.2 ns | 368 ps (cap) | 829 (2/8) | 828 (2/8) | 261 (1/8) | not reached (6/8) | not reached (6/8) | 486 (1/8) |
| 16 | 12.8 ns | 356 ps (cap) | 158 | 159 | 256 | 285 (1/8) | 286 (1/8) | 332 (1/8) |
| 64 | 3.2 ns | 344 ps (cap) | 164 | **95** | 136 | 290 | 184 | 195 |
| 128 | 1.6 ns | 340 ps (cap) | **157** | 129 | 125 | **253** | 247 | 196 |
| 256 | 800 ps | 320 ps (cap) | 165 | 125 | 102 | 281 | 187 | 147 |
| 512 | 400 ps | 297 ps (cap) | 180 | 101 | **98** | 260 | **150** | **144** |
| 1024 | 200 ps | 200 ps | 193 | 113 | 113 | 273 | 188 | 168 |
| 2048 | 100 ps | 100 ps | 254 | 143 | 149 | 376 | 206 | 224 |
| 4096 | 50 ps | 50 ps | not reached (8/8) | 221 | 223 | not reached (8/8) | 340 | 321 |
| 8192 | 25 ps | 25 ps | not reached (8/8) | not reached (8/8) | not reached (8/8) | not reached | not reached | not reached |

Bold: the best rung of the method at that threshold. Thresholds: loose 0.8, mid 0.5, strict 0.35 kJ/mol; the
reference's own noise floor on e_F is 0.20 kJ/mol.

## 2. Throughput (Figure A, `bench_tables.md`)

Steady-state cost of one step of all N walkers, median of 3 repeats:

| N | 1 | 4 | 16 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ms / step | 2.32 | 2.47 | 2.56 | 2.64 | 2.69 | 2.83 | 3.06 | 3.53 | 4.59 | 7.22 | 13.07 |
| µs / walker-step | 2320 | 617 | 160 | 41.2 | 21.0 | 11.0 | 5.98 | 3.44 | 2.24 | 1.76 | 1.60 |
| initial ensemble (s) | 10 | 13 | 14 | 15 | 15 | 17 | 20 | 28 | 48 | 94 | 190 |

* Below N ≈ 512 the step is launch-bound: 128 walkers cost 16 % more than one. A walker-step is 1450 times cheaper
  at N = 8192 than at N = 1.
* The three methods differ by less than 1 % at every N.
* The whole budget would take 132 h at N = 1 and 327 s at N = 8192. With the 900 s cap, the rungs N ≤ 512 stop at
  300-390 ps per walker and never spend their budget; only N ≥ 1024 do.

So on this card the ladder is not a trade at constant cost. Up to N ≈ 512, more walkers are nearly free in
wall-clock, and the cap, not the budget, ends the run.

## 3. Convergence curves

* **Figure F** (`all_N_T_wallclock/alanine_all_N_T_eF_vs_wallclock_{timed,e2e,full}.png`): e_F against wall-clock,
  one panel per (N, T_N), the three methods overlaid, median and 25-75 % band.
* **`N_configurations_vs_wallclock.png`**: one curve per N in one panel per method, and the best N of each method
  side by side. `N_configurations_vs_wallclock_full.png` charges each rung for building its initial ensemble.
* **`S_configurations_vs_time_per_walker.png`, `S_configurations_vs_aggregate_time.png`**: the same curves against
  simulated time per walker and against N × t.
* **Figure C** (`C_W_vs_N.png`): W against N at the three thresholds.
* **Figure G** (`G_threshold_sweep.png`): the best-rung comparison over 25 thresholds.

What they show:

* **Same shape at every N ≥ 64.** The error first rises while the bias ramps in (to 5-7 kJ/mol near 15-40 s), then
  falls. The three methods coincide down to about 0.8 kJ/mol, which is why they tie at the loose threshold.
* **ABF then stalls on a shoulder near 0.7-0.8 kJ/mol; the selection arms do not.** The shoulder is visible at
  every N from 256 to 4096 and costs ABF 60-110 s. This is the whole of the selection gain. After it the curves
  run parallel, with ABF about 15-25 % higher at the same wall-clock.
* **Large N just shifts the curve right.** At N ≥ 2048 the step cost grows almost linearly in N, so the same
  per-walker trajectory takes longer, and the budget ends it sooner (100, 50, 25 ps).
* **Small N is noisy, not slow.** N = 16 reaches the same e_F at the cap (0.18) as N = 512, with quartiles of
  W_mid spanning 90-300 s instead of 170-197 s. N = 1 and N = 4 are still near 0.4 at the cap.

## 4. Best rung of each method (`prod_tables.md`)

Median W of the best rungs and their ratio (unpaired bootstrap, 10 000 resamples; descriptive, see the caveats):

| threshold | clock | ABF | birth-death | SMC-WFR | birth-death / ABF [95 % CI] | SMC-WFR / ABF [95 % CI] | SMC-WFR / birth-death [95 % CI] |
|---|---|---|---|---|---|---|---|
| loose | timed | N 128: 64 s | N 64: 64 s | N 64: 64 s | 1.00 [0.51, 1.23] | 1.00 [0.49, 1.47] | 0.99 [0.80, 1.46] |
| mid | timed | N 128: 157 s | N 64: 95 s | N 512: 98 s | 0.61 [0.41, 0.80] | 0.62 [0.42, 0.84] | 1.03 [0.85, 1.35] |
| mid | e2e | N 16: 163 s | N 64: 102 s | N 512: 104 s | 0.62 [0.32, 1.21] | 0.64 [0.33, 1.22] | 1.02 [0.85, 1.31] |
| mid | full | N 16: 177 s | N 64: 116 s | N 256: 123 s | 0.65 [0.35, 1.18] | 0.70 [0.37, 1.22] | 1.06 [0.90, 1.21] |
| strict | timed | N 128: 253 s | N 512: 150 s | N 512: 144 s | 0.59 [0.40, 0.81] | 0.57 [0.39, 0.79] | 0.96 [0.83, 1.23] |
| strict | e2e | N 128: 259 s | N 512: 155 s | N 512: 151 s | 0.60 [0.41, 0.81] | 0.58 [0.40, 0.80] | 0.97 [0.85, 1.22] |
| strict | full | N 128: 274 s | N 512: 176 s | N 256: 169 s | 0.64 [0.45, 0.85] | 0.62 [0.42, 0.81] | 0.96 [0.82, 1.12] |

* Clocks: *timed* from the engine's timed start; *e2e* from process launch (adds 4-9 s); *full* adds the measured
  cost of the run's initial ensemble.
* The point estimates are the same on all three clocks: selection takes 57-70 % of ABF's wall time at the mid and
  strict thresholds.
* On the e2e and full clocks the mid-threshold intervals include 1. The reason is the choice of ABF's best rung:
  ABF's median W_mid is flat from N = 16 to N = 256 (157-165 s timed), the argmin moves to N = 16 on those clocks,
  and N = 16 has a wide spread (quartiles 90-300 s).
* At equal N the gap is larger and steadier: for every N from 256 to 2048, the selection arms' W_mid is 54-76 % of
  ABF's, and the quartile ranges do not overlap.

## 5. Small N

* **Birth-death at N = 4 and N = 16 is ABF.** Its cap of ⌊0.05 N⌋ replacements per opportunity is 0 there, and it
  recorded 0 events in all 16 runs. The two arms share the initial ensemble, and their tables agree to within the
  process-to-process differences of the GPU engine.
* **SMC-WFR at N = 4 and N = 16** has no cap and does act (4 and 47 events per run). At N = 4 it reaches mid
  accuracy in 261 s against 829 s for ABF; at N = 16 it is slower than ABF (256 s against 158 s). Both have
  quartile ranges several times the difference, so neither is evidence for or against it.
* **N = 1** reaches loose accuracy in a median of 304 s and mid accuracy in 638 s, with 2 of 8 seeds not there at
  the cap. A single walker cannot be helped by selection, so only ABF is run.

## 6. Caveats

* **Exploratory.** 8 seeds per arm; the best rung is picked on the seeds it is estimated on. The bootstrap
  intervals ignore that selection.
* **The cap shapes the left half of the ladder.** For N ≤ 512, W is conditional on a 900 s run, "persistent"
  means until the cap, and these rungs spent 0.2-74 % of the budget. A longer cap could only change a W that is
  now "not reached", or one that a later excursion above the threshold would move.
* **W is read on the save grid**: 1.6 s at N = 8192 up to 11 s at N ≤ 256.
* **One card, one engine.** The launch-bound plateau below N ≈ 512 is a property of this 22-atom system on this
  engine; a larger system would move it.
* **One threshold metric and one reference.** e_F is measured against the φ marginal of the 2-D reference, whose
  own noise floor is 0.20 kJ/mol; the strict threshold is 1.7 times that.
* **Not retuned per N.** Selection interval, rate, ramp and c_min are those accepted at N = 2048.

## 7. What was run

* Benchmark: 93 windows of 2000 steps (3 repeats). Production: 248 runs (31 arms × 8 seeds), no missing record.
* **Amendment 1.** The first production pass saved at equal walker-step intervals, which is every 21 s to 47 min
  of wall-clock for N ≤ 128. The N = 1 runs never reached a save before the 1800 s guard and left no record, and W
  at N = 4-128 was quantised. The save interval was capped at 4000 steps and the rungs N ≤ 128 were re-run (104
  runs) with the same seeds and initial ensembles. The first-pass records of those rungs are kept in
  `results/vanda_a40_alanine/superseded/amendment_1/` and are not used. N ≥ 256 was unaffected.
* Card-hours: about 62 for the first pass and 27 for the re-run, 89 in total (preregistered cap 70, raised to 100
  by the amendment).
* Engine change: `src/alanine/core1d_ala.py` stamps the wall-clock at every save and takes an opt-in `wall_cap_s`.
  The 1-D, sampler and SMC-WFR tests pass (37). Two tests of the 2-D engine's bitwise fixture
  (`tests/test_alanine_histogram.py`) fail on Vanda; they exercise code this study did not touch, and the cause
  (probably the different torch build) was not investigated.
* The `.npz` curves and the initial ensembles are gitignored; the per-run JSON records, tables and figures are
  tracked.
