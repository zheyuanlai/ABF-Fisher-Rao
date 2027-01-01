# K = 16 seed extension (written 2027-01-01, before any of its runs)

**Why.** In the five-method study ABF's best rung is K = 16 with a median of 108 s over seeds 662000-07, half the time of
every other rung.  28 ABF seeds of other campaigns at K = 16 need about 60 k steps against 34 k for these eight.  This
extension measures the K = 16 medians on new seeds.  It was decided after seeing those results, by the user.

**Runs.** ABF and SMC at K = 16, seeds 662008-662031: 48 runs, number fixed in advance.  Code path, engine settings, 900 s
cap, save interval and hardware type are those of `ALANINE_PREREGISTRATION.md`; only seeds and output root
(`results/nscc_a100_alanine_k16`) differ.  Initial ensembles are built by the original procedure.  Birth-death,
diffusion and linear selection make no replacement at K = 16 and follow ABF save for save, so they are not run.

**Analysis, fixed now.** W = first save from which e_F ≤ 0.5 kJ/mol holds to the end of the run; not reached = +inf, kept.
1. Primary: median W of the 24 new seeds alone, with a 95 % percentile bootstrap interval (10 000 resamples, seed
   20261210), for ABF and SMC.  These seeds played no part in choosing K = 16.
2. All 32 seeds (662000-31), same statistics.
3. Best-K comparison: every method's best median over K, with K = 16 taken from the 32 seeds (for birth-death, diffusion
   and linear, which are ABF there, ABF's K = 16 value), and the ratio to ABF with the unpaired bootstrap of the study.
4. The same with the 24 new seeds only at K = 16.

Every completed run is kept and reported, whichever way it goes.  No further seeds are added on the basis of the result.

# Results (2027-01-01, after all 48 runs)

48 of 48 runs completed, 0 failed, 0 censored at ε; all kept.  One A100-SXM4-40GB + 2 cores of an AMD EPYC 7713 per run,
same driver (580.178.04) and torch as the study; job settings identical to the historical records except the seed; step
cost 3.18 / 3.19 ms (ABF / SMC) against 3.32 / 3.20 in the original eight seeds.  12.6 GPU-hours allocated, about 810 SU
(estimate from walltimes).  Script `scripts/nscc_a100_alanine_sel/analyze_k16.py`, output
`results/nscc_a100_alanine_k16/analysis/k16.json`.

**1 and 2. Median W at K = 16** (95 % bootstrap interval)

| seeds | ABF | steps to ε | SMC | steps to ε |
|---|---|---|---|---|
| 662000-07 (the study) | 108 s [93, 160] | 34 k | 183 s [97, 263] | 56 k |
| **662008-31 (new, primary)** | **235 s [136, 336]** | 74 k | **127 s [102, 136]** | 40 k |
| all 32 | 166 s [118, 265] | 50 k | 133 s [111, 161] | 40 k |

The drop of ABF at K = 16 is not reproduced.  On new seeds ABF needs 235 s, which is in the range of its other rungs
(209-240 s at K = 64-2048).  The first eight seeds were a fast draw for ABF; for SMC the two blocks are not
distinguishable (Mann-Whitney p = 0.14 on steps to ε).

**Checks.**  All 64 K = 16 records (8 + 24 seeds, ABF and SMC) share the job settings, force-field hash, budget, e_flat and
runner version; SMC makes 0.147 replacements per 1000 steps (median) against 0.143 in the first eight seeds.  The new
initial ensembles have the original metadata settings and φ, ψ distributions.  One of the 384 new walkers starts in C7ax
(seed 662013, φ = 63°, ψ = -30°); the seed is kept, as planned.  Without it the medians are 216 s (ABF) and 131 s (SMC).

**3 and 4. Each method at its own best K** (ratio to ABF's best, unpaired bootstrap; rungs other than 16 keep 8 seeds)

| method | K = 16 from 8 seeds (study) | K = 16 from all 32 | K = 16 from the new 24 |
|---|---|---|---|
| ABF, best median | 108 s (K = 16) | 166 s (K = 16) | 209 s (K = 256) |
| Diffusion | 1.00 [0.71, 1.43] | 0.65 [0.41, 1.03] | 0.52 [0.44, 1.00] |
| Linear | 1.00 [0.71, 1.41] | 0.70 [0.44, 1.12] | 0.55 [0.47, 1.10] |
| Logarithmic (birth-death) | 1.01 [0.72, 1.47] | 0.73 [0.46, 1.04] | 0.58 [0.53, 1.23] |
| Logarithmic (SMC) | 1.11 [0.72, 1.53] | 0.72 [0.41, 1.17] | 0.57 [0.42, 1.03] |

(The first column is recomputed by this script with ABF's own K = 16 times for the three capped methods, hence differences
of 0.01 from `ALANINE_FIVE_METHODS.md`.)

* The best-K tie of the study came from ABF's K = 16 seeds.  With more seeds the point estimates favour every selection
  method (0.65-0.73 with all 32), but the intervals still reach 1: an advantage at the best K is suggested, not shown.
* The comparison is also tilted towards selection: its best rung is the smallest of eight 8-seed medians, which is
  optimistic, while ABF's K = 16 value no longer is.  Settling it needs new seeds at each method's chosen K.

**Not in the plan, exploratory.** SMC / ABF at K = 16: 0.54 [0.36, 0.92] on the new 24 seeds, 0.80 [0.49, 1.17] on all 32,
1.69 [0.92, 2.48] on the first eight.  ABF steps to ε, first eight against new 24: two-sided Mann-Whitney p = 0.014.

**Seeding flaw, noted while checking the code.** `init_c7eq` (20 ps thermalisation) and the production engine both create a
generator with `manual_seed(run seed)` and draw the same number of normals per step, so production starts by replaying the
velocities and noise of the thermalisation.  Established by reading the code and by comparing the draws of two generators
on a CPU, not on the GPU runs.  The replay covers the first 20 ps (20 k steps), which is not short against the 24-232 k
steps to ε.  It holds for every arm, K and seed of this study, so it does not explain the K = 16 result, but its effect on
the times was not measured: open item.

**Figure.** By the user's decision (2027-01-01, after these results) `figures/nscc_a100_alanine_sel/wallclock_alanine.*`
shows all 32 seeds at K = 16; the eight-seed figure is kept in `eight_seeds/` next to it.
