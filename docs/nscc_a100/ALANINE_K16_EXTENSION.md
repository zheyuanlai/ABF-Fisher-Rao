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
