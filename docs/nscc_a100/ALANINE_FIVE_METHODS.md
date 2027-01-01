# Alanine dipeptide, ξ = φ: the five-method wall-clock figure (2027-01-01)

Adds diffusion and linear selection to the A100 study of `ALANINE_RESULTS.md` (ABF, birth-death, SMC; unchanged, not
rerun).  Same protocol: one NVIDIA A100-SXM4-40GB + 2 pinned cores of an AMD EPYC 7713 per run, torch 2.6.0 (`deca26`),
KT = 204.8 ns, 900 s cap, seeds 662000-662007 and their cached initial ensembles, timed clock (initialisation excluded).

* Figure, CSV: `figures/nscc_a100_alanine_sel/wallclock_alanine.{pdf,png,csv}`; script
  `scripts/nscc_a100_alanine_sel/figure.py` (recomputes every number from the run records).  K = 16 uses all 32 seeds
  (user decision, 2027-01-01), every other K eight.  The planned eight-seed figure is kept in
  `figures/nscc_a100_alanine_sel/eight_seeds/` (`figure.py --eight`).
* New runs: `scripts/nscc_a100_alanine_sel/`, records `results/nscc_a100_alanine_sel/prod/`; job ids in `docs/experiments.md`.
* Selection knobs: frozen `alanine_phi` values, read from `frozen.json`; not retuned per K.

> **Update, same day: the K = 16 column rests on a fast ABF draw.**  24 new seeds (`ALANINE_K16_EXTENSION.md`, plan fixed
> before the runs) give ABF 235 s [136, 336] and SMC 127 s [102, 136] at K = 16; all 32 seeds give 166 and 133 s.  With all
> 32 seeds at K = 16 the best-K ratios to ABF are 0.65-0.73, with intervals that still reach 1.  The figure now uses
> the 32 seeds at K = 16.  The tables and text below are the eight-seed study as planned (`eight_seeds/`); in the 32-seed
> figure only the K = 16 row and the best-K results differ: K = 16 reads ABF 166, diffusion / linear / birth-death 166 (ABF's runs), SMC 133;
> best K is ABF 166 (16), diffusion 108 (256), linear 116 (256), birth-death 122 (2048), SMC 119 (64).

## Runs

128 of 128 completed, 0 failed, 0 censored at ε = 0.5 kJ/mol (80 stopped at the 900 s cap, all at K ≤ 512, as in the
original study).  17 cards on 15 nodes.  27.4 A100 GPU-hours allocated including the smoke (26.8 inside runs), about
1,756 SU at 64 SU per GPU-hour (estimate; the project ledger had not posted the jobs when this was written).  Of all 320 runs, 7 are censored: ABF at K = 4096.

## Median time to persistent e_F ≤ 0.5 kJ/mol (s), 8 seeds

| K | ABF | Diffusion | Linear | Logarithmic (birth-death) | Logarithmic (SMC) |
|---|---|---|---|---|---|
| 4096 | censored (7/8) | 154 | 153 | 156 | 158 |
| 2048 | 224 | 120 | 123 | 122 | 128 |
| 1024 | 225 | 123 | 120 | 128 | 122 |
| 512 | 224 | 116 | 120 | 125 | 127 |
| 256 | 209 | **108** | 116 | 132 | 125 |
| 128 | 240 | 123 | 135 | 163 | 132 |
| 64 | 219 | 145 | 120 | 133 | **119** |
| 16 | **108** | 111 | **109** | **109** | 183 |
| ratio to ABF, K = 64-2048 | 1 | 0.51-0.66 | 0.53-0.56 | 0.55-0.68 | 0.54-0.60 |
| best K: ratio to ABF's best [95 % bootstrap] | 1 | 1.00 [0.72, 1.43] | 1.01 [0.71, 1.39] | 1.01 [0.72, 1.47] | 1.11 [0.71, 1.53] |

Bold: smallest median of the method over K.  Quartiles and per-seed values are in the CSV.

## What it says

* **At its own best K, logarithmic selection is not faster than ABF** (109 and 119 s against 108 s), nor is any other
  selection method.  The intervals are wide (8 seeds, K chosen on the same seeds): a tie, not evidence of equality.
  The tie depends on ABF's eight K = 16 seeds and does not survive the extension (see the update above).
* **At K = 16 birth-death, diffusion and linear selection are ABF**: the cap ⌊0.05 K⌋ is 0, no replacement happens, and
  e_F equals ABF's at every save of every seed.  Their K = 16 times differ from ABF's only by timing noise.
* **At equal K from 64 to 2048 every selection method needs about half to two thirds of ABF's time**, and at K = 4096
  ABF reaches ε in 1 of 8 runs, the selection methods in all.  The four selection methods are not separated from one another by these data.
* The new runs were 2-5 % cheaper per step than the originals at most K (0-5 %; other nodes, same card model and driver).
  Differences of that size between the new and the old arms mean nothing; in particular 107.8 s
  (diffusion, K = 256) against 108.0 s (ABF, K = 16) is a tie.

## The K = 16 ABF median: 108 s here, about 160 s in the existing figure

`scripts/nscc_a100_alanine_sel/k16_provenance.py` recomputes every campaign on disk:

| campaign | hardware | seeds | ABF, K = 16 | steps to ε | grid of K |
|---|---|---|---|---|---|
| this study | A100 | 662000-07 (8) | 108 s | 34 k | all 8 |
| Vanda study | **A40** | 652000-07 (8) | **157.7 s** | 62 k | all 8 |
| paper campaign, pilot | A100 | 9940200-03 (4) | 163.5 s | 52 k | 16, 128, 1024, 2048 |
| paper campaign, confirmation | A100 | 9940300-15 (16) | 188 s | 60 k | 16, 2048 |

* **Likely source: the A40 records.**  Only that campaign gives about 160 s and has every K of the figure.  The manuscript
  PDF is not on NSCC, so this is inferred.  Check: the A40 ABF medians are 254 / 193 / 180 / 165 / 157 / 164 / 158 s at
  K = 2048 ... 16; the A100's are 224 / 225 / 224 / 209 / 240 / 219 / 108 s.
* **The 108 s is correct for these seeds and is a fast draw** (24 new seeds: 235 s).  The hardware does not explain it: the step costs
  more here (3.3 against 2.5 ms), and the gap is in the number of steps.  On a common 4000-step save grid and 480 s
  horizon the 28 other seeds need a median of 60 k steps against 34 k (two-sided Mann-Whitney p = 0.008, post hoc).
* The tables of this note use only seeds 662000-07.  No other campaign's runs are pooled in either figure.

## Corrections to the manuscript

1. Do not claim that logarithmic selection beats ABF on alanine when each uses its optimal K, nor that they tie: with 32
   seeds at K = 16 the medians are 0.73 [0.46, 1.04] (birth-death) and 0.72 [0.41, 1.17] (SMC) of ABF's.  The supported
   statement is the equal-K one.
2. If the current figure is the A40 one, the caption, the hardware statement and every number taken from it change.
3. State that at K = 16 the capped methods make no replacement, so their bold times there are ABF's.
4. Do not describe K = 16 as a clear optimum of ABF: 108 s with the study's 8 seeds, 235 s with 24 new ones, 188 s in the
   16-seed A100 block of the paper campaign.

## Caption

> Free-energy error e_F against wall-clock time for alanine dipeptide (ξ = φ) at a fixed aggregate budget KT = 204.8 ns
> on one NVIDIA A100-SXM4-40GB with two host cores (AMD EPYC 7713).  Lines: median over eight seeds, 32 at K = 16;
> shading: interquartile range; curves end at the first run to end (budget or 900 s cap).  Dashed: ε = 0.5 kJ/mol.
> Dotted and tabulated: median over seeds of the first save after which e_F stays below ε (it need not coincide with the
> crossing of the median curve); bold: the smallest over K for that method; "cens. 7/8": seven of eight runs do not reach
> ε, so the median is censored.  At K = 16 the replacement cap ⌊0.05K⌋ is zero: diffusion, linear and birth-death
> selection make no replacement and coincide with ABF, whose 32 runs are shown for them.  The 24 additional seeds at
> K = 16 were added after the eight-seed results were known, with their number and analysis fixed before they were run.
