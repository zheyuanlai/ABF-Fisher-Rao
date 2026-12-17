# Paper campaign: three-panel convergence package (Experiments I and II)

This package holds the convergence curves behind the paper campaign's final results: one three-panel figure per
benchmark, the CSVs drawn in it, the per-seed curves behind every CSV, and the Experiment II error-against-wall-clock
curves. Each Experiment I figure has three panels:

* (a) the free-energy error e_F(t);
* (b) the mean-force error e_F′(t);
* (c) the reaction-coordinate marginal error e_ξ(t) = ‖p̂_t − u‖_{L²}, measured against the **uniform** density u.
  p̂_t is the **binned Gaussian KDE** of the walkers' instantaneous histogram, with one evaluation bandwidth per
  benchmark for every arm: the calibration anchor σ₀ (B1, B2, B3 0.1; alanine 0.15 rad;
  `scripts/paper_campaign/marginal.py`). The dotted line is the estimator's exact RMS for N independent uniform
  walkers (0.029 on alanine φ / ψ, 0.041 on the 2-D grid).
  * Until 2026-12-17 this panel used the raw histogram (the UROPS 2026 definition). Its sampling term is as large as
    the signal at the campaign's N and cell widths (alanine: 0.086 on 97 bins, 0.341 on 97 × 97), so it hid most of
    the differences between arms (PREREGISTRATION §8 item 4). It is kept as `exi_hist` in the supplementary data,
    together with the KDE at (2/3)σ₀ and (4/3)σ₀ (`exi_kde_lo`, `exi_kde_hi`) and the coarse-cell TV (`tv`);
    `figures/supplementary/exi_estimators` draws all four e_ξ read-outs side by side.

All five campaign methods are drawn on the same 32 paired seeds: ABF, ABF-Diffusion, ABF-Linear, ABF-FR and
ABF-SMC-FR. ABF is the only baseline: no main figure, CSV, per-seed file or meta contains anything else. Colours are
the campaign palette (`scripts/paper_campaign/plot.py` `PALETTE`).

**Supplementary: strong-ABF configuration ABF-w10** (secondary, descriptive; an ABF hyperparameter, not a method;
every selection method uses the 5 ps ramp, so a comparison with ABF-w10 changes two things at once). ABF-w10 is ABF
with a 10 ps bias ramp, run on the alanine benchmarks only. Its files carry the suffix `_abf_w10` and sit only in the
`*_supplementary` directories (contents table below); its numbers are in the last section of `CONVERGENCE_SUMMARY.md`.
The data are unchanged by this split (user decision of 2026-12-13): each main CSV equals the earlier combined CSV
without its `abf_w10_*` columns, and the supplementary CSV holds exactly those columns, byte for byte.

| figure | benchmark | data status |
|---|---|---|
| `gateway` | B1 entropic gateway (2-D toy, ξ = x, β = 16) | Experiment I production, final |
| `b2` | B2 three-well bi-channel (negative control, ξ = x, β = 4) | Experiment I production, final |
| `lta` | B3 ethane in rigid all-silica LTA, 150 K, exact MC reference | Experiment I production, final |
| `alanine_phi` | B4 alanine dipeptide, ξ = φ (1-D ABF, A100) | Experiment I production, final |
| `alanine_psi` | B5 alanine dipeptide, ξ = ψ (1-D ABF, A100) | Experiment I production, final |
| `alanine_2d` | B6 alanine dipeptide, ξ = (φ, ψ) (2-D ABF, A100) | Experiment I production, final |
| `supplementary/b2_leftwell` | B2, all walkers started in the left well (16 seeds) | sensitivity block, final |
| `supplementary/lta_r2` | B3 with the R2 online stop of selection | secondary block, final |
| `wallclock/gateway`, `wallclock/lta` | Experiment II, e_F against wall clock (AMD EPYC 7713) | final (32 seeds) |
| `wallclock/alanine_phi` | Experiment II, e_F against wall clock (A100) | final (16 of 16 seeds) |
| `supplementary/alanine_{phi,psi,2d}_with_abf_w10` | SUPPLEMENTARY: B4–B6 with the strong-ABF configuration ABF-w10 added (grey, dashed) | final |
| `wallclock/supplementary/alanine_phi_with_abf_w10` | SUPPLEMENTARY: Experiment II B4 with ABF-w10 added | final (16 of 16 seeds) |

Only Ī_F and e_F(T) are confirmatory (Table 1, `results/paper_campaign/analysis/prod/table1.md`). Every curve,
checkpoint table and crossing time in this package is exploratory.

## Contents

| path | what |
|---|---|
| `figures/<bench>.{pdf,png}` | the six three-panel figures (vector PDF, 200 dpi PNG) |
| `figures/supplementary/` | `b2_leftwell`, `lta_r2` (three panels each); `gateway_eFp_floor_removed` (e_F′ with and without its within-bin floor); `alanine_eF_uniform_weight` (uniform-weight e_F^u, B4–B6, five methods); `exi_estimators` (panel (c) of B1–B6 under the raw histogram and the KDE at (2/3)σ₀, σ₀, (4/3)σ₀); `alanine_{phi,psi,2d}_with_abf_w10` (the main panels with ABF-w10 added) |
| `data/<bench>_{eF,eFp,exi}.csv` | **the 18 figure CSVs**: `t,<arm>_median,<arm>_q25,<arm>_q75,…` |
| `data_supplementary/` | the B2 left-well and LTA R2 blocks (`b2_leftwell_*`, `lta_r2_*`, three metrics each); the other e_ξ read-outs (`<bench>_exi_hist` raw histogram, `<bench>_exi_kde_lo` / `_hi` KDE at (2/3)σ₀ / (4/3)σ₀); TV (`<bench>_tv`); alanine e_F^u (`alanine_*_eF_u`) and the walker fraction at φ > 0 (`alanine_*_phi_pos`); gateway `gateway_eFp_stat` (e_F′ without its floor); **ABF-w10**: `alanine_*_<metric>_abf_w10.csv` for the three panel metrics and eF_u, tv, phi_pos and the e_ξ read-outs (same 4-column format, one arm) |
| `per_seed/<bench>_<metric>_<arm>.csv` | per-seed curves behind every figure CSV: `t, seed_<id>…` (the unit of inference) |
| `per_seed_supplementary/` | the same for every supplementary CSV, and every ABF-w10 per-seed file |
| `meta/<bench>.json` | configuration, frozen knobs per arm, schedule, provenance (commits, engine sha256, config hashes, PBS job, every raw file with its sha256), reference files and sha256, definitions and units, marginal estimator (KDE bandwidth and rule, the arms' own selection bandwidths, the estimator-sensitivity table), floors and iid-uniform levels, the time grid, reproduced Table 1 statistics, crossing levels and checkpoints |
| `meta/supplementary/alanine_*_abf_w10.json` | the same for ABF-w10, plus its `strong_abf` configuration and table1.json's secondary comparisons (`<block>_vs_w10`) reproduced |
| `meta/_export/<block>.json` | the exporter's raw record per block (save times, window, floors, checks, per-seed scorer summaries). It keeps every exported arm, ABF-w10 included: it is the export record, not a figure meta |
| `wallclock/` | Experiment II: `figures/<system>`, `data/` (quartile CSVs), `per_seed/`, `meta/<system>.json` (see below); ABF-w10 in `figures/supplementary/`, `data_supplementary/`, `per_seed_supplementary/`, `meta/supplementary/alanine_phi_abf_w10.json` |
| `FIGURE_DATA.md` | CSV format, units, time grids, windows, panel-(c) type, schedules, floors, genuine features |
| `FIGURE_PROVENANCE.md` | one entry per figure: runs, job ids, commits, configs, seeds, knobs, reference, definitions, statistics, caveats |
| `CONVERGENCE_SUMMARY.md` | per benchmark: Table 1 (confirmatory), checkpoint tables of all three errors for every arm, crossing times, and what the curves show |
| `VALIDATION_REPORT.md`, `validation_results.json` | every automated check (PASS / FAIL / INFO) |

Arm ids in file names and CSV headers: `abf`, `diffusion` (= ABF-Diffusion, the campaign key `laplacian`), `linear`,
`fr`, `smc_fr` (= ABF-SMC-FR, campaign key `smc`); supplementary only: `abf_w10` (alanine).

## CSV format

```csv
t,abf_median,abf_q25,abf_q75,diffusion_median,diffusion_q25,diffusion_q75,linear_median,...,smc_fr_q75
```

* `t`: a saved checkpoint, strictly increasing, in the benchmark's time unit (FIGURE_DATA.md). Every row is a
  checkpoint that the runs saved: no interpolation, no smoothing, no thinning. The three CSVs of a figure share one
  grid, which is the raw `save_t` / `times` of the runs (validated).
* `<arm>_median`, `<arm>_q25`, `<arm>_q75`: median and 25th / 75th percentiles **across seeds** of the per-seed error
  at that checkpoint (`numpy.percentile`, linear interpolation). They are not confidence bounds.
* Every value in the error CSVs is finite and strictly positive, so log axes need no special handling. No value was
  clipped or replaced. The only exact zeros in the package are in `data_supplementary/alanine_*_phi_pos.csv`. That
  file is a walker fraction, not an error: it is 0 at the early saves, before any walker has left the C7eq start
  (φ < 0) for φ > 0, and it is not drawn on a log axis.
* 10 significant digits.
* Per-seed files: `t, seed_<id>, …`, the same grid; the median and quartiles of a row are the CSV row (validated to
  1e-8).

Experiment II files (`wallclock/`):

* `data/<system>_<view>_eF_vs_wall.csv`: `w, <arm>_median, <arm>_q25, <arm>_q75, …` on the Figure 5 wall-clock grid
  (240 points; logarithmic for the CPU systems, linear for alanine; the fixed-view file ends at the last run end,
  the best-allocation file at W_cap). Each seed's curve is the step function of its
  saved (wall, e_F) pairs: the latest save with wall ≤ w, the flat initial estimate before the first save. In the
  fixed view a seed's final e_F is held after its run ends, the Ī_F^wall convention of PREREGISTRATION §6.3; the
  figure dots that part. The best-allocation view is cut at W_cap. This is the one place where values between saves
  are filled in. Per-seed: `per_seed/<system>_<view>_eF_wall_<arm>.csv`.
* `data/<system>_<view>_eF_vs_force_<arm>.csv`: `force_evals, <arm>_median, <arm>_q25, <arm>_q75` at every save.
  The best-allocation file stops at the last save that every seed reached within W_cap.
* Raw per-save data: `per_seed/<system>_<view>_{eF,wall}_<arm>.csv` (rows = force evaluations, columns = seeds) when
  every seed has the same save grid (all CPU runs). For alanine, whose capped runs stop at different saves, it is
  `per_seed/<system>_<view>_raw_<arm>.csv` with columns `seed, save_step, force_evals, wall_s, e_F`.
* `view`: `fixed` (every method at the fixed replica count, 16 pinned cores on CPU) or `chosen` (each method at its
  pilot-chosen best replica count, the same records as Table 4).
* ABF-w10 (alanine): `data_supplementary/alanine_phi_<view>_eF_vs_wall_abf_w10.csv` on the same wall grid as the main
  file (the grid is computed over every confirmation arm, as for Figure 5), `data_supplementary/alanine_phi_<view>_eF_vs_force_abf_w10.csv`,
  and its per-seed and raw files in `per_seed_supplementary/`. The main meta lists the five methods; W* (400 s, argmin
  ABF) is unchanged and its full record, with ABF-w10's runs, is in `meta/supplementary/alanine_phi_abf_w10.json`.

## Reproduce

The raw run files (`*.npz`) are git-ignored and live in the main checkout on NSCC,
`/scratch/users/nus/e1297740/ABF-Fisher-Rao`. The scripts only read them. Environment:
`/scratch/users/nus/e1297740/envs/ltafl` (Python 3.12, numpy 2.5), run with `python -s` and `PYTHONPATH=src`.

1. Export: one PBS CPU job, about 1.5 min on 16 cores. It reads the 688 CPU and 48 alanine production files plus the
   Experiment II records. It writes `per_seed*/`, `meta/_export/` and `wallclock/{per_seed,data,meta}*/` (ABF-w10
   files into the `*_supplementary` directories: `convergence.seed_dir`; the committed Experiment I per-seed files of
   ABF-w10 were moved there with `git mv` from the export of job 26484933, unchanged).

   ```bash
   qsub -P personal-e1297740 -N pc_conv -l select=1:ncpus=16:mem=64gb -l walltime=01:00:00 \
        -v TASK=$PWD/scripts/paper_campaign/nscc/tasks/conv_export.sh,CONV_ROOT=$PWD,PC_DATA_ROOT=/scratch/users/nus/e1297740/ABF-Fisher-Rao,CONV_COMMIT=$(git rev-parse --short HEAD) \
        scripts/paper_campaign/nscc/cpu_task.pbs
   ```

   It is the same as running these two commands. The committed `wallclock/` comes from a later login-node run of the
   second command (FIGURE_PROVENANCE.md, conventions):

   ```bash
   PYTHONPATH=src python -s scripts/paper_campaign/convergence.py export --data /scratch/users/nus/e1297740/ABF-Fisher-Rao --procs 16 --commit <sha>
   PYTHONPATH=src python -s scripts/paper_campaign/convergence.py wallclock --data /scratch/users/nus/e1297740/ABF-Fisher-Rao --commit <sha>
   ```

   The e_ξ read-outs (panel (c), `exi_hist`, `exi_kde_lo`, `exi_kde_hi`) and Figure 2's column 3 come from
   `scripts/paper_campaign/marginal.py`. Its change of 2026-12-17 was applied by one PBS job that re-ran
   `analyze.py` and this export over the unchanged raw files (`nscc/tasks/kde_reexport.sh`, job 26568412, about
   5 min on 16 cores). Only the e_ξ files changed: every e_F, e_F′ and TV per-seed file, `summaries/per_seed.json`
   and `verify.json` came out byte-identical, and the new `exi_hist` files equal the old `exi` files exactly.
   Self-test of the estimator: `python scripts/paper_campaign/marginal.py --selftest`.

2. Build and validate, on the login node (about 20 s each):

   ```bash
   PYTHONPATH=src python -s scripts/paper_campaign/convergence.py build
   PYTHONPATH=src python -s scripts/paper_campaign/validate_convergence.py   # exit 1 on any FAIL
   ```

   `build` writes the quartile CSVs, figures, `meta/<bench>.json` (and the ABF-w10 supplementary files) and
   `CONVERGENCE_SUMMARY.md`. The prose of the summary comes from `scripts/paper_campaign/convergence_notes.py`.

3. The `wallclock` stage alone takes about 35 s and can run on the login node, because it only reads the small
   Experiment II records. The committed `wallclock/` is the 22:09 SGT export of 2026-12-13 (commit 7ea03138), made
   after the alanine confirmation had completed (192 of 192 records); it splits ABF-w10 into the supplementary files
   and is otherwise identical to the 21:45 export it replaces. An incomplete export would be labelled PROVISIONAL in
   its figure, meta (`wallclock/meta/<system>.json → complete`) and summary.

Code: `scripts/paper_campaign/convergence.py` (export and wallclock stages; it imports the campaign's `analyze.py`
reducers and scorers unchanged), `convergence_build.py` (CSVs, figures, meta, summary), `convergence_notes.py`
(prose), `validate_convergence.py` (checks), `nscc/tasks/conv_export.sh` (PBS task).
