# Paper campaign: three-panel convergence package (Experiments I and II)

This package holds the convergence curves behind the paper campaign's final results: one three-panel figure per
benchmark, the CSVs drawn in it, the per-seed curves behind every CSV, and the Experiment II error-against-wall-clock
curves. Each Experiment I figure has three panels:

* (a) the free-energy error e_F(t);
* (b) the mean-force error e_F′(t);
* (c) the reaction-coordinate marginal error e_ξ(t) = ‖p_t − u‖_{L²}, measured against the **uniform** density u.
  This is the UROPS 2026 definition. The campaign's Figure 2 used total variation (TV) instead; TV is kept here only as
  a supplementary CSV.

All five campaign methods are drawn on the same 32 paired seeds: ABF, ABF-Diffusion, ABF-Linear, ABF-FR and
ABF-SMC-FR. On the alanine benchmarks the ABF-w10 reference arm (ABF with a 10 ps bias ramp) is drawn as well. Colours
are the campaign palette (`scripts/paper_campaign/plot.py` `PALETTE`).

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
| `wallclock/alanine_phi` | Experiment II, e_F against wall clock (A100) | **PROVISIONAL** until all 16 seeds are in |

Only Ī_F and e_F(T) are confirmatory (Table 1, `results/paper_campaign/analysis/prod/table1.md`). Every curve,
checkpoint table and crossing time in this package is exploratory.

## Contents

| path | what |
|---|---|
| `figures/<bench>.{pdf,png}` | the six three-panel figures (vector PDF, 200 dpi PNG) |
| `figures/supplementary/` | `b2_leftwell`, `lta_r2` (three panels each); `gateway_eFp_floor_removed` (e_F′ with and without its within-bin floor); `alanine_eF_uniform_weight` (uniform-weight e_F^u, B4–B6) |
| `data/<bench>_{eF,eFp,exi}.csv` | **the 18 figure CSVs**: `t,<arm>_median,<arm>_q25,<arm>_q75,…` |
| `data_supplementary/` | the B2 left-well and LTA R2 blocks (`b2_leftwell_*`, `lta_r2_*`, three metrics each); TV (`<bench>_tv`); alanine e_F^u (`alanine_*_eF_u`) and the walker fraction at φ > 0 (`alanine_*_phi_pos`); gateway `gateway_eFp_stat` (e_F′ without its floor) |
| `per_seed/<bench>_<metric>_<arm>.csv` | per-seed curves behind every figure CSV: `t, seed_<id>…` (the unit of inference) |
| `per_seed_supplementary/` | the same for every supplementary CSV |
| `meta/<bench>.json` | configuration, frozen knobs per arm, schedule, provenance (commits, engine sha256, config hashes, PBS job, every raw file with its sha256), reference files and sha256, definitions and units, marginal type, floors, the time grid, reproduced Table 1 statistics, crossing levels and checkpoints |
| `meta/_export/<block>.json` | the exporter's raw record per block (save times, window, floors, checks, per-seed scorer summaries) |
| `wallclock/` | Experiment II: `figures/<system>`, `data/` (quartile CSVs), `per_seed/`, `meta/<system>.json` (see below) |
| `FIGURE_DATA.md` | CSV format, units, time grids, windows, panel-(c) type, schedules, floors, genuine features |
| `FIGURE_PROVENANCE.md` | one entry per figure: runs, job ids, commits, configs, seeds, knobs, reference, definitions, statistics, caveats |
| `CONVERGENCE_SUMMARY.md` | per benchmark: Table 1 (confirmatory), checkpoint tables of all three errors for every arm, crossing times, and what the curves show |
| `VALIDATION_REPORT.md`, `validation_results.json` | every automated check (PASS / FAIL / INFO) |

Arm ids in file names and CSV headers: `abf`, `abf_w10` (alanine only), `diffusion` (= ABF-Diffusion, the campaign
key `laplacian`), `linear`, `fr`, `smc_fr` (= ABF-SMC-FR, campaign key `smc`).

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

## Reproduce

The raw run files (`*.npz`) are git-ignored and live in the main checkout on NSCC,
`/scratch/users/nus/e1297740/ABF-Fisher-Rao`. The scripts only read them. Environment:
`/scratch/users/nus/e1297740/envs/ltafl` (Python 3.12, numpy 2.5), run with `python -s` and `PYTHONPATH=src`.

1. Export: one PBS CPU job, about 1.5 min on 16 cores. It reads the 688 CPU and 48 alanine production files plus the
   Experiment II records. It writes `per_seed*/`, `meta/_export/` and `wallclock/{per_seed,data,meta}/`.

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

2. Build and validate, on the login node (about 20 s each):

   ```bash
   PYTHONPATH=src python -s scripts/paper_campaign/convergence.py build
   PYTHONPATH=src python -s scripts/paper_campaign/validate_convergence.py   # exit 1 on any FAIL
   ```

   `build` writes the quartile CSVs, figures, `meta/<bench>.json` and `CONVERGENCE_SUMMARY.md`. The prose of the
   summary comes from `scripts/paper_campaign/convergence_notes.py`.

3. When the alanine Experiment II confirmation is complete (16 seeds per arm and view), re-run the `wallclock`
   stage (about 30 s; it can run on the login node because it only reads the small records), then `build` and the
   validator. The alanine figure and meta then lose the PROVISIONAL label automatically
   (`wallclock/meta/alanine_phi.json → complete`). Also update the alanine paragraph in `convergence_notes.py`.

Code: `scripts/paper_campaign/convergence.py` (export and wallclock stages; it imports the campaign's `analyze.py`
reducers and scorers unchanged), `convergence_build.py` (CSVs, figures, meta, summary), `convergence_notes.py`
(prose), `validate_convergence.py` (checks), `nscc/tasks/conv_export.sh` (PBS task).
