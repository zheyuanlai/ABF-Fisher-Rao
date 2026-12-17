# Figure provenance

## Conventions common to all figures

* Every CSV row is a checkpoint that the simulations saved. No time point was interpolated, smoothed or added. The
  one exception is the Experiment II wall-clock curves, which are step functions of the saved (wall, e_F) pairs
  (FIGURE_DATA.md).
* The CSV statistics are the median and 25th / 75th percentiles across seeds of the per-seed errors
  (`numpy.percentile`, linear).
* The paired statistic of Table 1 is G = (Ī_F^method − Ī_F^ABF) / Ī_F^ABF per seed. It is summarised by the median,
  a paired-bootstrap 95 % CI of the median and wins / n. The verdict comes from a signed-rank test of
  log(Ī_F^method / Ī_F^ABF), Holm-corrected within family 1 (`scripts/paper_campaign/stats.py`).
  It is reproduced here from the per-seed CSVs (`meta/<bench>.json → reproduced_statistics`).
* Scoring code: the campaign's own reducers and scorers, imported unchanged from `scripts/paper_campaign/analyze.py`
  (and through it `metrics.py`, `scripts/equal_budget/eqb_metrics.py`, `src/threewell_numba.py`,
  `calibrate_alanine.py`). The convergence exporter adds only e_ξ (L² against uniform) and the bookkeeping. Since 2026-12-17 (PREREGISTRATION
  §8 item 4) e_ξ is the binned Gaussian KDE of the saved instantaneous histogram at the benchmark's calibration anchor
  σ₀, the same for every arm (`scripts/paper_campaign/marginal.py`, also used by `analyze.py` for Figure 2); the raw
  histogram read-out is kept as `exi_hist`. Re-export: PBS job 26568412 (`nscc/tasks/kde_reexport.sh`, commit
  dde8eb6d), which changed only the e_ξ files.
* Raw data: read-only from the main checkout `/scratch/users/nus/e1297740/ABF-Fisher-Rao`. Every raw file used is
  listed with its sha256 in `meta/<bench>.json → provenance.runs.<arm>.files`.
* Export job: PBS **26484933** (`pc_conv`, `scripts/paper_campaign/nscc/tasks/conv_export.sh` at commit 92c56f04;
  queue normal → qdev; 16 cores of AMD EPYC 7713, host x1001c0s0b0n0). It ran 2026-12-13 17:26:20 – 17:27:46 SGT
  (export 57 s, wallclock 23.6 s) with exit 0; log `/scratch/users/nus/e1297740/logs/pc_conv_export_26484933.log`.
  **The Experiment I files in this package come from this job**: `per_seed/`, `per_seed_supplementary/` and
  `meta/_export/`. Their exporter stamp is in `meta/_export/<block>.json → generator`.
* `wallclock/` does **not** come from that job. It was re-exported on the login node at 2026-12-13
  22:09:14 – 22:09:50 SGT (36 s) by `convergence.py wallclock --commit 7ea03138`, after the alanine confirmation
  had completed (192 of 192 records). The stamp is in `wallclock/meta/<system>.json → generator`. The stage only
  reads the small Experiment II records, so the login node is enough.
  * Three earlier exports are superseded: job 26484933 at 17:27 SGT and a login-node run at 18:00 SGT (46988d21;
    123 of 192 records), both provisional; and the final 21:45 SGT run (3cac5084). The 18:00 run introduced the
    long raw format for the capped alanine runs. The 22:09 run differs from the 21:45 run only in where ABF-w10 is
    written (the supplementary files below); every main CSV equals the 21:45 one without its `abf_w10_*` columns,
    byte for byte (checked).
* **ABF is the only baseline in every main file.** The strong-ABF configuration ABF-w10 (alanine; ABF with a 10 ps
  ramp) is SUPPLEMENTARY: secondary and descriptive, an ABF hyperparameter and not a method. Every selection method
  uses the 5 ps ramp, so a comparison with ABF-w10 changes two things at once. Its files carry the suffix `_abf_w10`
  in `data_supplementary/`, `per_seed_supplementary/`, `meta/supplementary/`, `figures/supplementary/` and the
  wallclock `*_supplementary/` directories (user decision of 2026-12-13; data and summaries unchanged). Its
  Experiment I per-seed files come from job 26484933 like all the others; they were moved from `per_seed/` with
  `git mv`, unchanged. `meta/_export/<block>.json`, the exporter's own record, still lists every exported arm.
  `validate_convergence.py` checks that no main CSV, per-seed file, figure or meta lists ABF-w10, and checks its own
  files in the same way as the main ones.
* The build (CSVs, figures, `meta/<bench>.json`, summary) and the validation ran on the login node; the build commit is
  in `meta/<bench>.json → provenance.build`.
* Table 1: `results/paper_campaign/analysis/prod/table1.json` (sha256 db44f7628e92…), written by `collect.py prod`
  on 2026-12-13 15:04 SGT after the production audits passed against freeze 2cbc77e7 (docs/experiments.md).
* Machine-readable copies of everything below are in `meta/<bench>.json` and `wallclock/meta/<system>.json`.

Abbreviations:

* t.u.: time units;
* EM: overdamped Euler–Maruyama;
* P0 histogram: the textbook online bin-average ABF estimator;
* selection: the birth–death / resampling step of ABF-Diffusion, ABF-Linear, ABF-FR and ABF-SMC-FR, which pulls the
  walkers' ξ-marginal toward the uniform target.

Each method's arm is a "cell" named in the run directory, for example `fr_m2_s1.35`: a rate multiplier m and a
bandwidth s, frozen from the Phase 3 tuning. The frozen knobs are listed below and in
`meta/<bench>.json → frozen_knobs_per_arm`.

---

## 1. B1 entropic gateway — `gateway_*.csv`, `figures/gateway`

1. **Purpose.** Establishment-limited 2-D toy. The x-marginal needs walkers to pass a narrow high-ω gate.
2. **Runs.** `results/paper_campaign/prod/gateway/{abf, laplacian_m4_s0.97, linear_m2_s0.1, fr_m2_s1.35,
   smc_m3.98787_s0.1}/s<seed>.npz`, 160 files.
3. **Job.** CPU production PBS **26479307** (`prod_cpu.sh`, jobs_prod.json, 688 runs). Submitted 11:23 SGT at commit
   e8ec85da; done 12:02 SGT with 688/688 runs in pass 1 and 0 failed; AMD EPYC 7713 × 128, 1 numba thread per run.
4. **Commits.** The records' `git_commit` is cb169dc5 or 3271fd9f: the main tree's HEAD moved during the job. Engine
   `src/gateway_ladder_numba.py`, sha256 6ffdd4e403bf… (identical in all 160 files). `configs/paper_campaign/
   benchmarks.json` sha256 62336c30ae92….
5. **Seeds.** 32 paired, 9900000–9900031.
6. **Configuration.**
   * N = 2048.
   * EM at h = 2.5 × 10⁻⁵, T = 40 (1.6 × 10⁶ steps).
   * β = 16, H = 0.5, ω_out = 1, ω_in = 32, s = 0.1.
   * Save grid: `budget_save_grid` ∪ {0.5, 1, 2, 4, 10, 20, 40}, 225 saves from t = 0.004.
7. **ABF.** P0 histogram, 180 bins on [−1.8, 1.8], own-bin bias Γ = M/(C + 1), no ramp.
8. **Selection.**
   * Schedule: every 0.004 t.u. from the first opportunity t = 0.004, never stopped. Rate g(t) = γ(1 − e^{−t/4}),
     also used by SMC-FR.
   * Score clip 3; max event fraction 0.08; image-kernel KDE.
   * Frozen knobs:
     * Diffusion: η = 0.97, γ = 1.5, Laplacian scale 7.487 (κ = 5.98);
     * Linear: η = 0.1, γ = 3.0;
     * FR: η = 1.35, γ = 5.98;
     * SMC-FR: γ = 5.98, 45 bins.
9. **Reference.** Analytic F and F′ (`eqb_metrics.GatewayScorer`), frozen file
   `results/equal_budget_v2/references/gateway_reference.npz` (sha256 9d551298568c…).
10. **Errors.**
    * e_F: centred RMS on the 151 nodes of [−1.5, 1.5].
    * e_F′: function-space RMS with the hard within-bin floor 0.0323.
    * e_ξ: L² against u = 1/3.6 of the binned KDE (Neumann images, h = 0.1) of `hist_inst`.
    * Window [0.2, 40].
11. **Reproduced statistics.** Table 1 arm quartiles of Ī_F and e_F(T) reproduced exactly (relative deviation 0).
    Family-1 median G reproduced to < 2 × 10⁻¹¹: Diffusion −0.366 (31/32), Linear −0.350 (32/32), FR −0.322 (32/32),
    SMC-FR −0.458 (32/32), all better.
12. **Caveats.**
    * **ABF-SMC-FR ESS violations**: the genealogy-window ESS fraction drops below the 0.15 guard on 32/32 seeds
      (minimum 0.028). The same happens for Diffusion on 8/32 seeds (minimum 0.111) and FR on 1/32 (0.148)
      (`summaries/per_seed.json → ess_win_min`). Its gateway curves are valid records of what the method did, but
      its weights were degenerate for part of the run.
    * The first save is t = 0.004, not 0.
    * Selection acts from the first opportunity, so the arms differ from t = 0.004. They are numerically
      indistinguishable up to t0 = 0.2.
    * The gateway is a constructed toy.

---

## 2. B2 three-well bi-channel (negative control) — `b2_*.csv`, `figures/b2`

1. **Purpose.** The campaign's negative control (`docs/paper_campaign/RESULTS.md`): the UROPS energetic-metastability
   toy (2-D, ξ = x, β = 4), preregistered 2026-10-20.
2. **Runs.** `results/paper_campaign/prod/b2/{abf, laplacian_m0.000488281_s0.1, linear_m0.25_s2.25, fr_m0.125_s0.88,
   smc_m0.138809_s0.1}/s<seed>.npz`, 160 files.
3. **Job.** PBS 26479307, as B1. Records at cb169dc5. Engine `src/threewell_numba.py`, sha256 ff7c16aad366….
4. **Seeds.** 32 paired, 9910000–9910031.
5. **Configuration.**
   * N = 1000.
   * EM at h = 0.002, T = 200; save every 0.5, 401 saves from t = 0.
   * β = 4, 120 bins on [−3, 3] (Neumann), init `mixed`.
   * Source: `deliverables/UROPS_2026/metastability/FROZEN.json` + `stage4_run_config.json` (preregistered
     2026-10-20).
6. **ABF.** P0 histogram, the walker's own pre-move bin, no ramp.
7. **Selection.**
   * Schedule: every 0.01 (5 steps) from t = 0, rate ramp τ = 20, never stopped.
   * Score clip 2; max event fraction 0.02.
   * Frozen knobs:
     * Diffusion: η = 0.1, γ = 0.2, Laplacian scale 0.00178;
     * Linear: η = 2.25, γ = 0.0999;
     * FR: η = 0.88, γ = 0.0278;
     * SMC-FR: γ = 0.0278, 30 bins.
8. **Reference.** y-quadrature (`src/threewell_numba.reference`), computed in memory. There is no file, hence no
   sha256.
9. **Errors.**
   * e_F: centred domain RMS on [−2.5, 2.5].
   * e_F′: domain RMS of Γ − F′_ref including the piecewise-constant floor 0.139.
   * e_ξ: L² against u = 1/6 of the binned KDE (Neumann images, h = 0.1) of `hist_inst`.
   * Window [0, 200].
10. **Reproduced statistics.** Quartiles exact. Median G: Diffusion +0.012 (9/32), Linear +0.054 (3/32), FR +0.032
    (4/32), SMC-FR +0.072 (0/32), all worse, as Table 1.
11. **Caveats.**
    * Negative control: the "worse" verdicts are the expected outcome.
    * ABF-Diffusion's frozen scale (0.0018) makes it almost ABF.

---

## 3. B3 ethane in rigid all-silica LTA, 150 K — `lta_*.csv`, `figures/lta`

1. **Purpose.** Cage-to-cage translocation of ethane, a molecular CPU benchmark with an exact reference.
2. **Runs.** `results/paper_campaign/prod/lta/{abf, laplacian_m4_s1.18, linear_m8_s1.18, fr_m8_s1.18,
   smc_m15.9689_s0.1}/s<seed>.npz`, 160 files.
3. **Job.** PBS 26479307. Records at cb169dc5. Engine `src/lta_ladder_numba.py`, sha256 3e0a37e33782….
4. **Seeds.** 32 paired, 9920000–9920031.
5. **Configuration.**
   * N = 1024.
   * EM at h = 2 × 10⁻⁴, 300 000 steps (T = 60).
   * 180 bins on the circle.
   * ABF warm-up ramp 20 000 steps (t ≤ 4); estimator burn-in 20 000 steps.
   * Save grid: `budget_save_grid` ∪ {t = 4}, 225 saves from t = 0.006.
   * Source: `configs/equal_budget_v2/lta_150K_production.json` (frozen 2026-10-10).
6. **Selection.**
   * Schedule: from step 20 000 (t = 4), every 5 steps, never stopped.
   * Score clip 2; max event fraction 0.02; force clip 60; deposit clip 480; genealogy window 4 t.u.
   * Frozen knobs:
     * Diffusion: rate 0.2, bandwidth 1.18, Laplacian scale 7.98;
     * Linear: rate 3.19, bandwidth 1.18;
     * FR: rate 3.19, bandwidth 1.18;
     * SMC-FR: rate 3.19, 45 bins.
7. **Reference.** Exact Metropolis MC at 150 K, `results/equal_budget_v2/references/lta_T150_reference.npz` (sha256
   ebfc205152a8…), via `eqb_metrics.LTAScorer`.
8. **Errors.**
   * e_F: RMS over the 180 bins after removing the mean difference.
   * e_F′: RMS of Γ − γ_ref.
   * e_ξ: L² against u = 1/(2π) of the binned KDE (periodic images, h = 0.1 rad) of `hist_inst` (float64 counts
     summing to N).
   * Window [4, 60].
9. **Reproduced statistics.** Quartiles exact. Median G: Diffusion −0.714, Linear −0.780, FR −0.789, SMC-FR −0.737,
   all 32/32 better.
10. **Caveats.**
    * Panel (c) is a KDE (h = 0.1 rad, the same for every arm), as in UROPS; from 2026-12-13 to 2026-12-17 it was the
      raw histogram (now `exi_hist`).
    * The t = 4 spike is the estimator switch (FIGURE_DATA.md).
    * ABF-SMC-FR's genealogy-window ESS falls below 0.15 on 15/32 seeds (minimum 0.088).

---

## 4–6. Alanine dipeptide (B4 ξ = φ, B5 ξ = ψ, B6 ξ = (φ, ψ)) — `alanine_{phi,psi,2d}_*.csv`

1. **Purpose.** A molecular benchmark on GPU with a high-quality MBAR reference. B4 is the 1-D target, B5 a 1-D CV
   that hides the slow φ transition, and B6 the 2-D estimate.
2. **Runs.** `results/paper_campaign/alanine/prod_<cv>_b<k>_<arm>/raw/*.npz`.
   * 1-D: two batch files of 16 seeds per arm (k = 0, 1), 12 files per CV.
   * 2-D: four batch files of 8 seeds (k = 0–3), 24 files.
   * Arms: abf, laplacian, linear, fr, smc (main); abf_w10 (supplementary, see below).
3. **Jobs.**
   * Production workers `ala_queue.sh` **26479313–26479328**: 1-D 8 gdev + 1 g1; 2-D 6 gdev + 1 g2.
   * Extra ψ workers **26480112–26480114**.
   * Last stage done 15:00 SGT; audits passed against freeze 2cbc77e7; collected 15:04 SGT (docs/experiments.md).
4. **Commits.** The records' `.git` reads are, per block:
   * φ: cb169dc5 / 3271fd9f / 2f624382;
   * ψ: 2f624382 / 0aacd6c0 / 7bd91862;
   * 2-D: cb169dc5 / 2f624382 / 573988d1 / 7bd91862.

   The main tree's HEAD moved while workers claimed stages. Engine parameter hash 6ffd00dc241f in every file;
   float64 on CUDA. Per-batch config hashes are in the meta. They hash the simulation config only (`config_hash()`
   of `Ala1DSimConfig`); the method is a separate argument of the sampler. So φ FR and SMC-FR, whose frozen knobs
   equal the defaults, share ABF's hash.
5. **Seeds.** 32 paired per CV: φ 9930000–31, ψ 9931000–31, 2-D 9932000–31.
6. **Configuration.**
   * N = 2048.
   * BAOAB at dt = 1 fs, γ = 1 ps⁻¹, 300 K, 100 000 steps (100 ps); save every 1 ps, 101 saves from t = 0.
   * Init: C7eq ensemble after 20 ps of equilibration.
   * Engines: `alanine.core1d_ala` (1-D) and `alanine.core2d_ala` (2-D).
7. **ABF.**
   * Adaptive-box histogram estimator on 97 bins (97² cells): levels 4, trust threshold 800 samples (bins below it
     contribute zero force), force clip 200.
   * Bias ramp 5000 steps = 5 ps for every method (supplementary ABF-w10: 10 000 steps = 10 ps,
     `benchmarks.json → alanine.strong_abf`).
   * 1-D: periodic projection of the applied force. 2-D: Poisson projection every 50 steps.
8. **Selection.**
   * Schedule: every 500 steps = 0.5 ps from t = 0 (`fr_start_steps` 0), never stopped (`fr_stop_steps` 0).
   * Max event fraction 0.05; lineage reset 6000 steps; image-kernel KDE.
   * Frozen knobs:
     * φ: Diffusion rate 0.05, bandwidth 0.67, scale 1.24; Linear rate 0.0619, bandwidth 0.67; FR rate 0.05,
       bandwidth 0.15; SMC-FR rate 0.05, 24 bins.
     * ψ: Diffusion rate 0.05, bandwidth 1.18, scale 0.248; Linear rate 0.00625, bandwidth 0.15; FR rate 0.00774,
       bandwidth 0.67; SMC-FR rate 0.00774.
     * 2-D: Diffusion rate 0.05, bandwidth 1.18, scale 0.496; Linear rate 0.198, bandwidth 1.18; FR rate 0.0248,
       bandwidth 1.18; SMC-FR rate 0.0248, 12 × 12 bins. The 2-D records do not carry the bandwidth or scale in their
       meta, so these values come from `results/paper_campaign/calibration/frozen.json`, the source of every frozen
       knob and identical to the overrides in `configs/paper_campaign/alanine_prod_2d.yaml`.
     * `meta/<bench>.json → frozen_selection` lists, for every benchmark, the frozen.json entry (rung, knobs) and the
       effective engine knobs.
9. **Reference.**
   * F: 2-D umbrella / MBAR, `results/alanine/reference/reference.npz` (sha256 1615eb28a49b…); 1-D is its marginal.
   * Mean force: `results/paper_campaign/alanine/reference/mean_force_ref.npz` (sha256 b5fb911ae27a…), from
     frozen-bias runs.
   * e_F floors: 1-D from `deliverables/UROPS_2026_Alanine_CV/data/reference/reference_1d.json`. Its F, equilibrium
     weight and mask equal the campaign reference to 1e−15 (checked). 2-D: recomputed from `reference_F2_se_kJ.csv`,
     whose F2 also equals the reference (checked).
10. **Errors.**
    * e_F: aligned L² with the equilibrium weight on the 8 kT mask (preregistered); e_F^u with uniform weight is
      supplementary.
    * e_F′: 1-D bin mean force, centred, against the reference mean force; 2-D spectral gradient of the PMF, vector
      RMS. Both use the equilibrium weight.
    * e_ξ: L² against uniform of the binned KDE (periodic images, h = 0.15 rad; on the torus the product kernel) of
      `marg_hist` × N (integer counts, checked). For B4 FR (selection bandwidth 0.15) this is the arm's own selection
      estimator.
    * Window [1, 100] ps.
11. **Reproduced statistics.** Quartiles exact for all five methods. Median G:
    * B4: Diffusion −0.145, Linear −0.139, FR −0.140, SMC-FR −0.147, all 32/32 better.
    * B5: all four unresolved (|G| ≤ 0.0006; 13–17 wins).
    * B6: Linear −0.022 (29/32, better); Diffusion, FR and SMC-FR unresolved.
12. **Caveats.**
    * **B4 weighting reversal**: the preregistered equilibrium-weighted e_F favours the selection arms (0.21 against
      0.31 kJ/mol at T). The uniform-weight e_F^u favours ABF (0.33 against 0.40–0.41). The ranking depends on where
      the error is weighted (supplementary figure).
    * **B5 hidden coordinate**: ψ does not drive the φ transition. e_F stalls at 2.15 kJ/mol in every arm, and only
      8.3–8.6 % of walkers reach φ > 0 by 100 ps. B5 tests the CV, not the methods.
    * The B6 2-D bootstrap npz is not on disk, so the 2-D e_F floor is the RMS s.e. form (0.559), not the
      median-of-replicates form used for 1-D. B6 ends at or just below it.
    * Hardware: NVIDIA A100-SXM4-40GB. Only Experiment II makes wall-clock statements.

---

## 7. Supplementary: B2 left-well start — `data_supplementary/b2_leftwell_*.csv`, `figures/supplementary/b2_leftwell`

* Runs: `results/paper_campaign/prod/b2_leftwell/<cell>/s<seed>.npz` (80 files), the same cells as B2, PBS 26479307,
  commit cb169dc5.
* **16 seeds**, 9915000–9915015.
* Every knob is as B2 except `init = left_well` (`make_jobs.py`; `benchmarks.json → b2.sensitivity_init`).
* Reproduced (not in family 1): median G Diffusion +0.023, Linear +0.010, FR +0.063, SMC-FR +0.169 (0–2 wins of 16).
  The direction matches the primary B2 block.

## 8. Supplementary: B3 with the R2 online stop — `data_supplementary/lta_r2_*.csv`, `figures/supplementary/lta_r2`

* Runs: `results/paper_campaign/prod/lta_r2/<cell>/s<seed>.npz` (128 files), the same cells as B3. The ABF columns
  are the primary-block ABF on the same seeds (`prod/lta/abf`). PBS 26479307, commit cb169dc5.
* Selection stops per seed under the accepted reference-free R2 occupancy controller (`cells.R2_SPEC`, unchanged from
  `configs/adaptive_fr/jobs_R2C3.json`). Stop times, median [range]: SMC-FR 7.9 [5.0, 11.0], FR 11.5 [11.0, 13.0],
  Linear 12.0 [11.5, 12.5], Diffusion 14.5 [13.5, 15.5] (`meta/_export/lta_r2.json → r2_t_stop`).
* Ī_F and e_F(T) quartiles reproduce `table1.json → arms` exactly. SMC-FR's genealogy-window ESS falls below 0.15 on
  16/32 seeds.

---

## 8b. Supplementary: strong-ABF configuration ABF-w10 (alanine) — `*_abf_w10.*`

SUPPLEMENTARY: strong-ABF configuration ABF-w10 (secondary, descriptive; an ABF hyperparameter, not a method; every
selection method uses the 5 ps ramp, so a comparison with ABF-w10 changes two things at once).

* Runs: `results/paper_campaign/alanine/prod_<cv>_b<k>_abf_w10/raw/*.npz` (2 files per 1-D CV, 4 for 2-D), the same
  production jobs, seeds, N and engine as the five methods; method `abf` with `abf_warmup_steps` 10 000.
* Files: `data_supplementary/alanine_{phi,psi,2d}_<metric>_abf_w10.csv` (eF, eFp, exi, eF_u, tv, phi_pos),
  `per_seed_supplementary/` (same names), `meta/supplementary/alanine_*_abf_w10.json` (configuration incl.
  `strong_abf`, schedule with the 10 ps ramp end, provenance, reproduced statistics, checkpoints, crossings),
  `figures/supplementary/alanine_*_with_abf_w10` (the main panels with ABF-w10 added, grey dashed).
* Reproduced: its Ī_F and e_F(T) quartiles equal `table1.json → arms`, and its five preregistered secondary
  comparisons per CV (`table1.json → secondary`, blocks `alanine_*_vs_w10`: ABF-w10 vs ABF and each selection method
  vs ABF-w10) are recomputed from the per-seed CSVs: median G and wins exact. B4: ABF-w10 vs ABF −0.039 (27/32);
  selection vs ABF-w10 −0.106 to −0.119 (31–32/32). B5: within ±0.002. B6: ABF-w10 vs ABF +0.073 (0/32); selection
  vs ABF-w10 −0.069 to −0.087 (32/32). Descriptive, no test.
* Experiment II: `wallclock/{data,per_seed}_supplementary/alanine_phi_*_abf_w10.csv`,
  `wallclock/meta/supplementary/alanine_phi_abf_w10.json` (with the full W* record) and
  `wallclock/figures/supplementary/alanine_phi_with_abf_w10`; fixed view N = 2048, best allocation N = 128; the same
  confirmation jobs and hardware as below; medians equal Figure 5's ABF-w10 curves (validated).

---

## 9. Experiment II wall-clock curves — `wallclock/`

| system | records (main tree) | jobs | seeds | hardware |
|---|---|---|---|---|
| gateway | `results/paper_campaign/wallclock/cpu/gateway/confirm` (both views; record ids `main\|gateway\|confirm\|<arm>_N<N>_t<threads>_{fixed,chosen}\|s<seed>\|r<k>`) | bench 26480155, fixed 26480156 (W* = 29 s), pilot 26480157, confirmation **26480860**, law check 26480861 | 9941300–31 | AMD EPYC 7713; fixed view 16 pinned cores, best allocation 8 pinned cores |
| lta | `results/paper_campaign/wallclock/cpu/lta/confirm` (both views) | bench 26480158, fixed 26480159 (W* = 43 s), pilot 26480160, confirmation **26482414** (16:00:32–16:47:53 SGT), law check 26482415 | 9942300–31 | AMD EPYC 7713, 16 pinned cores |
| alanine_phi | `results/paper_campaign/wallclock/alanine/confirm` (`wc_alanine._records`; ids `confirm/<arm>_N<N>_{fixed,chosen}/s<seed>`) | bench 26480161, pilot 26480162–69, confirmation **26483116–26483131** (16 gdev parts, 16:15–19:31 SGT, all exit 0; 192 of 192 records, 0 flagged; 10 A100 GPUs on 9 hosts); W* = 400 s (argmin ABF) from `wc_alanine.py w-star` (`confirm/w_star.json`, committed 88ad41cd) | 9940300–15 | NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713 (16-core PBS job) |

* Views follow Figure 5 / Table 4 exactly (`analyze._wc_cpu`; `wc_cpu.by_seed` role rule and `pick_replicate`;
  alanine `wc_alanine._records`, `alloc_view` / `fixed_view`). Best allocations come from the pilot (FIGURE_DATA.md).
* Per-run hardware, thread count and implementation are in `wallclock/meta/<system>.json → views.<view>.arms`.
* The medians of all three systems reproduce Figure 5 (`summaries/wallclock.json`, written by
  `analyze.py --wallclock` at 21:39 SGT from the complete records) to its 6 printed digits.
* W* (the fixed-view cap of Ī_F^wall) comes from the separate `fixed` stage (jobs above); the curves themselves use only
  the confirmation records.
* The alanine export is final: 192 of the 192 planned records, 16 of 16 seeds per arm in both views. The main
  files and figure hold the five methods (160 records); ABF-w10's 32 records are in the supplementary files (§8b).
  The wall grid is computed over every confirmation arm, as for Figure 5, and W* = 400 s (argmin ABF) is unchanged.
