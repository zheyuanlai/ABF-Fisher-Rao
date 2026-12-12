# Paper campaign, Phase 0: repository audit and benchmark-by-method inventory

*2026-12-13, NSCC ASPIRE 2A login node, branch `paper-campaign-20261213` (from `main` at 1b98401a). Written before
any new code or run of the campaign. The campaign specification is the user's brief of 2026-12-13 ("Final numerical
experiment campaign for ABF with marginal Fisher–Rao selection"). This file records what exists; the design that
follows from it is `EXPERIMENT_PLAN.md`.*

Method names. In this campaign the five methods are called **ABF**, **ABF-Diffusion**, **ABF-Linear**, **ABF-FR**
and **ABF-SMC-FR**. Historical identifiers map as follows: `laplacian` / `lrs_laplacian` = ABF-Diffusion;
`fr` / `fr_uniform` / "birth-death" = ABF-FR; `smc_uniform` / `smc45` / "SMC-WFR" = ABF-SMC-FR.

## 1. Engines and what each supports today

| benchmark | production engine | ABF | Diffusion | Linear | FR (birth-death) | SMC-FR | wall-clock backends |
|---|---|---|---|---|---|---|---|
| B1 gateway | `src/gateway_ladder_numba.py` (CPU numba, 1 thread/run) | yes | yes (`laplacian_scores`, Neumann ghost cells, PR #8) | **no** | yes (accepted law) | **no** (exists only in the separate engine `src/gateway_smc_numba.py`, whose BD arm shares one RNG stream with the Langevin noise) | `src/parallel/gateway_parallel.py` (C/OpenMP, abf/fr only); `src/gpu/gateway_gpu.py` (A100, abf/fr only) |
| B2 three-well, bi-channel (§5) | `deliverables/UROPS_2026/scripts/meta_engine.py` (CPU numba; to be promoted to `src/`) | yes | **no** | **no** | yes (uniform target, LTA-style law) | **no** | none (CPU toy; not a wall-clock case) |
| B3 LTA 150 K | `src/lta_ladder_numba.py` (CPU numba) | yes | yes (`_laplacian_score`, periodic, PR #8) | **no** | yes (+ R2 online stop) | **no** | `src/parallel/lta_parallel.py` (numba parallel, fr path only); `src/gpu/lta_gpu.py` (A100) |
| B4 alanine ξ = φ | `src/alanine/core1d_ala.py` (torch, A100) | yes | **no** | **no** | yes (`fr_uniform`) | yes (`smc_uniform`, 24 bins) | same engine, one seed per process (`scripts/nscc_a100_alanine/`) |
| B5 alanine ξ = ψ | `src/alanine/core1d_ala.py` | yes | **no** | **no** | yes | yes | — |
| B6 alanine ξ = (φ, ψ) | `src/alanine/core2d_ala.py` (torch) | yes | **no** | **no** | yes | yes (12 × 12 cells) | — |

Common properties that the new methods must preserve, per engine:

* **Gateway.** Overdamped Euler–Maruyama, h = 2.5e-5, x reflected into [−1.8, 1.8]. Step order: deposit at the
  pre-move state → move → selection on the post-move positions every 160 steps (0.004 t.u.), rate ramp
  g(t) = γ(1 − e^{−t/4}). FR score: reflected binned KDE (181-node grid, η = 0.1), S = log p̂ − log u − KL(p̂‖u),
  **clipped at ±3 but not empirically recentred** (the accepted law); the Laplacian score is empirically centred,
  clipped, recentred (3 passes). Pool law `fr_resample` (independent death / clone candidates, cap
  max(1, ⌊0.08 N⌋)). Langevin noise: numba MT19937 seeded from (seed, N), used for nothing else; selection
  uniforms: PCG64(SeedSequence([seed, N, 1])) in fixed blocks per opportunity, so arms of one (seed, N) share the
  noise slot by slot and the run is bitwise reproducible per compile target.
* **LTA.** Overdamped EM, h = 2e-4, 300 000 steps; CV φ = periodic angle of x_COM along the cage axis; ABF warm-up
  20 000 steps, estimator burn-in 20 000, selection from step 20 000 every 5 steps. FR: wrapped KDE (0.10 rad, 180
  bins), raw = log p̂ − log u − KL, centred, 3 × (clip ±2, recentre); death prob 1 − exp(−γ s₊ τ), cap
  max(1, ⌊0.02 N⌋), sources ∝ s₋; three PCG64 streams (IC, noise, selection) from SeedSequence([seed, N, T]).
  Optional R2 online stop (`src/eri/fr_controller.py`, reference-free).
* **Alanine.** BAOAB 1 fs, γ = 1 ps⁻¹, 300 K, histogram ABF (97 bins/angle, adaptive box, c_min 800, periodic
  projection in 1-D, Poisson projection in 2-D), ramp 5 ps. Selection every 500 steps from 0.5 ps: wrapped KDE
  0.15 rad on the 97-bin grid, raw = log p̂(z) − log u − KL, `_recentered_clipped_score` (centre, 3 × clip ±2 and
  recentre), death prob 1 − exp(−γ s₊ τ), at most ⌊0.05 N⌋ deaths (largest scores kept), sources ∝ s₋, the clone
  takes the parent's position and cached force and **fresh Maxwell momenta**. SMC: w ∝ H^{α−1},
  α = exp(−γτ), grouped systematic resampling, same clone convention, no KDE / clip / cap. R seeds are batched in
  one process (one Langevin generator per batch, one selection generator per seed); the GPU engine is not
  bitwise reproducible across processes (pairing is by seed, initial ensemble and noise seed).

## 2. References

| benchmark | free-energy reference | mean-force reference | on NSCC? |
|---|---|---|---|
| B1 gateway | analytic F(x) = H(x²−1)² + β⁻¹ log ω(x), ω(x) = 1 + 31 exp(−x²/(2·0.1²)); scored on [−1.5, 1.5] (151 nodes, uniform weight) | analytic F′ (bin sub-grid average; zero-noise floor 0.0323 of e_F′) | yes (`results/equal_budget_v2/references/gateway_reference.npz`, tracked) |
| B3 LTA 150 K | exact Metropolis-MC Gibbs reference (fine-bin WHAM, 180 bins) | conditional mean force per bin, group jackknife | yes (`lta_T150_reference.npz`, tracked; validated against the sweep protocol, F RMS 0.013 kJ/mol) |
| B4–B6 alanine | independent MBAR 2-D reference (97 × 97, 8 kT mask); 1-D references = its marginals | **exact-bias ("oracle") runs** `phi_oracle_c7eq` [20, 100] ps (16 seeds), `psi_oracle_eq` [5, 50] ps (4 seeds), 2-D: late window of three runs `hA_c800_w1`, `hu02_t5`, `hu02_t20` | F: yes (`results/alanine/reference/reference.npz`, rebuilt from the tracked CSV on 2026-12-09, physics hash checked). **Mean force: NO** — the raw oracle runs were made on another machine and are not on NSCC; they must be regenerated (reference construction, not a competing method) |

## 3. Historical raw data on NSCC and reusability

| data | where | reusable as a campaign arm? |
|---|---|---|
| Gateway ABF / FR / Laplacian(0.01), K512 and K2048, seeds 8100–8131 | `results/laplacian_baselines/raw/gateway/` (NSCC re-runs, 2026-10-31) | **No.** Seeds 8100–8131 were used to design and compare earlier studies; the new arms need fresh seeds, the new conditional-variance recorder and identical code for all five methods. Used only as a regression anchor (the extended engine must reproduce these ABF / FR / Laplacian runs bitwise). |
| LTA 150 K ABF / FR(R2) / Laplacian(R2), seeds 1420000–15; exploratory Laplacian bandwidth ladder (seeds 1963000+) | `results/laplacian_baselines/raw/` and `.../explore*` | **No** (same reasons; R2 schedule). The exploratory ladder informs the diffusion calibration grid (§4). |
| Alanine Stage C ABF / FR / SMC (seeds 100–131) and their exploratory ladders | **not on NSCC** (summaries only, `results/alanine_burnin/analysis`, `results/alanine_smc_wfr/analysis`) | **No** (raw absent; GPU runs are not bitwise reproducible). Summaries inform calibration anchors. |
| Alanine φ ABF / FR 16-seed runs of the marginal study (seeds 100–115, 2026-12-09) | `results/alanine_marginal/{L_abf,L_fr,...}/raw` | **No** as arms (old seeds). Used to validate the alanine thresholds and the ABF-only error trajectory (§4). |
| A100 alanine wall-clock records (ABF / FR / SMC, N 1–8192, seeds 662000–7) | `results/nscc_a100_alanine/` | No (three methods only); the pipeline (`scripts/nscc_a100_alanine/`) is reused and extended to five methods. |
| Gateway / LTA A100 + EPYC 7713 wall-clock study | `results/nscc_a100/` | No; its throughput tables inform the allocation pilot. |

Rule applied: no historical run enters a campaign comparison table. Every production arm is re-run with the campaign
code on fresh seeds.

## 4. Historical evidence that shapes calibration (read, not re-used)

* **Diffusion (LRS Laplacian), PR #8, 8 cells.** At FR's bandwidth (0.1 rad / 0.1 x-units) the curvature score is
  98.5–99.8 % finite-population noise and the arm is indistinguishable from ABF at every predeclared scale
  (0.003–0.3). Exploratory wider bandwidths at LTA (8 fresh seeds, tuned on the scored seeds): 150 K best at
  bandwidth 0.8–1.2 rad, scale 10–30 (beats FR by 33–44 % on e_F(T)); 80 K best (0.8, 1) still +21 % behind FR.
  Both ladders turned over inside the explored range. **The linearised matching scale a = 1/λ₁ is 1.31 (gateway,
  Neumann on [−1.8, 1.8]) and 1 rad² (every periodic CV)**, two orders of magnitude above the historical frozen
  0.01; with Gaussian smoothing of bandwidth σ the first mode is attenuated by exp(−σ²k²/2), so the historical best
  LTA scales correspond to 5–15 × the linearised match.
* **FR rate (alanine φ).** 0.02 / 0.05 / 0.10 ps⁻¹: interior optimum at 0.05 for both BD and SMC (16 seeds);
  uniform-weight penalty grows with the rate (+1 %, +9 %, +32 %).
* **SMC cells.** Gateway 18–90 bins equivalent, 180 worse; alanine 12–48 bins and 12² vs 24² equivalent. No SMC data
  for LTA.
* **Alanine weighting.** φ: equilibrium-weighted I_F −13 % (32/32) but uniform-weighted +9 % (0/32), the loss in the
  C7ax island / 120° barrier; ψ: neutral on F(ψ), hidden φ > 0 mass −28 %; (φ, ψ): neutral, e_F(100) at the 2-D
  reference noise floor (0.54 vs 0.56 kJ/mol).
* **Alanine wall-clock (A100, 2026-12-10).** Equal N: FR / SMC reach mid / strict accuracy in 49–68 % of ABF's
  time; best rung per method: tie (ABF's best rung N = 16). Step cost host-bound up to N ≈ 1024 (3.3–3.8 ms). Mid
  threshold 0.5 kJ/mol; reference noise floor of the equilibrium-weighted metric 0.20 kJ/mol.
* **Gateway / LTA wall-clock.** Fixed N on CPU: FR 0.35–0.52 of ABF to mid accuracy. Best allocation: LTA 150 K on
  the A100 FR 0.72 [0.64, 0.83] (Holm-significant); gateway unresolved (best arms N 32 on 4 EPYC 7713 cores); the
  older EPYC 9554 CPU study is exploratory for the gateway (V-B4 FAIL) and unresolved for LTA.
* **Equal force-evaluation budget.** The best ABF allocation (few long replicas) has not been beaten by FR on
  gateway or LTA (`docs/equal_budget/FINAL_RESULTS.md`).

## 5. B2: three-well, bi-channel benchmark

**Identified; not blocked.** The intended model is the Metzner–Schütte–Vanden-Eijnden three-hole potential
(the repository never uses that name; it calls it the "Case I metastability" double well with an upper sub-basin,
"two-well soft barrier", `TripleWellPotential` or "Gaussian-quartic multiwell"):

V(x, y) = 3 e^{−x²}(e^{−(y−1/3)²} − e^{−(y−5/3)²}) − 5 e^{−y²}(e^{−(x−1)²} + e^{−(x+1)²}) + 0.2 x⁴ + 0.2 (y−1/3)⁴,

`src/abffr/potentials.py:26-33` (gradient `:36-59`), with identical copies in `ABF-FR-Metastability.ipynb`
(Example 1), `eABF.ipynb` and `deliverables/UROPS_2026/scripts/meta_engine.py` (tested to 1e-12 against
`potentials.py`). Stationary points (Newton iteration from a 41 × 41 grid of starts, recomputed and checked by Hessian eigenvalues on 2026-12-13; not stated in the repository):
deep minima (±1.048, −0.042), V = −3.995; shallow minimum (0, 1.537), V = −2.172; lower-channel saddle (0, −0.316),
V = −1.385; upper-channel saddles (±0.617, 1.103), V = −1.647; maximum (0, 0.519), V = −0.715. Three wells, two channels; both channels cross x = 0
at different y, so the channel is hidden from ξ = x.

Two earlier studies used it:

| study | engine | settings | outcome |
|---|---|---|---|
| archived "Case I" (`report/sections/04_case_metastability.tex`, `results/two_dim_xi_x/`) | `src/abffr` (torch GPU / numpy CPU), smoothed binned ABF | β 4, N 1000, dt 2e-3, 100 000 steps, box [−3, 3] × [−2.5, 3.5] reflecting, "mixed" start, eval [−2.5, 2.5]; FR hyperparameters picked on the 5 scored seeds | exploratory, "ABF-sufficient" (`CLOSURE_v1.md`); not evidence |
| **UROPS 2026 preregistered rerun** (`deliverables/UROPS_2026/metastability/`) | `deliverables/UROPS_2026/scripts/meta_engine.py` (CPU numba; P0 histogram ABF as the gateway engine; Langevin MT19937 stream separate from the PCG64 selection stream) | same model, box, β, N, "mixed" start; **h = 2e-3 passed a frozen gate against exact MALA** (Var(y\|x) rel. RMS 0.99 %, D(F′) 0.0071, D(F) 0.0034); **nb = 120** by a frozen ABF-only rule; reference by y-quadrature (6001 × 2001, checked at 4001 y nodes); FR uniform, η 0.1, clip 2, every 0.01 t.u., cap 2 %, ramp τ 20, γ 0.2 by a safety-only ladder | **FR_HARMFUL**: I_F +51.9 % [+40.2, +60.7], 0/32; e_F(T) +334 %, 0/32 (seeds 910000–031). Error localised at the barrier bins x ≈ ±0.3, where the y-conditional is bimodal; gate share in the upper sub-basin ABF 0.65, FR 0.60, exact 0.62 |

Raw data of both studies are not on NSCC. Neither engine has Laplacian, linear or SMC selection. The campaign
promotes `meta_engine.py` (unchanged copy kept) into `src/` with the five methods and adds channel-population and
conditional-y diagnostics. The "mixed" start (half the walkers in [−2.4, −0.6] × [−1.9, −0.1], half in
[0.6, 2.4] × [1.1, 2.9]) is the archived protocol; it puts an excess of walkers in the upper region at t = 0, and the
rerun found ABF carrying that excess to the end. It is kept unchanged (it was fixed before any FR result), and the
plan records it as a known property of the benchmark.

## 6. Compute resources actually accessible (checked 2026-12-13)

* NSCC ASPIRE 2A, project `personal-e1297740`. CPU nodes 2 × AMD EPYC 7713 (128 cores, 8-core CCDs); queues
  `normal` → q1–q6 / qlong; `qdev` (≤ 2 h, queue-wide ncpus cap). GPU nodes: A100-SXM4-40GB + EPYC 7713 host;
  `gdev` (≤ 2 h, capped at 16 GPUs in use) and g1 (1 GPU, > 2 h). One running job per GPU queue per user; another
  project of the same account often holds g1/g2/g3. No jobs of this account were running at the start.
* Envs on scratch, both import cleanly today: `ltafl` (numpy 2.5.4, numba 0.68.0, scipy 1.18.1, torch 2.15 CPU) for
  the numba engines; `deca26` (numpy 2.2.6, torch 2.6.0+cu124, OpenMM 8.3.1; no numba) for alanine. Rebuild
  scripts: `scripts/lta_loading/setup_env.sh`, `scripts/deca_fr_2026/setup_env.sh`.
* Compute nodes have no git: every job records the commit hash from `.git` directly.

## 7. Addendum (2026-12-13, before any implementation): wide-bandwidth KDE kernels are defective

Every historical KDE kernel is fine at its own bandwidth (0.1–0.15) but not at the 0.5–2 CV-unit bandwidths that
a curvature (diffusion) score needs:

* periodic engines (`alkanes.periodic.wrapped_gaussian_kernel_matrix`, `lta_ladder_numba.kde_matrix`) use ONE image,
  exp(−½ (circdist/σ)²), which has a derivative jump at the antipode;
* the gateway (`gaussian_kernel_np` + `kde_density`) truncates at 4σ and reflects once at each wall.

Measured on a 180-bin circle (counts of N = 1024 walkers from p ∝ 1 + 0.3 cos z, 400 draws; Laplacian score
−p̂″/p̂):

| σ (rad) | noise fraction, single image | noise fraction, image sum | first-mode amplitude, single / image sum / exact (ε = 0.1) |
|---|---|---|---|
| 0.4 | 0.750 | 0.741 | 0.0929 / 0.0929 / 0.0923 |
| 0.8 | 0.138 | 0.139 | 0.0729 / 0.0729 / 0.0726 |
| 1.2 | 0.078 | 0.050 | 0.0500 / 0.0488 / 0.0487 |
| 2.0 | 0.462 | 0.041 | 0.0227 / 0.0135 / 0.0135 |

So the historical exploratory LTA ladder (whose 2.0 rad rung was worse than 1.2 rad) was partly measuring the kernel.
The campaign adds an opt-in image-summed kernel (wrapped Gaussian on circles and tori, Neumann heat kernel on the
reflecting intervals) and uses it for every KDE-based arm; the historical kernels stay the default.

Also found: the old 2-D alanine mean-force reference pooled the late windows of `hA_c800_w1` (ABF) and `hu02_t5`,
`hu02_t20`, which are **uniform-FR runs** (`configs/alanine_histogram/alanine.yaml`). It is rebuilt method-neutrally
(`EXPERIMENT_PLAN.md` §2).
