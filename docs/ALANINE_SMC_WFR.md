# Alanine dipeptide: ABF vs ABF + birth-death Fisher-Rao vs ABF + SMC-WFR for ξ = φ, ψ and (φ, ψ)

*2026-12-04/05. Design frozen in `configs/alanine_smc_wfr/prereg.json` (commit e41b0e8b) before any SMC run.
Engines `src/alanine/core1d_ala.py` and `src/alanine/core2d_ala.py` (method `smc_uniform`), tests
`tests/test_alanine_smc_wfr.py`, stage configs `configs/alanine_smc_wfr/`, queue worker
`scripts/alanine_smc_wfr/run_queue.sh`, analyzer `scripts/analyze_alanine_smc_wfr.py`, outputs under
`results/alanine_smc_wfr/analysis/` (`SCOREBOARD.md`, `summary.json`, `RECORDER.md`, five figures). Two
additions of 2026-12-05 change no earlier number: §4.5, a rescoring of the same runs with uniform weight (not
preregistered), and §4.6, one further SMC-WFR run with event recorders (rules frozen in
`configs/alanine_smc_wfr/prereg_recorder.json`, commit 17def0d6, before the run).*

## 1. Result

The sequential Monte Carlo approximation of the Fisher-Rao step (SMC-WFR: weights from the exact Fisher-Rao
solution on a histogram, then systematic resampling) reproduces the accepted birth-death scheme on alanine
dipeptide for all three collective variables. 32 paired seeds, 2048 walkers, 100 ps; I_F is the
equilibrium-weighted free-energy error integrated over [1, 100] ps; brackets are BCa 95 % intervals of the
per-seed paired change.

| ξ | birth-death vs ABF: ΔI_F | SMC-WFR vs ABF: ΔI_F | SMC-WFR vs birth-death: ΔI_F | verdict of both schemes vs ABF |
|---|---|---|---|---|
| φ | −13.0 % [−14.9, −11.8], 32/32 | −13.4 % [−15.5, −12.2], 32/32 | −1.3 % [−2.6, +0.5] | safe accelerator |
| ψ | +0.3 % [+0.2, +0.6] | +0.3 % [+0.2, +0.4] | −0.1 % [−0.2, +0.0] | neutral |
| (φ, ψ) | −0.0 % [−0.8, +0.8] | −0.2 % [−1.8, +0.4] | −0.1 % [−1.0, +0.5] | neutral |

* **φ.** SMC-WFR accelerates ABF by the same amount as birth-death: −13.4 % on I_F and −27.8 % [−29.7, −26.4] on
  the error at 100 ps, lower on 32 of 32 seeds. Against birth-death it is equivalent under the frozen margin
  (±10 % on I_F, ±25 % at 100 ps).
* **φ, uniform weight (post hoc, §4.5).** The φ gain is a gain where the molecule lives. With equal weight on
  every φ bin both schemes are worse than ABF on 32 of 32 seeds: +9.0 % [+7.0, +10.5] (birth-death) and +9.2 %
  [+8.2, +10.2] (SMC-WFR) integrated, +24.2 % and +26.9 % at 100 ps. Both place the C7ax island about
  0.3 kJ/mol higher than ABF does, further from the reference. The two schemes are equivalent on this metric
  too (+0.9 % [−1.2, +1.8]).
* **φ, mechanism (recorder run, §4.6).** SMC-WFR kills and gives birth where birth-death does. Over 5–30 ps,
  72 % of its deaths are in the C7ax island and 76 % of its births are in C5 and the shoulder (birth-death: 71 %
  and 75 %). Walkers born in C5 carry 71 % of its excess β-ψ samples at the shoulder (birth-death: 72 %). A
  selection step lowered the distance of the walker marginal from uniform in 3036 of 3040 opportunities and
  never raised it; the dynamics between steps gives about three quarters of that back.
* **ψ.** Both schemes are neutral on F(ψ) (the error stays at 2.2 kJ/mol) and both slow the hidden φ coordinate
  by the same amount: the walker mass at φ > 0 at 100 ps is 28.1 % [−31.1, −25.5] below ABF under SMC-WFR and
  28.8 % [−32.5, −24.7] below under birth-death.
* **(φ, ψ).** Both schemes are neutral.
* **Turnover.** At the same Fisher-Rao rate SMC-WFR replaces 11–13 % more walkers than birth-death on every CV.
  The extra events buy no measurable gain.
* **Frozen rule R3 (the SMC approximation reproduces birth-death Fisher-Rao on alanine): met.** The five primary
  predictions held (§5).
* **Selection cells (exploratory, 16 seeds).** The number of cells does not matter: 12, 24 and 48 bins on φ and
  12 × 12 or 24 × 24 cells on (φ, ψ) give the same error. Finer cells only raise the turnover.
* **Rate (exploratory, 16 seeds, φ).** 0.05 ps⁻¹ is the best of three. At 0.02 the gain is −8.3 %
  [−11.2, −6.6]. At 0.10 it is almost gone: −1.4 % [−6.4, −0.6] on I_F, and +5.4 % [−0.2, +7.6] at 100 ps.
  Birth-death had the same optimum.
* **Cost.** 12 runs, 9.5 GPU-hours on two shared GPUs, 0.41 GB of raw output.

## 2. Algorithm

The three arms share the dynamics (BAOAB, 1 fs, friction 1 ps⁻¹, 300 K), the histogram ABF estimator (97 bins
per angle, adaptive box with c_min 800, projected bias, 5 ps ramp), the initial ensemble (2048 walkers in C7eq)
and the Langevin noise stream of each seed. They differ only at the Fisher-Rao opportunities, every 0.5 ps from
0.5 ps on.

**ABF + birth-death** (the accepted law, unchanged). Reflected KDE of the walkers' ξ with bandwidth 0.15 rad;
score s = log(p̂/u) − KL(p̂|u), recentred over the walkers and clipped at ±2; a walker with s > 0 dies with
probability 1 − exp(−0.05 · s · 0.5) and is replaced by a copy of a walker drawn with probability ∝ max(−s, 0);
at most 5 % of the walkers are replaced per opportunity.

**ABF + SMC-WFR** (new). With b_k the selection cell of walker k and H_j the number of walkers in cell j:

1. α = exp(−0.05 · 0.5) = 0.9753;
2. w_k ∝ H_{b_k}^(α−1). This is the exact solution over 0.5 ps of the Fisher-Rao flow
   ∂_t p = −0.05 · p · (log(p/u) − KL(p|u)) towards the uniform law on the occupied cells: the expected new cell
   masses are H_j^α / Σ_i H_i^α;
3. systematic resampling on the walkers ordered by cell, with a random order inside each cell: one uniform number
   places K equally spaced points on the cumulative weights. Every walker gets ⌊K w_k⌋ or ⌈K w_k⌉ copies and
   every cell stays within one walker of its expected population. A walker with at least one copy keeps its slot
   and its momenta; extra copies overwrite the walkers with no copy.

There is no KDE, no score clip and no cap. In both selection arms a clone takes the parent's position and fresh
Maxwell momenta. The two schemes are compared at **the same Fisher-Rao rate (0.05 ps⁻¹) and the same
opportunities, not at matched turnover**.

Selection cells, fixed before the runs: 24 equal bins of 15° for ξ = φ and ξ = ψ, 12 × 12 equal cells of 30° for
ξ = (φ, ψ). These are the cells on which the distance of the walker marginal from uniform has been scored since
the burn-in study. For comparison, a Gaussian KDE of bandwidth 0.15 rad has the sampling noise of a histogram
with cells of 2√π · 0.15 rad = 30.5° per angle.

Engine checks (`tests/test_alanine_smc_wfr.py`, 7 test functions, 9 cases): offspring counts sum to K, every walker gets ⌊K w⌋ or
⌈K w⌉ copies, every cell is within one walker of K H^α / Σ H^α and the counts are unbiased (S1); repeated
selection without dynamics follows m_j(t) ∝ m_j(0)^(α^t) (S2); the new population is the old one with those
multiplicities, survivors keep slot and momenta, children get fresh momenta (S3); in both engines `smc_uniform`
at rate 0 equals ABF bit for bit and the recorders are inert (S4, S5); config hashes of the existing arms are
unchanged (S6). The existing ABF and birth-death arms are bitwise unchanged by the edit (9 CPU reference runs,
1-D and 2-D, compared before and after; the 46 tests of the alanine engines pass).

## 3. Design

System and settings are those of the confirmed Stage C of the burn-in study (`docs/ALANINE_BURNIN.md` §9.2):
Ace-Ala-Nme in vacuum, 300 K, 2048 walkers started in C7eq, 100 ps, saves every 1 ps.

| arm | ξ = φ | ξ = ψ | ξ = (φ, ψ) | status |
|---|---|---|---|---|
| ABF (ramp 5 ps) | `C_phi_abf_w5_A/B` | `C_psi_abf_A/B` | `D2_C_abf_A/B` | existing runs of 2026-12-03 |
| ABF + birth-death, 0.05 ps⁻¹ from 0.5 ps | `C_phi_fr_A/B` | `C_psi_fr_A/B` | `D2_C_fr_A/B` | existing runs of 2026-12-03 |
| ABF + SMC-WFR, 0.05 ps⁻¹ from 0.5 ps | `S_phi_smc_A/B` | `S_psi_smc_A/B` | `D2_S_smc_A/B` | new, 2026-12-04 |

* **Seeds.** Block A = seeds 100–115, block B = seeds 116–131; 32 seeds per arm and CV. The SMC runs read the
  same initial-ensemble caches and the same noise seeds as the existing arms. The analyzer asserts, block by
  block, that the three arms have the same seeds, initial cache and knobs and differ in the method only.
* **Pairing.** By seed. The GPU engine is not bitwise reproducible across processes, so the pairing is
  statistical, as it always was between the ABF and birth-death arms.
* **Metrics** (`docs/ALANINE_BURNIN.md` §5, unchanged). e_F(t): equilibrium-weighted aligned L2 distance of the
  estimated free energy from the reference, in kJ/mol. Primary: I_F = ∫₁¹⁰⁰ e_F dt. Also e_F(100), the
  mean-force error, and the total-variation distance of the walker histogram of ξ from uniform. For ξ = ψ, the
  walker mass at the hidden φ > 0.
* **Statistic.** Per-seed (b − a)/a, median, BCa 95 % interval, number of seeds where b is lower.
* **Rules** (frozen).
  * R1, each scheme against ABF: the verdict function of the burn-in study. Accelerator if the median ΔI_F is
    ≤ −10 % with the interval below 0, and safe if the median change at 100 ps is ≤ +5 %. Neutral if the median
    |ΔI_F| is below 10 % and the endpoint is within 5 %. Genealogy floors: ancestor ESS ≥ 0.30 K, largest family
    ≤ 5 %, fewer than 5 % of the walkers replaced per opportunity.
  * R2, SMC-WFR against birth-death: equivalent if the 95 % interval of ΔI_F lies inside (−10 %, +10 %); the same
    at 100 ps with a margin of 25 %.
  * R3: the SMC approximation reproduces birth-death Fisher-Rao if, on each CV, both schemes get the same R1
    class and R2 is equivalent on ΔI_F.
* **Exploratory runs** (block A only, 16 seeds, never used for R1–R3): ξ = φ with 12 and 48 selection bins and
  with rates 0.02 and 0.10 ps⁻¹; ξ = (φ, ψ) with 24 × 24 cells.
* **Not run.** No sham or matched-turnover arm.

## 4. Primary results (32 seeds)

![convergence](../results/alanine_smc_wfr/analysis/fig_convergence_grid.png)

*Median and interquartile band over 32 seeds. Rows: ξ = φ, ψ, (φ, ψ). Columns: free-energy error, mean-force
error, distance of the walker histogram from uniform. The birth-death and SMC-WFR curves overlap in all nine
panels.*

Medians per arm:

| ξ | arm | I_F | e_F(20) | e_F(50) | e_F(100) | mean-force error at 100 ps | replaced walkers per seed | per opportunity | min ancestor ESS / K |
|---|---|---|---|---|---|---|---|---|---|
| φ | ABF | 93.97 | 0.843 | 0.545 | 0.294 | 0.313 | 0 | | |
| φ | ABF + birth-death | 81.88 | 0.851 | 0.333 | 0.212 | 0.177 | 1389 | 6.9 | 0.76 |
| φ | ABF + SMC-WFR | 80.89 | 0.865 | 0.326 | 0.212 | 0.175 | 1532 | 7.7 | 0.77 |
| ψ | ABF | 219.50 | 2.265 | 2.194 | 2.152 | 3.432 | 0 | | |
| ψ | ABF + birth-death | 220.19 | 2.266 | 2.204 | 2.170 | 3.487 | 634 | 3.2 | 0.89 |
| ψ | ABF + SMC-WFR | 220.21 | 2.266 | 2.204 | 2.171 | 3.490 | 723 | 3.6 | 0.90 |
| (φ, ψ) | ABF | 95.36 | 0.783 | 0.582 | 0.545 | 0.781 | 0 | | |
| (φ, ψ) | ABF + birth-death | 94.86 | 0.772 | 0.581 | 0.543 | 0.772 | 1350 | 6.8 | 0.82 |
| (φ, ψ) | ABF + SMC-WFR | 94.99 | 0.774 | 0.580 | 0.542 | 0.774 | 1495 | 7.5 | 0.81 |

Errors in kJ/mol (mean force in kJ/mol/rad), I_F in kJ/mol·ps.

Paired contrasts:

| ξ | contrast | ΔI_F | Δe_F(100) | ΔI mean force | ΔI TV to uniform | verdict |
|---|---|---|---|---|---|---|
| φ | birth-death vs ABF | −13.0 % [−14.9, −11.8] 32/32 | −27.7 % [−29.7, −25.6] 32/32 | −28.4 % [−31.7, −27.4] 32/32 | +0.9 % [−0.3, +2.1] | SAFE_ACCELERATOR |
| φ | SMC-WFR vs ABF | −13.4 % [−15.5, −12.2] 32/32 | −27.8 % [−29.7, −26.4] 32/32 | −30.5 % [−31.8, −27.9] 32/32 | +0.6 % [−0.5, +2.0] | SAFE_ACCELERATOR |
| φ | SMC-WFR vs birth-death | −1.3 % [−2.6, +0.5] 20/32 | −1.2 % [−4.1, +2.0] 17/32 | −1.5 % [−5.6, +1.5] 17/32 | −0.3 % [−1.3, +1.2] | EQUIVALENT (I_F and endpoint) |
| ψ | birth-death vs ABF | +0.3 % [+0.2, +0.6] 3/32 | +0.9 % [+0.6, +1.1] 0/32 | +0.7 % [+0.5, +0.9] 1/32 | −8.1 % [−9.5, −6.8] 32/32 | NEUTRAL_SIG |
| ψ | SMC-WFR vs ABF | +0.3 % [+0.2, +0.4] 3/32 | +0.8 % [+0.7, +1.1] 0/32 | +0.8 % [+0.6, +1.0] 4/32 | −9.1 % [−10.7, −7.2] 32/32 | NEUTRAL_SIG |
| ψ | SMC-WFR vs birth-death | −0.1 % [−0.2, +0.0] 20/32 | −0.0 % [−0.1, +0.2] 17/32 | +0.0 % [−0.3, +0.4] 14/32 | −0.0 % [−2.0, +0.9] | EQUIVALENT (I_F and endpoint) |
| (φ, ψ) | birth-death vs ABF | −0.0 % [−0.8, +0.8] 17/32 | −0.1 % [−0.4, +0.3] 17/32 | −2.0 % [−2.5, −1.2] 26/32 | −0.1 % [−1.0, +0.7] | NEUTRAL |
| (φ, ψ) | SMC-WFR vs ABF | −0.2 % [−1.8, +0.4] 16/32 | −0.3 % [−0.7, +0.1] 21/32 | −1.0 % [−1.7, −0.2] 22/32 | −0.9 % [−1.4, −0.2] 22/32 | NEUTRAL |
| (φ, ψ) | SMC-WFR vs birth-death | −0.1 % [−1.0, +0.5] 17/32 | −0.0 % [−0.7, +0.1] 17/32 | +1.0 % [+0.2, +2.1] 9/32 | −0.2 % [−1.1, +0.1] | EQUIVALENT (I_F and endpoint) |

![ratios](../results/alanine_smc_wfr/analysis/fig_ratio_grid.png)

*Per-seed ratio of each Fisher-Rao arm to ABF (median, interquartile band) and of SMC-WFR to birth-death (dashed,
median).*

### 4.1 ξ = φ

* The gain of both schemes sits after 20 ps. Over [1, 20] ps the change is −0.2 % [−1.3, +0.5] for birth-death
  and −0.8 % [−2.0, −0.2] for SMC-WFR; over [20, 50] ps −26.3 % and −27.9 %; over [50, 100] ps −34.2 % and
  −34.5 %.
* The mean-force error falls by 28–31 % integrated and by about 40 % at 100 ps under both schemes.
* The φ marginal of the walkers is not flatter on average under either scheme (+0.9 % and +0.6 % on the
  integrated TV). As found in the burn-in study, the gain does not come through the marginal.
* Against the best ABF ramp of the burn-in study (10 ps, `C_phi_abf_w10`, same seeds; a secondary contrast that
  was not preregistered here): birth-death −11.6 % [−13.0, −9.2] 32/32 and SMC-WFR −11.3 % [−13.6, −10.4] 32/32
  on I_F; at 100 ps −8.1 % [−11.4, −6.1] and −8.4 % [−12.2, −6.4].

Where the walkers are (instantaneous walker histograms, 32 seeds):

| quantity | ABF | birth-death | SMC-WFR | SMC-WFR vs birth-death |
|---|---|---|---|---|
| β-type ψ fraction of the walkers at the φ shoulder, 15–30 ps (target 0.446) | 0.301 | 0.426 | 0.424 | −2.0 % [−3.2, +5.2] |
| walker mass in C5, mean over 5–30 ps | 0.110 | 0.139 | 0.143 | +0.8 % [−1.0, +3.8] |
| walker mass in the C7ax island, mean over 5–30 ps | 0.354 | 0.342 | 0.339 | −0.9 % [−2.1, −0.2] |
| walker mass in the C7ax island at 100 ps | 0.135 | 0.146 | 0.147 | +0.7 % [−1.7, +3.2] |
| walker mass in C5 at 100 ps | 0.346 | 0.312 | 0.309 | −0.3 % [−3.3, +2.8] |

SMC-WFR moves the walkers the way birth-death does: out of the C7ax island and the barriers, into C5, early in
the run. This is the reallocation that the movie study identified as the source of the φ gain
(`docs/ALANINE_BURNIN.md` §11).

### 4.2 ξ = ψ

* Both schemes flatten the ψ marginal (integrated TV −8.1 % and −9.1 %, 32/32) and leave F(ψ) unchanged: the
  error stays at 2.15–2.17 kJ/mol, the bias of an estimate conditioned on φ < 0. Both are 0.3 % worse than ABF on
  I_F with an interval that excludes 0.
* Both slow the hidden coordinate. Walker mass at φ > 0 at 100 ps: ABF 0.0896, birth-death 0.0645, SMC-WFR
  0.0630. SMC-WFR vs ABF −28.1 % [−31.1, −25.5] 32/32; SMC-WFR vs birth-death −2.2 % [−6.3, +0.8].

### 4.3 ξ = (φ, ψ)

* Both schemes are neutral on I_F and at 100 ps. The error at 100 ps (0.54 kJ/mol) is at the noise floor of the
  2-D reference (0.56 kJ/mol), so the endpoint cannot separate any pair of arms.
* The one contrast between the schemes whose interval excludes 0: the integrated mean-force error is 1.0 %
  [+0.2, +2.1] higher under SMC-WFR than under birth-death. Both are below ABF (−1.0 % and −2.0 %).

### 4.4 Turnover and genealogy

![turnover](../results/alanine_smc_wfr/analysis/fig_turnover.png)

| ξ | replaced walkers per seed, birth-death | SMC-WFR | per-seed ratio SMC / birth-death: median [2.5, 97.5 percentile] |
|---|---|---|---|
| φ | 1389 | 1532 | 1.11 [1.01, 1.19] |
| ψ | 634 | 723 | 1.13 [1.02, 1.27] |
| (φ, ψ) | 1350 | 1495 | 1.11 [1.05, 1.18] |

* SMC-WFR replaces 11–13 % more walkers at the same rate. The excess is present in every part of the run: the
  ratio of the median counts is 1.05–1.24 in each of the windows [0, 10], [10, 30], [30, 60] and [60, 100] ps on
  each CV.
* The birth-death cap is not the cause: it never binds. The cap is 102 walkers per opportunity, and no seed
  replaced more than 56 walkers in any 1 ps (two opportunities). Count noise in the selection cells contributes:
  the turnover rises with the number of cells (§6). The contributions of the KDE smoothing and of the score clip
  were not separated.
* The genealogy floors hold with a wide margin in both schemes: ancestor ESS ≥ 0.76 K, largest family ≤ 1.5 % of
  the walkers, under 0.4 % of the walkers replaced per opportunity.
* Seed-to-seed spread (exploratory): the interquartile range of I_F and of e_F(100) over seeds does not differ
  between the schemes on any CV (ratios 0.83–1.17, every interval contains 1; `SCOREBOARD.md`). The lower
  resampling variance of the systematic scheme is not visible in the outcome.

### 4.5 Uniformly weighted free-energy error (post hoc, added 2026-12-05)

e_F weights the error by the equilibrium density on the reference bins within 8 kT of the minimum. On φ that is
54 of the 97 bins, and 97 % of the weight is in C5 and the C7eq shoulder. The burn-in study found that the φ
gain of birth-death holds under this weight only (`docs/ALANINE_BURNIN.md` §11.3). The SMC-WFR arm had not been
scored the other way. Here the same runs are rescored with equal weight on every bin of the circle (φ, ψ) or on
every reference cell within 8 kT of the minimum ((φ, ψ)); the aligned L2 and the paired statistic are unchanged.
The contrast is not in the preregistration. The definition is the burn-in study's, fixed before these runs.

![weighting](../results/alanine_smc_wfr/analysis/fig_weighting.png)

*Per-seed ratio of each Fisher-Rao arm's free-energy error to ABF's (median, interquartile band). Solid:
equilibrium weight, the metric of §4. Dashed: uniform weight.*

| ξ | contrast | ΔI_F^u [1, 100] | [1, 20] | [20, 50] | [50, 100] | Δe_F^u(100) |
|---|---|---|---|---|---|---|
| φ | birth-death vs ABF | +9.0 % [+7.0, +10.5] 0/32 | +2.0 % [+0.8, +2.8] | +35.4 % [+30.5, +39.1] | +23.3 % [+19.7, +27.8] | +24.2 % [+22.5, +25.5] 0/32 |
| φ | SMC-WFR vs ABF | +9.2 % [+8.2, +10.2] 0/32 | +1.1 % [+0.4, +2.3] | +39.1 % [+33.3, +46.3] | +26.9 % [+18.9, +33.3] | +26.9 % [+20.7, +30.6] 0/32 |
| φ | SMC-WFR vs birth-death | +0.9 % [−1.2, +1.8] 15/32 | −0.8 % [−2.1, +0.1] | +5.3 % [−1.9, +8.0] | +2.1 % [−1.4, +5.2] | +0.9 % [−2.2, +5.0] 14/32 |
| ψ | birth-death vs ABF | +0.5 % [+0.3, +0.6] 3/32 | −0.3 % [−0.6, +0.2] | +0.5 % [+0.3, +0.7] | +0.8 % [+0.5, +1.0] | +1.2 % [+0.8, +1.4] 0/32 |
| ψ | SMC-WFR vs ABF | +0.5 % [+0.4, +0.6] 3/32 | −0.3 % [−0.6, −0.1] | +0.4 % [+0.3, +0.6] | +0.8 % [+0.7, +1.0] | +1.1 % [+0.9, +1.2] 0/32 |
| ψ | SMC-WFR vs birth-death | −0.0 % [−0.2, +0.2] 17/32 | −0.2 % [−0.5, +0.2] | −0.0 % [−0.2, +0.1] | −0.0 % [−0.2, +0.2] | +0.1 % [−0.2, +0.2] 14/32 |
| (φ, ψ) | birth-death vs ABF | +1.3 % [+0.1, +2.2] 8/32 | +0.5 % [−1.0, +2.3] | +3.7 % [+2.3, +4.4] | +1.2 % [+0.9, +1.6] | +0.9 % [+0.3, +1.2] 6/32 |
| (φ, ψ) | SMC-WFR vs ABF | +1.0 % [−0.8, +2.0] 13/32 | +0.2 % [−1.2, +1.1] | +2.1 % [+1.0, +4.0] | +1.1 % [+0.5, +1.6] | +0.8 % [+0.2, +1.1] 10/32 |
| (φ, ψ) | SMC-WFR vs birth-death | −0.8 % [−1.5, +0.8] 18/32 | −0.8 % [−2.0, +1.3] | −0.2 % [−1.3, +0.7] | +0.1 % [−0.6, +0.6] | −0.1 % [−0.4, +0.5] 17/32 |

Medians of I_F^u (kJ/mol·ps) and e_F^u(100) (kJ/mol): φ 159.9 / 0.322 (ABF), 174.3 / 0.400 (birth-death),
175.0 / 0.404 (SMC-WFR); ψ 636.4 / 6.20, 639.3 / 6.27, 639.5 / 6.28; (φ, ψ) 140.3 / 0.601, 142.2 / 0.607,
141.4 / 0.605.

* **φ: the sign reverses under uniform weight, for both schemes.** Both are worse than ABF on every seed, by 9 %
  integrated and by 24–27 % at 100 ps. The loss is built over [20, 50] ps, the window in which the
  equilibrium-weighted gain is built.
* **The two schemes are still equivalent.** SMC-WFR vs birth-death is +0.9 % [−1.2, +1.8] integrated and +0.9 %
  [−2.2, +5.0] at 100 ps, inside the margins of R2 (10 % and 25 %; R2 was written for I_F, not for this metric).
  On ψ and (φ, ψ) the intervals are inside ±2 %.
* **Where the gain and the loss sit (φ, 100 ps).** The aligned squared error split over the five φ regions,
  (kJ/mol)², median over 32 seeds; the parts of a row sum to the squared error under that weight:

  | weight | arm | C5 | shoulder/C7eq | barrier 0 | C7ax island | barrier 120 |
  |---|---|---|---|---|---|---|
  | | bins of 97 / equilibrium mass | 32 / 0.260 | 20 / 0.709 | 21 / 0.001 | 12 / 0.031 | 12 / 0.000 |
  | equilibrium | ABF | 0.0524 | 0.0259 | 0.0002 | 0.0072 | 0.0000 |
  | equilibrium | birth-death | 0.0136 | 0.0098 | 0.0006 | 0.0212 | 0.0000 |
  | equilibrium | SMC-WFR | 0.0113 | 0.0088 | 0.0006 | 0.0215 | 0.0000 |
  | uniform | ABF | 0.0200 | 0.0371 | 0.0169 | 0.0105 | 0.0192 |
  | uniform | birth-death | 0.0212 | 0.0311 | 0.0170 | 0.0422 | 0.0475 |
  | uniform | SMC-WFR | 0.0237 | 0.0310 | 0.0178 | 0.0437 | 0.0476 |

  * The gain is in C5 and the shoulder, lower than ABF on 32 of 32 seeds under the equilibrium weight.
  * The loss is in the C7ax island and the barrier at 120°, higher than ABF on 32 of 32 seeds under either
    weight. After the uniform alignment the island's mean residual is +0.57 kJ/mol (birth-death) and +0.58
    (SMC-WFR) against +0.27 for ABF: both schemes place the island 0.30–0.32 kJ/mol further too high.
  * The walkers point the same way without the reference: at 100 ps the island holds 0.146 and 0.147 of the
    walkers against 0.135 under ABF (§4.1), which is what a bias that is too deep there produces.
  * The island's error also enters e_F (0.021 against 0.007), where the gain in C5 and the shoulder outweighs it.
* **ψ.** +0.5 % for both schemes, the same sign and size as under the equilibrium weight.
* **(φ, ψ).** A penalty of about 1 %: resolved for birth-death (+1.3 % [+0.1, +2.2]), not for SMC-WFR integrated
  (+1.0 % [−0.8, +2.0]), resolved for both at 100 ps (+0.9 % and +0.8 %). The schemes do not differ.
* **Against the best ABF ramp (10 ps).** Integrated, both schemes are ahead (−12.4 % [−13.9, −10.7] and −11.5 %
  [−13.3, −10.5], 32/32), because the 10 ps ramp is poor early under uniform weight (I_F^u 199.0 against 159.9
  for the 5 ps ramp). Over [50, 100] ps they are behind by +28.9 % and +33.3 %, and at 100 ps by +24.0 % and
  +26.3 % (0/32).
* **Rate (exploratory, block A, 16 seeds).** The uniform-weight penalty grows with the rate, while the
  equilibrium-weighted gain has an interior optimum (§6):

  | SMC-WFR rate (ps⁻¹) | ΔI_F vs ABF | Δe_F(100) | ΔI_F^u vs ABF | Δe_F^u(100) |
  |---|---|---|---|---|
  | 0.02 | −8.3 % [−11.2, −6.6] | −12.6 % [−15.3, −10.6] | +1.3 % [+0.3, +1.9] | +3.8 % [+2.4, +4.6] |
  | 0.05 | −12.4 % [−15.6, −11.9] | −26.9 % [−29.4, −24.5] | +9.2 % [+6.9, +12.5] | +25.2 % [+19.8, +33.4] |
  | 0.10 | −1.4 % [−6.4, −0.6] | +5.4 % [−0.2, +7.6] | +32.4 % [+29.2, +33.7] | +115.8 % [+111.3, +120.8] |

  At 0.02 ps⁻¹ two thirds of the integrated gain remain and the uniform-weight penalty is one seventh of its
  value at 0.05. The number of selection cells changes neither metric (12 and 48 bins: +8.4 % and +10.6 %
  integrated under uniform weight, against +9.2 %).

**What this changes.** R1's "safe accelerator" on φ is a statement about the equilibrium-weighted error, the
metric the rule was frozen on. It is not a statement about the whole profile: the level of the C7ax island and
the barrier at 120° are worse under both schemes. R2 and R3 are unaffected: SMC-WFR reproduces birth-death on
both weights, in the gain and in the loss.

### 4.6 Where SMC-WFR kills and gives birth (recorder run, preregistered, added 2026-12-05)

§4.1 inferred the reallocation from walker histograms. This section records the selection events themselves.
Stage `R_phi_smc_A` is `S_phi_smc_A` (seeds 100–115, same initial ensemble and noise stream, rate 0.05 ps⁻¹,
24 cells) with two output-only recorders switched on:

* walker provenance: each walker is tagged by the region in which a selection event gave birth to it, and the
  estimator's samples are split by tag;
* the walker histogram and the KDE KL immediately before and after every selection.

The comparators were already on disk with the same seeds: the ABF and birth-death recorder runs of the movie
study (`results/alanine_movie_v2/V_phi_{abf,fr}`) and the birth-death event recorder of the burn-in study
(`results/alanine_burnin/M_fr_rec_A`, 0–60 ps). The rules are those of the birth-death provenance study
(`docs/ALANINE_BURNIN.md` §11), frozen for SMC-WFR before the run; one script scores both schemes
(`scripts/analyze_alanine_smc_recorder.py` → `RECORDER.md`), and its birth-death column reproduces the published
birth-death numbers.

![recorder](../results/alanine_smc_wfr/analysis/fig_recorder.png)

*Left two panels: share of the deaths and of the births per φ region over 5–30 ps. Third: β-type ψ fraction of
the samples the estimator took at the φ shoulder, by window and by walker tag. Right: change of the 24-cell TV
of the walker histogram from uniform across one selection step (solid) and over the 0.5 ps of dynamics between
two steps (dashed).*

| | rule (frozen) | birth-death | SMC-WFR | |
|---|---|---|---|---|
| P-S0 | the run replicates: ΔI_F vs ABF between −18 % and −6 %, and above 0 with uniform weight | −12.6 % [−13.9, −10.9]; +10.5 % [+7.5, +12.0] | −13.0 % [−13.6, −12.3]; +10.2 % [+9.1, +11.4] | holds |
| P-S1 | 5–30 ps: deaths at φ in [−30°, 135°) and births in C5 + shoulder, both ≥ 60 % | 100.0 %; 75.4 % | 99.9 %; 75.7 % | holds |
| P-S2 | 15–30 ps: share of the excess β-ψ shoulder samples carried by walkers born in C5 ≥ 0.5 | 0.72 | 0.71 | holds |
| P-S3 | secondary, 15–30 ps: removing the C5-born samples moves the shoulder mean force ≥ 0.5 of the way back to ABF | 0.62 | 0.59 | holds |
| P-S4 | after 5 ps, a step lowers the 24-cell TV in ≥ 90 % and the KDE KL in ≥ 95 % of the opportunities that replace a walker | 99.8 %; 100 % (5–60 ps) | 99.9 %; 100 % (5–100 ps) | holds |

**Frozen rule R-S (P-S1 and P-S2): SMC-WFR reproduces the reallocation mechanism of birth-death.**

Where walkers die and are born, 5–30 ps, 16 seeds pooled:

| φ region | deaths: birth-death | deaths: SMC-WFR | births: birth-death | births: SMC-WFR |
|---|---|---|---|---|
| C5 | 0.0 % | 0.0 % | 51.2 % | 50.2 % |
| shoulder/C7eq | 0.0 % | 0.1 % | 24.2 % | 25.5 % |
| barrier 0 | 16.5 % | 16.1 % | 14.6 % | 14.2 % |
| C7ax island | 70.9 % | 72.2 % | 0.0 % | 0.0 % |
| barrier 120 | 12.6 % | 11.6 % | 10.0 % | 10.1 % |
| events | 11771 | 12527 | | |

The shoulder samples of the estimator, 15–30 ps (target β-ψ fraction 0.446; ABF 0.308):

| | birth-death | SMC-WFR |
|---|---|---|
| β-ψ fraction, all samples | 0.423 | 0.428 |
| β-ψ fraction, native walkers | 0.347 | 0.350 |
| β-ψ fraction, walkers born in C5 | 0.646 | 0.635 |
| share of the samples from walkers born in C5 | 24.6 % | 26.1 % |
| number of samples relative to ABF | 1.07 | 1.08 |
| segment error of the window mean force (kJ/mol; ABF −0.75): all / native only / born in C5 only | −0.02 / −0.47 / +1.35 | +0.02 / −0.43 / +1.31 |

* **Same flow.** Both schemes take walkers from the φ > −30° side, seven in ten from the C7ax island, and put
  half of them in C5 and a quarter in the shoulder. No region's share differs by more than 1.3 percentage points
  between the schemes.
* **Same carriers.** Under SMC-WFR the walkers born in C5 supply 26 % of the shoulder samples at a β-ψ fraction
  of 0.64 and carry 71 % of the excess over ABF. SMC-WFR's native walkers sit at 0.350, as birth-death's do
  (0.347), still under the target. Neither scheme takes more shoulder samples than ABF (ratio 1.07–1.08); both
  take different ones. The other three windows agree in the same way (`RECORDER.md`).
* **One step.** Between 5 and 100 ps every opportunity replaced at least one walker (3040 of 3040). The step
  lowered the 24-cell TV in 3036 of them and left it unchanged in 4; it lowered the KDE KL in all 3040. The
  median relative change per step is −2.3 % of the TV and −4.7 % of the KL (birth-death, 5–60 ps: −2.0 % and
  −4.1 %). The exact step contracts log(p/u) by 1 − α = 2.5 %, which near uniform is 2.5 % of the TV and
  1 − α² = 4.9 % of the KL.
* **Between steps.** Summed over 5–60 ps the steps lower the TV by 0.515 and the dynamics between them raises it
  by 0.375, 73 % of it (birth-death: 0.483 and 0.345, 71 %; seed medians). Over 5–100 ps: 0.634 and 0.485.
  That the φ marginal is not flatter on average under either scheme (§4.1) is therefore decided between the
  selections, not at them, under SMC-WFR as under birth-death (`docs/ALANINE_BURNIN.md` §10).
* **Turnover.** At 100 ps 54.6 % of the SMC-WFR walkers descend from a selection event, against 51.9 % under
  birth-death; 28.8 % and 28.3 % were born in C5.
* **The run.** 37 minutes on one shared GPU, 12.7 MB of raw output, clip fraction 0. It is not a bitwise replay
  of `S_phi_smc_A`: the two free-energy series agree to 1.6 × 10⁻¹³ kJ/mol at 1 ps and differ by 0.25 kJ/mol at
  10 ps, which is cross-process GPU round-off amplified by the dynamics. P-S0 checks it as a statistical
  replicate.

## 5. Predictions (frozen before the runs)

| | prediction | outcome | |
|---|---|---|---|
| P1 | φ: SMC-WFR vs ABF ΔI_F between −18 % and −6 % | −13.4 % | holds |
| P2 | φ: SMC-WFR vs birth-death equivalent on ΔI_F | −1.3 % [−2.6, +0.5] | holds |
| P3 | ψ: SMC-WFR neutral on ΔI_F, and walker mass at φ > 0 at 100 ps below ABF | +0.3 %; −28.1 % | holds |
| P4 | (φ, ψ): SMC-WFR vs ABF, median ΔI_F within ±5 % | −0.2 % | holds |
| P5 | SMC-WFR replaces 0.9 to 1.5 times as many walkers as birth-death on every CV | 1.11, 1.13, 1.11 | holds |
| P6 | exploratory. φ: median I_F with 12 and 48 bins within 5 % of 24 bins; (φ, ψ): 24 × 24 cells not better than 12 × 12 | +1.0 %, +1.7 %; +0.0 % [−1.0, +0.8] | holds |
| P7 | exploratory. φ: rate 0.05 not worse than 0.02 and 0.10 by more than 5 % on median I_F | 0.05 has the lowest median (81.0 vs 88.1 and 91.6) | holds |

R3: on each CV the two schemes get the same R1 class (accelerator on φ, neutral on ψ and on (φ, ψ)) and are
equivalent on ΔI_F. **The SMC approximation reproduces birth-death Fisher-Rao on alanine dipeptide.**

## 6. Exploratory: selection cells and rate (block A, 16 seeds)

These runs use block A only (seeds 100–115) and were never part of R1–R3. Contrasts are against the block-A ABF
arm and the block-A primary SMC-WFR arm.

| ξ | SMC-WFR arm | I_F | e_F(100) | replaced walkers per seed | min ancestor ESS / K | vs ABF: ΔI_F | vs ABF: Δe_F(100) | vs primary SMC-WFR: ΔI_F |
|---|---|---|---|---|---|---|---|---|
| φ | 24 bins, 0.05 ps⁻¹ (primary) | 81.04 | 0.214 | 1532 | 0.77 | −12.4 % [−15.6, −11.9] 16/16 | −26.9 % [−29.4, −24.5] 16/16 | |
| φ | 12 bins | 81.82 | 0.214 | 1492 | 0.79 | −12.6 % [−15.5, −10.6] 16/16 | −26.3 % [−29.2, −24.1] 16/16 | +0.8 % [−1.7, +4.6] 6/16 |
| φ | 48 bins | 82.40 | 0.208 | 1632 | 0.78 | −13.0 % [−15.7, −12.2] 16/16 | −30.0 % [−31.6, −25.8] 16/16 | −1.0 % [−1.5, +0.9] 10/16 |
| φ | rate 0.02 ps⁻¹ | 88.14 | 0.259 | 574 | 0.92 | −8.3 % [−11.2, −6.6] 16/16 | −12.6 % [−15.3, −10.6] 14/16 | +6.8 % [+3.6, +8.5] 0/16 |
| φ | rate 0.10 ps⁻¹ | 91.59 | 0.307 | 3505 | 0.60 | −1.4 % [−6.4, −0.6] 13/16 | +5.4 % [−0.2, +7.6] 4/16 | +12.8 % [+10.4, +13.5] 0/16 |
| (φ, ψ) | 12 × 12 cells (primary) | 94.42 | 0.542 | 1510 | 0.81 | +0.3 % [−1.8, +0.5] 7/16 | −0.1 % [−0.6, +0.3] 10/16 | |
| (φ, ψ) | 24 × 24 cells | 94.17 | 0.541 | 2068 | 0.83 | −1.1 % [−1.9, −0.2] 12/16 | −0.6 % [−1.0, −0.0] 11/16 | +0.0 % [−1.0, +0.8] 8/16 |

* **Cell width is immaterial between 7.5° and 30°.** On φ, 12 and 48 bins are within the paired interval of 24
  bins, and all three are accelerators on 16 of 16 seeds. On (φ, ψ), 24 × 24 cells give the same I_F as 12 × 12.
* **Finer cells raise the turnover, not the gain.** Replaced walkers per seed: 1492, 1532, 1632 for 12, 24, 48
  bins on φ; 1510 and 2068 for 144 and 576 cells on (φ, ψ). Counts in smaller cells are noisier, and the weights
  read that noise as non-uniformity.
* **The rate has an interior optimum.** Against the 0.05 ps⁻¹ arm, I_F is 6.8 % [+3.6, +8.5] higher at 0.02 and
  12.8 % [+10.4, +13.5] higher at 0.10, on 16 of 16 seeds each. At 0.10 the walkers are replaced 2.3 times as
  often, the ancestor ESS falls to 0.60 K, the I_F gain against ABF shrinks to −1.4 %, and the error at 100 ps is
  5.4 % [−0.2, +7.6] above ABF's (lower on 4 of 16 seeds). SMC-WFR has no cap, so nothing limits the turnover at
  a higher rate.
* **Birth-death had the same optimum.** In Stage W of the burn-in study (seeds 0–15, same ramp) birth-death gave
  −5.7 %, −13.5 %, −5.0 % and +14.4 % at 0.02, 0.05, 0.10 and 0.15 ps⁻¹. Those are other seeds, so the two
  ladders are not paired.

## 7. Reading

* On alanine the outcome does not depend on how the Fisher-Rao step is discretised. A scheme with a KDE score, a
  clip and a cap, and a scheme with histogram weights and systematic resampling give the same error curves, the
  same reallocation of walkers and the same side effect on the hidden coordinate.
* What the SMC form removes is tuning, not error: there is no bandwidth, clip or cap, and the only numerical
  choice is the selection cell.
* What it does not change is the regime map. Fisher-Rao selection helps where ABF is limited by the
  establishment of walkers along a good CV (φ), and there it helps the populated part of the profile at the
  expense of the island's level (§4.5). It is neutral on a complete CV ((φ, ψ)), and on an incomplete CV (ψ)
  flattens the marginal without improving the free energy while slowing the hidden coordinate. The gateway
  study found the same equivalence of the two schemes on a system where Fisher-Rao helps
  (`docs/GATEWAY_SMC_WFR.md`); the WCA dimer under BAOAB found it where Fisher-Rao hurts
  (`docs/WCA_BAOAB_SMC_WFR.md`).

## 8. Limits

* The ABF and birth-death arms are the existing runs of 2026-12-03. Their numbers on these 32 seeds were known
  when the design was frozen, so only the SMC arm is a prediction. The prior comparison of the two schemes was
  on other systems (gateway, WCA).
* The three arms ran in separate processes on shared GPUs. They share initial ensembles and noise seeds but not
  trajectories, so the pairing is statistical.
* One rate (0.05 ps⁻¹), one opportunity interval (0.5 ps), one population (2048), one run length (100 ps) in
  the primary comparison. The equivalence is established inside ±10 % on I_F; on φ the interval is [−2.6, +0.5].
* The cell and rate ladders are exploratory: 16 seeds, block A, and the rate ladder exists for φ only. The two
  schemes were compared head to head at 0.05 ps⁻¹ only.
* The rate 0.05 ps⁻¹ was selected for birth-death in the burn-in study. SMC-WFR inherits it; it was not tuned
  separately beyond the three-point ladder.
* Equivalence at 100 ps on (φ, ψ) is uninformative, because all three arms sit at the reference noise floor.
* The schemes are compared at the same rate, not at the same turnover; no matched-turnover arm was run.
* The verdict classes of R1 use the equilibrium-weighted error. The uniform-weight rescoring of §4.5 is post hoc,
  and its rate table rests on 16 seeds. Uniform weight puts 44 % of the φ weight on bins above 8 kT, where the
  reference marginal was not given an uncertainty.
* The recorder run of §4.6 is one block of 16 seeds on φ. Its provenance scores are accounting, not an
  intervention: the native walkers of a Fisher-Rao arm felt that arm's bias, so they are not ABF's
  counterfactual. The step's effect is measured on the 24 pooled cells of the scoreboard and with the engine's
  KDE, not on the 24 selection cells themselves, which the 97-bin record cannot reconstruct. The birth-death
  event record ends at 60 ps.
* Vacuum alanine dipeptide only.

## 9. Reproduce

```bash
# tests (project environment)
CUDA_VISIBLE_DEVICES="" /home/zheyuanlai/miniconda3/envs/abffr/bin/python -m pytest tests/test_alanine_smc_wfr.py -q
```

```bash
# one stage (1-D); the stage names are in configs/alanine_smc_wfr/alanine_smc_wfr.yaml
CUDA_VISIBLE_DEVICES=<gpu> python -u scripts/run_alanine_1d_study.py --config configs/alanine_smc_wfr/alanine_smc_wfr.yaml \
  --stage S_phi_smc_A --init-cache results/alanine_burnin/init/init_c7eq_seeds100-115_N2048.npz --cuda-graph
```

```bash
# one stage (2-D)
CUDA_VISIBLE_DEVICES=<gpu> python -u scripts/run_alanine_study.py --config configs/alanine_smc_wfr/alanine_smc_wfr_2d.yaml \
  --stage D2_S_smc_A --init-cache results/alanine_burnin/init/init_c7eq_seeds100-115_N2048.npz --cuda-graph
```

```bash
# analysis: scoreboard, summary and figures
python scripts/analyze_alanine_smc_wfr.py
```

```bash
# recorder run of section 4.6 and its scoring
CUDA_VISIBLE_DEVICES=<gpu> python -u scripts/run_alanine_1d_study.py --config configs/alanine_smc_wfr/alanine_smc_wfr_recorder.yaml \
  --stage R_phi_smc_A --init-cache results/alanine_burnin/init/init_c7eq_seeds100-115_N2048.npz --cuda-graph
python scripts/analyze_alanine_smc_recorder.py
```

The ABF and birth-death arms are read from `results/alanine_burnin/` (Stage C); the recorder comparators of
§4.6 from `results/alanine_movie_v2/V_phi_{abf,fr}` and `results/alanine_burnin/M_fr_rec_A`. Raw `.npz` outputs stay local
(`results/alanine_smc_wfr/SHA256SUMS.raw.txt` lists them); run manifests, logs and the analysis are in the
repository.
