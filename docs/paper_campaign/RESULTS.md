# Paper campaign: results

Branch `paper-campaign-20261213`. Design: `EXPERIMENT_PLAN.md`. Frozen rules: `PREREGISTRATION.md` (freeze commit
2cbc77e7; Phase 5 freeze e641434b). Every number below comes from a committed table or summary, named next to it.

Every finding carries one label:
* **confirmatory:** frozen configuration, fresh production seeds, preregistered statistic;
* **exploratory:** any other number (secondary metrics, mechanism diagnostics, comparisons outside the families);
* **unresolved:** neither better nor worse after correction;
* **negative:** selection made things worse.

Methods: ABF; ABF-Diffusion (the LRS Laplacian score); ABF-Linear; ABF-FR (score log r̂); ABF-SMC-FR. Every selection
method pulls the reaction-coordinate marginal toward the **uniform** distribution. Alanine also has ABF-w10 (a
10 ps ramp), a strong-ABF arm that is compared descriptively.

## 1. Experiment I: main comparison (Phase 4)

**Data.** 32 paired seeds per method on each of the six benchmarks: 688 CPU runs and 48 alanine stages.
* `audit.py`: AUDIT_PASSED against the freeze for every block (one engine hash per benchmark, all commits descending
  from the freeze, every seed present, no failures).
* Statistics: `collect.py prod` → `results/paper_campaign/analysis/prod/table1.{md,json}`.
* Table 3 of the paper: `results/paper_campaign/tables/table3_results.md`. Figures: `results/paper_campaign/figures/`
  (sources per panel in `NOTES.md`).

**Statistic** (PREREGISTRATION §5).
* Per seed, G = (Ī_F(M) − Ī_F(ABF)) / Ī_F(ABF): the relative change of the time-averaged free-energy error. G = −0.32
  means 32 % less error than ABF.
* Family 1 (24 tests: every selection method vs ABF) and family 2 (18 tests: FR vs Diffusion, FR vs Linear, SMC-FR
  vs FR): Wilcoxon signed-rank tests, Holm-corrected.
* Median G with a 95 % paired-bootstrap CI.

### 1.1 Selection vs ABF (family 1; confirmatory)

| benchmark | ABF-Diffusion | ABF-Linear | ABF-FR | ABF-SMC-FR | verdict |
|---|---|---|---|---|---|
| B1 entropic gateway | −0.366 [−0.386, −0.310] | −0.350 [−0.390, −0.312] | −0.322 [−0.378, −0.278] | −0.458 [−0.485, −0.441] | all better, 31–32/32 wins |
| B2 three-well (negative control) | +0.012 [+0.002, +0.020] | +0.054 [+0.037, +0.074] | +0.032 [+0.024, +0.050] | +0.072 [+0.057, +0.096] | **all worse** |
| B3 ethane / LTA 150 K | −0.714 [−0.735, −0.685] | −0.780 [−0.807, −0.764] | −0.789 [−0.803, −0.762] | −0.737 [−0.753, −0.719] | all better, 32/32 |
| B4 alanine, ξ = φ | −0.145 [−0.163, −0.126] | −0.139 [−0.146, −0.132] | −0.140 [−0.149, −0.121] | −0.147 [−0.156, −0.126] | all better, 32/32 |
| B5 alanine, ξ = ψ | +0.000 [−0.001, +0.001] | +0.001 [−0.000, +0.002] | −0.000 [−0.001, +0.002] | +0.000 [−0.001, +0.002] | all unresolved |
| B6 alanine, ξ = (φ, ψ) | +0.003 [−0.004, +0.006] | **−0.022 [−0.025, −0.011]** | −0.001 [−0.003, +0.006] | +0.001 [−0.010, +0.009] | Linear better; others unresolved |

* **Where selection helps, all four methods help, by benchmark-sized amounts.** The gains are 32–46 % on B1, 71–79 %
  on B3 and 14–15 % on B4.
  * On B4 the four CIs overlap.
  * On B1 SMC-FR is ahead (−46 % vs −32 to −37 %).
  * On B3 FR and Linear (−79 %, −78 %) are ahead of SMC-FR (−74 %) and Diffusion (−71 %); their CIs do not overlap.
* **On the negative control B2 every method is worse than ABF, by 1–7 %.** These are confirmatory negative findings.
  B2 is calibrated at the activity floor (LIMITATIONS, Calibration), so this is the harm of a minimally active
  method.
* **On alanine, the benefit depends entirely on the collective variable.** Selection on φ helps (B4). Selection on
  ψ (B5), where φ is a hidden slow coordinate, changes nothing. Selection on (φ, ψ) (B6) changes nothing except a
  2.2 % gain for Linear.

### 1.2 Direct contrasts (family 2; confirmatory)

| benchmark | FR vs Diffusion | FR vs Linear | SMC-FR vs FR |
|---|---|---|---|
| B1 | unresolved (+0.029) | unresolved (+0.092) | **SMC-FR better** (−0.186 [−0.275, −0.131]) |
| B2 | **FR worse** (+0.022 [+0.015, +0.031]) | **FR better** (−0.017 [−0.023, −0.012]) | **SMC-FR worse** (+0.036 [+0.027, +0.049]) |
| B3 | **FR better** (−0.255 [−0.380, −0.196]) | unresolved (−0.046) | **SMC-FR worse** (+0.189 [+0.092, +0.292]) |
| B4 | unresolved (+0.014) | unresolved (−0.000) | unresolved (−0.011) |
| B5 | unresolved | unresolved | unresolved |
| B6 | unresolved (−0.003) | **FR worse** (+0.023 [+0.012, +0.029]) | unresolved (+0.004) |

* No score function dominates. FR beats Diffusion on LTA (B3) but loses to it on B2. FR beats Linear on B2 but loses
  to it on B6.
* **SMC-FR vs FR (Q3).** SMC-FR is better on B1 but worse on B2 and B3.
* **Equivalence** (median D inside ±10 % for Ī_F and ±25 % for e_F(T)):
  * Shown on both metrics for alanine φ, ψ and (φ, ψ).
  * Shown for Ī_F only on B2, where SMC-FR is nevertheless significantly worse, by 3.6 %.
  * Not shown on B1 or B3.
* So birth–death FR and SMC-FR agree on alanine and disagree on the CPU benchmarks. The direction depends on the
  benchmark.

### 1.3 Safety diagnostics in production (exploratory; qualify §1.1–1.2)

The calibration safety rule (median minimum windowed ESS/N ≥ 0.15, maximum family share ≤ 0.10) was met by every
frozen rung on its pilot seeds. In production:

| benchmark, method | seeds with min ESS/N < 0.15 | seeds with family share > 0.10 | median min ESS/N |
|---|---|---|---|
| B1 ABF-SMC-FR | 32/32 | 3/32 | 0.052 |
| B3 ABF-SMC-FR | 15/32 | 0/32 | 0.151 |
| B1 ABF-Diffusion | 8/32 | 0/32 | 0.163 |
| B1 ABF-FR | 1/32 | 0/32 | 0.266 |

SMC-FR inherits FR's frozen rate and has no safety calibration of its own (plan §4.2). On B1 it runs far below the
ESS threshold. Its best B1 result (−45.8 %, and better than FR in family 2) is therefore achieved with strong
genealogical collapse. Every other method/benchmark pair has median min ESS/N ≥ 0.22 and no violations.

### 1.4 Mechanism (exploratory; Figure 4)

Selection pays off when the bottleneck is populating a region that ABF reaches only slowly once it has been
discovered. It does not pay off when the bottleneck is a slow coordinate orthogonal to ξ.

* **B1 (Fig 4a, b).** Every arm first reaches the far well at about the same time: median t ≈ 1.0–1.35. Selection
  establishes it (half the target population) 4–7× sooner: ABF 16.5; Diffusion 3.2, Linear 3.6, FR 4.0, SMC-FR 2.4.
* **B3 (Fig 4e, f).** Selection establishes the window population at t ≈ 4.5–6.0 against 11.1 for ABF. The barrier
  estimate at T is 16.88–16.95 kJ/mol for the selection arms, against a reference of 16.95; ABF gives 17.28.
* **B2 (Fig 4c, d).** The upper-channel share converges to 0.64–0.67 for every method (flat-x equilibrium 0.628).
  Every method makes ≈ 225 upper-channel and ≈ 3300 lower-channel transitions. Selection does not open the channel
  ABF under-samples, so only its noise remains.
* **B5 (Fig 4g).** With ξ = ψ, the hidden φ > 0 population reaches only ≈ 0.085 by 100 ps for every arm, against
  0.321 at equilibrium given a flat ψ. The ψ marginal is already near uniform, so selection is almost idle (R 0.03–0.06).
* **B4 and B6 (Fig 4h).** The φ > 0 fraction overshoots to 0.93–0.95 at 9–10 ps and settles near 0.51. On B6
  selection has nothing left to correct (R 0.09–0.36, except Linear 0.88), consistent with the B6 null.

### 1.5 Mean force, marginal and final error (exploratory; Figure 2, Table 3)

* **Final error e_F(T)** follows Ī_F:
  * B1: 0.0017–0.0022 for the selection arms vs 0.0056 for ABF;
  * B3: 0.031–0.047 vs 0.140 kJ/mol;
  * B4: 0.211–0.216 vs 0.306 kJ/mol;
  * B2: 0.014–0.021 vs 0.013.
* **Mean-force error e_F′** separates the arms like e_F on B1, B3 and B4, and stays flat (≈ 3.4 kJ/mol/rad) for every
  arm on B5.
* **Marginal TV to uniform (claim a):** selection reaches the finite-N floor sooner on B1 and B3. SMC-FR gives the
  lowest TV on B3 (0.036) but not the lowest e_F(T) (0.047 vs FR 0.033). A faster marginal is therefore not by
  itself a better free energy.

### 1.6 Weighting of the alanine error (exploratory; Figure 3c)

* The primary alanine metric weights the error by the equilibrium density (8 kT mask). Under the uniform weight (the
  co-reported column), the B4 result **reverses**: every selection method is 7.6–9.9 % *worse* than ABF. Example: FR
  is +7.6 % [+6.8, +9.8] uniformly weighted vs −14.0 % [−14.9, −12.1] equilibrium weighted.
* The aligned error profile at 100 ps (Fig 3c) puts FR's excess at φ ≈ 40–90°, a region of small equilibrium weight.
  The equilibrium-weighted gain comes from the well-populated basins.
* B5 and B6 are ≈ 0 under both weights.

### 1.7 Secondary blocks (exploratory; `table1.md`, secondary)

* **ABF-w10 (strong ABF):**
  * B4: ABF-w10 is 3.9 % better than ABF, and every selection method beats ABF-w10 by 10.6–11.9 %.
  * B6: ABF-w10 is 7.3 % worse than ABF, and every selection method beats it by 6.9–8.7 %.
  * B5: no differences.
* **LTA R2 (online selection stop):** every method under R2 beats the fixed-schedule ABF by 71–81 %. Against the same
  method on the fixed schedule, R2 helps SMC-FR (−22.5 % [−28.0, −17.7]) and Linear (−11.8 % [−20.0, −0.3]). FR
  (−10.0 % [−19.4, +2.5]) and Diffusion (+1.7 %) are unresolved.
* **B2 left-well start** (16 seeds): every selection method is worse than ABF, by 1.0–16.9 %.

## 2. Experiment II: wall-clock (Phase 5)

**Design** (PREREGISTRATION §6, frozen e641434b).
* **Two views.**
  * Fixed replica: every method at the benchmark's N, horizon and core count (claim d1).
  * Best allocation: every method at the N its own pilot chose, on the same hardware with a common wall cap
    (claims d2, d3).
* **Time to accuracy** W_ε: the timed wall-clock seconds at the first save after which e_F ≤ ε at every later save.
  A run that never gets there is censored (+∞) and kept.
* **Speed-up** S = median W_ε(M) / median W_ε(ABF) over the paired confirmation seeds, with a 95 % paired-bootstrap
  CI. S < 1 means M is faster.
  * "n.i." means not identifiable.
  * S = 0‡ means ABF's median is censored while M's is finite. This is not an infinite speed-up.
* **Sources:** Table 4 (`results/paper_campaign/tables/table4{a,b,c}_*`), Figure 5,
  `results/paper_campaign/wallclock/*/confirm/summary.json`.

### 2.1 CPU: gateway (B1) and LTA 150 K (B3), AMD EPYC 7713 (confirmatory, 32 seeds)

Hardware: one exclusive node of 2 × AMD EPYC 7713, each run pinned to its own CCD(s). Fixed replica: 16 cores per
run. Best allocation: 8 cores (B1) or 16 cores (B3) per run, the cores each method's fastest implementation used.
W\* (from the 16-seed fixed block) is 29 s on B1 and 43 s on B3.

**Fixed replica (claim d1).** Selection turns its simulation-time gain into a wall-clock gain on both systems.
* **B1, N 2048.**
  * ABF reaches mid on 20/32 seeds (median 28.9 s); the selection methods take 7.0–8.6 s.
  * S_mid is 0.24–0.30, with upper bounds 0.26–0.34; the lower bounds are n.i.
  * S_loose is 0.42–0.60, every CI below 1.
  * ABF never reaches strict within the horizon (0/32 seeds).
  * Ī_F over the first 29 s: ABF 0.0239 against 0.0136–0.0170.
* **B3, N 1024.**
  * ABF reaches mid on only 12/32 seeds within the horizon, so S_mid = 0‡ (upper bounds 0.13–0.22). The selection
    methods reach it on 32/32 (median 5.4–9.5 s).
  * S_loose is 0.45–0.56, every CI below 1.
  * Ī_F over the first 43 s: ABF 0.482 against 0.268–0.289 kJ/mol.

**Best allocation (claims d2, d3).** Choosing the replica count matters more than choosing the method.
* **B1.**
  * At its best N (64), ABF reaches mid in 2.8 s, 10× sooner than at N 2048. The selection methods at their best N
    take 1.4–2.0 s.
  * S_mid is 0.49–0.74, with every CI reaching 1. Unresolved.
  * At strict, FR (0.333 [0.219, 0.523]), Linear (0.592 [0.457, 0.929]) and Diffusion (0.656 [0.387, 0.990]) are
    faster. SMC-FR is not (0.662 [0.464, 1.172]).
* **B3.**
  * No method is reliably faster at mid: S_mid 0.83–1.08, every CI crossing 1.
  * At loose, Diffusion is slower (1.478 [1.057, 2.086]) and SMC-FR faster (0.646 [0.462, 0.945]).
  * Ī_F^wall(W\*) is no better than ABF's (0.110–0.138 vs 0.112 kJ/mol).
  * Against a well-allocated ABF (N 32), the selection advantage on LTA does not survive in wall-clock time.

**Overhead** (bench, same N and cores, Fig 5d, h).
* B1: selection costs 0.2–6.2 % more wall per walker-step. Measured completion at N 2048 is 1.01–1.05 × ABF.
* B3: Diffusion, Linear and FR cost 8–18 % more and SMC-FR 2–4 %. Completion is 1.04–1.11 × ABF.

**Law check** (descriptive, never a gate; PREREGISTRATION §6.2). It compares the timed parallel engine with counter
noise (64 seeds, +400–463) against the validated serial engine (64 different seeds, +500–563), at the fixed-replica
N and horizon. "Consistent" means the 95 % CI of the ratio of medians lies inside [0.90, 1.10]; otherwise the result
is "not shown". Numbers are ratio [95 % CI], KS statistic.

| system | method | Ī_F (Exp I) | e_F(T) | verdict |
|---|---|---|---|---|
| B1 gateway | ABF | 0.974 [0.949, 1.012] | 1.012 [0.972, 1.087] | consistent on both |
| B1 gateway | FR | 1.015 [0.972, 1.051] | 1.035 [0.908, 1.247] | Ī_F consistent; e_F(T) not shown (CI too wide) |
| B3 LTA 150 K | ABF | 1.035 [0.992, 1.073], KS 0.22 | 1.014 [0.935, 1.102], KS 0.11 | Ī_F consistent; e_F(T) not shown (upper bound 1.102) |
| B3 LTA 150 K | FR | **0.898 [0.839, 0.982]**, KS 0.30 | **0.770 [0.669, 0.903]**, KS 0.33 | **not shown; both CIs exclude 1** |

* **B3 FR is the one case where the counter-noise sample is lower than the serial one.** The two runs share the
  noise-to-result map bitwise in replay mode (validation V-B1), so a real difference could only come from the
  Philox normals.
* **Rule power.** FR's e_F(T) interval spans more than the ±10 % window on both systems, so that endpoint could not
  have been "consistent" at any point ratio with 64 + 64 seeds. The rule is kept as frozen.
* **Post hoc, exploratory** (`scripts/paper_campaign/law_pooled_posthoc.py`, `wallclock/cpu/<system>/law/
  posthoc_pooled.json`; not preregistered, unpaired, not corrected for multiplicity). It uses every counter-noise
  block already on disk at the same N and horizon: law (64 seeds), fixed (16) and the confirmation's fixed-replica
  arms (32).
  * The confirmation's own counter block agrees with the serial block: FR Ī_F 0.962 [0.897, 1.130], e_F(T)
    0.979 [0.786, 1.201], KS p 0.88 and 0.99.
  * Two blocks from the same engine differ as much as the flagged pair: law counter vs confirmation counter, FR
    e_F(T) 0.786 [0.646, 0.981]. These ratios are heavy-tailed, and 64-seed blocks scatter this far on their own.
  * All counter blocks pooled (112 seeds) against serial (64) still give FR Ī_F 0.932 [0.869, 0.987] and e_F(T)
    0.853 [0.735, 0.957], driven by the low law-counter block.
  * Reading: the data do not separate a small engine effect from block-to-block sampling spread. If the effect is
    real, it is at most about 7 % in Ī_F and it favours FR.
  * The speed-ups are not affected through the reference: every arm of a speed-up runs in the same engine on the
    same seeds, and the confirmation block that feeds them sits at the serial engine's level.
  * The gateway shows no such pattern (pooled FR Ī_F 1.012 [0.970, 1.045]).

### 2.2 Alanine φ on one A100 (16 seeds; option (b), §8 of the preregistration)

Allocation (pilot, 4 seeds): ABF N 16, ABF-w10 N 128, FR / Linear / Diffusion / SMC-FR N 1024; all identifiable,
selection active. The confirmation (16 parts) is running; results follow.
