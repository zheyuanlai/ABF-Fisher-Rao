# Alanine dipeptide, 1-D incomplete CV: v2 implementation audit

Opened 2026-12-03 (UTC). Follow-up to `docs/ALANINE_1D_CV.md` (v1, closed 2026-09-30).

## 1. Why

The ξ = ψ result of v1 looked suspicious: the instantaneous ψ marginal approaches uniform and then moves away
from it, and F(ψ) converges to the wrong (φ < 0 conditional) profile. An external audit (ChatGPT, pasted by the
user) proposed two explanations:

1. **Physics / statistics.** The hidden φ has not equilibrated by 100 ps, and the cumulative estimator keeps the
   earlier φ < 0 ensemble.
2. **Implementation.** `core1d_ala` reconstructs the PMF from the mean force with its circular mean removed
   (`alkanes.periodic.free_energy_from_mean_force`), but applies the **raw** bin force to the dynamics. The
   applied field is therefore the reported PMF's derivative plus a constant torque around the circle. The 2-D
   engine (`core2d_ala`) does not have this defect: it applies the FFT Poisson projection.

This study tests both, and re-runs the FR arms on a corrected engine.

## 2. Audit before any new run (existing v1 data and code)

* **The committed engine reproduces the stored v1 run.** v1 was launched from a dirty tree (`ebc123bb+dirty`).
  Re-running the first 3 ps of `psi_abf` (16 seeds, same init cache, same rng) on the committed code gives
  identical counts and walker histograms at every save. PMF differences are 1e-13 at 1 ps, growing chaotically to
  4e-8 at 3 ps (CUDA scatter-add order). Stage `repro_psi_abf_3ps`.
* **The implementation defect is confirmed by reading the code.** `_bias(profile, …)` uses the trust-masked raw
  profile, and only `free_energy_from_mean_force` subtracts `mf.mean()`.
* **The circulation is a steady-state property of the current samples, not cumulative history.** The windowed
  (per-sample) circulation of the bin mean force, from the stored accumulators, is as follows (median over 16
  seeds, kJ/mol/rad):

  | arm | [0,5] | [5,10] | [10,20] | [20,50] | [50,100] | [90,100] |
  |---|---|---|---|---|---|---|
  | φ ABF | +0.01 | −0.06 | −0.68 | −0.64 | −0.64 | −0.64 |
  | ψ ABF | −0.44 | −0.83 | −0.79 | −0.75 | −0.72 | −0.72 |

  For any equilibrated conditional ensemble, the bin average of F′ over the circle is zero to O(h²), and the
  restricted φ < 0 profile F₋ is periodic too. A sustained −0.64 to −0.72 in the **late** samples therefore means
  the walkers are not sampling a stationary conservative ensemble. The candidate mechanism is a
  torque → current → drag loop. The applied torque c drives a net CV current, and the hidden degrees of freedom
  lag behind it. That lag biases E[f | ξ] in the direction of c, which feeds the estimate back into the torque.
* **The late ψ-marginal excess is made of φ > 0 walkers.** Pooled over [90, 100] ps, the excess at
  ψ ∈ [−100°, −50°] (density 1.5–1.65 × uniform) is carried entirely by φ > 0 walkers. Its ψ profile correlates
  at 0.95 with Z₊(ψ)/Z₋(ψ) from the reference. The φ < 0 part is depleted there (0.4–0.5 × uniform). This is the
  signature of a bias that lies between F₋ and F while the hidden population is still changing.
* **Even an exact bias cannot give a flat ψ marginal before φ equilibrates.** Under the frozen oracle bias
  −F_ref(ψ), let φ be locally equilibrated within each sign at hidden mass m₊. Then
  p(ψ) − 1/2π = (m₊ − r̄)/(r̄(1 − r̄)) · (r(ψ) − r̄)/2π, with r = Z₊/(Z₊ + Z₋), r̄ = 0.321 and ‖r − r̄‖ = 1.088.
  At v1-ABF's hidden mass m₊ = 0.159 this predicts e_ξ ≈ 0.129 (0.155 with the multinomial floor), which is
  **worse** than v1 ABF's observed 0.122. So a non-flat ψ marginal at 100 ps is not, by itself, evidence of a bug.
* **The 2-D engine's interpolation concern is small.** The bilinear interpolation of the spectral gradient is not
  exactly curl-free. On the final 2-D histogram-ABF potentials (`results/alanine_histogram/hA_c800_w5`, 16
  seeds), however, the circulation around both torus cycles is exactly zero (1e-14 kJ/mol), and the worst loop
  circulation over any L × L-cell rectangle is 0.21 kJ/mol (0.08 kT). For comparison, the 1-D v1 defect is
  4.5 kJ/mol (1.8 kT) per cycle, and that cycle is one the walkers actually traverse. The 2-D arms are not re-run
  here.

## 3. Design (v2 engine options; every default reproduces v1 bit for bit)

New `Ala1DSimConfig` fields:

* `abf_project_periodic`: apply `g − mean(g)`. This is the 1-D Poisson projection of the trust-masked field, the
  same convention as the 2-D engine. Untrusted bins enter as zeros.
* `bias_mode = "frozen"` with `frozen_label = "ref1d_fourier12"`: the oracle. The bias is the exact derivative of
  the 12-mode least-squares Fourier fit of the **full** 1-D marginal of the 2-D MBAR reference. The fit residual is
  0.11 kJ/mol rms, at the reference's own noise plateau from K = 12 to K = 24. The bias is applied at full
  strength from step 0 and the estimator accumulates passively.
* `abf_forget_rate`: per-step exponential forgetting of the accumulators (diagnostic).
* Bit-inert diagnostics:
  * the net CV winding, i.e. the sum over walkers of the wrapped CV increment of each dynamics step;
  * the circular mean of the raw and of the applied mean force at every save.

v1 config hashes are unchanged. Defaults are verified bitwise against the v1 engine on CPU for ABF, FR, the
kernel estimator and both CVs. Tests: `tests/test_alanine_1d.py` (9 tests).

Arms are in `configs/alanine_1d/alanine_1d_v2.yaml`. All of them use the v1 base, seeds, init cache and rng
stream, so they are seed-paired with v1. They ran on GPU 3, one process at a time, until 07:48 UTC. From then on GPU 2 and GPU 3 ran
concurrently (the user allowed two GPUs), still one process per GPU, through `scripts/alanine_1d_v2/run_queue.sh`.
The two workers share a lock-protected queue file. The first launcher logged rc=0 for every stage (a bug), so its
stages were checked through their own logs and run manifests instead.

| stage | what | seeds × N, T |
|---|---|---|
| `psi_oracle_c7eq` | A1: frozen −F_ref(ψ), C7eq start | 16 × 2048, 100 ps |
| `psi_oracle_eq` | A2: frozen −F_ref(ψ), start already at the oracle equilibrium | 4 × 2048, 50 ps |
| `phi_oracle_c7eq` | frozen −F_ref(φ), C7eq start | 16 × 2048, 100 ps |
| `psi_pabf`, `phi_pabf` | B: projected ABF, otherwise v1 | 16 × 2048, 100 ps |
| `{psi,phi}_pabf_{u02,u15}` | v1 FR arms (rate 0.02, 0.15; FR from 0.5 ps) on projected ABF | 16 × 2048, 100 ps |
| ~~`psi_pabf_forget10`~~ | C: projected ABF with ~10 ps exponential memory. Never run: replaced by `psi_pabf_forget_long` (§4), since 100 ps is too short to test history | 16 × 2048, 100 ps |
| `psi_pabf_forget_long` | C at 1 ns: projected ABF, forgetting η = 1e-4 per step | 4 × 2048, 1000 ps |
| `psi_abf_long`, `psi_pabf_long` | D: long horizon | 4 × 2048, 1000 ps |
| ~~`psi_oracle_c7eq_long`~~ | D, oracle. Dropped before running: the 100 ps oracle already gives φ > 0 mass 0.001 | 4 × 2048, 1000 ps |

The A2 initial ensemble (`scripts/alanine_1d_v2/build_oracle_init.py`) is built as follows:

1. Cells are drawn from p_ref(φ | ψ) × uniform(ψ), with jitter inside each cell.
2. Each configuration is produced by rigid dihedral rotation, then restrained descent (κ 200).
3. The realised φ > 0 fraction is 0.318, against a target of 0.321. Realised angles are within 7.5° at p99
   (16.9° at most).

The analysis drops the first ps as thermalisation. As the first stage on 2026-12-03, `repro_psi_abf_3ps`
certified the engine (§2).

## 4. Predictions (written 2026-12-03 ~04:00 UTC, before any v2 arm was read)

* **A2 (oracle, equilibrated start):**
  * e_ξ stays at the floor (≈ 0.086).
  * The φ > 0 mass stays ≈ 0.32.
  * The net current is ≈ 0.
  * The passive windowed estimator matches the applied oracle force with circulation ≈ 0.

  If the circulation is ≠ 0 under a conservative bias at equilibrium, the local mean-force estimator or the
  reference is wrong.
* **A1 (oracle, C7eq start):**
  * e_ξ starts near 0.25–0.27 and falls only as fast as the hidden mass approaches 0.321, along the
    quasi-equilibrium relation in §2.
  * The φ > 0 mass at 100 ps is uncertain, and plausibly *lower* than ABF's 0.159. The oracle suppresses φ < 0
    walkers by log(1 + Z₊/Z₋) in the ψ window where the φ crossing to C7ax happens, whereas ABF's lagging bias,
    tuned to F₋, does not.
  * The passive estimator's F(ψ) is meaningless here (non-equilibrium hidden coordinate).
* **B (projected ABF):**
  * The applied circulation is 0 by construction.
  * If the torque–current loop is the mechanism, the raw windowed circulation collapses to |c| ≲ 0.1 and the net
    current to ≈ 0. Both arms are expected to show this.
  * e_F(ψ) at 100 ps changes little, since the hidden coordinate dominates: within ±10 % of 2.07.
  * The ψ-marginal lag pattern persists.
  * φ: e_F within ±15 % of 0.374.
* **D (1 ns):** the φ > 0 mass keeps rising toward 0.32. e_ξ(ψ) and e_F(ψ) fall with it, and projected ABF does
  so at least as fast as v1.
* **FR on projected ABF:** the v1 conclusions do not change sign:
  * gentle FR is neutral;
  * strong FR is harmful on φ;
  * on ψ, strong FR reduces the φ > 0 mass in proportion to dose.

* **C at 1 ns (`psi_pabf_forget_long`, added 2026-12-03 08:50 UTC after `psi_pabf_long` was read, before this arm
  started).** Projected ABF with per-step forgetting η = 1e-4 (memory ≈ 10 ps), 4 seeds, 1 ns, paired with
  `psi_pabf_long`. `psi_pabf_long` showed that F(ψ) rebuilt from its last 100 ps alone is still 1.49 from the full
  marginal (0.32 from the φ < 0 conditional), against 1.77 for the cumulative estimate. (First, cruder check;
  with the engine's trapezoid integration the numbers are 1.53 and 0.20, see §5.6.) Prediction:
  * e_F(1000) near that late-window value, i.e. 10–20 % below the cumulative 1.77, and still ≈ 0.3 from the
    φ < 0 conditional. Forgetting removes the stale history but cannot fix biased current samples.
  * e_ξ(1000) below the cumulative arm's 0.20, but not at the floor.
  * φ > 0 mass at 1 ns within ±0.05 of 0.339.
  * a(ψ) in ψ ∈ [−120°, −30°] still well below a_eq ≈ 0.99.

## 5. Results

(filled in as the arms finish; numbers from `results/alanine_1d_v2/analysis/SCOREBOARD.md`, generated by
`scripts/analyze_alanine_1d_v2.py`)

### 5.1 A2: oracle bias, start at the oracle equilibrium (`psi_oracle_eq`, 4 seeds × 2048, 50 ps): PASS

* **Stationary.** From 1 ps to 50 ps:
  * e_ξ stays at 0.080–0.092 (floor 0.086);
  * the φ > 0 mass stays at 0.3184–0.3188 (target 0.321);
  * C7ax occupancy stays at 0.22–0.24;
  * the net current is |J| ≤ 0.03 rad/ps per walker early and ~0.001 later.

  The time-averaged [5, 50] marginal deviates from uniform by L2 0.024–0.031 per seed, consistent with
  ≈ 0.15–0.2 kJ/mol of reference noise in the frozen bias.
* **Passive estimator.** Over the windows [5, 25], [25, 50] and [5, 50], the windowed bin mean force has circular
  mean |c| ≤ 0.013 kJ/mol/rad on every seed (v1 ABF: −0.72).
* **Two independent estimators agree.** The integrated mean force (TI) and the histogram reweighting
  F_oracle − kT log p̄ come from the same run, and they agree to 0.034 kJ/mol (seed mean; 0.06–0.08 per seed).
  Both differ from the reference by 0.17 kJ/mol, at the reference's own noise level; the Fourier oracle alone is
  0.125 from it.

**Reading.** The local mean-force formula, the CV geometry, BAOAB at 1 fs and the 1-D reference are mutually
consistent at equilibrium. There is no force-field, CV-derivative, reference or integrator defect, and under a
conservative bias the estimator has no circulation.

### 5.2 A1: oracle bias from the C7eq start (`psi_oracle_c7eq`, 16 seeds × 2048, 100 ps)

| at 100 ps (median [IQR]) | v1 ABF | exact oracle bias |
|---|---|---|
| φ > 0 mass (target 0.321) | 0.159 [0.145, 0.167] | **0.001 [0.000, 0.001]** |
| e_ξ (floor 0.086) | 0.122 | **0.270** [0.267, 0.273] |
| e_F vs the full marginal (passive estimate for the oracle) | 2.070 | 2.219 |
| e_F vs the φ < 0 conditional | 0.514 | **0.187** |
| windowed raw circulation [50, 100] | −0.72 | +0.05 |

* **The exact bias does not equilibrate the hidden coordinate at all on 100 ps.** It is about 100 × further
  from the φ > 0 target than v1 ABF. This was predicted as possible in §4: the oracle suppresses φ < 0 walkers
  by log(1 + Z₊/Z₋), up to 6.5 kT, exactly in the ψ window from which C7ax is reached.
* **e_ξ = 0.270 is the predicted quasi-equilibrium value at m₊ ≈ 0** (0.2695, §2). It matches to 3 digits, and
  it is the correct ψ marginal of a correct bias while φ is not equilibrated.
* **What v1 ABF's crossings came from.** Its lagging bias (≈ F₋) keeps φ < 0 walkers in that window, which is
  how they cross. The same lag that makes F(ψ) wrong is what moves the hidden coordinate.

### 5.3 B: projected ABF on ψ (`psi_pabf`, 16 seeds × 2048, 100 ps; paired with v1 `psi_abf`)

| | v1 ABF (raw force applied) | projected ABF | paired change |
|---|---|---|---|
| windowed raw circulation [10,20] / [50,100] / [90,100] (kJ/mol/rad) | −0.79 / −0.72 / −0.72 | **+0.001 / −0.001 / −0.003** | |
| applied circulation | −0.71 | 0 (by construction) | |
| net current after 10 ps (rad/ps per walker) | (not recorded in v1) | −0.005 | |
| φ > 0 mass at 100 ps (target 0.321) | 0.159 | **0.088** | −45 % [−48, −40], 16/16 seeds |
| e_F(100) vs full marginal | 2.070 | 2.153 | +4.2 % [+3.3, +4.5] |
| e_F(100) vs φ < 0 conditional | 0.514 | **0.199** | |
| ΔI_F [1,100] | | | +2.4 % [+2.0, +2.6] |
| e_ξ(100) (floor 0.086) | 0.122 | **0.0995** | mean over [1,100]: −6.4 % [−10.1, −4.9] |
| D_cond [50,100] | | | +13.3 % [+10.1, +14.4] |

* **The v1 circulation was generated by the applied torque.** Once the torque is projected out, the per-sample
  circulation of the raw estimator drops to ≈ 0 from 10 ps on. There is no residual estimator circulation, as A2
  already showed at equilibrium.
* **v1's torque stirred the hidden coordinate.** Removing it slows the φ crossings, so the hidden mass at
  100 ps falls from 0.159 to 0.088 (the oracle reaches 0.001). F(ψ) then lies even more cleanly on the φ < 0
  conditional profile: 0.199 vs 0.514 against that profile, and slightly further from the full marginal.
* **The ψ marginal still non-monotone.** e_ξ falls to 0.095 at 60 ps and rises to 0.0995 by 100 ps. The rise is
  the same lag mechanism, smaller because the hidden mass grows more slowly.

The v1 headline ("ψ alone converges to the φ < 0 conditional, the hidden φ is not equilibrated by 100 ps")
survives the correction and is **strengthened**. The v1 numbers for the hidden coordinate (0.159) were inflated by
the implementation's torque.

### 5.4 B: projected ABF on φ (`phi_pabf`, 16 seeds × 2048, 100 ps; paired with v1 `phi_abf`)

| | v1 ABF | projected ABF | paired change |
|---|---|---|---|
| windowed raw circulation [10,20] / [50,100] / [90,100] | −0.68 / −0.64 / −0.64 | −0.07 / 0.000 / −0.001 | |
| e_F(100) vs full marginal (exact-bias run: 0.180, §5.11) | 0.374 | **0.296** | **−21.8 % [−29.9, −15.0]**, 15/16 seeds |
| ΔI_F [1,100] | | | −3.0 % [−7.8, +0.1] |
| D_cond [50,100] (hidden ψ given φ) | | | **−19.3 % [−20.6, −17.9]**, 16/16 seeds |
| e_F′(100), raw / closed (reference-limited, uncertainty 1.26) | 1.35 / 1.32 | 1.23 / 1.23 | |
| e_ξ(100) | 0.093 | 0.090 | mean over [1,100] +5.7 % [+2.9, +6.7] |
| C7ax occupancy at 100 ps | 0.135 | 0.137 | |
| net current (rad/ps per walker) | n/a | −0.044 at 20 ps → −0.003 at 100 ps (decaying transient) | |

On φ, where the CV is adequate, removing the torque is a genuine accuracy gain. The endpoint error falls 22 %. The
exact-bias run reaches 0.180 at 100 ps (§5.11), so projected ABF closes 40 % of v1's gap to it: 0.116 left vs 0.194.
(The "reference-noise floor 0.205" quoted from the UROPS summary is not a lower bound, since the exact bias gets below
it.) The hidden ψ conditional also moves
19 % closer to the reference. v1's applied torque kept a non-equilibrium steady state with a biased conditional
ensemble.

### 5.5 FR on projected ABF, ψ, rate 0.02 (`psi_pabf_u02` vs `psi_pabf`, 16 seeds, 100 ps; GPU 2)

Paired against the projected-ABF arm under v1's rules (own window [1, 100], v1 floors):

| | projected ABF + FR 0.02 vs projected ABF | v1 ABF + FR 0.02 vs v1 ABF (for comparison) |
|---|---|---|
| ΔI_F | +0.2 % [+0.0, +0.3], 3/16 | +0.2 % [+0.0, +0.3], 2/16 |
| Δe_F(100) | +0.4 % [+0.2, +0.5], 1/16 | +0.8 % [+0.4, +0.9], 1/16 |
| mean e_ξ | −2.0 % [−2.6, −0.9], 14/16 | −5.1 % [−6.7, −4.4], 15/16 |
| φ > 0 mass at 100 ps | **−13.0 % [−15.8, −10.1]**, 15/16 | −20.1 % [−24.8, −18.7], 16/16 |
| ΔD_cond (last window) | +1.7 % [+0.6, +2.3], 2/16 | +3.4 % [+2.4, +4.0], 1/16 |
| events per opportunity / ESS min | 1.3 / 0.95 | 1.4 / 0.96 |
| verdict | **NEUTRAL_SIG** | NEUTRAL_SIG |

The gentle-FR conclusion is unchanged after the torque correction: FR is neutral on F(ψ), slightly flattens the
ψ marginal, and slows the hidden φ coordinate (13 % less φ > 0 mass). The direction matches v1 and the prediction
in §4; the magnitude is smaller because projected ABF moves less mass across φ to begin with.

### 5.6 D: projected ABF on ψ for 1 ns (`psi_pabf_long`, 4 seeds × 2048, seeds 0–3 initial configurations)

| t (ps) | 50 | 100 | 200 | 300 | 500 | 750 | 1000 |
|---|---|---|---|---|---|---|---|
| e_F vs full marginal | 2.196 | 2.153 | 2.088 | 2.034 | 1.945 | 1.852 | **1.774** |
| e_F vs φ < 0 conditional | 0.243 | 0.201 | 0.180 | 0.176 | 0.176 | 0.176 | 0.178 |
| e_ξ (floor 0.086) | 0.091 | 0.097 | 0.119 | 0.143 | 0.161 | 0.178 | **0.204** |
| φ > 0 walker mass (target under a flat ψ: 0.321) | 0.047 | 0.089 | 0.145 | 0.191 | 0.247 | 0.300 | 0.339 |

The torque is gone throughout:
* applied circulation ~1e-16;
* raw windowed circulation |c| ≤ 0.003 kJ/mol/rad in every window up to 1 ns;
* net current −0.0006 rad/ps per walker.

**Even so, the ψ marginal moves away from flat for the whole nanosecond**: e_ξ 0.09 → 0.20. Meanwhile e_F(ψ) falls only
from 2.2 to 1.77, and F(ψ) stays 0.18 from the φ < 0 conditional profile. The suspicion that prompted this audit is
correct as an observation; after the fix it is no longer an implementation defect. Two measurements locate it.

**F rebuilt from one time window only** (accumulator differences; integration identical to the engine's, so
[0,1000] reproduces the stored 1.774):

| window (ps) | [0,100] | [250,500] | [500,750] | [750,1000] | [900,1000] | cumulative [0,1000] |
|---|---|---|---|---|---|---|
| e_F vs full marginal | 2.153 | 1.840 | 1.688 | 1.564 | **1.532** | 1.774 |
| e_F vs φ < 0 conditional | 0.201 | 0.180 | 0.182 | 0.185 | 0.195 | 0.178 |

Stale history accounts for only 1.77 vs 1.53. The samples of the last 100 ps are themselves still far from the full
marginal and close to the φ < 0 profile.

**Hidden fraction per ψ sector.** a(ψ) is the fraction of walkers at φ > 0 in that sector (median over seeds).
a_eq is its equilibrium value from the 2-D reference. At the ABF fixed point a(ψ) = a_eq(ψ) in every bin, whatever
the bias.

| ψ sector (deg) | a_eq | projected ABF 90–100 ps | 1 ns run 450–500 ps | 1 ns run 900–1000 ps | oracle, equilibrium start (A2) 40–50 ps |
|---|---|---|---|---|---|
| [−150, −120) | 0.131 | 0.002 | 0.009 | 0.021 | 0.387 |
| [−120, −90) | 0.992 | 0.104 | 0.404 | 0.626 | 0.977 |
| [−90, −60) | 0.999 | 0.512 | 0.885 | 0.954 | 0.999 |
| [−60, −30) | 0.989 | 0.202 | 0.580 | 0.737 | 0.988 |
| [−30, 0) | 0.542 | 0.002 | 0.018 | 0.037 | 0.539 |
| every other sector | ≤ 0.008 | ≈ a_eq | ≈ a_eq | ≈ a_eq | ≈ a_eq |

A2 reproduces a_eq in every populated sector, which validates the measurement. (The [−150, −120) cell holds 1 % of
the walkers and sits on a steep a_eq gradient.)

**Mechanism.**
* In ψ ∈ [−120°, −30°], about a third of the ψ circle, the equilibrium population is 98–99.9 % φ > 0 (C7ax), so the
  full F(ψ) there is set by C7ax.
* ABF fills that window with walkers that are still mostly φ < 0: about 90 % at 100 ps and 5–37 % at 1 ns.
* The local mean force averages over the walkers present. Its conditional mean is the a(ψ)-weighted mixture of the two
  basin forces, not the a_eq-weighted one, so the estimate stays near the φ < 0 profile.
* The cumulative bias in that window is weighted by the early, almost purely φ < 0 samples. The C7ax walkers that
  arrive there sit in a deeper well than that bias compensates, so they pile up: the walker share at
  ψ ∈ [−90°, −60°] is 1.9× flat at 475 ps and 2.1× at 950 ps, and 0.76–0.87× in every sector outside [−120°, −30°].
  The marginal therefore drifts *further* from flat as the hidden mass grows (e_ξ tracks the φ > 0 mass).
* *Correction after §5.12:* the pile-up is a lag of the cumulative average, not a consequence of a(ψ) < a_eq. With a
  10 ps memory the marginal stays at its floor for the whole nanosecond, at the same a(ψ). F(ψ) is a different
  matter: it can only converge once a(ψ) approaches a_eq in that window, at the rate of φ crossings, which ABF on ψ
  does not accelerate.
* Over the full nanosecond the gap in [−120°, −90°] closed from 0.89 to 0.37 (of the 0.99 needed). 1 ns is not
  enough, and the remaining approach is slow.

So ψ alone is the expected bad CV here: the hidden coordinate does not just add a small correction, it *owns* a third
of the ψ range at equilibrium. The non-converging ψ marginal is the symptom of that slow hidden coordinate *seen
through a cumulative estimator* (§5.12), not of a code defect. v1's torque (§5.3) changed the details but did not cause
it.

### 5.7 FR on projected ABF, ψ, rate 0.15 (`psi_pabf_u15` vs `psi_pabf`, 16 seeds, 100 ps; GPU 3)

| | projected ABF + FR 0.15 vs projected ABF | v1 ABF + FR 0.15 vs v1 ABF |
|---|---|---|
| ΔI_F | +0.8 % [+0.7, +0.9], 0/16 | +1.3 % [+1.0, +1.5], 0/16 |
| Δe_F(100) | +1.8 % [+1.7, +2.0], 0/16 | +3.3 % [+2.8, +3.5], 0/16 |
| mean e_ξ | −8.9 % [−9.7, −7.9], 16/16 | −15.7 % [−17.4, −14.8], 16/16 |
| φ > 0 mass at 100 ps | **−48.5 % [−51.9, −46.4]**, 16/16 (0.088 → 0.044) | −57.0 % [−59.8, −55.1], 16/16 |
| ΔD_cond (last window) | +7.7 % [+6.9, +8.4], 0/16 | +14.5 % [+12.3, +16.0], 0/16 |
| events per opportunity / ESS min | 8.4 / 0.77 | 8.2 / 0.77 |
| verdict (v1 rules) | **NEUTRAL_SIG** | NEUTRAL_SIG |

Both ψ FR doses keep their v1 verdicts and signs after the torque correction, as predicted in §4. FR slows the hidden
coordinate in proportion to dose: φ > 0 mass −13 % at rate 0.02 and −48.5 % at 0.15. Every seed's F error and
hidden-conditional distance are worse.

FR's flatter ψ marginal (e_ξ −9 %) is no improvement in the light of §5.6. The excess that FR removes is the C7ax
walkers piling up in ψ ∈ [−90°, −60°]. FR flattens the marginal by keeping walkers out of the basin that owns that
window, which is the opposite of what F(ψ) needs to converge.

### 5.8 D: v1 (raw-force) ABF on ψ for 1 ns (`psi_abf_long`, 4 seeds; paired with `psi_pabf_long`; GPU 2)

| t (ps) | 50 | 100 | 200 | 300 | 500 | 750 | 1000 |
|---|---|---|---|---|---|---|---|
| e_F vs full marginal, v1 / projected | 2.132 / 2.196 | 2.073 / 2.153 | 1.993 / 2.088 | 1.928 / 2.034 | 1.822 / 1.945 | 1.719 / 1.852 | **1.635 / 1.774** |
| e_F vs φ < 0 conditional, v1 / projected | 0.54 / 0.24 | 0.52 / 0.20 | 0.55 / 0.18 | 0.57 / 0.18 | 0.61 / 0.18 | 0.64 / 0.18 | 0.66 / 0.18 |
| e_ξ, v1 / projected | 0.106 / 0.091 | 0.119 / 0.097 | 0.168 / 0.119 | 0.179 / 0.143 | 0.210 / 0.161 | 0.243 / 0.178 | **0.251 / 0.204** |
| φ > 0 mass, v1 / projected (flat-ψ target 0.321) | 0.093 / 0.047 | 0.149 / 0.089 | 0.238 / 0.145 | 0.287 / 0.191 | 0.352 / 0.247 | 0.410 / 0.300 | 0.446 / 0.339 |
| D_cond, v1 / projected (window ending at t) | | 0.253 / 0.283 | | 0.185 / 0.223 | 0.154 / 0.192 | | 0.114 / 0.150 |

v1's circulation stays at −0.73 to −0.77 kJ/mol/rad in every window up to 1 ns: a steady state, not history. It drives a
current that decays as the hidden population shifts: −0.10, −0.075, −0.044, −0.023, −0.014 and −0.010 rad/ps per walker
in the windows [10,50], [50,100], [100,250], [250,500], [500,750] and [750,1000] ps. In total that is −27 turns per walker
over 1 ns, against −0.5 for projected ABF.

Paired at 1 ns, projected minus v1 (4 seeds):

| ΔI_F [1, 1000] | Δe_F(1000) | mean e_ξ | Δφ > 0 mass | ΔD_cond [900, 1000] |
|---|---|---|---|---|
| +6.4 % [+4.9, +7.1], 0/4 | +8.6 % [+6.1, +8.9], 0/4 | −24.5 % [−28.3, −18.6], 4/4 | −25.9 %, 4/4 | +37.0 % [+16.7, +40.1], 0/4 |

**The §4 prediction for D ("projected ABF at least as fast as v1") is falsified on F and on the hidden coordinate.**
* The torque in v1 is an implementation inconsistency, but it stirs ψ, and the stirring moves the hidden φ faster:
  * φ > 0 mass 0.446 vs 0.339, overshooting the flat-ψ target;
  * a(ψ) in [−120°, −90°] is 0.88 vs 0.63 at 900–1000 ps;
  * D_cond is 24 % lower.
* v1's F(ψ) is therefore 8 % closer to the full marginal at 1 ns.
* It pays with a less flat marginal (e_ξ 0.25 vs 0.20) and a non-equilibrium current (decaying, still −0.010 rad/ps
  per walker at 750–1000 ps), and it is no closer to
  converging: e_F 1.64 at 1 ns against a reference-noise floor of about 0.2.

Neither variant converges in 1 ns, and the ordering between them depends on the metric. The v1 numbers at 100 ps
(§5.3) were inflated in the hidden coordinate by the same stirring.

### 5.9 FR on projected ABF, φ, rate 0.02 (`phi_pabf_u02` vs `phi_pabf`, 16 seeds, 100 ps; GPU 2)

| | projected ABF + FR 0.02 vs projected ABF | v1 ABF + FR 0.02 vs v1 ABF |
|---|---|---|
| ΔI_F | −5.7 % [−8.4, −3.0], 14/16 | −1.3 % [−3.3, −0.5], 12/16 |
| Δe_F(100) | **−8.2 % [−19.8, −3.7], 14/16** (0.296 → 0.263) | +5.7 % [−0.3, +7.4], 4/16 (0.374 → 0.397) |
| mean e_ξ | −0.9 % [−1.3, −0.2], 13/16 | −3.2 % [−4.6, −2.1], 14/16 |
| ΔD_cond (last window) | −0.3 % [−2.0, +1.7], 8/16 | +1.3 % [−2.2, +3.6], 6/16 |
| events per opportunity / ESS min | 2.5 / 0.90 | 2.3 / 0.91 |
| verdict (v1 rules) | **INCONCLUSIVE** | INCONCLUSIVE |

* **The verdict is unchanged, but the endpoint changes sign.** Under v1, gentle FR on φ worsened the endpoint
  (+5.7 %, 4/16). On projected ABF it improves it (−8.2 %, 14/16, CI excluding zero), and the integrated error falls
  5.7 %.
* **Why the rules still say INCONCLUSIVE.** The integrated gain is inside the ±10 % band, which blocks
  ACCELERATION_POSITIVE. The endpoint change exceeds the 5 % margin, which blocks NEUTRAL. Neither CI shows harm.
* **This is a small, consistent gain** on the adequate CV, below the pre-set acceleration threshold. The §4 prediction
  ("gentle FR neutral") is borderline-wrong in the favourable direction.
* **Reading it against the exact-bias run.** That run gives 0.180 at 100 ps (§5.11). Gentle FR closes 28 % of
  projected ABF's gap to it: 0.083 left vs 0.116. This is a post-hoc reading; the pre-set metric is the −8.2 % above.
  (An earlier draft measured against a "reference floor 0.205", which §5.11 shows is not a floor.)

### 5.10 FR on projected ABF, φ, rate 0.15 (`phi_pabf_u15` vs `phi_pabf`, 16 seeds, 100 ps; GPU 2)

| | projected ABF + FR 0.15 vs projected ABF | v1 ABF + FR 0.15 vs v1 ABF |
|---|---|---|
| ΔI_F | +14.4 % [+9.6, +16.4], 1/16 | +18.9 % [+12.9, +21.1], 0/16 |
| Δe_F(100) | **+68.3 % [+56.4, +72.4], 0/16** (0.296 → 0.494) | +67.1 % [+55.3, +78.8], 0/16 (0.374 → 0.626) |
| mean e_ξ | +2.9 % [+0.9, +3.1], 3/16 | −6.3 % [−8.6, −4.8], 16/16 |
| ΔD_cond (last window) | +12.8 % [+9.9, +14.5], 0/16 | +11.6 % [+9.7, +13.5], 0/16 |
| events per opportunity / ESS min | 26.5 / 0.46 | 18.6 / 0.47 |
| verdict (v1 rules) | **HARMFUL** | HARMFUL |

Strong FR on φ is as harmful after the correction as before, as predicted in §4: the endpoint is 68 % worse on every
seed, and the hidden ψ conditional is 13 % further from equilibrium.

Strong FR also creates its own non-equilibrium state, independently of the bias. The applied circulation is 0, but
the raw estimator's circulation at 100 ps is −0.11 kJ/mol/rad, and there is a net current of +0.048 rad/ps per walker
after 10 ps. Births and deaths in different bins act as a source and sink, so the continuity equation admits a
circulating flux. This is one more route by which strong FR biases E[f | φ].

### 5.11 A1 on φ: exact bias from the C7eq start (`phi_oracle_c7eq`, 16 seeds × 2048, 100 ps; GPU 2)

The frozen bias is −F_ref(φ) as a 12-mode Fourier fit (fit residual 0.124 kJ/mol). F(φ) is the passive histogram
estimate under that bias.

| t (ps) | 5 | 20 | 50 | 100 |
|---|---|---|---|---|
| e_F, exact bias | 0.914 | 0.364 | 0.222 | **0.180** |
| e_F, projected ABF | 5.640 | 0.840 | 0.573 | 0.296 |
| e_F, v1 ABF | 5.871 | 0.877 | 0.548 | 0.374 |
| e_ξ, exact / projected / v1 | 0.097 / 0.229 / 0.219 | 0.088 / 0.364 / 0.323 | 0.090 / 0.098 / 0.101 | 0.093 / 0.090 / 0.093 |
| D_cond (hidden ψ given φ), exact / projected / v1, last window [50,100] | | | | 0.060 / 0.060 / 0.074 |

Exact bias vs v1 ABF (paired): ΔI_F −68.7 % [−69.9, −68.5] and Δe_F(100) −53.1 % [−54.8, −48.7], both 16/16.
Estimator circulation is −0.002 in every window and the current is −0.0005 rad/ps, so this run is clean.

* **The hidden coordinate is fine on φ.** With the torque removed, D_cond equals the exact-bias value (0.060). v1's
  0.074 (+23 %) was the torque's non-equilibrium state. On φ the remaining ABF cost is the bias still converging:
  by 50 ps e_ξ is within 15 % of its floor (0.086) in all three arms, but F lags. There is no hidden-coordinate problem.
* **The achievable error at 100 ps is ≤ 0.180** with this estimator and reference. The UROPS figure "reference-noise
  floor 0.205" is therefore not a floor.

### 5.12 C at 1 ns: projected ABF with forgetting (`psi_pabf_forget_long`, 4 seeds, η = 1e-4 per step ≈ 10 ps memory; GPU 3)

| t (ps) | 50 | 100 | 200 | 300 | 500 | 750 | 1000 |
|---|---|---|---|---|---|---|---|
| e_F vs full marginal, forget / cumulative | 2.156 / 2.196 | 2.079 / 2.153 | 1.942 / 2.088 | 1.838 / 2.034 | 1.668 / 1.945 | 1.517 / 1.852 | **1.409 / 1.774** |
| e_F vs φ < 0 conditional, forget / cumulative | 0.17 / 0.24 | 0.19 / 0.20 | 0.17 / 0.18 | 0.20 / 0.18 | 0.19 / 0.18 | 0.19 / 0.18 | 0.22 / 0.18 |
| e_ξ (floor 0.086), forget / cumulative | **0.081** / 0.091 | **0.082** / 0.097 | **0.089** / 0.119 | **0.083** / 0.143 | **0.080** / 0.161 | **0.080** / 0.178 | **0.085** / 0.204 |
| φ > 0 walker mass, forget / cumulative | 0.047 / 0.047 | 0.078 / 0.089 | 0.117 / 0.145 | 0.139 / 0.191 | 0.169 / 0.247 | 0.190 / 0.300 | 0.204 / 0.339 |

Paired at 1 ns (forget vs cumulative, 4 seeds):

| ΔI_F [1, 1000] | Δe_F(1000) | mean e_ξ | e_ξ(1000) | Δφ > 0 mass | ΔD_cond [900, 1000] |
|---|---|---|---|---|---|
| −12.8 % [−13.2, −12.3], 4/4 | **−20.6 % [−23.7, −19.9], 4/4** | −44.4 % [−45.0, −43.6], 4/4 | 0.204 → 0.085 | −39.8 %, 4/4 | −8.5 % [−12.4, −4.6], 4/4 |

Hidden fraction a(ψ) at 900–1000 ps, forget / cumulative (a_eq in brackets):

| [−120°, −90°) | [−90°, −60°) | [−60°, −30°) |
|---|---|---|
| 0.632 / 0.626 (0.992) | 0.967 / 0.954 (0.999) | 0.737 / 0.737 (0.989) |

Walker share in every 30° sector is 0.98–1.02× flat, against 2.1× at [−90°, −60°] for the cumulative arm.

**Scored against the §4 prediction (written before this arm ran):**
* e_F 10–20 % below 1.77: **met, at the favourable edge** (−20.6 %; 1.41 is better even than the cumulative arm's
  late-window 1.53).
* e_ξ below 0.20 but not at the floor: **falsified**. It is *at* the floor for the whole nanosecond.
* φ > 0 mass within ±0.05 of 0.339: **falsified** (0.204).
* a(ψ) still well below a_eq in the C7ax window: **confirmed**, and identical to the cumulative arm.

**What it means.**
* **The non-converging ψ marginal is the cumulative estimator lagging a slowly changing hidden population.** With a
  10 ps memory the bias follows the current mixture, and the ψ marginal sits at its multinomial floor from 50 ps to
  1 ns. So ChatGPT's first diagnosis (cumulative history) is right *for the marginal*; §5.6's "history is minor"
  holds only for F rebuilt from late samples.
* **The hidden coordinate equilibrates per ψ bin at the same rate either way.** a(ψ) is the same to 0.01–0.02. The
  cumulative arm's larger global φ > 0 mass was walkers piled up in C7ax, not faster equilibration, so global φ > 0
  mass is a misleading progress metric here.
* **F(ψ) is better by 21 % with forgetting but still far from converged** (1.41 vs ≈ 0.2 achievable). It is limited
  by a(ψ) < a_eq in the C7ax window, which only φ crossings repair.
* **Forgetting buys a correct marginal and a better F at no cost visible here.** The price in other systems is
  estimator variance (10 ps × 2048 walkers is ample here: minimum bin count ~2 × 10⁵), and that bias-variance trade
  was not tuned.

## 6. Conclusions (2026-12-03, all arms in)

**Was the ψ result an implementation bug?** Partly, and not in the way that matters for the headline.

1. **There was a real implementation defect, now fixed.**
   * v1 applied the raw bin mean force, whose circular mean is a constant torque of about −0.7 kJ/mol/rad (≈ 1.8 kT
     per turn). The PMF reconstruction removed it, but the dynamics did not.
   * The torque sustained a non-equilibrium state with a biased hidden conditional ensemble. The circulation stays at
     −0.74 for 1 ns, and it drives a ψ current of −0.10 rad/ps per walker early on, decaying to −0.01 by 1 ns.
   * Projecting the applied force (A′ = g − mean g) removes the torque, the circulation and the current (§5.3, §5.4).
   * The 2-D (φ, ψ) engine never had this defect (§2).
2. **The estimator, CV, integrator and reference are sound.**
   * With the exact bias from equilibrium, the ψ marginal sits at its multinomial floor, the hidden mass at its
     target, and the per-ψ hidden fraction at a_eq (§5.1, §5.6).
   * The φ exact-bias run reaches e_F 0.180 at 100 ps (§5.11).
3. **The non-converging ψ marginal is not a bug.**
   * ψ alone is a bad CV for vacuum alanine: at equilibrium the φ > 0 basin (C7ax) holds 98–99.9 % of the population
     in a third of the ψ circle.
   * ABF on ψ cannot move walkers across φ. The exact bias does not either: φ > 0 mass is 0.001 after 100 ps.
   * The per-ψ hidden fraction in that window therefore approaches equilibrium at the slow rate of φ crossings: from
     about 0.1 to 0.63 of the 0.99 needed in [−120°, −90°] over 1 ns.
   * A cumulative estimator lags that slowly changing population, so C7ax walkers pile up and the ψ marginal drifts
     *away* from flat (e_ξ 0.09 → 0.20 over 1 ns).
   * A 10 ps forgetting memory keeps the marginal at its floor for the whole nanosecond and improves F by 21 % (§5.12).
   * F(ψ) is still 1.41 kJ/mol from the reference at 1 ns with every estimator variant. It is set by the hidden
     coordinate, which nothing here accelerates.
4. **The v1 conclusions survive, with corrected numbers.**
   * ψ alone converges onto the φ < 0 conditional profile (closer still once projected: 0.20 vs 0.51).
   * ψ FR at both doses stays NEUTRAL_SIG and slows the hidden coordinate in proportion to dose (−13 % and −48.5 %
     φ > 0 mass).
   * Strong φ FR stays HARMFUL (+68 % endpoint).
   * Two v1 numbers change. Projected ABF on φ is 22 % more accurate (0.296 vs 0.374), and its hidden-ψ conditional
     matches the exact-bias run. Gentle FR on φ now *improves* the endpoint by 8.2 % (14/16), where v1 showed +5.7 %.
     The verdict is still INCONCLUSIVE: the gain is below the pre-set 10 % acceleration threshold.
5. **One v1 artefact helped.** At 1 ns the torque-driven current stirs the hidden φ faster: F is 8 % closer than
   projected ABF, at the cost of a less flat marginal and a non-equilibrium current (§5.8). Neither
   variant converges, so this does not rescue v1.

**Implications for `deliverables/UROPS_2026_Alanine_CV/RESULTS_SUMMARY.md` (not edited here):**

| deliverable claim | status after v2 |
|---|---|
| φ alone: final e_F 0.374 | v1 engine (torque). Projected: **0.296**; exact bias: 0.180 |
| "reference-noise floor 0.205" | **not a floor**: the exact bias reaches 0.180 |
| ψ alone: e_F 2.070, φ > 0 mass 0.13–0.16 at 100 ps | hidden mass inflated by the torque. Projected: e_F 2.153, φ > 0 mass 0.088 |
| "hidden φ equilibrates on a timescale longer than the run" | confirmed; at 1 ns it is still far from equilibrium per ψ bin |
| φ FR 0.02: INCONCLUSIVE (neutral in substance), endpoint +5.7 % | verdict unchanged, but the endpoint is now **−8.2 %** (14/16): a small gain, not neutral in substance |
| φ FR 0.15 HARMFUL; ψ FR 0.02 / 0.15 NEUTRAL_SIG | unchanged |
| FR slows the hidden coordinate in proportion to dose | unchanged (−13 % / −48.5 % vs −20 % / −57 % in v1) |
| marginal uniformity is not accuracy | strengthened: the cumulative ψ marginal is *least* flat when the hidden coordinate has progressed most |

Raw results: `results/alanine_1d_v2/` (gitignored *.npz, 67 MB in total). Analysis:
`scripts/analyze_alanine_1d_v2.py`, which writes `results/alanine_1d_v2/analysis/{SCOREBOARD.md, summary.json,
fig_*.png}`.
