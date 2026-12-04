# Alanine dipeptide: ABF burn-in, FR timing, and the three-CV contrast

Opened 2026-12-03 ~14:00 UTC (22:00 SGT). Follow-up to `docs/ALANINE_1D_V2.md` (projected 1-D ABF, closed earlier
the same day). Written before any arm of this study ran.

## 1. Question

After the v2 correction, gentle FR on ξ = φ gives ΔI_F −5.7 % [−8.4, −3.0] and Δe_F(100) −8.2 % (14/16), below the
pre-set 10 % acceleration threshold. The user's hypothesis: **the ABF burn-in (the 5 ps bias ramp) is too long and
hides FR's advantage.** Two things are asked:

1. Shorten the burn-in, tune FR's dose, start and stop time on ξ = φ, and confirm whatever is selected on fresh seeds
   against the **best** ABF burn-in, not only the matched one.
2. A three-panel convergence figure, ABF vs ABF + FR, for ξ = (φ, ψ), ξ = φ and ξ = ψ at one common setting.

Comparisons are ABF vs ABF + FR only (standing rule: no sham arm).

## 2. What "burn-in" means here

| knob | current | meaning |
|---|---|---|
| `init_equil_ps` | 20 | unbiased equilibration of the C7eq start (physics; not touched) |
| `abf_warmup_steps` | 5000 (5 ps) | linear bias ramp r(t) = min(1, t / t_warm) |
| `fr_start_steps` | 0 | FR's first event at 0.5 ps (FR already has no burn-in) |
| `abf_min_count` | 800 | per-box count for a trusted bin (not a ramp with 2048 walkers: it fills in one step) |

So the burn-in to shorten is the ABF ramp. In 2-D (φ, ψ) the histogram study (2026-09-30) found ramp 0 harmful
(heating to 318 K, +23.5 % I_F), ramp 1 ps ≈ ramp 5 ps (+0.96 % vs +0.45 %). That has not been tested in 1-D.

## 3. Fixed settings (every arm)

Projected 1-D ABF (`abf_project_periodic: true`), histogram estimator (adaptive box, L 4, c_min 800), K = 2048
walkers, T = 100 ps, dt 1 fs, γ 1 ps⁻¹, 300 K, FR every 0.5 ps with the uniform target on the CV circle, KDE
bandwidth 0.15, score clip 2, max event fraction 0.05, lineage reset 6 ps. The 2-D arms use the closed histogram
study's engine and base (`configs/alanine_histogram/alanine.yaml`, c_min 800) with the same knobs changed.

New engine option (both engines, bit-inert at its default 0 and dropped from the config hash there):
`fr_stop_steps`, FR events only at steps < `fr_stop_steps`. Tests: `tests/test_alanine_1d.py::test_fr_stop_default_hash_and_cutoff`.

## 4. Stages

Config `configs/alanine_burnin/alanine_burnin.yaml`; queue worker `scripts/alanine_burnin/run_queue.sh`; GPUs 2 and 3
(one process each; the allocation the user gave the v2 audit today). Both GPUs are shared with other users' jobs, so
wall-clock numbers are not measurements. **From 2026-12-03 16:37 UTC everything runs on GPU 3 alone** (user: GPU 3 became free; standing rule: a free GPU exists -> use only it). The GPU 2 worker loop was stopped and its running stage, `W_u10_w5`, was left to finish. At 18:36 UTC another user's job took about 59 GB on every GPU, GPU 3 included, so no GPU was free any more. Under standing rule 2 (every GPU occupied: at most two), a second worker was added at 19:02 UTC on GPU 2, the least loaded GPU (about 27 % utilisation). Both workers pop the same queue. Runs are deterministic per seed on these identical H200s, so the GPU assignment does not affect pairing.

**Stage W (exploratory, ξ = φ, seeds 0–15, the v2 init cache and rng stream, so every arm is paired with
`phi_pabf` / `phi_pabf_u02` / `phi_pabf_u15`).**

| ABF ramp | ABF | FR 0.02 | FR 0.05 |
|---|---|---|---|
| 0 ps | `W_abf_w0` | `W_u02_w0` | `W_u05_w0` (only if `W_abf_w0` is admissible) |
| 1 ps | `W_abf_w1` | `W_u02_w1` | `W_u05_w1` |
| 2 ps | `W_abf_w2` | `W_u02_w2` | `W_u05_w2` |
| 5 ps | v2 `phi_pabf` | v2 `phi_pabf_u02` | `W_u05_w5` |

FR starts at 0.5 ps (first opportunity) in every Stage W arm.

**Stage T (exploratory, ξ = φ, seeds 0–15), at the ramp w\* and rate r\* of the best Stage W FR arm.**
FR start 2, 5, 10 ps (no stop); FR stop 20 and 50 ps (start 0.5 ps). If r\* = 0.02 beats 0.05 at w\*, add rate 0.01
at w\* (the dose response is then not bracketed from below).

**Stage C (confirmation, fresh seeds: new init ensemble `init_seed` 5151, new dynamics stream `rng_seed` 20261203,
32 seeds, seed labels 100–131).**

* ξ = φ: the selected FR arm, the selected (best) ABF arm, and the ABF arm with the selected FR arm's ramp if that
  differs.
* ξ = ψ: ABF and ABF + FR with the selected FR arm's knobs (ramp, rate, start, stop).
* ξ = (φ, ψ): 2-D histogram ABF and ABF + FR with the same knobs.

The three-panel figure is drawn from Stage C. An interim version from the existing 5 ps / FR 0.02 arms (seeds 0–15)
is drawn first.

**Amendment A2 (2026-12-03 14:45 UTC, after reading `W_abf_w0` and `W_abf_w1`, before any Stage W FR arm finished).**
Shortening the ramp is strongly harmful to 1-D ABF: I_F +358 % (ramp 0) and +71 % (ramp 1 ps) vs ramp 5, 0/16 seeds
each. Ramp 0 heats to 395 K at 1 ps (ramp 1: 328 K at 2–3 ps), empties C7eq and overfills C7ax (62–71 % at 3–5 ps), and
those samples contaminate the cumulative estimate for tens of ps. The best ABF ramp is therefore at the long edge of
the grid. To keep "best ABF" from being an edge artefact, the ABF ladder is extended upward: **`W_abf_w10`** (ramp
10 ps) and its matched **`W_u02_w10`** (FR 0.02 from 0.5 ps). This adds candidates to both argmins of the frozen
selection rule and changes nothing else. Prediction: ABF ramp 10 lies within ±10 % of ramp 5 on I_F. It pays a
later start, but its transient at the end of the ramp is smaller.

**Amendment A3 (2026-12-03 15:20 UTC, after reading the ramp-0/1/10 ABF and FR 0.02 arms; no FR 0.05 arm read yet).**
* ABF ramp 10 ties ramp 5 on I_F (−1.4 % [−4.6, +1.3]). It is worse early (I_early +19 %) and much better later
  (I_mid −28 %, I_late −27 %, e_F(100) −22 %).
* FR 0.02 vs its matched ABF:

  | ramp | ΔI_F | Δe_F(100) |
  |---|---|---|
  | 0 | −0.8 % | +14.6 % |
  | 1 | −0.1 % | +13.9 % |
  | 5 | −5.7 % | −8.2 % |
  | 10 | −3.7 % | −17.2 % |

The best ABF ramp is again at the long edge. Added:
* **`W_abf_w20`** (ramp 20 ps), to bracket the ABF optimum. Prediction: I_F ≥ 10 % above ramp 10, because e_F stays
  above ~1 kJ/mol for most of the ramp.
* **`W_u05_w10`** (FR 0.05 at ramp 10), so the dose comparison exists at the new w\*. Prediction: ΔI_F vs matched ABF
  in [−8 %, +2 %], with a worse endpoint than FR 0.02.

Stage T starts once `W_u05_w10` and `W_u05_w5` are in. The short-ramp FR 0.05 arms (ramps 0, 1, 2) cannot plausibly
win: their matched ABF is 1.7–4.6× worse on I_F. They move to after Stage T. The selection is recomputed on the full
Stage W set at the end, and if it changes, Stage T is redone.

**Amendment A4 (2026-12-03 16:10 UTC, after `W_u05_w5` and `W_u05_w10`).** The selection rule now picks FR 0.05 at
ramp 5 (I_F 81.75). Its ΔI_F is −13.5 % [−14.9, −11.9] vs its matched ABF and −12.8 % [−14.5, −10.6] vs the best ABF
(ramp 10), 16/16 seeds both ways. This is exploratory and selected on these seeds. The dose response at ramp 5 is
−5.7 % (0.02), −13.5 % (0.05) and +14.4 % (0.15), so the optimum is not bracketed between 0.05 and 0.15. Added
**`W_u10_w5`** (rate 0.10, ramp 5, FR from 0.5 ps). It is a candidate for the frozen argmin like any other FR arm.
Prediction: worse than 0.05 on I_F and at the endpoint, better than 0.15. Stage T runs at w\* = 5 ps, r\* = 0.05. If
`W_u10_w5` beats 0.05, the selection uses it and Stage T is re-run at rate 0.10.

## 5. Metrics

* e_F(t): equilibrium-weighted, aligned L2 of the estimated PMF against the full reference marginal (1-D) or the raw
  97 × 97 reference (2-D, 8 kT mask), as in the earlier studies.
* Primary: I_F = ∫₁¹⁰⁰ e_F dt. Also I_early [1, 20], I_mid [20, 50], I_late [50, 100]; e_F at 5, 10, 20, 50, 100 ps.
* τ_ε: first t with e_F(s) ≤ ε for every save s in [t, t + 10 ps] (censored if none with t + 10 ≤ 100); ε = 0.5 and
  0.4 kJ/mol (φ). Reported with the number of censored seeds.
* Monitors: temperature at 1, 2, 5 ps, e_ξ, C7ax first hit and occupancy, D_cond (hidden coordinate),
  genealogical ESS, events per opportunity, clip fraction, applied circulation.
* Paired statistic: per-seed (b − a) / a, median, BCa 95 % CI, win rate (`alanine.metrics_ala.paired_bootstrap`).

**Amendment A1 (2026-12-03 ~14:50 UTC, user's clarification of "three-panel"; added while the first two Stage W
arms were running and before any of them was read).** The figure has three panels per CV: free energy, mean force,
and the ξ marginal against uniform. Two read-outs are added; they are reported for every arm and contrast but do
not change the primary I_F or the selection rule.

* **Mean-force error e_F′(t):** the applied (projected) field, i.e. the derivative of the reported PMF in 1-D
  (`mean_force − mean`) and its spectral gradient in 2-D (the Poisson-projected field the engine applies). It is
  scored as the equilibrium-weighted rms difference, in kJ/mol/rad, from a reference built from independent
  equilibrium samples. MBAR's central difference is not used, because its noise (1.26 kJ/mol/rad on φ) is as large as
  ABF's own error at 100 ps. The reference is the bin mean force the histogram estimator converges to:
  * φ: the exact-bias run `phi_oracle_c7eq`, window [20, 100] ps, 16 seeds.
  * ψ: the exact-bias run started at equilibrium, `psi_oracle_eq`, window [5, 50] ps, 4 seeds.
  * (φ, ψ): late window [50, 100] ps of three 2-D runs that are never scored on this read-out (`hA_c800_w1`,
    `hu02_t5`, `hu02_t20`); adaptive-box rule (c_min 800) on the pooled sums, then Poisson-projected.

  Checks:

  | reference | noise (weighted rms s.e., kJ/mol/rad) | its integral vs F_ref (kJ/mol) | rms vs MBAR central difference |
  |---|---|---|---|
  | φ | 0.022 | 0.14 | 1.15 (MBAR's own derivative noise 1.26) |
  | ψ | 0.085 | 0.17 | 1.55 (MBAR's own 1.70) |
  | (φ, ψ) | 0.18 | 0.52 (2-D reference noise floor 0.56) | 8.2 |
* **Marginal:** the total-variation distance of the instantaneous walker histogram of ξ from uniform, on 15° bins
  (1-D, 24 bins) or 30° × 30° cells (2-D, 144 cells). Finite-K floors at K = 2048: 0.042 (1-D) and 0.105 (2-D).

## 6. Selection rule (frozen now)

* Admissible arm: no failed seed and clip fraction < 1e-3.
* Best ABF = argmin of median I_F over admissible ABF arms {w0, w1, w2, w5}.
* Best FR = argmin of median I_F over admissible ξ = φ FR arms in Stages W and T plus the existing v2 FR arms.
  Ties within 1 % of each other go to the simpler arm (earlier start, no stop, lower rate, longer ramp).
* w\*, r\* for Stage T are the ramp and rate of the best Stage W FR arm.

## 7. Confirmation verdict (frozen now)

Primary contrast: **selected FR vs best ABF**, ΔI_F over the 32 fresh seeds, with the rules of the earlier alanine
studies (`scripts/analyze_fr_start_timing.py`): ACCELERATION_POSITIVE if median ≤ −10 % and the CI's upper end < 0;
SAFE_ACCELERATOR if in addition Δe_F(100) ≤ +5 % and the genealogy floors hold; NEUTRAL if |median| < 10 % and
|Δe_F(100)| ≤ 5 % (suffix _SIG if the CI excludes 0); HARMFUL if the CI's lower end > 0; otherwise INCONCLUSIVE.
Secondary: selected FR vs ABF with the same ramp; ψ and (φ, ψ) FR vs ABF at the selected knobs.

## 8. Predictions (written before any arm ran)

* **P1, ABF ramp on φ.** A shorter ramp helps 1-D ABF itself: w1 or w2 beats w5 on I_F by 5–15 % (the 5 ps ramp keeps
  e_F at 5.6 kJ/mol at 5 ps because C7ax is not found). w0 is worse than w1 (heating and early contamination), but
  less than in 2-D, because only one direction is biased.
* **P2, FR gain vs ramp.** The FR-vs-matched-ABF gain does **not** grow when the ramp is shortened: short-ramp ABF
  establishes faster by itself and leaves FR less to do. ΔI_F of FR 0.02 vs matched ABF at w1 lies in [−8 %, 0 %], and
  best FR vs best ABF lies within ±7 %. (The user's hypothesis predicts ≤ −10 %.)
* **P3, dose.** FR 0.05 has a better early error than 0.02 and a worse endpoint (0.15 was +68 % at the endpoint).
* **P4, timing.** Starting FR at ≥ 5 ps loses most of the gain. Stopping FR at 20 or 50 ps keeps the integrated gain
  and makes the endpoint no worse than ABF's.
* **P5, ψ.** FR is NEUTRAL or HARMFUL on F(ψ) at any ramp and slows the hidden φ coordinate (fewer φ > 0 walkers).
* **P6, (φ, ψ).** FR is NEUTRAL (|ΔI_F| < 5 %), as in the histogram study at the 5 ps ramp.

## 9. Results

### 9.1 Stages W and T (ξ = φ, seeds 0–15, paired with the v2 arms; exploratory, selection made on these seeds)

Scoreboard: `results/alanine_burnin/analysis/SCOREBOARD.md`. Medians over 16 seeds. ΔI_F is the paired median with
BCa 95 % CI and the win count. e_F in kJ/mol. Mean force is in kJ/mol/rad (I = ∫₁¹⁰⁰ e_mf dt).

**ABF ramp (burn-in) on φ.**

| ABF ramp | I_F | I_early [1,20] | I_mid [20,50] | e_F(50) | e_F(100) | ΔI_F vs ramp 5 |
|---|---|---|---|---|---|---|
| 0 ps | 437.0 | 251.4 | 148.5 | 1.52 | 0.438 | +358 % (0/16) |
| 1 ps | 163.8 | 87.8 | 47.3 | 0.99 | 0.377 | +71 % (0/16) |
| 2 ps | 131.3 | 66.0 | 38.2 | 0.85 | 0.365 | +38 % (0/16) |
| 5 ps (v2) | 94.9 | 54.6 | 20.5 | 0.57 | 0.296 | — |
| **10 ps** | **93.6** | 64.7 | 14.6 | 0.34 | 0.241 | −1.4 % [−4.6, +1.3] (10/16) |
| 20 ps | 117.5 | 84.0 | 22.5 | 0.29 | 0.200 | +25 % (0/16) |
| exact bias (oracle) | 31.4 | 13.2 | 8.1 | 0.22 | 0.180 | |

On φ, a shorter burn-in is harmful to ABF. Ramps 0 and 1 heat the system to 395 K and 328 K at 1 ps. They empty
C7eq, overfill C7ax, and the resulting error is not undone within 100 ps. The best I_F ramp is 10 ps, bracketed by
5 and 20 ps. The longer ramps trade early error for the endpoint: ramp 20 has the lowest ABF endpoint, 0.200.

**FR vs matched-ramp ABF, and dose.** ΔI_F / Δe_F(100), FR from 0.5 ps, never stopped:

| ramp \ rate | 0.02 | 0.05 | 0.10 | 0.15 |
|---|---|---|---|---|
| 0 | −0.8 % / +14.6 % | −1.9 % / +24.5 % (HARMFUL) | | |
| 1 | −0.1 % / +13.9 % | −3.4 % / +17.2 % (HARMFUL) | | |
| 2 | −4.5 % / +4.2 % | −8.6 % / −2.2 % | | |
| 5 | −5.7 % / −8.2 % | **−13.5 % [−14.9, −11.9] 16/16 / −23.9 %** | −5.0 % / −3.2 % | +14.4 % / +68 % |
| 10 | −3.7 % / −17.2 % | −0.7 % / −19.0 % | | |

FR's gain grows with the ramp length: the shorter the burn-in, the less FR helps. The short-ramp FR 0.05 arms (ramps 0, 1 and 2) ran last, at 00:16 UTC on 2026-12-04. With them in, the selection over the full Stage W set is unchanged, so Stage T did not need a re-run (Amendment A3). At ramp 5 the dose optimum is
bracketed at 0.05. The gain lies entirely after 20 ps. FR 0.05 at ramp 5 vs ABF ramp 5:
* I_early −0.8 %, I_mid −26.8 %, I_late −33.6 %
* mean force: I −28.2 %, endpoint −35.7 %
* marginal TV: neutral (−0.3 %)

**Timing at ramp 5, rate 0.05 (Stage T).**

| FR window | I_F | ΔI_F vs ABF ramp 5 | Δe_F(100) vs ABF ramp 5 | ΔI_F vs best ABF (ramp 10) |
|---|---|---|---|---|
| 0.5 → 100 ps | 81.75 | −13.5 % (16/16) | −23.9 % | −12.8 % [−14.5, −10.6] 16/16 |
| 2 → 100 | 84.66 | −12.5 % (16/16) | −24.2 % | −10.5 % |
| 5 → 100 | 84.92 | −10.2 % (16/16) | −23.2 % | −9.2 % |
| 10 → 100 | 85.54 | −9.6 % (16/16) | −20.2 % | −9.1 % |
| 0.5 → 20 | 84.36 | −9.8 % (16/16) | −16.5 % | −10.6 % (endpoint +1.3 %) |
| 0.5 → 50 | 81.52 | −13.7 % (16/16) | −25.8 % | −13.8 % |

FR's effective window is roughly 0.5–50 ps. Events during the ramp itself (0.5–5 ps) add about 3 points of ΔI_F,
even though I_early does not move. The gain is paid out later. FR after 50 ps neither helps nor hurts on φ; there is
no late penalty to remove, unlike WCA. Stopping at 50 ps ties with never stopping (81.52 vs 81.75, within 1 %). The
tie goes to the simpler arm, so the frozen rule selects **FR 0.05, ramp 5, from 0.5 ps, no stop**
(`W_u05_w5`). Best ABF is **ramp 10** (`W_abf_w10`).

Caveat on the endpoint. The selected FR arm's e_F(100), 0.210, is −11 % against the best-I_F ABF but +5 % against
ABF ramp 20 (0.200), whose I_F is 44 % worse. No ABF ramp in this set has both a low I_F and a low endpoint. The
exact-bias oracle (I_F 31.4) shows that neither method is close to the floor.

**Predictions.**
* **P1 FALSIFIED.** Shorter ramps hurt ABF: +38 to +358 %.
* **P2.** First half held: the FR gain does not grow when the ramp is shortened. It shrinks to −0.1 % at ramp 1.
  Second half falsified: best FR vs best ABF is −12.8 %, not within ±7 % (exploratory, selection-biased; Stage C
  tests it).
* **P3 FALSIFIED.** At ramp 5, FR 0.05 is better than 0.02 at the endpoint (0.210 vs 0.263) and no better early.
* **P4.** Mostly falsified. A start at 5 ps keeps 75 % of the gain, not "loses most". A stop at 50 ps keeps all of
  it. A stop at 20 ps keeps 73 %, with the endpoint no worse than ABF's.

**Answer to the burn-in question on φ.** The FR advantage was small because of the dose, not because of a long
burn-in. Shortening the ABF ramp hurts ABF and removes the FR gain. Raising the FR rate from 0.02 to 0.05 at the
standard 5 ps ramp more than doubles it.

### 9.2 Stage C (fresh seeds 100–131; confirmatory)

Fourteen stages were queued at 18:02 UTC. They ran on GPU 3, and on GPU 2 from 19:02 (see the compute note), and
finished at 23:41 UTC. Every run has rc 0 and clip 0. Blocks A (100–115) and B (116–131) are pooled into 32 paired
seeds. The selection (§6) was frozen before any Stage C run started, and no knob was changed after that.

**Primary (§7): selected FR (0.05, ramp 5, from 0.5 ps, no stop) vs best ABF (ramp 10), ξ = φ.**

| metric | ABF ramp 10 | FR | paired change, median [BCa 95 %] wins/32 |
|---|---|---|---|
| I_F [1,100] | 92.92 | 81.88 | **−11.6 % [−13.0, −9.2] 32/32** |
| I_early / I_mid / I_late | 64.6 / 14.4 / 13.9 | 54.9 / 14.5 / 12.9 | −14.5 % 32/32 / +1.3 % [−2.1, +2.9] / −7.0 % 29/32 |
| e_F(100) | 0.234 | 0.212 | −8.1 % [−11.4, −6.1] 28/32 |
| mean force I / e(100) | 57.1 / 0.223 | 50.6 / 0.177 | −10.5 % 30/32 / −20.1 % 27/32 |
| TV to uniform, mean / @100 | 0.187 / 0.048 | 0.175 / 0.054 | −6.6 % 32/32 / +12.3 % [+4.9, +22.9] 8/32 |

**Verdict: SAFE_ACCELERATOR, confirmed on fresh seeds.** The exploratory estimate on seeds 0–15 was −12.8 %, so
selection inflated it by only about one point. Against the best ABF, FR wins early (a 5 ps instead of a 10 ps ramp,
without the mid-run plateau that ABF ramp 5 has) and late. Between 20 and 50 ps it ties with ABF ramp 10.

At 100 ps, FR's walker histogram is a little less flat: 0.054 vs 0.048, both near the 0.042 floor for independent
walkers. This is consistent with clone correlation adding histogram noise. It is not a free-energy effect: e_F and
the mean force are better at the same time.

**Secondary: ABF vs ABF + FR at the matched ramp (5 ps), the three-CV contrast** (figure
`fig_convergence_confirm_matched_grid.png`):

| ξ | ΔI_F | Δe_F(100) | ΔI mean force | Δe mean force(100) | ΔI TV | verdict |
|---|---|---|---|---|---|---|
| (φ, ψ) | −0.0 % [−0.8, +0.8] 17/32 | −0.1 % | −2.0 % [−2.5, −1.2] 26/32 | −0.5 % | −0.1 % | NEUTRAL |
| φ | **−13.0 % [−14.9, −11.8] 32/32** | −27.7 % [−29.7, −25.6] 32/32 | −28.4 % 32/32 | −40.3 % 32/32 | +0.9 % | SAFE_ACCELERATOR |
| ψ | +0.3 % [+0.2, +0.6] 3/32 | +0.9 % | +0.7 % | +1.5 % | −8.1 % [−9.5, −6.8] 32/32 | NEUTRAL_SIG |

* **ψ.** FR flattens the ψ marginal (TV −8 %), but F(ψ) does not improve: its error stays at 2.2 kJ/mol, the
  φ < 0 conditional. FR also slows the hidden φ coordinate. The φ > 0 walker mass at 100 ps falls from 0.090 to
  0.064, −28.8 % [−32.1, −24.4], lower on 32/32 seeds (time average over [20, 100] ps: −21.1 %, 32/32).
* **(φ, ψ).** FR at 0.05 is as neutral as 0.02 and 0.15 were in the histogram study.
* **φ.** The gain does not come through the marginal. Averaged over the run, FR's TV is neutral (+0.9 %): it is lower
  than ABF's at 5–25 ps and higher at 30–60 ps. Meanwhile the ABF mean-force error stalls at about 0.9 kJ/mol/rad
  between 10 and 35 ps, and FR removes that stall. This matches Stage T: FR's useful window is the first ~50 ps,
  and its early events count most.
* **Ramp replication.** ABF ramp 10 vs ramp 5 replicates on fresh seeds: ΔI_F −1.7 %, Δe_F(100) −19.9 % 32/32.

**Predictions.** **P5 CONFIRMED**: neutral on F(ψ), and the hidden φ coordinate is slowed. **P6 CONFIRMED**:
neutral on (φ, ψ). The secondary half of P2 (best FR vs best ABF within ±7 %) is **falsified on fresh seeds**:
−11.6 %.

### 9.3 Answer

* **Burn-in.** For alanine, the burn-in is not what hides FR's advantage. Shortening the ABF ramp hurts ABF (ramps 0–2
  are 38–358 % worse) and also removes FR's gain. FR 0.02 at ramp 1 gives −0.1 %, and FR 0.05 at ramp 1 is HARMFUL at
  the endpoint.
* **Dose.** What held the gain down was the dose. FR 0.05 from the start of a 5 ps ramp gives:
  * vs the same ABF: −13 % I_F and −28 % endpoint
  * vs the best ABF ramp: −12 % I_F, confirmed on 32 fresh paired seeds, all 32 winning
* **Three-CV contrast.** The gain exists only for the good 1-D CV φ. On the full (φ, ψ) CV, FR is neutral. On the
  incomplete CV ψ, FR is neutral on the free energy and slows the hidden φ coordinate, as the theorem's corollary
  predicts.
* **Limits.**
  * The baseline is the uniform-ramp ABF family, ramps 0–20 ps. Other burn-in schemes were not tried.
  * Endpoint caveat: on seeds 0–15, ABF ramp 20 reaches 0.200 at 100 ps vs FR's 0.210, but at a 44 % worse I_F.
    Ramp 20 was not re-run on the fresh seeds.
  * The exact-bias oracle (I_F 31) is far below both methods, so there is room left for something better.
