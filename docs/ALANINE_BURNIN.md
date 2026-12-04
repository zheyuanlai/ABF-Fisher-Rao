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

## 10. Why is the φ marginal of ABF + FR *less* uniform than ABF's? (opened 2026-12-04 ~01:00 UTC)

The user noticed the third panel of the φ row: ABF + FR's TV distance to uniform is below ABF's at 5–25 ps and above
it at 30–60 ps (ΔI_TV +0.9 % [−0.3, +2.1]; vs ABF ramp 10, ΔTV(100) +12.3 % [+4.9, +22.9]). Meanwhile e_F is
−13 % and the mean force −28 %. The working hypothesis had been: FR gives a flatter marginal, hence a better mean
force. Offline diagnostics on the Stage C φ arms (32 seeds, `scripts/diag_alanine_phi_marginal.py`) come first. Two
GPU runs then test the explanation those diagnostics suggest.

### 10.1 Pre-registration of the two runs (written before either started)

Both runs use seeds 100–115 (block A, the same init and RNG as `C_phi_*_A`), FR 0.05 or ABF, ramp 5 ps.

* **`M_fr_rec_A`**: the `C_phi_fr_A` configuration, run to 60 ps with `record_fr_hist` on. The recorder keeps the
  φ bin counts just before and just after every FR opportunity; it draws no random number and changes no state.
  * Check: its saves are bitwise equal to `C_phi_fr_A` for 0–60 ps.
  * P-M1: the FR step itself lowers the binned TV (24 bins of 15°) and the KDE KL to uniform at ≥ 95 % of
    opportunities after 5 ps. Its direct effect is small: |ΔTV| per opportunity ≤ events / N ≈ 0.003.
* **`M_abf_disc_A`, `M_fr_disc_A`**: ABF and FR with the ABF accumulators fs and cs multiplied once by 0.05 at
  10 ps. The mean force fs/cs is unchanged at that instant; the 0–10 ps transient samples then weigh like 0.5 ps of
  new samples.
  * Explanation under test: FR's later barrier samples are nearly unbiased, while ABF's are biased in the direction
    that cancels the 0–10 ps contamination (§10.2). Hence:
  * P-M2a: FR + discount has a smaller uniform-weighted F error and a smaller barrier error at 30–60 ps than
    plain FR (`C_phi_fr_A`).
  * P-M2b: FR + discount's marginal TV over [30, 60] ps is no longer above ABF + discount's
    (median ΔI_TV[30, 60] ≤ 0).
  * P-M2c: FR + discount keeps an e_F advantage over ABF + discount (median ΔI_F[1, 100] < 0).
  * Falsifier: if FR + discount still has the larger TV in [30, 60] with barrier errors like plain FR's, the
    transient-memory explanation is wrong.

### 10.2 Offline diagnostics (Stage C φ arms, 32 seeds; `results/alanine_burnin/marginal_diag/`)

Tables are in `DIAG.md`; the figure is `fig_marginal_mechanism.png`. Read in order:

1. **The gap is real, and confined to 30–60 ps.** Paired over the window [30, 60] ps, FR's per-seed TV is **+25.4 %
   [+22.4, +29.0], 0/32**. Over [5, 25] ps it is −7.0 % (32/32), so the full-run integral (+0.9 %) hides both.
2. **The gap is not finite-K noise or clone correlation.** The histogram pooled over all 32 seeds has a floor of about
   0.008 and shows the same gap: 0.063 vs 0.105 at 40 ps.
3. **The gap sits in the bias, not in the walkers' lag behind it.** Take the equilibrium marginal of each arm's
   current bias, exp(−(F − B_t)/kT): FR's is less uniform, +45 % over [30, 60]. FR's walkers sit *closer* to the
   equilibrium of their own bias: the TV between the walkers and that marginal is −30 % over [30, 60] and −18 % over
   [5, 25], 32/32 both. So FR does relax the walker population faster, but towards the current bias's equilibrium,
   which is not uniform while the bias is still wrong.
4. **The two panels weight φ differently.** e_F weights by the equilibrium ν; TV weights uniformly. With uniform
   weighting, FR's F error is +27 % over [30, 60]; with ν weighting it is −36 %. ν is about 98 % on φ < 0. Uniformly
   weighted, more than half the circle is two barriers (38 and 62 kJ/mol) around the φ > 0 island (C7ax/αL).
5. **Where FR wins: the C5–C7eq shoulder, φ ≈ −100°.** At 30 ps, the bin at −98° carries 0.41 of ABF's total
   ν-weighted squared mean-force error of 0.74; FR's is 0.09.
   * FR has no more samples there (ratio 1.00–1.03); its samples are better.
   * The force there depends on the hidden ψ. Under the unbiased equilibrium 38 % of walkers at φ ≈ −98° have β-type ψ,
     which comes from C5. Walkers held flat in φ across the bin should show 45 % (§11.3 correction).
   * At 20–30 ps ABF has 27–30 % and FR 40–44 %. FR adds 12–21 % more samples to the under-populated C5 basin, and
     those walkers feed the shoulder with the missing ψ population.
6. **Where FR loses: the two barriers around the φ > 0 island.** Both carry ±12–30 kJ/mol of error from samples
   taken in the first 10 ps, while the walkers were being driven across them.
   * The cumulative estimator never forgets those samples.
   * After 15 ps, FR's new barrier samples are nearly unbiased (|error| ≤ 0.5 kJ/mol per window), so the transient
     error only dilutes away.
   * ABF's new barrier samples are biased by −0.6 to −0.9 (φ ≈ 0) and +1.3 to +2.7 kJ/mol (φ ≈ 120°), exactly the
     direction that cancels the transient. ABF's walkers are still draining the over-filled island against their
     bias.
   * At 30 ps the far-barrier error is −0.38 (ABF) vs −2.19 kJ/mol (FR). FR's bias holds the island about 2 kJ/mol
     too low in F, so FR's walkers over-fill it: 0.105 vs 0.063 seed-pooled TV at 40 ps.
   * The island has ν ≈ 1 %, so e_F barely registers this.
7. **The same mechanism appears in both regions.** FR's later samples are closer to conditional equilibrium
   everywhere. In the shoulder, ABF's sample bias has the same sign as the transient error and causes the plateau.
   On the barriers, ABF's sample bias has the opposite sign and cancels it.

**Revised mechanism (for alanine ξ = φ).** The chain is not "FR → flatter marginal → better mean force". It is:
FR → walker population closer to the equilibrium of the current bias → force samples closer to conditional
equilibrium, including the hidden ψ mix → better mean force where ν lives. The marginal's distance to *uniform* is
dominated by how fast the ν ≈ 0 barriers forget the 0–10 ps transient, and there ABF's lag happens to help. §10.1
tests this.

### 10.3 Results of the two runs (2026-12-04, 03:14–04:49 UTC, GPU 3; seeds 100–115)

Tables are in `DIAG.md` (sections "Discount test" and "FR-event recorder"). The figures are
`fig_marginal_discount.png` and `fig_fr_step.png`.

**Bitwise check: FAILED, and the recorder is not the cause.** `M_fr_rec_A` differs from `C_phi_fr_A` by
8.9e-16 kJ/mol in the PMF at save 0, before any FR event, and the difference grows chaotically to 0.23 at 9 ps.
* The two discount arms run the reference code path exactly until 10 ps. They show the same divergence: 6.7e-16
  at save 0 and 0.16–0.24 at 9 ps.
* The cause is cross-process GPU round-off (float64 atomic adds in the histogram accumulation), not the new code.
  The CPU test `test_fr_hist_recorder_and_discount` shows the recorder is bit-inert within one process.
* The check as pre-registered assumed cross-process determinism, which this engine does not have on the GPU.
  Arms with the same seeds are therefore paired statistically, not bitwise. That has always been true of the
  Stage C contrasts too.
* As a statistical replicate, the recorder run matches `C_phi_fr_A`: ΔI TV[5, 60] +0.0 % [−1.1, +0.5], ΔI e_F
  −0.5 % [−1.3, −0.0].

**P-M1: PASS.** After 5 ps, 1744 of 1760 FR opportunities fire at least one event.
* The FR step lowers the binned TV in 99.8 % of them and the KDE KL in 100 %.
* The size prediction was off: the median ΔTV is −0.0039 per step, not ≤ 0.003. The median step has 8 events and
  8/2048 = 0.0039, so the bound events/N holds; my "≈ 0.003" assumed about 6 events.
* Summed over 5–60 ps, FR's own pushes lower the TV by 0.483 (seed median). The MD between FR steps raises it by
  0.345 net. By window (MD / FR):
  * 5–10 ps: +0.418 / −0.071. This is the transient right after the ramp ends, when the walkers flood the island.
  * 10–30 ps: −0.102 / −0.256.
  * 30–60 ps: +0.044 / −0.155. Here the dynamics pull the walkers back toward their bias's equilibrium, undoing
    about a third of FR's pushes.
* So the non-uniformity of FR's marginal is made between FR steps, by the dynamics under the bias, never by the FR
  step itself.

**Where FR moves walkers (new, recorder).** Net change of a region's walker fraction per FR step, in units of
1e-4 of N (seed median):

| region | uniform share | 5–15 ps | 15–30 ps | 30–45 ps | 45–60 ps |
|---|---|---|---|---|---|
| C5 (φ < −105° or > 135°) | 0.333 | +37.6 | +35.9 | +19.4 | +9.0 |
| shoulder/C7eq (−105° to −30°) | 0.208 | +11.5 | +20.9 | +12.0 | +7.6 |
| barrier0 (−30° to 45°) | 0.208 | +10.0 | −3.0 | −5.0 | −3.1 |
| C7ax island (45° to 90°) | 0.125 | −63.6 | −42.0 | −19.4 | −11.4 |
| barrier120 (90° to 135°) | 0.125 | +3.8 | −10.3 | −6.2 | −2.9 |

* **15–30 ps.** Both arms' walkers under-fill C5 (−0.206 ABF, −0.173 FR against uniform) and over-fill the island
  (+0.175 / +0.165). FR removes walkers from the island and puts them into C5 and the shoulder.
* That move crosses the 62 kJ/mol barrier at φ ≈ 120–135° (and the 38 kJ/mol one at φ ≈ 0). ABF's walkers have to
  drain the island by diffusing over those barriers. This is the "FR walkers closer to their own bias's
  equilibrium" result of §10.2 (tv_lag −18 % at 5–25 ps): FR shortcuts that barrier-limited drain.
* **30–60 ps.** FR's walkers sit at the equilibrium of FR's bias:
  * C5 −0.051 vs −0.054;
  * island +0.056 vs +0.060.

  ABF's walkers look almost uniform (C5 −0.006, island +0.036), but ABF's own bias equilibrium already *favours* C5
  (+0.051). ABF's walkers are still lagging behind it. ABF's flatter marginal at 30–60 ps is a snapshot of a lag,
  not of a better bias.

**Discount arms (P-M2).**

| contrast | ΔI e_F [1,100] | ΔI e_F [30,60] | ΔI e_F uniform [30,60] | ΔI mean force [10,30] | ΔI mean force [30,60] | ΔI TV [30,60] |
|---|---|---|---|---|---|---|
| FR+disc vs FR | +11.6 % [+7.8, +14.2] 1/16 | +47.3 % 0/16 | −9.2 % [−16.7, −4.9] 14/16 | +47.4 % 0/16 | +46.0 % 1/16 | −6.5 % [−9.5, −0.8] 12/16 |
| ABF+disc vs ABF | −0.4 % [−1.8, +1.2] 9/16 | −16.4 % 16/16 | +6.8 % 3/16 | +53.9 % 0/16 | −31.7 % 16/16 | +75.8 % 0/16 |
| **FR+disc vs ABF+disc** | **−3.8 % [−8.1, +1.7] 11/16** | +9.2 % [−3.9, +17.5] 6/16 | +4.1 % 4/16 | −23.9 % [−30.5, −20.5] 16/16 | +15.0 % [+1.5, +31.0] 4/16 | **−33.4 % [−36.5, −28.9] 16/16** |
| FR vs ABF (block A) | −12.0 % [−14.2, −10.7] 16/16 | −35.7 % 16/16 | +32.5 % 0/16 | −19.6 % 16/16 | −43.2 % 16/16 | +26.3 % 0/16 |

* **P-M2a: PARTIAL.**
  * FR + discount has the smaller uniform-weighted F error at 30–60 ps (−9.2 %, 14/16).
  * barrier0's error shrinks: +1.91 → −0.76 kJ/mol at 30 ps.
  * barrier120's error keeps its size but flips sign: −2.25 → +2.33 at 30 ps, −0.96 → +1.05 at 60 ps.
* **P-M2b: PASS.** With the 0–10 ps samples discounted, FR's marginal is *more* uniform than ABF's over [30, 60]:
  −33.4 %, 16/16. The equilibrium marginal of FR's bias is no longer less uniform than ABF's (+4.9 % [−0.3, +18.4],
  against +54.6 % without the discount). The TV gap of §10.2 is caused by how each arm's estimator carries the
  0–10 ps transient.
* **P-M2c: FAIL.** FR + discount keeps no clear e_F advantage: −3.8 % [−8.1, +1.7], 11/16. Its mean-force
  advantage survives at 10–30 ps (−23.9 %, 16/16) but reverses at 30–60 ps (+15.0 % [+1.5, +31.0], 4/16).
* **Falsifier: not triggered.** FR + discount does not have the larger TV, and its barrier errors are not FR's.

**Caveat: the discount is not a clean removal of the transient.**
* At 11 ps both discounted arms briefly reach e_F ≈ 0.2 kJ/mol, then climb to about 2 kJ/mol at 15 ps (left panel
  of `fig_marginal_discount.png`).
* The estimator, now dominated by a few picoseconds of samples, reacts fast and sets off a second transient. The
  bias over-corrects and over-fills C5 in both arms:
  * walkers +0.199 / +0.116 against uniform at 15–30 ps;
  * bias equilibrium +0.112 / +0.121 at 30–60 ps.
* The shoulder's β-ψ fraction falls to 0.18 / 0.20 at 15 ps, against 0.46 / 0.56 without the discount.
* Window mean forces at 10–15 ps err by −3.7 / −2.6 kJ/mol (shoulder) and +7.6 / +5.6 (barrier120).
* So P-M2c tests FR in a *different* regime, one with an over-filled C5. It is not a test of a cleaner version of the
  same run.

**What the discount arms add.**
* In that regime C5 has no deficit for FR to fill. FR now moves walkers *out* of C5: cumulative C5 samples are
  0.87–0.90 of ABF + discount's, against 1.17 without the discount.
* The shoulder's β-ψ fraction is the same in both arms (0.43–0.44 vs 0.46–0.48 at 30–45 ps; flat-φ target 0.45,
  corrected in §11.3).
* FR's mean-force advantage is gone after 30 ps.
* FR flattens the marginal by a third here and buys nothing for the mean force at 30–60 ps. That is a direct
  counterexample to "flatter marginal ⇒ better mean force" as a global statement.

### 10.4 Answer to section 10

1. **Each FR step makes the marginal more uniform** (99.8 % of steps). FR's less-uniform marginal at 30–60 ps comes
   from the dynamics under the bias, between FR steps.
2. **The hypothesis holds in a local, time-resolved form.**
   * Between 5 and 25 ps FR's marginal *is* flatter (TV −7.0 %, 32/32). The mean-force gain is built in this window:
     FR's window samples at the shoulder err by −0.24 to +0.48 kJ/mol over 15–30 ps, against ABF's −1.1 to −1.7.
   * FR moves walkers out of the over-filled C7ax island, past the barriers that ABF's walkers must diffuse over,
     into the under-filled C5 basin and the shoulder.
   * The C5 walkers bring the β-ψ population that the shoulder's mean force needs: FR 0.40–0.46 vs ABF 0.27–0.31 at
     20–30 ps, flat-φ target 0.45. (This line first said "equilibrium 0.38"; §11.3 explains why 0.45 is the right
     reference. The conclusion is unchanged: ABF is under-filled and FR is near the target.)
   * So faster marginal relaxation does drive the mean-force gain. The relevant target is the bias's equilibrium in
     the regions where ν lives, not global uniformity.
3. **After 30 ps the TV ordering flips for reasons e_F cannot see.**
   * FR's walkers sit at the equilibrium of a bias that still remembers the 0–10 ps error at the island's barriers.
     FR's later barrier samples are nearly unbiased, so nothing cancels that error.
   * ABF's walkers look uniform only because they lag a bias that already over-corrects toward C5.
   * The island and its barriers hold about 1 % of ν, so this shows in TV and in the uniform-weighted F error, not
     in e_F.
4. **A flatter marginal is not sufficient.** In the discount regime FR flattens the marginal by 33 % and gains
   nothing in mean force after 30 ps, because the region it fills does not lack a conditional population.

**Revised statement.** FR accelerates the mean force when it moves walkers into an under-filled region whose
walkers carry conditional (hidden-coordinate) information the estimator is missing, faster than barrier crossing
would. Global TV to uniform is not a progress measure for this. It can rise while the gain accrues, from bias
error at ν ≈ 0 barriers (plain arms after 30 ps). It can fall with no gain at all (discount arms). For ξ = φ the
convergence figure's third panel should therefore be read only together with the uniform- and ν-weighted F
errors. The time-resolved TV contrast ([5, 25] vs [30, 60]) is the honest summary, not the full-run integral.

The evidence that the C5 refill is what carries the shoulder gain is associational: two regimes, one with a C5
deficit and a gain and one without either. No arm intervened on the C5 refill alone. Per the project rule, no
matched-turnover arm was run.

## 11. Movies v2 and a provenance test of the C7ax → C5 reallocation (opened 2026-12-04 ~06:30 UTC)

User request (2026-12-04): Ramachandran movies of ABF vs ABF + FR for ξ = (φ, ψ), φ and ψ on the corrected engines
(the October movies predate the v2 1-D fix), highlighting for ξ = φ the C7ax → C5 population reallocation of §10.
§10.4 left one gap: the link between FR's C5 refill and the shoulder's mean-force gain was only associational.

### 11.1 Runs (written before any of them started)

Six runs: the Stage C block-A arms (seeds 100–115, init_seed 5151, rng 20261203; FR 0.05 vs ABF, both ramp 5 ps),
re-run with output-only records. Configs: `configs/alanine_movie/alanine_movie_v2{,_2d}.yaml`. Every stage hashes equal
to its Stage C arm: 95dbca79934c / 98f42bf453ab (φ), 3e45587530bd / 5d95512d669c (ψ), 23b818c3aa7b / 780e989bf4cf
(2-D).
* **Movie seed.** Fixed before the runs in `results/alanine_burnin/movie_seed_choice.json`: in each CV, the block-A seed
  whose Stage C paired ΔI_F is closest to the block median. φ: seed 112 (−12.6 %, median −12.0 %); ψ: seed 111
  (+0.4 %); (φ, ψ): seed 104 (−0.0 %). Its snapshots are stored every 0.1 ps. The runs are not bitwise replays of
  Stage C (§10.3), so the movie seed's realised contrast is reported next to the 16-seed block.
* **Provenance (φ runs only, new `record_provenance`, bit-inert, test
  `test_provenance_record_is_inert_and_partitions_the_samples`).** Every walker carries a tag:
  * 0 = never replaced by FR;
  * 1 = born by FR in C5 (φ < −105° or > 135°);
  * 2 = born in the shoulder/C7eq (−105° to −30°);
  * 3 = born elsewhere.

  The ABF samples are accumulated per tag, every step: count, force sum, and count with β-type ψ (ψ ≥ 110° or
  < −150°). So are the regions of every death and birth.

### 11.2 Questions and predictions

Shoulder = the φ bins with centres in [−105°, −90°). Window = 15–30 ps (cumulative-accumulator differences), seeds
pooled unless stated.

* **P-V1 (gross flow).** In 5–30 ps, at least 60 % of FR deaths are at φ ∈ [−30°, 135°) (barrier0, C7ax island,
  barrier120) and at least 60 % of births are in C5 ∪ shoulder.
* **P-V2 (who carries the β-ψ excess).** Let f_ABF be ABF's β-ψ fraction among shoulder samples in the window. FR's
  excess is E = n_β,FR − n_FR f_ABF. The part carried by C5-born walkers is B = n_β,born − n_born f_ABF, where
  "born" means tag 1. Prediction: B / E ≥ 0.5. The C5-born walkers carry at least half of FR's excess β-ψ samples
  at the shoulder.
  * Falsifier: B / E < 0.25. The excess would then sit in native walkers: FR would act by removing walkers that would
    have reached the shoulder with α-type ψ, or through its different bias, not by adding β carriers.
  * Also reported:
    * native-only β fraction (FR) vs f_ABF;
    * the share of shoulder samples from tag 1 / 2 / 3;
    * per-seed B / E.
* **P-V3 (mean-force accounting, secondary).** The windowed shoulder mean force from FR's native samples alone lies at
  least halfway from FR's all-sample value toward ABF's:
  |m_native − m_all| ≥ 0.5 |m_ABF − m_all|. This is accounting, not an intervention: removing samples does not
  replay the dynamics.

No sham or matched-turnover arm is run (project rule); the test is provenance accounting inside the ABF vs ABF + FR
pair.

### 11.3 Results, ξ = φ (runs 06:10–06:54 UTC, GPUs 2–3; `results/alanine_movie_v2/provenance/PROVENANCE.md`)

The ψ and (φ, ψ) results are in §11.5. Movie guide: `docs/ALANINE_MOVIES_V2.md`.

**Replicate check.** Paired ΔI_F[1, 100] in these runs: −12.6 % [−13.9, −10.9], 16/16 (Stage C block A median
−12.0 %). The provenance record is bit-inert (unit test), so these runs are a fresh statistical replicate of Stage C,
not a different experiment. The movie seed 112 realises ΔI_F −12.4 %.

**A correction to §10: the shoulder's β-ψ target is 0.45, not 0.38.**
* The four shoulder cells (centres −104°, −100°, −97°, −93°) have P(β | φ) = 0.64, 0.50, 0.39, 0.25.
* 0.384 is the ν-weighted pool. ν puts most of the bin's weight on the α-rich cells near −93°.
* A flat-φ bias holds the walkers evenly across the four cells: realised cell shares are 0.24–0.27 in both arms at
  every window. Their β fraction should therefore converge to the flat average, 0.446 (0.444–0.453 with the
  realised shares).
* Both arms do approach 0.45 late (45–60 ps: ABF 0.414, FR 0.430). §10's statements are corrected in place. The
  conclusion is unchanged and sharper: at 15–30 ps ABF is 0.14 under the target and FR 0.02 under it.

**P-V1 (gross flow): PASS.** Over 5–30 ps (11 771 events, 16 seeds):
* 100 % of FR deaths are at φ ∈ [−30°, 135°): 70.9 % in the C7ax island, 16.5 % on barrier0, 12.6 % on
  barrier120, none in C5 or the shoulder.
* 75.4 % of births are in C5 ∪ shoulder: 51.2 % in C5, 24.2 % in shoulder/C7eq, 14.6 % on barrier0, 10.0 % on
  barrier120, none in the island.
* By 30 ps, 36 % of walkers are FR-born (seed median); 20 % were born in C5. By 100 ps: 52 % and 28 %.

**P-V2 (who carries the β-ψ excess): PASS.** B / E = 0.72 in 15–30 ps (per-seed median 0.72; E > 0 in 16/16
seeds).

| window (ps) | f ABF | f FR all | f FR native | f FR born in C5 | B / E |
|---|---|---|---|---|---|
| 5–15 | 0.286 | 0.363 | 0.316 | 0.740 | 0.62 |
| 15–30 | 0.308 | 0.423 | 0.347 | 0.646 | **0.72** |
| 30–45 | 0.366 | 0.413 | 0.376 | 0.528 | 0.86 |
| 45–60 | 0.414 | 0.430 | 0.415 | 0.487 | 1.16 |

(target 0.446 in every window)
* FR does not take more shoulder samples than ABF (FR / ABF 1.07, 0.98 at 15–30, 30–45 ps). It takes different ones.
* C5-born walkers supply a quarter of the shoulder samples (24.6 % at 15–30 ps) at a β fraction of 0.65. They
  overshoot the target, because they arrive from C5 with β-type ψ that has not yet relaxed.
* FR's native walkers sit at 0.347, slightly above ABF (0.308) but well under target. So FR's native walkers are
  still under-filled; the mix of the two populations lands near the target.

**P-V3 (mean-force accounting): PASS, moved = 0.62.** Segment error of the windowed shoulder mean force (kJ/mol,
15–30 ps): ABF −0.75, FR all −0.02, FR native only −0.47, FR born-in-C5 only +1.35. Removing the C5-born samples
takes FR 62 % of the way back to ABF. This is accounting, not an intervention: the natives in the FR arm felt FR's
bias, so they are not ABF's counterfactual.

**Uniform- vs ν-weighted F error, these runs (16 seeds, paired).**

| metric | I[1, 100] | I[5, 25] | I[30, 60] | I[60, 100] | t = 100 ps |
|---|---|---|---|---|---|
| ν-weighted e_F | −12.6 %, 16/16 | −0.3 %, 8/16 | −37.3 %, 16/16 | −32.6 %, 16/16 | −27.0 %, 16/16 |
| uniform-weighted e_F | **+10.5 %, 0/16** | +6.2 %, 0/16 | +33.3 %, 0/16 | +27.3 %, 0/16 | +25.7 %, 0/16 |
| ν-weighted e_F′ | −29.1 %, 16/16 | −14.4 %, 16/16 | −42.8 %, 16/16 | −42.6 %, 16/16 | −40.3 %, 16/16 |

(paired median change FR vs ABF; "16/16" = seeds where FR is better)
* With uniform weighting FR is worse in every window and every seed. The loss is the island's two barriers (§10.2
  item 6), where FR's bias keeps the 0–10 ps transient error. They hold about 1 % of ν.
* The FR gain for ξ = φ is therefore a gain where the molecule lives. It is not a uniformly better free-energy
  profile. Both numbers belong in any summary; the movie shows both (solid and dashed curves).

**Answer to the §10.4 gap.** The link between FR's C5 refill and the shoulder's mean-force gain is no longer only
associational between regimes. Inside one run pair, walkers FR placed in C5 carry 72 % of FR's excess β-ψ samples at
the shoulder, and they account for 62 % of FR's shoulder mean-force advantage in the window where the gain is built.
It is still accounting, not an intervention.

### 11.4 Does stopping FR early remove the uniform-weighted penalty? (offline, exploratory)

No new runs. Stage T's stop-time arms (seeds 0–15, FR 0.05 ramp 5; §9.1) rescored with both weightings by
`scripts/analyze_alanine_stop_weighting.py` → `results/alanine_burnin/analysis/STOP_WEIGHTING.md`. Seeds 0–15 are the
selection seeds, so this is exploratory. A 30 ps stop was never run.

Paired change vs the matched ABF (ramp 5), median, with the number of seeds where FR is better:

| FR arm | ν e_F I[1, 100] | ν e_F t = 100 | uniform e_F I[1, 100] | uniform e_F I[60, 100] | uniform e_F t = 100 | e_F′ I[1, 100] |
|---|---|---|---|---|---|---|
| never stopped | −13.5 %, 16/16 | −23.9 %, 16/16 | +8.0 %, 0/16 | +24.5 %, 0/16 | +23.6 %, 0/16 | −28.2 %, 16/16 |
| stop at 50 ps | −13.7 %, 16/16 | −25.8 %, 16/16 | +8.0 %, 0/16 | +19.2 %, 0/16 | +18.7 %, 0/16 | −28.2 %, 16/16 |
| stop at 20 ps | −9.8 %, 16/16 | −16.5 %, 16/16 | +4.7 %, 1/16 | +5.2 % [−1.3, +7.3], 7/16 | +5.2 %, 4/16 | −21.5 %, 16/16 |

* **Stop at 50 ps is the same arm as no stop**, on every metric (Stage T found this for ν-weighted e_F). FR does
  nothing useful or harmful after 50 ps.
* **Stop at 20 ps trades one error for the other.** It removes most of the late uniform-weighted penalty (t = 100:
  +5 % instead of +24 %; I[60, 100] no longer resolved). It gives back about a third of the ν-weighted gain
  (endpoint −16.5 % instead of −23.9 %) and a quarter of the mean-force gain.
* So both errors are built mostly between 20 and 50 ps. That fits §10's mechanism: once FR stops, the walkers lag
  the bias again, as ABF's do, and their biased barrier samples start cancelling the 0–10 ps transient. The same FR
  action that refills C5 and fixes the shoulder also leaves the barrier error in place. No stop time removes the
  uniform-weighted penalty and keeps the full ν-weighted gain.
* Against the best ABF (ramp 10), the integrated uniform-weighted error is −11.8 % (16/16) for FR, because ramp 10's
  uniform error is large early. After 30 ps it is +17 % to +28 % (0/16). The full table is in STOP_WEIGHTING.md.

### 11.5 ξ = ψ and ξ = (φ, ψ) movie runs

* **ψ (V_psi, 06:54–08:18 UTC, GPU 2).** ΔI_F +0.4 % [+0.4, +0.5], 1/16; e_F′ +0.9 %, 1/16; TV over 5–30 ps
  −12.4 %, 16/16; hidden φ > 0 mass −21.9 % integrated, 16/16 (0.087 vs 0.063 at 100 ps). All replicate Stage C
  (§9.2). Movie seed 111: ΔI_F −0.2 % (block median +0.4 %).
* **(φ, ψ) (V2d, 06:49–08:32 UTC, GPU 3).** ΔI_F −0.1 % [−0.9, +1.2], 8/16; e_F′ −0.5 %, 9/16; TV +0.2 %, 6/16;
  uniformly weighted e_F (uniform8) +1.5 %, 4/16. Neutral, as in Stage C (−0.0 %). Movie seed 104: ΔI_F −0.2 %
  (block median −0.1 %). The island floods (85 % at φ > 0 at 12 ps) and FR moves walkers out of it exactly as in
  1-D, but with ψ in the CV the shoulder's ψ mix is resolved by the grid, so there is nothing hidden for those
  walkers to supply.
* **Operational note.** A waiter script's PID lookup matched its own shell, so V2d_abf first started at 07:00 on
  GPU 3 beside V2d_fr. It was killed after 5 min with no output written and re-run alone from 07:42 (driver.log).
  The analysed V2d_abf is the clean re-run.

### 11.6 Answer to section 11

* **The C7ax → C5 reallocation is real, and it is what carries the ξ = φ gain at the shoulder.** FR's deaths are on
  the φ > 0 side, its births are in C5 and the shoulder, and walkers born in C5 carry 72 % of FR's excess β-ψ samples
  and 62 % of its shoulder mean-force advantage (accounting; no intervention arm).
* **The gain is ν-weighted.** Uniformly weighted, ABF + FR's F(φ) is worse (+10.5 %, 0/16), from the island's
  barriers. Stopping FR at 20 ps trades part of one error for part of the other; no stop time removes both (§11.4).
* **Three CVs, one rule.** φ: the refill supplies a hidden ψ mix the estimator lacks, so FR helps. ψ: φ is hidden
  but FR cannot move along it, so FR flattens ψ and slows φ. (φ, ψ): nothing is hidden, so the same flow does
  nothing.
* Movies and the panel guide: `docs/ALANINE_MOVIES_V2.md`.

