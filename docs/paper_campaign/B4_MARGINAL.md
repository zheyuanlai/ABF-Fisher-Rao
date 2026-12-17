# B4 (alanine dipeptide, ξ = φ): why the selection arms' φ marginal is less flat than ABF's after ~30 ps

Diagnosis of 2026-12-17, run on the user's question "why does the KDE not fix the ξ = φ issue — is it the kernel h?".
It reads existing raw records only and runs no new simulation. Script: `scripts/paper_campaign/b4_marginal_diagnosis.py`.
Tables: `results/paper_campaign/b4_marginal/REPORT.md` (every number below is there with its CI);
summary.json; figures `b4_marginal_diagnosis.{png,pdf}` and `b4_pilots.{png,pdf}`. Mechanism study it builds on:
`docs/ALANINE_PHI_MARGINAL.md` (2026-12-09).

Paired change = median over seeds of 100 (arm / ABF − 1), with a 95 % bootstrap CI and the number of seeds below ABF.
e_ξ is the campaign read-out: the KDE at σ₀ = 0.15 rad unless stated.

## 1. Answer

**No: the kernel bandwidth is not the cause, and no read-out of the marginal removes the effect.** On B4 the selection
arms put too many walkers into the φ > 0 island (φ ≈ 0–120°) during 25–100 ps. This broad, systematic shape is the
same in every seed. Its cause is the ABF bias, not the selection step:

* The selection arms' walkers are **closer** to the equilibrium of their current bias than ABF's walkers: −50 %
  over 25–50 ps, 32/32 seeds.
* But that equilibrium is further from uniform: +56 % for FR over 25–50 ps, 0/32 seeds below ABF.
* The bias is the cumulative ABF estimate. On B4 it keeps the error that the 0–10 ps flood into the island left
  behind. The 2026-12-09 study attributes the difference between the arms to ABF's lagging walkers, whose later
  barrier samples partly cancel that error (§2.4; not re-tested here).
* Under the same bias, FR flattens the marginal in every experiment and at every bandwidth.

Once the walkers sit at the equilibrium of their bias, **panel (c) is panel (a) with uniform weight**.
* To first order, the bias equilibrium's distance from uniform is ‖ψ_eq − u‖ = e_F^u / (kT √(2π)), where e_F^u is
  the uniform-weighted free-energy error. Measured: ratio 0.88–1.02, correlation 0.99–1.00 across seeds in every
  arm.
* The selection arms' walkers sit close to their bias equilibrium, so their e_ξ follows e_F^u across seeds
  (r = 0.89–0.96). ABF's walkers lag (r = 0.52).
* On B4 selection lowers the equilibrium-weighted error and raises the uniform-weighted one: −35 % and +34 % over
  25–50 ps; −14 % and +8 to +10 % over the whole run (RESULTS §1.6). Panel (c) shows the second.

## 2. Evidence

### 2.1 The read-out bandwidth (campaign, 32 seeds)

* **Sweep h = 0 (histogram) to 3 rad** (`REPORT.md` §1, figure panels a–b). Every selection arm is less flat than
  ABF over 25–50 and 50–100 ps at every h (0–1 of 32 seeds below ABF over 25–50 ps).
  * The gap **grows** with h. FR over 25–50 ps: +9.2 % (histogram), +16.9 % (σ₀), +19.3 % (0.67), +19.9 % (h ≥ 1.5).
    Over 50–100 ps: +3.5 %, +14.8 %, +30.3 %, +34.2 %.
  * The histogram shows the smallest gap only because its sampling noise, the same for every arm, dilutes the
    ratio.
* **Fourier modes** (§2, panel c). The KDE multiplies the power in mode m by λ_m² ≈ e^(−h²m²) > 0. The identity
  e_ξ² = (1/π) Σ_m λ_m² |a_m|² is checked to 5e−14, so a read-out can only re-weight the modes.
  * Modes 1–3 carry the whole difference: FR's excess in e_ξ² over 25–50 ps is 3.37e−3, and modes 1–3 give
    3.37e−3 of it. Large h keeps exactly those modes, which is why the gap grows with h.
* **Systematic, not noise.**
  * The seed-pooled power Q_m = |E a_m|² contains no within-seed sampling noise, clone correlation included. FR /
    ABF ratio of that systematic e_ξ²: 1.27 ± 0.03 over 25–50 ps and 1.55 ± 0.09 over 50–100 ps at σ₀ (jackknife
    s.e.). Across h = 0 to 1.5 it stays at 1.23–1.27 over 25–50 ps and rises from 1.48 to 1.89 over 50–100 ps.
  * The per-seed spread is 0.029–0.033 in every arm, the iid-uniform level (0.029). The power at modes 30–48 is
    1.00 ± 0.04 × 1/N in every arm.
  * So cloning adds no measurable noise at the saves, and seeds differ only by sampling noise. The deficit is a
    shape that every seed shares.
* **SMC-FR's own cells** (§1b). On the walker histogram pooled to 24 cells, SMC-FR's selection target as closely
  as the saved 97 bins allow: TV +20.7 % over 25–50 ps (0/32) and +9.4 % over 50–100 ps.
* **Snapshot timing.** Each save at a whole picosecond comes immediately after a selection event, with no dynamics
  in between (`src/alanine/core1d_ala.py` loop order). The plotted marginal is the one most favourable to the
  selection arms.

### 2.2 The selection kernel (calibration pilots, 8 seeds each, paired with the pilot ABF)

FR, Linear and Diffusion were piloted at selection bandwidth 0.15, 0.67 and 1.18 rad and rate multipliers 1/64 to 4
(`REPORT.md` §5, `b4_pilots.png`). No pilot goes below 0.15 rad. At the narrow end, SMC-FR, which selects on cells
with no kernel, shows the same deficit (§2.1).

* At the calibrated rate, every bandwidth gives the deficit. FR over 25–50 ps: +23 % (0.15), +13 % (0.67),
  +11 % (1.18).
* The deficit grows with the rate. FR at 0.15 rad, 50–100 ps: +23 % (×1), +74 % (×2), +140 % (×4).
* Only 3 of 63 pilots are flatter than ABF in both late windows: multiplier ×1/16 cells, with almost no Ī_F gain
  (−0.2 to −1.4 %).
* Of the 32 pilots with an Ī_F gain of at least 5 %, 30 are less flat than ABF over 25–50 ps. Some weaker settings
  (×1/4 to ×1/2, Ī_F −5 to −9 %) are 5–8 % flatter over 50–100 ps. The calibrated settings (×1, Ī_F −12 to −15 %) are
  less flat in both windows.
* So the late deficit comes with the strength of selection, through its free-energy gain, and not with selection's
  own kernel.

### 2.3 The selection step under a fixed bias (2026-12-09 study, 16 seeds, re-scored with the KDE; `REPORT.md` §6)

| contrast | what it isolates | 25–50 ps | 50–100 ps | 1–100 ps |
|---|---|---|---|---|
| L_fr vs L_abf | normal comparison (replicates the campaign: +16.9 / +14.8 %) | +14.6 % 0/16 | +14.4 % 3/16 | +1.0 % |
| P01 vs P00 | FR under ABF's recorded bias history | **−23.3 % 16/16** | −7.5 % 15/16 | −11.6 % 16/16 |
| P11 vs P10 | FR under FR's recorded bias history | **−28.5 % 16/16** | −17.5 % 16/16 | −15.1 % 16/16 |
| P10 vs P00 | FR's bias history alone, no FR | **+61.8 % 0/16** | +43.6 % 1/16 | +19.9 % 0/16 |
| L_fr_m10 vs L_abf_m10 | FR vs ABF, 10 ps forgetting estimator | −40.5 % 16/16 | −5.6 % 14/16 | −8.6 % 16/16 |
| L_fr_m20 vs L_abf_m20 | FR vs ABF, 20 ps forgetting estimator | −16.3 % 16/16 | −18.6 % 16/16 | −8.0 % 16/16 |

* Exact bias (O_A, O_B; 0–20 ps): FR 0.05 ps⁻¹ gives −3.8 % and −10.5 % (16/16), and FR 0.15 ps⁻¹ gives −9.6 % and
  −22.8 %. Every sign is the same at h = 0, σ₀ and 0.67.
* The replay arms reproduce their donors to within 3.2 %.
* Under any fixed bias, FR flattens the KDE marginal. The bias history it teaches the cumulative estimator does the
  opposite, and more strongly.

### 2.4 The bias equilibrium (campaign, 32 seeds; `REPORT.md` §4, panels d–e)

ψ_eq,t ∝ exp(−(F_ref − r(t) A_t)/kT) from each seed's saved PMF A_t and the ramp r(t), smoothed with the read-out
kernel. With b = ψ_eq − u and r = p − ψ_eq: ‖p − u‖² = ‖r‖² + ‖b‖² + 2⟨r, b⟩. From 25 ps no bin is untrusted.

| window | arm | e_ξ | ‖ψ_eq − u‖ (bias) | ‖p − ψ_eq‖ (lag) | e_F | e_F, uniform weight |
|---|---|---|---|---|---|---|
| 25–50 ps | ABF | 0.105 | 0.088 | 0.094 | 0.678 | 0.618 |
| | FR | 0.123 (+16.9 %, 0/32) | 0.136 (+56 %, 0/32) | 0.046 (−50 %, 32/32) | 0.443 (−35 %, 32/32) | 0.811 (+34 %, 0/32) |
| 50–100 ps | ABF | 0.047 | 0.055 | 0.041 | 0.406 | 0.393 |
| | FR | 0.054 (+14.8 %, 2/32) | 0.074 (+36 %, 0/32) | 0.045 (+9 %, 2/32) | 0.261 (−34 %, 32/32) | 0.471 (+22 %, 0/32) |

Linear, Diffusion and SMC-FR are within 8 percentage points of FR in every column. Panel (d) shows the shape over
25–50 ps:

* Both arms' walkers over-fill the island around φ ≈ +70° (density above uniform: ABF +0.079, FR +0.098 rad⁻¹).
* FR's walkers sit close to their bias equilibrium, which over-fills the island further (+0.114 at φ ≈ 90°).
* ABF's bias equilibrium is flatter there (+0.048). ABF's walkers sit above it: they are still draining the island
  from the 0–10 ps flood.

Why the bias differs is the 2026-12-09 study's account (`docs/ALANINE_PHI_MARGINAL.md` §9), not re-tested here:
* The flood leaves ±12 kJ/mol errors at the two barriers around the island, and the cumulative estimator dilutes
  them only as 1/t.
* ABF's lagging walkers sample those barriers in a biased way that happens to cancel part of the error. The
  selection arms drain the island directly, so their later samples are nearly unbiased and do not cancel it.
* The campaign data do not separate this step: the cross term 2⟨r, b⟩ over 25–50 ps is −0.0035 (ABF) and −0.0042
  (FR).

## 3. What this means for the paper

**User decision (2026-12-17):** keep panel (c) and Figure 2 as they are (KDE at σ₀ for every arm; histogram and
24-cell read-outs supplementary). The B4 reversal is reported as it stands, with this diagnosis as its explanation.
The options below are kept for reference.

* **What the panel shows.**
  * Panel (c) on B4 measures the uniform-weighted quality of the ABF bias, not what selection does to the walkers.
  * The selection arms do what a uniform-target selection step should: under any fixed bias they flatten the
    marginal (§2.3), and over 25–50 ps their walkers are half as far from their bias's equilibrium as ABF's (§2.4).
  * The effect does not depend on the read-out, so changing the estimator again (histogram, another h, 24 cells)
    cannot remove it. Choosing h, a window or a metric because it flips B4's sign would be post hoc selection.
* **Options**, from least to most change:
  1. Keep panel (c). State the reversal and its cause in one sentence, and cite a supplementary figure (panels d–f of
     `b4_marginal_diagnosis.png`). Quote B4 by sub-window, never by its 1–100 ps average: that average changes sign
     between read-outs.
  2. Name the weighting. Once walkers sit on their bias, e_ξ is the uniform-weighted free-energy error up to the
     factor kT √(2π) (§1), while Table 1 is equilibrium-weighted. Selection improves the latter and worsens the
     former on B4 (RESULTS §1.6 already co-reports e_F^u). This makes claim (a) and claim (c) consistent rather than
     contradictory.
  3. Add the decomposition as a supplementary panel: lag ‖p − ψ_eq‖ (what selection controls; −50 % over 25–50 ps,
     32/32) and bias distance ‖ψ_eq − u‖ (what the estimator controls).
  4. Report the replay 2 × 2 as the causal test of claim (a): FR flattens the marginal under a fixed bias history
     (−23 % and −28 % over 25–50 ps, 16/16). Caveat: a separate 16-seed block on the same engine settings, not the
     campaign seeds.
  5. A forgetting estimator (10 or 20 ps memory) makes FR's marginal flatter than ABF's (−16 % to −41 % over 25–50 ps)
     and lowers the free-energy error (`docs/ALANINE_PHI_MARGINAL.md` §8.2). This changes the method and the frozen
     campaign: it would need new production runs for every arm, so it is listed only as a possible extension.

## 4. Plotting SMC-FR

* SMC-FR keeps its histogram (24 equal cells) for selection and reweighting: that is the method.
* For the figures, every arm, ABF included, is read out the same way. ABF has no estimator of its own, and a
  per-arm read-out would mix estimator differences into the comparison.
* The KDE at σ₀ is the main read-out because the 97-bin histogram's sampling term (0.086) is as large as the signal.
  The histogram and the 24-cell read-out stay supplementary.
* SMC-FR's conclusion is the same under all three: less flat than ABF over 25–100 ps on B4.

## 5. Limits

* The bias equilibrium uses the saved raw PMF A_t, not the projected applied field. From 25 ps every bin is trusted,
  so the two differ only by the projection.
* F_ref carries about 0.2 kJ/mol of reference noise.
* The pilots have 8 seeds each, and the study arms come from a different seed block (seeds 100–115) than the
  campaign. They replicate the campaign's normal comparison: +14.6 % against +16.9 % over 25–50 ps.
* One system; B5 (ξ = ψ) and B6 show no such effect (within ±6 % of ABF).
