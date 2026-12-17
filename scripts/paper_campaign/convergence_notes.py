"""Hand-written paragraphs of CONVERGENCE_SUMMARY.md, written after reading the generated tables and figures.

Every number is a MEDIAN across seeds read from the package's CSVs (data/, data_supplementary/, wallclock/data/),
quoted to 2-3 significant digits; only e_F(T) and I_F are confirmatory (Table 1).  Re-read and update these
paragraphs when the data change.  The main paragraphs (NOTES, WC_NOTES) cover the five methods only; the strong-ABF
configuration ABF-w10 (secondary, supplementary) has its own paragraphs (W10_NOTES, W10_WC_NOTES), which go into the
final "Supplementary" section of CONVERGENCE_SUMMARY.md.
"""

NOTES = {
    "gateway": (
        "All five arms share the pre-crossing transient: e$_F$ is 0.193 at t$_0$ = 0.2, peaks at 0.30-0.33 at t = 0.5 "
        "and sits on a plateau near 0.12 until the walkers cross the entropic gate. The selection arms leave the "
        "plateau first: the median e$_{F'}$ falls below 0.1 at t = 2.0 (SMC-FR), 2.6 (Linear), 3.0 (Diffusion, FR) "
        "and 3.8 (ABF). After the crossing the selection arms stay 2.2-3.4 times below ABF in e$_F$ (t = 10: "
        "0.0055-0.0062 against 0.0139; t = 40: 0.0017-0.0022 against 0.0056, the confirmatory e$_F$(T)). Panel (c) "
        "shows the mechanism: the selection arms flatten the marginal to the KDE read-out's iid-uniform level 0.036 "
        "early on (the median stays below 1.25 times that level from t = 3.2 for SMC-FR, 4.8 Diffusion and Linear, "
        "9.2 FR) and end at 0.018-0.035, SMC-FR and Linear below the level (occupancy more even than independent "
        "sampling). ABF is at 0.33 at t = 10 and still at 0.063 at T. Every arm's e$_{F'}$ converges onto the within-bin floor 0.0323 (0.0326-0.0327 at T "
        "for the selection arms, 0.0345 for ABF); the floor-removed supplementary figure shows that the statistical "
        "part is still falling at T."),
    "b2": (
        "Negative control. The arms coincide up to t ≈ 20 (e$_F$ 0.15) and separate only slightly afterwards. ABF "
        "stays lowest to the end (e$_F$(T) 0.0132 against 0.0142-0.0156 for Diffusion, Linear and FR, and 0.021 for "
        "SMC-FR), matching the confirmatory 'worse' verdicts. Selection does act on the marginal: over t = 50-100 "
        "Linear, FR and SMC-FR hold e$_\\xi$ 15-21 % below ABF (32 of 32 seeds; ABF-Diffusion -0.7 %), but every arm "
        "ends near the iid-uniform level 0.052 (0.055-0.058 at T). A faster-flattened marginal does not lower the free-energy error here, "
        "which is the point of the control. ABF-Diffusion tracks ABF in every panel because its frozen Laplacian "
        "scale is 0.0018 (the tuning chose almost no diffusion selection). e$_{F'}$ approaches its piecewise-"
        "constant floor 0.139 (0.147-0.158 at T)."),
    "lta": (
        "Before t = 4 the arms are identical (shared ABF warm-up, no selection; the validation checks this "
        "bit for bit): e$_F$ rises from 6.6 to 8.0 kJ/mol at t ≈ 0.25 and falls to 0.45 at t = 3.9. At t = 4 every "
        "arm spikes to 1.81 kJ/mol (e$_{F'}$ 7.0 kJ/mol/rad) because the reported estimator switches to the "
        "production accumulators, which hold almost no samples at that save. Selection then flattens the marginal "
        "within a few time units (at t = 5, e$_\\xi$ is 0.042 for SMC-FR, 0.11 for Linear and FR and 0.26 for "
        "Diffusion, against 0.35 for ABF; the median stays below 1.25 times the iid-uniform level 0.051 from t = 4.8 "
        "for SMC-FR, 11.7-14.1 for the other selection arms and 54.9 for ABF), and the free-energy error follows: at t = 15 the selection arms are at 0.060-0.098 "
        "kJ/mol against 0.456 for ABF, and at T = 60 at 0.031-0.047 against 0.140 (confirmatory). On the median "
        "curve no arm reaches the strict Experiment II level 0.03 within the horizon, and ABF does not reach the mid "
        "level 0.13. The R2 online-stop block (supplementary) shows the same ordering, with final e$_F$ "
        "0.024-0.032 kJ/mol for the selection arms."),
    "alanine_phi": (
        "e$_F$ is 1.96 kJ/mol at t = 0 (median; that save already holds the first deposit) and rises during the ABF "
        "ramp to 6.6-6.7 kJ/mol at t = 4 ps. This is consistent with the 800-sample trust "
        "rule: bins below it contribute zero force, and in the ABF run of seed 9930000 the trusted region grows from "
        "9 of 97 bins at t = 0 to 47 at 1 ps, 86 at 4 ps and all 97 at 5 ps. e$_F$ then falls in all arms alike to "
        "0.86-0.88 at 20 ps. From there ABF "
        "lags: it shows a shoulder at 0.71-0.76 kJ/mol between 25 and 35 ps and ends at 0.306, while the four "
        "selection arms end at 0.211-0.216 (confirmatory). The median crosses the strict level "
        "0.35 kJ/mol at 46-48 ps for the selection arms and at 86 ps for ABF. e$_\\xi$ dips at the ramp "
        "end (0.18-0.19 at 5 ps), rebounds to 0.54-0.57 at 9 ps and falls until 25 ps slightly faster under "
        "selection (window 1-25 ps: -6 to -7 % against ABF, 32 of 32 seeds). From about 30 ps the order reverses: "
        "ABF's marginal is the flattest (0.070 at 40 ps against 0.098-0.103; window 25-50 ps +17 to +23 %, 0-1 of 32 "
        "seeds below ABF; 50-100 ps +13 to +18 %, 2-6 of 32 seeds below ABF). At 100 ps FR is back at ABF's level "
        "(0.041 against 0.040), while Linear, SMC-FR and Diffusion are still above it (0.045-0.048; iid-uniform "
        "level 0.029). The raw histogram shows the same reversal with a smaller amplitude (+9 to +13 % over 25-50 ps), "
        "because its sampling term 0.086 is as large as the signal. So the selection arms' lower e$_F$ does not come "
        "with a flatter marginal. docs/ALANINE_PHI_MARGINAL.md traces the reversal to the bias history that the "
        "selected walkers teach the cumulative ABF estimator: under a fixed bias, FR flattens the marginal at every "
        "stage. The uniform-weight e$_F^u$ (supplementary) reverses the ranking: at 100 ps ABF has 0.329, "
        "against 0.396-0.408 kJ/mol for the selection arms."),
    "alanine_psi": (
        "ψ hides the slow φ transition from the bias. e$_F$ rises from 1.92 to 2.48 kJ/mol during the 5 ps ramp "
        "and then decays only to 2.15 kJ/mol at 100 ps in every arm (confirmatory: all four selection arms "
        "unresolved against ABF, |median G| ≤ 0.001), far above the reference noise 0.267. The ψ marginal itself "
        "flattens quickly (e$_\\xi$ 0.092-0.096 at 10 ps and 0.043-0.053 from about 40 ps, against the iid-uniform "
        "level 0.029), and no arm differs from ABF by more than 6 % in any window, so the stalled e$_F$ is not a sampling failure along ψ. Instead, only 8.3-8.6 % of the walkers have reached "
        "φ > 0 by 100 ps in every arm (data_supplementary/alanine_psi_phi_pos.csv). e$_{F'}$ likewise stalls at "
        "3.43-3.44 kJ/mol/rad. The relative crossing levels are not informative here: e$_F$ starts at 1.92, below "
        "ABF's final 2.15, so every 'first' crossing is at t = 0."),
    "alanine_2d": (
        "e$_F$ is 3.11 kJ/mol at t = 0, the same in every seed (no cell trusted yet, so the estimate is flat), peaks "
        "at 6.65-6.95 at 4-5 ps and converges "
        "smoothly in every arm: 0.68-0.70 at 25 ps, then 0.54-0.55 kJ/mol at 100 ps, at or just below the "
        "reference's own RMS standard error 0.559 (an expected level, not a bound). The arms are almost "
        "indistinguishable. ABF-Linear is slightly lower from about 20 ps on (0.538 against 0.544-0.546 at T); it "
        "is the one 'better' verdict, with G = -0.022. e$_\\xi$ (KDE, h = 0.15 rad per axis) falls to 0.062-0.063 at "
        "20 ps and 0.042-0.043 at 100 ps in every arm, at the iid-uniform level 0.041: the 2-D marginal is flat to "
        "within finite-N noise from about 30 ps. The arms differ by less than 1 % after 25 ps, except Linear (3 % "
        "lower over 1-25 ps, 2 % higher over 25-50 ps). The raw histogram on the 97 x 97 grid sat at its 0.341 "
        "floor from 20 ps and could not show this. e$_{F'}$ ends at 0.79-0.80 kJ/mol/rad for ABF and the selection arms, far "
        "above its 0.208 floor."),
}

# SUPPLEMENTARY: the strong-ABF configuration ABF-w10 (secondary, descriptive; an ABF hyperparameter, not a method)
W10_NOTES = {
    "alanine_phi": (
        "The longer ramp delays ABF-w10's e$_F$ peak (6.4 kJ/mol at 6 ps) and its descent: 3.95 at 10 ps against "
        "2.43-2.46 for the five methods, and 1.04 at 20 ps. Afterwards it avoids ABF's shoulder and ends at 0.233 "
        "(confirmatory e$_F$(T) of the secondary arm), between ABF (0.306) and the selection methods (0.211-0.216); its "
        "median crosses the strict level 0.35 at 47 ps, like the selection methods (46-48 ps). Ī$_F$ is 3.9 % below "
        "ABF's (G -0.039, 27 of 32 seeds), and every selection method is 10.6-11.9 % below ABF-w10 (31-32 of 32). "
        "e$_\\xi$ dips at its own ramp end (0.122 at 10 ps) and ends the flattest of all arms (0.036 at 100 ps); the uniform-weight e$_F^u$ at 100 ps is 0.318 kJ/mol."),
    "alanine_psi": (
        "ABF-w10 coincides with the five methods: e$_F$(T) 2.16 kJ/mol, e$_{F'}$ 3.44 kJ/mol/rad, and every paired "
        "comparison within ±0.2 % (G -0.002 against ABF; +0.001 to +0.002 for the selection methods against "
        "ABF-w10). The longer ramp does not help with the hidden φ transition: 8.3 % of its walkers have reached φ > 0 "
        "at 100 ps (ABF 8.6 %)."),
    "alanine_2d": (
        "ABF-w10's e$_F$ peaks later (6.3 kJ/mol at 7 ps) and is still 3.93 at 10 ps, against 1.82 for ABF. This "
        "ramp period makes its Ī$_F$ 7.3 % higher than ABF's (G +0.073, 0 of 32 seeds lower), and every selection "
        "method is 6.9-8.7 % below it (32 of 32). From 25 ps on it matches the five methods (0.677 at 25 ps, 0.539 at "
        "100 ps), and its e$_{F'}$ ends lower, at 0.69 against 0.79-0.80 kJ/mol/rad."),
}
W10_WC_NOTES = {
    "alanine_phi": (
        "Fixed view (N = 2048): the 10 ps ramp makes ABF-w10 the last to reach the loose level (88.4 s against "
        "76.3 s for the five methods); it then reaches mid at 123 s and strict at 203 s (ABF 231 / 325 s, selection "
        "129-131 / 187-197 s). Best allocation (ABF-w10 at N = 128): 70.3 / 100 / 187 s, the earliest mid crossing "
        "of any arm (selection 112-123 s, ABF at N = 16 183 s). The per-seed statistics and the speed-ups against "
        "ABF-w10 are in the supplementary Table S2 (results/paper_campaign/tables/supplementary/)."),
}

WC_NOTES = {
    "gateway": (
        "Fixed view (N = 2048, 16 pinned cores): the selection arms reach the mid level 0.0055 at 7.2-8.7 s of median "
        "wall clock against 30.1 s for ABF. They reach the strict level 0.002 at 24-32 s, while ABF's median never "
        "does; its runs end at 27-31 s, after which the final value is held (dotted). In the best-allocation view "
        "(N = 64-128, 8 pinned cores) every arm reaches all three levels within W$_{cap}$ = 60 s, the strict one "
        "between 4.6 s (FR) and 8.3 s (ABF, Linear). Panel (c): the best allocations reach the mid level after "
        "4.3e7-1.2e8 force evaluations, against 7.4e8-3.2e9 at N = 2048. Exploratory; the preregistered per-seed "
        "W$_\\varepsilon$ and speed-ups are in Table 4."),
    "lta": (
        "Fixed view (N = 1024, 16 pinned cores): loose level 0.5 kJ/mol at 3.3-4.2 s for the selection arms against "
        "6.9 s for ABF, and mid level 0.13 at 5.5-9.5 s, which ABF does not reach before its runs end (42-49 s). "
        "No median reaches the strict level 0.03 in the fixed view. In the best-allocation view the mid level falls "
        "at 2.5-3.8 s for the selection arms and 4.0 s for ABF (N = 32). The strict level falls at 52-57 s for ABF, "
        "Linear and FR, and Diffusion and SMC-FR do not reach it within W$_{cap}$ = 60 s. Exploratory; Table 4 holds "
        "the preregistered statistics."),
    "alanine_phi": (
        "Final: 16 of 16 seeds per arm in both views. Fixed view (N = 2048, A100): every arm reaches the loose "
        "level 1 kJ/mol at 76 s of median wall clock. The four selection arms reach the mid level 0.5 at 129-131 s "
        "and the strict level 0.35 at 187-197 s, against 231 s and 325 s for ABF. These are crossings of the median "
        "curve; Table 4 gives the medians of the per-seed W$_\\varepsilon$ (ABF 229 / 324 s, selection 126-130 / "
        "185-195 s). In the best-allocation view ABF runs at N = 16 and needs 35-39 times fewer force evaluations "
        "than the N = 1024 selection arms to reach the strict level (1.3e6 against 4.6e7-5.1e7). It is still slower "
        "in wall clock (265 s against 167-183 s), because small-N runs on the A100 are limited by the host (206 "
        "against 3.7 µs per walker-step in the bench), not by the force evaluations."),
}
