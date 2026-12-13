# Table 1. Benchmarks: physical and numerical settings

|  | B1 | B2 | B3 | B4 | B5 | B6 |
|---|---|---|---|---|---|---|
| system and ξ | entropic gateway, ξ = x ∈ [−1.8, 1.8] (reflecting) | three-well bi-channel, ξ = x ∈ [−3, 3] (box [−3, 3] × [−2.5, 3.5], reflecting) | ethane in all-silica LTA at 150 K, $\xi = 2\pi x_{\rm COM}/a$ (circle) | alanine dipeptide (Ace-Ala-Nme, 22 atoms), ξ = φ (circle) | alanine dipeptide (Ace-Ala-Nme, 22 atoms), ξ = ψ (circle) | alanine dipeptide (Ace-Ala-Nme, 22 atoms), ξ = (φ, ψ) (torus) |
| model | V = H(x²−1)² + ω(x)² y²/2, ω = 1 → 32 in the gate (width s = 0.1); β = 16, H = 0.5 | MSVE three-hole potential, β = 4 | ethane as two beads (harmonic bond k 400, r₀ 1.54 Å); 384 rigid framework O, bead–O shifted LJ ($\epsilon/k_B$ 93 K, σ 3.48 Å, $r_c$ 10 Å); a = 11.919 Å | AMBER ff14SB, vacuum, 300 K; start C7eq after 20 ps | AMBER ff14SB, vacuum, 300 K; start C7eq after 20 ps | AMBER ff14SB, vacuum, 300 K; start C7eq after 20 ps |
| dynamics, step | overdamped Euler–Maruyama, h = 2.5e-05 | overdamped Euler–Maruyama, h = 0.002 | overdamped Euler–Maruyama, h = 0.0002 | Langevin BAOAB, Δt = 1 fs, friction 1 ps⁻¹ | Langevin BAOAB, Δt = 1 fs, friction 1 ps⁻¹ | Langevin BAOAB, Δt = 1 fs, friction 1 ps⁻¹ |
| N | 2048 | 1000 | 1024 | 2048 | 2048 | 2048 |
| horizon | T = 40 (1,600,000 steps) | T = 200 (100,000 steps) | 300,000 steps (t = 60) | 100 ps | 100 ps | 100 ps |
| saves | budget grid (200 uniform + 24 log) ∪ t ∈ {0.5, 1, 2, 4, 10, 20, 40} | every 0.5 t.u. | budget grid (200 uniform + 24 log) ∪ {step 20 000} | every 1 ps | every 1 ps | every 1 ps |
| ABF estimator | histogram, 180 bins, min count 1 | histogram, 120 bins, min count 1, no ramp | histogram, 180 bins, warm-up and burn-in 20,000 steps, force clip 60 | adaptive histogram, 97 bins, 4 levels, $c_{\min}$ 800, ramp 5 ps (every method)†, periodic projection | adaptive histogram, 97 bins, 4 levels, $c_{\min}$ 800, ramp 5 ps (every method)†, periodic projection | adaptive histogram, 97 × 97 bins, 4 levels, $c_{\min}$ 800, ramp 5 ps (every method)†, Poisson projection |
| selection opportunities | every 0.004 t.u. from t = 0, rate $\gamma(1-e^{-t/4})$ | every 0.01 t.u. from t = 0, ramp τ = 20 | every 5 steps from step 20,000 to the end (secondary block: R2 online stop) | every 0.5 ps from t = 0, no rate ramp | every 0.5 ps from t = 0, no rate ramp | every 0.5 ps from t = 0, no rate ramp |
| reference | analytic | y quadrature | exact Monte Carlo | MBAR (2-D) marginal | MBAR (2-D) marginal | MBAR (2-D), 8 kT mask |
| primary metric | $e_F$ RMS on [−1.5, 1.5]; $\bar I_F$ over [0.2, 40] | centred $e_F$ RMS on [−2.5, 2.5]; $\bar I_F$ over [0, 200]; start 'mixed' (secondary block: left well, 16 seeds) | $e_F$ RMS over 180 bins (kJ/mol); $\bar I_F$ over steps [20,000, 300,000] | aligned L2 $e_F$ (kJ/mol), equilibrium weight (uniform co-reported); $\bar I_F$ over [1, 100] ps | aligned L2 $e_F$ (kJ/mol), equilibrium weight (uniform co-reported); $\bar I_F$ over [1, 100] ps | aligned L2 $e_F$ (kJ/mol), equilibrium weight (uniform co-reported); $\bar I_F$ over [1, 100] ps |

* Source: configs/paper_campaign/benchmarks.json (validated settings, copied from the cited frozen configs); 32 paired production seeds per benchmark (PREREGISTRATION §4).
* Mean-force references: B1 analytic F′; B2 y quadrature; B3 exact-MC $\gamma_{\rm ref}$; B4–B6 campaign frozen-bias runs (results/paper_campaign/alanine/reference/mean_force_ref.npz, window [10, 100] ps).
* Reduced units for B1 and B2 (energy, time); B3 time in the engine's reduced unit (h = 2e-4 per step).
* † A strong-ABF configuration with a 10 ps ramp (ABF-w10) is reported in the supplementary material (Tables S1–S2, Figure S1).
