# Figure data: format and per-figure guide

## CSV format (all 18 files in `data/`)

```csv
t,abf_median,abf_q25,abf_q75,diffusion_median,diffusion_q25,diffusion_q75,linear_median,...,smc_fr_q75
```

The five methods only, in every benchmark. The strong-ABF configuration ABF-w10 (alanine) is supplementary: its
columns are in `data_supplementary/alanine_*_<metric>_abf_w10.csv` (section "Supplementary" below).

* `t` is a checkpoint the runs actually saved, strictly increasing. Nothing is interpolated, smoothed or thinned:
  every saved checkpoint is kept, and the grid equals the raw `save_t` (CPU) / `times` (alanine) of the records
  (validated).
* `*_median`, `*_q25`, `*_q75` are the median and the 25th / 75th percentiles **across seeds** of the per-seed error at
  that checkpoint (`numpy.percentile`, linear interpolation between order statistics). They are not confidence bounds.
* All arms of a benchmark use the same seeds (paired), and the three CSVs of a figure share one grid.
* **No zeros, no NaN.** Every value in the 18 files, and in every supplementary error file, is finite and strictly
  positive. `scripts/paper_campaign/validate_convergence.py` checks this, so `ymode=log` needs no special handling and
  no value was replaced or clipped.
* Numbers are written with 10 significant digits.
* Per-seed values are in `per_seed/<bench>_<metric>_<arm>.csv`, columns `t, seed_<id>…`. They are the unit of
  inference.

## Per-figure guide

| figure | rows | t range | t unit | e_F unit | e_F′ unit | e_ξ unit; domain; u | panel (c) type | selection on / off | primary window [t0, T] |
|---|---|---|---|---|---|---|---|---|---|
| `gateway` (B1) | 225 | 0.004 – 40 | reduced time | reduced energy (β = 16) | reduced force (energy per unit x) | x^−1/2; x ∈ [−1.8, 1.8]; 1/3.6 | binned Gaussian KDE (Neumann images), h = σ₀ = 0.1, of the instantaneous histogram, 180 bins (w = 0.02), N = 2048 | on from the first opportunity t = 0.004, every 0.004, rate ramp g(t) = γ(1 − e^{−t/4}); never off | [0.2, 40] (201 saves) |
| `b2` (B2) | 401 | 0 – 200 | reduced time | reduced energy (β = 4) | reduced force | x^−1/2; x ∈ [−3, 3]; 1/6 | binned Gaussian KDE (Neumann images), h = σ₀ = 0.1, of the instantaneous histogram, 120 bins (w = 0.05), N = 1000 | on from t = 0 (first opportunity 0.01, every 0.01), rate ramp τ = 20; never off | [0, 200] (401 saves) |
| `lta` (B3) | 225 | 0.006 – 60 | engine time units (EM step h = 2e−4) | kJ/mol | kJ/mol/rad | rad^−1/2; circle [−π, π); 1/(2π) | binned Gaussian KDE (periodic images), h = σ₀ = 0.1 rad, of the instantaneous histogram, 180 bins (w = 2π/180), N = 1024 | ABF warm-up ramp 0 – 4; **on at t = 4** (every 5 steps = 0.001), together with the estimator switch; never off | [4, 60] (188 saves) |
| `alanine_phi` (B4) | 101 | 0 – 100 | ps | kJ/mol | kJ/mol/rad | rad^−1/2; φ on the circle; 1/(2π) | binned Gaussian KDE (periodic images), h = σ₀ = 0.15 rad, of the instantaneous histogram, 97 bins (w = 2π/97), N = 2048 | on from t = 0, every 0.5 ps; never off. ABF bias ramp 0 – 5 ps for every method | [1, 100] (100 saves) |
| `alanine_psi` (B5) | 101 | 0 – 100 | ps | kJ/mol | kJ/mol/rad | rad^−1/2; ψ on the circle; 1/(2π) | as B4 | as B4 | [1, 100] |
| `alanine_2d` (B6) | 101 | 0 – 100 | ps | kJ/mol | kJ/mol/rad | rad^−1; (φ, ψ) on the torus; 1/(2π)² | binned Gaussian KDE (product of periodic kernels), h = 0.15 rad per axis, of the instantaneous histogram, 97 × 97 cells (w = (2π/97)²), N = 2048 | as B4 | [1, 100] |
| `supplementary/b2_leftwell` | 401 | 0 – 200 | as B2 | as B2 | as B2 | as B2 | as B2 | as B2; all walkers start in the left well; 16 seeds | [0, 200] |
| `supplementary/lta_r2` | 225 | 0.006 – 60 | as B3 | as B3 | as B3 | as B3 | as B3 | on at t = 4; **stopped per seed** by the R2 occupancy controller (median stop t = 7.9 SMC-FR, 11.5 FR, 12.0 Linear, 14.5 Diffusion; ranges 5.0–11.0, 11.0–13.0, 11.5–12.5, 13.5–15.5) | [4, 60] |

Definitions (machine-readable copies in `meta/<bench>.json → definitions`):

* **e_ξ(t) = ‖p̂_t − u‖_{L²(D)}**, with p̂_t = A c / N the **binned Gaussian KDE** of the walkers' instantaneous
  histogram c at the save (raw counts of the N current replicas, summing to N; not interval-averaged). A is the exact
  heat kernel of the domain evaluated at the cell centres, each column normalised to unit mass: periodic image sum on
  the circle (B3, B4, B5), its product on the torus (B6), Neumann images on the reflecting intervals (B1, B2). u = 1/|D|
  is the uniform density that every method's selection targets. Code: `scripts/paper_campaign/marginal.py`.
  * **Bandwidth: one per benchmark, the same for every arm**: h = σ₀, the calibration anchor
    (`configs/paper_campaign/benchmarks.json` `selection_anchor.sigma0`, fixed at the freeze): B1, B2, B3 0.1; B4–B6
    0.15 rad. The arms' own selection bandwidths (frozen.json; e.g. B4 FR 0.15, Linear and Diffusion 0.67 rad) are
    not used, so no arm is scored with its own estimator. For B4 FR the two coincide: the read-out is then exactly that
    arm's selection estimator (`src/alkanes/periodic.kde_marginal`; identity checked to 2e−16 by
    `marginal.py --selftest`).
  * The ABF arms are scored the same way; they do not select. Alanine stores `marg_hist` = counts/N as float32. The
    exporter reconstructs the counts as rint(p N), which are integers to 0.0 and sum to N in every file (checked).
  * **Why not the raw histogram** (panel (c) until 2026-12-17, PREREGISTRATION §8 item 4): sqrt(Σ_k (c_k/(N w) −
    1/|D|)² w) has the sampling term (1 − 1/K)/(N w), as large as the signal at the campaign's N and cell widths (B4:
    0.086 against final medians 0.09–0.10; B6: 0.341, where every curve sat from 20 ps). The KDE suppresses it by
    about w/(2√π h) in 1-D. It is kept as `data_supplementary/<bench>_exi_hist.csv`, with the KDE at (2/3)σ₀ and
    (4/3)σ₀ (`_exi_kde_lo`, `_exi_kde_hi`); `figures/supplementary/exi_estimators` draws all four read-outs, and
    CONVERGENCE_SUMMARY.md tabulates the paired window comparisons under each. Smoothing never increases the error:
    histogram ≥ KDE (2/3)σ₀ ≥ σ₀ ≥ (4/3)σ₀ per seed and save (validated).
* e_F and e_F′ are the campaign scorers (`scripts/paper_campaign/analyze.py`, which is unchanged):
  * gateway: centred RMS on the 151 nodes of [−1.5, 1.5] against the analytic F; e_F′ is function-space RMS against
    F′ with its hard within-bin floor;
  * B2: centred domain RMS on [−2.5, 2.5];
  * LTA: RMS over the 180 bins after removing the mean difference;
  * alanine: aligned L² against the MBAR reference with the **equilibrium weight** on the 8 kT mask (preregistered).
    `e_F_u` is the same with uniform weight. For 1-D alanine, e_F′ uses the engine's bin mean force, centred, against
    the campaign mean-force reference (`mean_force_ref.npz`) with the equilibrium weight. For 2-D alanine it uses the
    spectral gradient of the PMF against the 2-D reference bin mean force (vector RMS).
* Ī_F (Table 1) is the trapezoid of e_F over the saves in [t0, T], divided by (last − first save in the window). The
  validator recomputes it from `per_seed/<bench>_eF_<arm>.csv` and matches `summaries/per_seed.json` and Table 1 to
  rounding.

### Floors (dotted horizontal lines, value printed next to the line)

| figure | panel | floor | drawn | meaning |
|---|---|---|---|---|
| gateway | (a) | 4.3e−16 | no | e_F of the exact bin-averaged mean force: zero, because the reference is analytic |
| gateway | (b) | **0.0323** | yes | **hard** lower bound: e_F′² = (e_F′^stat)² + 0.0323² for every estimate (within-bin variation of F′ at the gate). The floor-removed curve is `data_supplementary/gateway_eFp_stat.csv` (supplementary figure). |
| gateway | (c) | 0.0362 | yes | iid-uniform level of the KDE read-out: exact RMS of e_ξ for N = 2048 independent uniform walkers on the K = 180 cells (`marginal.iid_level`; raw histogram 0.156) |
| b2 | (a) | 0.00249 | no | zero-noise e_F (exact bin-averaged F′ integrated); not a lower bound, far below the curves |
| b2 | (b) | **0.139** | yes | **hard** floor: the best piecewise-constant Γ on 120 bins (`threewell_numba.Scorer.floor_eFp`) |
| b2 | (c) | 0.0523 | yes | iid-uniform level, N = 1000, K = 120 (raw histogram 0.141) |
| lta | (a) | 0.00346 kJ/mol | yes | RMS over the 180 bins of the exact-MC reference's standard error of F (indicative reference noise, not a bound). The scorer's zero-noise value 0.0056 (consistency of the mean-force and density routes) is recorded but not drawn: it is not a lower bound. |
| lta | (b) | 0.0101 kJ/mol/rad | yes | RMS of the reference mean force's standard error (indicative) |
| lta | (c) | 0.0510 | yes | iid-uniform level, N = 1024, K = 180 (raw histogram 0.167) |
| alanine_phi | (a) | 0.205 kJ/mol | yes | reference noise: median over 200 bootstrap replicates of the aligned, equilibrium-weighted L² between replicate and point estimate (`deliverables/UROPS_2026_Alanine_CV/data/reference/reference_1d.json`; that file's F, weight and mask equal the campaign reference to 1e−15, checked) |
| alanine_phi | (b) | 0.0218 kJ/mol/rad | yes | sqrt(Σ w_k se_k²) of the campaign mean-force reference with the e_F′ weight |
| alanine_phi | (c) | 0.0290 | yes | iid-uniform level, N = 2048, K = 97; equals the continuous Fourier value sqrt(Σ_{k≠0} e^{−h²k²}/(2πN)) (raw histogram 0.0864) |
| alanine_psi | (a) / (b) / (c) | 0.267 kJ/mol / 0.0282 kJ/mol/rad / 0.0290 | yes | as B4 |
| alanine_2d | (a) | 0.559 kJ/mol | yes | equilibrium-weighted RMS of the reference's bootstrap s.e. per cell on the 8 kT mask. Recomputed from `reference_F2_se_kJ.csv` with the campaign weight (0.5593, the documented 0.559). The 2-D bootstrap npz is not on disk, so the median-of-replicates form used for 1-D cannot be computed. |
| alanine_2d | (b) | 0.208 kJ/mol/rad | yes | as B4 (2-D reference) |
| alanine_2d | (c) | 0.0414 | yes | iid-uniform level, N = 2048, 97 × 97 cells (raw histogram 0.341) |

The UROPS alanine e_F′ floor (≈ 8.7 kJ/mol/rad, central difference of the MBAR reference) is not used here. The
campaign's e_F′ is measured against the frozen-bias mean-force reference, whose own noise gives the values above.

Only the two **hard** floors (gateway (b), B2 (b)) are lower bounds. The others are expected levels:

* The iid-uniform level is the RMS of e_ξ, under the same estimator, for N **independent** walkers drawn exactly from
  u. Selection that equalises occupancy makes the counts more even than independent sampling, so the selection arms
  can sit below it: gateway SMC-FR 0.018 and Linear 0.021 at T against 0.036; LTA SMC-FR 0.036 against 0.051.
  Walkers that share ancestry after selection are not independent either, which can push a curve above it.
* The reference-noise floors are the reference's own expected error. B6 ends at 0.538–0.546, just below 0.559.

No floor makes a panel unreadable, so no floor-removed figure was needed for readability. The gateway floor-removed
e_F′ figure is supplementary: it shows the statistical part, which is still falling at T.

### Genuine features (not processing artefacts)

Every feature below is in the per-seed data. A feature present in the ABF arm as well cannot be caused by selection.

* **gateway (B1)**
  * Up to t0 = 0.2 (grey band, outside the Ī_F window) and through a bump at t = 0.5, all arms coincide: e_F is
    0.19–0.23, then peaks at 0.30–0.33. ABF shows the bump too, so it is a transient of the shared early ABF estimate,
    not a selection effect.
  * Plateau, then a near-vertical drop: e_F ≈ 0.12 and e_F′ ≈ 0.78–0.86 for 1 ≲ t ≲ 2–3.6, until the walkers cross
    the entropic gate and establish behind it. The per-seed median first arrival is t = 1.0–1.35
    (`summaries/per_seed.json`). The drop comes first for SMC-FR (e_F′ < 0.1 at t = 2.0), then Linear (2.6),
    Diffusion and FR (3.0), and last for ABF (3.8).
  * (b): after the drop every arm approaches the hard floor 0.0323. ABF gets there last (0.0345 at T).
  * (c): the selection arms' medians stay within 25 % of the iid-uniform level 0.036 from t ≈ 3–9, near or below it (0.018–0.035 at
    T; occupancy more even than independent sampling, see above). ABF is at 0.33 at t = 10 and 0.063 at T.
  * The τ = 4 marker is the selection-rate ramp time constant (g reaches 63 % of γ). It is not a switch, and the
    curves have no kink there.
* **b2 (B2, negative control)**
  * The initial fall is steep: e_F goes from 2.94 at t = 0 (flat initial estimate) to 1.22 at t = 0.5 and 0.15 at
    t = 20, identical across arms.
  * (c) rises from 0.309 at t = 0 to 0.344 at t = 1.5 in every arm, then falls. A plausible reading (not checked against the records): the mixed initial ensemble relaxes
    into the wells before the bias builds up; selection cannot act yet because its rate is still about 7 % of γ at
    t = 1.5 (τ = 20).
  * ABF-Diffusion overlies ABF in every panel: its frozen Laplacian scale is 0.0018, so it does almost no selection.
  * (b) ends at 0.147–0.158, just above the hard floor 0.139.
  * Left-well block (supplementary): all walkers start in the left well, so e_ξ starts at 1.18. It falls to 0.34 by
    t = 2 and to 0.10–0.11 by t = 20. A shallow rise follows (ABF 0.109 → 0.113 between t = 20 and 50), absent for
    SMC-FR (0.097 → 0.088), before the final approach to the level 0.052 (0.054–0.062 at T).
* **lta (B3)**
  * Before t = 4 all arms are identical bit for bit (validated): no selection, shared ABF warm-up. In that period e_F
    rises from 6.6 to 8.0 kJ/mol at t ≈ 0.25 and falls to 0.45 at t = 3.9, while e_ξ plateaus at 0.376–0.385 from
    t ≈ 1.2.
  * **Spike at t = 4 in (a) and (b)** (1.81 kJ/mol and 7.0 kJ/mol/rad, one save): the reported estimator switches from
    the all-steps to the production accumulators (burn-in 20 000 steps), and these hold almost no samples at that
    save. By t = 4.2 e_F is back to 0.54–0.65. This is the UROPS "kink at t = 4". The window [4, 60] starts on this save
    and includes it.
  * (c): selection starts at t = 4. At t = 5, e_ξ is 0.042 (SMC-FR), 0.11 (Linear, FR) and 0.26 (Diffusion), against
    0.35 for ABF. The median stays below 1.25 times the iid-uniform level 0.051 from t = 4.8 (SMC-FR), 11.7–14.1
    (the other selection arms) and 54.9 (ABF). SMC-FR sits below the level (0.036 at T).
  * R2 block (supplementary): selection stops per seed at t = 5–15.5. The stops are spread over seeds, so the median
    curves show no kink at a stop. After its stop the marginal drifts back up a little (SMC-FR 0.041 at t = 6 →
    0.069 at t = 15) and ends at 0.054–0.058, next to ABF's 0.058.
* **alanine_phi (B4)**
  * Trust rule, which drives the early curves. A bin contributes zero force until its adaptive box holds 800
    samples (`abf_min_count`). Checked in the ABF record of seed 9930000 (`counts`, `mean_force`): the trusted bins
    are 9 of 97 at t = 0, 47 at 1 ps, 55 at 3 ps, 86 at 4 ps and all 97 at 5 ps. For ψ (seed 9931000) the count is
    0 at t = 0, then 72, 88 and 97 at 1, 3 and 4 ps.
  * The t = 0 save already holds the first deposit (2048 samples), so a few bins are trusted. e_F at t = 0 varies by
    seed: 1.73–2.11 kJ/mol, median 1.96. e_F′ is 10.2–11.1 kJ/mol/rad, close to the size of the reference force.
    In ψ and 2-D no bin is trusted at t = 0, so every seed has the same value there (ψ 1.915, 2-D 3.113): the flat
    estimate.
  * e_F′ plateau at 3.5 kJ/mol/rad from 1 to 3 ps, then a drop at 4–5 ps. This matches the trusted region, stuck at
    47–55 bins and then jumping to 86–97. The drop tracks the end of the bias ramp.
  * **e_F rises during the ramp** to 6.6–6.7 kJ/mol at 4 ps, then falls in all arms alike.
    Over this time the PMF integrates a force that is zero on the untrusted bins (interpretation, consistent with the
    counts above). This is the UROPS "alanine ramp rise".
  * e_ξ starts at 0.78 (every walker in C7eq). It dips at the ramp end (0.18–0.19 at 5 ps), rebounds to 0.54–0.57
    at 9 ps, then decays to 0.040–0.048 at 100 ps (ABF 0.040, FR 0.041). Every arm shows the dip and rebound.
  * ABF shoulder: e_F stays at 0.71–0.76 kJ/mol between 25 and 35 ps while the selection arms keep falling. In the
    same period the order of e_ξ reverses: up to 25 ps the selection arms' marginal is 6–7 % flatter (32/32 seeds),
    from about 30 ps ABF's is the flattest (0.070 at 40 ps against 0.098–0.103; +17 to +23 % over 25–50 ps, 0–1 of 32
    seeds below ABF; 50–100 ps +13 to +18 %, 2–6 of 32 below ABF). At 100 ps FR is back at ABF's level (0.041
    against 0.040); Linear, SMC-FR and Diffusion are still above it (0.045–0.048). The raw histogram shows the same reversal at a smaller amplitude
    (+9 to +13 %). Mechanism: `docs/ALANINE_PHI_MARGINAL.md` §9 (the bias history the selected walkers teach the
    cumulative estimator; under a fixed bias FR flattens the marginal). It is not a read-out effect: the gap grows
    with the KDE bandwidth and sits in Fourier modes 1–3 (`docs/paper_campaign/B4_MARGINAL.md`).
  * Weighting reversal (supplementary `alanine_eF_uniform_weight`): with uniform weight, ABF (0.329) ends below the
    selection arms (0.396–0.408 kJ/mol). With the preregistered equilibrium weight it is the other way round.
* **alanine_psi (B5)**
  * e_F rises from 1.92 to 2.48 kJ/mol during the ramp and then decays only to 2.15 in every arm. e_F′ falls from 6.06
    to 3.4 at 1 ps, climbs back to 4.1–4.3 at 3–5 ps and stalls at 3.43–3.44.
  * Hidden coordinate: ψ does not drive the slow φ transition. Only 8.3–8.6 % of walkers have reached φ > 0 by
    100 ps, in every arm (`data_supplementary/alanine_psi_phi_pos.csv`).
  * e_ξ dips to 0.079–0.081 at 7 ps, bumps to 0.11 at 13–16 ps and settles at 0.043–0.053 from about 40 ps (level
    0.029). No arm differs from ABF by more than 6 % in any window.
* **alanine_2d (B6)**
  * e_F: 3.11 at t = 0 in every seed (flat estimate: no cell is trusted yet), peak 6.65–6.95 at
    4–5 ps, then a smooth fall to 0.54–0.55 kJ/mol, at or just below the 0.559 reference
    noise.
  * e_F′: plateau at 4.1–4.7 kJ/mol/rad between 1 and 4 ps and a drop at the ramp end, as in B4.
    In the ABF record of seed 9932000 (batch file `prod_2d_b0_abf`, seeds 9932000–07), the trusted fraction of the
    97 × 97 cells (1 − `hist_untrusted_frac[:, 0]`) is 0, 0.23, 0.34, 0.48, 0.80 and 1.0 at 0, 1, 3, 4, 5 and 6 ps.
    The batch-mean `trust_frac` is 0 at t = 0 as well.
  * e_ξ: 0.65 → dip 0.11 at 5 ps → bump 0.23–0.25 at 8 ps → 0.062–0.063 at 20 ps → 0.042–0.043 at 100 ps, at the
    iid-uniform level 0.041. (The raw histogram sat at its 0.341 floor from 20 ps.)

## Supplementary data (`data_supplementary/`, same column format; not part of the 18 figure CSVs)

| file | content | use |
|---|---|---|
| `alanine_{phi,psi,2d}_eF_u.csv` | e_F with uniform weight (1-D: on the reference's finite support; 2-D: on the 8 kT mask) | the B4 weighting reversal; figure `figures/supplementary/alanine_eF_uniform_weight` |
| `alanine_{phi,psi,2d}_phi_pos.csv` | fraction of walkers with φ > 0 (contains exact zeros at early saves; a fraction, not an error) | the B5 hidden coordinate |
| `<bench>_exi_hist.csv`, `<bench>_exi_kde_lo.csv`, `<bench>_exi_kde_hi.csv` (all six) | e_ξ of the raw histogram (panel (c) until 2026-12-17) and of the KDE at (2/3)σ₀ and (4/3)σ₀ | estimator sensitivity; figure `figures/supplementary/exi_estimators`, tables in CONVERGENCE_SUMMARY.md |
| `<bench>_tv.csv` (all six) | TV of the instantaneous histogram on coarse cells against uniform (Figure 2's metric until 2026-12-17): gateway and LTA 18 cells, B2 12 cells, alanine 24 cells (1-D) and 12 × 12 cells (2-D) | robustness only; panel (c) and Figure 2 now use the KDE L² |
| `gateway_eFp_stat.csv` | e_F′ with the hard within-bin floor removed, (e_F′^stat)² = e_F′² − 0.0323² per seed (validated) | figure `figures/supplementary/gateway_eFp_floor_removed` |
| `b2_leftwell_{eF,eFp,exi}.csv` | B2 sensitivity block, left-well start, 16 seeds | figure `figures/supplementary/b2_leftwell` |
| `lta_r2_{eF,eFp,exi}.csv` | B3 with the R2 online stop of selection (32 seeds; the ABF columns are the primary-block ABF on the same seeds) | figure `figures/supplementary/lta_r2` |
| `alanine_{phi,psi,2d}_<metric>_abf_w10.csv` (metric eF, eFp, exi, eF_u, tv, phi_pos) | SUPPLEMENTARY: the strong-ABF configuration ABF-w10, one arm in the same format (`t,abf_w10_median,abf_w10_q25,abf_w10_q75`), the same 32 paired seeds and grid | figures `figures/supplementary/alanine_*_with_abf_w10` |

## Experiment II (`wallclock/`)

| system | views (N) | hardware | wall grid | thresholds (loose / mid / strict) | status |
|---|---|---|---|---|---|
| gateway | fixed N = 2048 (16 pinned cores); best allocation ABF 64, Diffusion 64, Linear 128, FR 128, SMC-FR 64 (8 pinned cores) | AMD EPYC 7713 | Figure 5 grid: 240 log-spaced points from 0.001 s; fixed-view CSV to the last run end (31.5 s), best allocation to 60 s | 0.02 / 0.0055 / 0.002 (reduced energy) | final, 32 seeds per arm and view (9941300–31) |
| lta | fixed N = 1024; best allocation ABF 32, Diffusion 256, Linear 256, FR 128, SMC-FR 128 (16 pinned cores in both views) | AMD EPYC 7713 | as gateway; fixed view to 52.3 s, best allocation to 60 s | 0.5 / 0.13 / 0.03 kJ/mol | final, 32 seeds (9942300–31) |
| alanine_phi | fixed N = 2048; best allocation ABF 16, Diffusion / Linear / FR / SMC-FR 1024 | NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713 (16-core PBS job) | Figure 5 grid: 240 linear points from 0 s; fixed view to 421.8 s, best allocation to 480 s | 1.0 / 0.5 / 0.35 kJ/mol | final: 16 of 16 seeds per method in both views (export 2026-12-13 22:09 SGT, commit 7ea03138) |

* Panels:
  * (a) fixed view, e_F against timed wall clock. Each seed's final value is held after its run ends (dotted); the
    run ends are listed in `wallclock/meta/<system>.json → w_end_min / w_end_max`. W* (gateway 29 s, LTA 43 s,
    alanine 400 s) is the fixed-view cap of the preregistered Ī_F^wall.
  * (b) best allocation, to W_cap (60 s CPU, 480 s A100).
  * (c) e_F against force evaluations, fixed view solid, best allocation dashed. CPU uses the records'
    `n_force_evals_at_save`; alanine uses N × save step.
* The alanine t = 0 save (0 force evaluations) is in the CSVs, but a log axis cannot show it, so (c) omits it.
* Thresholds come from `configs/paper_campaign/wallclock_*.json`. The medians on the Figure 5 grid equal
  `results/paper_campaign/summaries/wallclock.json` (Figure 5) to its 6 printed digits for all three systems
  (validated).
* **Supplementary ABF-w10** (alanine; secondary, descriptive): fixed view N = 2048, best allocation N = 128.
  `wallclock/data_supplementary/alanine_phi_<view>_eF_vs_{wall,force}_abf_w10.csv` (same wall grid as the main CSV),
  per-seed and raw files in `wallclock/per_seed_supplementary/`, meta `wallclock/meta/supplementary/alanine_phi_abf_w10.json`,
  figure `wallclock/figures/supplementary/alanine_phi_with_abf_w10`. Its 32 records are part of the 192 confirmation
  records; as in Figure 5, the alanine wall grid and W* (400 s, argmin ABF) are computed over all 192, so the split
  changes neither. Its medians equal Figure 5's ABF-w10 curves to 6 digits (validated).
* Wall-clock values hold only for the hardware named in each figure title.
