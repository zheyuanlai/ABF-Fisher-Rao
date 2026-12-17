# Paper campaign: limitations

Recorded as they are found, before the results they qualify. Each entry names its evidence.

## Validation

* **Linear convention rule had little power.** The predeclared gateway rule (plan §1) compares the share of
  replacements not chosen by score. Under the accepted gateway pool law, any arm with sparse, one-sided events has a
  share near 0.84 (smoke: FR 0.848, Linear 0.837 at the anchor), so the rule could not have separated the two
  conventions. The mirror convention stays as predeclared. The residual mean score of gateway Linear is about twice
  FR's (0.0104 vs 0.0048 per opportunity at N 2048), both small; in B2 they are equal (0.0078). VALIDATION.md §3.
* **B2 pairing up to the first event covers 1–2 saves.** B2 selects from t = 0 and saves every 0.5, so the smoke's
  "identical to ABF before the first replacement" check covers almost nothing there; B2 pairing rests on T7 (zero
  strength = ABF bitwise over a whole run) and the bitwise regression against `meta_engine.py`. VALIDATION.md §3.
* **Pre-existing test failures**, identical on the untouched base commit (VALIDATION.md §2): the numba Box–Muller
  normals differ from the pure-Python reference on the compute-node compile target (matters for the Phase 5 parallel
  backends, whose validation must run on the timing node type); two alanine fixture tests generated on another
  platform; two GPU-guard tests on a CPU node. `test_fr_controller.py` could not run (missing ERI cache); the R2 stop
  is covered for LTA by `test_lta_fr_stop.py` and by the smoke's R2 arms.
* **Alanine pairing is statistical only.** GPU reductions are not bitwise reproducible, so alanine arms share the
  initial ensemble and the per-seed noise streams but are not identical up to the first selection event.
* **The φ reference run starts away from its tilted target.** The unbiased 2 ps thermalisation of the
  `reference_tilted` init undoes the tilt along φ (P(φ > 0) 0.335 against 0.495); the ψ init matches its target.
  The accumulators pool [10, 100] ps only, and the acceptance rules check stationarity in that window.
  VALIDATION.md §7.

## Calibration

* **B2 configurations sit at the activity floor.** On B2 the pilot I_F ratio grows with the realised turnover R for
  every method (Diffusion at σ 0.1: R 0.29 → 34 gives ratio 1.004 → 1.26). The negative-benchmark rule (plan §4.2
  item 6: the lowest-ratio safe and active rung) therefore freezes each method just above the floor R = 0.223: FR
  0.224, Linear 0.281, Diffusion 0.292. The B2 comparison is at matched, minimal activity by design. It tests
  whether a minimally active method still harms, not how much a strongly active one would.
* **The common κ axis does not equalise Diffusion's activity across σ.** κ normalises the first-mode rate, but at
  small bandwidth the Laplacian score is dominated by high-frequency KDE noise. On B2, the realised R per unit
  κ/κ₀ of Diffusion is ≈ 600 at σ 0.1 and ≈ 1.4 at σ 2.25 (≈ 400×). Its frozen B2 dose (κ₀/2048, σ 0.1) is
  therefore far down the ladder in κ but not in activity. The activity floor, not κ, is the quantity matched
  across methods. Evidence: `results/paper_campaign/calibration/b2/decision.json`.

## Experiment I (production)

* **SMC-FR is not safety-calibrated.** SMC-FR inherits FR's frozen rate (plan §4.2), so the calibration safety rule
  was never applied to it. In production on B1 its median minimum windowed ESS/N is 0.052, and 32/32 seeds fall
  below 0.15 (3 with family share > 0.10). On B3, 15/32 seeds fall below 0.15. Its B1 gain (−45.8 %, and better
  than FR in family 2) comes with strong genealogical collapse. B1 Diffusion (8/32 seeds below 0.15) and B1 FR
  (1/32) are milder. RESULTS §1.3; `results/paper_campaign/figures/NOTES.md`.
* **The alanine B4 gain depends on the error weight.** With the preregistered equilibrium weight, every selection
  method beats ABF by 14–15 %. With the uniform weight, every one is 8–10 % worse, the excess sitting at
  φ ≈ 40–90°. A claim of better free energy on B4 holds for the equilibrium-weighted error only. RESULTS §1.6.
* **B5 is a hidden-coordinate case, not a test of the selection step.** With ξ = ψ, the ψ marginal is nearly uniform
  under ABF, so selection is almost idle (R 0.03–0.06). The hidden φ > 0 population is the bottleneck: it reaches
  ≈ 0.085 by 100 ps against 0.321. The null result says that a marginal method cannot fix a slow orthogonal
  coordinate. It says nothing about selection strength.
* **One horizon, one replica count per benchmark.** Every Experiment I result is at the benchmark's fixed N and
  horizon (Table 1 of the paper). Gains may differ at other N; Experiment II varies N only for wall-clock.
* **The B1 mean-force error has a within-bin floor.** Raw e_F′ flattens at 0.0326–0.0345 for every arm, a
  discretisation floor of 0.0323. Figure 2b draws e_F′ with the floor removed. The primary metric (e_F) has no such
  floor.
* **A faster marginal is not a better estimate, nor the reverse.** On B3, SMC-FR reaches the flattest marginal (e_ξ
  0.036 at T) but a worse e_F(T) than FR (0.047 vs 0.033). On B4 the selection arms have the lower free-energy error
  and, from about 30 ps, the less flat marginal (+17 to +23 % over 25–50 ps; `docs/ALANINE_PHI_MARGINAL.md` §9).
  Claim (a) (faster marginal) and claim (c) (better free energy) are reported separately and do not imply each other.
* **The marginal error is an exploratory read-out with a chosen bandwidth.** e_ξ uses a KDE at the calibration anchor
  σ₀, chosen after every run and after B4 / B5 had been looked at under several bandwidths (PREREGISTRATION §8
  item 4). The KDE at (2/3)σ₀ and (4/3)σ₀ and the raw histogram give the same signs wherever the σ₀ difference
  exceeds 2 %, except B4's whole-run average (1–100 ps, ±2 %, which mixes an early gain and a later loss); the sizes
  depend on h. The reference level assumes independent walkers; walkers that share
  ancestry after selection are not.

## Experiment II (wall-clock)

* **The LTA law check is not shown for FR.** On B3, FR's counter-noise sample has lower error than the validated
  serial engine's: Ī_F 0.898 [0.839, 0.982] and e_F(T) 0.770 [0.669, 0.903] (64 vs 64 seeds, disjoint).
  * Post hoc, the confirmation's counter block agrees with the serial block (0.962, 0.979). Two same-engine blocks
    differ as much as the flagged pair, so sampling spread is the likelier reading.
  * It is not settled: pooled counter blocks still sit 7 % (Ī_F) and 15 % (e_F(T)) below serial.
  * If real, the effect favours FR. It does not bias the speed-ups, which compare methods within one engine.
  * It would affect any claim that the timed FR engine reproduces Experiment I's FR. A fresh 128 + 128 seed law
    rerun for FR on LTA (about 60 SU) would settle it; it has not been run. RESULTS §2.1.
* **Best allocation decides more than the method.** ABF at its pilot-chosen N is 10× faster to mid accuracy on B1
  than at the fixed N. Against that ABF, no method's mid-accuracy speed-up is resolved on B1 or B3. The fixed-replica
  speed-ups (0.24–0.30 on B1; ABF censored on B3) describe selection at the Experiment I replica count only.
* **The pilot chose N on 8 seeds.** The chosen N is a point estimate. LTA's FR pilot was a three-way tie (128, 256,
  512) broken by the preregistered rule. A different N could change the best-allocation ratios.
* **Wall-clock depends on hardware and implementation.** Every time is on one AMD EPYC 7713 node (CPU) or one A100
  with 2 host cores (alanine), with the implementation the bench chose per arm. The overhead of selection (0–6 % on
  B1, 2–18 % on B3, within ±3 % on the A100) belongs to these implementations.
* **Alanine wall-clock: 16 seeds, one weighting, a matched ramp.**
  * The alanine confirmation has 16 seeds (option (b)), so its intervals are wider than the CPU systems'.
  * Every threshold uses the equilibrium-weighted e_F, so the B4 weighting reversal (§1.6) applies here too.
  * The baseline is ABF with the same 5 ps ramp as every selection method. The selection methods reach mid and
    strict accuracy about 40 % sooner than this ABF (RESULTS §2.2).
  * They do not beat ABF with a 10 ps ramp (ABF-w10, supplementary RESULTS §S). There, selection is 5–23 % slower at
    mid and tied at strict, except Diffusion in the best-allocation view (0.902 [0.640, 0.998]).
  * Selection with a 10 ps ramp was not run, so whether the two gains add up is unknown.

