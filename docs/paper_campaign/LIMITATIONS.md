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
