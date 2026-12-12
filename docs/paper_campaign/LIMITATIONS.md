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
  Cost: burn-in only, inside the discarded first 10 ps; stationarity is checked by the acceptance rules.
  VALIDATION.md §7.
