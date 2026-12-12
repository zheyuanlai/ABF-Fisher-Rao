#!/bin/bash
# Paper campaign Phase 2 (docs/paper_campaign/VALIDATION.md): bitwise regression of every engine against the
# pre-campaign commit, the campaign's selection-law tests and the existing suites of every touched module, each
# pytest file in its own process.  Needs results/paper_campaign/validation/base (validate.py extract, login node).
set -u
R=$LB_ROOT
OUT=$R/results/paper_campaign/validation/${PC_JOB:-local}
BASE=$R/results/paper_campaign/validation/base
mkdir -p "$OUT/pytest"
[ -f "$BASE/BASE.json" ] || { echo "missing $BASE/BASE.json (run validate.py extract on the login node)"; exit 2; }
echo "output $OUT  base $(cat $BASE/BASE.json)"
ala() { ( source "$R/scripts/nscc_a100_alanine/env.sh"; export CUDA_VISIBLE_DEVICES=""; "$@" ); }

pids=()
python scripts/paper_campaign/validate.py regress --old "$BASE" --what numba --out "$OUT/regress_numba.json" \
    > "$OUT/regress_numba.log" 2>&1 & pids+=($!)
ala python scripts/paper_campaign/validate.py regress --old "$BASE" --what alanine --out "$OUT/regress_alanine.json" \
    > "$OUT/regress_alanine.log" 2>&1 & pids+=($!)
NUMBA_TESTS="tests/test_paper_campaign_selection.py tests/test_gateway_ladder_numba.py tests/test_lta_ladder_numba.py
  tests/test_lrs_laplacian.py tests/test_gateway_smc_numba.py tests/test_lta_fr_stop.py tests/test_fr_controller.py
  tests/test_eqb_metrics.py tests/test_gateway_numba.py tests/test_lta_validation.py
  deliverables/UROPS_2026/scripts/test_meta_engine.py"
PAR_TESTS="tests/test_parallel_gateway.py tests/test_parallel_lta.py tests/test_parallel_benchmark.py"
ALA_TESTS="tests/test_paper_campaign_alanine.py tests/test_alanine_1d.py tests/test_alanine_smc_wfr.py
  tests/test_alanine_sampler.py tests/test_alanine_histogram.py tests/test_alanine_marginal.py
  tests/test_alkanes_periodic.py tests/test_alkanes_density2d.py"
for t in $NUMBA_TESTS; do
  timeout 13000 python -m pytest "$t" -q -p no:cacheprovider > "$OUT/pytest/$(basename $t .py).log" 2>&1 & pids+=($!)
done
for t in $PAR_TESTS; do
  NUMBA_NUM_THREADS=16 OMP_NUM_THREADS=16 timeout 13000 python -m pytest "$t" -q -p no:cacheprovider \
      > "$OUT/pytest/$(basename $t .py).log" 2>&1 & pids+=($!)
done
for t in $ALA_TESTS; do
  ala timeout 13000 python -m pytest "$t" -q -p no:cacheprovider > "$OUT/pytest/$(basename $t .py).log" 2>&1 & pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail + 1)); done
echo "=== regression"
tail -1 "$OUT/regress_numba.log"; tail -1 "$OUT/regress_alanine.log"
echo "=== pytest (last line per file)"
for f in "$OUT"/pytest/*.log; do printf '%-40s %s\n' "$(basename $f .log)" "$(tail -1 $f)"; done
echo "PHASE2_TESTS_DONE failures=$fail"
exit $fail
