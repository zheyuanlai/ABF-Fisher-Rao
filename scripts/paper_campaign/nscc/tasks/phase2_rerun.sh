#!/bin/bash
# Paper campaign Phase 2, second pass: (1) the suites whose failures in job 26477310 came from the new diagnostic keys
# (now diagnostics-only), on the current tree; (2) the remaining failures of 26477310 re-run on the UNTOUCHED base commit
# 1b98401a (results/paper_campaign/validation/base_tree, git archive + symlinked data, built on the login node), to
# classify them as pre-existing or introduced.
set -u
R=$LB_ROOT
OUT=$R/results/paper_campaign/validation/${PC_JOB:-local}
BT=$R/results/paper_campaign/validation/base_tree
mkdir -p "$OUT/pytest" "$OUT/pytest_base"
[ -d "$BT/src" ] || { echo "missing $BT"; exit 2; }
ala() { ( source "$R/scripts/nscc_a100_alanine/env.sh"; export CUDA_VISIBLE_DEVICES=""; "$@" ); }
pids=()
for t in tests/test_parallel_gateway.py tests/test_parallel_lta.py tests/test_gateway_ladder_numba.py \
         tests/test_lta_ladder_numba.py tests/test_paper_campaign_selection.py tests/test_parallel_benchmark.py \
         tests/test_fr_controller.py; do
  NUMBA_NUM_THREADS=16 OMP_NUM_THREADS=16 timeout 5000 python -m pytest "$t" -q -p no:cacheprovider \
      > "$OUT/pytest/$(basename $t .py).log" 2>&1 & pids+=($!)
done
ala timeout 5000 python -m pytest tests/test_alanine_histogram.py -q -p no:cacheprovider \
    > "$OUT/pytest/test_alanine_histogram.log" 2>&1 & pids+=($!)
# base commit: same files, untouched code (PYTHONPATH -> the base tree's src)
for t in tests/test_parallel_gateway.py::test_box_muller_bitwise_and_thread_invariance tests/test_parallel_benchmark.py \
         tests/test_fr_controller.py; do
  ( cd "$BT" && PYTHONPATH=$BT/src NUMBA_NUM_THREADS=16 OMP_NUM_THREADS=16 timeout 5000 python -m pytest "$t" -q \
      -p no:cacheprovider > "$OUT/pytest_base/$(basename ${t%%::*} .py).log" 2>&1 ) & pids+=($!)
done
( cd "$BT" && source "$R/scripts/nscc_a100_alanine/env.sh" && cd "$BT" && export PYTHONPATH=$BT/src CUDA_VISIBLE_DEVICES="" \
  && timeout 5000 python -m pytest tests/test_alanine_histogram.py -q -p no:cacheprovider \
  > "$OUT/pytest_base/test_alanine_histogram.log" 2>&1 ) & pids+=($!)
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail + 1)); done
echo "=== current tree"
for f in "$OUT"/pytest/*.log; do printf '%-40s %s\n' "$(basename $f .log)" "$(tail -1 $f)"; done
echo "=== base commit 1b98401a"
for f in "$OUT"/pytest_base/*.log; do printf '%-40s %s\n' "$(basename $f .log)" "$(tail -1 $f)"; done
echo "PHASE2_RERUN_DONE nonzero=$fail"
exit 0
