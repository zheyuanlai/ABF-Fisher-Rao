#!/bin/bash
# Paper campaign Phase 5 (docs/paper_campaign/EXPERIMENT_PLAN.md section 6.2): the pytest suites of the walker-parallel
# CPU backends (tests/test_parallel_gateway.py, tests/test_parallel_lta.py and, when present,
# tests/test_paper_campaign_parallel.py), each file in its own process on its own 16 cores (two CCDs) of the exclusive
# EPYC 7713 node, NUMBA_NUM_THREADS = OMP_NUM_THREADS = 16 (env.sh sets 1).
#   qsub -P personal-e1297740 -l walltime=00:40:00 -v TASK=<this file>[,P5_TREE=<tree>,P5_COMMIT=<sha>] \
#        scripts/paper_campaign/nscc/cpu_task.pbs
# P5_TREE: the source tree to test (default: the repository holding this script), e.g. a `git archive` of the base
# commit (+ cache/lta/framework.npz) to classify a failure as pre-existing.  P5_COMMIT: the commit it holds (compute
# nodes have no git; recorded in the log only).  numba cache and the gateway kernel build go to $LB_LOGS/p5_cache
# (outside every tree: test_k0 requires the .so outside the repository).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TREE=${P5_TREE:-$(cd "$HERE/../../../.." && pwd)}
cd "$TREE" || exit 2
export PYTHONPATH=$TREE/src CUDA_VISIBLE_DEVICES=""
CACHE=${P5_CACHE:-$LB_LOGS/p5_cache}
export NUMBA_CACHE_DIR=$CACHE/numba_$(echo "$TREE" | sha256sum | cut -c1-12) GW_PARALLEL_BUILD_DIR=$CACHE/gw_build
OUT=$LB_LOGS/p5_tests_${PC_JOB:-local}_$(basename "$TREE")
mkdir -p "$OUT" "$NUMBA_CACHE_DIR" "$GW_PARALLEL_BUILD_DIR"
echo "tree $TREE commit ${P5_COMMIT:-unrecorded} out $OUT numba_cache $NUMBA_CACHE_DIR"
python -c "import numba, numpy, sys; print('python', sys.version.split()[0], 'numba', numba.__version__, 'numpy', numpy.__version__)"
FILES="tests/test_parallel_gateway.py tests/test_parallel_lta.py tests/test_paper_campaign_parallel.py"
pids=()
slot=0
for t in $FILES; do
  [ -f "$t" ] || { echo "skip $t (absent in this tree)"; continue; }
  lo=$((16 * slot)); hi=$((lo + 15)); slot=$((slot + 1))
  NUMBA_NUM_THREADS=16 OMP_NUM_THREADS=16 timeout 2000 taskset -c $lo-$hi python -m pytest "$t" -q -rfE \
      -p no:cacheprovider > "$OUT/$(basename "$t" .py).log" 2>&1 & pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail + 1)); done
echo "=== failures / errors"
grep -h "^FAILED\|^ERROR" "$OUT"/*.log
echo "=== pytest (last line per file)"
for f in "$OUT"/*.log; do printf '%-36s %s\n' "$(basename "$f" .log)" "$(tail -1 "$f")"; done
echo "PHASE5_BACKEND_TESTS_DONE files_failed=$fail tree=$TREE commit=${P5_COMMIT:-unrecorded}"
exit $fail
