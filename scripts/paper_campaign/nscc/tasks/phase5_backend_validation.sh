#!/bin/bash
# Paper campaign Phase 5 (docs/paper_campaign/EXPERIMENT_PLAN.md section 6.2): identity gates of the walker-parallel
# CPU backends at the wall-clock sizes, every method (abf, fr, linear, laplacian, smc) x KDE kernel (historical,
# images) x sigma rung (sigma_0; also the widest rung for the KDE methods), gateway N 2048 / 160 000 steps and LTA
# N 1024 / 12 000 steps: replay == production engine bitwise and counter thread-invariant at threads 1, 4, 16
# (scripts/paper_campaign/validate_backends.py).  8 case processes at a time, each on its own 16 cores (two CCDs)
# of the exclusive EPYC 7713 node, NUMBA_NUM_THREADS = OMP_NUM_THREADS = 16 (env.sh sets 1).
# Last line: PHASE5_BACKEND_VALIDATION PASSED | FAILED.
#   qsub -P personal-e1297740 -l walltime=00:40:00 -v TASK=<this file>[,P5_COMMIT=<sha>] \
#        scripts/paper_campaign/nscc/cpu_task.pbs
# The tree validated is the repository holding this script (compute nodes have no git: pass P5_COMMIT to record the
# commit).  numba cache and the gateway kernel build go to $LB_LOGS/p5_cache (outside the tree).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TREE=$(cd "$HERE/../../../.." && pwd)
cd "$TREE" || exit 2
export PYTHONPATH=$TREE/src CUDA_VISIBLE_DEVICES="" P5_COMMIT=${P5_COMMIT:-unrecorded}
CACHE=${P5_CACHE:-$LB_LOGS/p5_cache}
export NUMBA_CACHE_DIR=$CACHE/numba_$(echo "$TREE" | sha256sum | cut -c1-12) GW_PARALLEL_BUILD_DIR=$CACHE/gw_build
OUT=$LB_LOGS/p5_validation_${PC_JOB:-local}
mkdir -p "$OUT" "$NUMBA_CACHE_DIR" "$GW_PARALLEL_BUILD_DIR"
V=scripts/paper_campaign/validate_backends.py
echo "tree $TREE commit $P5_COMMIT out $OUT numba_cache $NUMBA_CACHE_DIR"
python -c "import numba, numpy, sys; print('python', sys.version.split()[0], 'numba', numba.__version__, 'numpy', numpy.__version__)"
# compile once (numba cache, gateway OpenMP kernel) before the concurrent case processes
for sys_ in gateway lta; do
  NUMBA_NUM_THREADS=16 OMP_NUM_THREADS=16 taskset -c 0-15 python $V warm --system $sys_ || { echo "warm $sys_ failed"; exit 3; }
done
python $V plan > "$OUT/plan.txt" || exit 3
echo "cases $(wc -l < "$OUT/plan.txt")"
NSLOT=8
run_slot() {
  local slot=$1 i=0 lo=$((16 * $1)) hi=$((16 * $1 + 15))
  while read -r system method kernel sigma mult; do
    if [ $((i % NSLOT)) -eq "$slot" ]; then
      local tag="${system}_${method}_${kernel}_${sigma}"
      NUMBA_NUM_THREADS=16 OMP_NUM_THREADS=16 timeout 1800 taskset -c $lo-$hi python $V case "$system" "$method" \
          "$kernel" "$sigma" "$mult" --threads 1,4,16 --out "$OUT/case_${tag}.json" > "$OUT/case_${tag}.log" 2>&1
      echo "slot $slot cores $lo-$hi $tag exit $? $(tail -1 "$OUT/case_${tag}.log" | cut -c1-220)"
    fi
    i=$((i + 1))
  done < "$OUT/plan.txt"
}
pids=()
for s in $(seq 0 $((NSLOT - 1))); do run_slot "$s" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
echo "=== summary"
python $V summarize "$OUT" --out "$OUT/summary.json"
