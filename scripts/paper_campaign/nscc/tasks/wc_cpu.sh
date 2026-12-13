#!/bin/bash
# Paper campaign Phase 5, CPU wall-clock layer (scripts/paper_campaign/wc_cpu.py, configs/paper_campaign/wallclock_cpu.json):
# one production kind of one system on one exclusive EPYC 7713 node.  NOT to be submitted before the freeze
# (results/paper_campaign/calibration/frozen.json) and the user's decision on the DRAFT config values.
#   WC_KIND   fixed | bench | pilot | confirm | law      WC_SYSTEM gateway | lta
#   pilot needs <out>/<system>/bench/summary.json (summarize-bench of a finished bench); confirm needs
#   <out>/<system>/pilot/allocation.json (decide-allocation of a finished pilot).  The job list is planned once
#   (<out>/jobs/<system>_<kind>.jsonl) and a rerun resumes: complete records are skipped, a record of another signature
#   stops the driver (never overwritten).
#   qsub -P personal-e1297740 -q normal -l select=1:ncpus=128:mem=200gb -l walltime=HH:MM:SS \
#        -v TASK=<this file>,WC_KIND=fixed,WC_SYSTEM=gateway,WC_CPU_COMMIT=<sha> scripts/paper_campaign/nscc/cpu_task.pbs
# Last line: WC_CPU <kind> <system> DONE | FAILED.
set -u
: "${WC_KIND:?pass WC_KIND via qsub -v}" "${WC_SYSTEM:?pass WC_SYSTEM via qsub -v}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TREE=$(cd "$HERE/../../../.." && pwd)
cd "$TREE" || exit 2
MAIN=/scratch/users/nus/e1297740/ABF-Fisher-Rao
export PYTHONPATH=$TREE/src CUDA_VISIBLE_DEVICES="" WC_CPU_COMMIT=${WC_CPU_COMMIT:-unrecorded}
CACHE=${WC_CPU_CACHE:-$LB_LOGS/wc_cpu_cache}
export WC_CPU_CACHE=$CACHE
export NUMBA_CACHE_DIR=$CACHE/numba_$(echo "$TREE" | sha256sum | cut -c1-12) GW_PARALLEL_BUILD_DIR=$CACHE/gw_build
export XDG_CACHE_HOME=$CACHE/xdg MPLCONFIGDIR=$CACHE/mpl
export WC_CPU_OUT_ROOT=${WC_CPU_OUT_ROOT:-$TREE/results/paper_campaign/wallclock/cpu}
OUT=$WC_CPU_OUT_ROOT
mkdir -p "$OUT" "$NUMBA_CACHE_DIR" "$GW_PARALLEL_BUILD_DIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" cache/lta
[ -e cache/lta/framework.npz ] || cp "$MAIN/cache/lta/framework.npz" cache/lta/framework.npz
W="python scripts/paper_campaign/wc_cpu.py"
echo "tree $TREE commit $WC_CPU_COMMIT kind $WC_KIND system $WC_SYSTEM out $OUT frozen ${WC_CPU_FROZEN:-<calibration frozen.json>}"
lscpu | grep -E '^(Model name|CPU\(s\)|Thread|NUMA node\(s\)|L3)'
$W topology > "$OUT/topology_${PC_JOB:-local}.json" 2>&1 || { tail -3 "$OUT/topology_${PC_JOB:-local}.json"; echo "WC_CPU $WC_KIND $WC_SYSTEM FAILED (topology)"; exit 3; }
$W knob-check || { echo "WC_CPU $WC_KIND $WC_SYSTEM FAILED (knobs)"; exit 3; }
NUMBA_NUM_THREADS=8 OMP_NUM_THREADS=8 NUMBA_THREADING_LAYER=omp taskset -c 0-7 $W warm --system "$WC_SYSTEM" --threads 8 || exit 3
taskset -c 8 $W warm-serial --system "$WC_SYSTEM" || exit 3
JOBS=$OUT/jobs/${WC_SYSTEM}_${WC_KIND}.jsonl
[ -e "$JOBS" ] || $W plan "$WC_KIND" --system "$WC_SYSTEM" || exit 3
if [ "$WC_KIND" = law ]; then
  $W run --mode packed --cores 0-119 --jobs "$JOBS"; rc=$?
  $W law-summary --system "$WC_SYSTEM"
else
  $W run --jobs "$JOBS"; rc=$?
  [ "$WC_KIND" = bench ] && $W summarize-bench --system "$WC_SYSTEM"
  [ "$WC_KIND" = pilot ] && $W decide-allocation --system "$WC_SYSTEM"
  # W* by rule from the fixed-replica runs (+ Ibar_F^wall(W*) of every fixed and confirmation run)
  { [ "$WC_KIND" = fixed ] || [ "$WC_KIND" = confirm ]; } && $W w-star --system "$WC_SYSTEM"
  # confirmation summary + the §6.1 speed-ups (both views); 'incomplete' until every seed of every arm is in
  [ "$WC_KIND" = confirm ] && $W summarize-confirm --system "$WC_SYSTEM"
fi
if [ "$rc" -eq 0 ]; then echo "WC_CPU $WC_KIND $WC_SYSTEM DONE"; else echo "WC_CPU $WC_KIND $WC_SYSTEM FAILED (rc $rc)"; fi
exit "$rc"
