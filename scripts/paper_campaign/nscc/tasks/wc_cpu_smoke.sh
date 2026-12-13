#!/bin/bash
# Paper campaign Phase 5, CPU wall-clock layer (scripts/paper_campaign/wc_cpu.py, configs/paper_campaign/wallclock_cpu.json
# DRAFT): the layer's smoke on one exclusive EPYC 7713 node.
#   1. hardware / topology facts (lscpu, sysfs L3 groups and NUMA nodes; wc_cpu.py topology)
#   2. tests/test_paper_campaign_wc_cpu.py; provisional frozen file (freeze.frozen_table, gateway + LTA only) under the
#      smoke output dir; knob check; warm-up compile (gateway C kernel, numba caches).  Any failure here stops the job.
#   3. the smoke plan: tiny fixed (2 seeds x 5 methods per system, 16 threads on a CCD pair) + tiny bench (N 16, 256;
#      serial, t 1, 16), timed with the registry, 1 Hz monitor and contention verdicts; summarize-bench
#   4. equality check (a): one replay-mode run per method at the frozen rung through the layer (8 threads, one CCD
#      each), bitwise against the pilot record results/paper_campaign/pilot/<bench>/<cell>/s<seed>.npz (SMC-FR: a fresh
#      Experiment I run, cells.run, on cores 112-113 at the same time); check (b): the layer's scorer == metrics.errors
#   5. (WC_SMOKE_EXTRAS=1 only; default 0) the decision pipeline and the law check at tiny sizes
#   6. smoke-report.  Last line: WC_CPU_SMOKE PASSED | FAILED (exit status 0 | 1).
#   qsub -P personal-e1297740 -q normal -l select=1:ncpus=128:mem=200gb -l walltime=00:35:00 \
#        -v TASK=<this file>,WC_CPU_COMMIT=<sha> scripts/paper_campaign/nscc/cpu_task.pbs
# The tree run is the repository holding this script (compute nodes have no git: pass WC_CPU_COMMIT).  Output:
# results/paper_campaign/wallclock/cpu_smoke/<PBS job id> (a fresh directory per job: nothing is overwritten); caches
# under $LB_LOGS/wc_cpu_cache (scratch, outside the tree, never $HOME).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TREE=$(cd "$HERE/../../../.." && pwd)
cd "$TREE" || exit 2
MAIN=/scratch/users/nus/e1297740/ABF-Fisher-Rao
export PYTHONPATH=$TREE/src CUDA_VISIBLE_DEVICES="" WC_CPU_COMMIT=${WC_CPU_COMMIT:-unrecorded}
CACHE=${WC_CPU_CACHE:-$LB_LOGS/wc_cpu_cache}
export WC_CPU_CACHE=$CACHE
export NUMBA_CACHE_DIR=$CACHE/numba_$(echo "$TREE" | sha256sum | cut -c1-12) GW_PARALLEL_BUILD_DIR=$CACHE/gw_build
export XDG_CACHE_HOME=$CACHE/xdg MPLCONFIGDIR=$CACHE/mpl
export WC_CPU_OUT_ROOT=${WC_CPU_OUT_ROOT:-$TREE/results/paper_campaign/wallclock/cpu_smoke/${PC_JOB:-local}}
export WC_CPU_PILOT_ROOT=${WC_CPU_PILOT_ROOT:-$MAIN/results/paper_campaign/pilot}
export WC_CPU_FROZEN=$WC_CPU_OUT_ROOT/provisional_frozen.json
OUT=$WC_CPU_OUT_ROOT
EXTRAS=${WC_SMOKE_EXTRAS:-0}
if [ -e "$OUT/smoke_report.json" ]; then echo "refusing: $OUT already holds a finished smoke"; exit 2; fi
mkdir -p "$OUT" "$NUMBA_CACHE_DIR" "$GW_PARALLEL_BUILD_DIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" cache/lta
[ -e cache/lta/framework.npz ] || cp "$MAIN/cache/lta/framework.npz" cache/lta/framework.npz
W="python scripts/paper_campaign/wc_cpu.py"
FAIL=0
step() {   # step <name> <command...>: run, report rc and seconds, count failures
  local name=$1; shift
  local t0=$SECONDS
  "$@"
  local rc=$?
  echo "STEP $name rc $rc $((SECONDS - t0)) s"
  [ "$rc" -eq 0 ] || FAIL=$((FAIL + 1))
  return "$rc"
}
abort() { echo "WC_CPU_SMOKE FAILED (aborted at $1)"; exit 1; }
echo "tree $TREE commit $WC_CPU_COMMIT out $OUT numba_cache $NUMBA_CACHE_DIR gw_build $GW_PARALLEL_BUILD_DIR"
echo "framework $(sha256sum cache/lta/framework.npz | cut -c1-16) pilot_root $WC_CPU_PILOT_ROOT"
python -c "import numba, numpy, torch, sys; print('python', sys.version.split()[0], 'numba', numba.__version__, 'numpy', numpy.__version__, 'torch', torch.__version__)"

echo "=== 1. hardware"
lscpu | grep -E '^(Model name|CPU\(s\)|Thread|Core|Socket|NUMA node|L3|On-line)'
echo "L3 of cpu0: $(cat /sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list)  cpu120: $(cat /sys/devices/system/cpu/cpu120/cache/index3/shared_cpu_list)"
for n in 0 1 7; do echo "NUMA node$n: $(cat /sys/devices/system/node/node$n/cpulist 2>/dev/null)"; done
echo "job cpuset: $(cat /proc/self/status | sed -n 's/^Cpus_allowed_list:\s*//p')"
TOPO=""
$W topology > "$OUT/topology.json" 2>&1 || TOPO="--no-topology-check"
tail -1 "$OUT/topology.json"
[ -z "$TOPO" ] || echo "WARNING: topology differs from the config; timed runs continue with $TOPO (flagged)"

echo "=== 2. tests, frozen, knobs, warm-up"
step pytest python -m pytest -q -p no:cacheprovider tests/test_paper_campaign_wc_cpu.py || abort pytest
step frozen $W provisional-frozen --out "$WC_CPU_FROZEN" || abort frozen
step knobs $W knob-check || abort knobs
t0=$SECONDS
NUMBA_NUM_THREADS=8 OMP_NUM_THREADS=8 NUMBA_THREADING_LAYER=omp taskset -c 0-7 $W warm --system gateway --threads 8 > "$OUT/warm_gateway.log" 2>&1 &
p1=$!
NUMBA_NUM_THREADS=8 OMP_NUM_THREADS=8 NUMBA_THREADING_LAYER=omp taskset -c 16-23 $W warm --system lta --threads 8 > "$OUT/warm_lta.log" 2>&1 &
p2=$!
taskset -c 32 $W warm-serial --system gateway > "$OUT/warm_serial_gateway.log" 2>&1 &
p3=$!
taskset -c 40 $W warm-serial --system lta > "$OUT/warm_serial_lta.log" 2>&1 &
p4=$!
WFAIL=0
for p in $p1 $p2 $p3 $p4; do wait $p || WFAIL=$((WFAIL + 1)); done
tail -n 3 "$OUT"/warm_*.log
echo "STEP warm rc $WFAIL $((SECONDS - t0)) s"
[ "$WFAIL" -eq 0 ] || abort warm

echo "=== 3. smoke plan: fixed + bench"
for s in gateway lta; do
  step plan_fixed_$s $W plan fixed --system $s --smoke || abort plan_fixed
  step plan_bench_$s $W plan bench --system $s --smoke || abort plan_bench
done
step smoke_runs timeout 600 $W run $TOPO --idle-max-wait 30 --jobs "$OUT/jobs/gateway_fixed_smoke.jsonl" \
    "$OUT/jobs/lta_fixed_smoke.jsonl" "$OUT/jobs/gateway_bench_smoke.jsonl" "$OUT/jobs/lta_bench_smoke.jsonl" || abort smoke_runs
for s in gateway lta; do step summarize_bench_$s $W summarize-bench --system $s; done

echo "=== 4. equality checks"
for s in gateway lta; do step plan_equal_$s $W plan equal --system $s || abort plan_equal; done
timeout 1200 $W run --mode packed --cores 112,113 --jobs "$OUT/jobs/gateway_equal_ref.jsonl" "$OUT/jobs/lta_equal_ref.jsonl" > "$OUT/equal_ref_driver.log" 2>&1 &
pref=$!
step equal_runs timeout 1200 $W run $TOPO --exclude-ccds 14 --idle-max-wait 30 --jobs "$OUT/jobs/gateway_equal.jsonl" "$OUT/jobs/lta_equal.jsonl"
wait $pref
rc=$?
cat "$OUT/equal_ref_driver.log"
echo "STEP equal_refs rc $rc"
[ "$rc" -eq 0 ] || FAIL=$((FAIL + 1))
for s in gateway lta; do step check_equal_$s $W check-equal --system $s; done

if [ "$EXTRAS" = "1" ]; then
  echo "=== 5. decision pipeline at tiny sizes (pilot -> allocation -> confirm) and the law check"
  for s in gateway lta; do step plan_pilot_$s $W plan pilot --system $s --smoke; done
  step pilot_runs timeout 600 $W run $TOPO --idle-max-wait 30 --jobs "$OUT/jobs/gateway_pilot_smoke.jsonl" "$OUT/jobs/lta_pilot_smoke.jsonl"
  for s in gateway lta; do
    step alloc_$s $W decide-allocation --system $s
    step plan_confirm_$s $W plan confirm --system $s --smoke
  done
  step confirm_runs timeout 600 $W run $TOPO --idle-max-wait 30 --jobs "$OUT/jobs/gateway_confirm_smoke.jsonl" "$OUT/jobs/lta_confirm_smoke.jsonl"
  for s in gateway lta; do step plan_law_$s $W plan law --system $s --smoke; done
  step law_runs timeout 600 $W run --mode packed --cores 0-119 --jobs "$OUT/jobs/gateway_law_smoke.jsonl" "$OUT/jobs/lta_law_smoke.jsonl"
  for s in gateway lta; do step law_summary_$s $W law-summary --system $s > "$OUT/law_summary_$s.txt"; done
fi

echo "=== 6. report"
step report $W smoke-report > "$OUT/smoke_report.txt"
python - "$OUT" <<'EOF'
import json, sys, os
out = sys.argv[1]
r = json.load(open(os.path.join(out, "smoke_report.json")))
for s, d in r["systems"].items():
    print(s, {k: v for k, v in d.items() if k.endswith("_complete") or k.endswith("_failed")})
    for m, v in d.get("fixed_throughput", {}).items():
        print(f"  fixed {m}: N {v['N']} t {v['threads']} n_steps {v['n_steps']} us/walker-step (2nd half) "
              f"{[round(x, 5) for x in v['us_per_walker_step']]} whole {[round(x, 5) for x in v['us_per_walker_step_whole']]} "
              f"[{v['hardware']}]")
    for m, dd in d.get("bench_fastest", {}).items():
        print(f"  bench fastest {m}: " + " ".join(f"N{N}={x['impl'][:3]}{x['threads']}:{x['us_per_walker_step']:.4f}us" for N, x in dd.items()))
    e = d.get("equal_check", {})
    print(f"  equal check passed={e.get('passed')} scorer={e.get('scorer_check', {}).get('passed')}")
EOF
echo "failures $FAIL"
if [ "$FAIL" -eq 0 ]; then echo "WC_CPU_SMOKE PASSED"; exit 0; fi
echo "WC_CPU_SMOKE FAILED ($FAIL steps)"
exit 1
