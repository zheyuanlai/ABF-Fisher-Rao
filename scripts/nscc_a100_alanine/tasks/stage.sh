#!/bin/bash
# One lane job of the frozen study (1 or more A100s).  Any number of lane jobs (gdev <= 2 h, g1, g2 with 2 GPUs) share
# every job list through atomic claims (runner.py --claims), so no run is done twice; a runner claims only runs it can
# finish before the job's walltime and releases the claims of jobs that are no longer running.  With k GPUs the job
# runs k runners, one per GPU, each in its own slice of whole physical cores (ala_common.cpu_slices), so two runs never
# share a core.  STAGES (qsub -v, ':'-separated):
#   bench      throughput windows, 3 repeats
#   prod       every rung and method, 8 seeds (each list starts with the initial-ensemble jobs it needs)
# Chain: at its end the job resubmits itself (same walltime and select, LANE_GEN + 1) iff the lists are not complete,
# it finished at least one run, no run of it failed twice, results/nscc_a100_alanine/STOP is absent and
# LANE_GEN < LANE_MAX_GEN.  When every bench and prod record is complete, the first job to get the lock writes the
# tables and figures.  The child refuses to run if ALA_ENV / torch differ from campaign.json 'software'.
#   qsub -N a100_ala_L1 -P personal-e1297740 -l walltime=02:00:00 \
#        -v TASK=scripts/nscc_a100_alanine/tasks/stage.sh,STAGES=bench:prod,ALA_ENV=<frozen env> \
#        scripts/nscc_a100_alanine/pbs/gpu_task.pbs
#   2 GPUs: add -l select=1:ncpus=32:ngpus=2:mem=220gb and ALA_SELECT=1:ncpus=32:ngpus=2:mem=220gb to -v
set -u
P=scripts/nscc_a100_alanine
R=results/nscc_a100_alanine
STAGES=${STAGES:-bench:prod}
GEN=${LANE_GEN:-0}
JOB=${PBS_JOBID%%.*}
python $P/freeze.py check || { echo "FREEZE CHECK FAILED"; exit 3; }
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:?}"
NG=${#GPUS[@]}
mapfile -t SLICES < <(python -c "import sys; sys.path.insert(0, '$P'); import ala_common as A; print('\n'.join(A.cpu_slices($NG)))")
echo "LANE gen $GEN stages $STAGES env $ALA_ENV gpus $NG"
lane() {    # lane i: one runner chain on GPU i, inside CPU slice i; prints 'LANE_RESULT ok fail'
    local i=$1 ok=0 fail=0 out
    for st in ${STAGES//:/ }; do
        echo "STAGE $st $(date -u +%FT%TZ)"
        python $P/plan.py "$st"
        for pass in 1 2; do
            out=$(CUDA_VISIBLE_DEVICES=${GPUS[$i]} taskset -c "${SLICES[$i]}" python $P/runner.py \
                --jobs $R/jobs/$st.jsonl --claims $R/claims/$st --stop-file $R/STOP | tee /dev/stderr)
            set -- $(echo "$out" | awk '/^RUNNER_DONE/{print $2, $3}')
            ok=$((ok + ${1:-0}))
            [ "$pass" = 2 ] && fail=$((fail + ${2:-0}))
        done
    done 2>&1
    echo "LANE_RESULT $ok $fail"
}
pids=()
for i in "${!GPUS[@]}"; do
    echo "lane $i: GPU ${GPUS[$i]} cpus ${SLICES[$i]}"
    lane "$i" > "$ABFFR_LOGS/stage_${JOB}_lane$i.log" 2>&1 &
    pids+=($!)
    sleep 5                                       # staggered: the lanes do not plan / claim at the same instant
done
for p in "${pids[@]}"; do wait "$p"; done
ok=0; fail=0
for i in "${!GPUS[@]}"; do
    echo "=== lane $i"; grep -E "^(DONE|CHILD_FAILED|RUNNER)" "$ABFFR_LOGS/stage_${JOB}_lane$i.log" | tail -n 40
    set -- $(awk '/^LANE_RESULT/{print $2, $3}' "$ABFFR_LOGS/stage_${JOB}_lane$i.log")
    ok=$((ok + ${1:-0})); fail=$((fail + ${2:-0}))
done
python $P/status.py --lists bench,prod --quiet
if python $P/status.py --lists bench,prod --quiet > /dev/null; then
    if mkdir "$R/.lock_analysis" 2>/dev/null; then
        echo "ANALYSIS $(date -u +%FT%TZ)"
        for c in bench prod sweep; do python $P/analyze.py $c > /dev/null || echo "ANALYZE $c FAILED"; done
        python $P/plot.py > /dev/null && touch "$R/.done_analysis" && echo "ANALYSIS_DONE"
    fi
elif [ -e "$R/STOP" ]; then
    echo "CHAIN stop file seen: not resubmitting"
elif [ "$ok" -eq 0 ] || [ "$fail" -gt 0 ] || [ "$GEN" -ge "${LANE_MAX_GEN:-20}" ]; then
    echo "CHAIN ends: ok $ok, failed twice $fail, gen $GEN (other jobs hold the remaining runs, or a failure needs a look)"
else
    SEL=${ALA_SELECT:-1:ncpus=16:ngpus=1:mem=110gb}
    nxt=$(qsub -N "${PBS_JOBNAME:-a100_ala}" -P personal-e1297740 -l walltime="${ALA_WALL:-02:00:00}" -l select=$SEL \
        -v TASK=$P/tasks/stage.sh,STAGES=$STAGES,ALA_ENV=$ALA_ENV,ALA_SELECT=$SEL,LANE_GEN=$((GEN + 1)),LANE_MAX_GEN=${LANE_MAX_GEN:-20} \
        $P/pbs/gpu_task.pbs 2>&1)
    echo "CHAIN resubmitted gen $((GEN + 1)): $nxt"
fi
echo "LANE_DONE ok $ok failed $fail $(date -u +%FT%TZ)"
