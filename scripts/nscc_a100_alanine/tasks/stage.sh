#!/bin/bash
# One lane of the frozen study inside one PBS job (one A100).  Any number of lanes (gdev jobs <= 2 h, one g1 job) share
# every job list through atomic claims (runner.py --claims), so no run is done twice; a lane claims only runs it can
# finish before its walltime and releases the claims of lanes that were killed.  STAGES (qsub -v, ':'-separated):
#   bench      throughput windows, 3 repeats
#   prod       every rung and method, 8 seeds (each list starts with the initial-ensemble jobs it needs)
# Chain: at its end a lane resubmits itself (same walltime, LANE_GEN + 1) iff the lists are not complete, it finished
# at least one run, no run of it failed twice, results/nscc_a100_alanine/STOP is absent and LANE_GEN < LANE_MAX_GEN.
# When every bench and prod record is complete, the first lane to get the lock writes the tables and figures.
#   qsub -N a100_ala_L1 -P personal-e1297740 -l walltime=02:00:00 \
#        -v TASK=scripts/nscc_a100_alanine/tasks/stage.sh,STAGES=bench:prod,ALA_ENV=<frozen env> \
#        scripts/nscc_a100_alanine/pbs/gpu_task.pbs
# The child refuses to run if ALA_ENV / torch differ from campaign.json 'software'.
set -u
P=scripts/nscc_a100_alanine
R=results/nscc_a100_alanine
STAGES=${STAGES:-bench:prod}
GEN=${LANE_GEN:-0}
python $P/freeze.py check || { echo "FREEZE CHECK FAILED"; exit 3; }
python -c "import torch; print('torch', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
echo "LANE gen $GEN stages $STAGES"
ok=0; fail=0
for st in ${STAGES//:/ }; do
    echo "STAGE $st $(date -u +%FT%TZ)"
    python $P/plan.py "$st"
    for pass in 1 2; do
        out=$(python $P/runner.py --jobs $R/jobs/$st.jsonl --claims $R/claims/$st --stop-file $R/STOP | tee /dev/stderr)
        set -- $(echo "$out" | awk '/^RUNNER_DONE/{print $2, $3}')
        ok=$((ok + ${1:-0}))
        [ "$pass" = 2 ] && fail=$((fail + ${2:-0}))
    done
done 2>&1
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
    echo "CHAIN ends: ok $ok, failed twice $fail, gen $GEN (other lanes hold the remaining runs, or a failure needs a look)"
else
    nxt=$(qsub -N "${PBS_JOBNAME:-a100_ala}" -P personal-e1297740 -l walltime="${ALA_WALL:-02:00:00}" \
        -v TASK=$P/tasks/stage.sh,STAGES=$STAGES,ALA_ENV=$ALA_ENV,LANE_GEN=$((GEN + 1)),LANE_MAX_GEN=${LANE_MAX_GEN:-20} \
        $P/pbs/gpu_task.pbs 2>&1)
    echo "CHAIN resubmitted gen $((GEN + 1)): $nxt"
fi
echo "LANE_DONE ok $ok failed $fail $(date -u +%FT%TZ)"
