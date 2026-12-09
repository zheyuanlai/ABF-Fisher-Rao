#!/bin/bash
# One lane of the frozen study inside one PBS job (one A100).  Any number of lanes (gdev jobs <= 2 h, one g1 job) share
# every job list through atomic claims (runner.py --claims), so no run is done twice; a lane claims only runs it can
# finish before its walltime and releases the claims of lanes that were killed.  STAGES (qsub -v), in order:
#   bench      throughput windows, 3 repeats
#   prod       every rung and method, 8 seeds (each list starts with the initial-ensemble jobs it needs)
# When every bench and prod record is complete, the first lane to get the lock writes the tables and figures.
#   qsub -P personal-e1297740 -l walltime=02:00:00 -v TASK=scripts/nscc_a100_alanine/tasks/stage.sh,STAGES='bench prod' \
#        scripts/nscc_a100_alanine/pbs/gpu_task.pbs
set -u
P=scripts/nscc_a100_alanine
R=results/nscc_a100_alanine
STAGES=${STAGES:-bench prod}
python $P/freeze.py check || { echo "FREEZE CHECK FAILED"; exit 3; }
python -c "import torch; print('torch', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
for st in $STAGES; do
    echo "STAGE $st $(date -u +%FT%TZ)"
    python $P/plan.py "$st"
    for pass in 1 2; do
        python $P/runner.py --jobs $R/jobs/$st.jsonl --claims $R/claims/$st --stop-file $R/STOP
    done
done
python $P/status.py --lists bench,prod --quiet
if python $P/status.py --lists bench,prod --quiet > /dev/null && mkdir "$R/.lock_analysis" 2>/dev/null; then
    echo "ANALYSIS $(date -u +%FT%TZ)"
    for c in bench prod sweep; do python $P/analyze.py $c > /dev/null || echo "ANALYZE $c FAILED"; done
    python $P/plot.py && touch "$R/.done_analysis"
fi
echo "LANE_DONE $(date -u +%FT%TZ)"
