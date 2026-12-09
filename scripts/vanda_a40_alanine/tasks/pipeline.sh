#!/bin/bash
# The whole frozen study inside one PBS job (one A40); two such jobs share every job list through atomic claims
# (runner.py --claims), so no run is done twice:
#   benchmark -> production -> [barrier] -> analysis, tables, figures (once)
#   qsub -l walltime=48:00:00 -v TASK=scripts/vanda_a40_alanine/tasks/pipeline.sh scripts/vanda_a40_alanine/pbs/gpu_task.pbs  (x 2)
set -u
R=results/vanda_a40_alanine
J=$R/jobs
CL=$R/claims
P=scripts/vanda_a40_alanine
python $P/freeze.py check || { echo "FREEZE CHECK FAILED"; exit 3; }
python -c "import torch; print('torch', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
run() { for pass in 1 2; do python $P/runner.py --jobs "$1" --claims "$CL/$2" --stop-file $R/STOP; done; }

echo "STAGE benchmark $(date -u +%FT%TZ)"
python $P/plan.py bench
run $J/bench.jsonl bench

echo "STAGE production $(date -u +%FT%TZ)"
python $P/plan.py prod
run $J/prod.jsonl prod
python $P/wait_stage.py --lists $J/bench.jsonl,$J/prod.jsonl --claims $CL/prod --timeout-h 40 || exit 4

echo "STAGE analysis $(date -u +%FT%TZ)"
if mkdir "$R/.lock_analysis" 2>/dev/null; then
    for c in bench prod sweep; do python $P/analyze.py $c > /dev/null; done
    python $P/plot.py && touch "$R/.done_analysis"
fi
echo "PIPELINE_DONE $(date -u +%FT%TZ)"
