#!/bin/bash
# Submit from the login node.
#   submit.sh smoke      the smoke gate (tasks/smoke.sh), one gdev job
#   submit.sh prod       production lanes: 10 gdev (1 GPU, 2 h) + 2 g1 (1 GPU, 5 h) + 2 g2 (2 GPUs, 3 h)
#   submit.sh more N     N more 1-GPU gdev lanes (resume: finished runs are skipped, stale claims released)
# A lane that finds nothing left to claim exits at once, so spare lanes cost almost nothing.
set -eu
cd /scratch/users/nus/e1297740/ABF-Fisher-Rao
T=scripts/nscc_a100_alanine_sel/tasks
W=scripts/nscc_a100_alanine/pbs/gpu_task.pbs
Q="qsub -P personal-e1297740"
case "$1" in
smoke) $Q -N ala_sel_smoke -l walltime=00:40:00 -v TASK=$T/smoke.sh $W ;;
more) for i in $(seq "$2"); do $Q -N ala_sel_m$i -l walltime=02:00:00 -v TASK=$T/prod.sh $W; done ;;
prod)
    for i in 1 2 3 4 5 6 7 8 9 10; do $Q -N ala_sel_d$i -l walltime=02:00:00 -v TASK=$T/prod.sh $W; done
    for i in 1 2; do $Q -N ala_sel_g$i -l walltime=05:00:00 -v TASK=$T/prod.sh $W; done
    for i in 1 2; do
        $Q -N ala_sel_t$i -l walltime=03:00:00 -l select=1:ncpus=32:ngpus=2:mem=220gb -v TASK=$T/prod.sh $W
    done ;;
esac
