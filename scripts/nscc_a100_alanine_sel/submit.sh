#!/bin/bash
# Submit from the login node: the smoke gate, then production lanes that start only if it exits 0.
#   bash scripts/nscc_a100_alanine_sel/submit.sh            smoke + 10 gdev (1 GPU) + 2 g1 (1 GPU) + 2 g2 (2 GPUs)
#   bash scripts/nscc_a100_alanine_sel/submit.sh more N     N more 1-GPU gdev lanes, no dependency (resume)
set -eu
cd /scratch/users/nus/e1297740/ABF-Fisher-Rao
T=scripts/nscc_a100_alanine_sel/tasks
W=scripts/nscc_a100_alanine/pbs/gpu_task.pbs
Q="qsub -P personal-e1297740"
if [ "${1:-}" = more ]; then
    for i in $(seq "$2"); do $Q -N ala_sel_m$i -l walltime=02:00:00 -v TASK=$T/prod.sh $W; done
    exit
fi
S=$($Q -N ala_sel_smoke -l walltime=00:40:00 -v TASK=$T/smoke.sh $W)
echo "smoke $S"
DEP="-W depend=afterok:$S"
for i in 1 2 3 4 5 6 7 8 9 10; do $Q -N ala_sel_d$i $DEP -l walltime=02:00:00 -v TASK=$T/prod.sh $W; done
for i in 1 2; do $Q -N ala_sel_g$i $DEP -l walltime=03:00:00 -v TASK=$T/prod.sh $W; done
for i in 1 2; do
    $Q -N ala_sel_t$i $DEP -l walltime=03:00:00 -l select=1:ncpus=32:ngpus=2:mem=220gb -v TASK=$T/prod.sh $W
done
