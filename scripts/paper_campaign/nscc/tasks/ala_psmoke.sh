#!/bin/bash
# Smoke of the production alanine path before the freeze (make_alanine.py prod-smoke): build the two batch-0 init
# files with ala_inits.sh, then run the 6 phi and 6 2-D psmoke stages through ala_queue.sh (2 ps each).
#   qsub -P personal-e1297740 -N pc_ala_psmoke -l walltime=01:00:00 \
#        -v TASK=scripts/paper_campaign/nscc/tasks/ala_psmoke.sh scripts/nscc_a100_alanine/pbs/gpu_task.pbs
# Afterwards, on the login node: audit.py alanine on both psmoke stage files, collect.alanine_prod_runs(cv, "psmoke").
set -u
cd "$ABFFR_ROOT"
T=scripts/paper_campaign/nscc/tasks
CONFIG=alanine_psmoke_1d MATCH=psmoke_ bash $T/ala_inits.sh || exit 1
CONFIG=alanine_psmoke_2d MATCH=psmoke_ bash $T/ala_inits.sh || exit 1
CONFIG=alanine_psmoke_1d MATCH=psmoke_ P=2 STAGE_MIN=6 bash $T/ala_queue.sh
CONFIG=alanine_psmoke_2d MATCH=psmoke_ P=2 STAGE_MIN=6 bash $T/ala_queue.sh
echo "ALA_PSMOKE_DONE"
