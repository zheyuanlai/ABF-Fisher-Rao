#!/bin/bash
# Paper campaign Phase 6 (Experiment I figures and tables): ONE CPU job reduces the production records (688 CPU runs,
# 48 alanine batch files) and the calibration tables to results/paper_campaign/summaries/ with analyze.py.
# The raw npz are read, never written, from the main tree (PC_DATA_ROOT); the code and the outputs live in FIGS_ROOT
# (a worktree may hold the branch: cpu_task.pbs cds to the main tree, so this task cds back to FIGS_ROOT).
#   qsub -P personal-e1297740 -N pc_figs -l select=1:ncpus=16:mem=64gb -l walltime=01:00:00 \
#        -v TASK=<FIGS_ROOT>/scripts/paper_campaign/nscc/tasks/figs_reduce.sh,FIGS_ROOT=<tree>,FIGS_COMMIT=<sha> \
#        scripts/paper_campaign/nscc/cpu_task.pbs
# Never edit this file while a job runs it (bash reads it incrementally).
set -u
: "${FIGS_ROOT:?pass FIGS_ROOT via qsub -v}"
cd "$FIGS_ROOT" || exit 2
export PYTHONPATH=$FIGS_ROOT/src
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "figs_reduce: tree $FIGS_ROOT commit ${FIGS_COMMIT:-?} data ${PC_DATA_ROOT:-/scratch/users/nus/e1297740/ABF-Fisher-Rao}"
python scripts/paper_campaign/analyze.py --data "${PC_DATA_ROOT:-/scratch/users/nus/e1297740/ABF-Fisher-Rao}" \
    --procs "${NPROCS:-16}" --commit "${FIGS_COMMIT:-}"
