#!/bin/bash
# Paper campaign convergence package (results/paper_campaign/convergence/): ONE CPU job reads the Experiment I
# production records (688 CPU runs, 48 alanine batch files) and the Experiment II confirmation records, and writes the
# per-seed curves + export metadata with scripts/paper_campaign/convergence.py {export,wallclock}.  Quartile CSVs,
# figures, docs and validation are built afterwards on the login node from these CSVs (convergence.py build,
# validate_convergence.py).  Raw npz are read, never written, from the main tree (PC_DATA_ROOT); code and outputs live
# in CONV_ROOT (cpu_task.pbs cds to the main tree, so this task cds back).
#   qsub -P personal-e1297740 -N pc_conv -l select=1:ncpus=16:mem=64gb -l walltime=01:00:00 \
#        -v TASK=<CONV_ROOT>/scripts/paper_campaign/nscc/tasks/conv_export.sh,CONV_ROOT=<tree>,CONV_COMMIT=<sha> \
#        scripts/paper_campaign/nscc/cpu_task.pbs
# Never edit this file while a job runs it (bash reads it incrementally).
set -u
: "${CONV_ROOT:?pass CONV_ROOT via qsub -v}"
cd "$CONV_ROOT" || exit 2
export PYTHONPATH=$CONV_ROOT/src
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
DATA=${PC_DATA_ROOT:-/scratch/users/nus/e1297740/ABF-Fisher-Rao}
echo "conv_export: tree $CONV_ROOT commit ${CONV_COMMIT:-?} data $DATA"
python scripts/paper_campaign/convergence.py export --data "$DATA" --procs "${NPROCS:-16}" --commit "${CONV_COMMIT:-}" || exit $?
python scripts/paper_campaign/convergence.py wallclock --data "$DATA" --commit "${CONV_COMMIT:-}"
