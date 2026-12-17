#!/bin/bash
# Reporting change of 2026-12-17 (PREREGISTRATION §8 item 4): the RC-marginal error of convergence panel (c) and of
# Figure 2 column 3 is the binned Gaussian KDE at the benchmark's calibration anchor sigma0 (marginal.py).  ONE CPU job
# over the unchanged raw records: the marginal.py self-test, a small export into a scratch directory (smoke), then
# analyze.py (results/paper_campaign/summaries/) and convergence.py export (per_seed*, meta/_export).  The wallclock
# stage (e_F only) is not re-run.  Afterwards, on the login node: plot.py, convergence.py build, validate_convergence.py.
#   qsub -P personal-e1297740 -N pc_kde -l select=1:ncpus=16:mem=64gb -l walltime=01:00:00 \
#        -v TASK=<KDE_ROOT>/scripts/paper_campaign/nscc/tasks/kde_reexport.sh,KDE_ROOT=<tree>,KDE_COMMIT=<sha> \
#        scripts/paper_campaign/nscc/cpu_task.pbs
# Never edit this file while a job runs it (bash reads it incrementally).
set -eu
: "${KDE_ROOT:?pass KDE_ROOT via qsub -v}"
cd "$KDE_ROOT"
export PYTHONPATH=$KDE_ROOT/src
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
DATA=${PC_DATA_ROOT:-/scratch/users/nus/e1297740/ABF-Fisher-Rao}
SMOKE=${KDE_SMOKE_OUT:-/scratch/users/nus/e1297740/scratch_tmp/kde_smoke}
echo "kde_reexport: tree $KDE_ROOT commit ${KDE_COMMIT:-?} data $DATA smoke $SMOKE"
python scripts/paper_campaign/marginal.py --selftest
rm -rf "$SMOKE"
CONV_OUT=$SMOKE python scripts/paper_campaign/convergence.py export --data "$DATA" --procs "${NPROCS:-16}" --mini \
    --only gateway,alanine_2d --ala-per-cv 1
python scripts/paper_campaign/analyze.py --data "$DATA" --procs "${NPROCS:-16}" --commit "${KDE_COMMIT:-}"
python scripts/paper_campaign/convergence.py export --data "$DATA" --procs "${NPROCS:-16}" --commit "${KDE_COMMIT:-}"
echo KDE_REEXPORT_DONE
