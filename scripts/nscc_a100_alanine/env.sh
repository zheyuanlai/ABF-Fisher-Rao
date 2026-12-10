# Environment of every NSCC A100 alanine study process (sourced by the PBS wrapper and for interactive use).
# The alanine engine is torch (float64, CUDA graphs) + OpenMM for the force-field parameters.  ALA_ENV (qsub -v) picks
# the env under /scratch/users/nus/e1297740/envs: deca26 (scripts/deca_fr_2026/setup_env.sh: Python 3.11, torch
# 2.6.0+cu124, openmm 8.3.1) or ala214 (scripts/nscc_a100_alanine/setup_env.sh: the A40 study's Python 3.12, torch
# 2.14.1+cu126, openmm 8.3.1).  The study's env is fixed in campaign.json and checked by the stage task.  As on the A40,
# OMP_NUM_THREADS=1: the host process is pinned to two cores and torch uses one CPU thread.
S=/scratch/users/nus/e1297740
export ABFFR_ROOT=$S/ABF-Fisher-Rao
export ABFFR_LOGS=$S/logs
export ALA_ENV=${ALA_ENV:-deca26}
export PATH=$S/envs/$ALA_ENV/bin:$PATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$ABFFR_ROOT/src
export XDG_CACHE_HOME=$S/cache MPLCONFIGDIR=$S/cache/mpl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$ABFFR_LOGS" "$MPLCONFIGDIR"
cd "$ABFFR_ROOT"
