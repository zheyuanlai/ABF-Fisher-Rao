# Environment of every Vanda A40 alanine study process (sourced by the PBS wrapper and by interactive use).
# The alanine engine is torch (float64, CUDA graphs) and needs OpenMM for the force-field parameters, so it has its
# own venv (.venv-ala: Python 3.12, torch 2.14.1+cu126, openmm 8.6.1, numpy 2.5.5); the venv of the gateway / LTA
# study (.venv, CPU torch) is left untouched.
export ABFFR_ROOT=$HOME/ABF-Fisher-Rao
export ABFFR_LOGS=$HOME/abffr_vanda_logs
export PATH=$ABFFR_ROOT/.venv-ala/bin:$PATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
C=$HOME/.cache/abffr_vanda
export XDG_CACHE_HOME=$C/xdg MPLCONFIGDIR=$C/mpl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ABFFR_GIT_COMMIT=$(git -C "$ABFFR_ROOT" rev-parse HEAD 2>/dev/null)
mkdir -p "$ABFFR_LOGS" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
cd "$ABFFR_ROOT"
