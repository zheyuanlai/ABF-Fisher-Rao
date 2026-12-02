# Environment of every Vanda A40 study process (sourced by the PBS wrappers and by interactive use).
# NUS HPC "Vanda": GPU nodes gn-a40-* (2 x NVIDIA A40 + 72 cores), CPU nodes cn-* (72 cores).
# The repo, venv and results live in home (40 GB quota, not purged); scratch is purged after 60 days.
export ABFFR_ROOT=$HOME/ABF-Fisher-Rao
export ABFFR_LOGS=$HOME/abffr_vanda_logs
CUDA_HOME=/cm/shared/apps/nvhpc/26.1/Linux_x86_64/26.1/cuda/12.9     # nvcc 12.9 (NSCC used 12.8.1); driver 575 = CUDA 12.9
export NVCC=$CUDA_HOME/bin/nvcc GPU_ARCH=sm_86                           # A40 = compute capability 8.6
export PATH=$CUDA_HOME/bin:$ABFFR_ROOT/.venv/bin:$PATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
# builds and caches outside the repo; the gcc -march=native gateway kernel and numba caches are per CPU model
# (the login node, the GPU nodes and the CPU nodes are different CPUs)
CPU_TAG=$(lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1 | tr -c 'A-Za-z0-9\n' '_' | tr -s '_')
C=$HOME/.cache/abffr_vanda
export XDG_CACHE_HOME=$C/xdg UV_CACHE_DIR=/scratch/$USER/cache/uv
export NUMBA_CACHE_DIR=$C/numba/$CPU_TAG
export GW_PARALLEL_BUILD_DIR=$C/gw_build/$CPU_TAG
export GPU_BUILD_DIR=$C/gpu_build
export MPLCONFIGDIR=$C/mpl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ABFFR_GIT_COMMIT=$(git -C "$ABFFR_ROOT" rev-parse HEAD 2>/dev/null)
mkdir -p "$ABFFR_LOGS" "$NUMBA_CACHE_DIR" "$GW_PARALLEL_BUILD_DIR" "$GPU_BUILD_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
cd "$ABFFR_ROOT"
