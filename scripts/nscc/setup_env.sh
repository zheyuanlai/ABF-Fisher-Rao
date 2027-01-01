#!/usr/bin/env bash
# One-time NSCC environment, on /scratch (home is over its 50 GB quota).
# Run ON the login node: bash scripts/nscc/setup_env.sh
set -euo pipefail
S=/scratch/users/nus/e1297740
export CONDA_PKGS_DIRS=$S/conda_pkgs
module load miniforge3
conda create -y -p $S/envs/abffr python=3.11
conda activate $S/envs/abffr
conda install -y -c conda-forge openmm pyyaml numpy pandas scipy matplotlib pytest
pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118   # ponytail: cu118 = widest driver compatibility
python -c "import torch, openmm; print(torch.__version__, torch.cuda.is_available(), openmm.__version__)"
echo SETUP_DONE
