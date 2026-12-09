#!/usr/bin/env bash
# Optional env of the NSCC A100 alanine study that matches the software of the Vanda A40 alanine study
# (scripts/vanda_a40_alanine/env.sh: .venv-ala, Python 3.12, torch 2.14.1+cu126, openmm 8.6.1, numpy 2.5.5), so that
# an A100 vs A40 comparison is not confounded by the torch build.  uv on scratch (conda on GPFS stalls).
# OpenMM 8.3.1, not 8.6.1: the 8.6.1 wheels need glibc 2.34 (RHEL 8 here has 2.28).  OpenMM only parametrises the
# force field; every run checks the parameter hash against the reference (deca26 runs 8.3.1 with the same hash).
#   Build it INSIDE a compute job (tasks/build_probe.sh does): on the login node uv stalled > 30 min unpacking the
#   torch wheel (per-user throttling); in a g1 job it took 2 min.  Rebuild after a scratch purge the same way.
set -euo pipefail
S=/scratch/users/nus/e1297740
ENV=$S/envs/ala214
export UV_CACHE_DIR=$S/cache/uv UV_PYTHON_INSTALL_DIR=$S/cache/uv-python
rm -rf "$ENV"
$S/bin/uv venv --python-preference only-managed --python 3.12 "$ENV"
# The torch wheel is fetched with curl (resumable, ~35 MB/s): uv's own download of it from download.pytorch.org
# stalled for > 30 min on the login node (2026-12-09).
W=$S/cache/wheels
TW=torch-2.14.1+cu126-cp312-cp312-manylinux_2_28_x86_64.whl
mkdir -p "$W"
curl -sS -C - -o "$W/$TW" "https://download.pytorch.org/whl/cu126/${TW/+/%2B}"
# Everything else from PyPI only (the torch wheel's nvidia-*-cu12 pins are on PyPI; uv's downloads from the PyTorch
# index stalled).
$S/bin/uv pip install --python "$ENV/bin/python" \
    "$W/$TW" "numpy==2.5.5" "openmm==8.3.1" scipy pyyaml matplotlib pytest setuptools
"$ENV/bin/python" -c "import torch, openmm, numpy, scipy, yaml, matplotlib; print('torch', torch.__version__, torch.version.cuda, 'openmm', openmm.__version__, 'numpy', numpy.__version__)"
echo SETUP_DONE
