#!/usr/bin/env bash
# Upload environment of the paper campaign's raw results (huggingface_hub with the xet backend), a uv venv on scratch,
# separate from the engines' envs so production jobs never see a package change.  Rebuild after a scratch purge, on
# the login node:
#   bash scripts/paper_campaign/nscc/setup_hfup_env.sh
# The Hugging Face token is NOT part of this env: the user stores it once, in their own terminal, at
# ~/.cache/huggingface/token (mode 600); scripts/paper_campaign/hf_upload.py reads it via HF_TOKEN_PATH.
set -euo pipefail
S=/scratch/users/nus/e1297740
ENV=$S/envs/hfup
export UV_CACHE_DIR=$S/cache/uv UV_PYTHON_INSTALL_DIR=$S/cache/uv-python
rm -rf "$ENV"
$S/bin/uv venv --python-preference only-managed --python 3.12 "$ENV"   # /usr/bin/python3.12 is login-node only
$S/bin/uv pip install --python "$ENV/bin/python" "huggingface_hub[hf_xet]>=0.30"
"$ENV/bin/python" -c "import huggingface_hub; print('huggingface_hub', huggingface_hub.__version__)"
echo SETUP_DONE
