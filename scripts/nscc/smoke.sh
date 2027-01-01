#!/usr/bin/env bash
# aidev smoke: CPU tests + tiny GPU R15 run.  Submit: scripts/nscc/submit.sh smoke 00:40:00 'bash scripts/nscc/smoke.sh'
set -euo pipefail
python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_alanine_sampler.py tests/test_alkanes_cv_samplers.py tests/test_r15_guard_optin.py -q -x
python scripts/run_alkanes_cv_extension.py --config configs/alkanes_cv_extension/smoke.yaml --stage smoke --require-single-gpu --only-method abf,fr_uniform
echo SMOKE_OK
