#!/usr/bin/env bash
# Smoke + shared init cache for docs/ALANINE_PHI_MARGINAL.md (gdev, ~30 min):
#   CPU tests of the alanine engines; every new code path once on the GPU with CUDA graphs (2 seeds x 256 walkers);
#   the block-A C7eq init cache (16 x 2048, 20 ps unbiased) shared by every O_A* and L_* stage; a full-size speed probe.
# qsub -N ala_smoke -P personal-e1297740 -l walltime=01:00:00 -v TASK=scripts/alanine_marginal/tasks/smoke.sh \
#      scripts/deca_fr_2026/pbs/gpu_task.pbs
set -euo pipefail
CFG=configs/alanine_marginal/alanine_marginal.yaml
INIT=results/alanine_marginal/init
RUN="python -u scripts/run_alanine_1d_study.py --config $CFG"
python -c "import os, torch; print('CUDA_VISIBLE_DEVICES', os.environ.get('CUDA_VISIBLE_DEVICES'), 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0), 'torch', torch.__version__)"
test -f results/alanine/reference/reference.npz || python scripts/alanine_marginal/rebuild_reference.py
CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_alanine_marginal.py tests/test_alanine_1d.py tests/test_alanine_smc_wfr.py tests/test_alanine_graphed.py -q -x
SC=$INIT/smoke_c7eq_seeds100-101_N256.npz
for st in SMK_adaptive SMK_forget SMK_oracle SMK_tilt; do
  $RUN --stage $st --init-cache $SC --cuda-graph
done
TILT_RUN=$(python -c "import json; print(json.load(open('results/alanine_marginal/SMK_tilt/run_manifest.json'))[0]['path'])")
python scripts/alanine_marginal/make_init_from_run.py --run "$TILT_RUN" --config $CFG --stage SMK_tiltB \
  --out $INIT/smoke_tilt08_seeds100-101_N256.npz
$RUN --stage SMK_tiltB --init-cache $INIT/smoke_tilt08_seeds100-101_N256.npz --cuda-graph
$RUN --stage L_abf --init-cache $INIT/init_c7eq_seeds100-115_N2048.npz --init-only
$RUN --stage SMK_speed --init-cache $INIT/init_c7eq_seeds100-115_N2048.npz --cuda-graph
echo SMOKE_OK
