#!/bin/bash
# Paper campaign Phase 2 smoke, alanine on one A100 (scripts/nscc_a100_alanine/pbs/gpu_task.pbs):
#   WHICH=1d  stages smoke_phi, smoke_psi of configs/paper_campaign/alanine_1d.yaml (16 seeds x 2048, one init cache)
#   WHICH=2d  stage smoke_2d of configs/paper_campaign/alanine_2d.yaml (8 seeds x 2048)
#   WHICH=both  1d then 2d (one g1 job when gdev is full); finished runs are skipped by the runners
# Five methods per stage, 10 ps, CUDA-graph replay; records ms/step and peak GPU memory per run.
set -u
cd "$ABFFR_ROOT"
I=results/paper_campaign/alanine/init
mkdir -p "$I"
python -c "import torch, sys; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0)); sys.stdout.flush()"
rc=0
case "${WHICH:?pass WHICH=1d, 2d or both}" in
  1d|both)
    for st in smoke_phi smoke_psi; do
      python -u scripts/run_alanine_1d_study.py --config configs/paper_campaign/alanine_1d.yaml --stage $st \
          --init-cache $I/smoke_1d.npz --cuda-graph || rc=$((rc + 1))
    done
    if [ "$WHICH" = both ]; then
      python -u scripts/run_alanine_study.py --config configs/paper_campaign/alanine_2d.yaml --stage smoke_2d \
          --init-cache $I/smoke_2d.npz --cuda-graph || rc=$((rc + 1))
    fi ;;
  2d)
    python -u scripts/run_alanine_study.py --config configs/paper_campaign/alanine_2d.yaml --stage smoke_2d \
        --init-cache $I/smoke_2d.npz --cuda-graph || rc=$((rc + 1)) ;;
esac
echo "SMOKE_GPU_DONE which=$WHICH rc=$rc"
exit $rc
