#!/bin/bash
# Paper campaign Phase 3 on one A100 (scripts/nscc_a100_alanine/pbs/gpu_task.pbs; g1, > 2 h):
#   1. bitwise regression of the alanine engines against the base commit (CPU of the node); stop if it fails;
#   2. the three pilot initial ensembles (C7eq, 20 ps), built once so every pilot rung of a CV starts from the same
#      ensemble: results/paper_campaign/alanine/init/pilot_{phi,psi,2d}.npz;
#   3. the mean-force references (configs/paper_campaign/alanine_{1d,2d}.yaml stages ref_phi, ref_psi, ref_2d) and the
#      2-D sign check (sign_2d_frozen, sign_2d_zero).  ref_phi and ref_psi run as two processes on the GPU at once,
#      as do ref_2d and the sign pair: this also measures the throughput of concurrent processes on one A100.
set -u
cd "$ABFFR_ROOT"
A=results/paper_campaign/alanine
mkdir -p "$A/init"
python -c "import torch, sys; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0)); sys.stdout.flush()"
TAG=$(python -c 'import sys; sys.path.insert(0, "scripts/paper_campaign"); import cells; print(cells.git_commit()[:8])')
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 python -u scripts/paper_campaign/validate.py regress \
    --old results/paper_campaign/validation/base --what alanine \
    --out results/paper_campaign/validation/regress_alanine_${TAG}.json | tail -3
[ "${PIPESTATUS[0]}" = 0 ] || { echo "ALA_REF_DONE regression FAILED: nothing run"; exit 1; }
rc=0
for cv in phi psi; do
  python -u scripts/run_alanine_1d_study.py --config configs/paper_campaign/alanine_pilot_1d.yaml \
      --stage pilot_${cv}_abf --init-cache $A/init/pilot_${cv}.npz --init-only --cuda-graph || rc=$((rc + 1))
done
python -u scripts/run_alanine_study.py --config configs/paper_campaign/alanine_pilot_2d.yaml \
    --stage pilot_2d_abf --init-cache $A/init/pilot_2d.npz --init-only --cuda-graph || rc=$((rc + 1))
run1() { python -u scripts/run_alanine_1d_study.py --config configs/paper_campaign/alanine_1d.yaml --stage "$1" \
           --init-cache $A/init/$1.npz --cuda-graph 2>&1 | sed -u "s/^/[$1] /"; return "${PIPESTATUS[0]}"; }
run2() { python -u scripts/run_alanine_study.py --config configs/paper_campaign/alanine_2d.yaml --stage "$1" \
           --init-cache $A/init/${2:-$1}.npz --cuda-graph 2>&1 | sed -u "s/^/[$1] /"; return "${PIPESTATUS[0]}"; }
run1 ref_phi & p1=$!
run1 ref_psi & p2=$!
wait $p1 || rc=$((rc + 1)); wait $p2 || rc=$((rc + 1))
run2 ref_2d & p1=$!
( run2 sign_2d_frozen sign_2d && run2 sign_2d_zero sign_2d ) & p2=$!   # one cache: a COMMON start
wait $p1 || rc=$((rc + 1)); wait $p2 || rc=$((rc + 1))
echo "ALA_REF_DONE rc=$rc"
exit $rc
