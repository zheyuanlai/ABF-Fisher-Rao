#!/usr/bin/env bash
# Run the four alanine FR-start stages in parallel, one per GPU, inside one PBS job.
# Submit: NSCC_PROJECT=<id> scripts/nscc/submit.sh ala_frstart 12:00:00 'bash scripts/nscc/alanine_frstart.sh' 4
# Each stage gets exactly one device (the runner asserts device_count == 1).
set -euo pipefail
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:?PBS must set CUDA_VISIBLE_DEVICES}"
STAGES=(fr5 fr10 fr20 fr2)
mkdir -p logs
for i in "${!STAGES[@]}"; do
  g="${GPUS[$((i % ${#GPUS[@]}))]}"
  CUDA_VISIBLE_DEVICES="$g" python -u scripts/run_alanine_study.py \
      --config configs/uniform_campaign/alanine_frstart.yaml --stage "${STAGES[$i]}" \
      > "logs/alanine_${STAGES[$i]}.log" 2>&1 &
done
wait
for s in "${STAGES[@]}"; do
  python scripts/analyze_alanine.py --root results/uniform_campaign/alanine_frstart --stage "$s" \
      --fr-arm fr_uniform --window 5 50 --kind pilot || true
done
