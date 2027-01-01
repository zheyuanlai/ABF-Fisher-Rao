#!/usr/bin/env bash
# Regenerate the alanine umbrella/MBAR reference (same protocol as the accepted one; ~3 GPU-h),
# then gates 1-5,8 (analyze) and gate 6 (bootstrap).  Gate 7 (OPES cross-check) is not re-run:
# the physics hash is asserted identical, so the accepted cross-check still applies.
# Submit: scripts/nscc/submit.sh ala_ref 08:00:00 'bash scripts/nscc/ala_ref.sh'
set -euo pipefail
python -u scripts/run_alanine_reference.py --out results/alanine/reference
CUDA_VISIBLE_DEVICES="" python scripts/analyze_alanine_reference.py --ref results/alanine/reference/reference.npz --out results/alanine/reference
python -u scripts/bootstrap_alanine_reference.py --ref results/alanine/reference/reference.npz --out results/alanine/reference
echo ALA_REF_DONE
