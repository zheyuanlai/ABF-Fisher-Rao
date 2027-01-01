#!/usr/bin/env bash
# R15 mid-beta FR-start experiment (6 runs, 16 seeds each) + analysis.
# Submit: scripts/nscc/submit.sh r15_frstart 10:00:00 'bash scripts/nscc/r15_frstart.sh'
set -euo pipefail
python -u scripts/run_alkanes_cv_extension.py --config configs/uniform_campaign/r15_midbeta_frstart.yaml --stage production --require-single-gpu --verbose
python scripts/analyze_alkanes_cv_extension.py --config configs/uniform_campaign/r15_midbeta_frstart.yaml
echo R15_DONE
