#!/bin/bash
# Paper campaign Experiment II, alanine phi on one A100: write a wc_alanine job list and run it through the historical
# study's runner (scripts/nscc_a100_alanine/runner.py with ALA_COMMON=wc_alanine: one seed per fresh process, child
# pinned to two cores, atomic claims, no run started that cannot finish before the walltime).
#   qsub -P personal-e1297740 -N pc_wc_ala -l walltime=02:00:00 -v TASK=scripts/paper_campaign/nscc/tasks/wc_alanine.sh,WHAT=fixed \
#        scripts/nscc_a100_alanine/pbs/gpu_task.pbs
# WHAT = fixed | bench | smoke.  WC_ALA_OUT_ROOT and WC_ALA_FROZEN pass through (smokes only; production uses the
# defaults: results/paper_campaign/wallclock/alanine and calibration/frozen.json).
set -u
cd "$ABFFR_ROOT"
: "${WHAT:?pass WHAT}"
export ALA_COMMON=wc_alanine
if [ -n "${WC_ALA_OUT_ROOT:-}" ]; then export WC_ALA_OUT_ROOT=$(realpath -m "$WC_ALA_OUT_ROOT"); fi
OUT=${WC_ALA_OUT_ROOT:-$ABFFR_ROOT/results/paper_campaign/wallclock/alanine}
python scripts/paper_campaign/wc_alanine.py "$WHAT" || exit 1
python -u scripts/nscc_a100_alanine/runner.py --jobs "$OUT/jobs/$WHAT.jsonl" --claims "$OUT/claims/$WHAT"
rc=$?
echo "WC_ALANINE_DONE what=$WHAT rc=$rc"
exit $rc
