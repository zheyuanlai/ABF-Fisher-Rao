#!/bin/bash
# GPU smoke of the alanine wall-clock layer (option (b)), through the real runner on one A100:
#   pilot (2 arms x N {16, 2048}, seed smoke[0]) -> decide -> confirmation (seed smoke[1]) -> w-star -> summary ->
#   smoke-report (wallclock_alanine.json "smoke": W_cap 3 s, save every 50 steps, so the N 16 runs are stopped by the
#   cap and the N 2048 runs complete their 500 steps).
#   qsub -P personal-e1297740 -N pc_wc_ala_smoke -l walltime=00:30:00 \
#        -v TASK=<tree>/scripts/paper_campaign/nscc/tasks/wc_alanine_smoke.sh,WC_ROOT=<tree>,ABFFR_GIT_COMMIT=<sha> \
#        <tree>/scripts/nscc_a100_alanine/pbs/gpu_task.pbs
# WC_ROOT runs the smoke from another checkout (a worktree): the PBS wrapper's env.sh points ABFFR_ROOT and
# PYTHONPATH at the main tree, so they are re-pointed here; ABFFR_GIT_COMMIT names the commit (a worktree's .git is a
# file, which ala_common.git_commit cannot read).  Output: results/paper_campaign/wallclock/alanine_smoke/<PBS job>.
set -u
R=${WC_ROOT:-$ABFFR_ROOT}
export ABFFR_ROOT=$R PYTHONPATH=$R/src
cd "$R" || exit 1
export ALA_COMMON=wc_alanine
JOB=${PBS_JOBID%%.*}
export WC_ALA_OUT_ROOT=$R/results/paper_campaign/wallclock/alanine_smoke/${JOB:-local}
OUT=$WC_ALA_OUT_ROOT
W=scripts/paper_campaign/wc_alanine.py
echo "smoke root $R commit ${ABFFR_GIT_COMMIT:-?} out $OUT python $(command -v python)"
run() { python -u scripts/nscc_a100_alanine/runner.py --jobs "$OUT/jobs/$1.jsonl" --claims "$OUT/claims/$2"; }
python $W plan pilot --smoke || exit 1
run smoke_pilot pilot
python $W check-list "$OUT/jobs/smoke_pilot.jsonl" || exit 1
python $W decide --smoke || exit 1
python $W plan confirm --smoke || exit 1
run smoke_confirm confirm
python $W check-list "$OUT/jobs/smoke_confirm.jsonl" || exit 1
python $W w-star --smoke
python $W summarize-confirm --smoke
python $W smoke-report
rc=$?
echo "WC_ALANINE_SMOKE_DONE rc=$rc"
exit $rc
