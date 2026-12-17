#!/bin/bash
# Paper campaign: off-site copy of the raw results to a PRIVATE Hugging Face dataset repo (scripts/paper_campaign/
# hf_upload.py): manifest (sizes + sha256) -> upload (resumable; a rerun skips committed files) -> verify.
#   qsub -P personal-e1297740 -l select=1:ncpus=4:mem=16gb -l walltime=04:00:00 \
#        -v TASK=scripts/paper_campaign/nscc/tasks/hf_upload.sh,REPO=<user>/<name>,LABEL=<label>[,XCL='<pat> <pat>'][,TREE=alanine_marginal] \
#        scripts/paper_campaign/nscc/cpu_task.pbs
# Run only when no job writes under results/paper_campaign/<set> (the manifest must describe finished files).
# The token is the user's file ~/.cache/huggingface/token (HF_TOKEN_PATH); caches go to scratch.
set -u
cd "$LB_ROOT"
: "${REPO:?pass REPO}" "${LABEL:?pass LABEL}"
S=/scratch/users/nus/e1297740
export HF_HOME=$S/cache/hf HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_HUB_DISABLE_PROGRESS_BARS=1
PY=$S/envs/hfup/bin/python
[ -x "$PY" ] || { echo "no upload env: bash scripts/paper_campaign/nscc/setup_hfup_env.sh"; exit 2; }
if [ -f "results/paper_campaign/raw_manifest/$LABEL.jsonl" ]; then
  echo "manifest $LABEL exists: reused"
else
  set -f                             # XCL holds fnmatch patterns: no shell globbing
  "$PY" scripts/paper_campaign/hf_upload.py manifest --label "$LABEL" --tree "${TREE:-paper_campaign}" --exclude ${XCL:-} || exit 3
  set +f
fi
"$PY" scripts/paper_campaign/hf_upload.py upload --repo "$REPO" --label "$LABEL" || exit 4
"$PY" scripts/paper_campaign/hf_upload.py verify --repo "$REPO" --label "$LABEL"
