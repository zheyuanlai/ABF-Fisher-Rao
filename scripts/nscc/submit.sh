#!/usr/bin/env bash
# Usage: NSCC_PROJECT=<id> scripts/nscc/submit.sh <name> <walltime HH:MM:SS> '<command>' [ngpus]
# Logs land in logs/<name>.<jobid>.log. ngpus>1 uses the same script; the command must split
# CUDA_VISIBLE_DEVICES itself (see alanine_frstart.sh).
set -euo pipefail
name="$1"; wall="$2"; cmd="$3"; ngpus="${4:-1}"
: "${NSCC_PROJECT:?set NSCC_PROJECT (run: myprojects)}"
mkdir -p logs
qsub -N "$name" -P "$NSCC_PROJECT" -l walltime="$wall" -l select=1:ngpus="$ngpus" \
     -o "logs/${name}.log" -v CMD="$cmd" scripts/nscc/job.pbs
