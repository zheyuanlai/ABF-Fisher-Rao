#!/bin/bash
# Development, before the freeze: build the env ALA_ENV (= ala214) inside a compute job (uv stalls unpacking the torch
# wheel on the throttled login node), then run tasks/probe.sh in it.  One bounded attempt (the env build <= 30 min).
#   qsub -P personal-e1297740 -l walltime=01:00:00 -v TASK=scripts/nscc_a100_alanine/tasks/build_probe.sh,ALA_ENV=ala214 \
#        scripts/nscc_a100_alanine/pbs/gpu_task.pbs
set -u
echo "BUILD $(date -u +%FT%TZ)"
timeout 1800 bash scripts/nscc_a100_alanine/setup_env.sh 2>&1 | grep -vE "^DEBUG|^ (Downloaded|Downloading)" | tail -n 8
[ -x /scratch/users/nus/e1297740/envs/$ALA_ENV/bin/python ] || { echo "BUILD FAILED"; exit 2; }
echo "BUILT $(date -u +%FT%TZ)"
bash scripts/nscc_a100_alanine/tasks/probe.sh
