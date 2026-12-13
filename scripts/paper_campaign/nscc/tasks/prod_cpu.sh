#!/bin/bash
# Paper campaign Phase 4, CPU production (PREREGISTRATION §4): configs/paper_campaign/jobs_prod.json, 688 runs
# (gateway, B2, LTA: 32 seeds x 5 methods; LTA R2 block 32 x 4; B2 left-well block 16 x 5), written by
# `make_jobs.py prod` from the frozen calibration.  cells.run skips a run whose record and npz exist, so pass 2 reruns
# exactly the runs that failed in pass 1, once, with the same seed and inputs (§4 failed-run rule).  A run failing
# both passes is listed in results/paper_campaign/prod/failures.json after inspection (collect.py reads it).
#   qsub -P personal-e1297740 -l select=1:ncpus=128:mem=200gb -l walltime=03:00:00 \
#        -v TASK=scripts/paper_campaign/nscc/tasks/prod_cpu.sh scripts/paper_campaign/nscc/cpu_task.pbs
set -u
cd "$LB_ROOT"
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
# gate: the B2 left-well start (cfg_overrides init=left_well) had no smoke run; two smoke-seed runs first
python scripts/paper_campaign/run_cpu.py configs/paper_campaign/jobs_smoke_leftwell.json --procs 2 \
    --ledger results/paper_campaign/smoke/ledger_leftwell.jsonl || { echo "LEFTWELL_SMOKE FAILED: no production run started"; exit 2; }
echo "LEFTWELL_SMOKE PASSED"
for pass in 1 2; do
  echo "=== pass $pass $(date -u +%FT%TZ)"
  if python scripts/paper_campaign/run_cpu.py configs/paper_campaign/jobs_prod.json --procs "${NPROCS:-128}"; then
    echo "PROD_CPU_DONE pass=$pass failed=0"
    exit 0
  fi
done
echo "PROD_CPU_DONE pass=2 with failures (see the ledger and the log)"
exit 1
