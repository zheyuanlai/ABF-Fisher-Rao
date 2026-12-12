#!/bin/bash
# Paper campaign Phase 3, CPU calibration (gateway, B2, LTA): the first pass configs/paper_campaign/jobs_pilot.json, then
# the frozen rule (scripts/paper_campaign/calibrate.py decide --write-ext) and the extension / refinement rungs it asks
# for, repeated until it asks for none (at most MAX_ROUNDS).  Finished runs are skipped, so a resubmission continues.
set -u
cd "$LB_ROOT"
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
C=configs/paper_campaign
for round in $(seq 1 "${MAX_ROUNDS:-6}"); do
  files="$C/jobs_pilot.json $(ls $C/jobs_pilot_ext*.json 2>/dev/null | tr '\n' ' ')"
  echo "=== round $round: $files"
  python scripts/paper_campaign/run_cpu.py $files --procs "${NPROCS:-128}" || echo "run_cpu reported failures"
  n0=$(ls $C/jobs_pilot_ext*.json 2>/dev/null | wc -l)
  python scripts/paper_campaign/calibrate.py decide --write-ext
  n1=$(ls $C/jobs_pilot_ext*.json 2>/dev/null | wc -l)
  [ "$n1" -eq "$n0" ] && { echo "no rung pending"; break; }
done
echo "PILOT_CPU_DONE rounds=$round"
