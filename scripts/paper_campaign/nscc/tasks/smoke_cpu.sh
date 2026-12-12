#!/bin/bash
# Paper campaign Phase 2 smoke, CPU benchmarks: configs/paper_campaign/jobs_smoke.json (production size and horizon,
# 2 smoke seeds) in one pool of single-threaded processes, then the smoke check (pairing, scorers, Linear convention,
# throughput) -> results/paper_campaign/smoke/summary.{json,md}.  Resubmitting continues (finished runs skipped).
set -u
cd "$LB_ROOT"
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/paper_campaign/run_cpu.py configs/paper_campaign/jobs_smoke.json --procs "${NPROCS:-128}"
rc=$?
python scripts/paper_campaign/smoke_check.py
echo "SMOKE_CPU_DONE run_rc=$rc check_rc=$?"
