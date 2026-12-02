#!/bin/bash
# The whole frozen pipeline inside one PBS job (one A40 + the 36 Xeon 8452Y cores of its socket); two such jobs
# share every stage through atomic job claims (runner.py --claims), so a stage needs no new queue wait:
#   benchmark + reproduction -> [barrier] routing freeze -> production -> [barrier] selection freeze ->
#   confirmation -> [barrier] analysis, tables, figures
# Within one job GPU runs and CPU runs never overlap (the GPU phase of a stage, then its CPU phase).  The frozen
# decisions (routing, selection) are taken once, by the first job to reach them, by the preregistered rules
# (route.py freeze, analyze.py select); the other job waits for the result.
#   qsub -l walltime=36:00:00 -v TASK=scripts/vanda_a40/tasks/pipeline.sh scripts/vanda_a40/pbs/gpu_task.pbs  (x 2)
set -u
R=results/vanda_a40
J=$R/jobs
CL=$R/claims
P=scripts/vanda_a40
python $P/freeze.py check --stage design || { echo "FREEZE CHECK FAILED"; exit 3; }
bash $P/tasks/build_gpu.sh

run_gpu() { for pass in 1 2; do python $P/runner.py --jobs "$1" --mode gpu --claims "$CL/$2"; done; }
run_cpu() { for pass in 1 2; do python $P/runner.py --jobs "$1" --mode cpu --max-ccds 4 --claims "$CL/$2"; done; }
once() {    # once NAME CMD...: the first job to arrive runs CMD; every job then waits for its outcome
    local name=$1
    shift
    if mkdir "$R/.lock_$name" 2>/dev/null; then
        echo "ONCE $name: this job runs it"
        if "$@"; then touch "$R/.done_$name"; else touch "$R/.failed_$name"; fi
    fi
    until [ -e "$R/.done_$name" ] || [ -e "$R/.failed_$name" ]; do sleep 30; done
    [ -e "$R/.done_$name" ]
}

echo "STAGE gateway Stage I $(date -u +%FT%TZ)"
# the LTA 150 K gates passed in job 1676042 (results/vanda_a40/validation/lta150_validation.json); the gateway gates
# (N = 1024 in place of NSCC's 2048, campaign.json g1_infeasible) run here, before any benchmark, and gate the rest
once gate_gateway bash -c "python $P/validate_gpu.py --system gateway > $ABFFR_LOGS/gate_gateway_\${PBS_JOBID%%.*}.log 2>&1; cat $ABFFR_LOGS/gate_gateway_\${PBS_JOBID%%.*}.log; grep -q '^VERDICT gateway PASS' $ABFFR_LOGS/gate_gateway_\${PBS_JOBID%%.*}.log" || { echo "GATEWAY STAGE I FAILED"; exit 6; }

echo "STAGE benchmark $(date -u +%FT%TZ)"
python $P/plan.py bench
python $P/plan.py repro
run_gpu $J/bench_gpu.jsonl bench
run_cpu $J/bench_cpu.jsonl bench
run_gpu $J/repro_gpu.jsonl repro
python $P/wait_stage.py --lists $J/bench_gpu.jsonl,$J/bench_cpu.jsonl || exit 4
once routing bash -c "python $P/route.py freeze && python $P/freeze.py write --stage routing" || { echo "ROUTING FAILED"; exit 5; }

echo "STAGE production $(date -u +%FT%TZ)"
python $P/freeze.py check --stage routing || { echo "FREEZE CHECK FAILED"; exit 3; }
python $P/plan.py prod
run_gpu $J/prod_gpu.jsonl prod
run_cpu $J/prod_cpu.jsonl prod
python $P/wait_stage.py --lists $J/prod_gpu.jsonl,$J/prod_cpu.jsonl || exit 4
once selection bash -c "python $P/analyze.py select && python $P/freeze.py write --stage selection" || { echo "SELECTION FAILED"; exit 5; }

echo "STAGE confirmation $(date -u +%FT%TZ)"
python $P/freeze.py check --stage selection || { echo "FREEZE CHECK FAILED"; exit 3; }
python $P/plan.py confirm
run_gpu $J/confirm_gpu.jsonl confirm
run_cpu $J/confirm_cpu.jsonl confirm
python $P/wait_stage.py --lists $J/confirm_gpu.jsonl,$J/confirm_cpu.jsonl || exit 4

echo "STAGE analysis $(date -u +%FT%TZ)"
once analysis bash -c "python $P/analyze.py repro; python $P/analyze.py prod; python $P/analyze.py confirm; python $P/analyze.py sweep; python $P/report.py; python $P/plot.py"
echo "PIPELINE_DONE $(date -u +%FT%TZ)"
