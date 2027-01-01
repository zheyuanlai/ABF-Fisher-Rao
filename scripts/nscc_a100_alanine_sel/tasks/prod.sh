#!/bin/bash
# One production lane job: k GPUs = k runners, each on its own GPU and its own slice of whole physical cores, runs one
# at a time per GPU, as in scripts/nscc_a100_alanine/tasks/stage.sh.  Any number of jobs share the list through claims;
# a job that finds nothing left exits at once.  The job list is written once, by plan.py prod, before submission.
set -u
H=scripts/nscc_a100_alanine
D=scripts/nscc_a100_alanine_sel
R=$PWD/results/nscc_a100_alanine_sel
export ALA_COMMON=sel_common PYTHONPATH=$PWD/$D:$PYTHONPATH
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:?}"
mapfile -t SLICES < <(python -c "import sel_common as S; print('\n'.join(S.AC.cpu_slices(${#GPUS[@]})))")
lane() {    # lane i; pass 2 retries a failed run once
    for pass in 1 2; do
        CUDA_VISIBLE_DEVICES=${GPUS[$1]} taskset -c "${SLICES[$1]}" python $H/runner.py --jobs $R/jobs/prod.jsonl \
            --claims $R/claims --stop-file $R/STOP
    done 2>&1 | sed -u "s/^/[gpu$1] /"
}
for i in "${!GPUS[@]}"; do
    echo "lane $i: GPU ${GPUS[$i]} cpus ${SLICES[$i]}"
    lane "$i" &
    sleep 5
done
wait
echo "LANE_DONE $(find $R/prod -name 's*.json' | wc -l)/128 records $(date -u +%FT%TZ)"
