#!/bin/bash
# One lane job of the K = 16 seed extension (ABF and SMC, seeds 662008-662031): the original study's runner and child,
# unchanged, with the output root results/nscc_a100_alanine_k16.  k GPUs = k runners, as in tasks/prod.sh.
set -u
H=scripts/nscc_a100_alanine
R=$PWD/results/nscc_a100_alanine_k16
export ALA_OUT_ROOT=$R
unset ALA_COMMON
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:?}"
mapfile -t SLICES < <(PYTHONPATH=$PWD/$H:$PYTHONPATH python -c "import ala_common as A; print('\n'.join(A.cpu_slices(${#GPUS[@]})))")
lane() {    # lane i; later passes pick up runs whose initial ensemble was still being built, and retry a failed run
    for pass in 1 2 3; do
        CUDA_VISIBLE_DEVICES=${GPUS[$1]} taskset -c "${SLICES[$1]}" python $H/runner.py --jobs $R/jobs/prod.jsonl \
            --claims $R/claims --stop-file $R/STOP
        sleep 20
    done 2>&1 | sed -u "s/^/[gpu$1] /"
}
for i in "${!GPUS[@]}"; do
    echo "lane $i: GPU ${GPUS[$i]} cpus ${SLICES[$i]}"
    lane "$i" &
    sleep 5
done
wait
echo "LANE_DONE $(find $R/prod -name 's*.json' | wc -l)/48 records $(date -u +%FT%TZ)"
