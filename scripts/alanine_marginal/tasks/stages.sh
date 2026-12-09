#!/usr/bin/env bash
# Run lanes of stages of configs/alanine_marginal/alanine_marginal.yaml, one lane per visible GPU, the stages of a
# lane in order.  LANES (qsub -v) separates lanes with '|' and stages with ':' or spaces, e.g.
#   LANES='L_abf:L_abf_m10:L_abf_m20|L_fr:L_fr_m10:L_fr_m20'   (2 GPUs)
# INIT (optional) = init cache, default the block-A C7eq cache.  Resumable: valid stages are skipped.
# qsub -N ala_ladder -P personal-e1297740 -l select=1:ncpus=32:ngpus=2:mem=220gb -l walltime=08:00:00 \
#      -v TASK=scripts/alanine_marginal/tasks/stages.sh,LANES='...' scripts/deca_fr_2026/pbs/gpu_task.pbs
set -uo pipefail
: "${LANES:?pass LANES via qsub -v}"
CFG=configs/alanine_marginal/alanine_marginal.yaml
INIT=${INIT:-results/alanine_marginal/init/init_c7eq_seeds100-115_N2048.npz}
test -f "$INIT" || { echo "missing $INIT"; exit 2; }
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:?}"
IFS='|' read -r -a LANE <<< "$LANES"
if [ "${#LANE[@]}" -gt "${#GPUS[@]}" ]; then echo "${#LANE[@]} lanes but ${#GPUS[@]} GPUs"; exit 2; fi
JOB=${PBS_JOBID%%.*}
pids=()
for i in "${!LANE[@]}"; do
  g=${GPUS[$i]}; stages=${LANE[$i]//:/ }
  (
    rc=0
    for st in $stages; do
      echo "[lane $i gpu $g] $st start $(date -u +%FT%TZ)"
      CUDA_VISIBLE_DEVICES=$g python -u scripts/run_alanine_1d_study.py --config $CFG --stage "$st" \
        --init-cache "$INIT" --cuda-graph || rc=1
      echo "[lane $i gpu $g] $st end $(date -u +%FT%TZ)"
    done
    exit $rc
  ) > "$DF_LOGS/ala_lane${i}_${JOB}.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
for i in "${!LANE[@]}"; do echo "=== lane $i"; tail -n 3 "$DF_LOGS/ala_lane${i}_${JOB}.log"; done
grep -h "FAILED\|ERROR\|Traceback" "$DF_LOGS"/ala_lane*_"${JOB}".log && rc=1
[ $rc -eq 0 ] && echo STAGES_DONE
exit $rc
