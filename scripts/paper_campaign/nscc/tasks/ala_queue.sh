#!/bin/bash
# Paper campaign alanine work queue, production version of ala_worker.sh (identical claim / done / deadline / GPU rules;
# the init file comes from the stage file instead of the pilot naming rule), on one or more A100s
# (scripts/nscc_a100_alanine/pbs/gpu_task.pbs).  P concurrent loops each
# claim the next stage of configs/paper_campaign/$CONFIG.yaml whose name starts with MATCH and that has no finished
# stage manifest, and run it with CUDA-graph replay.  Several jobs may run the same worker at once.
#   qsub -P personal-e1297740 -l walltime=02:00:00 \
#        -v TASK=scripts/paper_campaign/nscc/tasks/ala_queue.sh,CONFIG=alanine_prod_1d,MATCH=prod_phi_,P=2,STAGE_MIN=45 \
#        scripts/nscc_a100_alanine/pbs/gpu_task.pbs
# Done:  results/paper_campaign/alanine/<stage>/run_manifest.json exists with every entry ok or skipped (the runners write
#        it at the end of a stage; finished runs inside a stage are skipped on a rerun).
# Claim: mkdir results/paper_campaign/alanine/claims/<stage> (atomic), holding the claiming job id.  A claim whose job
#        has ended (qstat) without a finished manifest is stale and is taken over (atomic rename first).
# Init:  every stage names its initial-ensemble file (`init_cache` in the stage file; built once per batch beforehand by
#        ala_inits.sh, so every arm of a batch is paired); a stage whose file is missing is not claimed.
# Time:  a stage is claimed only if STAGE_MIN minutes remain before the job's deadline (ALA_DEADLINE_EPOCH).
# GPUs:  with several GPUs in the job (CUDA_VISIBLE_DEVICES = a comma list, e.g. a g2 / g3 job with
#        -l select=1:ncpus=32:ngpus=2:mem=220gb), loop k runs on device (k - 1) mod n_gpus; the runners see one device.
set -u
cd "$ABFFR_ROOT"
: "${CONFIG:?pass CONFIG}" "${MATCH:=pilot_}" "${P:=2}" "${STAGE_MIN:=40}"
JOB=${PBS_JOBID%%.*}
A=results/paper_campaign/alanine
CL=$A/claims
mkdir -p "$CL"
case "$CONFIG" in *2d*) RUNNER=scripts/run_alanine_study.py ;; *) RUNNER=scripts/run_alanine_1d_study.py ;; esac
HAVE_QSTAT=0; command -v qstat >/dev/null 2>&1 && HAVE_QSTAT=1
mapfile -t STAGES < <(python -c "
import yaml, sys
c = yaml.safe_load(open('configs/paper_campaign/$CONFIG.yaml'))
print('\n'.join(s for s in c['stages'] if s.startswith('$MATCH')))")
declare -A INIT
while IFS=' ' read -r st f; do INIT[$st]=$f; done < <(python -c "
import yaml
c = yaml.safe_load(open('configs/paper_campaign/$CONFIG.yaml'))
for s, v in c['stages'].items():
    if s.startswith('$MATCH'):
        print(s, v['init_cache'])")
echo "worker job $JOB config $CONFIG match $MATCH: ${#STAGES[@]} stages, P=$P, STAGE_MIN=$STAGE_MIN, qstat=$HAVE_QSTAT"

done_stage() {
  python - "$A/$1/run_manifest.json" <<'EOF'
import json, sys
try:
    m = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    sys.exit(1)
sys.exit(0 if m and all(e.get("status") in ("ok", "skipped") for e in m) else 1)
EOF
}

claim() {
  local d=$CL/$1 j
  if mkdir "$d" 2>/dev/null; then echo "$JOB" > "$d/job"; return 0; fi
  j=$(cat "$d/job" 2>/dev/null) || return 1
  [ -z "$j" ] && return 1
  [ "$j" = "$JOB" ] && return 1
  [ "$HAVE_QSTAT" = 1 ] || return 1
  qstat "$j" >/dev/null 2>&1 && return 1          # claiming job still queued or running
  mv "$d" "$CL/.stale_${1}_${JOB}_$$_$RANDOM" 2>/dev/null || return 1
  echo "  stale claim of job $j on $1 taken over"
  mkdir "$d" 2>/dev/null || return 1
  echo "$JOB" > "$d/job"
  return 0
}

loop() {
  local k=$1 st cv init got
  while :; do
    got=0
    for st in "${STAGES[@]}"; do
      done_stage "$st" && continue
      if [ -n "${ALA_DEADLINE_EPOCH:-}" ] && [ $(( $(date +%s) + STAGE_MIN * 60 )) -gt "$ALA_DEADLINE_EPOCH" ]; then
        echo "[loop $k] deadline: no stage of $STAGE_MIN min fits"; return 0
      fi
      init=${INIT[$st]}
      [ -n "$init" ] && [ -f "$init" ] || continue
      claim "$st" || continue
      got=1
      echo "[loop $k] $(date -u +%T) start $st"
      python -u "$RUNNER" --config "configs/paper_campaign/$CONFIG.yaml" --stage "$st" --init-cache "$init" \
          --cuda-graph 2>&1 | sed -u "s/^/[$st] /"
      echo "[loop $k] $(date -u +%T) end $st rc=${PIPESTATUS[0]}"
      break
    done
    [ "$got" = 0 ] && { echo "[loop $k] nothing left to claim"; return 0; }
  done
}

IFS=, read -r -a DEVS <<< "${CUDA_VISIBLE_DEVICES:-}"
echo "devices: ${#DEVS[@]} (${CUDA_VISIBLE_DEVICES:-unset})"
for k in $(seq 1 "$P"); do
  if [ "${#DEVS[@]}" -gt 1 ]; then
    CUDA_VISIBLE_DEVICES=${DEVS[$(( (k - 1) % ${#DEVS[@]} ))]} loop "$k" &
  else
    loop "$k" &
  fi
  sleep 20                                         # stagger CUDA-graph captures and memory-guard reads
done
wait
n=0; for st in "${STAGES[@]}"; do done_stage "$st" && n=$((n + 1)); done
echo "ALA_QUEUE_DONE job=$JOB config=$CONFIG match=$MATCH finished ${n}/${#STAGES[@]}"
