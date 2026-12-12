#!/bin/bash
# Paper campaign: build every initial-ensemble file named by the stages of configs/paper_campaign/$CONFIG.yaml whose
# name starts with MATCH, once each (C7eq start, 20 ps thermalisation; --init-only), before any ala_queue.sh job runs
# them: GPU runs are not bitwise reproducible, so every arm of a batch must load the one file built here.
#   qsub -P personal-e1297740 -l walltime=02:00:00 -v TASK=scripts/paper_campaign/nscc/tasks/ala_inits.sh,CONFIG=alanine_prod_1d,MATCH=prod_ \
#        scripts/nscc_a100_alanine/pbs/gpu_task.pbs
set -u
cd "$ABFFR_ROOT"
: "${CONFIG:?pass CONFIG}" "${MATCH:=prod_}"
case "$CONFIG" in *2d*) RUNNER=scripts/run_alanine_study.py ;; *) RUNNER=scripts/run_alanine_1d_study.py ;; esac
rc=0
while IFS=' ' read -r st f; do
  if [ -f "$f" ]; then echo "exists: $f"; continue; fi
  python -u "$RUNNER" --config "configs/paper_campaign/$CONFIG.yaml" --stage "$st" --init-cache "$f" --init-only \
      --cuda-graph || rc=$((rc + 1))
done < <(python -c "
import yaml
c = yaml.safe_load(open('configs/paper_campaign/$CONFIG.yaml'))
seen = set()
for s, v in c['stages'].items():
    if s.startswith('$MATCH') and v['init_cache'] not in seen:
        seen.add(v['init_cache']); print(s, v['init_cache'])")
echo "ALA_INITS_DONE config=$CONFIG match=$MATCH rc=$rc"
exit $rc
