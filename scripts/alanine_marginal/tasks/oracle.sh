#!/usr/bin/env bash
# Experiment O of docs/ALANINE_PHI_MARGINAL.md: exact reference bias +- FR (rates 0, 0.05, 0.15), 20 ps each, from
# the C7eq ensemble (init A) and from the tilted equilibrium ensemble (init B, built here from P_tilt).
# Resumable: valid stages are skipped by the runner.  Needs the block-A C7eq cache from smoke.sh.
# qsub -N ala_oracle -P personal-e1297740 -l walltime=02:00:00 -v TASK=scripts/alanine_marginal/tasks/oracle.sh \
#      scripts/deca_fr_2026/pbs/gpu_task.pbs
set -euo pipefail
CFG=configs/alanine_marginal/alanine_marginal.yaml
INIT=results/alanine_marginal/init
C7=$INIT/init_c7eq_seeds100-115_N2048.npz
TILT=$INIT/init_tilt08_seeds100-115_N2048.npz
RUN="python -u scripts/run_alanine_1d_study.py --config $CFG"
test -f "$C7" || { echo "missing $C7 (run smoke.sh first)"; exit 2; }
for st in O_A0 O_A1 O_A2 P_tilt; do
  $RUN --stage $st --init-cache $C7 --cuda-graph
done
if [ ! -f "$TILT" ]; then
  P=$(python -c "import json; print(json.load(open('results/alanine_marginal/P_tilt/run_manifest.json'))[0]['path'])")
  python scripts/alanine_marginal/make_init_from_run.py --run "$P" --config $CFG --stage O_B0 --out "$TILT"
fi
for st in O_B0 O_B1 O_B2; do
  $RUN --stage $st --init-cache $TILT --cuda-graph
done
echo ORACLE_DONE
