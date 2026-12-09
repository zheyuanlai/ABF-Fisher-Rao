#!/bin/bash
# Development, before the freeze: the alanine tests and the throughput probe (one 2000-step window per (method, N),
# seed 0) in the env ALA_ENV, records under dev_probe_<ALA_ENV>/.  Timing only.
#   qsub -P personal-e1297740 -l walltime=01:00:00 -v TASK=scripts/nscc_a100_alanine/tasks/probe.sh,ALA_ENV=ala214 \
#        scripts/nscc_a100_alanine/pbs/gpu_task.pbs
set -u
P=scripts/nscc_a100_alanine
R=results/nscc_a100_alanine
echo "env $ALA_ENV: $(python -c 'import torch, openmm, numpy, sys; print(sys.version.split()[0], torch.__version__, torch.version.cuda, openmm.__version__, numpy.__version__)')"
python -c "import sys; sys.path.insert(0, '$P'); import ala_common as A, json; print(json.dumps(A.hardware_facts()))"
python -m pytest -q tests/test_alanine_1d.py tests/test_alanine_sampler.py tests/test_alanine_smc_wfr.py \
    tests/test_alanine_marginal.py 2>&1 | tail -n 5
export ALA_OUT_ROOT=$R/dev_probe_$ALA_ENV
python $P/plan.py probe
python $P/runner.py --jobs $ALA_OUT_ROOT/jobs/probe.jsonl --claims $ALA_OUT_ROOT/claims/probe
python $P/analyze.py bench
echo "PROBE_DONE $(date -u +%FT%TZ)"
