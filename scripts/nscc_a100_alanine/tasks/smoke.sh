#!/bin/bash
# Development, before the freeze (one gdev job): environment and hardware facts, the alanine engine tests on this
# A100 / torch build, a 60 s-capped run of every method at N = 64 and 2048 (records under dev_smoke/, endpoints and
# the hardware record exercised), then the throughput probe: one 2000-step window per (method, N), seed 0
# (dev_probe/), timing only.  Nothing here is a production record.
set -u
P=scripts/nscc_a100_alanine
R=results/nscc_a100_alanine
python -c "import torch; print('torch', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), 'threads', torch.get_num_threads())"
python -c "import sys; sys.path.insert(0, '$P'); import ala_common as A, json; print(json.dumps(A.hardware_facts()))"
echo "qstat on the compute node: $(qstat -f "$PBS_JOBID" >/dev/null 2>&1 && echo yes || echo no)"

echo "SMOKE tests $(date -u +%FT%TZ)"
python -m pytest -q -x tests/test_alanine_1d.py tests/test_alanine_sampler.py tests/test_alanine_smc_wfr.py \
    tests/test_alanine_marginal.py 2>&1 | tail -n 15

echo "SMOKE runs $(date -u +%FT%TZ)"
export ALA_OUT_ROOT=$R/dev_smoke
python $P/plan.py smoke
python $P/runner.py --jobs $R/dev_smoke/jobs/smoke.jsonl --claims $R/dev_smoke/claims/smoke
python $P/analyze.py smoke | head -n 30

echo "PROBE $(date -u +%FT%TZ)"
export ALA_OUT_ROOT=$R/dev_probe
python $P/plan.py probe
python $P/runner.py --jobs $R/dev_probe/jobs/probe.jsonl --claims $R/dev_probe/claims/probe
python $P/analyze.py bench
echo "SMOKE_DONE $(date -u +%FT%TZ)"
