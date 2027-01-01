#!/bin/bash
# Smoke + validation gate, one A100: 60 s runs of both arms at K = 16, 2048, 4096 (seed 662000, separate root), one at a
# time, then check_smoke.py, then the engine / selection tests side by side (never next to a timed run).
# Exit 0 only if everything passes; production is submitted after it (submit.sh prod).
set -u
D=scripts/nscc_a100_alanine_sel
export ALA_COMMON=sel_common PYTHONPATH=$PWD/$D:$PYTHONPATH ALA_SEL_OUT_ROOT=$PWD/results/nscc_a100_alanine_sel/smoke
L=$ALA_SEL_OUT_ROOT/logs
mkdir -p "$L"
python $D/plan.py smoke || exit 1
python scripts/nscc_a100_alanine/runner.py --jobs $ALA_SEL_OUT_ROOT/jobs/smoke.jsonl --claims $ALA_SEL_OUT_ROOT/claims || exit 1
python $D/check_smoke.py || exit 1
pids=(); rc=0
for t in test_alanine_1d test_alanine_sampler test_alanine_smc_wfr test_paper_campaign_alanine test_paper_campaign_selection test_paper_campaign_wc_alanine; do
    # A11 (the paper campaign scorer) imports a script with a Python 3.12 f-string: it passes in env ala214, not 3.11
    timeout 1200 python -m pytest -q tests/$t.py -k "not A11" > $L/$t.log 2>&1 &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
tail -n 2 $L/test_*.log
[ $rc = 0 ] && echo TESTS_PASSED || echo TESTS_FAILED
exit $rc
