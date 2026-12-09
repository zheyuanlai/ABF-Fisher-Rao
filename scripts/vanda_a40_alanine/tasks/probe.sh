#!/bin/bash
# Development (before the freeze): A40 throughput of the alanine engine per (method, N), one benchmark window each.
set -u
P=scripts/vanda_a40_alanine
python -c "import torch; print('torch', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
python $P/plan.py probe
python $P/runner.py --jobs results/vanda_a40_alanine/jobs/probe.jsonl --timeout 3600
