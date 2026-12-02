#!/bin/bash
# Stage 1 (A40): build, launch-tuning sweeps (ABF, 0.25-scaled benchmark windows, the N NSCC tuned), the launch table,
# then the formal Stage I gates of both systems with that table.  Timing-only tuning + correctness gates: nothing
# here measures a free-energy accuracy of a production configuration.
set -u
bash scripts/vanda_a40/tasks/build_gpu.sh
mkdir -p results/vanda_a40/bench
rm -f results/vanda_a40/bench/tune_gateway.jsonl results/vanda_a40/bench/tune_lta150.jsonl
python scripts/vanda_a40/bench_gpu.py --system lta150 --N 1,4,16,64,256,1024 --methods abf --sweep --scale 0.25 --out results/vanda_a40/bench/tune_lta150.jsonl
python scripts/vanda_a40/bench_gpu.py --system gateway --N 16,64,128,256,512,1024,2048 --methods abf --sweep --scale 0.25 --out results/vanda_a40/bench/tune_gateway.jsonl
python scripts/vanda_a40/plan.py launch
python scripts/vanda_a40/validate_gpu.py --system gateway
python scripts/vanda_a40/validate_gpu.py --system lta150
