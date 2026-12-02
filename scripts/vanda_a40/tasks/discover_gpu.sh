#!/bin/bash
# Development only: hardware facts of a Vanda GPU node, the sm_86 build, and one short benchmark window per system
# (explicit launches that fit 84 SMs).  Writes nothing under results/.
set -u
lscpu
nvidia-smi -q | grep -E 'Product Name|Product Architecture|Max Clocks|Graphics|SM  |Memory  |Clocks Event|Persistence|Compute Mode|ECC Mode' -A0 | head -30
nvidia-smi topo -m
bash scripts/vanda_a40/tasks/build_gpu.sh
python - <<'PY'
import sys; sys.path.insert(0, 'src/gpu'); sys.path.insert(0, 'src')
import gpu_build as GB, gateway_gpu as G, lta_gpu as L
print("DEVICE gw", GB.device_info(G.load_lib(), "gw"))
print("DEVICE lt", GB.device_info(L.load_lib(), "lt"))
PY
OUT=/scratch/$USER/abffr_discover; mkdir -p $OUT
python scripts/vanda_a40/bench_gpu.py --system gateway --N 64,1024 --methods abf,fr --scale 0.25 --launch 1,64,1 --out $OUT/gw_smoke.jsonl
python scripts/vanda_a40/bench_gpu.py --system gateway --N 2048 --methods abf --scale 0.25 --launch 8,256,1 --out $OUT/gw_smoke.jsonl
python scripts/vanda_a40/bench_gpu.py --system lta150 --N 64,256 --methods abf,fr --scale 0.25 --launch 32,4 --out $OUT/lta_smoke.jsonl
# the queued discovery job also runs Stage 1 (the free GPU pool is busy; one queue wait instead of two)
bash scripts/vanda_a40/tasks/tune_validate.sh
