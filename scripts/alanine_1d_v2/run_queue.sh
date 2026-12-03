#!/usr/bin/env bash
# Alanine 1-D v2 queue worker: one process at a time on one GPU.  Several workers (one per GPU) may share a
# queue file -- pops are flock-protected and the file is edited in place, so stages can be added or reordered
# while the workers run.  touch results/alanine_1d_v2/STOP to halt every worker after its current stage.
#   bash scripts/alanine_1d_v2/run_queue.sh <gpu index> <queue file> [pid to wait for before the first pop]
set -u
cd "$(dirname "$0")/../.."
GPU=$1; Q=$2; WAIT=${3:-}
export CUDA_VISIBLE_DEVICES=$GPU
CFG=configs/alanine_1d/alanine_1d_v2.yaml
LOG=results/alanine_1d_v2/logs
DL=$LOG/driver.log
mkdir -p "$LOG"
if [ -n "$WAIT" ]; then
  echo "[$(date -Is)] gpu$GPU waiting for pid $WAIT" >> "$DL"
  while kill -0 "$WAIT" 2>/dev/null; do sleep 20; done
fi
pop() {  # print and remove the first stage line of the queue, under an exclusive lock
  python - "$Q" <<'PY'
import fcntl, os, sys
p = sys.argv[1]
with open(p + ".lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    L = open(p).read().splitlines()
    for i, x in enumerate(L):
        s = x.strip()
        if s and not s.startswith("#"):
            del L[i]
            with open(p + ".tmp", "w") as f:
                f.write("\n".join(L) + ("\n" if L else ""))
            os.replace(p + ".tmp", p)
            print(s)
            break
PY
}
while true; do
  [ -e results/alanine_1d_v2/STOP ] && { echo "[$(date -Is)] gpu$GPU STOP file seen" >> "$DL"; break; }
  s=$(pop)
  [ -z "$s" ] && break
  case "$s" in
    psi_oracle_eq) INIT=results/alanine_1d_v2/init/oracle_eq_psi_seeds0-3_N2048.npz ;;
    *_long)        INIT=results/alanine_1d_v2/init/init_c7eq_seeds0-3_N2048.npz ;;
    *)             INIT=results/fr_start_timing/alanine/init_c7eq_seeds0-15_N2048.npz ;;
  esac
  echo "[$(date -Is)] gpu$GPU start stage $s (init $INIT)" >> "$DL"
  python -u scripts/run_alanine_1d_study.py --config "$CFG" --stage "$s" --init-cache "$INIT" --cuda-graph \
    > "$LOG/$s.log" 2>&1
  rc=$?
  echo "[$(date -Is)] gpu$GPU end   stage $s rc=$rc" >> "$DL"
done
echo "[$(date -Is)] gpu$GPU queue drained" >> "$DL"
