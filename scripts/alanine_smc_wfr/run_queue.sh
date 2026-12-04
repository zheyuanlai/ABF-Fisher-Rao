#!/usr/bin/env bash
# Alanine SMC-WFR study queue worker (docs/ALANINE_SMC_WFR.md): one process at a time on one GPU.  Workers on
# different GPUs may share a queue file (pops are flock-protected).  A queue line is "<label> <command...>"; the
# command runs from the repo root with CUDA_VISIBLE_DEVICES pinned.  A job that fails is appended to
# results/alanine_smc_wfr/logs/failed.txt.  touch results/alanine_smc_wfr/STOP to halt after the current job.
#   bash scripts/alanine_smc_wfr/run_queue.sh <gpu index> <queue file>
set -u
cd "$(dirname "$0")/../.."
GPU=$1; Q=$2
export CUDA_VISIBLE_DEVICES=$GPU
LOG=results/alanine_smc_wfr/logs
DL=$LOG/driver.txt
mkdir -p "$LOG"
pop() {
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
  [ -e results/alanine_smc_wfr/STOP ] && { echo "[$(date -u -Is)] gpu$GPU STOP file seen" >> "$DL"; break; }
  line=$(pop)
  [ -z "$line" ] && break
  label=${line%% *}; cmd=${line#* }
  tenants=$(nvidia-smi --query-compute-apps=gpu_uuid,used_memory --format=csv,noheader | grep -c "$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)")
  echo "[$(date -u -Is)] gpu$GPU start $label (other compute apps on the device: $tenants)" >> "$DL"
  bash -c "$cmd" > "$LOG/$label.txt" 2>&1
  rc=$?
  if grep -qE "^  (FAILED|ERROR) " "$LOG/$label.txt"; then rc="$rc+run_error"; fi
  [ "$rc" != "0" ] && echo "$line" >> "$LOG/failed.txt"
  echo "[$(date -u -Is)] gpu$GPU end   $label rc=$rc" >> "$DL"
done
echo "[$(date -u -Is)] gpu$GPU queue drained" >> "$DL"
