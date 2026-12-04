#!/usr/bin/env bash
# Alanine burn-in study queue worker (docs/ALANINE_BURNIN.md): one process at a time on one GPU.  Several workers
# (one per GPU) may share a queue file; pops are flock-protected and the file is edited in place, so lines can be
# added or reordered while workers run.  Each queue line is "<label> <command...>" (the command runs from the repo
# root with CUDA_VISIBLE_DEVICES pinned).  touch results/alanine_burnin/STOP to halt every worker after its job.
#   bash scripts/alanine_burnin/run_queue.sh <gpu index> <queue file>
set -u
cd "$(dirname "$0")/../.."
GPU=$1; Q=$2
export CUDA_VISIBLE_DEVICES=$GPU
LOG=results/alanine_burnin/logs
DL=$LOG/driver.log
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
  [ -e results/alanine_burnin/STOP ] && { echo "[$(date -Is)] gpu$GPU STOP file seen" >> "$DL"; break; }
  line=$(pop)
  [ -z "$line" ] && break
  label=${line%% *}; cmd=${line#* }
  echo "[$(date -Is)] gpu$GPU start $label" >> "$DL"
  bash -c "$cmd" > "$LOG/$label.log" 2>&1
  rc=$?
  # the runners print FAILED/ERROR and still exit 0: scan the log so the driver line is honest
  if grep -qE "^  (FAILED|ERROR) " "$LOG/$label.log"; then rc="$rc+run_error"; fi
  echo "[$(date -Is)] gpu$GPU end   $label rc=$rc" >> "$DL"
done
echo "[$(date -Is)] gpu$GPU queue drained" >> "$DL"
