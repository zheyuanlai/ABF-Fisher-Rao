"""Run ONE job of the NSCC A100 alanine study in this fresh process (launched by runner.py).

    python scripts/nscc_a100_alanine/child.py '<job json>' [--out-root DIR]

kind 'init' builds the initial ensemble of (N, seed); every other kind runs the engine and writes a record.
ALA_LAUNCH_EPOCH (set by the runner just before the process is created) is the origin of the e2e clock.
"""
import json
import os
import sys
import time
import traceback

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper_campaign"))


def main():
    launch = float(os.environ.get("ALA_LAUNCH_EPOCH", time.time()))
    job = json.loads(sys.argv[1])
    out_root = sys.argv[sys.argv.index("--out-root") + 1] if "--out-root" in sys.argv else None
    import importlib
    AC = importlib.import_module(os.environ.get("ALA_COMMON") or "ala_common")
    try:
        if job["kind"] == "init":
            t = time.time()
            p = AC.build_init(job["N"], job["seed"], out_root or AC.OUT_ROOT)
            print(f"DONE init/N{job['N']}/s{job['seed']} -> {os.path.relpath(p, AC.ROOT)} [{time.time() - t:.1f}s]",
                  flush=True)
            return 0
        rec = AC.run_child(job, out_root or AC.OUT_ROOT, launch_epoch=launch)
    except Exception:  # noqa: BLE001
        print("CHILD_FAILED " + json.dumps(job), flush=True)
        traceback.print_exc()
        return 1
    print(AC.summary_line(rec), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
