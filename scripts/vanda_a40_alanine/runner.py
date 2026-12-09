"""Run a list of Vanda A40 alanine jobs inside one PBS allocation (one A40), each in a fresh process, one at a time.

    python scripts/vanda_a40_alanine/runner.py --jobs <file.jsonl> [--claims DIR] [--timeout S]

The claim protocol is that of scripts/vanda_a40/runner.py: several runners (PBS jobs) share one job list; a runner
takes a job only after an atomic mkdir of its claim (released again if the run fails), so no job runs twice.  Complete
records with a matching signature are skipped.  The child is pinned to two cores of the job's socket.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _status(AC, j, out_root):
    if j["kind"] == "init":
        return "complete" if os.path.exists(AC.init_path(j["N"], j["seed"], out_root)) else "missing"
    return AC.record_status(j, out_root)


def _key(AC, j):
    return (f"init__N{j['N']}__s{j['seed']}" if j["kind"] == "init" else AC.job_key(j).replace("/", "__"))


def claim(AC, j, out_root, claims):
    if _status(AC, j, out_root) == "complete":
        return False
    if claims is None:
        return True
    d = os.path.join(claims, _key(AC, j))
    try:
        os.makedirs(d)
    except FileExistsError:
        return False
    with open(os.path.join(d, "owner"), "w") as fh:
        fh.write(f"{os.environ.get('PBS_JOBID', 'local')} {os.uname().nodename} {os.getpid()} "
                 f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    return True


def release(AC, j, claims):
    if claims is None:
        return
    d = os.path.join(claims, _key(AC, j))
    for f in (os.remove, os.rmdir):
        try:
            f(os.path.join(d, "owner") if f is os.remove else d)
        except OSError:
            pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--timeout", type=float, default=None, help="default: campaign guards.run_timeout_s")
    ap.add_argument("--claims", default=None)
    ap.add_argument("--stop-file", default=None, help="stop before the next job when this file exists")
    a = ap.parse_args(argv)
    import ala_common as AC
    out_root = a.out_root or AC.OUT_ROOT
    timeout = a.timeout or float(AC.load_config()["guards"]["run_timeout_s"])
    with open(a.jobs) as f:
        jobs = [json.loads(ln) for ln in f if ln.strip()]
    todo = [j for j in jobs if _status(AC, j, out_root) != "complete"]
    print(f"RUNNER jobs {len(jobs)} to run {len(todo)} host {os.uname().nodename}", flush=True)
    cores = sorted(os.sched_getaffinity(0))
    pin = ",".join(str(c) for c in cores[:2])
    logdir = os.path.join(out_root, "logs")
    os.makedirs(logdir, exist_ok=True)
    pbs = (os.environ.get("PBS_JOBID") or "local").split(".")[0]
    n_ok = n_fail = 0
    for j in todo:
        if a.stop_file and os.path.exists(a.stop_file):
            print("RUNNER stop file seen", flush=True)
            break
        if j["kind"] != "init" and not os.path.exists(AC.init_path(j["N"], j["seed"], out_root)):
            continue        # its initial ensemble is being built by another runner: left for the next pass
        if not claim(AC, j, out_root, a.claims):
            continue
        cmd = ["taskset", "-c", pin, sys.executable, os.path.join(HERE, "child.py"), json.dumps(j)]
        if a.out_root:
            cmd += ["--out-root", out_root]
        t = time.time()
        env = dict(os.environ, ALA_LAUNCH_EPOCH=repr(t))
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
            rc, so, se = r.returncode, r.stdout, r.stderr
        except subprocess.TimeoutExpired as ex:
            rc, so, se = -9, (ex.stdout or b"").decode(errors="replace") if isinstance(ex.stdout, bytes) else (ex.stdout or ""), "TIMEOUT"
        ok = rc == 0
        n_ok += ok
        n_fail += (not ok)
        lines = [ln for ln in so.splitlines() if ln.startswith(("DONE", "CHILD_FAILED"))]
        print((lines[-1] if lines else f"CHILD_FAILED rc {rc} {_key(AC, j)}") + f"  [{time.time() - t:.1f}s]", flush=True)
        if not ok:
            release(AC, j, a.claims)
            with open(os.path.join(logdir, f"fail_{pbs}_{_key(AC, j)}.log"), "w") as fh:
                fh.write(so + "\n" + se)
    print(f"RUNNER_DONE {n_ok} {n_fail}", flush=True)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
