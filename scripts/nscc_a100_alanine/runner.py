"""Run a list of NSCC A100 alanine jobs inside one PBS allocation (one A100), each in a fresh process, one at a time.

    python scripts/nscc_a100_alanine/runner.py --jobs <file.jsonl> [--claims DIR] [--timeout S] [--deadline EPOCH]

The claim protocol is that of scripts/vanda_a40_alanine/runner.py: several runners (PBS jobs, possibly on different
nodes) share one job list; a runner takes a job only after an atomic mkdir of its claim (released again if the run
fails), so no job runs twice.  Complete records with a matching signature are skipped.  The child is pinned to two
cores of the job's cpuset.

NSCC additions (short gdev jobs, <= 2 h):
* deadline: the runner claims a job only if it can finish before the PBS walltime (ALA_DEADLINE_EPOCH, set by the PBS
  wrapper from Resource_List.walltime, or --deadline), so a walltime kill never cuts a run;
* stale claims: at start, a claim whose owner PBS job is no longer running (qstat) and whose record is incomplete is
  removed, so a killed job's claims do not block the list.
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
sys.path.append(os.path.join(HERE, "..", "paper_campaign"))


def common():
    """The study's common layer: ala_common (this study, the default) or the module named by ALA_COMMON (the paper
    campaign's wc_alanine); child.py makes the same choice from the inherited environment."""
    import importlib
    return importlib.import_module(os.environ.get("ALA_COMMON") or "ala_common")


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


def need_s(AC, j):
    """Wall seconds to reserve for a job: a production run stops at the first save past the cap (saves <= ~12 s apart)
    and then scores; an initial ensemble at N = 8192 took 190 s on the A40; a benchmark window is 2000 steps."""
    if j["kind"] == "init":
        return 600.0
    if j["kind"] == "bench":
        return 300.0 + 2000 * 0.02
    return float(j.get("wall_cap_s") or 0.0) + 300.0


def owner_running(jobid):
    """True / False if qstat can tell whether PBS job jobid is running; None if it cannot (no qstat)."""
    if not jobid or jobid == "local":
        return None
    try:
        r = subprocess.run(["qstat", "-f", jobid], capture_output=True, text=True, timeout=60)
    except Exception:  # noqa: BLE001
        return None
    if r.returncode != 0:
        return False if ("finished" in (r.stderr + r.stdout) or "Unknown Job" in (r.stderr + r.stdout)) else None
    for ln in r.stdout.splitlines():
        if ln.strip().startswith("job_state"):
            return ln.split("=")[1].strip() == "R"
    return None


def reap_stale(AC, jobs, out_root, claims):
    if claims is None or not os.path.isdir(claims):
        return
    mine = os.environ.get("PBS_JOBID", "local")
    n = 0
    for j in jobs:
        d = os.path.join(claims, _key(AC, j))
        if not os.path.isdir(d) or _status(AC, j, out_root) == "complete":
            continue
        try:
            owner = open(os.path.join(d, "owner")).read().split()[0]
        except (OSError, IndexError):
            continue        # being written right now, or a bare dir from an interrupted mkdir: leave it
        if owner == mine:
            continue
        if owner_running(owner) is False:
            release(AC, j, claims)
            n += 1
            print(f"RUNNER released stale claim {_key(AC, j)} (owner {owner} not running)", flush=True)
    if n:
        print(f"RUNNER released {n} stale claims", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--timeout", type=float, default=None, help="default: campaign guards.run_timeout_s")
    ap.add_argument("--claims", default=None)
    ap.add_argument("--stop-file", default=None, help="stop before the next job when this file exists")
    ap.add_argument("--deadline", type=float, default=None,
                    help="epoch seconds; default ALA_DEADLINE_EPOCH (the PBS walltime end), none if unset")
    a = ap.parse_args(argv)
    AC = common()
    out_root = a.out_root or AC.OUT_ROOT
    timeout = a.timeout or float(AC.load_config()["guards"]["run_timeout_s"])
    with open(a.jobs) as f:
        jobs = [json.loads(ln) for ln in f if ln.strip()]
    reap_stale(AC, jobs, out_root, a.claims)
    deadline = a.deadline or float(os.environ.get("ALA_DEADLINE_EPOCH") or 0) or None
    todo = [j for j in jobs if _status(AC, j, out_root) != "complete"]
    left = f"{(deadline - time.time()) / 60:.0f} min" if deadline else "no deadline"
    print(f"RUNNER jobs {len(jobs)} to run {len(todo)} host {os.uname().nodename} ({left})", flush=True)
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
        if deadline and time.time() + need_s(AC, j) > deadline:
            continue        # cannot finish before the walltime: left for another PBS job
        if not claim(AC, j, out_root, a.claims):
            continue
        cmd = ["taskset", "-c", pin, sys.executable, os.path.join(HERE, "child.py"), json.dumps(j)]
        if a.out_root:
            cmd += ["--out-root", out_root]
        t = time.time()
        env = dict(os.environ, ALA_LAUNCH_EPOCH=repr(t), ALA_JOB_LOGICAL_CPUS=str(len(cores)))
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
