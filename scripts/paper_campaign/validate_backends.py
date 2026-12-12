#!/usr/bin/env python3
"""Paper campaign Phase 5 (docs/paper_campaign/EXPERIMENT_PLAN.md section 6.2): identity gates of the walker-parallel
CPU backends (src/parallel/gateway_parallel.py, src/parallel/lta_parallel.py) for the five methods and both KDE
kernels, at the wall-clock sizes (gateway N 2048, LTA N 1024) on short horizons.

One case = (system, method, kde_kernel, sigma, mult) with the campaign's engine knobs (configs/paper_campaign/
benchmarks.json engine_cfg + cells.dose_knobs; LTA with the selection start moved to step 300 so a short run
selects).  Per case:
  * replay mode at every thread count is BITWISE the production engine's run_arm (diagnostics False) on every shared
    result key, and the score statistics (score_stats=True: gateway sel_score_stats_cum, LTA
    fr_score_nearclip_frac) are bitwise the diagnostics=True run's;
  * counter mode is bitwise identical across the thread counts (every science key incl. the score statistics);
  * every selection arm makes events (>= MIN_EVENTS realised deaths / replacements in the reference run);
  * the selection timers are recorded (t_fr_s and its split) from the counter runs.

    python scripts/paper_campaign/validate_backends.py plan                      # one case per line
    python scripts/paper_campaign/validate_backends.py warm --system gateway     # compile (tiny run)
    python scripts/paper_campaign/validate_backends.py case gateway fr images 1.35 1 --threads 1,4,16 --out c.json
    python scripts/paper_campaign/validate_backends.py summarize DIR [--out summary.json]

The PBS wrapper is scripts/paper_campaign/nscc/tasks/phase5_backend_validation.sh (16 dedicated cores per case
process, NUMBA_NUM_THREADS = OMP_NUM_THREADS = 16).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# seeds: the Exp B gateway bitwise-test block 8600-8609 and the preregistered LTA bitwise-test seeds 15400-15409
# (never scored)
SIZES = dict(gateway=dict(N=2048, n_steps=160_000, seed=8602),       # 4 t.u., 1000 opportunities (> CHUNK_OPPS)
             lta=dict(N=1024, n_steps=12_000, seed=15408))           # 2340 opportunities from step 300
if os.environ.get("P5_SMALL") == "1":                                # mechanics smoke only (login node)
    SIZES = dict(gateway=dict(N=64, n_steps=4_000, seed=8602), lta=dict(N=32, n_steps=800, seed=15408))
LTA_EARLY = dict(warmup_steps=200, burn_in_steps=200, fr_start_steps=300)
KERNELS = ("historical", "images")
MIN_EVENTS = 20
THREADS = (1, 4, 16)


def _bench(system):
    import cells
    return cells.benchmarks()[system]


def plan():
    """The case list: every method x kernel at sigma_0 and the widest sigma rung (KDE methods), mult 1."""
    import cells
    rows = []
    for system in ("gateway", "lta"):
        B = _bench(system)
        s0 = float(B["selection_anchor"]["sigma0"])
        smax = float(max(B["sigma_rungs"]))
        for kernel in KERNELS:
            for method in cells.METHODS:
                sigmas = (s0, smax) if method in ("fr", "linear", "laplacian") else (s0,)
                for s in sigmas:
                    rows.append((system, method, kernel, s, 1.0))
    return rows


def case_cfg(system, method, kernel, sigma, mult):
    import cells
    B = _bench(system)
    cfg = dict(B["engine_cfg"])
    cfg.update(cells.dose_knobs(B, method, mult, sigma))
    cfg["kde_kernel"] = kernel
    if system == "lta":
        cfg.update(LTA_EARLY)
        cfg["T_K"] = float(B["T_K"])
    return cfg


def _cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def run_case(system, method, kernel, sigma, mult, threads=THREADS):
    import numpy as np
    cfg = case_cfg(system, method, kernel, sigma, mult)
    sz = SIZES[system]
    N, n, seed = sz["N"], sz["n_steps"], sz["seed"]
    out = dict(system=system, method=method, kde_kernel=kernel, sigma=sigma, mult=mult, N=N, n_steps=n, seed=seed,
               threads=list(threads), cfg=cfg, host=platform.node(), cpu=_cpu_model(),
               cpus=sorted(os.sched_getaffinity(0)), commit=os.environ.get("P5_COMMIT"),
               pbs_job=os.environ.get("PBS_JOBID"), replay=[], counter=[])
    t0 = time.monotonic()
    if system == "gateway":
        from parallel import gateway_parallel as gp
        import gateway_ladder_numba as gl
        sv = np.unique(np.r_[0, gl.budget_save_grid(n)[0]]).astype(np.int64)
        t = time.monotonic()
        ref = gl.run_arm(cfg, method, N, seed, n, sv, diagnostics=False)
        refd = gl.run_arm(cfg, method, N, seed, n, sv, diagnostics=True)
        out["reference_wall_s"] = time.monotonic() - t
        keys = gp.shared_keys(ref)
        out["events"] = dict(realised_deaths=int(ref["fr_deaths_cum"][-1]), kd=int(ref["fr_kd_cum"][-1]),
                             kc=int(ref["fr_kc_cum"][-1]), opportunities=int(ref["fr_opp_cum"][-1]),
                             opportunities_with_death=int(ref["fr_opp_death_cum"][-1]))
        for T in threads:
            par = gp.run_arm_parallel(cfg, method, N, seed, n, sv, threads=T, noise="replay", score_stats=True)
            ok, recs = gp.compare(ref, par, keys)
            ok2, recs2 = gp.compare(refd, par, list(gp.SCORE_STAT_KEYS))
            out["replay"].append(dict(threads=T, identical=bool(ok and ok2),
                                      mismatches=[r for r in recs + recs2 if not r["equal"]],
                                      wall_total_s=par["wall_total_s"]))
        runs = []
        for T in threads:
            r = gp.run_arm_parallel(cfg, method, N, seed, n, sv, threads=T, noise="counter", score_stats=True)
            runs.append(r)
            ok, recs = gp.compare(runs[0], r, gp.science_keys(runs[0]))
            te = json.loads(r["meta"])["timers_extra"]
            out["counter"].append(dict(
                threads=T, identical_to_first=bool(ok), mismatches=[x for x in recs if not x["equal"]],
                realised_deaths=int(r["fr_deaths_cum"][-1]), wall_total_s=r["wall_total_s"],
                t_force_move_s=r["t_force_move_s"], t_abf_s=r["t_abf_s"], t_sync_s=r["t_sync_s"],
                t_fr_s=r["t_fr_s"], t_save_s=r["t_save_s"],
                selection_split={k: te[k] for k in ("t_sel_density_score_s", "t_sel_resample_s", "t_sel_apply_s",
                                                    "t_sel_uniform_draw_s")},
                selection_functions=json.loads(r["meta"])["selection_functions"]))
        out["keys_compared"] = keys + list(gp.SCORE_STAT_KEYS)
    else:
        from parallel import lta_parallel as P
        import lta_ladder_numba as E
        rc = P.resolve(cfg, N, seed, n)
        sv = np.unique(np.r_[0, E.budget_save_grid(n)[0]]).astype(np.int64)
        t = time.monotonic()
        ref = E.run_arm(rc, method, sv)
        refd = E.run_arm(dict(rc, diagnostics=True), method, sv)
        out["reference_wall_s"] = time.monotonic() - t
        score_keys = [k for k in P.SHARED_KEYS if k != "cfg_json"] + list(P.SCORE_STAT_KEYS)
        out["events"] = dict(replacements=int(ref["total_replacement_events"]),
                             opportunities=int(ref["n_fr_opps"]),
                             opportunities_with_event=int(ref["cum_opps_with_event"][-1]))
        for T in threads:
            res = P.run_arm_parallel(cfg, method, N, seed, n, sv, threads=T, noise="replay", score_stats=True)
            bad = P.compare_shared(ref, res) + P.compare_shared(refd, res, score_keys)
            out["replay"].append(dict(threads=T, identical=not bad, mismatches=sorted(set(bad)),
                                      wall_total_s=float(res["wall_total_s"])))
        keys = list(P.SHARED_KEYS) + list(P.SCORE_STAT_KEYS)
        runs = []
        for T in threads:
            r = P.run_arm_parallel(cfg, method, N, seed, n, sv, threads=T, noise="counter", score_stats=True)
            runs.append(r)
            bad = P.compare_shared(runs[0], r, keys)
            m = json.loads(r["meta"])
            out["counter"].append(dict(
                threads=T, identical_to_first=not bad, mismatches=bad,
                realised_deaths=int(r["total_replacement_events"]), wall_total_s=float(r["wall_total_s"]),
                t_force_move_s=float(r["t_force_move_s"]), t_abf_s=float(r["t_abf_s"]),
                t_sync_s=float(r["t_sync_s"]), t_fr_s=float(r["t_fr_s"]), t_save_s=float(r["t_save_s"]),
                selection_split={k: v for k, v in m["selection_timers"].items() if k.startswith("t_")},
                selection_functions=m["selection_functions"]))
        out["keys_compared"] = list(P.SHARED_KEYS) + list(P.SCORE_STAT_KEYS)
    ev = out["events"].get("realised_deaths", out["events"].get("replacements"))
    out["events_ok"] = bool(method == "abf" or ev >= MIN_EVENTS)
    out["replay_identical"] = all(r["identical"] for r in out["replay"])
    out["counter_invariant"] = all(r["identical_to_first"] for r in out["counter"])
    out["passed"] = bool(out["replay_identical"] and out["counter_invariant"] and out["events_ok"])
    out["wall_s"] = time.monotonic() - t0
    return out


def warm(system):
    """Compile the engine and the backend of one system at a tiny size (before the concurrent case processes)."""
    import numpy as np
    if system == "gateway":
        from parallel import gateway_parallel as gp
        import gateway_ladder_numba as gl
        for method in ("fr", "smc"):
            for kernel in KERNELS:
                c = dict(case_cfg("gateway", method, kernel, 0.1, 1.0), fr_interval_t=2.5e-4)
                gl.run_arm(c, method, 16, 1, 200, np.array([200]), diagnostics=False)
                gp.run_arm_parallel(c, method, 16, 1, 200, [200], threads=2, noise="replay")
    else:
        from parallel import lta_parallel as P
        import lta_ladder_numba as E
        for method in ("fr", "smc"):
            c = case_cfg("lta", method, "images", 0.1, 1.0)
            rc = P.resolve(c, 8, 1, 400)
            E.run_arm(rc, method, np.array([400]))
            E.run_arm(dict(rc, diagnostics=True), method, np.array([400]))
            for noise in ("counter", "replay"):
                P.run_arm_parallel(c, method, 8, 1, 400, np.array([400]), threads=2, noise=noise)
    print(f"warm {system} done", flush=True)


def summarize(d, out=None):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "case_*.json"))):
        with open(f) as fh:
            rows.append(json.load(fh))
    lines = []
    for r in rows:
        ev = r["events"].get("realised_deaths", r["events"].get("replacements"))
        lines.append("%-8s %-9s %-10s sigma %-5g replay %s counter %s events %6d opps %5d  %s" % (
            r["system"], r["method"], r["kde_kernel"], r["sigma"],
            "".join("=" if x["identical"] else "X" for x in r["replay"]),
            "".join("=" if x["identical_to_first"] else "X" for x in r["counter"]), ev,
            r["events"]["opportunities"], "PASS" if r["passed"] else "FAIL"))
    expected = len(plan())
    failed = [f"{r['system']}/{r['method']}/{r['kde_kernel']}/{r['sigma']}" for r in rows if not r["passed"]]
    ok = (not failed) and len(rows) == expected
    summ = dict(passed=ok, n_cases=len(rows), expected_cases=expected, failed=failed, threads=list(THREADS),
                min_events=MIN_EVENTS, cases=rows)
    if out:
        with open(out + ".tmp", "w") as fh:
            json.dump(summ, fh, indent=1, sort_keys=True, default=str)
        os.replace(out + ".tmp", out)
    print("\n".join(lines))
    thr = ",".join(map(str, THREADS))
    print(("PHASE5_BACKEND_VALIDATION PASSED: %d/%d cases (gateway + LTA, 5 methods x 2 KDE kernels), replay == "
           "production engine bitwise and counter thread-invariant at threads %s, every selection arm >= %d events"
           % (len(rows), expected, thr, MIN_EVENTS)) if ok else
          ("PHASE5_BACKEND_VALIDATION FAILED: %d/%d cases present, failing: %s" % (len(rows), expected, failed)))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    w = sub.add_parser("warm")
    w.add_argument("--system", choices=("gateway", "lta"), required=True)
    c = sub.add_parser("case")
    c.add_argument("system", choices=("gateway", "lta"))
    c.add_argument("method")
    c.add_argument("kernel", choices=KERNELS)
    c.add_argument("sigma", type=float)
    c.add_argument("mult", type=float)
    c.add_argument("--threads", default=",".join(map(str, THREADS)))
    c.add_argument("--out", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("dir")
    s.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        for r in plan():
            print(" ".join(str(x) for x in r))
        return 0
    if a.cmd == "warm":
        warm(a.system)
        return 0
    if a.cmd == "case":
        thr = tuple(int(x) for x in a.threads.split(","))
        r = run_case(a.system, a.method, a.kernel, a.sigma, a.mult, thr)
        with open(a.out + ".tmp", "w") as fh:
            json.dump(r, fh, indent=1, sort_keys=True, default=str)
        os.replace(a.out + ".tmp", a.out)
        print(json.dumps({k: r[k] for k in ("system", "method", "kde_kernel", "sigma", "replay_identical",
                                            "counter_invariant", "events", "passed", "wall_s")}), flush=True)
        return 0 if r["passed"] else 1
    return 0 if summarize(a.dir, a.out) else 1


if __name__ == "__main__":
    sys.exit(main())
