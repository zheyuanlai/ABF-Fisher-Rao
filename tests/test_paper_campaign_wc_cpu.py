"""Paper campaign CPU wall-clock layer (scripts/paper_campaign/wc_cpu.py; configs/paper_campaign/wallclock_cpu.json).

Login-node sized (no engine run):
  W1  plan sizes of every kind (production and smoke) and their job fields
  W2  seed blocks: disjoint across kinds and systems, from 9940000 on, disjoint from the alanine blocks
  W3  per-seed method order = default_rng(20261213 + seed).permutation; bench repeats in rotated order
  W4  endpoints on synthetic curves: persistent W, censoring (never reached; beyond the wall cap), W_interp,
      force evaluations, Ibar_F^wall against the closed form, Experiment I's Ibar_F
  W5  fastest-implementation tie rule and the allocation rule (ties, censoring, not identifiable)
  W6  default paths: nothing under results/final_campaign, configs/final_campaign or $HOME (caches included)
  W7  knobs: frozen (provisional file from freeze.frozen_table) == Experiment I's builder for 5 arms x 2 systems;
      the provisional file is never written at the calibration's frozen.json
  W8  save grids: union of Experiment I's grid and the expB u-grid; the equality plan reads the pilot records
  W9  run signature: analysis values (thresholds, W*, rules, docs, censoring) never change it; N, n_steps,
      threads, seed, replicate, noise, timeout and implementation do
  W10 W* by rule from the fixed-replica runs (replicate selection, exclusion, floor) and Ibar_F^wall(W*)
  W11 contention: the net rule (own-tick skew cancels, foreign load and SMT siblings count, 'short' < 8 s and never
      contended, the context-switch criterion, unsound telemetry); endpoint windows < 8 s inherit the whole run's
      verdict; a repeat on any window assessed on its own; per-endpoint replicate selection (last one, flagged)
  W12 rescore-endpoints: new thresholds re-scored from the stored e_F / wall arrays (no rerun), the stored arrays
      reproduce the stored endpoints, the analyses refuse records scored with other thresholds
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "paper_campaign"))
import wc_cpu as W  # noqa: E402

X = W.load_config()
M = W.methods(X)


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    p = str(tmp_path_factory.mktemp("wc_cpu") / "provisional_frozen.json")
    W.provisional_frozen(p)
    return p


def test_w1_config_is_frozen():
    assert X["status"] == "frozen"
    assert M == ("abf", "laplacian", "linear", "fr", "smc")


@pytest.mark.parametrize("system", W.SYSTEMS)
def test_w1_plan_sizes(system):
    S = W.scfg(system, X)
    fx = W.plan_fixed(system, X)
    assert len(fx) == 5 * 16
    assert {j["N"] for j in fx} == {S["N_fixed"]} and {j["threads"] for j in fx} == {16}
    assert {j["n_steps"] for j in fx} == {S["n_steps_fixed"]} and {j["noise"] for j in fx} == {"counter"}
    b = W.plan_bench(system, X)
    per_method = sum(1 + sum(1 for t in S["bench"]["threads"] if t <= N) for N in S["bench"]["N"])
    assert len(b) == 5 * per_method * S["bench"]["repeats"] == 720
    assert {j["seed"] for j in b} == set(W.seed_block(system, "bench", X))
    law = W.plan_law(system, X)
    assert len(law) == len(X["law"]["methods"]) * 128
    assert sum(j["half"] == "counter" for j in law) == sum(j["half"] == "production" for j in law)
    assert all(j["impl"] == "serial" for j in law if j["half"] == "production")
    assert all(j["impl"] == "parallel" and j["threads"] == 1 and j["noise"] == "counter"
               for j in law if j["half"] == "counter")
    assert len(W.plan_fixed(system, X, smoke=True)) == 10
    assert len(W.plan_bench(system, X, smoke=True)) == 5 * 2 * 3
    assert len(W.plan_law(system, X, smoke=True)) == len(X["law"]["methods"]) * 4
    keys = [W.job_key(j) for j in fx + b + law]
    assert len(keys) == len(set(keys))


def test_w2_seed_blocks_disjoint():
    seen = {}
    for s in W.SYSTEMS:
        for name in W.scfg(s, X)["seeds"]:
            for seed in W.seed_block(s, name, X):
                assert seed >= 9940000
                assert seed not in seen, (s, name, seed, seen.get(seed))
                seen[seed] = (s, name)
    ala = json.load(open(os.path.join(ROOT, "configs", "paper_campaign", "wallclock_alanine.json")))["seeds"]
    alanine = {x for lo, hi in ala.values() for x in range(lo, hi + 1)}
    assert alanine and not alanine & set(seen)
    assert len(W.seed_block("gateway", "fixed", X)) == 16 and len(W.seed_block("lta", "confirm", X)) == 32
    assert len(W.seed_block("gateway", "law_counter", X)) == 64 == len(W.seed_block("lta", "law_production", X))
    assert len(W.seed_block("lta", "pilot", X)) == 8


@pytest.mark.parametrize("system", W.SYSTEMS)
def test_w3_order_rotation(system):
    fx = W.plan_fixed(system, X)
    orders = {}
    for j in fx:
        orders.setdefault(j["seed"], []).append(j["method"])
    for seed, ms in orders.items():
        perm = np.random.default_rng(20261213 + seed).permutation(5)
        assert ms == [M[i] for i in perm]
    assert len({tuple(v) for v in orders.values()}) > 1
    rot = W.rotated_order(list("abcdef"), 3)
    assert [x for r, x in rot if r == 0] == list("abcdef")
    assert [x for r, x in rot if r == 1] == list("cdefab")
    assert [x for r, x in rot if r == 2] == list("efabcd")


def test_w4_endpoints_synthetic():
    wall = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    step = np.array([100, 200, 300, 400, 500])
    e = np.array([0.5, 0.05, 0.2, 0.01, 0.004])           # dips below 0.1 at save 1, persistently from save 3 on
    thr = dict(loose=0.1, mid=0.005, strict=0.001)
    ep = W.endpoints(e, wall, step, 10, thr, e_flat=1.0, W_star=4.5)
    assert ep["W_loose"] == 4.0 and ep["idx_loose"] == 3 and ep["step_loose"] == 400
    assert ep["force_evals_loose"] == 10 * 400
    assert ep["W_mid"] == 5.0 and not ep["censored_mid"]
    assert math.isinf(ep["W_strict"]) and ep["censored_strict"] and math.isinf(ep["force_evals_strict"])
    # log-linear crossing between save 2 (0.2) and save 3 (0.01) at 0.1: w = 3 + log(2) / log(20)
    assert ep["W_loose_interp"] == pytest.approx(3.0 + math.log(2.0) / math.log(20.0))
    # Ibar_F^wall: step function, e_flat on [0, 1), then each save's error until the next stamp
    expect = (1.0 * 1 + 0.5 * 1 + 0.05 * 1 + 0.2 * 1 + 0.01 * 0.5) / 4.5
    assert ep["Ibar_F_wall"] == pytest.approx(expect, rel=1e-14)
    assert ep["final_e_F"] == 0.004 and ep["completion_wall_s"] == 5.0
    cap = W.endpoints(e, wall, step, 10, thr, e_flat=1.0, W_censor=4.5)
    assert cap["W_loose"] == 4.0 and math.isinf(cap["W_mid"]) and cap["W_mid_uncensored_by_cap"] == 5.0
    # Experiment I's Ibar_F over the subset of the grid (trapezoid in t = step h over [t0, T])
    ex = W.endpoints(e, wall, step, 10, thr, 1.0, exp1=([100, 300, 500], step * 0.01, 1.0, 5.0))
    t, ee = np.array([1.0, 3.0, 5.0]), np.array([0.5, 0.2, 0.004])
    assert ex["Ibar_F_exp1"] == pytest.approx(float(np.trapezoid(ee, t) / 4.0)) and ex["n_exp1_saves"] == 3


def test_w5_fastest_and_allocation():
    rows = [("serial", 1, 1.00), ("parallel", 1, 1.02), ("parallel", 4, 0.50), ("parallel", 8, 0.49)]
    assert W.fastest(rows)[:2] == ("parallel", 4)                  # 8 threads within 3 %: fewer cores win
    assert W.fastest([("serial", 1, 1.0), ("parallel", 1, 1.02)])[0] == "serial"
    inf = math.inf
    per = {16: dict(W_mid=[5.0, 6.0, 7.0, inf], fe_mid=[1, 1, 1, inf]),
           64: dict(W_mid=[5.1, 6.1, 7.1, 8.0], fe_mid=[2, 2, 2, 2]),
           256: dict(W_mid=[3.0, inf, inf, inf], fe_mid=[1, inf, inf, inf])}
    N, info = W.choose_N(per)
    assert N == 64 and info["identifiable"] and info["tied"] == [16, 64]   # tied medians: more seeds reach mid
    per2 = {16: dict(W_mid=[inf, inf, 3.0, inf], W_loose=[1, 2, 3, 4]),
            64: dict(W_mid=[inf, 2.0, 3.0, inf], W_loose=[5, 6, 7, 8])}
    N2, info2 = W.choose_N(per2)
    assert N2 == 64 and not info2["identifiable"] and info2["flag"] == "not identifiable at mid"
    r = W.boot_ratio([1.0, 1.1, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], n_boot=200)
    assert r["ratio"] == pytest.approx(1.0) and r["lo"] <= 1.0 <= r["hi"]


def test_w6_default_paths_outside_forbidden(tmp_path):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("WC_CPU_") and k not in ("GW_PARALLEL_BUILD_DIR", "NUMBA_CACHE_DIR", "XDG_CACHE_HOME")}
    code = ("import json, sys, os; sys.path.insert(0, %r); import wc_cpu as W; "
            "j = W.plan_fixed('gateway')[0]; "
            "print(json.dumps(dict(out=W.OUT_ROOT, frozen=W.FROZEN, cache=W.CACHE_DIR, pilot=W.PILOT_ROOT, "
            "gw=os.environ['GW_PARALLEL_BUILD_DIR'], numba=os.environ['NUMBA_CACHE_DIR'], "
            "run=W.job_paths(j)['npz'])))" % os.path.join(ROOT, "scripts", "paper_campaign"))
    for extra in ({}, {"XDG_CACHE_HOME": os.path.expanduser("~/.cache")},
                  {"GW_PARALLEL_BUILD_DIR": os.path.expanduser("~/.cache/final_campaign_build")}):
        out = subprocess.run([sys.executable, "-c", code], env=dict(env, **extra), capture_output=True, text=True,
                             check=True, timeout=120)
        paths = json.loads(out.stdout.strip().splitlines()[-1])
        home = os.path.realpath(os.path.expanduser("~"))
        for k, p in paths.items():
            rp = os.path.realpath(p)
            assert not (rp == home or rp.startswith(home + os.sep)), (k, p)
            for bad in (("results", "final_campaign"), ("configs", "final_campaign")):
                assert os.path.join(ROOT, *bad) not in rp, (k, p)
        assert paths["out"] == os.path.join(ROOT, "results", "paper_campaign", "wallclock", "cpu")
        assert paths["frozen"] == os.path.join(ROOT, "results", "paper_campaign", "calibration", "frozen.json")
    # explicit ledger / registry defaults live under the run root
    assert W.job_paths(W.plan_fixed("lta")[0], str(tmp_path))["json"].startswith(str(tmp_path))


@pytest.mark.parametrize("system", W.SYSTEMS)
def test_w7_knobs_equal_experiment1(system, frozen):
    assert W.knob_check(system, frozen, X) == []
    for m in M:
        cfg = W.engine_cfg(system, m, frozen)
        import cells
        import make_jobs
        mult, sigma = next((mu, s) for mm, mu, s in make_jobs.frozen_cells(system) if mm == m)
        want = cells.build(dict(bench=system, method=m, seed=0, mult=mult, sigma=sigma))[0]
        assert cfg == want, (system, m)


def test_w7_provisional_never_at_calibration_path():
    with pytest.raises(W.WCError):
        W.provisional_frozen(W.CAL_FROZEN)


@pytest.mark.parametrize("system", W.SYSTEMS)
def test_w8_grids(system):
    S = W.scfg(system, X)
    n = S["n_steps_fixed"]
    g = W.union_grid(system, n)
    assert np.all(np.isin(W.exp1_grid(system, n), g)) and np.all(np.isin(W.C.expb_save_grid(n)[0], g))
    assert g[-1] == n and np.all(np.diff(g) > 0)
    nb = W.bench_n_steps(system, 64, X)
    gb = W.union_grid(system, nb, S["bench"]["n_pre"])
    if S["bench"]["n_pre"]:
        assert S["bench"]["n_pre"] in gb


@pytest.mark.parametrize("system", W.SYSTEMS)
def test_w8_equal_plan_reads_pilot_records(system, frozen):
    seed = W.scfg(system, X)["equal_check"]["seed"]
    need = [os.path.join(W.PILOT_ROOT, system, W.pilot_cell(system, m)[0], f"s{seed}.npz") for m in M if m != "smc"]
    if not all(os.path.exists(p) for p in need):
        pytest.skip("pilot npz not in this tree (set WC_CPU_PILOT_ROOT)")
    rep, ref = W.plan_equal(system, X, frozen)
    assert [j["method"] for j in rep] == list(M) and [j["method"] for j in ref] == ["smc"]
    assert all(j["noise"] == "replay" and j["impl"] == "parallel" for j in rep)
    for j, p in zip(rep, need):
        with np.load(p) as z:
            assert np.array_equal(W.job_grid(j), z["save_step"])


# ---------------------------------------------------------------------------------------------------- W9 signature
def _analysis_edited_config():
    import copy
    X2 = copy.deepcopy(X)
    for s in W.SYSTEMS:
        S2 = X2["systems"][s]
        S2["thresholds"] = {k: 3.0 * v for k, v in S2["thresholds"].items()}
        S2["W_star_s"] = 123.0
        S2["W_star_rule"] = "edited"
        S2["W_star_doc"] = "edited"
    X2["allocation_rule"]["tie"] = "edited"
    X2["law"]["margin"] = 0.5
    X2["law"]["rule"] = "edited"
    X2["contention"]["rule"] = "edited"
    X2["_status"] = "edited"
    return X2


@pytest.mark.parametrize("system", W.SYSTEMS)
def test_w9_signature_ignores_analysis_values(system, frozen):
    X2 = _analysis_edited_config()
    jobs = W.plan_fixed(system, X) + W.plan_bench(system, X, smoke=True) + W.plan_law(system, X, smoke=True)
    jobs2 = W.plan_fixed(system, X2) + W.plan_bench(system, X2, smoke=True) + W.plan_law(system, X2, smoke=True)
    assert jobs == jobs2
    for j, j2 in zip(jobs, jobs2):
        assert W.job_signature(j, frozen, X) == W.job_signature(j2, frozen, X2)
    inputs = json.dumps(W.signature_inputs(jobs[0], frozen), default=str)
    assert "wallclock_cpu.json" not in inputs and "thresholds" not in inputs and "W_star" not in inputs
    for name in ("endpoints", "score_run", "finalize", "net_contention", "pick_replicate", "w_star",
                 "decide_allocation", "summarize_bench", "law_summary", "rescore_contention"):
        assert name not in W.RUN_PATH
    j = jobs[0]
    assert W.job_signature(dict(j, W_censor_s=1.0), frozen) == W.job_signature(dict(j, W_censor_s=2.0), frozen)


@pytest.mark.parametrize("system", W.SYSTEMS)
def test_w9_signature_changes_with_the_run(system, frozen):
    j = W.plan_fixed(system, X)[0]
    base = W.job_signature(j, frozen)
    for change in (dict(n_steps=j["n_steps"] + 1600), dict(N=j["N"] // 2), dict(threads=8), dict(seed=j["seed"] + 1),
                   dict(replicate=1), dict(noise="replay"), dict(timeout_s=1.0), dict(impl="serial")):
        assert W.job_signature(dict(j, **change), frozen) != base, change


# ---------------------------------------------------------------------------------------------------- W10 W* by rule
def _rec(out, system, method, seed, wall, status="uncontended", replicate=0, N=None, n_steps=None):
    S = X["systems"][system]
    N = int(S["N_fixed"]) if N is None else N
    n_steps = int(S["n_steps_fixed"]) if n_steps is None else n_steps
    job = W.make_job("fixed", system, method, N, seed, n_steps, "parallel", 16, "counter")
    job["replicate"] = replicate
    p = W.job_paths(job, out)
    os.makedirs(os.path.dirname(p["json"]), exist_ok=True)
    rec = dict(status="complete", key=W.job_key(job), job=job, system=system, method=method, N=N, seed=seed,
               endpoints=dict(completion_wall_s=wall), contention_status=dict(whole_run=status),
               hardware=dict(cpu_model="test cpu"))
    W.C.write_json(p["json"], rec)
    np.savez(p["ef"], e_F=np.array([1.0, 0.5, 0.25]), wall_s_at_save=np.array([1.0, 2.0, wall]),
             save_step=np.array([1, 2, 3]))


def test_w10_w_star_rule(tmp_path):
    out = str(tmp_path / "complete")
    seeds = W.seed_block("gateway", "fixed", X)
    rng = np.random.default_rng(1)
    base = {"abf": 30.0, "laplacian": 30.9, "linear": 31.5, "fr": 31.6, "smc": 30.3}
    walls = {m: {s: float(b + rng.normal(0.0, 0.2)) for s in seeds} for m, b in base.items()}
    for m, ws in walls.items():
        for s, w in ws.items():
            _rec(out, "gateway", m, s, w)
    # a contended first replicate is replaced by its first acceptable repeat ('short' is acceptable) ...
    _rec(out, "gateway", "abf", seeds[0], 10.0, status="contended")
    _rec(out, "gateway", "abf", seeds[0], 29.1, status="short", replicate=1)
    walls["abf"][seeds[0]] = 29.1
    # ... and a seed without an acceptable replicate keeps its LAST replicate, flagged and counted (never dropped)
    _rec(out, "gateway", "abf", seeds[1], 5.0, status="contended")
    _rec(out, "gateway", "abf", seeds[1], 5.5, status="unknown", replicate=1)
    walls["abf"][seeds[1]] = 5.5
    s = W.w_star("gateway", out, X, e_flat=2.0)
    assert "problem" not in s, s.get("problem")
    med = {m: float(np.median(list(v.values()))) for m, v in walls.items()}
    a = s["arms"]["abf"]
    assert a["n"] == 16 and a["flagged"] == [seeds[1]] and s["flagged_seeds"] == 1
    assert a["replicates"][a["seeds"].index(seeds[0])] == 1 and a["replicates"][a["seeds"].index(seeds[1])] == 1
    assert s["W_star_s"] == math.floor(min(med.values())) and s["argmin_arm"] == min(med, key=med.get)
    assert os.path.exists(os.path.join(out, "gateway", "fixed", "w_star.json"))
    r = next(x for x in s["runs"] if x["method"] == "fr" and x["seed"] == seeds[2])
    Ws = s["W_star_s"]                                   # e = 2 on [0, 1), 1 on [1, 2), 0.5 on [2, wall), 0.25 after
    expect = (2.0 * 1 + 1.0 * 1 + 0.5 * (Ws - 2.0)) / Ws
    assert r["Ibar_F_wall"] == pytest.approx(expect, rel=1e-12) and r["W_star_covered"]
    # an incomplete set (3 seeds, a short horizon) is flagged but the value is kept; a missing arm leaves W* undefined
    out2 = str(tmp_path / "partial")
    for m in base:
        for s_ in seeds[:3]:
            _rec(out2, "gateway", m, s_, 3.0, n_steps=1000)
    s2 = W.w_star("gateway", out2, X, e_flat=2.0, write=False)
    assert "3 of 16 seeds" in s2["problem"] and "n_steps 1000" in s2["problem"] and s2["W_star_s"] == 3.0
    _rec(out2, "lta", "abf", 1, 40.0)
    assert "W* undefined" in W.w_star("lta", out2, X, e_flat=2.0, write=False)["problem"]


def test_w10_analyses_refuse_other_thresholds():
    thr = W.thresholds("gateway", X)
    ok = dict(key="a", endpoints=dict(thresholds=dict(thr)))
    W.check_scored_thresholds([ok], "gateway", X)
    for bad in (dict(key="b", endpoints=dict(thresholds=dict(thr, mid=thr["mid"] * 2))), dict(key="c", endpoints={})):
        with pytest.raises(W.WCError):
            W.check_scored_thresholds([ok, bad], "gateway", X)


# ---------------------------------------------------------------------------------------------------- W11 contention
def _tel(n=10, own0=None, dv=0.0, t_start=1000.0):
    cores = list(range(16))
    cpus = cores + [c + 128 for c in cores]
    t = t_start + np.arange(1, n + 1, dtype=float)
    busy = np.zeros((n, 32))
    busy[:, :16] = 100.0
    own = busy.copy()
    if own0 is not None:
        own[:, 0] = own0
    return dict(t=t, tp=t - 1.0, busy=busy, own=own, tot=np.full((n, 32), 100.0), dv=np.full(n, dv),
                init=np.zeros(n, dtype=np.int64), x=np.zeros(n, dtype=np.int64), pid=np.full(n, 7, dtype=np.int64),
                cpus=cpus, cores=cores)


def test_w11_net_contention_rule():
    t0 = 1000.0
    # own-tick skew between adjacent intervals (own 130 / 70 on the main thread's core): expB flags it, net cancels it
    skew = _tel(own0=np.tile([130.0, 70.0], 5))
    v, eb = W.net_contention(skew, t0, 10.0, 16, pid=7)
    assert eb["status"] == "contended" and eb["max_foreign_busy"] > 0.10
    assert v["status"] == "uncontended" and v["net_foreign_busy"] == pytest.approx(0.0) and not v["contended"]
    # real foreign load (20 % of core 0 every interval): contended under both
    foreign = _tel(own0=np.full(10, 80.0))
    v, eb = W.net_contention(foreign, t0, 10.0, 16, pid=7)
    assert v["status"] == "contended" and v["net_foreign_busy_lower"] == pytest.approx(0.2) and v["worst_cpu"] == 0
    assert eb["status"] == "contended"
    # foreign load on an SMT sibling of a run core counts
    sib = _tel()
    sib["busy"][:, 16] = 20.0
    assert W.net_contention(sib, t0, 10.0, 16, pid=7)[0]["status"] == "contended"
    # a window < 8 s is 'short' (not assessable), even with foreign load; not a reason to repeat
    assert W.MIN_ASSESS_S == X["contention"]["min_window_s"] == 8.0
    v, _ = W.net_contention(foreign, t0, 7.5, 16, pid=7)
    assert v["status"] == "short" and not v["contended"] and "short" in W.ACCEPT
    # ... and never contended: a context-switch rate above the threshold is only recorded in its reasons
    v, _ = W.net_contention(_tel(dv=200.0), t0, 3.0, 16, pid=7)
    assert v["status"] == "short" and any("involuntary" in r for r in v["reasons"])
    v, _ = W.net_contention(_tel(dv=200.0), t0, 9.0, 16, pid=7)
    assert v["status"] == "contended"
    # telemetry not covering the window: unknown
    v, _ = W.net_contention(skew, t0, 20.0, 16, pid=7)
    assert v["status"] == "unknown" and v["contended"]


def test_w11_pick_replicate():
    def r(rep, **cs):
        return dict(job=dict(replicate=rep), contention_status=cs)
    a, b = r(0, whole_run="contended", W_mid="contended"), r(1, whole_run="uncontended", W_mid="short")
    assert W.pick_replicate([b, a])[0] is b
    assert W.pick_replicate([a, b], "W_mid") == (b, "short", False)
    c = r(0, whole_run="short", W_loose="contended")
    assert W.pick_replicate([c]) == (c, "short", False)
    assert W.pick_replicate([c], "W_loose") == (c, "contended", True)
    x, y, z = r(0, whole_run="contended"), r(1, whole_run="unknown"), r(2, whole_run="contended")
    assert W.pick_replicate([z, x, y]) == (z, "contended", True)          # none acceptable: the last, flagged


def _wrec(wall_total, W_loose, W_mid, W_strict=math.inf, t0=1000.0):
    rec = dict(t0_epoch=t0, threads=16, pid=7, wall_total_s=wall_total)
    return rec, dict(W_loose=W_loose, W_mid=W_mid, W_strict=W_strict)


def test_w11_endpoint_windows_and_repeat_trigger():
    clean = _tel(n=40)
    rec, ep = _wrec(30.0, 5.0, 12.0)
    cont, cont_b = W.window_verdicts(clean, rec, ep, 8.0)
    assert {k: v["source"] for k, v in cont.items()} == dict(whole_run="own", W_loose="inherited", W_mid="own",
                                                             W_strict="own")
    assert all(v["status"] == "uncontended" for v in cont.values()) and set(cont_b) == set(cont)
    assert cont["W_strict"]["window_s"] == 30.0 and cont["W_loose"]["own_status"] == "short"
    assert not W.needs_repeat(dict(rec, contention=cont))
    # foreign load late in the run: whole run contended; the short loose window inherits it; mid (first 12 s) is clean
    late = _tel(n=40, own0=np.array([100.0] * 20 + [60.0] * 20))
    cont, _ = W.window_verdicts(late, rec, ep, 8.0)
    assert cont["whole_run"]["status"] == "contended" and cont["W_loose"]["status"] == "contended"
    assert cont["W_loose"]["source"] == "inherited" and cont["W_mid"]["status"] == "uncontended"
    assert W.needs_repeat(dict(rec, contention=cont))
    # foreign load early: the whole run stays under 0.10 (270 / 3000) but the 9-s mid window (270 / 900) is
    # contended: any window assessed on its own triggers the repeat
    early = _tel(n=40, own0=np.array([70.0] * 9 + [100.0] * 31))
    rec9, ep9 = _wrec(30.0, 5.0, 9.0)
    cont, _ = W.window_verdicts(early, rec9, ep9, 8.0)
    assert cont["whole_run"]["status"] == "uncontended" and cont["W_mid"]["status"] == "contended"
    assert cont["W_loose"]["status"] == "uncontended"                     # inherits the whole run's verdict
    assert W.needs_repeat(dict(rec9, contention=cont))
    # a whole run shorter than 8 s: every window short, never repeated, even with foreign load
    rec6, ep6 = _wrec(6.0, 2.0, math.inf)
    cont, _ = W.window_verdicts(_tel(n=10, own0=np.full(10, 50.0)), rec6, ep6, 8.0)
    assert all(v["status"] == "short" and v["source"] == "short" for v in cont.values())
    assert not W.needs_repeat(dict(rec6, contention=cont))


def test_w12_rescore_endpoints(tmp_path):
    import copy
    out = str(tmp_path)
    e = np.array([1.0, 0.5, 0.2, 0.05, 0.01])
    wall, step = np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.array([10, 20, 30, 40, 50], dtype=np.int64)
    job = W.make_job("pilot", "gateway", "fr", 64, 9941200, 50, "parallel", 4, "counter", W_censor_s=60.0)
    p = W.job_paths(job, out)
    os.makedirs(os.path.dirname(p["json"]), exist_ok=True)
    thr = W.thresholds("gateway", X)
    ep = W.endpoints(e, wall, step, 64, thr, 2.0, None, None, 60.0, None)
    ep.update(thresholds=thr, Ibar_F_exp1=0.123)
    W.C.write_json(p["json"], dict(status="complete", key=W.job_key(job), job=job, impl="parallel", N=64,
                                   mode="packed", endpoints=ep))
    np.savez(p["ef"], e_F=e, wall_s_at_save=wall, save_step=step, n_force_evals_at_save=np.zeros(0))
    assert math.isinf(ep["W_mid"])                                       # 0.01 > mid 0.0055: never reached
    # the same thresholds: nothing to do; forced, the stored arrays reproduce the stored endpoints exactly
    assert W.rescore_endpoints("gateway", "pilot", out, X)["unchanged"] == 1
    assert W.rescore_endpoints("gateway", "pilot", out, X, write=False, force=True)["endpoints_identical"] == 1
    # new thresholds: re-scored from the stored arrays, threshold-independent keys kept, history recorded
    X2 = copy.deepcopy(X)
    X2["systems"]["gateway"]["thresholds"]["mid"] = 0.06
    with pytest.raises(W.WCError):
        W.check_scored_thresholds([W.C.read_json(p["json"])], "gateway", X2)
    res = W.rescore_endpoints("gateway", "pilot", out, X2)
    r = W.C.read_json(p["json"])
    assert res["rescored"] == 1 and r["endpoints"]["W_mid"] == 4.0 and r["endpoints"]["Ibar_F_exp1"] == 0.123
    assert r["endpoints"]["thresholds"]["mid"] == 0.06 and r["rescored"][0]["old_thresholds"] == thr
    W.check_scored_thresholds([r], "gateway", X2)


# ------------------------------------------------------------------------------------------------ W13 speed-up
def _speedup_brute(a, b, n_boot=10_000, seed=20261213):
    """Reference: the same draws, one resample at a time with quantile_inf."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = np.random.default_rng(seed).integers(0, a.size, (n_boot, a.size))
    out = []
    for row in idx:
        ma, mb = W.quantile_inf(a[row], 50), W.quantile_inf(b[row], 50)
        out.append(math.nan if math.isinf(ma) and math.isinf(mb) else
                   math.inf if math.isinf(ma) else 0.0 if math.isinf(mb) else ma / mb)
    return np.array(out)


def test_w13_speedup_paired():
    rng = np.random.default_rng(5)
    b = rng.uniform(10.0, 30.0, 32)
    a = b * rng.uniform(0.5, 0.9, 32)
    s = W.speedup_paired(a, b)
    r = _speedup_brute(a, b)
    assert s["ratio"] == pytest.approx(np.median(a) / np.median(b), rel=1e-14)
    assert s["lo"] == pytest.approx(np.percentile(r, 2.5), rel=1e-12)
    assert s["hi"] == pytest.approx(np.percentile(r, 97.5), rel=1e-12)
    assert s["n_seeds"] == 32 and s["n_boot"] == 10_000 and s["boot_seed"] == 20261213
    # paired: W_M = 2 W_ref seed by seed -> every resample gives exactly 2 (an unpaired bootstrap would spread)
    t = W.speedup_paired(2.0 * b, b)
    assert t["ratio"] == pytest.approx(2.0) and t["lo"] == pytest.approx(2.0) and t["hi"] == pytest.approx(2.0)
    # censoring: kept as +inf, never dropped; the medians and every resample follow quantile_inf
    a2 = a.copy()
    a2[:10] = np.inf
    s2 = W.speedup_paired(a2, b)
    r2 = _speedup_brute(a2, b)
    assert s2["reached_M"] == 22 and s2["median_M"] == W.quantile_inf(a2, 50)
    assert s2["ratio"] == pytest.approx(W.quantile_inf(a2, 50) / np.median(b))
    assert s2["frac_resamples_M_inf"] == pytest.approx(np.mean(np.isinf(r2)))
    hi = W.quantile_inf(r2, 97.5)
    assert (s2["hi"] is None) == math.isinf(hi) and (s2["hi"] is None or s2["hi"] == pytest.approx(hi))
    # M censored on more than half the seeds: point +inf, upper bound not identifiable
    a3 = a.copy()
    a3[:20] = np.inf
    s3 = W.speedup_paired(a3, b)
    assert s3["ratio"] == math.inf and s3["hi"] is None
    # the reference censored on more than half: point 0, lower bound not identifiable
    b4 = b.copy()
    b4[:20] = np.inf
    s4 = W.speedup_paired(a, b4)
    assert s4["ratio"] == 0.0 and s4["lo"] is None
    # both censored on more than half: nothing identifiable
    s5 = W.speedup_paired(a3, b4)
    assert s5["ratio"] is None and s5["lo"] is None and s5["hi"] is None and s5["n_resamples_not_identifiable"] > 0
    with pytest.raises(W.WCError):
        W.speedup_paired(a[:5], b[:4])
    with pytest.raises(W.WCError):
        W.speedup_paired(np.r_[a[:4], np.nan], b[:5])


def _crec(out, system, method, seed, N, n_steps, role, Ws, W_censor=None, replicate=0, status="uncontended"):
    job = W.make_job("confirm", system, method, N, seed, n_steps, "parallel", 16, "counter", role=role,
                     W_censor_s=W_censor)
    job["config"] += f"_{role}"
    job["replicate"] = replicate
    p = W.job_paths(job, out)
    os.makedirs(os.path.dirname(p["json"]), exist_ok=True)
    thr = W.thresholds(system, X)
    ep = dict(thresholds=thr, e_flat=2.0, Ibar_F_exp1=0.1, completion_wall_s=max(Ws) + 1.0)
    for n, w in zip(thr, Ws):
        cens = math.isinf(w) or (W_censor is not None and w > W_censor)
        ep.update({f"W_{n}": math.inf if cens else w, f"W_{n}_interp": math.inf if cens else w,
                   f"force_evals_{n}": math.inf if cens else 1.0})
    rec = dict(status="complete", key=W.job_key(job), job=job, system=system, method=method, N=N, seed=seed,
               endpoints=ep, contention_status={"whole_run": status, **{f"W_{n}": status for n in thr}},
               hardware=dict(cpu_model="test cpu"))
    W.C.write_json(p["json"], rec)
    # e_F crosses every threshold of the system at the stored walls (for the uncapped re-score of a dual-role run)
    walls = sorted(w for w in Ws if math.isfinite(w))
    e = [2.0] + [v * 0.99 for v in thr.values()][:len(walls)]
    np.savez(p["ef"], e_F=np.array(e), wall_s_at_save=np.array([0.5] + walls), save_step=np.arange(1, len(e) + 1))


def test_w13_summarize_confirm(tmp_path):
    out = str(tmp_path)
    sysn = "gateway"
    S = X["systems"][sysn]
    seeds = W.seed_block(sysn, "confirm", X)
    rng = np.random.default_rng(3)
    for m in M:
        for s in seeds:
            f = 1.0 if m == "abf" else 0.7
            w = sorted(rng.uniform(5.0, 25.0, 3) * f)
            # chosen arm at N 256 (censored at the 60 s cap) and the fixed arm; FR's chosen arm IS the fixed arm
            if m == "fr":
                _crec(out, sysn, m, s, S["N_fixed"], S["n_steps_fixed"], "chosen", w, W_censor=60.0)
            else:
                _crec(out, sysn, m, s, 256, 5000, "chosen", w, W_censor=60.0)
                _crec(out, sysn, m, s, S["N_fixed"], S["n_steps_fixed"], "fixed", w)
    # a dual-role run crossing strict after the 60 s cap: censored in the chosen view, 70 s in the fixed view
    _crec(out, sysn, "fr", seeds[0], S["N_fixed"], S["n_steps_fixed"], "chosen", [30.0, 50.0, 70.0], W_censor=60.0)
    rec = W.C.read_json(W.job_paths(next(r["job"] for r in W.load_records(sysn, "confirm", out)
                                         if r["method"] == "fr" and r["seed"] == seeds[0]), out)["json"])
    assert W.num(rec["endpoints"]["W_strict"]) == math.inf
    fv = W._fixed_view_cpu(rec, out, X)
    assert fv["W_strict"] == 70.0 and fv["W_mid"] == 50.0 and fv["W_censor_s"] is None
    s = W.summarize_confirm(sysn, out, X)
    assert s["arms"]["fr"]["chosen"]["W_strict"]["reached"] == 31 and s["arms"]["fr"]["fixed"]["W_strict"]["reached"] == 32
    for view in ("chosen", "fixed"):
        assert s["arms"]["fr"][view]["n"] == 32 and not s["arms"]["fr"][view]["missing"]
        for m in M[1:]:
            for n in W.thresholds(sysn, X):
                v = s["speedup"][view][m][n]
                assert v["n_seeds"] == 32 and v["ratio"] < 1.0 and v["hi"] is not None
    # a missing seed leaves the speed-ups of that arm incomplete, unless declared failed (+inf)
    os.remove(W.job_paths(dict(W.make_job("confirm", sysn, "linear", 256, seeds[0], 5000, "parallel", 16, "counter",
                                          role="chosen", W_censor_s=60.0),
                               config=W.config_name("linear", 256, "parallel", 16) + "_chosen"), out)["json"])
    s2 = W.summarize_confirm(sysn, out, X, write=False)
    assert s2["speedup"]["chosen"]["linear"]["mid"] == {"status": "incomplete"}
    assert s2["arms"]["linear"]["chosen"]["missing"] == [seeds[0]]
    W.C.write_json(os.path.join(out, sysn, "confirm", "failures.json"), {"linear": [seeds[0]]})
    s3 = W.summarize_confirm(sysn, out, X, write=False)
    v = s3["speedup"]["chosen"]["linear"]["mid"]
    assert v["n_seeds"] == 32 and v["reached_M"] == 31
