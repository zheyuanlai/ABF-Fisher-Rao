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


def test_w1_config_is_draft():
    assert X["status"] == "DRAFT"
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
