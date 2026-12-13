"""Tests of the alanine wall-clock layer (scripts/paper_campaign/wc_alanine.py, option (b)); login node, no GPU.

A1 pilot plan     A2 seed blocks     A3 confirmation plan (shared run)     A4 endpoints and the cap prefix
A5 shared scoring A6 allocation rule (wc_cpu.choose_N; all-censored)        A7 W* rule and its guard
A8 signature      A9 the timed child never imports wc_cpu / expB            A10 cost and job sizing
A11 scorer (uniform weight) vs the campaign's     A12 persistent index, Ibar_F     A13 rescore     A14 runner reserve
"""
import copy
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "paper_campaign"))
import wc_alanine as W  # noqa: E402

AC = W.AC
X0 = W.load_config()


def X():
    return copy.deepcopy(X0)


# ------------------------------------------------------------------------------------------------ helpers
def curve(W_reach, level=0.3, cap=480.0, dt=4.0, step_per_save=1000, extra=1):
    """Synthetic save series: wall every dt s up to the first save past cap; e = 2.0 before W_reach, `level` after."""
    n = int(cap // dt) + 1 + extra
    wall = np.arange(n) * dt + 0.5
    step = np.arange(n, dtype=np.int64) * step_per_save
    e = np.where(wall >= W_reach, level, 2.0)
    return e, wall, step


def write_rec(job, out_root, e, wall, step, X_, events=10, truncated=False, steps_done=None, host="hostA",
              foreign=0.0):
    p = W.job_paths(job, out_root)
    os.makedirs(os.path.dirname(p["json"]), exist_ok=True)
    np.savez(p["npz"], save_step=step, wall_s_at_save=wall, e_F=e, e_F_u=e)
    rec = dict(status="complete", signature=W.job_signature(job), job=job, key=W.job_key(job), arm=job["method"],
               role=job["role"], N=job["N"], seed=job["seed"], n_steps=job["n_steps"],
               steps_done=job["n_steps"] if steps_done is None else steps_done, truncated=truncated, dt_ps=0.001,
               e_flat=10.0, start_overhead_s=3.0, init_wall_s=20.0, total_events=events, c_ss_ms_per_step=3.3,
               c_ss_us_per_walker_step=1.0, T_done_ps=float(step[-1]) * 0.001, host=host, wall_total_s=float(wall[-1]),
               hardware=dict(gpu="NVIDIA A100-SXM4-40GB", gpu_uuid="GPU-test", cpu_model="AMD EPYC 7713 64-Core Processor"),
               covariates=dict(host=dict(foreign_busy_frac=foreign), gpu=dict(foreign_pids=[])))
    rec.update(W.score_record(rec, dict(save_step=step, wall_s_at_save=wall, e_F=e, e_F_u=e), X_))
    AC.jdump(rec, p["json"])
    return rec


# ------------------------------------------------------------------------------------------------ A1, A2
def test_A1_pilot_plan():
    x = X()
    parts = W.plan_pilot(x)
    P = x["pilot"]
    seeds = W.seed_block("pilot", x)
    assert len(seeds) == 4 and len(parts) == 8
    runs = [j for js in parts.values() for j in js if j["kind"] == "pilot"]
    assert len(runs) == 6 * 4 * 4
    for j in runs:
        assert j["n_steps"] == P["B_walker_steps"] // j["N"] and j["N"] * j["n_steps"] == 2048 * 100000
        assert j["wall_cap_s"] == P["W_cap_s"] == j["W_censor_s"] == 480.0 and j["save_every"] == 1000
        assert j["role"] == "pilot" and j["stage"] == "main"
    for arm in W.SELECTION_ARMS:                    # the uniform-marginal rule
        assert W.engine_method(arm).endswith("_uniform")
    assert W.engine_method("abf") == W.engine_method("abf_w10") == "abf"
    # parts: disjoint (N, seed) initial ensembles, each part's inits precede its runs, order rotated per seed
    inits = [(j["N"], j["seed"]) for js in parts.values() for j in js if j["kind"] == "init"]
    assert len(inits) == len(set(inits)) == 16
    for name, js in parts.items():
        built = set()
        for j in js:
            if j["kind"] == "init":
                built.add((j["N"], j["seed"]))
            else:
                assert (j["N"], j["seed"]) in built
    s = seeds[0]
    cells = [(a, N) for N in P["N"] for a in W.ARMS]
    order = list(np.random.default_rng(20261213 + s).permutation(len(cells)))
    a = [(j["method"], j["N"]) for j in parts[f"s{s}a"] if j["kind"] == "pilot"]
    assert a == [cells[i] for i in order if cells[i][1] in (16, 2048)]


def test_A2_seed_blocks():
    x = X()
    blocks = {k: W.seed_block(k, x) for k in x["seeds"]}
    allseeds = [s for v in blocks.values() for s in v]
    assert len(allseeds) == len(set(allseeds))
    assert len(blocks["pilot"]) == 4 and len(blocks["confirm"]) == 16 and len(blocks["smoke"]) == 2
    retired = set(range(9940000, 9940016)) | {9940190, 9940191}
    for k, v in blocks.items():
        assert not set(v) & retired
        if k != "bench":
            assert all(9940100 <= s <= 9940999 for s in v)
    cpu = json.load(open(os.path.join(ROOT, "configs", "paper_campaign", "wallclock_cpu.json")))
    cs = set()
    for sysd in cpu["systems"].values():
        for lo, hi in sysd["seeds"].values():
            cs |= set(range(lo, hi + 1))
    assert not cs & set(allseeds)


# ------------------------------------------------------------------------------------------------ A3
def _alloc(out_root, chosen):
    p = W.allocation_path(out_root)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    AC.jdump(dict(arms={a: dict(chosen=dict(N=N)) for a, N in chosen.items()}), p)


def test_A3_confirm_plan_shared(tmp_path):
    x = X()
    chosen = dict(abf=16, abf_w10=2048, fr=1024, linear=128, laplacian=16, smc=2048)
    _alloc(str(tmp_path), chosen)
    parts = W.plan_confirm(x, False, str(tmp_path))
    assert list(parts) == [f"s{s}" for s in W.seed_block("confirm", x)]
    for name, js in parts.items():
        runs = [j for j in js if j["kind"] == "confirm"]
        roles = sorted((j["role"], j["method"], j["N"]) for j in runs)
        want = sorted([("fixed", a, 2048) for a in ("abf", "fr", "linear", "laplacian")]
                      + [("chosen", "abf", 16), ("chosen", "fr", 1024), ("chosen", "linear", 128),
                         ("chosen", "laplacian", 16), ("shared", "abf_w10", 2048), ("shared", "smc", 2048)])
        assert roles == want
        inits = sorted(j["N"] for j in js if j["kind"] == "init")
        assert inits == [16, 128, 1024, 2048]
        for j in runs:
            if j["role"] in ("fixed", "shared"):
                assert j["n_steps"] == 100000 and j["wall_cap_s"] == 600.0
                assert j["W_censor_s"] == (480.0 if j["role"] == "shared" else None)
            else:
                assert j["n_steps"] == 204800000 // j["N"] and j["wall_cap_s"] == 480.0 == j["W_censor_s"]
        seed = runs[0]["seed"]
        arms = W.confirm_arms(json.load(open(W.allocation_path(str(tmp_path)))), x)
        order = list(np.random.default_rng(20261213 + seed).permutation(len(arms)))
        assert [(j["role"], j["method"], j["N"]) for j in runs] == [arms[i] for i in order]
    with pytest.raises(W.ALAError):
        W.plan_confirm(x, False, str(tmp_path / "nowhere"))


# ------------------------------------------------------------------------------------------------ A4, A5
def test_A4_endpoints_and_cap_prefix():
    thr = dict(loose=1.0, mid=0.5, strict=0.35)
    e, wall, step = curve(100.0, cap=480.0)
    ep = W.endpoints(e, wall, step, 128, thr, 10.0, W_censor=480.0, start_overhead_s=3.0, init_wall_s=20.0)
    W0 = float(wall[np.argmax(wall >= 100.0)])
    assert ep["W_mid"] == W0 and ep["W_mid_e2e"] == W0 + 3.0 and ep["W_mid_full"] == W0 + 23.0
    assert ep["force_evals_mid"] == 128 * float(step[np.argmax(wall >= 100.0)])
    assert wall[np.argmax(wall >= 100.0) - 1] <= ep["W_mid_interp"] <= ep["W_mid"]
    # reached only after the cap: censored on the allocation horizon, reached on the whole run
    e2, wall2, step2 = curve(500.0, cap=600.0)
    k = W.cap_prefix(wall2, 480.0)
    assert wall2[k - 1] > 480.0 >= wall2[k - 2]
    a = W.endpoints(e2, wall2, step2, 2048, thr, 10.0, W_censor=480.0)
    b = W.endpoints(e2, wall2, step2, 2048, thr, 10.0, W_censor=None)
    assert math.isinf(a["W_mid"]) and a["censored_mid"] and math.isfinite(b["W_mid"])
    assert a["n_saves"] == k and a["completion_wall_s"] == wall2[k - 1]
    # the prefix is exactly the capped run: scoring the truncated arrays gives the same endpoints
    c = W.endpoints(e2[:k], wall2[:k], step2[:k], 2048, thr, 10.0, W_censor=480.0)
    assert json.dumps(a, sort_keys=True) == json.dumps(c, sort_keys=True)
    # a failure after the capped run's last save (the first save past the cap) does not count on the capped horizon,
    # but it does on the whole run
    e3 = e.copy()
    e3[-1] = 2.0
    assert W.cap_prefix(wall, 480.0) == wall.size - 1
    assert W.endpoints(e3, wall, step, 16, thr, 10.0, W_censor=480.0)["W_mid"] == ep["W_mid"]
    assert math.isinf(W.endpoints(e3, wall, step, 16, thr, 10.0, W_censor=None)["W_mid"])


def test_A5_score_record_roles(tmp_path):
    x = X()
    e, wall, step = curve(450.0, cap=520.0, step_per_save=4000)
    for role, N in (("shared", 2048), ("fixed", 2048), ("chosen", 128), ("pilot", 16)):
        kind = "pilot" if role == "pilot" else "confirm"
        job = W.make_job(kind, "fr", N, 9940300, role, x)
        rec = write_rec(job, str(tmp_path), e, wall, step, x)
        if role in ("fixed", "shared"):
            assert math.isfinite(rec["endpoints"]["W_mid"]) and "Ibar_F_exp1" in rec["endpoints"]
        if role == "shared":
            ch = rec["endpoints_chosen"]
            assert math.isfinite(ch["W_mid"]) and ch["W_censor_s"] == 480.0
            assert W.alloc_view(rec) is ch and W.fixed_view(rec) is rec["endpoints"]
        for v in ("endpoints", "endpoints_chosen"):
            if v in rec:
                assert rec[v]["thresholds"] == W.thresholds(x)
    # a fixed-role run that did not finish its horizon is a failure: completion and Ibar_F_exp1 +inf
    job = W.make_job("confirm", "abf", 2048, 9940301, "fixed", x)
    rec = write_rec(job, str(tmp_path), e, wall, step, x, truncated=True, steps_done=50000)
    assert math.isinf(rec["endpoints"]["completion_wall_s"]) and math.isinf(rec["endpoints"]["Ibar_F_exp1"])


# ------------------------------------------------------------------------------------------------ A6
def _pilot_records(out_root, x, table, loose_only=()):
    """table: {arm: {N: [W per seed]}} (inf = never reaches mid); (arm, N) in loose_only reach loose, not mid."""
    for js in W.plan_pilot(x).values():
        for j in js:
            if j["kind"] != "pilot":
                continue
            i = W.seed_block("pilot", x).index(j["seed"])
            Wt = table[j["method"]][j["N"]][i]
            lvl = 0.8 if (j["method"], j["N"]) in loose_only else 0.3
            e, wall, step = curve(Wt if math.isfinite(Wt) else 1e9, level=lvl)
            if math.isinf(Wt) and (j["method"], j["N"]) in loose_only:
                e, wall, step = curve(200.0, level=0.8)
            write_rec(j, out_root, e, wall, step, x, events=0 if j["N"] == 16 else 10)


def test_A6_allocation_rule(tmp_path):
    x = X()
    inf = math.inf
    base = {16: [300.5, 304.5, 308.5, 312.5], 128: [400.5] * 4, 1024: [400.5] * 4, 2048: [400.5] * 4}
    table = {
        "abf": {**base, 16: [100.5, 104.5, 108.5, 112.5]},                        # clear winner N 16
        "abf_w10": {**base, 2048: [100.5, 100.5, 104.5, 108.5]},                   # N 2048 -> shared in confirm
        "fr": {**base, 1024: [100.5, 104.5, 108.5, 112.5], 2048: [104.5, 104.5, 108.5, 112.5]},  # tie -> fewer fe
        "smc": {**base, 16: [60.5, 64.5, inf, inf], 128: [200.5] * 4},              # median inf -> not identifiable
        "linear": {N: [inf] * 4 for N in base},                                    # all censored, loose at 128
        "laplacian": {N: [inf] * 4 for N in base},                                 # all censored everywhere
    }
    _pilot_records(str(tmp_path), x, table, loose_only={("linear", 128)})
    out = W.decide(x, str(tmp_path))
    ch = {a: v["chosen"]["N"] for a, v in out["arms"].items()}
    assert ch == dict(abf=16, abf_w10=2048, fr=1024, smc=128, linear=128, laplacian=16)
    assert out["arms"]["fr"]["decision"]["tied"] == [1024, 2048]
    assert out["arms"]["linear"]["decision"]["identifiable"] is False
    assert out["arms"]["linear"]["decision"]["flag"] == "not identifiable at mid"
    assert out["arms"]["laplacian"]["decision"]["identifiable"] is False
    assert out["arms"]["laplacian"]["chosen"]["selection_inactive"] is True       # no events at N 16
    assert out["arms"]["abf"]["chosen"]["selection_inactive"] is False            # ABF has no selection
    assert out["flagged_seeds"] == 0 and os.path.exists(W.allocation_path(str(tmp_path)))
    assert out["arms"]["abf"]["chosen"]["n_steps"] == 204800000 // 16
    # an incomplete pilot is refused
    os.remove(W.job_paths(W.make_job("pilot", "fr", 128, W.seed_block("pilot", x)[0], X=x), str(tmp_path))["json"])
    with pytest.raises(W.ALAError):
        W.decide(x, str(tmp_path))


# ------------------------------------------------------------------------------------------------ A7
def test_A7_w_star(tmp_path):
    x = X()
    x["seeds"]["confirm"] = [9940300, 9940302]
    chosen = dict(abf=16, abf_w10=2048, fr=1024, linear=128, laplacian=16, smc=2048)
    _alloc(str(tmp_path), chosen)
    walls = dict(abf=[410.2, 420.9, 415.0], abf_w10=[405.3, 409.9, 430.0], fr=[400.7, 404.1, 470.0],
                 linear=[412.0] * 3, laplacian=[413.0] * 3, smc=[408.0] * 3)
    for js in W.plan_confirm(x, False, str(tmp_path)).values():
        for j in js:
            if j["kind"] != "confirm" or j["role"] == "chosen":
                continue
            i = W.seed_block("confirm", x).index(j["seed"])
            end = walls[j["method"]][i]
            wall = np.linspace(0.5, end, 101)
            step = np.arange(101, dtype=np.int64) * 1000
            e = np.where(wall > 150, 0.3, 2.0)
            write_rec(j, str(tmp_path), e, wall, step, x)
    out = W.w_star(x, str(tmp_path))
    assert "problem" not in out, out.get("problem")
    assert out["W_star_s"] == math.floor(404.1) and out["argmin_arm"] == "fr"
    assert all(0 < r["Ibar_F_wall"] < 10.0 for r in out["runs"])
    cov = {(r["arm"], r["seed"]): r["W_star_covered"] for r in out["runs"]}
    assert cov[("fr", 9940300)] is False and cov[("fr", 9940301)] is True       # 400.7 s < W* = 404 <= 404.1 s
    # guard: a missing fixed-role seed leaves W* undefined
    j = [j for js in W.plan_confirm(x, False, str(tmp_path)).values() for j in js
         if j["kind"] == "confirm" and j["role"] == "fixed" and j["method"] == "abf"][0]
    os.remove(W.job_paths(j, str(tmp_path))["json"])
    out = W.w_star(x, str(tmp_path), write=False)
    assert "problem" in out and math.isnan(out["W_star_s"])


# ------------------------------------------------------------------------------------------------ A8, A9
def test_A8_signature_run_inputs_only():
    x = X()
    j = W.make_job("pilot", "fr", 128, 9940200, X=x)
    s = W.job_signature(j)
    assert set(W.signature_inputs(j)) == {"version", "job", "engine", "knobs", "sources", "run_path"}
    assert W.job_signature(dict(j, W_censor_s=999.0)) == s                 # an analysis value
    for k, v in (("n_steps", j["n_steps"] + 1), ("wall_cap_s", 481.0), ("save_every", 500), ("seed", 9940201)):
        assert W.job_signature(dict(j, **{k: v})) != s
    assert "configs/paper_campaign/wallclock_alanine.json" not in W.RUN_SOURCES
    assert "scripts/paper_campaign/wc_alanine.py" not in W.RUN_SOURCES
    for f in ("decide", "w_star", "score_record", "endpoints", "rescore", "thresholds"):
        assert f not in W.RUN_PATH
    assert W.job_signature(W.make_job("pilot", "linear", 128, 9940200, X=x)) != s   # knobs / method


def test_A9_child_imports():
    code = ("import sys; sys.path.insert(0, 'scripts/paper_campaign'); import wc_alanine as W; "
            "j = W.make_job('confirm', 'smc', 2048, 9940300, 'fixed'); W.job_signature(j); W.record_status(j); "
            "print(sorted(m for m in ('wc_cpu', 'expB_common', 'expB_alloc') if m in sys.modules))")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "[]"


# ------------------------------------------------------------------------------------------------ A10, A14
def test_A10_cost_and_sizing():
    x = X()
    c = W.cost_estimate(x)
    assert c["total_max"] <= c["cap"] == 45.0
    assert c["confirm_seed_s_max"] + max(c["runner_reserve_s"]["pilot"], c["runner_reserve_s"]["fixed"]) \
        - min(c["per_run_s"]["fixed"], min(c["per_run_s"]["pilot"].values())) <= c["deadline_s"]
    pr = c["per_run_s"]["pilot"]
    for g in x["pilot"]["parts"]:
        part_s = sum(pr[str(N)] for N in g) * len(W.ARMS) + sum(x["cost_model"]["init_s"][str(N)] + 10 for N in g)
        assert part_s - min(pr[str(N)] for N in g) + c["runner_reserve_s"]["pilot"] <= c["deadline_s"]


def test_A14_runner_reserve():
    sys.path.insert(0, os.path.join(ROOT, "scripts", "nscc_a100_alanine"))
    import runner
    x = X()
    assert runner.need_s(W, W.make_job("pilot", "abf", 16, 9940200, X=x)) == 480.0 + 300.0
    assert runner.need_s(W, W.make_job("confirm", "abf", 2048, 9940300, "fixed", x)) == 600.0 + 300.0
    assert runner.need_s(W, dict(kind="init", N=16, seed=1)) == 600.0


# ------------------------------------------------------------------------------------------------ A11, A12
def test_A11_scorer_matches_campaign():
    pytest.importorskip("torch")
    if not os.path.exists(AC.REF):
        pytest.skip("reference.npz not present (gitignored)")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import calibrate_alanine as CA
    refs, l2 = CA._refs()
    F, wE, wU = refs["phi"]
    sc = W.Scorer()
    rng = np.random.default_rng(1)
    pmf = F[None, :] + rng.normal(0, 1.0, size=(7, F.size))
    pmf = np.where(np.isfinite(pmf), pmf, 0.0)
    assert np.array_equal(sc.e_F(pmf), l2(pmf, F, wE))
    assert np.array_equal(sc.e_F_u(pmf), l2(pmf, F, wU))


def test_A12_persistent_and_ibar():
    C = W._expb()
    rng = np.random.default_rng(3)
    for _ in range(200):
        e = rng.uniform(0, 2, size=rng.integers(1, 30))
        e[rng.random(e.size) < 0.1] = np.nan
        for thr in (0.5, 1.0, 1.5):
            assert AC.persistent_index(e, thr) == C.persistent_index(e, thr)
    t = np.arange(0, 101, 1.0)
    e = rng.uniform(0, 2, size=t.size)
    m = (t >= 1.0) & (t <= 100.0)
    assert W.exp1_ibar(t, e, (1.0, 100.0)) == float(np.trapezoid(e[m], t[m]) / 99.0)


# ------------------------------------------------------------------------------------------------ A13
def test_A13_rescore(tmp_path):
    x = X()
    j = W.make_job("pilot", "abf", 16, W.seed_block("pilot", x)[0], X=x)
    e, wall, step = curve(100.0)
    rec = write_rec(j, str(tmp_path), e, wall, step, x)
    rec["endpoints"]["thresholds"] = dict(loose=9.0, mid=9.0, strict=9.0)
    AC.jdump(rec, W.job_paths(j, str(tmp_path))["json"])
    with pytest.raises(W.ALAError):
        W.check_scored([json.load(open(W.job_paths(j, str(tmp_path))["json"]))], x)
    assert W.rescore("pilot", x, str(tmp_path), write=False) == 1                  # dry run reports it
    assert W.rescore("pilot", x, str(tmp_path)) == 1
    W.check_scored([json.load(open(W.job_paths(j, str(tmp_path))["json"]))], x)
    assert W.rescore("pilot", x, str(tmp_path)) == 0                               # idempotent


def test_A15_speedups(tmp_path):
    """The §6.1 speed-up through wc_cpu.speedup_paired: per view, vs ABF (and vs ABF-w10), paired by seed; a gap is
    'incomplete' unless declared in confirm/failures.json, then +inf."""
    from wc_cpu import speedup_paired
    seeds = W.seed_block("confirm", X())
    names = list(W.spec(X())["threshold_names"])
    rng = np.random.default_rng(7)
    base = {s: sorted(rng.uniform(50.0, 300.0, len(names)), reverse=False) for s in seeds}
    fac = {"abf": 1.0, "abf_w10": 0.9, "fr": 0.6, "linear": 0.7, "laplacian": 0.8, "smc": 0.65}
    rows = {}
    for arm, f in fac.items():
        for view in ("chosen", "fixed"):
            rows[(arm, view)] = [(dict(seed=s), {f"W_{n}": base[s][i] * f for i, n in enumerate(names)})
                                 for s in seeds]
    out = W.speedups(rows, seeds, names, str(tmp_path))
    for view in ("chosen", "fixed"):
        v = out[view]["fr_vs_abf"]["mid"]
        assert v["ratio"] == pytest.approx(0.6) and v["lo"] == pytest.approx(0.6) and v["hi"] == pytest.approx(0.6)
        assert out[view]["fr_vs_abf_w10"]["mid"]["ratio"] == pytest.approx(0.6 / 0.9)
        assert set(out[view]) == {f"{a}_vs_abf" for a in fac if a != "abf"} | \
            {f"{a}_vs_abf_w10" for a in ("fr", "linear", "laplacian", "smc")}
    i = names.index("mid")
    ref = speedup_paired([base[s][i] * 0.7 for s in seeds], [base[s][i] for s in seeds])
    assert out["fixed"]["linear_vs_abf"]["mid"] == ref
    rows[("smc", "chosen")] = rows[("smc", "chosen")][1:]
    out2 = W.speedups(rows, seeds, names, str(tmp_path))
    assert out2["chosen"]["smc_vs_abf"]["mid"] == {"status": "incomplete"}
    assert out2["fixed"]["smc_vs_abf"]["mid"]["n_seeds"] == len(seeds)
    os.makedirs(tmp_path / "confirm", exist_ok=True)
    json.dump({"smc": [int(seeds[0])]}, open(tmp_path / "confirm" / "failures.json", "w"))
    v = W.speedups(rows, seeds, names, str(tmp_path))["chosen"]["smc_vs_abf"]["mid"]
    assert v["n_seeds"] == len(seeds) and v["reached_M"] == len(seeds) - 1
