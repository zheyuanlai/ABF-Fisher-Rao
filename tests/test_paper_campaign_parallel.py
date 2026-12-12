"""Paper campaign Phase 5 (docs/paper_campaign/EXPERIMENT_PLAN.md section 6.2): the walker-parallel CPU backends
``src/parallel/gateway_parallel.py`` and ``src/parallel/lta_parallel.py`` run the five campaign methods (abf, fr,
linear, laplacian = Diffusion, smc = SMC-FR) with the historical and the image KDE kernel, by the production
engines' own numba selection functions.

P1  gateway replay mode is BITWISE gateway_ladder_numba.run_arm (diagnostics False) on every shared key, and
    sel_score_stats_cum (score_stats=True) is bitwise the diagnostics=True run's, for every method x kernel at
    threads 1 and 4 (N 64, 3000 steps, a selection opportunity every 10 steps: 300 > CHUNK_OPPS = 256, so a
    uniform-chunk boundary is crossed); every selection arm makes events.
P2  gateway counter mode is thread-count invariant (1 vs 4) on every science key incl. sel_score_stats_cum.
P3  LTA replay mode is BITWISE lta_ladder_numba.run_arm (diagnostics False) on SHARED_KEYS, and
    fr_score_nearclip_frac (score_stats=True) bitwise the diagnostics=True run's, for every method x kernel at
    threads 1 and 4 and with a short chunk (the unfused selection path); every selection arm makes events.
P4  LTA counter mode is thread- and chunk-invariant (1 vs 4, chunk 97).
P5  the image kernel is the one run (and timed): at a wide bandwidth the image-kernel arms differ from the
    historical-kernel arms of the same cfg; the selection timers are finite and add up to t_fr_s.
P6  refusals (unknown method, LTA R2 stop) and the default result contract (no diagnostics-only key without
    score_stats).
The threads-16 and larger-N version of P1-P4 is scripts/paper_campaign/nscc/tasks/phase5_backend_validation.sh.

Run (4 threads at least: env.sh exports NUMBA_NUM_THREADS = OMP_NUM_THREADS = 1):
  NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" PYTHONPATH=src \\
      python -m pytest tests/test_paper_campaign_parallel.py -q
"""
import json
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from parallel import gateway_parallel as gp   # noqa: E402  (sets the OpenMP environment before libgomp loads)
from parallel import lta_parallel as P        # noqa: E402
import gateway_ladder_numba as gl             # noqa: E402
import lta_ladder_numba as E                  # noqa: E402
import numba                                  # noqa: E402

THREADS = (1, 4)
KERNEL_METHODS = ("fr", "linear", "laplacian")


def _need_threads(T):
    """Fail loudly (never skip) when the environment caps the thread count below T."""
    if numba.config.NUMBA_NUM_THREADS < T or gp.load_kernel().gw_max_threads() < T:
        pytest.fail(f"needs NUMBA_NUM_THREADS and OMP_NUM_THREADS >= {T} (got {numba.config.NUMBA_NUM_THREADS}, "
                    f"{gp.load_kernel().gw_max_threads()}): scripts/laplacian_baselines/nscc/env.sh exports 1")


# =====================================================================================
# gateway
# =====================================================================================
GW_SEED = 8601                                 # Exp B bitwise-test block 8600-8609 (never scored)
GW_N, GW_STEPS = 64, 3000
# a selection opportunity every 10 steps, no ramp, gamma 40: every arm selects from the first opportunity
GW_BASE = dict(gp.production_cfg(), fr_interval_t=2.5e-4, ramp_t=0.0, gamma=40.0)
GW_KERNELS = dict(historical=dict(kde_kernel="historical"), images=dict(kde_kernel="images", eta=0.5))


def gw_cfg(kernel, method):
    c = dict(GW_BASE, **GW_KERNELS[kernel])
    if method == "laplacian" and kernel == "images":
        c["laplacian_scale"] = 1.0             # the smoother density needs a larger Diffusion dose to select
    return c


def gw_grid(n):
    return np.unique(np.r_[0, gl.budget_save_grid(n)[0]]).astype(np.int64)


_GW_REF = {}


def gw_ref(kernel, method):
    """(diagnostics-off, diagnostics-on) validated runs of one case (cached per process)."""
    if (kernel, method) not in _GW_REF:
        c, sv = gw_cfg(kernel, method), gw_grid(GW_STEPS)
        _GW_REF[(kernel, method)] = (gl.run_arm(c, method, GW_N, GW_SEED, GW_STEPS, sv, diagnostics=False),
                                     gl.run_arm(c, method, GW_N, GW_SEED, GW_STEPS, sv, diagnostics=True))
    return _GW_REF[(kernel, method)]


def gw_assert_equal(ref, par, keys, label):
    ok, recs = gp.compare(ref, par, keys)
    assert ok, (label, [r for r in recs if not r["equal"]])


@pytest.mark.parametrize("kernel", sorted(GW_KERNELS))
@pytest.mark.parametrize("method", gp.METHODS)
def test_p1_gateway_replay_bitwise(kernel, method):
    _need_threads(max(THREADS))
    ref, refd = gw_ref(kernel, method)
    keys = gp.shared_keys(ref)
    assert {"M_all", "C_all", "X_final", "Y_final", "fr_deaths_cum", "fr_events_hist", "fr_deaths_hist_cum"} <= set(keys)
    if method != "abf":
        assert int(ref["fr_opp_cum"][-1]) == GW_STEPS // 10 > gp.CHUNK_OPPS
        assert int(ref["fr_deaths_cum"][-1]) >= 15, int(ref["fr_deaths_cum"][-1])       # no vacuous pass
        assert int(ref["fr_opp_death_cum"][-1]) >= 10
    hb = GW_N + 1 if method == "smc" else int(gl.derived_knobs(gl.full_cfg(gw_cfg(kernel, method)), GW_N)["cap"]) + 1
    assert ref["fr_events_hist"].shape == (hb,)
    for T in THREADS:
        par = gp.run_arm_parallel(gw_cfg(kernel, method), method, GW_N, GW_SEED, GW_STEPS, gw_grid(GW_STEPS),
                                  threads=T, noise="replay", score_stats=True)
        gw_assert_equal(ref, par, keys, (kernel, method, T))
        gw_assert_equal(refd, par, list(gp.SCORE_STAT_KEYS), (kernel, method, T, "score stats"))
        m = json.loads(par["meta"])
        assert m["kde_kernel"] == kernel and m["selection_rule"] == gl.SELECTION_RULE_NAME[method]
        if method in KERNEL_METHODS:
            assert ("kde_density_mat" in m["selection_functions"]) == (kernel == "images")


@pytest.mark.parametrize("kernel", sorted(GW_KERNELS))
@pytest.mark.parametrize("method", gp.METHODS)
def test_p2_gateway_counter_thread_invariance(kernel, method):
    _need_threads(max(THREADS))
    c, sv = gw_cfg(kernel, method), gw_grid(GW_STEPS)
    runs = [gp.run_arm_parallel(c, method, GW_N, GW_SEED, GW_STEPS, sv, threads=T, noise="counter",
                                score_stats=True) for T in THREADS]
    keys = gp.science_keys(runs[0])
    assert "sel_score_stats_cum" in keys
    for r in runs[1:]:
        gw_assert_equal(runs[0], r, keys, (kernel, method))
    if method != "abf":
        assert int(runs[0]["fr_deaths_cum"][-1]) >= 15


def test_p5_gateway_images_differ_and_timers():
    _need_threads(max(THREADS))
    sv = gw_grid(GW_STEPS)
    for method in KERNEL_METHODS:
        # the kernels really differ here: the scores (their running statistics, which the parallel run reproduces
        # bitwise in P1) differ, even where the few selection decisions happen to coincide
        img = gw_ref("images", method)[1]
        hist = gl.run_arm(dict(gw_cfg("images", method), kde_kernel="historical"), method, GW_N, GW_SEED, GW_STEPS,
                          sv, diagnostics=True)
        assert not np.array_equal(img["sel_score_stats_cum"], hist["sel_score_stats_cum"]), method
    for kernel in sorted(GW_KERNELS):
        for method in gp.METHODS:
            r = gp.run_arm_parallel(gw_cfg(kernel, method), method, GW_N, GW_SEED, GW_STEPS, sv, threads=4,
                                    noise="counter")
            te = json.loads(r["meta"])["timers_extra"]
            parts = (te["t_sel_density_score_s"], te["t_sel_resample_s"], te["t_sel_apply_s"],
                     te["t_sel_uniform_draw_s"])
            assert all(math.isfinite(v) and v >= 0.0 for v in parts), (kernel, method, parts)
            assert abs(sum(parts) - r["t_fr_s"]) <= 1e-9 + 1e-6 * r["t_fr_s"], (kernel, method)
            if method == "abf":
                assert te["n_fr_calls"] == 0 and r["t_fr_s"] == 0.0
            else:
                assert te["n_fr_calls"] == GW_STEPS // 10 and r["t_fr_s"] > 0 and te["t_sel_resample_s"] > 0
                assert (te["t_sel_density_score_s"] == 0.0) == (method == "smc"), (kernel, method)


def test_p6_gateway_contract_and_refusals():
    _need_threads(2)
    sv = gw_grid(400)
    r = gp.run_arm_parallel(gw_cfg("historical", "linear"), "linear", 16, GW_SEED, 400, sv, threads=2,
                            noise="counter")
    assert not set(gl.DIAG_ONLY_KEYS) & set(r)                 # diagnostics-only keys only with score_stats
    for bad in (dict(method="xyz"), dict(method="fr", N=1)):
        with pytest.raises(ValueError):
            gp.run_arm_parallel(GW_BASE, bad["method"], bad.get("N", 16), GW_SEED, 400, sv, threads=2,
                                noise="counter")
    with pytest.raises(ValueError):
        gp.run_arm_parallel(dict(GW_BASE, kde_kernel="exact"), "fr", 16, GW_SEED, 400, sv, threads=2,
                            noise="counter")


# =====================================================================================
# LTA 150 K
# =====================================================================================
LTA_SEED = P.BITWISE_SEEDS[0] + 7              # prereg bitwise-test seeds 15400-15409 (never scored)
LTA_N, LTA_STEPS = 32, 1500
LTA_GRID = np.array([0, 100, 250, 500, 750, 1000, 1250, 1500], dtype=np.int64)
# selection from step 200 (validate.py regress_numba), cap 3; the image kernel at a wide bandwidth (where it differs
# from the nearest-image kernel) with a rate that keeps the smoother scores active
LTA_BASE = dict(P.production_engine_cfg(), warmup_steps=200, burn_in_steps=200, fr_start_steps=200,
                max_event_fraction=0.1)
LTA_KERNELS = dict(historical=dict(kde_kernel="historical", fr_rate=40.0, laplacian_scale=0.5),
                   images=dict(kde_kernel="images", kde_bandwidth=1.2, fr_rate=400.0, laplacian_scale=1.0))


def lta_cfg(kernel):
    return dict(LTA_BASE, **LTA_KERNELS[kernel])


_LTA_REF = {}


def lta_ref(kernel, method):
    if (kernel, method) not in _LTA_REF:
        rc = P.resolve(lta_cfg(kernel), LTA_N, LTA_SEED, LTA_STEPS)
        _LTA_REF[(kernel, method)] = (E.run_arm(rc, method, LTA_GRID),
                                      E.run_arm(dict(rc, diagnostics=True), method, LTA_GRID))
    return _LTA_REF[(kernel, method)]


@pytest.mark.parametrize("kernel", sorted(LTA_KERNELS))
@pytest.mark.parametrize("method", P.METHODS)
def test_p3_lta_replay_bitwise(kernel, method):
    _need_threads(max(THREADS))
    ref, refd = lta_ref(kernel, method)
    if method != "abf":
        assert int(ref["total_replacement_events"]) >= 20, int(ref["total_replacement_events"])   # no vacuous pass
        assert int(ref["n_fr_opps"]) == E._n_opps_in(1, LTA_STEPS, 200, 5)
    if method == "smc":
        assert ref["events_per_opp_hist"].shape == (LTA_GRID.size, LTA_N + 1)
    score_keys = [k for k in P.SHARED_KEYS if k != "cfg_json"] + list(P.SCORE_STAT_KEYS)
    for T, chunk in ((1, None), (4, None), (4, 97)):
        res = P.run_arm_parallel(lta_cfg(kernel), method, LTA_N, LTA_SEED, LTA_STEPS, LTA_GRID, threads=T,
                                 noise="replay", chunk_steps=chunk, score_stats=True)
        bad = P.compare_shared(ref, res)
        assert not bad, (kernel, method, T, chunk, bad)
        bad = P.compare_shared(refd, res, score_keys)
        assert not bad, (kernel, method, T, chunk, "diagnostics=True reference", bad)
        m = json.loads(res["meta"])
        assert m["kde_kernel"] == kernel and m["selection_rule"] == E.SELECTION_RULE_NAME[method]
        assert m["selection_block_width"] == E.selection_block_width(P.resolve(lta_cfg(kernel), LTA_N, LTA_SEED,
                                                                               LTA_STEPS), method)


@pytest.mark.parametrize("kernel", sorted(LTA_KERNELS))
@pytest.mark.parametrize("method", P.METHODS)
def test_p4_lta_counter_thread_invariance(kernel, method):
    _need_threads(max(THREADS))
    keys = list(P.SHARED_KEYS) + list(P.SCORE_STAT_KEYS)
    base = P.run_arm_parallel(lta_cfg(kernel), method, LTA_N, LTA_SEED, LTA_STEPS, LTA_GRID, threads=1,
                              noise="counter", score_stats=True)
    for T, chunk in ((4, None), (4, 97)):
        res = P.run_arm_parallel(lta_cfg(kernel), method, LTA_N, LTA_SEED, LTA_STEPS, LTA_GRID, threads=T,
                                 noise="counter", chunk_steps=chunk, score_stats=True)
        bad = P.compare_shared(base, res, keys)
        assert not bad, (kernel, method, T, chunk, bad)
    if method != "abf":
        assert int(base["total_replacement_events"]) >= 20


def test_p5_lta_images_differ_and_timers():
    _need_threads(max(THREADS))
    for method in KERNEL_METHODS:
        img = lta_ref("images", method)[0]
        hist = E.run_arm(P.resolve(dict(lta_cfg("images"), kde_kernel="historical"), LTA_N, LTA_SEED, LTA_STEPS),
                         method, LTA_GRID)
        assert not P.same_bits(img["q_final"], hist["q_final"]), method
    for kernel in sorted(LTA_KERNELS):
        for method in P.METHODS:
            r = P.run_arm_parallel(lta_cfg(kernel), method, LTA_N, LTA_SEED, LTA_STEPS, LTA_GRID, threads=4,
                                   noise="counter")
            st = json.loads(r["meta"])["selection_timers"]
            parts = (st["t_sel_score_s"], st["t_sel_select_s"], st["t_sel_apply_s"], st["t_sel_uniform_draw_s"])
            assert all(math.isfinite(v) and v >= 0.0 for v in parts), (kernel, method, parts)
            assert abs(sum(parts) - float(r["t_fr_s"])) <= 1e-9 + 1e-6 * float(r["t_fr_s"]), (kernel, method)
            if method == "abf":
                assert st["n_opportunities"] == 0 and float(r["t_fr_s"]) == 0.0
            else:
                assert st["n_opportunities"] == E._n_opps_in(1, LTA_STEPS, 200, 5) and st["t_sel_select_s"] > 0
                assert (st["t_sel_score_s"] == 0.0) == (method == "smc"), (kernel, method)


def test_p6_lta_contract_and_refusals():
    _need_threads(2)
    g = np.array([300])
    r = P.run_arm_parallel(lta_cfg("historical"), "linear", 8, LTA_SEED, 300, g, threads=2, noise="counter")
    assert not set(E.DIAG_ONLY_KEYS) & set(r)                  # diagnostics-only keys only with score_stats
    for kw in (dict(fr_stop_steps=250), dict(fr_controller={"name": "R2"})):
        with pytest.raises(ValueError):
            P.run_arm_parallel(dict(lta_cfg("historical"), **kw), "fr", 8, LTA_SEED, 300, g, threads=2,
                               noise="counter")
    with pytest.raises(ValueError):
        P.run_arm_parallel(lta_cfg("historical"), "xyz", 8, LTA_SEED, 300, g, threads=2, noise="counter")
    with pytest.raises(ValueError):
        P.run_arm_parallel(lta_cfg("historical"), "smc", 1, LTA_SEED, 300, g, threads=1, noise="counter")
