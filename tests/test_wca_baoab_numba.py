"""wca_baoab_numba: BAOAB WCA-dimer engine (ABF, + birth-death FR, + SMC-WFR, frozen bias).

B1  phys_force is bitwise wca_validation.energy_force without the wall;
B2  the FROZEN zero-bias arm is the validated BAOAB chain of wca_validation (same noise: equal to round-off);
B3  an arm's trajectory does not depend on which other arms are in the job;
B4  with gamma = 0 (deterministic dynamics) every family of an FR arm stays bitwise identical: a copy takes the
    whole phase-space point and its cached force; the population and the deposits are conserved;
B5  momentum refresh: a copy gets a fresh Maxwell momentum, the kinetic temperature stays 1/beta;
B6  time knobs must be multiples of dt; FR opportunities fall where they should;
B7  the accepted read-out scores a result against the exact reference (smoke).

Run on CPU:  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -m pytest tests/test_wca_baoab_numba.py -q
"""
import math
import os
import sys

import numpy as np
import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import wca_baoab_numba as wb          # noqa: E402
import wca_validation as wv           # noqa: E402

CFG = dict(wb.DEFAULT_CFG)


def _liquid(seed, n=3):
    """A few equilibrated-ish configurations: short BAOAB runs from the lattice."""
    res = wb.run(seed, n, 2.0, [dict(name="f", kind="frozen")], dict(CFG, dt=0.005), save_every=1.0)
    return res["q_final"][0], res["p_final"][0]


def test_b1_force_is_the_validated_intended_force():
    q, _ = _liquid(1)
    ph = wv.phys_array(dict(wv.DEFAULT_PHYS, wall=0.0))
    P = q.shape[1]
    for i in range(q.shape[0]):
        F0 = np.zeros((P, 2)); F1 = np.zeros((P, 2))
        U0, Uw, m0 = wv.energy_force(q[i], ph, F0)
        U1, m1 = wb.phys_force(q[i], ph[0], ph[1], ph[2], ph[3], ph[4], ph[6], F1, np.empty(P), np.empty(P), np.empty(P))
        assert U0 == U1 and m0 == m1 and np.array_equal(F0, F1)
        assert np.abs(F1.sum(0)).max() < 1e-9 * np.abs(F1).max()          # Newton III


def test_b2_frozen_zero_bias_is_the_validated_baoab_chain():
    n, dt, seed = 150, 0.005, 12345
    q0 = wv.lattice_q0(3)
    P = q0.shape[0]
    ref = wv.chain("BAOAB", q0, dt=dt, n_steps=n, seed=seed, gamma=1.0)
    # reproduce wv's stream: 2P momentum normals first, then 2P per step
    g = np.random.Generator(np.random.PCG64(seed))
    p0 = g.standard_normal(2 * P).reshape(P, 2) / math.sqrt(CFG["beta"])
    cfg = dict(CFG, dt=dt)
    L = cfg["n_dim"] * cfg["a"]; rc = 2.0 ** (1.0 / 6.0)
    physp = np.array([L, 1.0, 1.0, cfg["h"], cfg["w"], cfg["beta"], rc])
    simp = np.array([dt, 1.0, cfg["z_min"], cfg["z_max"], cfg["boundary_wall_strength"], 40.0, 0.0, 0.07, 2.0, 0.25, 0.75])
    intp = np.array([1, 0, 800, 0], dtype=np.int64)
    i64 = lambda v: np.array([v], dtype=np.int64)
    out = wb.simulate(1, n, i64(wb.FROZEN), i64(160), i64(20), np.array([0.0]), i64(0), i64(-1), i64(1), i64(0), 160,
                      physp, simp, intp, np.linspace(-0.2, 1.2, 160), q0[None], p0[None], i64(n), g, (g,), np.zeros((1, 160)), i64(1), i64(0))
    q_fin = out[-7][0, 0]
    d = np.abs(q_fin - ref["q_final"])
    d = np.minimum(d, L - d)
    assert d.max() < 1e-7, d.max()
    # deposits: wv deposits states 0..n-1, the engine 0..n; compare the first n through the bin totals
    assert out[1][0, -1].sum() == n + 1 and ref["C"][1:-1].sum() == n


def test_b3_arms_are_independent_of_each_other():
    arms = [dict(name="abf", kind="abf"), dict(name="bd", kind="bd", fr_start_time=0.5, fr_rate=2.0),
            dict(name="smc", kind="smc", fr_start_time=0.5, fr_rate=2.0)]
    cfg = dict(CFG, abf_warmup_time=1.0, estimator_burn_in_time=1.0, max_event_fraction=0.2)
    full = wb.run(5, 24, 3.0, arms, cfg, save_every=1.0)
    for k, a in enumerate(arms):
        one = wb.run(5, 24, 3.0, [a], cfg, save_every=1.0)
        for key in ("M_bias", "C_bias", "M_prod", "C_prod", "repl_cumulative", "z_hist"):
            assert np.array_equal(one[key][0], full[key][k]), (a["name"], key)
        assert np.array_equal(one["q_final"][0], full["q_final"][k])
    assert full["repl_cumulative"][1, -1] > 0 and full["repl_cumulative"][2, -1] > 0
    # shuffling the order of the arms does not change an arm either (streams are keyed by name)
    rev = wb.run(5, 24, 3.0, arms[::-1], cfg, save_every=1.0)
    assert np.array_equal(rev["q_final"][0], full["q_final"][2]) and np.array_equal(rev["q_final"][2], full["q_final"][0])


@pytest.mark.parametrize("kind", ["bd", "smc"])
def test_b4_copies_are_exact_phase_space_copies(kind):
    N, T = 32, 4.0
    cfg = dict(CFG, gamma=0.0, abf_warmup_time=0.5, estimator_burn_in_time=0.5, max_event_fraction=0.2)
    arm = dict(name="x", kind=kind, fr_start_time=0.3, fr_rate=40.0, fr_interval=0.05)
    res = wb.run(9, N, T, [arm], cfg, save_every=1.0)
    assert res["nonfinite"][0] == 0
    anc = res["ancestors_final"][0]
    q, p = res["q_final"][0], res["p_final"][0]
    assert res["repl_cumulative"][0, -1] >= 10
    fams = np.unique(anc)
    assert fams.size < N
    for f in fams:
        idx = np.where(anc == f)[0]
        for i in idx[1:]:
            assert np.array_equal(q[i], q[idx[0]]) and np.array_equal(p[i], p[idx[0]])
    # distinct families are distinct points
    assert np.unique(q.reshape(N, -1), axis=0).shape[0] == fams.size
    # every state 0..n deposits N walkers; the saved walker histogram holds N walkers
    assert res["C_bias"][0, -1].sum() == N * (res["n_steps"] + 1)
    assert np.all(res["z_hist"][0].sum(-1) == N)
    assert abs(res["ancestor_ess"][0, -1] - N ** 2 / (np.bincount(anc, minlength=N) ** 2).sum()) < 1e-9


def test_b5_momentum_refresh_keeps_the_maxwellian():
    N, T = 48, 30.0
    cfg = dict(CFG, abf_warmup_time=2.0, estimator_burn_in_time=5.0, max_event_fraction=0.2)
    arms = [dict(name="copy", kind="smc", fr_start_time=1.0, fr_rate=5.0),
            dict(name="refresh", kind="smc", fr_start_time=1.0, fr_rate=5.0, mom_refresh=True)]
    res = wb.run(21, N, T, arms, cfg, save_every=5.0)
    assert np.all(res["repl_cumulative"][:, -1] > 20)
    # <p^2> = 1/beta within 1 % (48 x 2500 x 200 momentum samples, strongly correlated in time)
    assert np.all(np.abs(res["p2_mean"] - 1.0) < 0.01), res["p2_mean"]
    assert np.all(np.abs(res["p4_mean"] / res["p2_mean"] ** 2 - 3.0) < 0.05)
    assert not np.array_equal(res["q_final"][0], res["q_final"][1])


def test_b6_time_knobs_and_opportunities():
    with pytest.raises(AssertionError):
        wb.steps_of(0.015, 0.01)
    assert wb.steps_of(40.0, 0.01) == 4000 and wb.steps_of(0.01, 0.005) == 2
    N, T = 16, 2.0
    cfg = dict(CFG, abf_warmup_time=0.5, estimator_burn_in_time=0.5, max_event_fraction=0.2)
    arms = [dict(name="a", kind="smc", fr_start_time=0.5, fr_interval=0.05, fr_stop_time=1.5),
            dict(name="b", kind="bd", fr_start_time=1.0, fr_interval=0.01)]
    res = wb.run(2, N, T, arms, cfg, save_every=0.5)
    # a: steps 50, 55, ..., 145 -> 20 opportunities; b: steps 100..199 -> 100
    assert list(res["n_opportunities"]) == [20, 100]


def test_b7_accepted_readout_smoke():
    sys.path.insert(0, os.path.join(ROOT, "scripts", "numerical_validation"))
    mc_dir = os.path.join(ROOT, "results", "numerical_validation", "wca", "mc")
    if not os.path.isdir(mc_dir) or not os.listdir(mc_dir):
        pytest.skip("exact MC reference not on this machine")
    import rescore_wca_history as R
    ref, n = R.mc_reference()
    res = wb.run(4, 32, 10.0, [dict(name="abf", kind="abf")], dict(CFG, abf_warmup_time=2.0, estimator_burn_in_time=2.0),
                 save_every=1.0)
    sc = wb.score(res, "abf", ref)
    assert np.all(np.isfinite(sc["l2_f_t"])) and sc["l2_f"] > 0 and len(sc["times"]) == 11
    assert abs(sc["times"][-1] - 10.0) < 1e-12


def test_b8_frozen_bias_selection_arm_and_selection_diagnostics():
    """A BD / SMC arm with ``frozen_bias`` is driven by the given table (the open-loop diagnostic): with a zero
    rate it is bitwise the FROZEN arm of the same table; the late birth / death histograms count exactly the
    replacements of the second half of the run and do not change any trajectory."""
    cfg = dict(CFG, max_event_fraction=0.2)
    N, T = 24, 4.0
    tab = np.linspace(-3.0, 3.0, 160)
    arms = [dict(name="fz", kind="frozen"), dict(name="smc0", kind="smc", fr_rate=0.0, fr_start_time=0.0, frozen_bias=True),
            dict(name="smc", kind="smc", fr_rate=3.0, fr_start_time=0.0, frozen_bias=True),
            dict(name="bd", kind="bd", fr_rate=3.0, fr_start_time=0.0, frozen_bias=True),
            dict(name="smc_ad", kind="smc", fr_rate=3.0, fr_start_time=0.0)]
    res = wb.run(11, N, T, arms, cfg, save_every=1.0, bias_tables={"fz": tab, "smc0": tab, "smc": tab, "bd": tab})
    assert np.array_equal(res["q_final"][0], res["q_final"][1]) and np.array_equal(res["M_bias"][0], res["M_bias"][1])
    assert list(res["arm_frozen"]) == [1, 1, 1, 1, 0]
    assert res["repl_cumulative"][2, -1] > 0 and res["repl_cumulative"][3, -1] > 0
    assert not np.array_equal(res["q_final"][2], res["q_final"][0])
    half = int(np.searchsorted(res["save_at"], res["n_steps"] // 2))
    for a in (2, 3, 4):
        late = res["repl_cumulative"][a, -1] - res["repl_cumulative"][a, half]
        # the save at step n/2 is taken before that step's selection, the histogram counts steps >= n/2
        assert res["death_hist_late"][a].sum() == late == res["birth_hist_late"][a].sum()
    assert res["death_hist_late"][:2].sum() == 0
    assert np.all(res["occ_outside_late"][:, 2] == N * (res["n_steps"] - res["n_steps"] // 2 + 1))


def test_b9_inside_only_selection_leaves_the_walls_alone():
    """``inside_only``: walkers beyond the restraint walls are neither killed nor cloned; the accepted treatment
    (edge bins) does both.  A strong flat-ish frozen bias pushes walkers against the right wall."""
    cfg = dict(CFG, max_event_fraction=0.2, boundary_wall_strength=20.0)
    N, T = 32, 6.0
    tab = np.full(160, 12.0)                       # constant push towards large z: a pile beyond z_max
    kw = dict(fr_rate=5.0, fr_start_time=0.0, frozen_bias=True)
    arms = [dict(name="smc", kind="smc", **kw), dict(name="smc_in", kind="smc", inside_only=True, **kw),
            dict(name="bd", kind="bd", **kw), dict(name="bd_in", kind="bd", inside_only=True, **kw)]
    res = wb.run(13, N, T, arms, cfg, save_every=2.0, bias_tables={a["name"]: tab for a in arms})
    assert list(res["arm_inside"]) == [0, 1, 0, 1]
    assert np.all(res["occ_outside_late"][:, 1] > 0)                       # walkers do sit beyond the right wall
    so = res["sel_outside_late"]
    assert so[0].sum() > 0 and so[2].sum() > 0                             # accepted law selects there
    assert so[1].sum() == 0 and so[3].sum() == 0                           # inside-only never does
    assert res["death_hist_late"][1].sum() > 0 and res["death_hist_late"][3].sum() > 0
