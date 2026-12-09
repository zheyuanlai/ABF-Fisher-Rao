"""Code added for docs/ALANINE_PHI_MARGINAL.md (why FR does not speed up the phi marginal).

  * TiltedBias: value - base = kT log(1 + a cos z); derivative = d(value)/dz; equilibrium marginal (1 + a cos z)/2pi
  * store_final_positions is pure output (bitwise-identical run, same config hash) and returns (R, N, 22, 3)
  * a frozen bias combined with fr_uniform fires FR events (the oracle +- FR arms)
  * make_init_from_run writes a cache whose meta is exactly what run_alanine_1d_study checks for the target stage

Run: CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_alanine_marginal.py -q
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
torch.set_default_dtype(torch.float64)
pytest.importorskip("openmm")

from alanine.core1d_ala import Ala1DSimConfig, BackboneCV1D, FourierBias, TiltedBias, run_sampler_ala1d  # noqa: E402
from alkanes import periodic as per                                                                     # noqa: E402
from test_alanine_1d import _cfg, needs_ref                                                              # noqa: E402
from test_alanine_sampler import _init_dispersed, rig                                                    # noqa: E402,F401


def test_tilted_bias_value_derivative_and_equilibrium():
    grid = per.periodic_grid(97)[0].numpy()
    Fref = 3.0 * np.cos(grid) + 0.5 * np.sin(2 * grid)
    fb = FourierBias(Fref, grid, 4)
    kT, a = 2.4943387854, 0.8
    tb = TiltedBias(fb, a, kT)
    z = torch.linspace(-np.pi, np.pi, 2001)
    assert torch.allclose(tb.value(z) - fb.value(z), kT * torch.log1p(a * torch.cos(z)), atol=1e-12)
    h = 1e-6
    num = (tb.value(z + h) - tb.value(z - h)) / (2 * h)
    assert torch.allclose(tb.derivative(z), num, atol=1e-6) and torch.equal(tb(z), tb.derivative(z))
    # equilibrium xi-marginal under V - B(xi) with the exact F = F_fit: exp(-(F - B)/kT), normalised
    p = torch.exp(-(fb.value(z) - tb.value(z)) / kT)
    p = p / (p[:-1].sum() * (z[1] - z[0]))
    assert torch.allclose(p, (1 + a * torch.cos(z)) / (2 * np.pi), atol=1e-9)
    # first Fourier coefficient of (1 + a cos z)/2pi is a/2
    a1 = (p[:-1] * torch.exp(1j * z[:-1])).sum() * (z[1] - z[0])
    assert abs(complex(a1) - a / 2) < 1e-9
    with pytest.raises(ValueError):
        TiltedBias(fb, 1.0, kT)


def test_final_positions_flag_is_hash_inert():
    base = dict(cv="phi", store_accumulators=True)
    assert Ala1DSimConfig(**base).config_hash() == "8090ac4d8992"                    # v1 hash survives
    assert Ala1DSimConfig(**dict(base, store_final_positions=True)).config_hash() == "8090ac4d8992"


@needs_ref
def test_final_positions_output_and_frozen_fr(rig):
    tff, _, X0, bm, _ = rig
    lab = bm.label_tensor()
    init = _init_dispersed(X0, 2, 16)
    cv = BackboneCV1D("phi")
    a = run_sampler_ala1d("fr_uniform", tff, cv, _cfg(fr_rate=200.0), [0, 1], init, lab, "cpu", verbose=False)
    b = run_sampler_ala1d("fr_uniform", tff, cv, _cfg(fr_rate=200.0, store_final_positions=True), [0, 1], init, lab,
                          "cpu", verbose=False)
    for k in ("pmf", "mean_force", "events_cum", "marg_hist", "joint_hist", "final_pmf"):
        assert np.array_equal(a[k], b[k]), k
    assert "final_q" not in a and b["final_q"].shape == (2, 16, 22, 3) and np.isfinite(b["final_q"]).all()
    # the final positions reproduce the last saved phi histogram
    phi = cv.value(torch.as_tensor(b["final_q"]).reshape(-1, 22, 3)).reshape(2, 16)
    h = per.bin_counts(phi, 97).numpy() / 16
    assert np.allclose(h, b["marg_hist"][-1], atol=1e-6)
    # oracle +- FR: a frozen bias with fr_uniform fires, and the applied field is the frozen one
    grid = per.periodic_grid(97)[0].numpy()
    tb = TiltedBias(FourierBias(2.0 * np.cos(grid), grid, 2), 0.5, 2.494)
    fz = run_sampler_ala1d("fr_uniform", tff, cv, _cfg(fr_rate=200.0, bias_mode="frozen", frozen_label="t"), [0, 1],
                           init, lab, "cpu", verbose=False, frozen_bias=tb)
    assert int(fz["total_events"].sum()) > 0
    want = tb.derivative(torch.as_tensor(grid)).numpy()
    assert np.allclose(fz["final_applied_mean_force"][0], want, atol=1e-12)


def test_make_init_from_run_meta_matches_runner(tmp_path):
    R, N = 2, 8
    cfg = dict(output_root=str(tmp_path), base=dict(dt=0.001, gamma=1.0, temperature=300.0, n_replicas=N,
                                                     init_equil_ps=20.0),
               stages=dict(T=dict(methods=["abf"], seeds=[100, 101], init="tilt08", init_seed=5151, overrides={})))
    cp = tmp_path / "c.yaml"; cp.write_text(yaml.safe_dump(cfg))
    q = np.random.default_rng(0).standard_normal((R, N, 22, 3))
    hist = np.zeros((3, R, 97)); hist[-1, :, 48] = 1.0                                # all walkers at phi ~ 0
    meta = dict(seeds=[100, 101], dt=0.001, gamma=1.0, temperature=300.0, param_hash="6ffd00dc241f", stage="P",
                n_steps=20000, frozen=dict(label="ref1d_fourier12_tilt0.8"))
    rp = tmp_path / "run.npz"
    np.savez(rp, final_q=q, marg_hist=hist, meta=json.dumps(meta))
    out = tmp_path / "cache.npz"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "alanine_marginal", "make_init_from_run.py"),
                    "--run", str(rp), "--config", str(cp), "--stage", "T", "--out", str(out)], check=True)
    c = np.load(out, allow_pickle=True)
    m = json.loads(str(c["meta"]))
    # the exact dict scripts/run_alanine_1d_study.py compares against
    want = dict(init="tilt08", init_seed=5151, R=R, N=N, seeds=[100, 101], init_equil_ps=20.0, dt=0.001, gamma=1.0,
                temperature=300.0, param_hash="6ffd00dc241f")
    assert {k: m.get(k) for k in want} == want
    assert np.array_equal(c["init"], q) and abs(m["a1_final_per_seed"][0] - 1.0) < 0.01


# ----------------------------------------------------------------------------- prescribed-bias replay (amendment A1)
def test_replay_hash_rules():
    base = dict(cv="phi", store_accumulators=True)
    assert Ala1DSimConfig(**dict(base, record_applied_every=10)).config_hash() == "8090ac4d8992"   # pure output
    h = Ala1DSimConfig(**dict(base, bias_mode="replay", replay_source="D_abf", replay_every=10)).config_hash()
    assert h != "8090ac4d8992"
    assert h != Ala1DSimConfig(**dict(base, bias_mode="replay", replay_source="D_fr", replay_every=10)).config_hash()


@needs_ref
def test_replay_reproduces_donor_bitwise(rig):
    """A run that replays a donor's recorded field (record step 1) with the donor's init and rng is the donor, bit for
    bit, for ABF and for ABF + FR (FR draws from its own generators); a 5-step record is the 1-step record subsampled."""
    tff, _, X0, bm, _ = rig
    lab = bm.label_tensor()
    init = _init_dispersed(X0, 2, 16)
    cv = BackboneCV1D("phi")
    keys = ("marg_hist", "joint_hist", "pmf", "mean_force", "events_cum", "final_q", "final_pmf", "winding")
    donors = {}
    for method, kw in (("abf", {}), ("fr_uniform", dict(fr_rate=200.0))):
        d = run_sampler_ala1d(method, tff, cv, _cfg(abf_project_periodic=True, record_applied_every=1,
                                                    store_final_positions=True, **kw), [0, 1], init, lab, "cpu", verbose=False)
        assert d["applied_hist"].shape == (61, 2, 97) and np.isfinite(d["applied_hist"]).all()
        assert np.abs(d["applied_hist"][0]).max() == 0.0                              # ramp 0 at step 0
        assert np.allclose(d["bias_pmf"][-1], d["pmf"][-1], atol=1e-12)                # ramp 1 at the end
        rp = run_sampler_ala1d(method, tff, cv, _cfg(abf_project_periodic=True, bias_mode="replay", replay_source="d",
                                                     replay_every=1, store_final_positions=True, **kw), [0, 1], init, lab,
                               "cpu", verbose=False, replay_hist=torch.as_tensor(d["applied_hist"]))
        for k in keys:
            assert np.array_equal(d[k], rp[k]), (method, k)
        assert np.array_equal(rp["final_applied_mean_force"], d["applied_hist"][-1])
        assert np.array_equal(rp["bias_pmf"], d["bias_pmf"])
        donors[method] = d
    d5 = run_sampler_ala1d("abf", tff, cv, _cfg(abf_project_periodic=True, record_applied_every=5), [0, 1], init, lab,
                           "cpu", verbose=False)
    assert np.array_equal(d5["applied_hist"], donors["abf"]["applied_hist"][::5])
    # the replayed field is what acts: replaying the FR donor's history in an ABF run changes the trajectory
    x = run_sampler_ala1d("abf", tff, cv, _cfg(abf_project_periodic=True, bias_mode="replay", replay_source="f",
                                               replay_every=1), [0, 1], init, lab, "cpu", verbose=False,
                          replay_hist=torch.as_tensor(donors["fr_uniform"]["applied_hist"]))
    assert np.array_equal(x["bias_pmf"], donors["fr_uniform"]["bias_pmf"])
    with pytest.raises(ValueError):
        run_sampler_ala1d("abf", tff, cv, _cfg(bias_mode="replay", replay_source="d", replay_every=1), [0, 1], init, lab,
                          "cpu", verbose=False)
    with pytest.raises(ValueError):
        run_sampler_ala1d("abf", tff, cv, _cfg(bias_mode="replay", replay_source="d", replay_every=1), [0, 1], init, lab,
                          "cpu", verbose=False, replay_hist=torch.as_tensor(donors["abf"]["applied_hist"][:30]))
