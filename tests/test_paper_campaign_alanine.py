"""Paper campaign (docs/paper_campaign/EXPERIMENT_PLAN.md section 3): the alanine engines' new arms and options.

  A1  linear_uniform / diffusion_uniform at fr_rate 0 reproduce abf bitwise (1-D phi and psi, 2-D), with either kernel
  A2  the new arms fire at a large rate, conserve the walker count and stay finite; diagnostics lie in [0, 1]
  A3  config hashes of every pre-campaign configuration are unchanged (new fields dropped at their defaults)
  A4  2-D frozen bias: refused for selection methods and without a label; a non-finite or wrongly shaped potential is
      refused; with a zero potential the estimator accumulates every sample; the applied field is conservative
      (curl recorded ~ 0)

Run (NSCC, scripts/nscc_a100_alanine/env.sh, CUDA_VISIBLE_DEVICES=""):
    python -m pytest tests/test_paper_campaign_alanine.py -q
"""
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
torch.set_default_dtype(torch.float64)
pytest.importorskip("openmm")

from alanine.core1d_ala import Ala1DSimConfig, BackboneCV1D, run_sampler_ala1d      # noqa: E402
from alanine.core2d_ala import AlaSimConfig, run_sampler_ala                         # noqa: E402
from test_alanine_sampler import REF, _init_dispersed, rig                           # noqa: E402,F401

needs_ref = pytest.mark.skipif(not os.path.exists(REF), reason="reference artifact not present")
NEW = ("linear_uniform", "diffusion_uniform")


def _cfg1(**kw):
    base = dict(cv="phi", n_steps=60, n_replicas=16, save_every=30, abf_warmup_steps=20, fr_start_steps=0, fr_every=10,
                fr_rate=5.0, rng_seed=1234, max_event_fraction=0.5, lineage_reset_steps=0, abf_min_count=2.0,
                abf_project_periodic=True)
    base.update(kw)
    return Ala1DSimConfig(**base)


def _cfg2(**kw):
    base = dict(n_steps=60, n_replicas=16, save_every=30, abf_warmup_steps=20, project_every=20, fr_start_steps=20,
                fr_every=10, fr_rate=5.0, rng_seed=1234, max_event_fraction=0.5, lineage_reset_steps=0)
    base.update(kw)
    return AlaSimConfig(**base)


@needs_ref
@pytest.mark.parametrize("name", ["phi", "psi"])
def test_a1_a2_engine_1d(rig, name):
    tff, _, X0, bm, _ = rig
    lab = bm.label_tensor()
    cv = BackboneCV1D(name)
    init = _init_dispersed(X0, 2, 16)
    a = run_sampler_ala1d("abf", tff, cv, _cfg1(cv=name, fr_rate=0.0), [0, 1], init, lab, "cpu", verbose=False)
    for m in NEW:
        for kk in ("historical", "images"):
            b = run_sampler_ala1d(m, tff, cv, _cfg1(cv=name, fr_rate=0.0, kde_kernel=kk, kde_bandwidth=0.8), [0, 1],
                                  init, lab, "cpu", verbose=False)
            assert np.array_equal(a["final_pmf"], b["final_pmf"]) and int(b["total_events"].sum()) == 0, (m, kk)
        c = run_sampler_ala1d(m, tff, cv, _cfg1(cv=name, fr_rate=400.0, laplacian_scale=1.0), [0, 1], init, lab,
                              "cpu", verbose=False)
        assert int(c["total_events"].min()) > 0 and np.isfinite(c["pmf"]).all()
        assert np.array_equal(c["joint_hist"][-1].sum(axis=(1, 2)), np.full(2, 16.0))
        for k in ("sel_nearclip_frac", "sel_caphit_frac"):
            assert np.all((c[k] >= 0) & (c[k] <= 1)), k
        assert c["sel_n_scored"] == c["sel_n_opps"] > 0


@needs_ref
def test_a1_a2_engine_2d(rig):
    tff, cv, X0, bm, _ = rig
    lab = bm.label_tensor()
    init = _init_dispersed(X0, 2, 16)
    a = run_sampler_ala("abf", tff, cv, _cfg2(fr_rate=0.0), [0, 1], init, lab, "cpu", verbose=False)
    for m in NEW:
        b = run_sampler_ala(m, tff, cv, _cfg2(fr_rate=0.0, kde_kernel="images", kde_bandwidth=0.6), [0, 1], init, lab,
                            "cpu", verbose=False)
        assert np.array_equal(a["final_pmf"], b["final_pmf"]) and int(b["total_events"].sum()) == 0, m
        c = run_sampler_ala(m, tff, cv, _cfg2(fr_rate=400.0, laplacian_scale=1.0), [0, 1], init, lab, "cpu",
                            verbose=False)
        assert int(c["total_events"].min()) > 0 and np.isfinite(c["pmf"]).all()
        assert np.all((c["sel_nearclip_frac"] >= 0) & (c["sel_nearclip_frac"] <= 1))


def test_a3_hashes_unchanged_at_defaults():
    # the new fields are dropped at their defaults: a config that sets them to the defaults hashes like one that
    # never heard of them, and changing any of them changes the hash
    for cls, extra in ((Ala1DSimConfig, {}), (AlaSimConfig, dict(bias_mode="adaptive", frozen_label=""))):
        h0 = cls().config_hash()
        assert cls(kde_kernel="historical", laplacian_scale=1.0, **extra).config_hash() == h0
        assert cls(kde_kernel="images").config_hash() != h0
        assert cls(laplacian_scale=2.0).config_hash() != h0
    # the recorded pre-histogram hashes of the 2-D engine (tests/fixtures) still hold
    fx = os.path.join(HERE, "fixtures", "ala_pre_histogram_hashes.json")
    if os.path.exists(fx):
        import json
        with open(fx) as f:
            rec = json.load(f)
        items = rec.items() if isinstance(rec, dict) else []
        for _, v in items:
            if isinstance(v, dict) and "config" in v and "hash" in v:
                assert AlaSimConfig(**v["config"]).config_hash() == v["hash"]


@needs_ref
def test_a4_frozen_bias_guards_and_zero_field(rig):
    tff, cv, X0, bm, _ = rig
    lab = bm.label_tensor()
    init = _init_dispersed(X0, 2, 16)
    n = 97
    Z = np.zeros((n, n))
    with pytest.raises(ValueError):
        run_sampler_ala("fr_uniform", tff, cv, _cfg2(bias_mode="frozen", frozen_label="z"), [0, 1], init, lab, "cpu",
                        verbose=False, frozen_potential=Z)
    with pytest.raises(ValueError):
        run_sampler_ala("abf", tff, cv, _cfg2(bias_mode="frozen"), [0, 1], init, lab, "cpu", verbose=False,
                        frozen_potential=Z)
    with pytest.raises(ValueError):
        run_sampler_ala("abf", tff, cv, _cfg2(bias_mode="frozen", frozen_label="z"), [0, 1], init, lab, "cpu",
                        verbose=False, frozen_potential=np.zeros((n, n - 2)))
    with pytest.raises(ValueError):
        run_sampler_ala("abf", tff, cv, _cfg2(bias_mode="frozen", frozen_label="z"), [0, 1], init, lab, "cpu",
                        verbose=False)
    # zero potential: no bias is applied (clip fraction 0) and the estimator accumulates every sample
    f = run_sampler_ala("abf", tff, cv, _cfg2(bias_mode="frozen", frozen_label="zero"), [0, 1], init, lab, "cpu",
                        verbose=False, frozen_potential=Z)
    assert float(f["final_csum"].sum()) == 2 * 16 * 61 and f["clip_fraction"] == 0.0
    assert f["frozen_curl_norm"] < 1e-8
    # a smooth periodic potential is accepted and applied (finite run, curl ~ 0)
    g1 = np.linspace(-np.pi, np.pi, n, endpoint=False) + np.pi / n
    P1, P2 = np.meshgrid(g1, g1, indexing="ij")
    h = run_sampler_ala("abf", tff, cv, _cfg2(bias_mode="frozen", frozen_label="cos"), [0, 1], init, lab, "cpu",
                        verbose=False, frozen_potential=3.0 * np.cos(P1) * np.cos(P2))
    assert np.isfinite(h["pmf"]).all() and h["frozen_curl_norm"] < 1e-8
