"""SMC-WFR selection in the alanine engines (docs/ALANINE_SMC_WFR.md).

  * S1 offspring law: sum N, every walker floor/ceil of N w, every cell within one walker of N H^alpha / sum H^alpha,
       unbiased over the uniform number, weights H^(alpha - 1)
  * S2 repeated selection without dynamics follows the Fisher-Rao flow on the histogram, m_j(t) ~ m_j(0)^(alpha^t)
  * S3 full-state selection: the new population is the old one with multiplicities = offspring counts; a walker with
       a copy keeps its slot and momenta; children get the parent's position / force / genealogy and fresh momenta
  * S4 1-D engine (phi, psi): smc_uniform == abf at rate 0; fires, conserves the population and stays finite at a
       large rate; recorders (snapshots, provenance, FR histogram) run and are inert
  * S5 2-D engine: the same
  * S6 config hashes of the existing arms are unchanged at the default smc_bins

Run: CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_alanine_smc_wfr.py -q
"""
import math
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
from alanine.core2d_ala import (AlaSimConfig, _smc_wfr_ala, run_sampler_ala, smc_cell_index,  # noqa: E402
                                smc_wfr_offspring)
from test_alanine_sampler import REF, _init_dispersed, rig                           # noqa: E402,F401

needs_ref = pytest.mark.skipif(not os.path.exists(REF), reason="reference artifact not present")


def _cells(N, n_cells, seed, skew=3.0):
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(n_cells, generator=g) ** skew
    p[n_cells // 2] = 0.0                                   # one empty cell
    return torch.multinomial(p / p.sum(), N, replacement=True, generator=g)


@pytest.mark.parametrize("alpha", [0.975, 0.5])
def test_s1_offspring_law(alpha):
    N, nc = 2048, 24
    cell = _cells(N, nc, 1)
    H = torch.bincount(cell, minlength=nc).double()
    w = H[cell] ** (alpha - 1.0); w = w / w.sum()
    expect_cell = N * H ** alpha / (H[H > 0] ** alpha).sum()
    expect_cell[H == 0] = 0.0
    g = torch.Generator().manual_seed(7)
    mean = torch.zeros(N)
    n_rep = 400
    for _ in range(n_rep):
        u0 = torch.rand(1, generator=g); keys = torch.rand(N, generator=g)
        cnt, lw = smc_wfr_offspring(cell, nc, alpha, u0, keys)
        assert int(cnt.sum()) == N and int(cnt.min()) >= 0
        nw = N * w
        assert bool(((cnt >= torch.floor(nw - 1e-9)) & (cnt <= torch.ceil(nw + 1e-9))).all())
        per_cell = torch.zeros(nc).index_add_(0, cell, cnt.double())
        assert float((per_cell - expect_cell).abs().max()) <= 1.0 + 1e-9
        assert torch.allclose(lw, torch.log(nw))
        mean += cnt.double()
    mean /= n_rep
    # unbiased: E[count] = N w; the standard error of a 0/1/2-valued mean over 400 draws is below 0.025
    assert float((mean - N * w).abs().max()) < 0.12
    assert abs(float((mean - N * w).mean())) < 1e-9
    # weights are a function of the cell occupation only, decreasing in H
    ratio = (N * w)[cell == int(H.argmax())][0] / (N * w)[cell == int(torch.where(H > 0, H, H.max()).argmin())][0]
    assert math.isclose(float(ratio), float((H.max() / H[H > 0].min()) ** (alpha - 1.0)), rel_tol=1e-12)


def test_s2_repeated_selection_follows_the_fisher_rao_flow():
    N, nc, alpha, T = 8192, 6, 0.9, 12
    cell = torch.repeat_interleave(torch.arange(nc), torch.tensor([4096, 2048, 1024, 512, 384, 128]))
    m0 = torch.bincount(cell, minlength=nc).double() / N
    g = torch.Generator().manual_seed(3)
    for t in range(1, T + 1):
        cnt, _ = smc_wfr_offspring(cell, nc, alpha, torch.rand(1, generator=g), torch.rand(N, generator=g))
        cell = torch.repeat_interleave(cell, cnt)
        m = torch.bincount(cell, minlength=nc).double() / N
        ref = m0 ** (alpha ** t); ref = ref / ref.sum()
        assert float((m - ref).abs().max()) < 2.0 * t / N + 1e-12      # at most one walker per cell and step
    # KL to uniform decreases monotonically along the flow
    assert float((m * torch.log(m * nc)).sum()) < float((m0 * torch.log(m0 * nc)).sum())


def test_s3_full_state_selection_semantics():
    R, N, A = 2, 256, 3
    g = torch.Generator().manual_seed(11)
    q = torch.arange(R * N, dtype=torch.float64).reshape(R, N, 1, 1).expand(R, N, A, 3).clone()   # walker id
    v = torch.randn(R, N, A, 3, generator=g)
    f = q * 10.0
    cell = torch.stack([_cells(N, 12, 5), _cells(N, 12, 6)])
    anc = torch.arange(N).expand(R, N).contiguous(); age = anc.clone()
    sim = Ala1DSimConfig(fr_rate=2.0, fr_every=500, dt=0.001)          # alpha = exp(-1)
    gens = [torch.Generator().manual_seed(100 + r) for r in range(R)]
    rec = []
    qn, vn, fn, an, ag, ne, lw = _smc_wfr_ala(q, v, f, cell, 12, anc, age, gens, sim, torch.ones(A, 1), record=rec)
    # replay the offspring counts with the same streams
    gens2 = [torch.Generator().manual_seed(100 + r) for r in range(R)]
    for r in range(R):
        u0 = torch.rand(1, generator=gens2[r]); keys = torch.rand(N, generator=gens2[r])
        cnt, _ = smc_wfr_offspring(cell[r], 12, math.exp(-1.0), u0, keys)
        ids = (qn[r, :, 0, 0] - r * N).long()
        assert torch.equal(torch.bincount(ids, minlength=N), cnt)          # multiplicities = offspring counts
        keep = cnt > 0
        assert torch.equal(ids[keep], torch.arange(N)[keep])               # survivors keep their slot ...
        assert torch.equal(vn[r, keep], v[r, keep])                        # ... and their momenta
        assert torch.equal(fn[r], qn[r] * 10.0)                            # cached force follows the position
        assert torch.equal(an[r], ids) and torch.equal(ag[r], ids)         # genealogy follows the parent
        dead = ~keep
        assert int(ne[r]) == int(dead.sum()) > 0
        assert not torch.equal(vn[r, dead], v[r, dead])                    # children get fresh momenta
        rr, di, src = rec[r]
        assert rr == r and torch.equal(di, torch.nonzero(dead).flatten()) and torch.equal(ids[di], src)
    # rate 0: nothing changes, the streams are still consumed
    sim0 = Ala1DSimConfig(fr_rate=0.0)
    out = _smc_wfr_ala(q, v, f, cell, 12, anc, age, [torch.Generator().manual_seed(1) for _ in range(R)], sim0,
                       torch.ones(A, 1))
    assert torch.equal(out[0], q) and torch.equal(out[1], v) and int(out[5].sum()) == 0


def test_s3b_cell_index_covers_the_circle():
    z = torch.tensor([-math.pi, -math.pi + 1e-12, 0.0, math.pi - 1e-12, math.pi])
    assert smc_cell_index(z, 24).tolist() == [0, 0, 12, 23, 23]


def _cfg1(**kw):
    base = dict(cv="phi", n_steps=60, n_replicas=16, save_every=30, abf_warmup_steps=20, fr_start_steps=0, fr_every=10,
                fr_rate=5.0, rng_seed=1234, max_event_fraction=0.5, lineage_reset_steps=0, abf_min_count=2.0,
                abf_project_periodic=True)
    base.update(kw)
    return Ala1DSimConfig(**base)


@needs_ref
@pytest.mark.parametrize("name", ["phi", "psi"])
def test_s4_engine_1d(rig, name):
    tff, _, X0, bm, _ = rig
    lab = bm.label_tensor()
    cv = BackboneCV1D(name)
    init = _init_dispersed(X0, 2, 16)
    a = run_sampler_ala1d("abf", tff, cv, _cfg1(cv=name, fr_rate=0.0), [0, 1], init, lab, "cpu", verbose=False)
    b = run_sampler_ala1d("smc_uniform", tff, cv, _cfg1(cv=name, fr_rate=0.0), [0, 1], init, lab, "cpu", verbose=False)
    assert np.array_equal(a["final_pmf"], b["final_pmf"]) and int(b["total_events"].sum()) == 0
    c = run_sampler_ala1d("smc_uniform", tff, cv, _cfg1(cv=name, fr_rate=400.0, smc_bins=6), [0, 1], init, lab, "cpu",
                          verbose=False)
    assert int(c["total_events"].min()) > 0 and np.isfinite(c["pmf"]).all()
    assert np.array_equal(c["joint_hist"][-1].sum(axis=(1, 2)), np.full(2, 16.0))
    assert not np.array_equal(c["final_pmf"], a["final_pmf"])
    # FR stops at the stop step
    s = run_sampler_ala1d("smc_uniform", tff, cv, _cfg1(cv=name, fr_rate=400.0, smc_bins=6, fr_stop_steps=21), [0, 1],
                          init, lab, "cpu", verbose=False)
    assert 0 < int(s["total_events"].sum()) < int(c["total_events"].sum())
    # recorders are inert and complete
    kw = dict(cv=name, fr_rate=400.0, smc_bins=6)
    rkw = dict(record_fr_hist=True, store_snapshots=10)
    if name == "phi":
        rkw["record_provenance"] = True
    d = run_sampler_ala1d("smc_uniform", tff, cv, _cfg1(**kw, **rkw), [0, 1], init, lab, "cpu", verbose=False)
    assert np.array_equal(d["final_pmf"], c["final_pmf"]) and np.array_equal(d["total_events"], c["total_events"])
    assert d["fr_hist_pre"].shape == (6, 2, 97) and np.array_equal(d["fr_events"].sum(0), c["total_events"])
    assert len(d["snap_ev_die"]) == len(d["snap_ev_birth"]) == int(c["total_events"][0])
    # selection conserves the population (the flow direction itself is S2; with 16 walkers the fine-grid KDE
    # distance recorded here need not fall when 6 coarse bins are equalised)
    assert np.array_equal(d["fr_hist_post"].sum(-1), np.full((6, 2), 16.0))
    assert np.isfinite(d["fr_kl_post"]).all()


@needs_ref
def test_s5_engine_2d(rig):
    tff, cv, X0, bm, _ = rig
    lab = bm.label_tensor()
    init = _init_dispersed(X0, 2, 16)
    base = dict(n_steps=60, n_replicas=16, save_every=30, abf_warmup_steps=20, project_every=10, fr_start_steps=0,
                fr_every=10, rng_seed=1234, max_event_fraction=0.5, lineage_reset_steps=0, abf_estimator="histogram",
                abf_min_count=2.0)
    a = run_sampler_ala("abf", tff, cv, AlaSimConfig(fr_rate=0.0, **base), [0, 1], init, lab, "cpu", verbose=False)
    b = run_sampler_ala("smc_uniform", tff, cv, AlaSimConfig(fr_rate=0.0, **base), [0, 1], init, lab, "cpu", verbose=False)
    assert np.array_equal(a["final_pmf"], b["final_pmf"]) and int(b["total_events"].sum()) == 0
    c = run_sampler_ala("smc_uniform", tff, cv, AlaSimConfig(fr_rate=400.0, smc_bins=2, **base), [0, 1], init, lab, "cpu",
                        verbose=False)
    assert int(c["total_events"].min()) > 0 and np.isfinite(c["final_pmf"]).all()
    d = run_sampler_ala("smc_uniform", tff, cv, AlaSimConfig(fr_rate=400.0, smc_bins=2, store_snapshots=10, **base),
                        [0, 1], init, lab, "cpu", verbose=False)
    assert np.array_equal(d["final_pmf"], c["final_pmf"]) and len(d["snap_ev_die"]) == int(c["total_events"][0])
    with pytest.raises(AssertionError):
        run_sampler_ala("smc_uniform", tff, cv, AlaSimConfig(**base), [0, 1], init, lab, "cpu",
                        reference_F=np.zeros((97, 97)), verbose=False)


def test_s6_config_hashes():
    base = dict(cv="phi", store_accumulators=True)
    assert Ala1DSimConfig(**base).config_hash() == "8090ac4d8992"                       # v1 phi stage hash
    assert Ala1DSimConfig(**dict(base, smc_bins=24)).config_hash() == "8090ac4d8992"
    assert Ala1DSimConfig(**dict(base, smc_bins=12)).config_hash() != "8090ac4d8992"
    assert AlaSimConfig(smc_bins=12).config_hash() == AlaSimConfig().config_hash()
    assert AlaSimConfig(smc_bins=24).config_hash() != AlaSimConfig().config_hash()
