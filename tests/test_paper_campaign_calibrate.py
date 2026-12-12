"""Paper campaign calibration rule (scripts/paper_campaign/calibrate.py; plan section 4.2) on synthetic rung tables.

  C1  best at the top rung -> 4 kappa (capped at 64 kappa_0); best at the bottom -> kappa / 4; interior -> refinement
  C2  an inactive bottom rung stops the downward extension (refinement around the eligible best instead)
  C3  a sigma column with every rung unsafe walks down while its lowest rung is active, and stops when it is not
  C4  ties within 2 % of the best go to the lower realised turnover; no eligible rung -> nothing frozen
  C5  decide() end to end: activity floor from the FR anchor, safety, incomplete rungs block 'final', extension file
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts", "paper_campaign"))
import calibrate as C  # noqa: E402


def rung(mult, ratio, sigma=0.1, R=1.0, safe=True, active=True):
    return dict(mult=mult, sigma=sigma, ratio_median=ratio, R_median=R, safe=safe, active=active,
                eligible=safe and active)


LADDER = C.MULTS


def column(ratios, sigma=0.1, **kw):
    return [rung(m, r, sigma, **kw) for m, r in zip(LADDER, ratios)]


def test_c1_extension_and_refinement():
    assert C.pending_rungs(column([1.0, 0.9, 0.8, 0.7, 0.6])) == [(16.0, 0.1)]                 # best at top
    assert C.pending_rungs(column([0.5, 0.9, 0.8, 0.7, 0.6])) == [(1 / 256, 0.1)]              # best at bottom
    assert C.pending_rungs(column([0.9, 0.8, 0.5, 0.7, 0.9])) == [(0.125, 0.1), (0.5, 0.1)]    # interior
    col = column([1.0, 0.9, 0.8, 0.7, 0.6]) + [rung(16.0, 0.55), rung(64.0, 0.5)]
    assert C.pending_rungs(col) == [(32.0, 0.1)]                    # at the 64 kappa_0 cap: refine below only
    col = column([0.9, 0.8, 0.5, 0.7, 0.9]) + [rung(0.125, 0.45), rung(0.5, 0.6)]
    assert C.pending_rungs(col) == []                               # refined: neighbours of 0.125 already present
    two = column([0.9, 0.8, 0.5, 0.7, 0.9]) + column([1.0, 0.9, 0.8, 0.7, 0.6], sigma=0.5)
    assert C.pending_rungs(two) == [(0.125, 0.1), (0.5, 0.1), (16.0, 0.5)]


def test_c2_inactive_bottom_stops_descent():
    col = column([0.5, 0.9, 0.8, 0.7, 0.6])
    col[0]["active"] = False
    col[0]["eligible"] = False
    # best eligible is now 1/16 (0.9)? no: 1 (0.8)? the lowest eligible ratio is 0.6 at 4 kappa_0 -> top -> extend up
    assert C.pending_rungs(col) == [(16.0, 0.1)]
    col = column([0.5, 0.4, 0.8, 0.7, 0.9])
    col[0]["active"] = False
    col[0]["eligible"] = False
    assert C.pending_rungs(col) == [(1 / 32, 0.1), (0.125, 0.1)]   # best 1/16 is interior among eligible -> refine


def test_c3_all_unsafe_column_walks_down():
    col = column([0.5, 0.5, 0.5, 0.5, 0.5], safe=False)
    assert C.pending_rungs(col) == [(1 / 256, 0.1)]
    col.append(rung(1 / 256, 0.9, safe=False, active=False))
    assert C.pending_rungs(col) == []                               # lowest inactive: stop, column not eligible
    assert C.freeze(col) is None


def test_c4_ties_and_freeze():
    col = [rung(1.0, 0.800, R=2.0), rung(0.25, 0.812, R=0.5), rung(4.0, 0.83, R=0.1), rung(1 / 16, 0.9, R=0.05)]
    f = C.freeze(col)
    assert f["mult"] == 0.25                                        # within 2 % of 0.800, lower turnover than 1.0
    col[1]["eligible"] = False
    assert C.freeze(col)["mult"] == 1.0


def _summ(I_F, R, ess=0.5, fam=0.02):
    return dict(I_F=I_F, R=R, ess_win_min=ess, maxfam_win_max=fam, e_F_T=I_F, nearclip_frac=0.0)


def test_c5_decide_end_to_end(tmp_path, monkeypatch):
    seeds = C.PILOT_SEEDS["gateway"]
    rows = {("abf", 1.0, 0.0): {s: _summ(1.0, 0.0) for s in seeds}}
    s0 = 0.1
    for m in C.TUNED:
        for sg in (0.1, 0.53):
            for mu in C.MULTS:
                ratio = 0.6 + 0.1 * abs(np.log(mu))                # best at kappa_0 (interior)
                R = 2.0 * mu
                ess = 0.5 if not (m == "laplacian" and sg == 0.1) else 0.1      # Diffusion unsafe at sigma_0
                rows[(m, mu, sg)] = {s: _summ(ratio, R, ess=ess) for s in seeds}
    del rows[("linear", 4.0, 0.53)][seeds[0]]                       # one incomplete rung
    monkeypatch.setattr(C, "_rung_rows", lambda b: rows)
    monkeypatch.setattr(C, "OUT", str(tmp_path))
    out = C.decide("gateway")
    assert out["activity_floor_R"] == pytest.approx(0.1 * 2.0)     # 10 % of FR's median R at (kappa_0, sigma_0)
    rr = {(r["method"], r["mult"], r["sigma"]): r for r in out["rungs"]}
    assert not rr[("fr", 1 / 64, 0.1)]["active"]                    # R = 2/64 < 0.2
    assert not rr[("laplacian", 1.0, 0.1)]["safe"]
    assert out["incomplete"] == [["linear", 4.0, 0.53, 7]]
    fr = out["methods"]["fr"]
    assert fr["frozen"]["mult"] == 1.0 and fr["frozen"]["ratio_median"] == pytest.approx(0.6)
    assert sorted(map(tuple, fr["pending"])) == [("fr", 0.5, 0.1), ("fr", 0.5, 0.53), ("fr", 2.0, 0.1),
                                                 ("fr", 2.0, 0.53)]
    assert not out["methods"]["linear"]["final"]
    # Diffusion: sigma_0 column all unsafe; lowest rung 1/64 is inactive -> no descent there; frozen at sigma 0.53
    lap = out["methods"]["laplacian"]
    assert lap["frozen"]["sigma"] == 0.53 and all(p[2] == 0.53 for p in lap["pending"])
    with open(os.path.join(tmp_path, "gateway", "decision.json")) as f:
        assert json.load(f)["benchmark"] == "gateway"


def test_c6_production_jobs_from_decisions(tmp_path, monkeypatch):
    import make_jobs as MJ
    import cells
    monkeypatch.setattr(MJ, "ROOT", str(tmp_path))
    frozen = dict(fr=(0.25, 0.53), linear=(1.0, 0.1), laplacian=(1 / 16, 1.18))
    for b in ("gateway", "b2", "lta"):
        d = tmp_path / "results" / "paper_campaign" / "calibration" / b
        d.mkdir(parents=True)
        meth = {m: dict(final=True, frozen=dict(mult=mu, sigma=sg)) for m, (mu, sg) in frozen.items()}
        if b == "b2":
            meth["fr"]["frozen"]["sigma"] = 0.88
        (d / "decision.json").write_text(json.dumps(dict(methods=meth)))
    jobs = MJ.prod()
    blocks = {}
    for j in jobs:
        blocks.setdefault(j["out"].split("/")[3], []).append(j)
    assert {k: len(v) for k, v in blocks.items()} == {"gateway": 160, "lta": 160, "lta_r2": 128, "b2": 160,
                                                       "b2_leftwell": 80}
    assert len({j["out"] for j in jobs}) == len(jobs)
    for b in ("gateway", "lta", "b2"):
        B = cells.benchmarks()[b]
        gk = B["selection_anchor"]["gamma_knob"]
        fr = next(j for j in jobs if j["bench"] == b and j["method"] == "fr")
        smc = next(j for j in jobs if j["bench"] == b and j["method"] == "smc")
        g_fr = cells.dose_knobs(B, "fr", fr["mult"], fr["sigma"])[gk]
        g_smc = cells.dose_knobs(B, "smc", smc["mult"], smc["sigma"])[gk]
        assert g_smc == pytest.approx(g_fr, rel=1e-12)                      # SMC-FR inherits the frozen FR gamma
    assert all(j.get("cfg_overrides") == {"init": "left_well"} for j in blocks["b2_leftwell"])
    assert all(j.get("r2") for j in blocks["lta_r2"]) and not any(j["method"] == "abf" for j in blocks["lta_r2"])
    d = json.loads((tmp_path / "results/paper_campaign/calibration/lta/decision.json").read_text())
    d["methods"]["linear"]["final"] = False
    (tmp_path / "results/paper_campaign/calibration/lta/decision.json").write_text(json.dumps(d))
    with pytest.raises(SystemExit):
        MJ.prod()


def test_c7_freeze_table(tmp_path, monkeypatch):
    import freeze as FZ
    import cells
    for b in FZ.BENCH:
        d = tmp_path / b
        d.mkdir()
        meth = {m: dict(final=True, frozen=dict(mult=0.25, sigma=0.53 if m != "laplacian" else 1.18,
                                                ratio_median=0.8, R_median=0.5, ess_min_median=0.6,
                                                maxfam_max_median=0.01))
                for m in FZ.TUNED}
        (d / "decision.json").write_text(json.dumps(dict(methods=meth, activity_floor_R=0.05)))
    fz, problems = FZ.frozen_table(str(tmp_path))
    assert problems == [] and set(fz) == set(FZ.BENCH)
    for b, d in fz.items():
        B = cells.benchmarks()["alanine" if b.startswith("alanine") else b]
        gk = B["selection_anchor"]["gamma_knob"]
        assert d["arms"]["smc"]["knobs"][gk] == pytest.approx(d["arms"]["fr"]["knobs"][gk])
        assert len(d["decision_sha256"]) == 64
    md = FZ.markdown(fz)
    assert md.count("\n") == 1 + 4 * len(FZ.BENCH)
    (tmp_path / "lta" / "decision.json").write_text(json.dumps(dict(methods={"fr": dict(final=False)})))
    _, problems = FZ.frozen_table(str(tmp_path))
    assert any(p.startswith("lta fr") for p in problems) and any(p.startswith("lta linear") for p in problems)
