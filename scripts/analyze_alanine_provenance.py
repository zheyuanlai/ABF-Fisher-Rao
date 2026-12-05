#!/usr/bin/env python
"""Section 11 of docs/ALANINE_BURNIN.md: does FR's C7ax -> C5 reallocation carry the shoulder's hidden-psi gain?

    python scripts/analyze_alanine_provenance.py

Reads the phi movie runs results/alanine_movie_v2/V_phi_{abf,fr} (Stage C block-A arms, seeds 100-115, with the
bit-inert record_provenance: ABF samples split by walker tag 0 = never replaced by FR, 1 = born by FR in C5,
2 = born in the shoulder/C7eq, 3 = born elsewhere; count, force sum, count with beta-type psi; regions of every death /
birth).  Scores the pre-registered P-V1..P-V3 (section 11.2) and checks the runs against Stage C.
Writes results/alanine_movie_v2/provenance/{PROVENANCE.md, provenance.json, fig_provenance.png}.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, os.path.join(SCRIPTS, "..", "src"))

import analyze_alanine_burnin as AB                                   # noqa: E402
import diag_alanine_phi_marginal as D                                 # noqa: E402
from analyze_fr_start_timing import integrate, paired_stats          # noqa: E402
from alanine.core1d_ala import PROV_REGIONS                           # noqa: E402

ROOT = os.path.abspath(os.path.join(SCRIPTS, ".."))
MV = os.path.join(ROOT, "results/alanine_movie_v2")
OUT = os.path.join(MV, "provenance")
TAGS = ("native", "born in C5", "born in shoulder/C7eq", "born elsewhere")
WIN = (15.0, 30.0)
CONTEXT = ((5.0, 15.0), (15.0, 30.0), (30.0, 45.0), (45.0, 60.0))
C = {"ABF": "#2f6fad", "FR": "#e8601c", "tag1": "#2ca02c", "tag0": "#8c8c8c"}


def load(stage, root=None):
    f = sorted(glob.glob(os.path.join(root or MV, stage, "raw", "*.npz")))
    if not f:
        raise SystemExit(f"missing {stage}")
    d = np.load(f[0], allow_pickle=True)
    keys = ("times", "seeds", "pmf", "mean_force", "marg_hist", "joint_hist", "counts", "events_cum", "prov_cs",
            "prov_fs", "prov_cb", "prov_die", "prov_birth", "prov_ntag", "acc_fs", "acc_cs")
    o = {k: np.asarray(d[k]) for k in keys if k in d.files}
    o["t"] = o.pop("times").astype(float)
    o["meta"] = json.loads(str(d["meta"]))
    o["path"] = f[0]
    return o


def win(x, t, a, b):
    """Accumulator increment over [a, b] ps (saves are every 1 ps)."""
    ia, ib = int(np.argmin(abs(t - a))), int(np.argmin(abs(t - b)))
    return x[ib] - x[ia]


def stage_c_check(R, fr, abf):
    """Paired dI_F (FR vs ABF) of these runs vs Stage C block A, same seeds and knobs."""
    out = {}
    for lab, (a, b) in {"movie runs": (abf, fr)}.items():
        ea = AB._aligned_l2_batch(a["pmf"].astype(float), *_pack())
        eb = AB._aligned_l2_batch(b["pmf"].astype(float), *_pack())
        out[lab] = paired_stats(integrate(a["t"], ea, 1, 100), integrate(b["t"], eb, 1, 100))
        out[lab + " per seed"] = ((integrate(b["t"], eb, 1, 100) - integrate(a["t"], ea, 1, 100))
                                  / integrate(a["t"], ea, 1, 100)).tolist()
    sc = json.load(open(os.path.join(ROOT, "results/alanine_burnin/movie_seed_choice.json")))["phi"]
    out["stage C block A per seed"] = sc["all"]
    return out


_PK = {}


def _pack():
    if not _PK:
        import analyze_alanine_1d as A1
        refs = A1.references()
        pk = refs["phi"]["pack"]
        _PK["v"] = (pk["F"], pk["weights"]["equilibrium"])
    return _PK["v"]


def pv1(fr, t):
    """P-V1: shares of the deaths and births per region over 5-30 ps, seeds pooled."""
    dd = win(fr["prov_die"], t, 5, 30).sum(0); bb = win(fr["prov_birth"], t, 5, 30).sum(0)
    fd = dd / dd.sum(); fb = bb / bb.sum()
    d_far = float(fd[2:].sum()); b_near = float(fb[:2].sum())
    return dict(deaths=dict(zip(PROV_REGIONS, fd.tolist())), births=dict(zip(PROV_REGIONS, fb.tolist())),
                deaths_far=d_far, births_c5_shoulder=b_near, n_deaths=float(dd.sum()),
                passed=bool(d_far >= 0.6 and b_near >= 0.6))


def pv2_rows(fr, abf, t, sh):
    """P-V2: beta-psi fractions of the shoulder samples per walker tag and the share B / E, per context window."""
    def shoulder(x, key, a, b):
        return win(x[key], t, a, b)[..., sh].sum(-1)              # (R, 4)

    rows = []
    for (a, b) in CONTEXT:
        cs_f, cb_f = shoulder(fr, "prov_cs", a, b), shoulder(fr, "prov_cb", a, b)
        cs_a, cb_a = shoulder(abf, "prov_cs", a, b)[:, 0], shoulder(abf, "prov_cb", a, b)[:, 0]
        fA = cb_a.sum() / cs_a.sum()
        nF, nbF = cs_f.sum(), cb_f.sum()
        E = nbF - nF * fA
        B = cb_f[:, 1].sum() - cs_f[:, 1].sum() * fA
        fA_s = cb_a / np.maximum(cs_a, 1)
        E_s = cb_f.sum(1) - cs_f.sum(1) * fA_s
        B_s = cb_f[:, 1] - cs_f[:, 1] * fA_s
        rows.append(dict(window=[a, b], f_abf=float(fA), f_fr=float(nbF / nF), f_fr_native=float(cb_f[:, 0].sum() / cs_f[:, 0].sum()),
                         f_born_c5=float(cb_f[:, 1].sum() / max(cs_f[:, 1].sum(), 1)),
                         share=(cs_f.sum(0) / nF).tolist(), n_ratio_fr_abf=float(nF / cs_a.sum()),
                         E=float(E), B=float(B), B_over_E=float(B / E) if E != 0 else float("nan"),
                         B_over_E_seeds=(B_s / np.where(E_s != 0, E_s, np.nan)).tolist(),
                         E_seeds=E_s.tolist()))
    return rows


def pv3_rows(fr, abf, t, sh, R):
    """P-V3: shoulder segment error of the windowed mean force, all samples / native only / born in C5 only."""
    G = R["G"]

    def seg_err(fs, cs):                                          # integral over the shoulder of (cell mean - G)
        g = np.where(cs > 0, fs / np.maximum(cs, 1e-300), np.nan)
        return float(np.nansum((g - G)[sh]) * R["dz"])

    v3 = []
    for (a, b) in CONTEXT:
        fsF, csF = win(fr["prov_fs"], t, a, b).sum(0), win(fr["prov_cs"], t, a, b).sum(0)     # (4, 97)
        fsA, csA = win(abf["prov_fs"], t, a, b).sum(0)[0], win(abf["prov_cs"], t, a, b).sum(0)[0]
        e_all = seg_err(fsF.sum(0), csF.sum(0)); e_nat = seg_err(fsF[0], csF[0]); e_abf = seg_err(fsA, csA)
        e_c5 = seg_err(fsF[1], csF[1])
        v3.append(dict(window=[a, b], e_fr_all=e_all, e_fr_native=e_nat, e_fr_born_c5=e_c5, e_abf=e_abf,
                       moved=float(abs(e_nat - e_all) / abs(e_abf - e_all)) if e_abf != e_all else float("nan")))
    return v3


def tag_census(fr, t):
    nt = fr["prov_ntag"].astype(float) / fr["prov_ntag"].sum(-1, keepdims=True)
    return {f"{tt:g}": np.median(nt[int(np.argmin(abs(t - tt)))], 0).tolist() for tt in (5, 10, 20, 30, 50, 100)}


def main():
    os.makedirs(OUT, exist_ok=True)
    R = D.references()
    abf, fr = load("V_phi_abf"), load("V_phi_fr")
    assert (abf["seeds"] == fr["seeds"]).all() and np.allclose(abf["t"], fr["t"])
    t = fr["t"]
    sh = (R["deg"] >= -105.0) & (R["deg"] < -90.0)
    assert np.array_equal(np.nonzero(sh)[0], np.arange(20, 24)), "shoulder cells must be the section-10 pooled bin"
    beq = D.target_beta_psi(R, 5)                                      # flat-phi target (what the walkers converge to)
    J = {"shoulder_cells": np.nonzero(sh)[0].tolist(), "beta_target": beq, "beta_eq_nu": D.eq_beta_psi(R, 5),
         "window": WIN}
    L = ["# Provenance of FR's shoulder gain (docs/ALANINE_BURNIN.md section 11)", "",
         "Generated by `scripts/analyze_alanine_provenance.py` from `results/alanine_movie_v2/V_phi_{abf,fr}` "
         "(seeds 100-115; Stage C block-A knobs: FR 0.05 vs ABF, ramp 5 ps).", "",
         f"Shoulder = phi cells {J['shoulder_cells']} (centres -104 to -93 deg). Target beta-psi fraction there "
         f"{beq:.3f} (psi at conditional equilibrium in each phi cell, phi flat over the four cells; the unbiased "
         f"nu-weighted value {J['beta_eq_nu']:.3f} is NOT the walkers' target). Window {WIN[0]:g}-{WIN[1]:g} ps.", ""]
    # ---- sanity: the provenance accumulators partition the ABF samples; ABF has no tags
    for nm, x in (("ABF", abf), ("FR", fr)):
        dev = np.abs(x["prov_cs"].sum(2) - x["counts"]).max() / max(x["counts"].max(), 1)
        J[f"partition_rel_dev_{nm}"] = float(dev)
    assert J["partition_rel_dev_ABF"] < 1e-5 and J["partition_rel_dev_FR"] < 1e-5
    assert np.all(abf["prov_cs"][:, :, 1:] == 0)
    # ---- Stage C check
    J["stage_c"] = stage_c_check(R, fr, abf)
    s = J["stage_c"]["movie runs"]
    L += ["## These runs vs Stage C", "",
          f"Paired dI_F[1, 100] FR vs ABF in these runs: {AB.fmt(s)} (Stage C block A: median "
          f"{100 * np.median(J['stage_c']['stage C block A per seed']):+.1f} %). The runs are not bitwise replays of "
          "Stage C (GPU round-off, section 10.3); they are a fresh statistical replicate.", ""]
    # ---- P-V1: gross flow 5-30 ps
    J["PV1"] = pv1(fr, t)
    fd, fb = [J["PV1"]["deaths"][r] for r in PROV_REGIONS], [J["PV1"]["births"][r] for r in PROV_REGIONS]
    d_far, b_near = J["PV1"]["deaths_far"], J["PV1"]["births_c5_shoulder"]
    L += ["## P-V1: where FR kills and gives birth, 5-30 ps (16 seeds pooled)", "",
          "| region | share of deaths | share of births |", "|---|---|---|"]
    L += [f"| {r} | {100 * a:.1f} % | {100 * b:.1f} % |" for r, a, b in zip(PROV_REGIONS, fd, fb)]
    L += ["", f"Deaths at phi in [-30, 135) deg: **{100 * d_far:.1f} %**; births in C5 + shoulder: **{100 * b_near:.1f} %** "
          f"({J['PV1']['n_deaths']:.0f} events). P-V1 (both >= 60 %): **{'PASS' if J['PV1']['passed'] else 'FAIL'}**", ""]
    # ---- P-V2: who carries the beta-psi excess at the shoulder
    rows = pv2_rows(fr, abf, t, sh)
    J["PV2_context"] = rows
    main_row = [r for r in rows if r["window"] == list(WIN)][0]
    be = main_row["B_over_E"]
    J["PV2"] = dict(main_row, verdict=("PASS" if be >= 0.5 else ("FALSIFIED" if be < 0.25 else "INTERMEDIATE")))
    L += ["## P-V2: who carries FR's excess beta-psi samples at the shoulder (16 seeds pooled)", "",
          "f = beta-psi fraction among the shoulder samples the estimator took in the window. E = FR's beta samples "
          "above what ABF's fraction would give at FR's sample count; B = the part of E carried by walkers FR gave birth "
          "to in C5 (tag 1).", "",
          "| window (ps) | f ABF | f FR all | f FR native | f FR born in C5 | sample share native / C5 / shoulder / other "
          "| FR / ABF samples | B / E | per-seed B / E median [n >= 0.5] |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        bs = np.array(r["B_over_E_seeds"], float)
        ok = np.isfinite(bs) & (np.array(r["E_seeds"]) > 0)
        L.append(f"| {r['window'][0]:g}-{r['window'][1]:g} | {r['f_abf']:.3f} | {r['f_fr']:.3f} | {r['f_fr_native']:.3f} | "
                 f"{r['f_born_c5']:.3f} | " + " / ".join(f"{100 * x:.1f}" for x in r["share"]) + " % | "
                 f"{r['n_ratio_fr_abf']:.2f} | **{r['B_over_E']:.2f}** | {np.median(bs[ok]) if ok.any() else float('nan'):.2f} "
                 f"[{int((bs[ok] >= 0.5).sum())}/{int(ok.sum())} seeds with E > 0] |")
    L += ["", f"P-V2 (window {WIN[0]:g}-{WIN[1]:g} ps, B / E >= 0.5; falsified below 0.25): B / E = **{be:.2f}** -> "
          f"**{J['PV2']['verdict']}**", ""]
    # ---- P-V3: windowed shoulder mean force, native samples only
    v3 = pv3_rows(fr, abf, t, sh, R)
    J["PV3_context"] = v3
    m3 = [r for r in v3 if r["window"] == list(WIN)][0]
    J["PV3"] = dict(m3, passed=bool(m3["moved"] >= 0.5))
    L += ["## P-V3 (secondary, accounting): shoulder mean force of the samples taken inside the window", "",
          "Segment error = integral over the shoulder cells of (window mean force - reference G), kJ/mol, seeds pooled. "
          "'moved' = |native - all| / |ABF - all|.", "",
          "| window (ps) | ABF | FR all samples | FR native only | FR born-in-C5 only | moved |", "|---|---|---|---|---|---|"]
    L += [f"| {r['window'][0]:g}-{r['window'][1]:g} | {r['e_abf']:+.2f} | {r['e_fr_all']:+.2f} | {r['e_fr_native']:+.2f} | "
          f"{r['e_fr_born_c5']:+.2f} | {r['moved']:.2f} |" for r in v3]
    L += ["", f"P-V3 (moved >= 0.5 in {WIN[0]:g}-{WIN[1]:g} ps): moved = **{m3['moved']:.2f}** -> "
          f"**{'PASS' if J['PV3']['passed'] else 'FAIL'}**", ""]
    # ---- tag census over time
    J["tag_share_median"] = tag_census(fr, t)
    L += ["## Walkers by tag (seed median share of the 2048)", "", "| t (ps) | " + " | ".join(TAGS) + " |", "|---" * 5 + "|"]
    L += [f"| {tt} | " + " | ".join(f"{100 * x:.1f} %" for x in v) + " |" for tt, v in J["tag_share_median"].items()]
    figure(fr, abf, t, sh, R, beq, rows, os.path.join(OUT, "fig_provenance.png"))
    open(os.path.join(OUT, "PROVENANCE.md"), "w").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(OUT, "provenance.json"), "w"), indent=1, default=float)
    print("\n".join(L))


def figure(fr, abf, t, sh, R, beq, rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    # (a) instantaneous-rate view: shoulder samples per 1-ps save interval, beta fraction, by tag
    dcs = np.diff(fr["prov_cs"][..., sh].sum(-1), axis=0).sum(1)       # (T-1, 4)
    dcb = np.diff(fr["prov_cb"][..., sh].sum(-1), axis=0).sum(1)
    dca = np.diff(abf["prov_cs"][..., sh].sum(-1), axis=0).sum(1)[:, 0]
    dba = np.diff(abf["prov_cb"][..., sh].sum(-1), axis=0).sum(1)[:, 0]
    tm = 0.5 * (t[1:] + t[:-1])
    x = ax[0]
    x.plot(tm, dba / np.maximum(dca, 1), color=C["ABF"], label="ABF")
    x.plot(tm, dcb.sum(1) / np.maximum(dcs.sum(1), 1), color=C["FR"], label="ABF + FR, all walkers")
    x.plot(tm, dcb[:, 0] / np.maximum(dcs[:, 0], 1), color=C["FR"], ls="--", label="ABF + FR, native walkers only")
    x.axhline(beq, color="k", lw=0.8, ls=":", label=f"flat-$\\phi$ target {beq:.2f}")
    x.axvspan(*WIN, color="0.9", zorder=0)
    x.set_xlim(0, 60); x.set_ylim(0, 1); x.set_xlabel("t (ps)"); x.set_ylabel("beta-type psi fraction of shoulder samples")
    x.set_title("(a) hidden psi at the shoulder, per 1 ps (16 seeds)"); x.legend(fontsize=8)
    # (b) composition of FR's shoulder beta samples
    x = ax[1]
    fA = dba / np.maximum(dca, 1)
    base = dcs.sum(1) * fA                                              # beta samples FR would have at ABF's fraction
    exc_c5 = dcb[:, 1] - dcs[:, 1] * fA
    exc_rest = (dcb.sum(1) - dcs.sum(1) * fA) - exc_c5
    x.plot(tm, exc_c5 / 16, color=C["tag1"], label="excess carried by walkers born in C5 (B)")
    x.plot(tm, exc_rest / 16, color=C["tag0"], label="excess carried by all other walkers")
    x.axhline(0, color="0.5", lw=0.7); x.axvspan(*WIN, color="0.9", zorder=0)
    x.set_xlim(0, 60); x.set_xlabel("t (ps)"); x.set_ylabel("excess beta-psi samples per seed per ps")
    x.set_title("(b) who carries FR's beta-psi excess (E = B + rest)"); x.legend(fontsize=8)
    # (c) tag census
    x = ax[2]
    nt = fr["prov_ntag"].astype(float) / fr["prov_ntag"].sum(-1, keepdims=True)
    for c, lab, col in ((1, "born in C5", C["tag1"]), (2, "born in shoulder/C7eq", "#bcbd22"), (3, "born elsewhere", "#9467bd")):
        x.plot(t, 100 * np.median(nt[:, :, c], 1), color=col, label=lab)
    x.set_xlim(0, 100); x.set_xlabel("t (ps)"); x.set_ylabel("% of walkers (seed median)")
    x.set_title("(c) walkers FR gave birth to, by birth region"); x.legend(fontsize=8)
    fig.suptitle("$\\xi=\\phi$: provenance of ABF + FR's shoulder samples ($\\phi\\in[-105^\\circ,-90^\\circ)$), "
                 "seeds 100-115", fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
