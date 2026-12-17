#!/usr/bin/env python3
"""Standalone validation of the convergence package (results/paper_campaign/convergence/); run after every build.

Structural checks of every quartile CSV (schema, finite and strictly positive errors, strictly increasing saved times,
final time, quartile order, one shared grid per figure), consistency with the per-seed CSVs (quartiles recomputed
independently), the seed sets (32 per arm; 16 in the B2 left-well block), the saved grid against the raw records,
identity of the paired arms before selection can act, the per-seed integrated error and final error against
summaries/per_seed.json, the arm quartiles and paired medians against Table 1, floors, figure / palette consistency,
and the Experiment II exports (step-function rule recomputed from the raw per-save matrices; medians against
summaries/wallclock.json).  The strong-ABF configuration ABF-w10 is supplementary: no main CSV, figure, per-seed
file or meta may list it, and its own files (data_supplementary/*_abf_w10.csv, per_seed_supplementary/, meta/supplementary/,
the wallclock *_supplementary directories) must exist and pass the same checks (quartiles, per-seed values, table1.json
arm quartiles and its preregistered secondary comparisons, zero-order hold, Figure 5 medians).  Writes
VALIDATION_REPORT.md and validation_results.json in the package root.  Exit code 1 on any FAIL.

    python scripts/paper_campaign/validate_convergence.py [--data /scratch/users/nus/e1297740/ABF-Fisher-Rao]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convergence as C  # noqa: E402

ROOT = C.ROOT
N_SEEDS = dict(gateway=32, b2=32, lta=32, alanine_phi=32, alanine_psi=32, alanine_2d=32, b2_leftwell=16, lta_r2=32)
T_FINAL = dict(gateway=40.0, b2=200.0, lta=60.0, alanine_phi=100.0, alanine_psi=100.0, alanine_2d=100.0,
               b2_leftwell=200.0, lta_r2=60.0)
# saves before selection can act (paired arms must be identical there): B2 first opportunity t = 0.01, LTA t = 4,
# alanine first opportunity 0.5 ps (t = 0 only); the gateway's first save is its first selection opportunity
PRE_SELECTION = dict(b2=0.01, b2_leftwell=0.01, lta=4.0, lta_r2=4.0, alanine_phi=0.5, alanine_psi=0.5, alanine_2d=0.5)
# raw-histogram (exi_hist) multinomial floors, and the KDE (panel c, h = sigma0) iid-uniform levels: 1-D periodic from
# the continuous Fourier sum sqrt(sum_{k != 0} e^{-h^2 k^2} / (2 pi N)), the others from a 4000-draw (2-D: 400) Monte Carlo
KNOWN_FLOORS = dict(gateway=0.156, b2=0.141, lta=0.167, alanine_phi=0.0864, alanine_psi=0.0864, alanine_2d=0.341)
KNOWN_KDE_LEVELS = dict(gateway=0.0362, b2=0.0523, alanine_phi=0.0290, alanine_psi=0.0290, alanine_2d=0.0414)
RAW_T = dict(gateway=("results/paper_campaign/prod/gateway/abf/s9900000.npz", "save_t"),
             b2=("results/paper_campaign/prod/b2/abf/s9910000.npz", "save_t"),
             lta=("results/paper_campaign/prod/lta/abf/s9920000.npz", "save_t"),
             b2_leftwell=("results/paper_campaign/prod/b2_leftwell/abf/s9915000.npz", "save_t"),
             lta_r2=("results/paper_campaign/prod/lta_r2/fr_m8_s1.18/s9920000.npz", "save_t"))


def check(rows, ok, name, detail=""):
    rows.append(dict(check=name, status="PASS" if ok else "FAIL", detail=detail))
    return ok


def note(rows, name, detail):
    rows.append(dict(check=name, status="INFO", detail=detail))


def rel_dev(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))) if a.size else 0.0


def seed_dir(block, m, aid="abf"):
    """The exporter's routing rule (convergence.seed_dir), by arm id."""
    return C.seed_dir(block, m, C.ARM_KEY.get(aid, aid))


def validate_block(block, rows, data, per_seed_json, t1):
    import plot as P
    mp = os.path.join(C.D_META, f"{block}.json")
    if not check(rows, os.path.exists(mp), f"{block}: meta file present"):
        return
    meta = C.jload(mp)
    ex = C.jload(os.path.join(C.D_EXPORT, f"{block}.json"))
    aids = list(meta["arms"])
    keys = [C.ARM_KEY[a] for a in aids]
    want_order = [C.ARM_ID[a] for a in C.ORDER if C.ARM_ID[a] in aids]
    check(rows, aids == want_order, f"{block}: arm order = campaign order", ",".join(aids))
    pal = all(meta["arms"][a]["colour"] == P.PALETTE[C.ARM_KEY[a]] and meta["arms"][a]["label"] == P.LABEL[C.ARM_KEY[a]]
              for a in aids)
    check(rows, pal, f"{block}: figure arms / colours / labels = campaign palette (plot.PALETTE, plot.LABEL)",
          "; ".join(f"{a} {meta['arms'][a]['colour']}" for a in aids))
    for f in meta["figures"]:
        check(rows, os.path.exists(os.path.join(ROOT, f)), f"{block}: figure {os.path.basename(f)} present")
    sup = block in C.SUPP_BLOCKS
    grids = []
    T_ = np.asarray(ex["t"], float)
    metrics = list(C.PANEL) + ([] if sup else list(C.SUPP_METRICS.get(block, ())))
    seeds_ref = None
    for m in metrics:
        p = os.path.join(ROOT, meta["files"][m])
        if not check(rows, os.path.exists(p), f"{block}_{m}.csv present", meta["files"][m]):
            continue
        head, a = C.read_csv(p)
        want = ["t"] + [f"{x}_{q}" for x in aids for q in ("median", "q25", "q75")]
        check(rows, head == want, f"{block}_{m}.csv header", ",".join(head[:4]) + ",...")
        check(rows, a.shape[1] == len(want), f"{block}_{m}.csv {len(want)} numeric columns", str(a.shape))
        nonfin = int((~np.isfinite(a)).sum())
        check(rows, nonfin == 0, f"{block}_{m}.csv all values finite", f"{nonfin} non-finite")
        if m in C.ERROR_METRICS:
            nonpos = int((a[:, 1:] <= 0).sum())
            check(rows, nonpos == 0, f"{block}_{m}.csv strictly positive (log axis)", f"{nonpos} non-positive")
        else:
            nz = int((a[:, 1:] == 0).sum())
            note(rows, f"{block}_{m}.csv zeros (a fraction, not an error; linear axis)", f"{nz} exact zeros kept")
        t = a[:, 0]
        check(rows, bool(np.all(np.diff(t) > 0)), f"{block}_{m}.csv t strictly increasing")
        check(rows, abs(t[-1] - T_FINAL[block]) < 1e-9, f"{block}_{m}.csv final t", f"{t[-1]:g} (expected {T_FINAL[block]:g})")
        check(rows, np.allclose(t, T_, rtol=0, atol=1e-9 * max(1.0, T_FINAL[block])),
              f"{block}_{m}.csv t = the saved grid of the runs (export)", f"{t.size} rows")
        qok = all(np.all(a[:, 2 + 3 * i] <= a[:, 1 + 3 * i] + 1e-15) and np.all(a[:, 1 + 3 * i] <= a[:, 3 + 3 * i] + 1e-15)
                  for i in range(len(aids)))
        check(rows, qok, f"{block}_{m}.csv q25 <= median <= q75 (every arm)")
        grids.append(t)
        # per-seed consistency
        maxdev, allfin, allpos, ngood = 0.0, True, True, True
        sets = []
        for i, aid in enumerate(aids):
            src = "lta" if (block == "lta_r2" and aid == "abf") else block
            ts, X, seeds = C.read_seed_csv(os.path.join(seed_dir(src, m, aid), f"{src}_{m}_{aid}.csv"))
            sets.append(seeds)
            if not np.array_equal(ts, t):
                check(rows, False, f"{block}_{m} {aid}: per-seed time grid = CSV grid")
            q25, med, q75 = C.quartiles(X)
            rec = np.column_stack([med, q25, q75])
            maxdev = max(maxdev, rel_dev(rec, a[:, 1 + 3 * i:4 + 3 * i]))
            allfin &= bool(np.all(np.isfinite(X)))
            if m in C.ERROR_METRICS:
                allpos &= bool(np.all(X > 0))
            ngood &= len(seeds) == len(set(seeds)) == N_SEEDS[block]
        check(rows, maxdev < 1e-8, f"{block}_{m}.csv = quartiles of the per-seed files (every arm)", f"max rel dev {maxdev:.1e}")
        check(rows, allfin, f"{block}_{m} per-seed values finite (no missing seed record)")
        if m in C.ERROR_METRICS:
            check(rows, allpos, f"{block}_{m} per-seed values strictly positive")
        check(rows, ngood and all(s == sets[0] for s in sets), f"{block}_{m} seeds matched across arms, unique, n = {N_SEEDS[block]}",
              f"{sets[0][0]}..{sets[0][-1]}")
        if seeds_ref is None:
            seeds_ref = sets[0]
        check(rows, sets[0] == seeds_ref and all(meta["seeds"][x] == seeds_ref for x in aids),
              f"{block}_{m} same seed set as the other panels and the meta")
        # identity before selection can act
        if block in PRE_SELECTION and m in C.PANEL:
            pre = t < PRE_SELECTION[block] - 1e-12
            ref = C.read_seed_csv(os.path.join(seed_dir("lta" if block == "lta_r2" else block, m),
                                               f"{'lta' if block == 'lta_r2' else block}_{m}_abf.csv"))[1]
            d = 0.0
            for aid in aids:
                src = "lta" if (block == "lta_r2" and aid == "abf") else block
                X = C.read_seed_csv(os.path.join(seed_dir(src, m, aid), f"{src}_{m}_{aid}.csv"))[1]
                d = max(d, float(np.max(np.abs(X[pre] - ref[pre]))) if pre.any() else 0.0)
            check(rows, d == 0.0, f"{block}_{m}: every arm == ABF before selection can act (t < {PRE_SELECTION[block]:g})",
                  f"{int(pre.sum())} saves, max |diff| {d:.1e}")
    if grids:
        check(rows, all(np.array_equal(g, grids[0]) for g in grids), f"{block}: the panels (and supplementary curves) share one time grid")
    # raw grid
    if block in RAW_T:
        rp = os.path.join(data, RAW_T[block][0])
        if os.path.exists(rp):
            with np.load(rp) as z:
                rt = np.asarray(z[RAW_T[block][1]], float)
            check(rows, rt.size == T_.size and np.allclose(rt, T_, rtol=0, atol=1e-12),
                  f"{block}: every CSV row is a raw saved checkpoint (no fabricated / interpolated times)",
                  f"{rt.size} raw saves ({RAW_T[block][0]}) vs {T_.size} rows")
        else:
            note(rows, f"{block}: raw checkpoint comparison", "raw file not available here")
    else:
        note(rows, f"{block}: raw checkpoint comparison", "alanine: the export compared every batch file's `times` with the "
                                                          "block grid (convergence.py export raises on any difference)")
    # statistics against summaries/per_seed.json and Table 1
    t0, T = meta["time_grid"]["window"]["t0"], meta["time_grid"]["window"]["T"]
    PS = per_seed_json.get(block, {})
    dI, dE, nchk = 0.0, 0.0, 0
    Iarm, Earm = {}, {}
    for aid in aids:
        k = C.ARM_KEY[aid]
        src = "lta" if (block == "lta_r2" and aid == "abf") else block
        t, X, seeds = C.read_seed_csv(os.path.join(seed_dir(src, "eF", aid), f"{src}_eF_{aid}.csv"))
        w = (t >= t0 - 1e-12) & (t <= T + 1e-12)
        I = np.trapezoid(X[w], t[w], axis=0) / (t[w][-1] - t[w][0])
        Iarm[k], Earm[k] = dict(zip(seeds, I)), dict(zip(seeds, X[-1]))
        ps = per_seed_json.get(src, {}).get(k, {})
        for j, s in enumerate(seeds):
            v = ps.get(str(s))
            if v is None:
                continue
            dI = max(dI, abs(I[j] - v["I_F"]) / abs(v["I_F"]))
            dE = max(dE, abs(X[-1, j] - v["e_F_T"]) / abs(v["e_F_T"]))
            nchk += 1
    check(rows, nchk == sum(len(meta["seeds"][a]) for a in aids) and dI < 1e-8,
          f"{block}: per-seed I_F (trapezoid of the per-seed e_F CSV over [{t0:g}, {T:g}]) = summaries/per_seed.json",
          f"{nchk} seed-arm pairs, max rel dev {dI:.1e}")
    check(rows, nchk > 0 and dE < 1e-8, f"{block}: per-seed e_F(T) = summaries/per_seed.json", f"max rel dev {dE:.1e}")
    # Table 1, recomputed here from the per-seed CSVs (independent of the build's reproduced_statistics)
    import stats as ST
    q = lambda v: np.percentile(np.asarray(v, float), [25, 50, 75])  # noqa: E731
    for row in t1["arms"]:
        k = row["method"]
        if row["block"] != block or k not in Iarm:
            continue
        sd = sorted(Iarm[k])
        dq = max(float(np.max(np.abs(q([Iarm[k][x] for x in sd]) - row["I_F_quartiles"]) / np.abs(row["I_F_quartiles"]))),
                 float(np.max(np.abs(q([Earm[k][x] for x in sd]) - row["e_F_T_quartiles"]) / np.abs(row["e_F_T_quartiles"]))))
        check(rows, dq < 1e-8 and len(sd) == row["n"], f"{block} {C.ARM_ID[k]}: quartiles of I_F and e_F(T) recomputed from "
              f"the per-seed CSV = table1.json arms", f"n {len(sd)}, max rel dev {dq:.1e}")
    for row in t1["family1"] + t1.get("secondary", []):
        blk = row.get("benchmark", row.get("block"))
        if blk != block or row.get("ref") != "abf" or row.get("metric", "I_F") != "I_F" or row.get("method") not in Iarm \
                or "abf" not in Iarm or "median_G" not in row:
            continue
        sd = sorted(Iarm["abf"])
        G = ST.paired_G(np.array([Iarm[row["method"]][x] for x in sd]), np.array([Iarm["abf"][x] for x in sd]))
        mg, wins = float(np.median(G)), int(np.sum(G < 0))
        check(rows, abs(mg - row["median_G"]) < 1e-8 and wins == row["wins"],
              f"{block} {C.ARM_ID[row['method']]} vs ABF: median G and wins recomputed from the per-seed CSVs = table1.json",
              f"{mg:+.6f} vs {row['median_G']:+.6f}; wins {wins} vs {row['wins']}")
    # frozen selection knobs: frozen.json (via the meta) against the knobs the records carry
    FS = meta.get("frozen_selection", {})
    nk, bad, absent = 0, [], []
    for aid, e in FS.get("arms", {}).items():
        rec = meta["frozen_knobs_per_arm"].get(aid)
        for r in (rec if isinstance(rec, list) else [rec]):
            if not isinstance(r, dict):
                continue
            for k, v in ((e.get("frozen_json") or {}).get("knobs") or {}).items():
                if k not in r:
                    absent.append(f"{aid}.{k}")
                    continue
                nk += 1
                if not math.isclose(float(v), float(r[k]), rel_tol=1e-9):
                    bad.append(f"{aid}.{k} {v} vs {r[k]}")
    check(rows, bool(FS) and FS.get("sha256") == C.sha256_file(os.path.join(ROOT, FS.get("source", "?")))
          and nk > 0 and not bad, f"{block}: frozen.json selection knobs = the knobs stored in the records",
          f"{nk} knob values agree" + (f"; mismatches {bad}" if bad else "")
          + (f"; not stored in the records (taken from frozen.json): {', '.join(sorted(set(absent)))}" if absent else ""))
    # floors / reference levels of the e_xi read-outs (marginal.py)
    import marginal as MG
    eng = C.BLOCKS[block][1]
    s0 = MG.sigma0(eng)
    fx = meta["floors"]["exi"][0]
    check(rows, abs(fx["h"] - s0) < 1e-15 and abs(meta["marginal"]["bandwidth"] - s0) < 1e-15,
          f"{block}: panel (c) bandwidth = the calibration anchor sigma0 (benchmarks.json)", f"h {fx['h']:g}")
    rec = MG.iid_level(eng, s0, fx["N"])
    check(rows, abs(rec - fx["value"]) < 1e-12, f"{block}: e_xi (KDE) iid-uniform level recomputed", f"{rec:.4f}")
    if block in KNOWN_KDE_LEVELS:
        check(rows, abs(rec - KNOWN_KDE_LEVELS[block]) < 3e-4, f"{block}: e_xi (KDE) level sanity (Fourier / Monte "
              "Carlo value)", f"{rec:.4f} vs {KNOWN_KDE_LEVELS[block]}")
    fh = meta["floors"]["exi_hist"][0]
    dim = 2 if eng == "2d" else 1
    rec = C.multinomial_floor(fh["N"], fh["K"] ** dim, fh["w"] ** dim)
    check(rows, abs(rec - fh["value"]) < 1e-12, f"{block}: e_xi raw-histogram floor = sqrt((1 - 1/K)/(N w))",
          f"N {fh['N']}, {fh['K']} cells per axis: {rec:.4f}")
    if block in KNOWN_FLOORS:
        check(rows, abs(rec - KNOWN_FLOORS[block]) < 6e-4, f"{block}: e_xi raw-histogram floor sanity (UROPS value)",
              f"{rec:.4f} vs {KNOWN_FLOORS[block]}")
    for k in ("exi_vs_analyze_max_abs_dev", "exi_hist_vs_l2_uniform_max_rel_dev"):
        check(rows, k in meta["checks"] and meta["checks"][k] < (1e-12 if "abs" in k else 1e-9),
              f"{block}: export check {k}", f"{meta['checks'].get(k)}")
    # smoothing never increases the error: per seed and save, KDE 4/3 sigma0 <= sigma0 <= 2/3 sigma0 <= raw histogram
    worst, nchk = 0.0, 0
    for aid in meta["arms"]:
        if block == "lta_r2" and aid == "abf":
            continue
        X = [C.read_seed_csv(os.path.join(seed_dir(block, m, aid), f"{block}_{m}_{aid}.csv"))[1]
             for m in ("exi_kde_hi", "exi", "exi_kde_lo", "exi_hist")]
        for lo_, hi_ in zip(X[:-1], X[1:]):
            worst = max(worst, float(np.max((lo_ - hi_) / hi_)))
            nchk += lo_.size
    check(rows, worst < 1e-9, f"{block}: e_xi read-outs ordered per seed (KDE 4/3 sigma0 <= sigma0 <= 2/3 sigma0 <= histogram)",
          f"{nchk} comparisons, max relative excess {worst:.1e}")
    if block == "gateway":
        f = [x for x in meta["floors"]["eFp"] if x["drawn"]][0]["value"]
        check(rows, abs(f - 0.0323) < 5e-5, "gateway: e_F' within-bin floor = 0.0323", f"{f:.5f}")
        _, A, _ = C.read_seed_csv(os.path.join(C.D_SEED, "gateway_eFp_abf.csv"))
        _, B, _ = C.read_seed_csv(os.path.join(C.D_SEED_SUPP, "gateway_eFp_stat_abf.csv"))
        d = float(np.max(np.abs(A ** 2 - (B ** 2 + f * f)) / A ** 2))
        check(rows, d < 1e-8, "gateway: floor-removed curve obeys e_Fp^2 = e_Fp_stat^2 + floor^2 (per seed, ABF)",
              f"max rel dev {d:.1e}")
    if block == "alanine_2d":
        c = meta["checks"]
        check(rows, abs(c["eF_floor_2d_recomputed"] - 0.559) < 5e-4, "alanine_2d: e_F reference-noise floor recomputed "
              "from the bootstrap s.e. = documented 0.559", f"{c['eF_floor_2d_recomputed']:.4f}")
        check(rows, c["reference_F2_csv_max_dev_after_shift"] < 1e-9, "alanine_2d: s.e. file's F2 = the campaign reference")
    if block in ("alanine_phi", "alanine_psi"):
        cv = block.split("_")[1]
        c = meta["checks"]
        ok = c[f"reference_1d_{cv}_F_max_dev_after_shift"] < 1e-9 and c[f"reference_1d_{cv}_eq_weight_max_dev"] < 1e-12 \
            and c[f"reference_1d_{cv}_mask_equal"]
        check(rows, ok, f"{block}: reference_1d.json F, mask and weight = the campaign e_F reference (floor applies)",
              f"F {c[f'reference_1d_{cv}_F_max_dev_after_shift']:.1e}, w {c[f'reference_1d_{cv}_eq_weight_max_dev']:.1e}")
    if C.BLOCKS[block][0] == "ala":
        check(rows, meta["checks"]["marg_hist_count_max_dev"] < 1e-3,
              f"{block}: marg_hist * N are integer walker counts summing to N",
              f"max |p N - rint(p N)| {meta['checks']['marg_hist_count_max_dev']:.1e}")
    else:
        check(rows, bool(meta["checks"].get("hist_sum_equals_N")), f"{block}: hist_inst rows sum to N (every run)")
    u = meta["units"]
    check(rows, all(k in u for k in ("t", "eF", "eFp", "exi")), f"{block}: units recorded for t and the three errors")
    check(rows, all(k in meta for k in ("marginal", "definitions", "floors", "provenance", "config")),
          f"{block}: marginal type, definitions, floors, provenance and configuration recorded")


W10_TOKENS = (C.W10, "ABF-w10")


def _has_w10(text):
    return any(k in text for k in W10_TOKENS)


def validate_w10_free(rows):
    """No main CSV, per-seed file, figure or meta lists the strong-ABF configuration (it is supplementary).  The
    exporter's own record meta/_export/*.json keeps every exported arm and is not a figure meta."""
    def head(p):
        with open(p) as fh:
            return fh.readline()
    groups = [("data/*.csv headers", C.D_DATA, ".csv", "header"),
              ("data_supplementary/*.csv headers except *_abf_w10.csv", C.D_SUPP, ".csv", "header_nw10"),
              ("per_seed/ file names", C.D_SEED, ".csv", "name"),
              ("figures/ file names (main figures)", C.D_FIG, None, "name"),
              ("figures/supplementary/ file names except *_with_abf_w10", os.path.join(C.D_FIG, "supplementary"), None,
               "name_nw10"),
              ("meta/<block>.json (figure metas; full text)", C.D_META, ".json", "text"),
              ("wallclock/data/*.csv names and headers", C.D_WC_DATA, ".csv", "name+header"),
              ("wallclock/per_seed/ file names", C.D_WC_SEED, ".csv", "name"),
              ("wallclock/meta/<system>.json (figure metas; full text)", C.D_WC_META, ".json", "text"),
              ("wallclock/figures/ file names (main figures)", os.path.join(C.D_WC, "figures"), None, "name")]
    for label, d, ext, mode in groups:
        files = sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)) and (ext is None or f.endswith(ext)))
        bad = []
        for f in files:
            p = os.path.join(d, f)
            if mode == "name" and _has_w10(f):
                bad.append(f)
            elif mode == "name_nw10" and _has_w10(f) and "_with_abf_w10." not in f:
                bad.append(f)
            elif mode == "header" and _has_w10(head(p)):
                bad.append(f)
            elif mode == "header_nw10" and not f.endswith(f"_{C.W10}.csv") and _has_w10(head(p)):
                bad.append(f)
            elif mode == "text" and _has_w10(open(p).read()):
                bad.append(f)
            elif mode == "name+header" and (_has_w10(f) or _has_w10(head(p))):
                bad.append(f)
        check(rows, bool(files) and not bad, f"main package free of ABF-w10: {label}",
              f"{len(files)} files" + (f"; listing it: {', '.join(bad)}" if bad else ""))


def validate_w10(block, rows, per_seed_json, t1):
    """The supplementary ABF-w10 files of one alanine block: present, well-formed, paired with the main arms, equal to
    the quartiles of their per-seed files and to table1.json (arm quartiles, secondary comparisons <block>_vs_w10)."""
    import plot as P
    import stats as ST
    mp = os.path.join(C.D_META_SUPP, f"{block}_{C.W10}.json")
    if not check(rows, os.path.exists(mp), f"{block} ABF-w10: supplementary meta present", os.path.relpath(mp, C.OUTC)):
        return
    S = C.jload(mp)
    main = C.jload(os.path.join(C.D_META, f"{block}.json"))
    ex = C.jload(os.path.join(C.D_EXPORT, f"{block}.json"))
    T_ = np.asarray(ex["t"], float)
    check(rows, list(S["arms"]) == [C.W10] and S["arms"][C.W10]["colour"] == P.PALETTE[C.W10]
          and S["arms"][C.W10]["label"] == P.LABEL[C.W10] and S["status"].startswith("SUPPLEMENTARY"),
          f"{block} ABF-w10: supplementary meta lists ABF-w10 only, labelled SUPPLEMENTARY, campaign palette",
          S["arms"][C.W10]["colour"])
    for f in S["figures"]:
        check(rows, os.path.exists(os.path.join(ROOT, f)) and "supplementary" in f,
              f"{block} ABF-w10: supplementary figure {os.path.basename(f)} present")
    seeds_main = main["seeds"]["abf"]
    check(rows, S["seeds"][C.W10] == seeds_main, f"{block} ABF-w10: same {len(seeds_main)} paired seeds as the main arms")
    for m in list(C.PANEL) + list(C.SUPP_METRICS.get(block, ())):
        rel = os.path.join("data_supplementary", f"{block}_{m}_{C.W10}.csv")
        p = os.path.join(C.OUTC, rel)
        if not check(rows, os.path.exists(p) and S["files"].get(m) == os.path.relpath(p, ROOT),
                     f"{block} ABF-w10: {rel} present (and in its meta)"):
            continue
        head, a = C.read_csv(p)
        want = ["t", f"{C.W10}_median", f"{C.W10}_q25", f"{C.W10}_q75"]
        ok = head == want and a.shape[1] == 4 and bool(np.all(np.isfinite(a)))
        ok &= bool(np.all(a[:, 1:] > 0)) if m in C.ERROR_METRICS else True
        ok &= bool(np.all(a[:, 2] <= a[:, 1] + 1e-15) and np.all(a[:, 1] <= a[:, 3] + 1e-15))
        ok &= np.allclose(a[:, 0], T_, rtol=0, atol=1e-9 * max(1.0, T_FINAL[block]))
        check(rows, ok, f"{block} ABF-w10 {m}: 4-column schema, finite, q25 <= median <= q75, t = the saved grid",
              f"{a.shape[0]} rows")
        sp = os.path.join(seed_dir(block, m, C.W10), f"{block}_{m}_{C.W10}.csv")
        if not check(rows, os.path.exists(sp) and C.D_SEED_SUPP in sp, f"{block} ABF-w10 {m}: per-seed file in "
                     "per_seed_supplementary/", os.path.relpath(sp, C.OUTC)):
            continue
        ts, X, seeds = C.read_seed_csv(sp)
        q25, med, q75 = C.quartiles(X)
        d = rel_dev(np.column_stack([med, q25, q75]), a[:, 1:4])
        check(rows, d < 1e-8 and np.array_equal(ts, a[:, 0]) and seeds == seeds_main,
              f"{block} ABF-w10 {m}: CSV = quartiles of its per-seed file (paired seeds)", f"max rel dev {d:.1e}")
        if m in C.PANEL and block in PRE_SELECTION:
            pre = ts < PRE_SELECTION[block] - 1e-12
            R = C.read_seed_csv(os.path.join(seed_dir(block, m, "abf"), f"{block}_{m}_abf.csv"))[1]
            dd = float(np.max(np.abs(X[pre] - R[pre]))) if pre.any() else 0.0
            check(rows, dd == 0.0, f"{block} ABF-w10 {m}: == ABF before selection can act (t < {PRE_SELECTION[block]:g})",
                  f"{int(pre.sum())} saves, max |diff| {dd:.1e}")
    # per-seed I_F and e_F(T); table1.json arm quartiles and secondary comparisons
    t0, T = S["time_grid"]["window"]["t0"], S["time_grid"]["window"]["T"]
    I, E = {}, {}
    for k in C.ORDER:
        aid = C.ARM_ID[k]
        p = os.path.join(seed_dir(block, "eF", aid), f"{block}_eF_{aid}.csv")
        if not os.path.exists(p):
            continue
        t, X, seeds = C.read_seed_csv(p)
        w = (t >= t0 - 1e-12) & (t <= T + 1e-12)
        Iv = np.trapezoid(X[w], t[w], axis=0) / (t[w][-1] - t[w][0])
        I[k], E[k] = dict(zip(seeds, Iv)), dict(zip(seeds, X[-1]))
    if not check(rows, C.W10 in I, f"{block} ABF-w10: per-seed e_F file present"):
        return
    ps = per_seed_json.get(block, {}).get(C.W10, {})
    dI = max((abs(I[C.W10][s] - ps[str(s)]["I_F"]) / abs(ps[str(s)]["I_F"]) for s in I[C.W10] if str(s) in ps), default=1.0)
    dE = max((abs(E[C.W10][s] - ps[str(s)]["e_F_T"]) / abs(ps[str(s)]["e_F_T"]) for s in E[C.W10] if str(s) in ps),
             default=1.0)
    n = sum(1 for s in I[C.W10] if str(s) in ps)
    check(rows, n == len(seeds_main) and dI < 1e-8 and dE < 1e-8,
          f"{block} ABF-w10: per-seed I_F and e_F(T) = summaries/per_seed.json", f"{n} seeds, max rel dev {max(dI, dE):.1e}")
    q = lambda v: np.percentile(np.asarray(v, float), [25, 50, 75])  # noqa: E731
    row = next((r for r in t1["arms"] if r["block"] == block and r["method"] == C.W10), None)
    if check(rows, row is not None, f"{block} ABF-w10: table1.json arms row present"):
        sd = sorted(I[C.W10])
        dq = max(float(np.max(np.abs(q([I[C.W10][x] for x in sd]) - row["I_F_quartiles"]) / np.abs(row["I_F_quartiles"]))),
                 float(np.max(np.abs(q([E[C.W10][x] for x in sd]) - row["e_F_T_quartiles"]) / np.abs(row["e_F_T_quartiles"]))))
        check(rows, dq < 1e-8 and len(sd) == row["n"], f"{block} ABF-w10: quartiles of I_F and e_F(T) recomputed from the "
              "supplementary per-seed CSV = table1.json arms", f"n {len(sd)}, max rel dev {dq:.1e}")
    sec = [r for r in t1.get("secondary", []) if r.get("block") == f"{block}_vs_w10" and r.get("metric", "I_F") == "I_F"]
    check(rows, len(sec) == 5, f"{block} ABF-w10: table1.json holds its 5 secondary comparisons ({block}_vs_w10)",
          f"{len(sec)} rows")
    for r in sec:
        sd = sorted(I[r["ref"]])
        G = ST.paired_G(np.array([I[r["method"]][x] for x in sd]), np.array([I[r["ref"]][x] for x in sd]))
        mg, wins = float(np.median(G)), int(np.sum(G < 0))
        check(rows, abs(mg - r["median_G"]) < 1e-8 and wins == r["wins"],
              f"{block} {C.LABEL[r['method']]} vs {C.LABEL[r['ref']]}: median G and wins recomputed from the per-seed "
              "CSVs = table1.json (secondary)", f"{mg:+.6f} vs {r['median_G']:+.6f}; wins {wins} vs {r['wins']}")
    rs = S["reproduced_statistics"]
    check(rows, len(rs.get("secondary", [])) == len(sec) and all(x["abs_dev"] < 1e-8 for x in rs["secondary"]),
          f"{block} ABF-w10: the build's reproduced secondary comparisons agree with table1.json")


def load_raw(system, view, aid, x, d=None):
    """{seed: (force_evals, wall_s, e_F)} from the wide pair or the long raw file of one arm and view."""
    d = d or C.D_WC_SEED
    if x["raw_format"] == "wide":
        fe, E, seeds = C.read_seed_csv(os.path.join(d, f"{system}_{view}_eF_{aid}.csv"))
        fe2, Wm, seeds2 = C.read_seed_csv(os.path.join(d, f"{system}_{view}_wall_{aid}.csv"))
        if seeds != seeds2 or not np.array_equal(fe, fe2):
            return {}
        return {s: (fe, Wm[:, j], E[:, j]) for j, s in enumerate(seeds)}
    head, a = C.read_csv(os.path.join(d, f"{system}_{view}_raw_{aid}.csv"))
    out = {}
    for s in np.unique(a[:, 0]).astype(int):
        r = a[a[:, 0] == s]
        out[int(s)] = (r[:, 2], r[:, 3], r[:, 4])
    return out


def validate_wallclock(rows, data):
    wj = os.path.join(ROOT, "results", "paper_campaign", "summaries", "wallclock.json")
    W = C.jload(wj) if os.path.exists(wj) else {}
    for system in C.WC_SYSTEMS:
        mp = os.path.join(C.D_WC_META, f"{system}.json")
        if not check(rows, os.path.exists(mp), f"wallclock {system}: meta present"):
            continue
        M = C.jload(mp)
        nexp = len(M["info"]["seeds"])
        check(rows, os.path.exists(os.path.join(C.D_WC, "figures", f"{system}.png")), f"wallclock {system}: figure present")
        if M["complete"]:
            check(rows, True, f"wallclock {system}: every arm and view holds all {nexp} confirmation seeds")
        else:
            note(rows, f"wallclock {system}: PROVISIONAL", "seeds per view and arm: " + "; ".join(
                f"{v} " + ", ".join(f"{a} {x['n']}/{nexp}" for a, x in M["views"][v]["arms"].items()) for v in M["views"]))
        validate_wc_views(rows, system, M, W, False)
        # the strong-ABF configuration: required wherever summaries/wallclock.json holds it
        S_ = W.get("systems", {}).get(system, {})
        has = any(C.W10 in S_.get("views", {}).get(v, {}) for v in ("fixed", "chosen"))
        sp = os.path.join(C.D_WC_META_SUPP, f"{system}_{C.W10}.json")
        if has or os.path.exists(sp):
            if not check(rows, os.path.exists(sp), f"wallclock {system} ABF-w10: supplementary meta present",
                         os.path.relpath(sp, C.OUTC)):
                continue
            MS = C.jload(sp)
            check(rows, MS["status"].startswith("SUPPLEMENTARY") and all(
                list(v["arms"]) == [C.W10] for v in MS["views"].values()) and set(MS["views"]) == {"fixed", "chosen"},
                  f"wallclock {system} ABF-w10: supplementary meta lists ABF-w10 only, both views, labelled SUPPLEMENTARY")
            check(rows, os.path.exists(os.path.join(C.D_WC, "figures", "supplementary", f"{system}_with_{C.W10}.png")),
                  f"wallclock {system} ABF-w10: supplementary figure present")
            ws, wsm = MS["info"].get("w_star", {}), M["info"].get("w_star", {})
            check(rows, ws.get("W_star_s") == wsm.get("W_star_s") and ws.get("argmin_arm") == wsm.get("argmin_arm")
                  and C.W10 in ws.get("arms", {}), f"wallclock {system}: W* unchanged by the split (main and "
                  "supplementary metas; full record in the supplementary one)", f"W* {wsm.get('W_star_s')} s, argmin "
                  f"{wsm.get('argmin_arm')}")
            validate_wc_views(rows, system, MS, W, True)


def validate_wc_views(rows, system, M, W, supp):
    """Per view and arm of one wallclock meta (main: data/ and per_seed/; supp: the ABF-w10 files in
    data_supplementary/ and per_seed_supplementary/, on the main wall grid)."""
    tag = f"wallclock {system}" + (" ABF-w10" if supp else "")
    dseed = C.D_WC_SEED_SUPP if supp else C.D_WC_SEED
    ddata = C.D_WC_DATA_SUPP if supp else C.D_WC_DATA
    for view, V in M["views"].items():
        if supp:
            aid0 = next(iter(V["arms"]))
            p = os.path.join(ddata, f"{system}_{view}_eF_vs_wall_{aid0}.csv")
        else:
            p = os.path.join(ddata, f"{system}_{view}_eF_vs_wall.csv")
        if not check(rows, os.path.exists(p), f"{tag} {view}: e_F vs wall CSV present", os.path.relpath(p, C.OUTC)):
            continue
        head, a = C.read_csv(p)
        if supp:
            hm, am = C.read_csv(os.path.join(C.D_WC_DATA, f"{system}_{view}_eF_vs_wall.csv"))
            check(rows, np.array_equal(am[:, 0], a[:, 0]) and head == ["w"] + [f"{aid0}_{q}" for q in
                                                                              ("median", "q25", "q75")],
                  f"{tag} {view}: same wall grid as the main CSV; 4-column schema", f"{a.shape[0]} points")
        w = a[:, 0]
        check(rows, bool(np.all(np.isfinite(a)) and np.all(a[:, 1:] > 0)), f"wallclock {system} {view}: finite, positive")
        check(rows, bool(np.all(np.diff(w) > 0)), f"wallclock {system} {view}: wall grid strictly increasing")
        dev_q, dev_raw = 0.0, 0.0
        for i, (aid, x) in enumerate(V["arms"].items()):
            ws, S, seeds = C.read_seed_csv(os.path.join(dseed, f"{system}_{view}_eF_wall_{aid}.csv"))
            q25, med, q75 = C.quartiles(S)
            col = head.index(f"{aid}_median")
            dev_q = max(dev_q, rel_dev(np.column_stack([med, q25, q75]), a[:, col:col + 3]))
            raw = load_raw(system, view, aid, x, dseed)
            s1 = sorted(raw)
            check(rows, s1 == seeds and seeds == x["seeds"], f"{tag} {view} {aid}: seed sets agree "
                  f"({x['raw_format']} raw file)", f"n {len(seeds)}")
            R = np.empty_like(S)
            for j, s in enumerate(seeds):
                fe_s, wall_s, e_s = raw[s]
                k = np.searchsorted(wall_s, ws, side="right") - 1
                R[:, j] = np.where(k < 0, x["e_flat"][str(s)], e_s[np.clip(k, 0, None)])
            dev_raw = max(dev_raw, rel_dev(R, S))
            fq = os.path.join(ddata, f"{system}_{view}_eF_vs_force_{aid}.csv")
            hf, af = C.read_csv(fq)
            kc = x["n_saves_force_view"]
            fe = raw[seeds[0]][0]
            E = np.stack([raw[s][2][:kc] for s in seeds], 1)
            q25, med, q75 = C.quartiles(E[:kc])
            ok = np.allclose(af[:, 0], fe[:kc], rtol=1e-9) and rel_dev(np.column_stack([med, q25, q75]), af[:, 1:4]) < 1e-8
            check(rows, ok, f"{tag} {view} {aid}: e_F vs force-evaluation CSV = quartiles of the raw "
                            f"per-save matrix", f"{kc} saves")
        check(rows, dev_q < 1e-8, f"{tag} {view}: wall CSV = quartiles of the per-seed step curves",
              f"max rel dev {dev_q:.1e}")
        check(rows, dev_raw < 1e-8, f"{tag} {view}: per-seed step curves = zero-order hold of the raw "
                                    f"(wall, e_F) saves", f"max rel dev {dev_raw:.1e}")
        S_ = W.get("systems", {}).get(system)
        if S_ and M["complete"] and S_.get("complete") and not all(
                x["method"] in S_.get("views", {}).get(view, {}) for x in V["arms"].values()):
            note(rows, f"{tag} {view}: Figure 5 comparison", "skipped: summaries/wallclock.json lacks "
                 "an arm of this view")
        elif S_ and M["complete"] and S_.get("complete"):
            g = np.array([float(v) for v in S_["grid"]])
            dmax, n = 0.0, 0
            for aid, x in V["arms"].items():
                cur = S_["views"][view][x["method"]]["curve"]
                q50 = np.array([float(v) if v not in ("nan", None) else np.nan for v in cur["q50"]])
                for gi, gv in enumerate(g):
                    if not np.isfinite(q50[gi]):
                        continue
                    j = np.flatnonzero(np.abs(w - gv) <= 1e-5 * gv)
                    if j.size:
                        dmax = max(dmax, abs(a[j[0], head.index(f"{aid}_median")] - q50[gi]) / q50[gi])
                        n += 1
            check(rows, n > 0 and dmax < 2e-5, f"{tag} {view}: medians = Figure 5 curves "
                  "(summaries/wallclock.json, 6 significant digits) wherever Figure 5 is defined", f"{n} points, max rel dev {dmax:.1e}")
        elif S_:
            note(rows, f"{tag} {view}: Figure 5 comparison", "skipped: summaries/wallclock.json was written "
                 "while this confirmation was incomplete (it is re-made with analyze.py --wallclock)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("PC_DATA_ROOT", C.MAIN_TREE))
    a = ap.parse_args()
    per_seed_json = C.jload(os.path.join(ROOT, "results", "paper_campaign", "summaries", "per_seed.json"))
    t1 = C.jload(os.path.join(ROOT, "results", "paper_campaign", "analysis", "prod", "table1.json"))
    out = []
    for block in C.MAIN + C.SUPP_BLOCKS:
        r = []
        validate_block(block, r, a.data, per_seed_json, t1)
        out.append((block, r))
    r = []
    validate_wallclock(r, a.data)
    out.append(("wallclock (Experiment II)", r))
    r = []
    validate_w10_free(r)
    for block in C.MAIN:
        ex = C.jload(os.path.join(C.D_EXPORT, f"{block}.json"))
        if C.W10 in ex["arms"]:
            validate_w10(block, r, per_seed_json, t1)
    out.append(("Supplementary: strong-ABF configuration ABF-w10 (main files free of it; its own files)", r))
    n_fail = sum(1 for _, r in out for x in r if x["status"] == "FAIL")
    n_pass = sum(1 for _, r in out for x in r if x["status"] == "PASS")
    C.jdump(dict(n_pass=n_pass, n_fail=n_fail, checks={b: r for b, r in out}), os.path.join(C.OUTC, "validation_results.json"))
    L = ["# Validation report (generated by `scripts/paper_campaign/validate_convergence.py`)", "",
         f"**{n_pass} checks passed, {n_fail} failed.** INFO lines are reported values, not checks.", "",
         "Per-seed Table 1 values are not stored in `table1.json` (it holds arm quartiles and paired medians), so the "
         "per-seed integrated and final errors are checked against `results/paper_campaign/summaries/per_seed.json` "
         "(the Phase 6 reduction, itself verified against Table 1 with deviation 0), and the arm quartiles and the "
         "family-1 median G against `table1.json` directly.", ""]
    for b, r in out:
        nf = sum(1 for x in r if x["status"] == "FAIL")
        L += [f"## {b} — {'PASS' if nf == 0 and r else ('FAIL' if r else 'MISSING')}", "", "| check | status | detail |",
              "|---|---|---|"]
        L += [f"| {x['check']} | {x['status']} | {x['detail']} |" for x in r]
        L.append("")
    open(os.path.join(C.OUTC, "VALIDATION_REPORT.md"), "w").write("\n".join(L) + "\n")
    print(f"{n_pass} PASS, {n_fail} FAIL")
    for b, r in out:
        for x in r:
            if x["status"] == "FAIL":
                print(f"  FAIL {x['check']}: {x['detail']}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
