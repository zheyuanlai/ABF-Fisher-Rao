#!/usr/bin/env python3
"""Paper campaign Phase 3, alanine calibration (B4 phi, B5 psi, B6 (phi, psi)) on the A100: the frozen rule of the CPU
benchmarks (calibrate.pending_rungs / calibrate.freeze, plan section 4.2, same ladder, thresholds and tie rule), on
GPU stage files.

    python scripts/paper_campaign/calibrate_alanine.py stages            # write the pilot stage files
    python scripts/paper_campaign/calibrate_alanine.py decide [--write]  # rung tables, decision.json per CV;
                                                                         # --write adds the pending rungs as stages
`decide` needs Python >= 3.12 (the historical analysis helpers): run it in the ltafl env
(scripts/laplacian_baselines/nscc/env.sh); `stages` runs in either env.

State: configs/paper_campaign/alanine_pilot_rungs.json lists every rung asked for so far (first pass, then the rungs
`decide --write` adds); `stages` turns it into configs/paper_campaign/alanine_pilot_{1d,2d}.yaml, one stage per
(CV, method, rung), named pilot_<cv>_<method>_m<mult>_s<sigma>, plus pilot_<cv>_abf.  Stages never change once written
(a new rung is a new stage; finished runs are skipped by the runners).

Per CV: 8 pilot seeds (phi 9830000-07, psi 9831000-07, 2-D 9832000-07), never smoke, reference or production seeds;
one initial ensemble (C7eq, 20 ps thermalisation; init cache results/paper_campaign/alanine/init/pilot_<cv>.npz) and
one Langevin stream (rng_seed = the first pilot seed) shared by every stage, so all rungs are paired by seed.
Knobs: cells.dose_knobs (FR / Linear: gamma = gamma_0 mult m(sigma_0) / m(sigma); Diffusion: gamma_0, a = mult ratio /
lambda_1).  SMC-FR is not tuned.

Per seed: I_F under the equilibrium weight over [1, 100] ps (the objective) and under the uniform weight (reported);
e_F(t) = aligned L2 of the PMF against the 2-D MBAR reference (marginal for 1-D), analyze_alanine_burnin
._aligned_l2_batch; turnover R = total_events / N; safety from the engine's windowed genealogy (6 ps lineage window):
ess_win_min = min over saves in [1, 100] ps of ess_age, maxfam_win_max = max over the same saves of wmax_age.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import calibrate as C  # noqa: E402
import cells  # noqa: E402

CVS = ("phi", "psi", "2d")
PILOT = {"phi": list(range(9830000, 9830008)), "psi": list(range(9831000, 9831008)),
         "2d": list(range(9832000, 9832008))}
INIT_SEED = {"phi": 9830, "psi": 9831, "2d": 9832}
STATE = os.path.join(ROOT, "configs", "paper_campaign", "alanine_pilot_rungs.json")
OUT_ROOT = "results/paper_campaign/alanine"
OUT = os.path.join(ROOT, "results", "paper_campaign", "calibration")
WINDOW = (1.0, 100.0)


def stage_name(cv, m, mult=None, sigma=None):
    return f"pilot_{cv}_abf" if m == "abf" else f"pilot_{cv}_{m}_m{mult:.6g}_s{sigma:g}"


def first_pass():
    A = cells.benchmarks()["alanine"]
    return {cv: [[m, mu, sg] for m in C.TUNED for sg in A["sigma_rungs"] for mu in C.MULTS] for cv in CVS}


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return dict(doc="alanine pilot rungs asked for so far [method, mult, sigma]; written by "
                    "scripts/paper_campaign/calibrate_alanine.py", rungs=first_pass())


def write_stages(state):
    try:
        import yaml
    except ImportError:              # the ltafl env (Python 3.12, needed by the historical analysis helpers) has no
        yaml = None                  # yaml: write JSON, which is valid YAML and loads the same in the runners
    A = cells.benchmarks()["alanine"]
    with open(STATE, "w") as f:
        json.dump(state, f, indent=1)
        f.write("\n")
    for kind, cvs in (("1d", ("phi", "psi")), ("2d", ("2d",))):
        base = dict(A["base_1d" if kind == "1d" else "base_2d"])
        base.update(init_equil_ps=A["init"]["init_equil_ps"])
        stages = {}
        for cv in cvs:
            ov0 = dict(rng_seed=PILOT[cv][0])
            if kind == "1d":
                ov0["cv"] = cv
            common = dict(seeds=PILOT[cv], init="c7eq", init_seed=INIT_SEED[cv])
            stages[stage_name(cv, "abf")] = dict(methods=["abf"], **common, overrides=dict(ov0))
            for m, mu, sg in state["rungs"][cv]:
                ov = dict(ov0, **cells.dose_knobs(A, m, mu, sg))
                stages[stage_name(cv, m, mu, sg)] = dict(methods=[cells.ALANINE_METHOD[m]], **common, overrides=ov)
        cfg = dict(experiment_name=f"paper_campaign_alanine_pilot_{kind}", output_root=OUT_ROOT,
                   reference="results/alanine/reference/reference.npz", stage=next(iter(stages)), base=base,
                   stages=stages)
        path = os.path.join(ROOT, "configs", "paper_campaign", f"alanine_pilot_{kind}.yaml")
        tmp = path + ".tmp"                  # atomic replace: running workers read this file at every stage start
        with open(tmp, "w") as f:
            f.write("# Paper campaign Phase 3, alanine calibration pilot (plan section 4.2).\n# GENERATED by "
                    "scripts/paper_campaign/calibrate_alanine.py from configs/paper_campaign/benchmarks.json and "
                    "alanine_pilot_rungs.json; edit those, not this file.\n")
            if yaml is not None:
                yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=None, width=118)
            else:
                json.dump(cfg, f, indent=1)
                f.write("\n")
        os.replace(tmp, path)
        print(f"wrote {os.path.relpath(path, ROOT)}: {len(stages)} stages")


def _integ(t, e, t0, t1):
    m = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)
    return float(np.trapezoid(e[m], t[m]) / (t[m][-1] - t[m][0]))


def _refs():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import analyze_alanine_1d as A1
    import analyze_alanine_burnin as AB
    import analyze_alanine_histogram as AH
    refs = A1.references()
    rmeta = json.load(open(os.path.join(os.path.dirname(AH.REF), "meta.json")))
    pk2 = AH.build_masks(np.load(AH.REF, allow_pickle=True)["F"], float(rmeta["kT_kJ"]))
    out = {}
    for cv in ("phi", "psi"):
        pk = refs[cv]["pack"]
        out[cv] = (pk["F"], pk["weights"]["equilibrium"], np.where(np.isfinite(pk["F"]), 1.0, 0.0))
    out["2d"] = (pk2["F"], pk2["weights"]["equilibrium"], pk2["weights"]["uniform8"])
    return out, AB._aligned_l2_batch


def summarise(path, ref, l2):
    """{seed: summary} of one pilot run file (R seeds in one batch)."""
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    F, wE, wU = ref
    pmf = np.asarray(d["pmf"], float)
    t = np.asarray(d["times"], float)
    eE, eU = l2(pmf, F, wE), l2(pmf, F, wU)                     # (S, R)
    win = (t >= WINDOW[0] - 1e-9) & (t <= WINDOW[1] + 1e-9)
    ess = np.asarray(d["ess_age"], float)
    fam = np.asarray(d["wmax_age"], float) if "wmax_age" in d.files else np.full_like(ess, np.nan)
    ev = np.asarray(d["total_events"], float)
    N = float(meta["n_replicas"])
    out = {}
    for r, s in enumerate(np.asarray(d["seeds"]).tolist()):
        out[int(s)] = dict(I_F=_integ(t, eE[:, r], *WINDOW), I_F_u=_integ(t, eU[:, r], *WINDOW), e_F_T=float(eE[-1, r]),
                           R=float(ev[r]) / N, ess_win_min=float(ess[win, r].min()),
                           maxfam_win_max=float(fam[win, r].max()),
                           nearclip_frac=float(np.asarray(d["sel_nearclip_frac"])[r]) if "sel_nearclip_frac" in d.files
                           else float("nan"), t_end=float(t[-1]))
    return out, meta


def rung_rows(cv, refs, l2):
    """{(method, mult, sigma): {seed: summary}} of every finished pilot stage of one CV."""
    state = load_state()
    want = [("abf", 1.0, 0.0)] + [tuple(r) for r in state["rungs"][cv]]
    rows = {}
    for m, mu, sg in want:
        st = stage_name(cv, "abf") if m == "abf" else stage_name(cv, m, mu, sg)
        files = glob.glob(os.path.join(ROOT, OUT_ROOT, st, "raw", "*.npz"))
        if len(files) != 1:
            continue
        per, meta = summarise(files[0], refs[cv], l2)
        if abs(per[next(iter(per))]["t_end"] - 100.0) > 1e-6:
            continue                                            # incomplete run file
        rows[(m, float(mu), float(sg))] = per
    return rows


def decide(cv, refs, l2):
    A = cells.benchmarks()["alanine"]
    s0 = float(A["selection_anchor"]["sigma0"])
    seeds = PILOT[cv]
    rows = rung_rows(cv, refs, l2)
    abf = rows.get(("abf", 1.0, 0.0), {})
    anchor = rows.get(("fr", 1.0, s0), {})
    if set(abf) != set(seeds) or set(anchor) != set(seeds):
        raise SystemExit(f"alanine {cv}: ABF arm or FR anchor incomplete")
    R_floor = C.ACTIVITY * float(np.median([anchor[s]["R"] for s in seeds]))
    rungs, incomplete = [], []
    state = load_state()
    for m, mu, sg in state["rungs"][cv]:
        per = rows.get((m, float(mu), float(sg)))
        if per is None or set(per) != set(seeds):
            incomplete.append([m, mu, sg])
            continue
        ratio = [per[s]["I_F"] / abf[s]["I_F"] for s in seeds]
        rec = dict(method=m, mult=float(mu), sigma=float(sg), ratio_median=float(np.median(ratio)), ratios=ratio,
                   wins=int(sum(r < 1.0 for r in ratio)),
                   ratio_u_median=float(np.median([per[s]["I_F_u"] / abf[s]["I_F_u"] for s in seeds])),
                   R_median=float(np.median([per[s]["R"] for s in seeds])),
                   ess_min_median=float(np.median([per[s]["ess_win_min"] for s in seeds])),
                   maxfam_max_median=float(np.median([per[s]["maxfam_win_max"] for s in seeds])),
                   e_F_T_ratio_median=float(np.median([per[s]["e_F_T"] / abf[s]["e_F_T"] for s in seeds])),
                   nearclip_median=float(np.median([per[s]["nearclip_frac"] for s in seeds])),
                   kappa=cells.kappa_of(A, m, cells.dose_knobs(A, m, mu, sg)))
        rec["safe"] = bool(rec["ess_min_median"] >= C.ESS_MIN and rec["maxfam_max_median"] <= C.MAXFAM_MAX)
        rec["active"] = bool(rec["R_median"] >= R_floor)
        rec["eligible"] = rec["safe"] and rec["active"]
        rungs.append(rec)
    out = dict(benchmark=f"alanine_{cv}", rule="calibrate.py (plan section 4.2), objective equilibrium-weighted I_F "
               "over [1, 100] ps", pilot_seeds=seeds, activity_floor_R=R_floor,
               abf_I_F_median=float(np.median([abf[s]["I_F"] for s in seeds])), rungs=rungs, incomplete=incomplete,
               methods={})
    pending = []
    for m in C.TUNED:
        mr = [r for r in rungs if r["method"] == m]
        need = C.pending_rungs(mr) if mr else []
        pending += [[m, mu, sg] for (mu, sg) in need]
        out["methods"][m] = dict(frozen=C.freeze(mr) if mr else None, pending=[[m, mu, sg] for (mu, sg) in need],
                                 final=bool(not need and not incomplete))
    os.makedirs(os.path.join(OUT, f"alanine_{cv}"), exist_ok=True)
    with open(os.path.join(OUT, f"alanine_{cv}", "decision.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"alanine {cv}: activity floor R {R_floor:.4g}; ABF I_F median {out['abf_I_F_median']:.4g}; "
          f"incomplete {len(incomplete)}")
    for m, d in out["methods"].items():
        fz = d["frozen"]
        best = "none" if fz is None else "mult %g sigma %g ratio %.3f R %.3g" % (fz["mult"], fz["sigma"],
                                                                                 fz["ratio_median"], fz["R_median"])
        print(f"  {m:10s} best {best}  pending {d['pending']}")
    return pending, incomplete


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stages")
    d = sub.add_parser("decide")
    d.add_argument("--write", action="store_true")
    d.add_argument("--cv", nargs="*", default=list(CVS))
    a = ap.parse_args()
    if a.cmd == "stages":
        write_stages(load_state())
        return
    refs, l2 = _refs()
    state = load_state()
    added = 0
    for cv in a.cv:
        try:
            pend, incomplete = decide(cv, refs, l2)
        except SystemExit as e:
            print(f"alanine {cv}: not decided: {e}", flush=True)
            continue
        if incomplete:                       # the rule acts on a complete round only
            print(f"alanine {cv}: {len(incomplete)} rungs unfinished, no rung added", flush=True)
            continue
        have = {tuple(r) for r in state["rungs"][cv]}
        for r in pend:
            if tuple(r) not in have:
                state["rungs"][cv].append(r)
                added += 1
    if a.write and added:
        write_stages(state)
    print(f"rungs added: {added}")


if __name__ == "__main__":
    main()
