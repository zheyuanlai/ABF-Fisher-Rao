"""Analysis of the Vanda A40 study (campaign.json 'analysis', 'selection', 'confirmation'); port of
scripts/nscc_a100/analyze.py with the V4 law check replaced by the cross-hardware reproduction check and a
threshold sweep added.

    python scripts/vanda_a40/analyze.py repro       # A40 re-runs of NSCC A100 jobs: science sha256 vs the NSCC records
    python scripts/vanda_a40/analyze.py prod        # exploration: per-N tables, best allocation, selection proposal
    python scripts/vanda_a40/analyze.py select      # freeze results/vanda_a40/selection/selection.json (once)
    python scripts/vanda_a40/analyze.py confirm     # confirmatory ratios, CIs, Holm, decision
    python scripts/vanda_a40/analyze.py sweep       # wall time to persistent accuracy over a grid of thresholds
Outputs under results/vanda_a40/analysis/ (summary JSON + tables.md).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import va_common as NC  # noqa: E402

H = NC.H
import eqb_metrics as M  # noqa: E402

OUT = os.path.join(NC.OUT_ROOT, "analysis")
SEL = os.path.join(NC.OUT_ROOT, "selection", "selection.json")
N_BOOT = 10_000
BOOT_SEED = 20261202
THR = ("strict", "mid", "loose")


def load(kind, system=None):
    """Complete records of a kind; endpoint values converted from the JSON convention ("inf" strings) to floats."""
    recs = []
    pat = os.path.join(NC.OUT_ROOT, kind, system or "*", "*", "s*.json")
    for p in sorted(glob.glob(pat)):
        r = json.load(open(p))
        if r.get("status") == "complete" and "endpoints" in r:
            r["endpoints"] = {k: (NC.C.num(v) if isinstance(v, (int, float, str)) and k != "backend" else v)
                              for k, v in r["endpoints"].items()}
            recs.append(r)
    return recs


def med_inf(x):
    x = np.asarray(x, float)
    return float(M.quantile_inf(x, 50)) if x.size else math.nan


def boot_median_ratio(a, b, n_boot=N_BOOT, seed=BOOT_SEED, paired=False):
    """median(a) / median(b) with a percentile bootstrap CI (inf-aware); p-values for ratio < 1 and > 1."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    rng = np.random.default_rng(seed)
    pt = ratio(med_inf(a), med_inf(b))
    R = np.empty(n_boot)
    for i in range(n_boot):
        if paired:
            idx = rng.integers(0, a.size, a.size)
            ra, rb = a[idx], b[idx]
        else:
            ra = a[rng.integers(0, a.size, a.size)]
            rb = b[rng.integers(0, b.size, b.size)]
        R[i] = ratio(med_inf(ra), med_inf(rb))
    fin = R[~np.isnan(R)]
    lo, hi = (np.percentile(fin, [2.5, 97.5]) if fin.size else (math.nan, math.nan))
    p_below = float(np.mean(fin >= 1.0)) if fin.size else math.nan     # one-sided p for "ratio < 1"
    p_above = float(np.mean(fin <= 1.0)) if fin.size else math.nan
    return dict(point=pt, ci95=[float(lo), float(hi)], p_ratio_below_1=p_below, p_ratio_above_1=p_above,
                p_two_sided=min(1.0, 2 * min(p_below, p_above)) if fin.size else math.nan,
                n_a=int(a.size), n_b=int(b.size), censored_a=int(np.sum(np.isinf(a))),
                censored_b=int(np.sum(np.isinf(b))), frac_undefined=float(np.mean(np.isnan(R))))


def ratio(x, y):
    if math.isinf(x) and math.isinf(y):
        return math.nan
    if math.isinf(y):
        return 0.0
    if math.isinf(x):
        return math.inf
    return x / y if y > 0 else math.nan


# ------------------------------------------------------------------------------------------------ reproduction
def cmd_repro(a):
    """Each A40 'repro' record vs the NSCC A100 production record of the same job: science sha256 of every scored
    array (bitwise identity means the A40 produced the same free-energy estimates; only the wall-clock differs)."""
    nscc = os.path.join(NC.ROOT, "results", "nscc_a100", "prod")
    rows = []
    for r in load("repro"):
        j = r["job"]
        ref = os.path.join(nscc, j["system"], f"{j['method']}{j['N']}_G1", f"s{j['seed']}.json")
        if not os.path.exists(ref):
            rows.append(dict(system=j["system"], arm=j["arm"], seed=j["seed"], status="no NSCC record"))
            continue
        q = json.load(open(ref))
        keys = sorted(set(r["science_sha256"]) & set(q["science_sha256"]))
        same = {k: r["science_sha256"][k] == q["science_sha256"][k] for k in keys}
        e_a, e_b = np.asarray(r["e_F"], float), np.asarray(q["e_F"], float)
        rows.append(dict(system=j["system"], arm=j["arm"], seed=j["seed"], launch_a40=j.get("launch"),
                         launch_a100=q.get("launch"), bitwise=all(same.values()), arrays_identical=same,
                         max_rel_dE=float(np.max(np.abs(e_a - e_b) / np.maximum(np.abs(e_b), 1e-300))),
                         W_mid_a40=r["endpoints"]["W_mid"], W_mid_a100=q["endpoints"]["W_mid"],
                         u_mid_a40=r["endpoints"]["u_mid"], u_mid_a100=NC.C.num(q["endpoints"]["u_mid"]),
                         wall_ratio_a40_over_a100=r["wall_total_s"] / q["wall_total_s"]))
        x = rows[-1]
        print(f"REPRO {x['system']} {x['arm']} s{x['seed']}: bitwise {x['bitwise']}  max|dE|/E {x['max_rel_dE']:.2e}  "
              f"u_mid {x['u_mid_a40']:.4g} / {x['u_mid_a100']:.4g}  wall A40/A100 {x['wall_ratio_a40_over_a100']:.2f}",
              flush=True)
    os.makedirs(OUT, exist_ok=True)
    out = dict(rows=rows, n=len(rows), n_bitwise=int(sum(bool(x.get("bitwise")) for x in rows)),
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with open(os.path.join(OUT, "repro_check.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(f"REPRO_SUMMARY bitwise {out['n_bitwise']} / {out['n']}")


# ------------------------------------------------------------------------------------------------ exploration
def table(recs, key):
    """{N: {method: {seed: value}}}"""
    t = {}
    for r in recs:
        t.setdefault(int(r["N"]), {}).setdefault(r["method"], {})[int(r["seed"])] = float(r["endpoints"][key])
    return t


def cmd_prod(a, write=True):
    S = {}
    for system in NC.SYSTEMS:
        recs = load("prod", system)
        if not recs:
            continue
        spec = H.system_spec(system)
        Ns = sorted({int(r["N"]) for r in recs})
        per = {}
        for N in Ns:
            for m in ("abf", "fr"):
                rs = [r for r in recs if r["N"] == N and r["method"] == m]
                if not rs:
                    continue
                e = {k: [r["endpoints"][k] for r in rs] for k in ("W_mid", "W_mid_e2e", "W_loose", "W_strict",
                                                                    "final_e_F", "Ibar_F", "start_overhead_s",
                                                                    "completion_wall_s")}
                per[f"{m}{N}"] = dict(N=N, method=m, backend=rs[0]["backend"], n=len(rs),
                                      **{f"median_{k}": med_inf(v) for k, v in e.items()},
                                      censored_mid=int(np.sum(np.isinf(e["W_mid"]))))
        best = {}
        for key in ("W_mid", "W_mid_e2e", "W_loose", "W_strict"):
            T = table(recs, key)
            Nab = [N for N in Ns if "abf" in T.get(N, {})]
            Nfr = [N for N in Ns if "fr" in T.get(N, {})]
            b = M.best_allocation(T, Nab, Nfr, n_boot=N_BOOT, seed=BOOT_SEED)
            if b.get("abf") and b.get("fr") and "fr_minus_abf" in b:
                d = b["fr_minus_abf"]
                b["R_wall"] = dict(point=ratio(b["fr"]["best_value"], b["abf"]["best_value"]),
                                   ci95=[1.0 + d["rel_ci95"][0], 1.0 + d["rel_ci95"][1]],
                                   frac_resamples_fr_better=d["frac_resamples_fr_better"])
            best[key] = b
        S[system] = dict(per=per, best=best, n_runs=len(recs), thresholds=spec["thresholds"])
        b = best["W_mid"]
        print(f"{system}: runs {len(recs)}; best ABF {b['abf'] and b['abf']['best_N']} "
              f"({b['abf'] and b['abf']['best_value']}); best FR {b['fr'] and b['fr']['best_N']} "
              f"({b['fr'] and b['fr']['best_value']})", flush=True)
    if write:
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, "prod_summary.json"), "w") as f:
            json.dump(dict(systems=S, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), f, indent=1,
                      default=str)
    return S


def cmd_select(a):
    if os.path.exists(SEL):
        raise SystemExit(f"{SEL} exists (frozen)")
    S = cmd_prod(a, write=True)
    sel = dict(rule=NC.load_config()["selection"], systems={},
               frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    for system, s in S.items():
        out = {}
        for m in ("abf", "fr"):
            cand = {k: v for k, v in s["per"].items() if v["method"] == m}
            if not cand:
                out[m] = None
                continue
            k, v = min(cand.items(), key=lambda kv: (kv[1]["median_W_mid"], kv[1]["N"]))
            out[m] = None if not math.isfinite(v["median_W_mid"]) else dict(
                N=v["N"], backend=v["backend"], median_W_mid=v["median_W_mid"], arm=k)
        sel["systems"][system] = out
    os.makedirs(os.path.dirname(SEL), exist_ok=True)
    with open(SEL, "w") as f:
        json.dump(sel, f, indent=1)
    print(json.dumps(sel["systems"], indent=1))


def cmd_confirm(a):
    sel = json.load(open(SEL))
    res = {}
    for system in NC.SYSTEMS:
        recs = load("confirm", system)
        s = sel["systems"][system]
        if not recs or s["abf"] is None or s["fr"] is None:
            continue
        arms = {m: [r for r in recs if r["method"] == m and r["N"] == s[m]["N"] and r["backend"] == s[m]["backend"]]
                for m in ("abf", "fr")}
        out = dict(selection=s, n={m: len(v) for m, v in arms.items()})
        for key in ("W_mid", "W_mid_e2e", "W_loose", "W_strict", "W_loose_e2e", "W_strict_e2e"):
            fa = [r["endpoints"][key] for r in arms["fr"]]
            ab = [r["endpoints"][key] for r in arms["abf"]]
            out[key] = dict(median_fr=med_inf(fa), median_abf=med_inf(ab), R=boot_median_ratio(fa, ab))
        for key in ("final_e_F", "Ibar_F"):
            out[key] = dict(median_fr=med_inf([r["endpoints"][key] for r in arms["fr"]]),
                            median_abf=med_inf([r["endpoints"][key] for r in arms["abf"]]))
        rw, re = out["W_mid"]["R"], out["W_mid_e2e"]["R"]
        below = rw["ci95"][1] < 1 and re["ci95"][1] < 1
        above = rw["ci95"][0] > 1 and re["ci95"][0] > 1
        out["decision_unadjusted"] = "FR faster" if below else ("ABF faster" if above else "unresolved")
        out["p_system"] = max(rw["p_two_sided"], re["p_two_sided"])
        res[system] = out
    # Holm over the two primary systems
    prim = [s for s in ("gateway", "lta150") if s in res]
    order = sorted(prim, key=lambda s: res[s]["p_system"])
    stop = False
    for i, s in enumerate(order):
        alpha = 0.05 / (len(order) - i)
        sig = (not stop) and res[s]["p_system"] <= alpha
        stop = stop or not sig
        res[s]["holm_alpha"] = alpha
        res[s]["holm_significant"] = bool(sig)
        res[s]["decision"] = res[s]["decision_unadjusted"] if sig else "unresolved"
    if "lta300" in res:
        res["lta300"]["decision"] = res["lta300"]["decision_unadjusted"] + " (secondary)"
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "confirm_summary.json"), "w") as f:
        json.dump(dict(systems=res, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), f, indent=1,
                  default=str)
    for s, o in res.items():
        print(f"{s}: R_W {o['W_mid']['R']['point']:.3f} {o['W_mid']['R']['ci95']}  R_e2e "
              f"{o['W_mid_e2e']['R']['point']:.3f} {o['W_mid_e2e']['R']['ci95']}  -> {o['decision']}")


# ------------------------------------------------------------------------------------------------ threshold sweep
SWEEP_N = 25


def sweep_grid(spec):
    """Log grid of thresholds from strict / 2 to 2 x loose (the three frozen thresholds are added exactly)."""
    t = spec["thresholds"]
    g = np.logspace(np.log10(t["strict"] / 2.0), np.log10(2.0 * t["loose"]), SWEEP_N)
    return np.unique(np.concatenate([g, [t["strict"], t["mid"], t["loose"]]]))


def W_at(rec, spec, eps, clock="timed"):
    """Wall time to persistent accuracy e_F <= eps of one record (hst_common.run_endpoints' definition: first
    persistence-grid save after which every later persistence-grid save is <= eps; censored = inf)."""
    _, bmask, _ = H.save_grid(spec, int(rec["N"]))
    e = np.asarray(rec["e_F"], float)
    w = np.asarray(rec["wall_s_at_save"], float)
    out = np.empty(len(eps))
    so = NC.C.num(rec["endpoints"]["start_overhead_s"]) if clock == "e2e" else 0.0
    for k, x in enumerate(eps):
        i = H.persistent_index(e, bmask, x)
        out[k] = math.inf if i < 0 else float(w[i]) + so
    return out


def cmd_sweep(a):
    res = {}
    sel = json.load(open(SEL)) if os.path.exists(SEL) else None
    for system in NC.SYSTEMS:
        spec = H.system_spec(system)
        eps = sweep_grid(spec)
        out = dict(eps=eps.tolist(), thresholds=spec["thresholds"], prod={}, confirm={})
        for kind in ("prod", "confirm"):
            recs = load(kind, system)
            if not recs:
                continue
            arms = {}
            for r in recs:
                arms.setdefault((r["method"], int(r["N"]), r["backend"]), []).append(r)
            for (m, N, be), rs in sorted(arms.items()):
                for clock in ("timed", "e2e"):
                    Wm = np.array([W_at(r, spec, eps, clock) for r in rs])          # (seeds, eps)
                    out[kind][f"{m}{N}_{be}_{clock}"] = dict(
                        method=m, N=N, backend=be, clock=clock, n=len(rs),
                        median=[med_inf(Wm[:, k]) for k in range(len(eps))],
                        q25=[float(M.quantile_inf(Wm[:, k], 25)) for k in range(len(eps))],
                        q75=[float(M.quantile_inf(Wm[:, k], 75)) for k in range(len(eps))],
                        censored=[int(np.sum(np.isinf(Wm[:, k]))) for k in range(len(eps))],
                        _W=Wm)
            if kind == "prod":
                # exploratory: best arm per method at each threshold (argmin of the median, censored = inf)
                for clock in ("timed", "e2e"):
                    best = []
                    for k in range(len(eps)):
                        b = {}
                        for m in ("abf", "fr"):
                            c = [(v["median"][k], v["N"], key) for key, v in out[kind].items()
                                 if v["method"] == m and v["clock"] == clock]
                            if c:
                                b[m] = min(c)
                        best.append(dict(eps=float(eps[k]), **{f"best_{m}": dict(median=v[0], N=v[1], arm=v[2])
                                                                for m, v in b.items()},
                                         R=ratio(b["fr"][0], b["abf"][0]) if len(b) == 2 else math.nan))
                    out[f"prod_best_{clock}"] = best
            if kind == "confirm" and sel is not None:
                s = sel["systems"][system]
                for clock in ("timed", "e2e"):
                    key = {m: f"{m}{s[m]['N']}_{s[m]['backend']}_{clock}" for m in ("abf", "fr")}
                    if not all(k in out[kind] for k in key.values()):
                        continue
                    Wf, Wa = out[kind][key["fr"]]["_W"], out[kind][key["abf"]]["_W"]
                    out[f"confirm_R_{clock}"] = [dict(eps=float(eps[k]), **boot_median_ratio(Wf[:, k], Wa[:, k]))
                                                 for k in range(len(eps))]
        for kind in ("prod", "confirm"):
            for v in out[kind].values():
                v.pop("_W", None)
        res[system] = out
        print(f"SWEEP {system}: {len(out['prod'])} prod curves, {len(out['confirm'])} confirm curves", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "threshold_sweep.json"), "w") as f:
        json.dump(dict(systems=res, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), f, indent=1,
                  default=str)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("repro", "prod", "select", "confirm", "sweep"))
    a = ap.parse_args(argv)
    {"repro": cmd_repro, "prod": cmd_prod, "select": cmd_select, "confirm": cmd_confirm, "sweep": cmd_sweep}[a.cmd](a)


if __name__ == "__main__":
    main()
