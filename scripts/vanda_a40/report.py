"""Tables of the Vanda A40 study generated from the JSON records (no number is typed by hand).

    python scripts/vanda_a40/report.py        # writes results/vanda_a40/analysis/{validation,repro,prod,confirm}_tables.md
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import va_common as NC  # noqa: E402

A = os.path.join(NC.OUT_ROOT, "analysis")
V = os.path.join(NC.OUT_ROOT, "validation")


def f(x, fmt=".3g"):
    if x is None:
        return "--"
    if isinstance(x, str):
        return x
    if isinstance(x, float) and math.isinf(x):
        return "censored"
    if isinstance(x, float) and math.isnan(x):
        return "n/a"
    return format(x, fmt)


def validation_md():
    L = ["# Stage I gates of the GPU engine on the A40 (generated)", ""]
    for system in NC.SYSTEMS:
        p = os.path.join(V, f"{system}_validation.json")
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        L += [f"## {system}", "", f"host {r.get('host')}, {r.get('finished_utc')}, {r.get('wall_s', 0):.0f} s", "",
              "| gate | passed | key numbers |", "|---|---|---|"]
        for g in ("RNG1", "RNG2", "FORCE", "FR", "TRAJ", "INV", "DET", "CTR"):
            if g not in r:
                continue
            d = r[g]
            if g == "RNG1":
                k = f"{d['n']} doubles, bitwise {d['bitwise']}"
            elif g == "RNG2":
                k = f"{d['n']} normals, max abs diff {f(d['max_abs'])}, bitwise fraction {f(d['frac_bitwise'])}"
            elif g == "FORCE":
                k = "; ".join(f"G={x['G']}: max rel {f(x['max_rel_F'])}, bins identical {x['bins_identical']}"
                              for x in d["rows"])
            elif g == "FR":
                k = (f"{sum(c['n_opp'] for c in d['cases'])} opportunities (N {', '.join(str(c['N']) for c in d['cases'])}), "
                     f"{d['opportunities_with_events']} with events, mismatches {d['mismatches']}"
                     + (f", max score diff {f(d['max_abs_score_dev'])}" if "max_abs_score_dev" in d else ""))
            elif g == "TRAJ":
                k = "<br>".join(
                    f"{x['method']}{x['N']} {x['n_steps']} steps: counts identical over the whole run "
                    f"{x['C_identical_all']}, max rel dM (first quarter) {f(x.get('max_rel_dM_first_quarter'))}, "
                    f"deaths CPU/GPU {x['deaths_cpu']}/{x['deaths_gpu']}, "
                    f"final position diff {f(x.get('max_abs_dX_final', x.get('max_abs_dq_final')))}"
                    for x in d["rows"])
            elif g == "INV":
                k = f"{len(d['configs'])} launch configurations, identical {d['identical']}"
            else:
                k = d.get("note", "")
            L.append(f"| {g} | {'PASS' if d.get('passed') else 'FAIL'} | {k} |")
        L.append("")
    return "\n".join(L)


def repro_md():
    p = os.path.join(A, "repro_check.json")
    if not os.path.exists(p):
        return ""
    r = json.load(open(p))
    L = ["# Cross-hardware reproduction: NSCC A100 production jobs re-run on the A40 (generated)", "",
         f"{r['n_bitwise']} of {r['n']} runs bitwise identical in every scored array.", "",
         "| system | arm | seed | launch A40 | launch A100 | bitwise | max rel e_F diff | u_mid A40 / A100 | "
         "wall A40 / A100 |", "|---|---|---|---|---|---|---|---|---|"]
    for x in r["rows"]:
        if "bitwise" not in x:
            L.append(f"| {x['system']} | {x['arm']} | {x['seed']} | {x.get('status')} |||||")
            continue
        L.append(f"| {x['system']} | {x['arm']} | {x['seed']} | {x['launch_a40']} | {x['launch_a100']} | "
                 f"{x['bitwise']} | {f(x['max_rel_dE'])} | {f(x['u_mid_a40'])} / {f(x['u_mid_a100'])} | "
                 f"{f(x['wall_ratio_a40_over_a100'], '.2f')} |")
    return "\n".join(L)


def prod_md():
    p = os.path.join(A, "prod_summary.json")
    if not os.path.exists(p):
        return ""
    S = json.load(open(p))["systems"]
    L = ["# Exploration (production seeds): per-N medians and best allocation (generated)", ""]
    for system, s in S.items():
        L += [f"## {system} ({s['n_runs']} runs)", "",
              "| arm | backend | n | median W_mid (s) | censored | median W_mid_e2e (s) | median final e_F | "
              "median completion (s) | median start overhead (s) |", "|---|---|---|---|---|---|---|---|---|"]
        for k, v in sorted(s["per"].items(), key=lambda kv: (kv[1]["method"], kv[1]["N"])):
            L.append(f"| {k} | {v['backend']} | {v['n']} | {f(v['median_W_mid'])} | {v['censored_mid']} | "
                     f"{f(v['median_W_mid_e2e'])} | {f(v['median_final_e_F'])} | {f(v['median_completion_wall_s'])} | "
                     f"{f(v['median_start_overhead_s'])} |")
        for key in ("W_mid", "W_mid_e2e", "W_loose", "W_strict"):
            b = s["best"][key]
            if not (b and b.get("abf") and b.get("fr")):
                continue
            rr = b.get("R_wall") or {}
            L.append(f"\n* best allocation {key} (exploratory): ABF N = {b['abf']['best_N']} ({f(b['abf']['best_value'])} s), "
                     f"FR N = {b['fr']['best_N']} ({f(b['fr']['best_value'])} s); R = {f(rr.get('point'))} "
                     f"[{f((rr.get('ci95') or [None, None])[0])}, {f((rr.get('ci95') or [None, None])[1])}]")
        L.append("")
    return "\n".join(L)


def confirm_md():
    p = os.path.join(A, "confirm_summary.json")
    if not os.path.exists(p):
        return ""
    S = json.load(open(p))["systems"]
    L = ["# Confirmation (fresh seeds, selection frozen) (generated)", "",
         "| system | ABF arm | FR arm | n ABF / FR | median W_mid ABF / FR (s) | R_W [95 % CI] | R_e2e [95 % CI] | "
         "censored ABF / FR | Holm alpha | decision |", "|---|---|---|---|---|---|---|---|---|---|"]
    for system, o in S.items():
        s = o["selection"]
        rw, re = o["W_mid"]["R"], o["W_mid_e2e"]["R"]
        L.append(f"| {system} | ABF {s['abf']['N']} {s['abf']['backend']} | FR {s['fr']['N']} {s['fr']['backend']} | "
                 f"{o['n']['abf']} / {o['n']['fr']} | {f(o['W_mid']['median_abf'])} / {f(o['W_mid']['median_fr'])} | "
                 f"{f(rw['point'])} [{f(rw['ci95'][0])}, {f(rw['ci95'][1])}] | {f(re['point'])} [{f(re['ci95'][0])}, "
                 f"{f(re['ci95'][1])}] | {rw['censored_b']} / {rw['censored_a']} | {f(o.get('holm_alpha'))} | "
                 f"**{o['decision']}** |")
    L += ["", "R = median FR / median ABF; < 1 favours FR. Secondary thresholds:", "",
          "| system | R loose (W) | R strict (W) |", "|---|---|---|"]
    for system, o in S.items():
        L.append(f"| {system} | {f(o['W_loose']['R']['point'])} [{f(o['W_loose']['R']['ci95'][0])}, "
                 f"{f(o['W_loose']['R']['ci95'][1])}] | {f(o['W_strict']['R']['point'])} "
                 f"[{f(o['W_strict']['R']['ci95'][0])}, {f(o['W_strict']['R']['ci95'][1])}] |")
    return "\n".join(L)


def main():
    os.makedirs(A, exist_ok=True)
    for name, fn in (("validation", validation_md), ("repro", repro_md), ("prod", prod_md), ("confirm", confirm_md)):
        txt = fn()
        if txt:
            with open(os.path.join(A, f"{name}_tables.md"), "w") as fh:
                fh.write(txt + "\n")
            print("wrote", name)


if __name__ == "__main__":
    main()
