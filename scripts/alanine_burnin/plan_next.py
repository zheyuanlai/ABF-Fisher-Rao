#!/usr/bin/env python
"""Append Stage T or Stage C of the alanine burn-in study (docs/ALANINE_BURNIN.md sections 4 and 6) from the frozen
selection, and print the queue lines.  Run scripts/analyze_alanine_burnin.py first (it writes selection_current.json).

    python scripts/alanine_burnin/plan_next.py T [--add-r01]     # timing arms at (w*, r*), optional rate 0.01 at w*
    python scripts/alanine_burnin/plan_next.py C                 # fresh-seed confirmation, 1-D phi/psi + 2-D
"""
import argparse
import json
import os
import shutil
import time

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CFG1 = os.path.join(ROOT, "configs/alanine_burnin/alanine_burnin.yaml")
CFG2 = os.path.join(ROOT, "configs/alanine_burnin/alanine_burnin_2d.yaml")
SEL = os.path.join(ROOT, "results/alanine_burnin/analysis/selection_current.json")
INIT0 = "results/fr_start_timing/alanine/init_c7eq_seeds0-15_N2048.npz"
BLOCKS = {"A": dict(seeds=list(range(100, 116)), init_seed=5151, rng_seed=20261203,
                    init="results/alanine_burnin/init/init_c7eq_seeds100-115_N2048.npz"),
          "B": dict(seeds=list(range(116, 132)), init_seed=5152, rng_seed=20261204,
                    init="results/alanine_burnin/init/init_c7eq_seeds116-131_N2048.npz")}


def append(cfg_path, stages, note):
    """Append stage blocks as text (keeps the file's comments); refuses to redefine a stage."""
    cur = yaml.safe_load(open(cfg_path))["stages"]
    clash = [s for s in stages if s in cur]
    if clash:
        raise SystemExit(f"{cfg_path}: stages already defined: {clash}")
    shutil.copy(cfg_path, cfg_path + ".bak")
    txt = [f"  # ---- {note} (appended {time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime())} by scripts/alanine_burnin/plan_next.py)\n"]
    for name, st in stages.items():
        ov = ", ".join(f"{k}: {v}" for k, v in st["overrides"].items())
        txt.append(f"  {name}:\n    methods: [{st['method']}]\n    seeds: {st['seeds']}\n    init: c7eq\n"
                   f"    init_seed: {st['init_seed']}\n    overrides: {{{ov}}}\n")
    with open(cfg_path, "a") as f:
        f.write("".join(txt))
    yaml.safe_load(open(cfg_path))         # still parses


def fr_ov(k):
    ov = dict(abf_warmup_steps=int(round(k["warmup_ps"] * 1000)), fr_rate=k["fr_rate"],
              fr_start_steps=0 if k["fr_start_ps"] <= 0.5 else int(round(k["fr_start_ps"] * 1000)))
    if k.get("fr_stop_ps") and k["fr_stop_ps"] == k["fr_stop_ps"] and k["fr_stop_ps"] > 0:
        ov["fr_stop_steps"] = int(round(k["fr_stop_ps"] * 1000))
    return ov


def line1(name, init):
    return (f"{name} python -u scripts/run_alanine_1d_study.py --config configs/alanine_burnin/alanine_burnin.yaml "
            f"--stage {name} --init-cache {init} --cuda-graph")


def line2(name, init):
    return (f"{name} python -u scripts/run_alanine_study.py --config configs/alanine_burnin/alanine_burnin_2d.yaml "
            f"--stage {name} --init-cache {init} --cuda-graph")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["T", "C"])
    ap.add_argument("--add-r01", action="store_true")
    a = ap.parse_args()
    sel = json.load(open(SEL))
    lines = []
    if a.stage == "T":
        w, r = sel["w_star"], sel["r_star"]
        base = dict(cv="phi", abf_warmup_steps=int(round(w * 1000)), fr_rate=r)
        st = {}
        for s in (2, 5, 10):
            st[f"T_start{s}"] = dict(method="fr_uniform", overrides=dict(base, fr_start_steps=s * 1000))
        for s in (20, 50):
            st[f"T_stop{s}"] = dict(method="fr_uniform", overrides=dict(base, fr_stop_steps=s * 1000))
        if a.add_r01:
            st[f"T_u01_w{w:g}"] = dict(method="fr_uniform", overrides=dict(base, fr_rate=0.01))
        for v in st.values():
            v.update(seeds=list(range(16)), init_seed=4242)
        append(CFG1, st, f"Stage T at w* = {w:g} ps, r* = {r:g} (from {sel['stageW_best']})")
        lines = [line1(n, INIT0) for n in st]
    else:
        kfr = sel["best_fr_knobs"]
        wb = json.load(open(SEL))["best_abf_label"]
        w_best_abf = float(wb.split("ramp ")[1].split()[0])
        st1, st2, pairs = {}, {}, {}
        for b, blk in BLOCKS.items():
            com = dict(seeds=blk["seeds"], init_seed=blk["init_seed"])
            rng = dict(rng_seed=blk["rng_seed"])
            st1[f"C_phi_fr_{b}"] = dict(method="fr_uniform", overrides=dict(cv="phi", **rng, **fr_ov(kfr)), **com)
            st1[f"C_phi_abf_w{w_best_abf:g}_{b}"] = dict(method="abf", overrides=dict(
                cv="phi", **rng, abf_warmup_steps=int(round(w_best_abf * 1000))), **com)
            if kfr["warmup_ps"] != w_best_abf:
                st1[f"C_phi_abf_w{kfr['warmup_ps']:g}_{b}"] = dict(method="abf", overrides=dict(
                    cv="phi", **rng, abf_warmup_steps=int(round(kfr["warmup_ps"] * 1000))), **com)
            st1[f"C_psi_fr_{b}"] = dict(method="fr_uniform", overrides=dict(cv="psi", **rng, **fr_ov(kfr)), **com)
            st1[f"C_psi_abf_{b}"] = dict(method="abf", overrides=dict(
                cv="psi", **rng, abf_warmup_steps=int(round(kfr["warmup_ps"] * 1000))), **com)
            st2[f"D2_C_fr_{b}"] = dict(method="fr_uniform", overrides=dict(**rng, **fr_ov(kfr)), **com)
            st2[f"D2_C_abf_{b}"] = dict(method="abf", overrides=dict(
                **rng, abf_warmup_steps=int(round(kfr["warmup_ps"] * 1000))), **com)
        append(CFG1, st1, f"Stage C, 1-D, selected FR = {sel['best_fr']}, best ABF = {sel['best_abf']}")
        append(CFG2, st2, f"Stage C, 2-D, same knobs as the selected 1-D FR arm {sel['best_fr']}")
        # interleave so each GPU gets a mix; 2-D arms first (longest)
        order = [n for n in st2] + [n for n in st1]
        for n in order:
            blk = BLOCKS[n[-1]]
            lines.append(line2(n, blk["init"]) if n.startswith("D2_") else line1(n, blk["init"]))
        mk = f"bi:C_phi_abf_w{kfr['warmup_ps']:g}"
        pairs = {
            "confirm_matched": dict(title=f"ABF vs ABF + FR ({sel['best_fr_label']}), matched ramp; 32 fresh paired seeds (100–131)",
                                    pairs={"2d": ["bi:D2_C_abf", "bi:D2_C_fr"], "phi": [mk, "bi:C_phi_fr"],
                                           "psi": ["bi:C_psi_abf", "bi:C_psi_fr"]})}
        if kfr["warmup_ps"] != w_best_abf:
            pairs["confirm_bestabf_phi"] = dict(
                title=f"phi: best ABF (ramp {w_best_abf:g}) vs selected FR; 32 fresh paired seeds",
                pairs={"phi": [f"bi:C_phi_abf_w{w_best_abf:g}", "bi:C_phi_fr"]})
        json.dump(pairs, open(os.path.join(ROOT, "results/alanine_burnin/analysis/final_pairs.json"), "w"), indent=2)
    for ln in lines:
        print(ln)


if __name__ == "__main__":
    main()
