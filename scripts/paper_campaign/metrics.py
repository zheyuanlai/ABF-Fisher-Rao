#!/usr/bin/env python3
"""Paper campaign metrics of the CPU benchmarks (docs/paper_campaign/EXPERIMENT_PLAN.md section 5).

Errors come from the accepted scorers, never re-implemented here:
  gateway  scripts/equal_budget/eqb_metrics.GatewayScorer (analytic; e_F RMS on the 151 eval nodes of [-1.5, 1.5])
  LTA      eqb_metrics.LTAScorer(150) (exact-MC reference; production accumulators once populated)
  B2       src/threewell_numba.Scorer (y-quadrature reference; centred RMS on [-2.5, 2.5])
Primary metric: I_F = (T - t0)^-1 int_{t0}^{T} e_F dt, trapezoid in physical time over every save in [t0, T]
(t0, T from configs/paper_campaign/benchmarks.json).  ``run_summary`` adds the mechanism counters of one run.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
for p in (os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts"), os.path.join(ROOT, "scripts", "equal_budget"),
          os.path.join(ROOT, "scripts", "paper_campaign")):
    if p not in sys.path:
        sys.path.insert(0, p)
import cells  # noqa: E402

_SCORERS = {}


def scorer(bench):
    if bench not in _SCORERS:
        B = cells.benchmarks()[bench]
        if bench == "gateway":
            import eqb_metrics as M
            _SCORERS[bench] = M.GatewayScorer(B["engine_cfg"])
        elif bench == "lta":
            import eqb_metrics as M
            _SCORERS[bench] = M.LTAScorer(float(B["T_K"]))
        elif bench == "b2":
            import threewell_numba as TW
            _SCORERS[bench] = TW.Scorer(int(B["engine_cfg"]["nb"]), float(B["engine_cfg"]["min_count"]),
                                        float(B["engine_cfg"]["beta"]))
        else:
            raise ValueError(bench)
    return _SCORERS[bench]


def load(bench, path):
    if bench == "gateway":
        import eqb_metrics as M
        return M.load_run(path, "gateway")
    if bench == "lta":
        import eqb_metrics as M
        return M.load_run(path, "lta150")
    with np.load(path, allow_pickle=False) as z:
        res = {k: z[k] for k in z.files}
    res["meta"] = json.loads(str(res["meta_json"]))
    return res


def errors(bench, res):
    """dict(t, e_F, e_Fp) per save."""
    t = np.asarray(res["save_t"], float)
    if bench == "b2":
        eF, eFp = scorer(bench).errors(res["M_all"], res["C_all"])
    else:
        e = scorer(bench).errors(res)
        eF, eFp = e["e_F"], e["e_Fp"]
    return dict(t=t, e_F=np.asarray(eF, float), e_Fp=np.asarray(eFp, float))


def window(bench):
    B = cells.benchmarks()[bench]
    if bench == "lta":
        h = float(B["engine_cfg"]["h"])
        return B["primary_window_steps"][0] * h, B["primary_window_steps"][1] * h
    return tuple(B["primary_window"])


def integrated(t, e, t0, T):
    m = (t >= t0 - 1e-12) & (t <= T + 1e-12)
    tt, ee = t[m], e[m]
    if tt.size < 2:
        return float("nan")
    return float(np.trapezoid(ee, tt) / (tt[-1] - tt[0]))


def counters(bench, res):
    """Selection counters at the final save: opportunities, deaths, replacements, score statistics, genealogy."""
    N = None
    out = {}
    if bench == "gateway":
        N = int(res["X_final"].shape[0])
        kd, kc = float(res["fr_kd_cum"][-1]), float(res["fr_kc_cum"][-1])
        sc = np.asarray(res["sel_score_stats_cum"][-1], float)
        opp = int(res["fr_opp_cum"][-1])
        smc = res["meta"].get("selection_rule") == "smc" or "smc" in str(res["meta"].get("selection_rule", ""))
        rep = kd if smc else 0.5 * (kd + kc + sc[4])            # pool law: replacements = sum max(kd, kc)
        out.update(opps=opp, deaths=kd, replacements=rep, unchosen=(0.0 if smc else sc[4]),
                   unchosen_share=(0.0 if smc or rep == 0 else sc[4] / rep),
                   mean_score=sc[0] / max(opp, 1), mean_abs_score=sc[1] / max(opp, 1),
                   nearclip_frac=sc[2] / max(opp, 1),
                   ess_win_min=float(np.min(res["gen_ess_win"][1:])), maxfam_win_max=float(np.max(res["gen_maxfam_win"])),
                   first_arrival_t=float(res["first_arrival_t"][0]), n_force_evals=int(res["n_force_evals"]),
                   deaths_cum=np.asarray(res["fr_kd_cum"], float) + np.asarray(res["fr_kc_cum"], float))
    elif bench == "lta":
        N = int(res["q_final"].shape[0])
        out.update(opps=int(res["cum_opps"][-1]), deaths=float(res["cum_deaths"][-1]),
                   replacements=float(res["total_replacement_events"]),
                   nearclip_frac=float(res.get("fr_score_nearclip_frac", np.nan)),
                   ess_win_min=float(np.min(res["gen_ess_win"][1:])), maxfam_win_max=float(np.max(res["gen_max_frac_win"])),
                   first_window_t=float(res["first_window_step"]) * float(res["cfg"]["h"])
                   if int(res["first_window_step"]) >= 0 else float("nan"),
                   n_force_evals=int(res["n_force_evals"]), deaths_cum=np.asarray(res["cum_deaths"], float))
        if "fr_controller_t_stop" in res:
            out["r2_t_stop"] = float(res["fr_controller_t_stop"])
            out["r2_reason"] = str(res["fr_controller_reason"])
    else:
        N = int(res["X_final"].shape[0])
        sc = np.asarray(res["score_stats_cum"][-1], float)
        opp = int(res["opp_cum"][-1])
        out.update(opps=opp, deaths=float(res["deaths_cum"][-1]), replacements=float(res["deaths_cum"][-1]),
                   mean_score=sc[0] / max(opp, 1), nearclip_frac=sc[1] / max(opp, 1),
                   cap_bind_frac=int(res["cap_bind_cum"][-1]) / max(opp, 1),
                   ess_win_min=float(np.min(res["ess_win"][1:])), maxfam_win_max=float(np.max(res["maxfam_win"])),
                   transitions=[int(v) for v in res["trans_cum"][-1]], n_force_evals=int(res["n_force_evals"]),
                   deaths_cum=np.asarray(res["deaths_cum"], float))
    out["N"] = N
    out["R"] = out["replacements"] / N
    return out


def run_summary(bench, path):
    res = load(bench, path)
    e = errors(bench, res)
    t0, T = window(bench)
    c = counters(bench, res)
    rec = dict(I_F=integrated(e["t"], e["e_F"], t0, T), I_Fp=integrated(e["t"], e["e_Fp"], t0, T),
               I_F_from_first_save=integrated(e["t"], e["e_F"], float(e["t"][e["t"] > 0][0]), T),
               e_F_T=float(e["e_F"][-1]), e_Fp_T=float(e["e_Fp"][-1]), t_end=float(e["t"][-1]))
    rec.update({k: v for k, v in c.items() if k != "deaths_cum"})
    return rec, res, e, c
