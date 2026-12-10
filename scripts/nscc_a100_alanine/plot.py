"""Figures of the NSCC A100 alanine wall-clock study (figures/nscc_a100_alanine/).

    python scripts/nscc_a100_alanine/plot.py            # every figure whose inputs exist

Every title names the hardware, read from the records (GPU model, host CPU model, cores the run was pinned to).

A  throughput: ms per step and microseconds per walker-step against N, three methods (benchmark windows)
C  median W against N (25-75 % bars), three methods, one panel per threshold; hollow marker = not reached
F  e_F against measured wall-clock at EVERY rung (N, T_N), the three methods in each panel (median and 25-75 % band
   over the production seeds), for the three clocks (timed / e2e / full): all_N_T_wallclock/
N  the configurations against each other: one panel per method, one curve per rung (median e_F against wall-clock,
   colour = N), and a fourth panel with each method's best rung
S  the same curves against the simulated time per walker and against the aggregate simulated time N x t (the
   equal-budget view: no hardware in it)
G  threshold sweep: wall time to persistent accuracy against the threshold, best rung per method

A run's error at time t is its value at the latest save at or before t.  A band spans only the window where EVERY
seed of the arm has a save, so nothing is extrapolated past a run's last save (its completion or the wall cap).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ala_common as AC  # noqa: E402
import analyze as AZ  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

FIG = os.environ.get("ALA_FIG_ROOT") or os.path.join(AC.ROOT, "figures", "nscc_a100_alanine")
COL = {"abf": "#257de0", "fr": "#f47230", "smc": "#00b894"}       # categorical slots 1-3 (validated palette)
LS = {"abf": "-", "fr": "-", "smc": (0, (4, 2))}                  # the two selection arms overlap: SMC-WFR is dashed
MK = {"abf": "o", "fr": "s", "smc": "^"}
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#9dc8f7", "#519ced", "#2370cd", "#0e3d7e", "#081f45"])
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
CLOCK_X = {"timed": "wall-clock since the engine's timed start (s)", "e2e": "wall-clock since process launch (s)",
           "full": "wall-clock since process launch + initial ensemble (s)"}
YLIM = (0.1, 9.0)                    # kJ/mol; the reference's own noise floor on e_F is 0.20
XMIN_WALL = 4.0                      # s: before that no bin has reached c_min and the estimate is still the flat start
XMIN = {"wall": XMIN_WALL, "agg_ns": 0.5, "walker_ps": 1.0}
plt.rcParams.update({"axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.titlecolor": INK, "grid.color": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9, "legend.frameon": False})


HW = "one GPU (hardware not yet read)"          # set in main() from the records


def set_hw(recs):
    """'one NVIDIA A100-SXM4-40GB (host process on 2 cores of AMD EPYC 7713)' from the records' hardware."""
    global HW
    h = AZ.hardware(recs)
    if len(h["gpus"]) != 1:
        raise SystemExit(f"records from more than one GPU model: {h['gpus']}")
    cpu = " / ".join(c.replace(" 64-Core Processor", "") for c in h["cpu_models"])
    HW = f"one {h['gpus'][0]} (host process on {'/'.join(map(str, h['n_pinned']))} cores of {cpu})"


def offset(r, clock):
    return {"timed": 0.0, "e2e": r["start_overhead_s"], "full": r["start_overhead_s"] + r["init_wall_s"]}[clock]


def curves(recs, x="wall", clock="timed"):
    """[(x, e_F)] per run; x = wall-clock (clock), 'walker_ps' (simulated time per walker) or 'agg_ns' (N x t)."""
    out = []
    for r in recs:
        e = np.asarray(r["e_F"], float)
        if x == "wall":
            t = np.asarray(r["wall_s_at_save"], float) + offset(r, clock)
        else:
            dt = r["T_N_ps"] / r["n_steps"]
            t = np.asarray(r["save_step"], float) * dt * (r["N"] / 1000.0 if x == "agg_ns" else 1.0)
        out.append((t, e))
    return out


def band(runs, n=240):
    t0 = max(float(t[t > 0][0]) for t, _ in runs)
    t1 = min(float(t[-1]) for t, _ in runs)
    if not t1 > t0:
        return None
    g = np.logspace(math.log10(t0), math.log10(t1), n)
    E = np.array([e[np.searchsorted(t, g, side="right") - 1] for t, e in runs])
    q25, q50, q75 = np.percentile(E, [25, 50, 75], axis=0)
    return g, q25, q50, q75


def logax(ax, y=True):
    ax.set_xscale("log")
    if y:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}" if f"{v:e}"[0] in "25" else ""))
    ax.grid(alpha=0.9, which="major", lw=0.6)
    ax.grid(alpha=0.5, which="minor", lw=0.3)
    ax.set_axisbelow(True)


def save(fig, name, sub=None):
    d = os.path.join(FIG, sub) if sub else FIG
    os.makedirs(d, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(d, f"{name}.{ext}"), dpi=140)
    plt.close(fig)
    print("wrote", os.path.relpath(os.path.join(d, name + ".png"), AC.ROOT))


def tlabel(ps):
    return f"{ps:g} ps" if ps < 1000 else f"{ps / 1000:g} ns"


def rung_title(S, N, recs=None):
    return f"N = {N}, T_N = {tlabel(AC.n_steps_for(S, N) * S['dt'])}"


# ------------------------------------------------------------------------------------------------ A
def fig_A():
    p = os.path.join(AZ.AN, "bench_summary.json")
    if not os.path.exists(p):
        return
    rows = AZ.jload(p)["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for m in AC.METHODS:
        r = sorted((x for x in rows if x["method"] == m), key=lambda x: x["N"])
        if not r:
            continue
        N = [x["N"] for x in r]
        axes[0].plot(N, [x["c_ss_ms"] for x in r], color=COL[m], ls=LS[m], marker=MK[m], ms=5, lw=1.8, label=AC.LABEL[m])
        axes[1].plot(N, [x["us_per_walker_step"] for x in r], color=COL[m], ls=LS[m], marker=MK[m], ms=5, lw=1.8,
                     label=AC.LABEL[m])
    for ax, yl in zip(axes, ("ms per step (all N walkers)", "microseconds per walker-step")):
        logax(ax)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("walkers N")
        ax.set_ylabel(yl)
    axes[0].legend()
    axes[0].set_title("Cost of one step on " + HW.split(" (")[0], fontsize=10, loc="left")
    axes[1].set_title("Cost per walker-step (what the budget B is counted in)", fontsize=10, loc="left")
    fig.suptitle(f"Alanine dipeptide, xi = phi, float64 torch engine on {HW}: steady-state throughput", fontsize=11, wrap=True,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "A_throughput")


# ------------------------------------------------------------------------------------------------ F
def fig_F(S, arms, clock):
    Ns = sorted({a["N"] for a in arms.values()})
    ncol = 4
    nrow = int(math.ceil(len(Ns) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15.5, 3.45 * nrow + 0.9), sharey=True, squeeze=False)
    for ax in axes.flat[len(Ns):]:
        ax.set_visible(False)
    thr = S["thresholds"]["mid"]
    rows, wrows = [], []
    for ax, N in zip(axes.flat, Ns):
        txt = []
        capped = 0
        for m in AC.methods_for(N):
            a = arms.get(f"{m}{N}")
            if a is None:
                continue
            R = a["recs"]
            capped = max(capped, sum(r["truncated"] for r in R))
            ck = {"timed": "", "e2e": "_e2e", "full": "_full"}[clock]
            W = AZ.W_of(R, "mid", ck)
            wq = [AZ.qinf(W, q) for q in (25, 50, 75)]
            nc = int(np.isinf(W).sum())
            wrows.append((N, a["T_N_ps"], m, clock, len(R), nc, *wq))
            if math.isfinite(wq[1]):
                ax.axvline(wq[1], color=COL[m], ls=":", lw=1.1)
                ax.plot(wq[1], thr, MK[m], color=COL[m], ms=6, mec="white", mew=1.0, zorder=5)
                txt.append(f"{AC.LABEL[m]}: {wq[1]:.3g} s" + (f" ({nc}/{len(R)} cens.)" if nc else ""))
            else:
                txt.append(f"{AC.LABEL[m]}: not reached ({nc}/{len(R)} cens.)")
            b = band(curves(R, "wall", clock))
            if b is None:
                continue
            t, q25, q50, q75 = b
            ax.fill_between(t, q25, q75, color=COL[m], alpha=0.16, lw=0)
            ax.plot(t, q50, color=COL[m], ls=LS[m], lw=1.8, label=AC.LABEL[m])
            rows += [(N, a["T_N_ps"], m, clock, len(R), *v) for v in zip(t, q25, q50, q75)]
        ax.axhline(thr, color=INK2, ls="--", lw=0.8)
        ax.text(0.98, 0.97, "median W_mid\n" + "\n".join(txt), transform=ax.transAxes, ha="right", va="top",
                fontsize=7.5, color=INK, bbox=dict(boxstyle="round", fc="white", ec=GRID, alpha=0.92))
        logax(ax)
        ax.set_ylim(*YLIM)
        ax.set_xlim(left=XMIN_WALL)
        ax.set_title(rung_title(S, N) + (f"  (stopped at the {S['wall_cap_s']:g} s cap)" if capped else ""),
                     fontsize=9.5, loc="left")
        ax.tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("e_F (kJ/mol)")
    for ax in axes.flat:
        if ax.get_visible():
            ax.set_xlabel(CLOCK_X[clock], fontsize=8)
    axes.flat[min(1, len(Ns) - 1)].legend(fontsize=8, loc="lower left")
    n_seeds = max(len(a["recs"]) for a in arms.values())
    fig.suptitle(f"Alanine dipeptide (xi = phi) on {HW}: free-energy error against measured wall-clock at every "
                 f"(N, T_N) with N x T_N = {S['B'] * S['dt'] / 1000:g} walker-ns\n"
                 f"median and 25-75 % band over {n_seeds} seeds; dashed: mid threshold {thr} kJ/mol; marker and "
                 f"dotted line: median wall time to persistent mid accuracy", fontsize=11, x=0.01, ha="left", wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.9 / (3.45 * nrow + 0.9)))
    save(fig, f"alanine_all_N_T_eF_vs_wallclock_{clock}", "all_N_T_wallclock")
    d = os.path.join(FIG, "all_N_T_wallclock")
    with open(os.path.join(d, f"all_N_T_eF_vs_wallclock_{clock}.csv"), "w") as f:
        f.write("N,T_N_ps,method,clock,n_seeds,t_s,eF_q25,eF_median,eF_q75\n")
        for r in rows:
            f.write(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in r) + "\n")
    with open(os.path.join(d, f"all_N_T_W_mid_{clock}.csv"), "w") as f:
        f.write("N,T_N_ps,method,clock,n_seeds,n_censored,W_mid_q25,W_mid_median,W_mid_q75\n")
        for r in wrows:
            f.write(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in r) + "\n")


# ------------------------------------------------------------------------------------------------ N and S
def ncolor(N, Ns):
    lo, hi = math.log2(min(Ns)), math.log2(max(Ns))
    return SEQ((math.log2(N) - lo) / max(hi - lo, 1e-9))


def fig_configs(S, arms, x, clock, name, xlabel, title):
    Ns = sorted({a["N"] for a in arms.values()})
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.7), sharey=True)
    thr = S["thresholds"]["mid"]
    best = {m: AZ.best_arm(arms, m, "mid", {"timed": "", "e2e": "_e2e", "full": "_full"}[clock]) for m in AC.METHODS}
    for ax, m in zip(axes, AC.METHODS):
        ends = []
        for N in Ns:
            a = arms.get(f"{m}{N}")
            if a is None:
                continue
            b = band(curves(a["recs"], x, clock))
            if b is None:
                continue
            t, _, q50, _ = b
            ax.plot(t, q50, color=ncolor(N, Ns), lw=1.6)
            ends.append((t[-1], q50[-1], N))
        last = None                                 # direct labels at the curve ends (identity is not colour alone),
        for te, ee, N in sorted(ends, key=lambda v: -v[1]):     # skipped where they would collide
            if last is None or abs(math.log10(ee / last[1])) > 0.045 or abs(math.log10(te / last[0])) > 0.25:
                ax.annotate(f"N {N}", (te, ee), xytext=(3, 0), textcoords="offset points", fontsize=6.5, color=INK2,
                            va="center")
                last = (te, ee)
        ax.axhline(thr, color=INK2, ls="--", lw=0.8)
        logax(ax)
        ax.set_ylim(*YLIM)
        if ends:
            ax.set_xlim(XMIN[x], 3.0 * max(e[0] for e in ends))
        ax.set_title(f"{AC.LABEL[m]}: one curve per N", fontsize=10, loc="left")
        ax.set_xlabel(xlabel)
    ax = axes[3]
    for m in AC.METHODS:
        if best[m] is None:
            continue
        a = arms[f"{m}{best[m][1]}"]
        b = band(curves(a["recs"], x, clock))
        if b is None:
            continue
        t, q25, q50, q75 = b
        ax.fill_between(t, q25, q75, color=COL[m], alpha=0.16, lw=0)
        ax.plot(t, q50, color=COL[m], ls=LS[m], lw=2, label=f"{AC.LABEL[m]}, N = {a['N']}")
    ax.axhline(thr, color=INK2, ls="--", lw=0.8)
    logax(ax)
    ax.set_ylim(*YLIM)
    ax.set_xlim(left=XMIN[x])
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Best N of each method (fastest W_mid)", fontsize=10, loc="left")
    ax.set_xlabel(xlabel)
    axes[0].set_ylabel("median e_F (kJ/mol)")
    sm = plt.cm.ScalarMappable(cmap=SEQ, norm=matplotlib.colors.LogNorm(min(Ns), max(Ns)))
    cb = fig.colorbar(sm, ax=axes[:3], pad=0.01, fraction=0.025, aspect=30)
    cb.set_label("walkers N (T_N = budget / N)")
    cb.set_ticks(Ns)
    cb.set_ticklabels([str(n) for n in Ns])
    cb.ax.minorticks_off()
    cb.outline.set_visible(False)
    fig.subplots_adjust(top=0.80)
    fig.suptitle(title, fontsize=11, x=0.01, ha="left", wrap=True)
    save(fig, name)


# ------------------------------------------------------------------------------------------------ C
def fig_C(S, arms):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    for ax, name in zip(axes, AC.THR_NAMES):
        top = []
        for m in AC.METHODS:
            A = sorted((a for a in arms.values() if a["method"] == m), key=lambda a: a["N"])
            N = np.array([a["N"] for a in A], float)
            Q = np.array([[AZ.qinf(AZ.W_of(a["recs"], name), q) for q in (25, 50, 75)] for a in A])
            ok = np.isfinite(Q[:, 1])
            hi = np.where(np.isfinite(Q[:, 2]), Q[:, 2], Q[:, 1])
            ax.errorbar(N[ok], Q[ok, 1], yerr=[Q[ok, 1] - Q[ok, 0], hi[ok] - Q[ok, 1]], color=COL[m], ls=LS[m],
                        marker=MK[m], ms=5.5, lw=1.7, capsize=2, label=AC.LABEL[m], mec="white", mew=0.8)
            top.append((m, N[~ok]))
        logax(ax)
        ax.set_xscale("log", base=2)
        y1 = ax.get_ylim()[1]
        for k, (m, Nn) in enumerate(top):           # not reached within the run: hollow markers on a top rail
            if len(Nn):
                ax.plot(Nn, np.full(len(Nn), y1 * (1.25 + 0.0 * k)), MK[m], mfc="white", mec=COL[m], ms=5.5, mew=1.2,
                        clip_on=False, zorder=6)
        ax.set_title(f"{name} threshold: e_F <= {S['thresholds'][name]} kJ/mol", fontsize=10, loc="left", pad=14)
        ax.set_xlabel("walkers N")
    axes[0].set_ylabel("median wall time to persistent accuracy (s)")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Alanine dipeptide (xi = phi) on {HW}: wall time to persistent accuracy against N "
                 "(bars: 25-75 %; hollow markers on the top rail: median not reached within the run)", fontsize=11, wrap=True,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save(fig, "C_W_vs_N")


# ------------------------------------------------------------------------------------------------ G
def fig_G(S):
    p = os.path.join(AZ.AN, "threshold_sweep.json")
    if not os.path.exists(p):
        return
    d = AZ.jload(p)
    eps = np.array(d["thresholds"])
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for m in AC.METHODS:
        W = np.array([AC.num(w) for w in d["best"][m]["W"]])
        Nb = d["best"][m]["N"]
        ok = np.isfinite(W)
        ax.plot(eps[ok], W[ok], color=COL[m], ls=LS[m], marker=MK[m], ms=4.5, lw=1.8, label=AC.LABEL[m], mec="white",
                mew=0.6)
        last = None
        for e, w, n in zip(eps[ok], W[ok], np.array(Nb)[ok]):
            if n != last and m != "smc":
                ax.annotate(f"N {n}", (e, w), xytext=(0, 7 if m == "abf" else -11), textcoords="offset points",
                            fontsize=6.5, color=INK2, ha="center")
                last = n
    for name in AC.THR_NAMES:
        ax.axvline(S["thresholds"][name], color=INK2, ls="--", lw=0.7)
        ax.text(S["thresholds"][name], 1.0, name, transform=ax.get_xaxis_transform(), fontsize=7.5, color=INK2,
                ha="center", va="bottom")
    logax(ax)
    ax.invert_xaxis()
    ax.set_xlabel("accuracy threshold on e_F (kJ/mol); tighter to the right")
    ax.set_ylabel("median wall time to persistent accuracy (s)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Best rung of each method at every threshold (labels: the rung, where it changes)", fontsize=10,
                 loc="left", pad=14)
    fig.tight_layout()
    save(fig, "G_threshold_sweep")


def main(kind="prod"):
    S0 = AC.spec()
    bench = [r for N in S0["N_ladder"] for m in AC.methods_for(N) for r in AZ.records("bench", f"{m}{N}")]
    S, arms = AZ.prod_arms(kind)
    recs = bench + [r for a in arms.values() for r in a["recs"]]
    if not recs:
        return
    set_hw(recs)
    fig_A()
    if not arms:
        return
    wns = S["B"] * S["dt"] / 1000
    for clock in ("timed", "e2e", "full"):
        fig_F(S, arms, clock)
    fig_configs(S, arms, "wall", "timed", "N_configurations_vs_wallclock", CLOCK_X["timed"],
                f"Alanine dipeptide (xi = phi) on {HW}: which (N, T_N) converges first in wall-clock?  "
                f"Every curve spends the same N x T_N = {wns:g} walker-ns or stops at the {S['wall_cap_s']:g} s cap")
    fig_configs(S, arms, "wall", "full", "N_configurations_vs_wallclock_full", CLOCK_X["full"],
                f"Alanine dipeptide (xi = phi) on {HW}, clock from process launch and with the initial ensemble "
                f"charged: which (N, T_N) converges first?")
    fig_configs(S, arms, "agg_ns", "timed", "S_configurations_vs_aggregate_time",
                "aggregate simulated time N x t (walker-ns)",
                "Alanine dipeptide (xi = phi): the same runs against the sampling spent (N x t), no hardware in it")
    fig_configs(S, arms, "walker_ps", "timed", "S_configurations_vs_time_per_walker",
                "simulated time per walker t (ps)",
                "Alanine dipeptide (xi = phi): the same runs against the simulated time of each walker")
    fig_C(S, arms)
    fig_G(S)


if __name__ == "__main__":
    if len(sys.argv) > 1:                      # e.g. 'smoke': figures of another record kind into figures/.../<kind>/
        FIG = os.path.join(FIG, sys.argv[1])
    main(sys.argv[1] if len(sys.argv) > 1 else "prod")
