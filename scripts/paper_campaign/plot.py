#!/usr/bin/env python3
"""Phase 6: figures and tables from the reduced summaries (analyze.py) and the frozen campaign files.

    python scripts/paper_campaign/plot.py [--summaries DIR] [--out DIR] [--only fig2,table3,fig5,table4,...]

Inputs (all small, all in git):
  results/paper_campaign/summaries/{curves,per_seed,calibration,mechanism,meta,verify}.json, {profiles,geometry}.npz
  results/paper_campaign/summaries/wallclock.json      Experiment II (analyze.py --wallclock): Figure 5, Table 4
  results/paper_campaign/analysis/prod/table1.json     the preregistered statistics (never recomputed here)
  configs/paper_campaign/benchmarks.json, results/paper_campaign/calibration/frozen.json
Outputs: results/paper_campaign/figures/fig*.{pdf,png} (vector PDF + 200 dpi PNG) and
results/paper_campaign/tables/table{1,2,3,3b,4a,4b,4c}_*.{md,tex}.  Login node, about a minute.  Per-panel sources and
caveats: results/paper_campaign/figures/NOTES.md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
os.environ.setdefault("MPLCONFIGDIR", "/scratch/users/nus/e1297740/cache/mpl")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# ------------------------------------------------------------------------------------------------ shared style
# One palette for every figure (plan section 7): ABF dark gray, ABF-w10 lighter gray (dashed: it sits next to green),
# Diffusion orange, Linear green, FR blue, SMC-FR purple.  The four method hues are Okabe-Ito / Tol steps that pass
# the colour-vision-deficiency separation check (dataviz validate_palette.js, all pairs, light surface).
PALETTE = {"abf": "#333333", "abf_w10": "#ABABAB", "laplacian": "#D55E00", "linear": "#009E73", "fr": "#0072B2",
           "smc": "#AA3377"}
LABEL = {"abf": "ABF", "abf_w10": "ABF-w10", "laplacian": "ABF-Diffusion", "linear": "ABF-Linear", "fr": "ABF-FR",
         "smc": "ABF-SMC-FR"}
LS = {"abf_w10": (0, (4, 2))}
SHORT = {"abf": "ABF", "abf_w10": "w10", "laplacian": "Diff.", "linear": "Lin.", "fr": "FR", "smc": "SMC"}
ORDER = ("abf", "abf_w10", "laplacian", "linear", "fr", "smc")
METHODS5 = ("abf", "laplacian", "linear", "fr", "smc")
# ABF-w10 (ABF with a 10 ps ramp) is a secondary, supplementary configuration: every main figure and table shows the
# five methods with ABF as the only baseline; figS1 / tableS1 / tableS2 (supplementary/) switch SHOW_W10 on.
SHOW_W10 = False


def _order():
    return ORDER if SHOW_W10 else METHODS5
SEL = ("laplacian", "linear", "fr", "smc")
BENCH = {"gateway": ("B1", "entropic gateway"), "b2": ("B2", "three-well bi-channel"),
         "lta": ("B3", "ethane / LTA 150 K"), "alanine_phi": ("B4", r"alanine dipeptide, $\xi=\phi$"),
         "alanine_psi": ("B5", r"alanine dipeptide, $\xi=\psi$"),
         "alanine_2d": ("B6", r"alanine dipeptide, $\xi=(\phi,\psi)$")}
BLOCKS = ("gateway", "b2", "lta", "alanine_phi", "alanine_psi", "alanine_2d")
CAL_TITLE = {"gateway": "gateway", "b2": "three-well", "lta": "LTA", "alanine_phi": r"$\phi$", "alanine_psi": r"$\psi$",
             "alanine_2d": r"$(\phi,\psi)$"}
CAL_NAME = {"gateway": "gateway", "b2": "b2", "lta": "lta", "alanine_phi": "alanine_phi", "alanine_psi": "alanine_psi",
            "alanine_2d": "alanine_2d"}
TIME_LABEL = {"gateway": "time $t$ (reduced units)", "b2": "time $t$ (reduced units)", "lta": "time $t$ (reduced units)",
              "alanine_phi": "time (ps)", "alanine_psi": "time (ps)", "alanine_2d": "time (ps)"}
EF_UNIT = {"gateway": "", "b2": "", "lta": " (kJ/mol)", "alanine_phi": " (kJ/mol)", "alanine_psi": " (kJ/mol)",
           "alanine_2d": " (kJ/mol)"}
EFP_UNIT = {"gateway": "", "b2": "", "lta": " (kJ/mol/rad)", "alanine_phi": " (kJ/mol/rad)",
            "alanine_psi": " (kJ/mol/rad)", "alanine_2d": " (kJ/mol/rad)"}
LOGX = {"gateway": True, "lta": True, "b2": False, "alanine_phi": False, "alanine_psi": False, "alanine_2d": False}
XMIN = {"gateway": 0.01, "lta": 0.1, "b2": 0.0, "alanine_phi": 0.0, "alanine_psi": 0.0, "alanine_2d": 0.0}
INK, INK2, GRID = "#222222", "#666666", "#E6E6E6"

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.3, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 200, "figure.dpi": 100, "mathtext.default": "regular",
})


def _style(m):
    return dict(color=PALETTE[m], ls=LS.get(m, "-"), lw=1.3 if m != "abf" else 1.5)


def _letter(ax, k, x=-0.02, y=1.02):
    ax.text(x, y, f"({chr(97 + k)})", transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="right")


def _legend_handles(arms):
    return [Line2D([], [], **_style(m), label=LABEL[m]) for m in arms]


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"wrote {os.path.relpath(os.path.join(out, name), ROOT)}.{{pdf,png}}")


def _f(v):
    return float("inf") if v == "inf" else (float("nan") if v == "nan" else float(v))


class Data:
    def __init__(self, sdir):
        self.sdir = sdir
        J = lambda n: json.load(open(os.path.join(sdir, n)))  # noqa: E731
        self.curves = J("curves.json")
        self.per_seed = J("per_seed.json")
        self.calib = J("calibration.json")
        self.mech = J("mechanism.json")
        self.meta = J("meta.json")
        self.verify = J("verify.json")
        self.prof = np.load(os.path.join(sdir, "profiles.npz"))
        self.geo = np.load(os.path.join(sdir, "geometry.npz"), allow_pickle=False)
        self.table1 = json.load(open(os.path.join(ROOT, "results", "paper_campaign", "analysis", "prod", "table1.json")))
        self.bench = json.load(open(os.path.join(ROOT, "configs", "paper_campaign", "benchmarks.json")))
        self.frozen = json.load(open(os.path.join(ROOT, "results", "paper_campaign", "calibration", "frozen.json")))

    def band(self, b, arm, key):
        c = self.curves[b]
        q = c["arms"][arm][key]
        return (np.array([_f(v) for v in c["t"]]), np.array([_f(v) for v in q[0]]), np.array([_f(v) for v in q[1]]),
                np.array([_f(v) for v in q[2]]))

    def arms(self, b):
        return [m for m in _order() if m in self.curves[b]["arms"]]

    def seeds(self, b, arm, key):
        return np.array([_f(v[key]) for v in self.per_seed[b][arm].values()])


def _plot_band(ax, d, b, arm, key, tmin=None, scale=1.0, label=None, alpha=0.14, **kw):
    t, lo, md, hi = d.band(b, arm, key)
    m = np.isfinite(md)
    if tmin is not None:
        m &= t >= tmin
    st = _style(arm)
    st.update(kw)
    ax.fill_between(t[m], lo[m] * scale, hi[m] * scale, color=PALETTE[arm], alpha=alpha, lw=0)
    ax.plot(t[m], md[m] * scale, label=label, **st)


def _xaxis(ax, b, label=True):
    c_t0 = None
    if LOGX[b]:
        ax.set_xscale("log")
        ax.set_xlim(XMIN[b], None)
    else:
        ax.set_xlim(XMIN[b], None)
    if label:
        ax.set_xlabel(TIME_LABEL[b])
    return c_t0


def _window(ax, d, b):
    """Shade the part before the primary window t0 (not integrated in I_F)."""
    t0 = d.curves[b]["window"][0]
    if t0 > 0:
        lo = XMIN[b] if XMIN[b] > 0 else 0.0
        ax.axvspan(lo, t0, color="#F2F2F2", lw=0, zorder=0)


def _floor(ax, y, text, loc="left", va="top"):
    if y is None or not np.isfinite(y) or y <= 0:
        return
    ax.axhline(y, color=INK2, lw=0.7, ls=":", zorder=1)
    lo, hi = ax.get_ylim()
    if ax.get_yscale() == "log" and lo > 0.6 * y:
        ax.set_ylim(0.6 * y, hi)
    ax.text(0.98 if loc == "right" else 0.03, y * (0.93 if va == "top" else 1.04), text,
            transform=ax.get_yaxis_transform(), ha=loc, va=va, fontsize=5.8, color=INK2)


def _tick(v, _pos=None):
    if v <= 0:
        return ""
    e = math.floor(math.log10(v) + 1e-9)
    if -3 <= e <= 3:
        return f"{v:g}"
    m = v / 10 ** e
    return f"$10^{{{e}}}$" if abs(m - 1) < 1e-6 else f"${m:g}\\times10^{{{e}}}$"


def _logy(ax, axis="y"):
    """Compact log-axis labels (0.01, 0.1, 1, ...); minor labels only when the axis spans less than ~1.5 decades, and a
    linear axis when it spans less than a factor 3 (a log axis would then show a single tick)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    a = ax.yaxis if axis == "y" else ax.xaxis
    lo, hi = ax.get_ylim() if axis == "y" else ax.get_xlim()
    if lo > 0 and hi / lo < 3:
        (ax.set_yscale if axis == "y" else ax.set_xscale)("linear")
        return
    a.set_major_formatter(FuncFormatter(_tick))
    if lo > 0 and hi / lo < 100:
        a.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
        a.set_minor_formatter(FuncFormatter(_tick))
    else:
        a.set_minor_formatter(NullFormatter())


# ---------------------------------------------------------------------------------------------- Figure 1 geometry
def fig1(d, out):
    g = d.geo
    fig = plt.figure(figsize=(7.4, 4.4))
    gs = fig.add_gridspec(2, 4, hspace=0.6, wspace=0.62, height_ratios=[1, 1])
    k = 0
    # (a) gateway potential
    ax = fig.add_subplot(gs[0, 0])
    x, y, V = g["gateway/x"], g["gateway/y"], g["gateway/V"]
    cs = ax.contourf(x, y, np.minimum(V, 2.5), levels=np.linspace(0, 2.5, 11), cmap="Blues_r")
    ax.contour(x, y, np.minimum(V, 2.5), levels=np.linspace(0, 2.5, 11), colors="white", linewidths=0.3)
    ax.set_xlabel("$x$ (reaction coordinate)")
    ax.set_ylabel("$y$ (hidden)")
    ax.set_title("B1: $V(x,y)$", loc="left")
    ax.grid(False)
    ax.annotate("gate, $\\omega$ = 32", xy=(0.0, 0.06), xytext=(0.12, 0.8), fontsize=6, color=INK,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.5))
    cb = fig.colorbar(cs, ax=ax, fraction=0.05, pad=0.02)
    cb.ax.tick_params(labelsize=5.5)
    _letter(ax, k); k += 1
    # (b) B2 potential
    ax = fig.add_subplot(gs[0, 1])
    x, y, V = g["b2/x"], g["b2/y"], g["b2/V"]
    lv = np.linspace(-4, 3, 15)
    cs = ax.contourf(x, y, np.clip(V, -4, 3), levels=lv, cmap="Blues_r")
    ax.contour(x, y, np.clip(V, -4, 3), levels=lv, colors="white", linewidths=0.3)
    st = g["b2/stationary"]
    ax.plot(st[:3, 0], st[:3, 1], "o", ms=3, color="white", mec=INK, mew=0.5)
    ax.plot(st[3:6, 0], st[3:6, 1], "x", ms=3.5, color=INK, mew=0.8)
    ax.axvspan(-0.5, 0.5, ymin=0, ymax=1, color="white", alpha=0.12, lw=0)
    ax.text(0, 2.75, "upper channel", ha="center", fontsize=6, color=INK)
    ax.text(0, -1.25, "lower channel", ha="center", va="top", fontsize=6, color=INK,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
    ax.set_xlabel("$x$ (reaction coordinate)")
    ax.set_ylabel("$y$ (hidden)")
    ax.set_title("B2: $V(x,y)$", loc="left")
    ax.set_ylim(-2, 3.2)
    ax.grid(False)
    cb = fig.colorbar(cs, ax=ax, fraction=0.05, pad=0.02)
    cb.ax.tick_params(labelsize=5.5)
    _letter(ax, k); k += 1
    # (c) LTA framework: atoms in a slab around the channel axis (x), cages at x = a/2 + n a, windows at x = n a
    ax = fig.add_subplot(gs[0, 2])
    pos, kind, a = g["lta/pos"], g["lta/kind"], float(g["lta/a"])
    yc = a / 2
    sl = np.abs(pos[:, 1] - yc) < 2.2
    for kk, col, ms in (("Si", "#999999", 3.0), ("O", "#D55E00", 2.0)):
        m = sl & np.char.startswith(kind.astype(str), kk)
        ax.plot(pos[m, 0], pos[m, 2], "o", ms=ms, color=col, mew=0, alpha=0.8, label=kk)
    ax.axhline(yc, color=PALETTE["fr"], lw=0.7, ls="--")
    for xw in (0.0, a, 2 * a):
        ax.axvline(xw, color=INK2, lw=0.4, ls=":")
    # ethane (two united atoms, 1.54 A) in a cage, and the direction of the reaction coordinate
    ax.plot([a / 2 - 0.77, a / 2 + 0.77], [yc + 0.9, yc + 0.9], "-o", color=INK, ms=3.5, lw=1.5)
    ax.annotate("", xy=(1.5 * a, yc - 0.9), xytext=(0.5 * a, yc - 0.9),
                arrowprops=dict(arrowstyle="->", color=PALETTE["fr"], lw=0.9))
    ax.set_xlim(-1.5, 2 * a + 1.5)
    ax.set_ylim(-1.5, a + 1.5)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ along the channel (Å)")
    ax.set_ylabel("$z$ (Å)")
    ax.set_title("B3: LTA, W = window", loc="left", pad=11)
    top = ax.secondary_xaxis("top")
    top.set_xticks([0.0, 0.5 * a, a, 1.5 * a, 2 * a], ["W", "cage", "W", "cage", "W"], fontsize=5.6, color=INK2)
    top.tick_params(length=0, pad=1)
    top.spines["top"].set_visible(False)
    ax.grid(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=5.5, handletextpad=0.1, borderpad=0.1,
              markerscale=1.2, labelspacing=0.2)
    _letter(ax, k, y=1.09); k += 1
    # (d) alanine dipeptide schematic: backbone and the two torsions
    ax = fig.add_subplot(gs[0, 3])
    _alanine_schematic(ax)
    ax.set_title("B4–B6: Ace-Ala-Nme", loc="left")
    _letter(ax, k); k += 1
    # (e) gateway F(x)
    ax = fig.add_subplot(gs[1, 0])
    xr, Fr, em = g["gateway/x_ref"], g["gateway/F_ref"], g["gateway/eval_mask"].astype(bool)
    ax.plot(xr, Fr - Fr.min(), color=INK, lw=1.3)
    ax.axvspan(-1.8, -1.5, color="#F2F2F2", lw=0)
    ax.axvspan(1.5, 1.8, color="#F2F2F2", lw=0)
    ax.axvspan(0.5, 1.8, color=PALETTE["fr"], alpha=0.08, lw=0)
    ax.text(1.0, 0.95, "right well\n$x>0.5$", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.8,
            zorder=5)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$F(x)$ (reduced energy)")
    ax.set_title("B1: $F(x)$, analytic", loc="left")
    ax.set_xlim(-1.8, 1.8)
    _letter(ax, k); k += 1
    # (f) B2 F(x)
    ax = fig.add_subplot(gs[1, 1])
    xr, Fr = g["b2/x_ref"], g["b2/F_ref"]
    ax.plot(xr, Fr - Fr.min(), color=INK, lw=1.3)
    ax.axvspan(-0.5, 0.5, color=PALETTE["fr"], alpha=0.08, lw=0)
    ax.axvspan(-3, -2.5, color="#F2F2F2", lw=0)
    ax.axvspan(2.5, 3, color="#F2F2F2", lw=0)
    ax.text(0, 0.92, "gate\n$|x|\\leq0.5$", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$F(x)$ (reduced energy)")
    ax.set_title("B2: $F(x)$, quadrature", loc="left")
    ax.set_xlim(-3, 3)
    _letter(ax, k); k += 1
    # (g) LTA F(phi)
    ax = fig.add_subplot(gs[1, 2])
    gp, Fr = g["lta/grid_phi"], g["lta/F_ref"]
    ax.plot(gp, Fr - Fr.min(), color=INK, lw=1.3)
    wh = 1.5 * 2 * np.pi / a
    ax.axvspan(-wh, wh, color=PALETTE["fr"], alpha=0.08, lw=0)
    ax.text(0, 0.06, "window\n$|z|<1.5$ Å", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6)
    ax.set_xlabel(r"$\xi=2\pi x_{\rm COM}/a$ (rad)")
    ax.set_ylabel(r"$F(\xi)$ (kJ/mol)")
    ax.set_title(r"B3: $F(\xi)$, exact MC", loc="left")
    ax.set_xlim(-np.pi, np.pi)
    _letter(ax, k); k += 1
    # (h) alanine (phi, psi) MBAR surface with the basins
    ax = fig.add_subplot(gs[1, 3])
    gr = np.degrees(g["alanine/grid"])
    F2 = g["alanine/F2"]
    F2 = F2 - np.nanmin(F2)
    lv = np.arange(0, 42, 4)
    cs = ax.contourf(gr, gr, np.minimum(F2, 40).T, levels=lv, cmap="cividis")
    ax.contour(gr, gr, np.minimum(F2, 40).T, levels=lv, colors="white", linewidths=0.25)
    for nm, (p, s) in d.mech["alanine"]["basins"].items():
        ax.plot(p, s, "o", ms=3, color="white", mec=INK, mew=0.5)
        if s > 120:
            ax.text(p + 12, s - 6, nm, fontsize=6, color="white", va="center")
        else:
            ax.text(p + 8, s + 8, nm, fontsize=6, color="white")
    ax.set_xlabel(r"$\phi$ (deg)")
    ax.set_ylabel(r"$\psi$ (deg)")
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_yticks([-180, -90, 0, 90, 180])
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_title(r"B4–B6: $F(\phi,\psi)$, MBAR", loc="left")
    cb = fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=5.5)
    cb.set_label("kJ/mol", fontsize=6)
    _letter(ax, k); k += 1
    _save(fig, out, "fig1_geometry")


def _alanine_schematic(ax):
    """A 2-D stick drawing of the alanine-dipeptide backbone (Ace-Ala-Nme) with the phi and psi torsions."""
    P = {"CH3a": (0.0, 0.0), "C0": (0.9, 0.5), "O0": (0.9, 1.4), "N1": (1.8, 0.0), "CA": (2.7, 0.5), "CB": (2.7, 1.45),
         "C1": (3.6, 0.0), "O1": (3.6, -0.95), "N2": (4.5, 0.5), "CH3b": (5.4, 0.0)}
    bonds = [("CH3a", "C0"), ("C0", "O0"), ("C0", "N1"), ("N1", "CA"), ("CA", "CB"), ("CA", "C1"), ("C1", "O1"),
             ("C1", "N2"), ("N2", "CH3b")]
    col = {"C": "#555555", "N": PALETTE["fr"], "O": PALETTE["laplacian"]}
    for a, b in bonds:
        ax.plot([P[a][0], P[b][0]], [P[a][1], P[b][1]], color=INK2, lw=1.4, zorder=1)
    lab = {"CH3a": "CH$_3$", "C0": "C", "O0": "O", "N1": "N", "CA": r"C$_\alpha$", "CB": r"C$_\beta$", "C1": "C",
           "O1": "O", "N2": "N", "CH3b": "CH$_3$"}
    for k, (x, y) in P.items():
        e = "N" if k.startswith("N") else ("O" if k.startswith("O") else "C")
        ax.plot(x, y, "o", ms=9, color="white", mec=col[e], mew=1.2, zorder=2)
        ax.text(x, y, lab[k], ha="center", va="center", fontsize=5.2, color=col[e], zorder=3)
    for (a, b), nm, dy in ((("N1", "CA"), r"$\phi$", -0.55), (("CA", "C1"), r"$\psi$", -0.55)):
        xm, ym = 0.5 * (P[a][0] + P[b][0]), 0.5 * (P[a][1] + P[b][1])
        ax.annotate("", xy=(xm + 0.22, ym + dy + 0.12), xytext=(xm - 0.22, ym + dy + 0.12),
                    arrowprops=dict(arrowstyle="->", color=PALETTE["smc"], lw=0.8, connectionstyle="arc3,rad=0.6"))
        ax.text(xm, ym + dy - 0.25, nm, ha="center", fontsize=8, color=PALETTE["smc"])
    ax.text(2.7, -1.75, r"$\phi$: C–N–C$_\alpha$–C,  $\psi$: N–C$_\alpha$–C–N", ha="center", fontsize=5.8, color=INK2)
    ax.text(2.7, -2.25, "vacuum, 300 K, BAOAB 1 fs", ha="center", fontsize=5.8, color=INK2)
    ax.set_xlim(-0.5, 5.9)
    ax.set_ylim(-2.5, 2.0)
    ax.set_aspect("equal")
    ax.axis("off")


# ------------------------------------------------------------------------------------------ Figure 2 convergence
ROW = {"gateway": "B1  gateway", "b2": "B2  three-well", "lta": "B3  ethane / LTA",
       "alanine_phi": r"B4  alanine, $\xi=\phi$", "alanine_psi": r"B5  alanine, $\xi=\psi$",
       "alanine_2d": r"B6  alanine, $\xi=(\phi,\psi)$"}


# column 3: the marginal error e_xi = ||p_hat - u||_L2 of the binned Gaussian KDE at the benchmark's calibration anchor
# sigma0 (the same h for every arm; scripts/paper_campaign/marginal.py).  Until 2026-12-17 it was the coarse-cell TV of
# the raw histogram (still in summaries/curves.json as "tv"; PREREGISTRATION §8 item 4).
FIG2_COLS = (("e_F", r"free-energy error $e_F$"), ("e_Fp", r"mean-force error $e_{F'}$"),
             ("exi", r"marginal error $e_\xi$ (KDE)"))
EXI_UNIT = {"gateway": "", "b2": "", "lta": r" (rad$^{-1/2}$)", "alanine_phi": r" (rad$^{-1/2}$)",
            "alanine_psi": r" (rad$^{-1/2}$)", "alanine_2d": r" (rad$^{-1}$)"}
W10_NOTE = ("Supplementary: strong-ABF configuration ABF-w10 (secondary, descriptive; an ABF hyperparameter, not a "
            "method; every selection method uses the 5 ps ramp, so a comparison with ABF-w10 changes two things at once)")


def _fig2_row(d, b, axs, k, title_row):
    """One benchmark row of Figure 2 (e_F, e_F', e_xi); the arms are d.arms(b) (ABF-w10 only when SHOW_W10)."""
    c = d.curves[b]
    for j, (key, title) in enumerate(FIG2_COLS):
        ax = axs[j]
        _window(ax, d, b)
        kk = key
        if b == "gateway" and key == "e_Fp":
            kk = "e_Fp_stat"
        for m in d.arms(b):
            _plot_band(ax, d, b, m, kk, tmin=(XMIN[b] if LOGX[b] else None))
        ax.set_yscale("log")
        _xaxis(ax, b, label=True)
        fl = c["floors"]
        if key == "exi":
            _floor(ax, _f(fl.get("exi", "nan")), "iid-uniform level")
            ax.set_ylabel(r"$e_\xi$" + EXI_UNIT[b])
        elif key == "e_Fp":
            if b == "gateway":
                ax.set_ylabel(r"$e_{F'}$ (bin floor removed)")
            elif b in ("b2",):
                _floor(ax, _f(fl.get("e_Fp", "nan")), "piecewise-constant floor")
                ax.set_ylabel(r"$e_{F'}$" + EFP_UNIT[b])
            elif b.startswith("alanine"):
                _floor(ax, _f(fl.get("e_Fp", "nan")), "reference noise")
                ax.set_ylabel(r"$e_{F'}$" + EFP_UNIT[b])
            else:
                ax.set_ylabel(r"$e_{F'}$" + EFP_UNIT[b])
        else:
            ax.set_ylabel(r"$e_F$" + EF_UNIT[b])
        _logy(ax)
        if LOGX[b]:
            _logy(ax, "x")
        if title_row:
            ax.set_title(title, fontsize=8, pad=10)
        _letter(ax, k)
        k += 1
    axs[0].text(-0.43, 0.5, ROW[b], transform=axs[0].transAxes, rotation=90, ha="center", va="center", fontsize=7.5,
                fontweight="bold")
    return k


def fig2(d, out):
    fig, axes = plt.subplots(6, 3, figsize=(7.2, 10.6), gridspec_kw=dict(hspace=0.45, wspace=0.34))
    fig.subplots_adjust(top=0.9)
    k = 0
    for i, b in enumerate(BLOCKS):
        k = _fig2_row(d, b, axes[i], k, title_row=(i == 0))
    for j in range(3):
        fig.align_ylabels(axes[:, j])
    fig.legend(handles=_legend_handles(_order()), loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.965),
               handlelength=2.2, columnspacing=1.2)
    fig.text(0.5, 0.937, "seed medians over 32 paired seeds, bands = interquartile range; gray: before the primary "
             "window $t_0$ (not integrated in $\\bar I_F$)", ha="center", fontsize=6.5, color=INK2)
    _save(fig, out, "fig2_convergence")

# ------------------------------------------------------------------------------- Figure 3 reconstruction (1-D)
F_UNIT = {"gateway": "reduced", "b2": "reduced", "lta": "kJ/mol", "alanine_phi": "kJ/mol", "alanine_psi": "kJ/mol"}
X_LAB = {"gateway": "$x$", "b2": "$x$", "lta": r"$\xi$ (rad)", "alanine_phi": r"$\phi$ (deg)",
         "alanine_psi": r"$\psi$ (deg)"}
T_MID = {"gateway": 2.0, "b2": 25.0, "lta": 12.0, "alanine_phi": 10.0, "alanine_psi": 10.0}
COL3A = {"gateway": "gateway", "b2": "three-well", "lta": "LTA", "alanine_phi": r"$\xi=\phi$",
         "alanine_psi": r"$\xi=\psi$"}


def _prof_x(d, b):
    P = d.prof
    if b.startswith("alanine"):
        n = P[f"{b}/F_ref"].shape[-1]
        return np.degrees(-np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n)
    return P[f"{b}/x"]


def fig3a(d, out):
    blocks = ("gateway", "b2", "lta", "alanine_phi", "alanine_psi")
    fig, axes = plt.subplots(3, 5, figsize=(7.4, 5.6), gridspec_kw=dict(hspace=0.5, wspace=0.36))
    fig.subplots_adjust(top=0.84)
    P = d.prof
    k = 0
    for j, b in enumerate(blocks):
        x = _prof_x(d, b)
        tt = P[f"{b}/t"]
        im = int(np.argmin(np.abs(tt - T_MID[b])))
        iT = len(tt) - 1
        Fr = P[f"{b}/F_ref"]
        if b.startswith("alanine"):
            w = P[f"{b}/w_eq"]
            Fr = Fr - np.sum(np.where(w > 0, w * Fr, 0)) / w[w > 0].sum()
        else:
            if b == "gateway":
                em = P["gateway/eval_mask"].astype(bool)
                Fr = np.where(em, Fr, np.nan)
        ax = axes[0, j]
        ax.plot(x, Fr - np.nanmin(Fr), color="#BBBBBB", lw=3.2, label="reference", zorder=1)
        off = np.nanmin(Fr)
        for m in METHODS5:
            F = P[f"{b}/{m}/rep_F"][im]
            if b == "gateway":
                F = np.where(P["gateway/eval_mask"].astype(bool), F, np.nan)
            if b.startswith("alanine"):
                F = np.where(np.isfinite(P[f"{b}/F_ref"]), F, np.nan)
            ax.plot(x, F - off, color=PALETTE[m], lw=0.9, zorder=2)
        tu = "" if not b.startswith("alanine") else " ps"
        ax.set_title(f"$\\bf{{{BENCH[b][0]}}}$ {COL3A[b]}\n$t$ = {tt[im]:g}{tu}", loc="left")
        if j == 0:
            ax.set_ylabel(r"estimate $\hat F$ (one seed)")
        if b.startswith("alanine"):
            ax.set_ylim(-2, 45)
        _letter(ax, k); k += 1
        for r, (ii, lab) in enumerate(((im, "error at"), (iT, "error at"))):
            ax = axes[1 + r, j]
            ax.axhline(0, color=INK2, lw=0.5)
            for m in METHODS5:
                Dq = P[f"{b}/{m}/D_q"][:, ii]
                if b == "gateway":
                    em = P["gateway/eval_mask"].astype(bool)
                    Dq = np.where(em[None], Dq, np.nan)
                ax.fill_between(x, Dq[0], Dq[2], color=PALETTE[m], alpha=0.13, lw=0)
                ax.plot(x, Dq[1], color=PALETTE[m], lw=0.9)
            ax.set_title(f"$t$ = {tt[ii]:g}{tu}", loc="left")
            if j == 0:
                ax.set_ylabel(r"aligned error $\hat F - F_{\rm ref}$")
            if r == 1:
                ax.set_xlabel(X_LAB[b])
            _letter(ax, k); k += 1
        for ax in axes[:, j]:
            if b.startswith("alanine"):
                ax.set_xlim(-180, 180)
                ax.set_xticks([-180, -90, 0, 90, 180], ["−180", "", "0", "", "180"])
            else:
                ax.set_xlim(x.min(), x.max())
    hs = [Line2D([], [], color="#BBBBBB", lw=3.2, label="reference")] + _legend_handles(METHODS5)
    fig.legend(handles=hs, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.985), handlelength=2.0)
    fig.text(0.5, 0.95, "top: one representative seed per method (lower median of $\\bar I_F$) at an early time; middle, "
             "bottom: seed median and IQR (32 seeds) of the aligned error\nat that time and at the horizon.  $F$ in reduced "
             "units (B1, B2) and kJ/mol (B3–B5); B4, B5 errors on the 8 kT mask of the reference",
             ha="center", va="top", fontsize=6.0, color=INK2)
    _save(fig, out, "fig3a_reconstruction_1d")


def fig3b(d, out):
    """Alanine (phi, psi): reference, representative final surfaces and seed-median error maps."""
    P = d.prof
    b = "alanine_2d"
    tt = P[f"{b}/t"]
    iT = len(tt) - 1
    i10 = int(np.argmin(np.abs(tt - 10.0)))
    gr = np.degrees(-np.pi + (np.arange(97) + 0.5) * 2 * np.pi / 97)
    Fr = P[f"{b}/F_ref"]
    w = P[f"{b}/w_eq"]
    mask = w > 0
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 3.9), gridspec_kw=dict(hspace=0.45, wspace=0.12))
    lv = np.arange(0, 22, 2)
    ref = Fr - np.nanmin(Fr[mask])
    panels = [("reference (MBAR)", np.where(mask, ref, np.nan))]
    for m in ("abf", "fr", "linear"):
        F = np.asarray(P[f"{b}/{m}/rep_F"][iT], float)
        F = F - np.nanmin(Fr[mask])
        panels.append((f"{LABEL[m]}, 100 ps", np.where(mask, F, np.nan)))
    k = 0
    for j, (title, Z) in enumerate(panels):
        ax = axes[0, j]
        cs = ax.contourf(gr, gr, np.clip(Z, 0, 20).T, levels=lv, cmap="cividis")
        ax.contour(gr, gr, np.clip(Z, 0, 20).T, levels=lv, colors="white", linewidths=0.2)
        ax.set_title(title, loc="left", fontsize=6.5)
        _sq(ax, j == 0, False)
        _letter(ax, k); k += 1
    cb = fig.colorbar(cs, ax=axes[0, :], fraction=0.015, pad=0.01)
    cb.set_label("$F$, one seed (kJ/mol)", fontsize=6.5)
    cb.ax.tick_params(labelsize=5.5)
    vmax = 1.5
    err = [("abf", iT), ("fr", iT), ("linear", iT), ("abf", i10)]
    for j, (m, ii) in enumerate(err):
        ax = axes[1, j]
        Z = np.asarray(P[f"{b}/{m}/absD_med"][ii], float)
        pc = ax.pcolormesh(gr, gr, np.where(mask, Z, np.nan).T, cmap="Oranges", vmin=0, vmax=vmax, shading="nearest",
                           rasterized=True)
        ax.contour(gr, gr, np.where(mask, ref, 25).T, levels=[4, 8, 12], colors=INK2, linewidths=0.3)
        ax.set_title(f"{LABEL[m]}, {tt[ii]:g} ps", loc="left", fontsize=6.5)
        _sq(ax, j == 0, True)
        _letter(ax, k); k += 1
    cb = fig.colorbar(pc, ax=axes[1, :], fraction=0.015, pad=0.01, extend="max")
    cb.set_label(r"seed median $|\hat F-F_{\rm ref}|$ (kJ/mol)", fontsize=6.5)
    cb.ax.tick_params(labelsize=5.5)
    _save(fig, out, "fig3b_alanine_2d")


def _sq(ax, ylab, xlab):
    ax.set_aspect("equal")
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_yticks([-180, -90, 0, 90, 180])
    ax.tick_params(labelsize=5.5)
    ax.grid(False)
    if ylab:
        ax.set_ylabel(r"$\psi$ (deg)")
    else:
        ax.set_yticklabels([])
    if xlab:
        ax.set_xlabel(r"$\phi$ (deg)")
    else:
        ax.set_xticklabels([])


def fig3c(d, out):
    """Alanine: equilibrium-weighted vs uniformly weighted free-energy error."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw=dict(wspace=0.38, width_ratios=[1.25, 1, 1]))
    # (a) median G with the bootstrap CI: primary (equilibrium) vs uniform weight, from table1.json
    ax = axes[0]
    f1 = {(r["benchmark"], r["method"]): r for r in d.table1["family1"]}
    sec = {(r["block"], r["method"]): r for r in d.table1["secondary"]}
    ys, yl = [], []
    y = 0
    for b in ("alanine_phi", "alanine_psi", "alanine_2d"):
        for m in SEL:
            for wname, r, mk in (("eq", f1[(b, m)], "o"), ("u", sec[(f"{b}_uniform_weight", m)], "s")):
                yy = y + (0.18 if wname == "eq" else -0.18)
                ax.plot([100 * r["ci"][0], 100 * r["ci"][1]], [yy, yy], color=PALETTE[m], lw=1.0)
                ax.plot(100 * r["median_G"], yy, mk, ms=3.8, color=PALETTE[m] if wname == "eq" else "white",
                        mec=PALETTE[m], mew=1.0)
            ys.append(y)
            yl.append(f"{BENCH[b][0]} {LABEL[m]}")
            y -= 1
        y -= 0.5
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(ys)
    ax.set_yticklabels(yl, fontsize=5.6)
    ax.set_xlabel(r"median $G$ vs ABF (%), 95 % bootstrap CI")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=INK, ms=3.8, label="equilibrium weight"),
                       Line2D([], [], marker="s", ls="", color="white", mec=INK, ms=3.8, label="uniform weight")],
              loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=5.6, handletextpad=0.2,
              columnspacing=0.8)
    _letter(ax, 0, x=-0.55)
    # (b) phi: e_F and e_F_u seed-median curves, ABF and FR
    ax = axes[1]
    b = "alanine_phi"
    for m in ("abf", "fr"):
        for key, ls in (("e_F", "-"), ("e_F_u", (0, (3, 1.5)))):
            t, lo, md, hi = d.band(b, m, key)
            ax.fill_between(t[1:], lo[1:], hi[1:], color=PALETTE[m], alpha=0.12, lw=0)
            ax.plot(t[1:], md[1:], color=PALETTE[m], ls=ls, lw=1.2)
    ax.set_yscale("log")
    _logy(ax)
    ax.set_xlabel("time (ps)")
    ax.set_ylabel(r"$e_F$ (kJ/mol)")
    ax.set_title(r"B4 ($\xi=\phi$): two weightings", loc="left")
    ax.legend(handles=[Line2D([], [], color=PALETTE["abf"], label="ABF"), Line2D([], [], color=PALETTE["fr"], label="ABF-FR"),
                       Line2D([], [], color=INK2, label="equilibrium weight"),
                       Line2D([], [], color=INK2, ls=(0, (3, 1.5)), label="uniform weight")], fontsize=5.6, loc="upper right")
    _letter(ax, 1)
    # (c) phi: where the error sits at 100 ps (seed median |D|) and the equilibrium weight
    ax = axes[2]
    P = d.prof
    x = _prof_x(d, b)
    tt = P[f"{b}/t"]
    iT = len(tt) - 1
    for m in ("abf", "fr"):
        Dq = P[f"{b}/{m}/D_q"][:, iT]
        ax.fill_between(x, Dq[0], Dq[2], color=PALETTE[m], alpha=0.13, lw=0)
        ax.plot(x, Dq[1], color=PALETTE[m], lw=1.0, label=LABEL[m])
    ax.axhline(0, color=INK2, lw=0.5)
    w = P[f"{b}/w_eq"]
    ylim = ax.get_ylim()
    ax.fill_between(x, ylim[0], ylim[0] + (ylim[1] - ylim[0]) * 0.25 * w / w.max(), color="#CCCCCC", alpha=0.6, lw=0)
    ax.text(-20, ylim[0] + 0.08 * (ylim[1] - ylim[0]), "gray: equilibrium\nweight (shape)", fontsize=5.6, color=INK2,
            va="bottom")
    ax.set_ylim(ylim)
    ax.set_xlim(-180, 180)
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_xlabel(r"$\phi$ (deg)")
    ax.set_ylabel(r"$\hat F - F_{\rm ref}$ (kJ/mol)")
    ax.set_title("B4: aligned error at 100 ps", loc="left")
    _letter(ax, 2)
    _save(fig, out, "fig3c_alanine_weighting")


# -------------------------------------------------------------------------------------------- Figure 4 mechanism
def _strip(ax, d, b, keys, arms, ylog=True):
    """Per-seed strip: for each arm, every seed's value of keys[0] (hollow) and keys[1] (filled), median bar."""
    rng = np.random.default_rng(0)
    for i, m in enumerate(arms):
        for j, (key, filled) in enumerate(keys):
            v = d.seeds(b, m, key)
            v = v[np.isfinite(v)]
            xx = i + (j - 0.5) * 0.36 + rng.uniform(-0.08, 0.08, v.size)
            ax.plot(xx, v, "o", ms=2.3, color=PALETTE[m] if filled else "white", mec=PALETTE[m], mew=0.6, alpha=0.9)
            if v.size:
                md = np.median(v)
                ax.plot([i + (j - 0.5) * 0.36 - 0.15, i + (j - 0.5) * 0.36 + 0.15], [md, md], color=INK, lw=1.2)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([SHORT[m] for m in arms], fontsize=6)
    ax.grid(axis="x", visible=False)
    if ylog:
        ax.set_yscale("log")


def fig4(d, out):
    M = d.mech
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.6), gridspec_kw=dict(hspace=0.62, wspace=0.5))
    fig.subplots_adjust(top=0.85)
    k = 0
    # (a) B1: right-well population relative to its uniform-marginal target
    ax = axes[0, 0]
    tgt = M["gateway"]["far_target"]
    for m in d.arms("gateway"):
        _plot_band(ax, d, "gateway", m, "far", tmin=0.3, scale=1 / tgt)
    ax.axhline(1, color=INK2, lw=0.6, ls=":")
    ax.axhline(0.5, color=INK2, lw=0.5, ls=(0, (1, 2)))
    ax.text(0.31, 0.55, "establishment\n(half target)", fontsize=5.5, color=INK2, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(0.3, 40)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel(TIME_LABEL["gateway"])
    ax.set_ylabel("right-well fraction / target")
    ax.set_title("B1: far-well population", loc="left")
    _logy(ax, "x")
    _letter(ax, k); k += 1
    # (b) B1: per-seed first arrival and establishment
    ax = axes[0, 1]
    _strip(ax, d, "gateway", (("first_arrival_t", False), ("t_establish", True)), METHODS5)
    ax.set_ylabel("time $t$ (reduced)")
    ax.set_title("B1: discovery times", loc="left")
    _logy(ax)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="white", mec=INK2, ms=3, label="first arrival"),
                       Line2D([], [], marker="o", ls="", color=INK2, ms=3, label="establishment")],
              loc="upper right", fontsize=5.5, handletextpad=0.1, borderaxespad=0.1)
    _letter(ax, k); k += 1
    # (c) B2: upper-channel share of the gate walkers
    ax = axes[0, 2]
    for m in d.arms("b2"):
        _plot_band(ax, d, "b2", m, "upper_share", tmin=2.0)
    ref = M["b2"]["channel_given_gate_flat"]["share"]
    ax.axhline(ref, color=INK2, lw=0.7, ls=":")
    ax.text(198, ref - 0.03, "equilibrium given $x$,\nflat $x$ marginal", ha="right", va="top", fontsize=5.5,
            color=INK2)
    ax.set_xlim(0, 200)
    ax.set_ylim(0.2, 0.85)
    ax.set_xlabel(TIME_LABEL["b2"])
    ax.set_ylabel("upper-channel share in the gate")
    ax.set_title("B2: channel share", loc="left")
    _letter(ax, k); k += 1
    # (d) B2: true transitions through each channel (clones never count)
    ax = axes[0, 3]
    for m in d.arms("b2"):
        _plot_band(ax, d, "b2", m, "trans_lower", tmin=1.0)
        _plot_band(ax, d, "b2", m, "trans_upper", tmin=1.0)
    ax.set_yscale("log")
    ax.set_xlim(0, 200)
    t, _, md, _ = d.band("b2", "abf", "trans_lower")
    ax.text(120, md[np.argmin(np.abs(t - 120))] * 1.35, "lower channel", fontsize=6, color=INK2)
    t, _, md, _ = d.band("b2", "abf", "trans_upper")
    ax.text(120, md[np.argmin(np.abs(t - 120))] * 0.38, "upper channel", fontsize=6, color=INK2)
    ax.set_xlabel(TIME_LABEL["b2"])
    ax.set_ylabel("cumulative transitions")
    ax.set_title("B2: transitions by channel", loc="left")
    _logy(ax)
    _letter(ax, k); k += 1
    # (e) B3: window occupancy relative to target
    ax = axes[1, 0]
    tgt = M["lta"]["far_target"]
    _window(ax, d, "lta")
    for m in d.arms("lta"):
        _plot_band(ax, d, "lta", m, "far", tmin=0.5, scale=1 / tgt)
    ax.axhline(1, color=INK2, lw=0.6, ls=":")
    ax.axhline(0.5, color=INK2, lw=0.5, ls=(0, (1, 2)))
    ax.set_xscale("log")
    ax.set_xlim(0.5, 60)
    ax.set_xlabel(TIME_LABEL["lta"])
    ax.set_ylabel("window fraction / target")
    ax.set_title("B3: window population", loc="left")
    _logy(ax, "x")
    ax.text(0.55, 1.03, "selection\nstarts $t$ = 4", fontsize=5.5, color=INK2, va="bottom")
    _letter(ax, k); k += 1
    # (f) B3: barrier estimate
    ax = axes[1, 1]
    _window(ax, d, "lta")
    for m in d.arms("lta"):
        _plot_band(ax, d, "lta", m, "barrier", tmin=4.0)
    br = M["lta"]["barrier_ref"]
    ax.axhline(br, color=INK2, lw=0.7, ls=":")
    ax.text(59, br - 0.12, f"reference {br:.2f}", ha="right", va="top", fontsize=5.5, color=INK2)
    ax.set_xlim(4, 60)
    ax.set_ylim(16.0, 19.0)
    ax.set_xlabel(TIME_LABEL["lta"])
    ax.set_ylabel(r"$\max\hat F-\min\hat F$ (kJ/mol)")
    ax.set_title("B3: barrier estimate", loc="left")
    _letter(ax, k); k += 1
    # (g) B5: hidden phi > 0 population in the psi runs
    ax = axes[1, 2]
    A = M["alanine"]
    for m in d.arms("alanine_psi"):
        _plot_band(ax, d, "alanine_psi", m, "phi_pos", tmin=1.0)
    ax.axhline(A["phi_pos_flat_psi"], color=INK2, lw=0.7, ls=":")
    ax.text(99, A["phi_pos_flat_psi"] * 1.08, r"equilibrium given $\psi$, flat $\psi$", ha="right", fontsize=5.5,
            color=INK2)
    ax.axhline(A["phi_pos_boltzmann"], color=INK2, lw=0.5, ls=(0, (1, 2)))
    ax.text(99, A["phi_pos_boltzmann"] * 1.1, "Boltzmann", ha="right", fontsize=5.5, color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 0.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel("time (ps)")
    ax.set_ylabel(r"fraction with $\phi>0$")
    ax.set_title(r"B5: hidden $\phi$ ($\xi=\psi$)", loc="left")
    _logy(ax)
    _letter(ax, k); k += 1
    # (h) CV dependence: phi > 0 population for the three CVs, ABF and ABF-FR
    ax = axes[1, 3]
    for b, lab, yl in (("alanine_phi", r"B4 $\xi=\phi$", None), ("alanine_2d", r"B6 $\xi=(\phi,\psi)$", None),
                       ("alanine_psi", r"B5 $\xi=\psi$", None)):
        for m in ("abf", "fr"):
            _plot_band(ax, d, b, m, "phi_pos", tmin=1.0, alpha=0.10,
                       ls={"alanine_phi": "-", "alanine_2d": (0, (4, 1.5)), "alanine_psi": (0, (1, 1.2))}[b])
    ax.axhline(A["phi_pos_flat_phi"], color=INK2, lw=0.6, ls=":")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("time (ps)")
    ax.set_ylabel(r"fraction with $\phi>0$")
    ax.set_title(r"B4–B6: $\phi>0$ by CV", loc="left")
    ax.legend(handles=[Line2D([], [], color=INK2, ls="-", label=r"B4 $\xi=\phi$"),
                       Line2D([], [], color=INK2, ls=(0, (4, 1.5)), label=r"B6 $\xi=(\phi,\psi)$"),
                       Line2D([], [], color=INK2, ls=(0, (1, 1.2)), label=r"B5 $\xi=\psi$")], fontsize=5.5,
              loc="upper right", handlelength=2.2, borderaxespad=0.1)
    ax.text(97, 0.2, "ABF and ABF-FR only", fontsize=5.5, color=INK2, ha="right", va="bottom")
    _letter(ax, k); k += 1
    fig.legend(handles=_legend_handles(_order()), loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0),
               handlelength=2.2, columnspacing=1.2)
    fig.text(0.5, 0.925, "seed medians and interquartile bands over 32 paired seeds; dotted: reference or target values; "
             "(b) one dot per seed, bar = median", ha="center", fontsize=6.2, color=INK2)
    _save(fig, out, "fig4_mechanism")


# ---------------------------------------------------------------------------------------- Figure 6 sensitivity
def fig6(d, out):
    blocks = BLOCKS
    fig, axes = plt.subplots(4, 6, figsize=(7.8, 7.2), gridspec_kw=dict(hspace=0.5, wspace=0.52))
    fig.subplots_adjust(top=0.85)
    k = 0
    for j, b in enumerate(blocks):
        C = d.calib[CAL_NAME[b]]
        rungs = C["rungs"]
        sigmas = sorted({r["sigma"] for r in rungs})
        frozen = C["frozen"]
        # row 0: Diffusion, I_F ratio vs kappa / kappa_0, one line per bandwidth (orange, light -> dark with sigma)
        ax = axes[0, j]
        shades = plt.get_cmap("Oranges")(np.linspace(0.35, 0.95, len(sigmas)))
        for s, colr in zip(sigmas, shades):
            rr = sorted([r for r in rungs if r["method"] == "laplacian" and r["sigma"] == s], key=lambda r: r["mult"])
            if not rr:
                continue
            x = [r["mult"] for r in rr]
            ax.plot(x, [r["ratio_median"] for r in rr], "-", color=colr, lw=1.0, label=f"σ = {s:g}")
            for r in rr:
                _rung_marker(ax, r, r["ratio_median"], colr)
        ax.axhline(1, color=INK2, lw=0.6, ls=":")
        ax.set_xscale("log", base=2)
        _cal_axes(ax, j, r"median $\bar I_F$ ratio to ABF" + "\n(Diffusion)")
        ax.set_title(f"{BENCH[b][0]}  {CAL_TITLE[b]}", loc="left", fontweight="bold", pad=21)
        ax.legend(fontsize=5, loc="lower left", bbox_to_anchor=(-0.04, 1.0), ncol=2, handlelength=1.0,
                  columnspacing=0.6, handletextpad=0.3, labelspacing=0.15, borderaxespad=0.1)
        _letter(ax, k, y=1.22); k += 1
        # row 1: the three KDE methods at their frozen bandwidth
        ax = axes[1, j]
        for m in ("laplacian", "linear", "fr"):
            s = frozen[m]["sigma"]
            rr = sorted([r for r in rungs if r["method"] == m and r["sigma"] == s], key=lambda r: r["mult"])
            ax.plot([r["mult"] for r in rr], [r["ratio_median"] for r in rr], "-", color=PALETTE[m], lw=1.0)
            for r in rr:
                _rung_marker(ax, r, r["ratio_median"], PALETTE[m])
        ax.axhline(1, color=INK2, lw=0.6, ls=":")
        ax.set_xscale("log", base=2)
        _cal_axes(ax, j, r"median $\bar I_F$ ratio" + "\n(frozen σ of each method)")
        _letter(ax, k); k += 1
        # row 2: realised turnover R vs kappa at the frozen bandwidth, with the activity floor
        ax = axes[2, j]
        for m in ("laplacian", "linear", "fr"):
            s = frozen[m]["sigma"]
            rr = sorted([r for r in rungs if r["method"] == m and r["sigma"] == s], key=lambda r: r["mult"])
            ax.plot([r["mult"] for r in rr], [max(r["R_median"], 1e-4) for r in rr], "-", color=PALETTE[m], lw=1.0)
            for r in rr:
                _rung_marker(ax, r, max(r["R_median"], 1e-4), PALETTE[m])
        ax.axhline(C["activity_floor_R"], color=INK2, lw=0.6, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        _cal_axes(ax, j, "realised turnover $R$\n(replacements / $N$)")
        _logy(ax)
        ax.set_xlabel(r"$\kappa/\kappa_0$")
        _letter(ax, k); k += 1
        # row 3: genealogical ESS vs turnover, every rung of every method
        ax = axes[3, j]
        for m in ("laplacian", "linear", "fr"):
            rr = [r for r in rungs if r["method"] == m]
            for r in rr:
                _rung_marker(ax, r, r["ess_min_median"], PALETTE[m], x=max(r["R_median"], 1e-4))
        ax.axhline(0.15, color=INK2, lw=0.6, ls=":")
        ax.axvline(C["activity_floor_R"], color=INK2, lw=0.5, ls=(0, (1, 2)))
        ax.set_xscale("log")
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("turnover $R$")
        _logy(ax, "x")
        if j == 0:
            ax.set_ylabel("min windowed ESS / $N$")
        _letter(ax, k); k += 1
    hs = _legend_handles(("laplacian", "linear", "fr")) + [
        Line2D([], [], marker="o", ls="", color=INK2, ms=3.5, label="safe and active"),
        Line2D([], [], marker="o", ls="", color="white", mec=INK2, ms=3.5, label="unsafe (ESS < 0.15 or family > 0.10)"),
        Line2D([], [], marker="x", ls="", color=INK2, ms=3.5, label="inactive (R below floor)"),
        Line2D([], [], marker="*", ls="", color=INK2, ms=7, label="frozen rung")]
    fig.legend(handles=hs, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 0.995), fontsize=6, handlelength=1.8,
               columnspacing=0.9)
    fig.text(0.5, 0.965, "calibration pilots (8 seeds per rung, medians over seeds); $\\kappa_0$ = the accepted FR rate "
             "of the anchor.\nRow 1: ABF-Diffusion at each bandwidth $\\sigma$ (light to dark = small to large); rows 2, 3: "
             "each method at its frozen $\\sigma$; row 4: every rung.\nDotted lines: ratio 1 (ABF), the activity floor "
             "of $R$, the ESS safety floor 0.15.", ha="center", va="top", fontsize=6.2, color=INK2, linespacing=1.3)
    _save(fig, out, "fig6_sensitivity")


def _rung_marker(ax, r, y, colr, x=None):
    x = r["mult"] if x is None else x
    if r.get("frozen"):
        ax.plot(x, y, "*", ms=7.5, color=colr, mec=INK, mew=0.5, zorder=4)
    elif not r["active"]:
        ax.plot(x, y, "x", ms=3.2, color=colr, mew=0.9, zorder=3)
    elif not r["safe"]:
        ax.plot(x, y, "o", ms=3.2, color="white", mec=colr, mew=0.9, zorder=3)
    else:
        ax.plot(x, y, "o", ms=3.0, color=colr, mew=0, zorder=3)


def _cal_axes(ax, j, ylabel):
    from matplotlib.ticker import MaxNLocator
    if j == 0:
        ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", labelsize=5.5)
    if ax.get_yscale() == "linear":
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))


# --------------------------------------------------------------------- Figure 5 (Experiment II, wall clock)
WC_ROWS = ("gateway", "lta", "alanine_phi")
WC_NAME = {"gateway": ("B1", "entropic gateway"), "lta": ("B3", "ethane / LTA 150 K"),
           "alanine_phi": ("B4", r"alanine dipeptide, $\xi=\phi$")}
WC_UNIT = {"gateway": "", "lta": " (kJ/mol)", "alanine_phi": " (kJ/mol)"}
WC_XLIM = {"gateway": (0.02, 70.0), "lta": (0.1, 70.0), "alanine_phi": (0.0, 500.0)}


def _wv(x):
    return math.nan if x is None else _f(x)


def _wc_load(d):
    p = os.path.join(d.sdir, "wallclock.json")
    if not os.path.exists(p):
        print(f"fig5 / table4: {os.path.relpath(p, ROOT)} missing (run analyze.py --wallclock)")
        return None
    return json.load(open(p))


def _wc_hw(S, short=False):
    """Hardware of a system's runs, from the records (user rule: every wall-clock result names its hardware)."""
    if S["layer"] == "alanine":
        h = S["hardware"]["text"].replace(" (16-core PBS job)", "")
        return h.replace("NVIDIA ", "").replace(" host cores of ", " host cores, ") if short else h
    th = {v: sorted({t for a in S["views"][v].values() for t in a.get("threads", [])}) for v in ("fixed", "chosen")}
    cpu = S["hardware"]["text"]
    f = "/".join(str(t) for t in th["fixed"]) or "?"
    c = "/".join(str(t) for t in th["chosen"]) or "?"
    return f"{cpu}, {f} cores per run (fixed), {c} (best allocation)"


def _wc_status(S):
    parts = []
    for v, lab in (("fixed", "fixed"), ("chosen", "best")):
        k = [len(a["seeds"]) for a in S["views"][v].values()]
        n = int(next(iter(S["views"][v].values()))["n_expected"])
        if min(k) < n:
            parts.append(f"{lab} {min(k)}" + (f"–{max(k)}" if max(k) != min(k) else "") + f"/{n}")
    return ("provisional: " + ", ".join(parts) + " seeds") if parts else ""


def _wc_curves(ax, S, view, arms):
    g = np.array([_wv(v) for v in S["grid"]])
    drawn = 0
    for m in arms:
        a = S["views"][view].get(m) or {}
        c = a.get("curve")
        if not c:
            continue
        lo, md, hi = (np.array([_wv(v) for v in c[k]]) for k in ("q25", "q50", "q75"))
        ok = np.isfinite(md) & (g > 0 if S["grid_scale"] == "log" else np.isfinite(g))
        lab = (f"{SHORT[m]}, N {a['N'][0]}" if view == "chosen" else LABEL[m])
        if len(a["seeds"]) < a["n_expected"]:
            lab += f" ({len(a['seeds'])})"
        ax.fill_between(g[ok], lo[ok], hi[ok], color=PALETTE[m], alpha=0.12, lw=0)
        ax.plot(g[ok], md[ok], label=lab, **_style(m))
        drawn += 1
    return drawn


def _wc_thr(ax, S, show_text=True):
    right = S["grid_scale"] != "log"          # alanine: the curves fill the lower left, labels go right
    for n in S["names"]:
        eps = S["thresholds"][n]
        ax.axhline(eps, color=INK2, lw=0.6 if n == "mid" else 0.45, ls=(0, (1, 1.5)), zorder=1)
        if show_text:
            ax.text(0.985 if right else 0.015, eps * 1.06, f"{n} {eps:g}", transform=ax.get_yaxis_transform(),
                    ha="right" if right else "left", va="bottom", fontsize=5.3, color=INK2, zorder=6,
                    bbox=dict(fc="white", ec="none", pad=0.3) if right else None)   # alanine: masks the W* line


def _wc_tta(ax, S, arms):
    """Time to accuracy: W_mid median and IQR per method, fixed (open) and best allocation (filled); loose / strict
    medians as light ticks; a censored (+inf) median or quartile is drawn at the top band with reached/n."""
    fin = []
    for v in ("fixed", "chosen"):
        for m in arms:
            st = (S["views"][v].get(m) or {}).get("stats")
            if not st or not st["W_mid"]["n"]:
                continue
            for k in ("W_loose", "W_mid", "W_strict"):
                for f in ("median", "q25", "q75"):
                    x = _wv(st[k][f])
                    if math.isfinite(x) and (k == "W_mid" or f == "median"):
                        fin.append(x)
    if not fin:
        ax.text(0.5, 0.5, "pending", transform=ax.transAxes, ha="center", va="center", color=INK2)
        return
    lo, top = min(fin) / 1.8, max(fin) * 2.6
    ax.set_yscale("log")
    ax.set_ylim(lo, top * 1.35)
    ax.axhspan(top / 1.25, top * 1.35, color="#F2F2F2", lw=0, zorder=0)
    ax.text(0.01, top * 1.12, "+∞", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=5,
            color=INK2)
    for i, m in enumerate(arms):
        c = PALETTE[m]
        for v, dx, filled in (("fixed", -0.19, False), ("chosen", 0.19, True)):
            st = (S["views"][v].get(m) or {}).get("stats")
            if not st or not st["W_mid"]["n"]:
                continue
            x = i + dx
            md, q1, q3 = (_wv(st["W_mid"][f]) for f in ("median", "q25", "q75"))
            n, r = st["W_mid"]["n"], st["W_mid"]["reached"]
            y1 = q1 if math.isfinite(q1) else top
            y3 = q3 if math.isfinite(q3) else top
            ax.plot([x, x], [y1, y3], color=c, lw=1.0, solid_capstyle="butt", zorder=3)
            if not math.isfinite(q3):
                ax.annotate("", xy=(x, top * 1.25), xytext=(x, top / 1.1),
                            arrowprops=dict(arrowstyle="-|>", color=c, lw=0.8, mutation_scale=5), zorder=3)
            y = md if math.isfinite(md) else top
            ax.plot(x, y, "o" if math.isfinite(md) else "^", ms=3.6, mfc=c if filled else "white", mec=c, mew=0.9,
                    zorder=4)
            if r < n:                                   # seeds reaching mid, written along the bottom edge
                ax.text(x, 0.02, f"{r}/{n}", transform=ax.get_xaxis_transform(), rotation=90, ha="center",
                        va="bottom", fontsize=4.5, color=c, zorder=5)
            for k in ("W_loose", "W_strict"):
                w = _wv(st[k]["median"])
                ax.plot(x, w if math.isfinite(w) else top, "_" if math.isfinite(w) else "^", ms=5 if math.isfinite(w) else 2.6,
                        mew=1.0, color=c, mfc=c if filled else "white", alpha=0.5, zorder=3)
    ax.set_xticks(range(len(arms)), [SHORT[m] for m in arms])
    ax.tick_params(axis="x", labelsize=5.6 if len(arms) < 6 else 5.0, pad=1.5)
    ax.set_xlim(-0.95, len(arms) - 0.45)
    ax.grid(axis="x", visible=False)
    _logy(ax)


def _wc_overhead(ax, S, arms):
    B = S["bench"].get("arms") or {}
    if not B:
        ax.text(0.5, 0.5, "pending", transform=ax.transAxes, ha="center", va="center", color=INK2)
        return
    ax.axhline(1.0, color=PALETTE["abf"], lw=1.2)
    for m in arms:
        if m == "abf" or m not in B:
            continue
        Ns = sorted(int(n) for n in B[m])
        r = [_wv(B[m][str(n)]["ratio_matched"]) for n in Ns]
        ax.plot(Ns, r, marker="o", ms=2.0, **_style(m))
        Nc = (S["allocation"].get(m) or {}).get("N")
        if Nc is not None and str(Nc) in B[m]:
            ax.plot([Nc], [_wv(B[m][str(Nc)]["ratio_matched"])], "o", ms=4.6, mfc=PALETTE[m], mec="white", mew=0.6,
                    zorder=5)
    ax.axvline(S["N_fixed"], color=INK2, lw=0.6, ls=(0, (1, 1.5)))
    ax.set_xscale("log", base=2)
    Ns = sorted({int(n) for m in B for n in B[m]})
    tk = [n for n in Ns if n in (16, 64, 256, 1024)] or Ns
    ax.set_xticks(tk)
    ax.set_xticklabels([str(n) for n in tk])
    ax.text(S["N_fixed"], 0.98, "N$_{fixed}$ ", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=5,
            color=INK2)
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("walkers N")
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo, 0.97), max(hi, 1.06))


def _fig5_row(fig, A, S, s, letter0):
    """One system row of Figure 5: (fixed replica, best allocation, time to accuracy, bench overhead)."""
    arms = [m for m in _order() if m in S["methods"]]
    ymax = 0.0
    ymin = min(S["thresholds"].values()) / 2.2
    for j, view in enumerate(("fixed", "chosen")):
        ax = A[j]
        n = _wc_curves(ax, S, view, arms)
        if S["grid_scale"] == "log":
            ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*WC_XLIM[s])
        if not n:
            ax.text(0.5, 0.5, "pending", transform=ax.transAxes, ha="center", va="center", color=INK2)
        for ln in ax.get_lines():
            yd = np.asarray(ln.get_ydata(), float)
            if yd.size:
                ymax = max(ymax, float(np.nanmax(yd)))
        ax.set_xlabel("wall-clock time (s)")
    for j in (0, 1):
        A[j].set_ylim(ymin, max(ymax, 1e-12) * 1.6)
        _wc_thr(A[j], S, show_text=(j == 0))
        _logy(A[j])
        if S["grid_scale"] == "log":
            _logy(A[j], "x")
    A[0].set_ylabel(f"$e_F${WC_UNIT[s]}")
    Ws = _wv(S["W_star"]["W_star_s"])
    if math.isfinite(Ws):
        A[0].axvline(Ws, color=INK, lw=0.7, ls=(0, (4, 2)))
        A[0].text(Ws, 0.97, f"W* {Ws:g} s ", transform=A[0].get_xaxis_transform(), ha="right", va="top",
                  fontsize=5.5, color=INK)
    else:
        A[0].text(0.98, 0.97, "W* pending", transform=A[0].transAxes, ha="right", va="top", fontsize=5.5,
                  color=INK2)
    A[1].axvline(S["W_cap_s"], color=INK, lw=0.7, ls=(0, (4, 2)))
    A[1].text(S["W_cap_s"], 0.97, f"cap {S['W_cap_s']:g} s ", transform=A[1].get_xaxis_transform(), ha="right",
              va="top", fontsize=5.5, color=INK)
    A[1].legend(loc="upper right", bbox_to_anchor=(0.93, 0.9), fontsize=4.9, handlelength=1.6,
                borderaxespad=0.2, labelspacing=0.25)
    L = lambda j: f"({chr(97 + letter0 + j)})  "  # noqa: E731
    A[0].set_title(L(0) + f"fixed replica, N {S['N_fixed']}", fontsize=7, loc="left")
    A[1].set_title(L(1) + "best allocation (chosen N)", fontsize=7, loc="left")
    _wc_tta(A[2], S, arms)
    A[2].set_ylabel(r"$W_\epsilon$ (s)")
    A[2].set_title(L(2) + r"time to accuracy, $W_{\rm mid}$", fontsize=7, loc="left")
    _wc_overhead(A[3], S, arms)
    A[3].set_ylabel("wall per walker-step / ABF", fontsize=6.3, labelpad=1.5)
    A[3].set_title(L(3) + "overhead (bench)", fontsize=7, loc="left")
    code, name = WC_NAME[s]
    st = _wc_status(S)
    bb = A[0].get_position()
    fig.text(bb.x0 - 0.34 / fig.get_figwidth(), bb.y1 + 0.22 / fig.get_figheight(),
             f"{code}  {name}   ·   {_wc_hw(S)}" + (f"   ·   {st}" if st else ""),
             fontsize=6.6, fontweight="bold", ha="left", va="bottom", color=INK)


def _fig5_marker_handles():
    return [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=3.6, label="fixed replica"),
            Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=3.6, label="best allocation"),
            Line2D([], [], marker="_", ls="", color=INK, alpha=0.5, ms=5, mew=1.0, label="loose / strict median"),
            Line2D([], [], marker="^", ls="", mfc="white", mec=INK, ms=3.4, label="median censored")]


def fig5(d, out):
    """Figure 5. Experiment II: free-energy error against measured wall-clock time, time to accuracy and computational
    overhead, per system row (gateway, LTA 150 K, alanine phi); fixed-replica and best-allocation views separately."""
    W = _wc_load(d)
    if W is None:
        return
    fig, axes = plt.subplots(3, 4, figsize=(7.6, 6.9),
                             gridspec_kw=dict(hspace=0.78, wspace=0.5, width_ratios=[1, 1, 0.95, 0.8]))
    for i, s in enumerate(WC_ROWS):
        _fig5_row(fig, axes[i], W["systems"][s], s, 4 * i)
    meth = _legend_handles([m for m in _order() if any(m in W["systems"][s]["methods"] for s in WC_ROWS)])
    mk = _fig5_marker_handles()
    mk += [Line2D([], [], ls="", label=" ")] * (len(meth) - len(mk))
    handles = [h for pair in zip(meth, mk) for h in pair]        # column-major fill: methods row 1, markers row 2
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.995), fontsize=6.3,
               handlelength=1.8, columnspacing=1.2)
    _save(fig, out, "fig5_wallclock")


def figS1(d, out):
    """Supplementary Figure S1: the alanine rows of Figure 2 (B4-B6) and the alanine row of Figure 5 (B4), with the
    strong-ABF configuration ABF-w10 (10 ps ramp) drawn next to the five methods."""
    global SHOW_W10
    W = _wc_load(d)
    SHOW_W10 = True
    try:
        fig = plt.figure(figsize=(7.6, 11.0))
        outer = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.05], hspace=0.22, top=0.875, bottom=0.05)
        top = outer[0].subgridspec(3, 3, hspace=0.45, wspace=0.34)
        k = 0
        axs_all = []
        for i, b in enumerate(("alanine_phi", "alanine_psi", "alanine_2d")):
            axs = [fig.add_subplot(top[i, j]) for j in range(3)]
            axs_all.append(axs)
            k = _fig2_row(d, b, axs, k, title_row=(i == 0))
        for j in range(3):
            fig.align_ylabels([r[j] for r in axs_all])
        if W is not None:
            bot = outer[1].subgridspec(1, 4, wspace=0.5, width_ratios=[1, 1, 0.95, 0.8])
            _fig5_row(fig, [fig.add_subplot(bot[0, j]) for j in range(4)], W["systems"]["alanine_phi"], "alanine_phi", k)
        fig.legend(handles=_legend_handles(ORDER) + _fig5_marker_handles(), loc="upper center", ncol=5,
                   bbox_to_anchor=(0.5, 0.962), fontsize=6.3, handlelength=2.2, columnspacing=1.2)
        fig.text(0.5, 0.993, "Supplementary Figure S1 — strong-ABF configuration ABF-w10 (10 ps ABF ramp; grey dashed)",
                 ha="center", va="top", fontsize=8, fontweight="bold")
        fig.text(0.5, 0.975, "secondary, descriptive: an ABF hyperparameter, not a method; every selection method uses the "
                 "5 ps ramp, so a comparison with ABF-w10 changes two things at once", ha="center", va="top",
                 fontsize=6.4, color=INK2)
        fig.text(0.5, 0.929, "(a–i) Figure 2's alanine rows: seed medians and IQR over 32 paired seeds; (j–m) Figure 5's "
                 "alanine row (16 confirmation seeds)", ha="center", va="top", fontsize=6.2, color=INK2)
        _save(fig, os.path.join(out, "supplementary"), "figS1_alanine_abf_w10")
    finally:
        SHOW_W10 = False

# --------------------------------------------------------------------------------------------------------- tables
def _write_table(out, name, title, header, rows, notes, tex_cols=None, tex_size="\\footnotesize", group_rules=True):
    """Markdown and LaTeX (booktabs) versions of one table.  Cells may contain $...$ math; the Markdown keeps it."""
    _write_tables(out, name, [(title, header, rows, notes, tex_cols)], tex_size, group_rules)


def _write_tables(out, name, parts, tex_size="\\footnotesize", group_rules=True):
    """One .md and one .tex file holding one or more tables (parts: (title, header, rows, notes, tex_cols))."""
    os.makedirs(out, exist_ok=True)
    md, tex = [], ["% generated by scripts/paper_campaign/plot.py; do not edit"]
    for k, (title, header, rows, notes, tex_cols) in enumerate(parts):
        md += ([""] if k else []) + _table_md(title, header, rows, notes)
        tex += _table_tex(name if len(parts) == 1 else f"{name}{chr(97 + k)}", title, header, rows, notes,
                          tex_cols, tex_size, group_rules)
    with open(os.path.join(out, f"{name}.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out, f"{name}.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    print(f"wrote {os.path.relpath(os.path.join(out, name), ROOT)}.{{md,tex}}")


def _table_md(title, header, rows, notes):
    md = [f"# {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    return md + [""] + [f"* {n}" for n in notes]


def _table_tex(name, title, header, rows, notes, tex_cols, tex_size, group_rules):
    cols = tex_cols or ("l" * len(header))
    tex = ["\\begin{table*}[t]", "\\centering",
           tex_size, f"\\caption{{{_tex(re.sub(r'^Table [0-9a-zS]+[.] *', '', title))}}}", f"\\label{{tab:{name}}}",
           "\\resizebox{\\textwidth}{!}{%",
           f"\\begin{{tabular}}{{{cols}}}", "\\toprule", " & ".join(_tex(h) for h in header) + " \\\\", "\\midrule"]
    prev = None
    for r in rows:
        if group_rules and prev is not None and r[0] and r[0] != prev:
            tex.append("\\midrule")
        tex.append(" & ".join(_tex(c) for c in r) + " \\\\")
        if r[0]:
            prev = r[0]
    tex += ["\\bottomrule", "\\end{tabular}}", "\\par\\smallskip\\raggedright\\scriptsize"]
    tex += [_tex(n) + "\\\\" for n in notes]
    tex += ["\\end{table*}"]
    return tex


def _tex(s):
    """Escape text for LaTeX outside $...$ (math kept verbatim); unicode symbols mapped."""
    parts = str(s).split("$")
    rep = {"%": "\\%", "&": "\\&", "_": "\\_", "#": "\\#", "±": "$\\pm$", "κ": "$\\kappa$", "σ": "$\\sigma$",
           "γ": "$\\gamma$", "ξ": "$\\xi$", "φ": "$\\phi$", "ψ": "$\\psi$", "β": "$\\beta$", "ω": "$\\omega$",
           "×": "$\\times$", "–": "--", "−": "$-$", "≤": "$\\le$", "≥": "$\\ge$", "Å": "\\AA{}", "Ī": "$\\bar I$",
           "₀": "$_0$", "λ": "$\\lambda$", "τ": "$\\tau$", "→": "$\\to$", "∞": "$\\infty$", "‖": "$\\|$",
           "ε": "$\\epsilon$", "Δ": "$\\Delta$", "·": "$\\cdot$", "′": "$'$", "≈": "$\\approx$", "~": "$\\sim$",
           "°": "$^\\circ$", "µ": "$\\mu$", "§": "\\S{}", "⁻": "$^{-}$", "¹": "$^{1}$", "²": "$^{2}$", "∈": "$\\in$",
           "∪": "$\\cup$", "π": "$\\pi$", "₁": "$_1$", "{": "\\{", "}": "\\}", "‡": "$^{\\ddagger}$",
           "÷": "$\\div$", "∫": "$\\int$", "†": "$^{\\dagger}$",
           "^": "\\^{}", "<": "$<$", ">": "$>$"}
    out = []
    for i, p in enumerate(parts):
        if i % 2 == 1:
            out.append("$" + p + "$")
        else:
            out.append("".join(rep.get(ch, ch) for ch in p))
    return "".join(out)


def _g(x, n=3):
    x = float(x)
    if not math.isfinite(x):
        return "∞" if x > 0 else "nan"
    return f"{x:.{n}g}"


def table1(d, out):
    """Physical and numerical settings, read from configs/paper_campaign/benchmarks.json."""
    B = d.bench
    g, b2, lt, al = B["gateway"], B["b2"], B["lta"], B["alanine"]
    ge, be, le, a1, a2 = g["engine_cfg"], b2["engine_cfg"], lt["engine_cfg"], al["base_1d"], al["base_2d"]
    h_lt = le["h"]
    header = ["", "system and ξ", "model", "dynamics, step", "N", "horizon", "saves", "ABF estimator",
              "selection opportunities", "reference", "primary metric"]
    rows = [
        ["B1", f"entropic gateway, ξ = x ∈ [−1.8, 1.8] (reflecting)",
         f"V = H(x²−1)² + ω(x)² y²/2, ω = {ge['omega_out']:g} → {ge['omega_in']:g} in the gate (width s = {ge['s']:g}); "
         f"β = {ge['beta']:g}, H = {ge['H']:g}", f"overdamped Euler–Maruyama, h = {ge['h']:g}", f"{g['N']}",
         f"T = {g['T']:g} ({int(round(g['T'] / ge['h'])):,} steps)",
         f"budget grid (200 uniform + 24 log) ∪ t ∈ {{{', '.join(f'{v:g}' for v in g['save']['physical_checkpoints_t'])}}}",
         f"histogram, {ge['nb']} bins, min count {ge['min_count']:g}",
         f"every {ge['fr_interval_t']:g} t.u. from t = 0, rate $\\gamma(1-e^{{-t/{ge['ramp_t']:g}}})$",
         "analytic", f"$e_F$ RMS on [−1.5, 1.5]; $\\bar I_F$ over [{g['primary_window'][0]:g}, {g['primary_window'][1]:g}]"],
        ["B2", "three-well bi-channel, ξ = x ∈ [−3, 3] (box [−3, 3] × [−2.5, 3.5], reflecting)",
         f"MSVE three-hole potential, β = {be['beta']:g}", f"overdamped Euler–Maruyama, h = {be['h']:g}",
         f"{b2['N']}", f"T = {b2['T']:g} ({int(round(b2['T'] / be['h'])):,} steps)",
         f"every {be['save_dt']:g} t.u.", f"histogram, {be['nb']} bins, min count {be['min_count']:g}, no ramp",
         f"every {be['fr_interval_t']:g} t.u. from t = 0, ramp τ = {be['ramp_t']:g}",
         "y quadrature", f"centred $e_F$ RMS on [−2.5, 2.5]; $\\bar I_F$ over [{b2['primary_window'][0]:g}, {b2['primary_window'][1]:g}]; "
         f"start '{be['init']}' (secondary block: left well, 16 seeds)"],
        ["B3", "ethane in all-silica LTA at 150 K, $\\xi = 2\\pi x_{\\rm COM}/a$ (circle)",
         "ethane as two beads (harmonic bond k 400, r₀ 1.54 Å); 384 rigid framework O, bead–O shifted LJ "
         "($\\epsilon/k_B$ 93 K, σ 3.48 Å, $r_c$ 10 Å); a = 11.919 Å",
         f"overdamped Euler–Maruyama, h = {h_lt:g}", f"{lt['N']}",
         f"{lt['n_steps']:,} steps (t = {lt['n_steps'] * h_lt:g})", "budget grid (200 uniform + 24 log) ∪ {step 20 000}",
         f"histogram, {le['n_grid']} bins, warm-up and burn-in {le['warmup_steps']:,} steps, force clip {le['abf_force_clip']:g}",
         f"every {le['fr_every']} steps from step {le['fr_start_steps']:,} to the end (secondary block: R2 online stop)",
         "exact Monte Carlo", f"$e_F$ RMS over {le['n_grid']} bins (kJ/mol); $\\bar I_F$ over steps "
         f"[{lt['primary_window_steps'][0]:,}, {lt['primary_window_steps'][1]:,}]"],
    ]
    for tag, cv, base in (("B4", "φ", a1), ("B5", "ψ", a1), ("B6", "(φ, ψ)", a2)):
        rows.append([tag, f"alanine dipeptide (Ace-Ala-Nme, 22 atoms), ξ = {cv} (" + ("torus" if tag == "B6" else "circle") + ")",
                     f"AMBER ff14SB, vacuum, {base['temperature']:g} K; start C7eq after {al['init']['init_equil_ps']:g} ps",
                     f"Langevin BAOAB, Δt = {base['dt'] * 1000:g} fs, friction {base['gamma']:g} ps⁻¹",
                     f"{base['n_replicas']}", f"{base['n_steps'] * base['dt']:g} ps", f"every {base['save_every'] * base['dt']:g} ps",
                     f"adaptive histogram, {base['n_grid']}" + (" × " + str(base['n_grid']) if tag == "B6" else "")
                     + f" bins, {base['abf_hist_levels']} levels, $c_{{\\min}}$ {base['abf_min_count']:g}, ramp "
                     f"{base['abf_warmup_steps'] * base['dt']:g} ps (every method)†"
                     + (", Poisson projection" if tag == "B6" else ", periodic projection"),
                     f"every {base['fr_every'] * base['dt']:g} ps from t = 0, no rate ramp",
                     "MBAR (2-D)" + (" marginal" if tag != "B6" else ", 8 kT mask"),
                     f"aligned L2 $e_F$ (kJ/mol), equilibrium weight (uniform co-reported); $\\bar I_F$ over "
                     f"[{al['primary_window_ps'][0]:g}, {al['primary_window_ps'][1]:g}] ps"])
    notes = ["Source: configs/paper_campaign/benchmarks.json (validated settings, copied from the cited frozen configs); "
             "32 paired production seeds per benchmark (PREREGISTRATION §4).",
             "Mean-force references: B1 analytic F′; B2 y quadrature; B3 exact-MC $\\gamma_{\\rm ref}$; B4–B6 campaign frozen-bias runs "
             "(results/paper_campaign/alanine/reference/mean_force_ref.npz, window [10, 100] ps).",
             "Reduced units for B1 and B2 (energy, time); B3 time in the engine's reduced unit (h = 2e-4 per step).",
             f"† A strong-ABF configuration with a {al['strong_abf']['abf_warmup_steps'] * a1['dt']:g} ps ramp (ABF-w10) "
             "is reported in the supplementary material (Tables S1–S2, Figure S1)."]
    cols = [r[0] for r in rows]
    trows = [[header[i]] + [r[i] for r in rows] for i in range(1, len(header))]
    _write_table(out, "table1_settings", "Table 1. Benchmarks: physical and numerical settings", [""] + cols, trows,
                 notes, tex_cols="p{2.0cm}" + "p{2.6cm}" * len(cols), group_rules=False)


def table2(d, out):
    """Frozen selection hyperparameters (frozen.json + the engine constants of benchmarks.json)."""
    sys.path.insert(0, os.path.join(ROOT, "scripts", "paper_campaign"))
    import cells
    B = d.bench
    header = ["benchmark", "method", "κ/κ₀", "σ", "engine knobs", "κ (first-mode rate)", "clip", "cap / opportunity",
              "interval", "schedule", "pilot median ratio", "pilot R", "pilot ESS min", "pilot max family"]
    rows = []
    for b in BLOCKS:
        bb = "alanine" if b.startswith("alanine") else b
        Bb = B[bb]
        fz = d.frozen["benchmarks"][b]["arms"]
        if bb == "gateway":
            e = Bb["engine_cfg"]
            clip, cap, itv = e["score_clip"], e["max_event_fraction"], f"{e['fr_interval_t']:g} t.u."
            sched, cells_n = f"t ≥ 0, ramp {e['ramp_t']:g}", e["smc_bins"]
        elif bb == "b2":
            e = Bb["engine_cfg"]
            clip, cap, itv = e["score_clip"], e["max_event_fraction"], f"{e['fr_interval_t']:g} t.u."
            sched, cells_n = f"t ≥ 0, ramp {e['ramp_t']:g}", e["smc_bins"]
        elif bb == "lta":
            e = Bb["engine_cfg"]
            clip, cap, itv = e["score_clip"], e["max_event_fraction"], f"{e['fr_every']} steps"
            sched, cells_n = f"step ≥ {e['fr_start_steps']:,}, no ramp", e["smc_bins"]
        else:
            e = Bb["base_2d" if b == "alanine_2d" else "base_1d"]
            clip, cap, itv = e["score_clip"], e["max_event_fraction"], f"{e['fr_every'] * e['dt']:g} ps"
            sched, cells_n = "t ≥ 0, no ramp", ("12 × 12" if b == "alanine_2d" else str(e["smc_bins"]))
        for m in ("laplacian", "linear", "fr", "smc"):
            a = fz[m]
            kn = ", ".join(f"{_knob(k)} {_g(v, 4)}" for k, v in a["knobs"].items() if k not in ("eta", "kde_bandwidth"))
            if m == "smc":
                rows.append([f"{BENCH[b][0]} {BENCH[b][1]}", LABEL[m], "–", "–", kn + " (= ABF-FR)", "–", "none",
                             "none", itv, sched + f"; {cells_n} cells, systematic resampling", "–", "–", "–", "–"])
                continue
            kap = cells.kappa_of(Bb, m, a["knobs"])
            rows.append([f"{BENCH[b][0]} {BENCH[b][1]}", LABEL[m], _g(a["mult"], 4), _g(a["sigma"], 3), kn, _g(kap, 4),
                         f"±{clip:g}", f"{100 * cap:g} %", itv, sched, f"{a['ratio_median']:.3f}", _g(a["R_median"], 3),
                         f"{a['ess_min_median']:.3f}", f"{a['maxfam_max_median']:.3f}"])
    notes = ["Source: results/paper_campaign/calibration/frozen.json (freeze commit 2cbc77e7) and the decision files; "
             "κ/κ₀ is the dose on the common first-mode axis (plan §4.1; κ₀ = the accepted FR rate at σ₀), "
             "κ = γ m(σ) (FR, Linear) or γ a λ₁ m(σ) (Diffusion), m(σ) = exp(−λ₁σ²/2).",
             "ABF-SMC-FR is not tuned: it runs at the frozen nominal FR rate $\\gamma_{\\rm FR}$ with fixed cells and no KDE, clip or cap.",
             "Pilot columns: medians over 8 pilot seeds of $\\bar I_F$(rung) / $\\bar I_F$(ABF), turnover R = replacements / N, the minimum "
             "windowed ancestor ESS/N and the maximum windowed family share (safety: ESS ≥ 0.15, family ≤ 0.10).",
             "KDE: image kernel (exact heat kernel) on every benchmark; scores centred as in plan §1 (gateway and B2 "
             "FR/Linear KL-centred, not recentred)."]
    _write_table(out, "table2_hyperparameters", "Table 2. Frozen selection hyperparameters", header, rows, notes,
                 tex_cols="p{2.2cm}lrrp{2.4cm}rrrlp{2.6cm}rrrr")


def _knob(k):
    return {"gamma": "γ", "fr_rate": "γ", "laplacian_scale": "a"}.get(k, k)


def table3(d, out):
    """Main Experiment I results: absolute medians (IQR) from the reduced per-seed values, every inferential number
    (median G, its CI, wins, Holm p, verdict) copied from results/paper_campaign/analysis/prod/table1.json."""
    T = d.table1
    f1 = {(r["benchmark"], r["method"]): r for r in T["family1"]}
    sec = {(r["block"], r["method"], r["ref"]): r for r in T["secondary"]}
    unit = {"gateway": "reduced", "b2": "reduced", "lta": "kJ/mol", "alanine_phi": "kJ/mol", "alanine_psi": "kJ/mol",
            "alanine_2d": "kJ/mol"}
    header = ["benchmark", "method", "n", "$\\bar I_F$ median [IQR]", "$\\bar I_F/\\bar I_F$(ABF): median [95 % CI]", "wins",
              "p (Holm)", "verdict", "$e_F(T)$ median [IQR]", "$\\bar I_F^u/\\bar I_F^u$(ABF) [95 % CI]", "R", "ESS min / max family"]
    rows = []
    flags = []
    for b in BLOCKS:
        for m in d.arms(b):
            I = d.seeds(b, m, "I_F")
            e = d.seeds(b, m, "e_F_T")
            q = np.percentile(I, [25, 50, 75])
            qe = np.percentile(e, [25, 50, 75])
            ess = d.seeds(b, m, "ess_win_min")
            fam = d.seeds(b, m, "maxfam_win_max")
            R = d.seeds(b, m, "R")
            if m == "abf":
                rel, wins, p, v = "1", "–", "–", "reference"
            else:
                r = f1[(b, m)]
                rel = f"{1 + r['median_G']:.3f} [{1 + r['ci'][0]:.3f}, {1 + r['ci'][1]:.3f}]"
                wins, p, v = f"{r['wins']}/{r['n']}", _g(r["p_holm"], 2), r["verdict"]
                if not np.allclose(r["I_m_quartiles"], q, rtol=1e-12, atol=0):
                    raise SystemExit(f"table3: {b} {m} quartiles differ from table1.json")
            u = ""
            if b.startswith("alanine") and m in SEL:
                ru = sec[(f"{b}_uniform_weight", m, "abf")]
                u = f"{1 + ru['median_G']:.3f} [{1 + ru['ci'][0]:.3f}, {1 + ru['ci'][1]:.3f}]"
            elif b.startswith("alanine") and m == "abf":
                u = "1"
            safety = "–" if m == "abf" else f"{np.median(ess):.3f} / {np.median(fam):.3f}"
            if m != "abf":
                nb = int(np.sum(ess < 0.15))
                nf = int(np.sum(fam > 0.10))
                if nb or nf:
                    safety += f" ({nb}/{len(ess)} seeds ESS < 0.15" + (f", {nf} family > 0.10" if nf else "") + ")"
                    flags.append(f"{BENCH[b][0]} {LABEL[m]}: {nb}/{len(ess)} seeds with min windowed ESS/N < 0.15, "
                                 f"{nf} with max family share > 0.10 (median ESS {np.median(ess):.3f})")
            rows.append([f"{BENCH[b][0]} {BENCH[b][1]} ({unit[b]})", LABEL[m], str(len(I)),
                         f"{_g(q[1])} [{_g(q[0])}, {_g(q[2])}]", rel, wins, p, v,
                         f"{_g(qe[1])} [{_g(qe[0])}, {_g(qe[2])}]", u, "–" if m == "abf" else _g(np.median(R), 3),
                         safety])
    notes = ["$\\bar I_F$: time-averaged free-energy error over the primary window (Table 1); $e_F(T)$: final error.  Medians and "
             "IQRs over the 32 paired production seeds (analyze.py; identical to collect.py's arm quartiles).",
             "Ratio, 95 % CI (paired bootstrap of the median G, 10 000 resamples), wins (seeds with G < 0), Holm-adjusted "
             "two-sided Wilcoxon p (family of 24) and verdict: copied from results/paper_campaign/analysis/prod/table1.json "
             "(PREREGISTRATION §5), ratio = 1 + median G.",
             "$\\bar I_F^u$: the alanine uniform-weight $\\bar I_F$ (co-reported; secondary, descriptive).",
             "R: median realised turnover (replacements / N, final save); ESS min / max family: medians of the minimum "
             "windowed ancestor ESS/N and maximum windowed family share (safety thresholds 0.15 / 0.10).",
             "A strong-ABF configuration with a 10 ps ramp (ABF-w10) is reported in the supplementary material "
             "(Table S1)."]
    if flags:
        notes.append("Production safety (PREREGISTRATION §7, reported next to the result): " + "; ".join(flags) + ".")
    _write_table(out, "table3_results", "Table 3. Experiment I: main convergence results", header, rows, notes,
                 tex_cols="p{2.4cm}lrllrrllllrp{3.0cm}")
    # Table 3b: the direct contrasts (family 2) and the SMC-FR vs FR equivalence, from table1.json
    header = ["benchmark", "contrast", "median G [95 % CI]", "wins", "p (Holm)", "verdict",
              "SMC-FR vs FR: $\\bar I_F$ median D [CI], ±10 %", "$e_F(T)$ median D [CI], ±25 %"]
    eqv = {r["benchmark"]: r for r in T["equivalence"]}
    rows = []
    for b in BLOCKS:
        for r in [x for x in T["family2"] if x["benchmark"] == b]:
            e = eqv[b]
            last = r["method"] == "smc"
            rows.append([f"{BENCH[b][0]} {BENCH[b][1]}", f"{LABEL[r['method']]} vs {LABEL[r['ref']]}",
                         f"{r['median_G']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]", f"{r['wins']}/{r['n']}",
                         _g(r["p_holm"], 2), r["verdict"],
                         (f"{e['I_F']['median_D']:+.3f} [{e['I_F']['ci'][0]:+.3f}, {e['I_F']['ci'][1]:+.3f}]: "
                          f"{'equivalent' if e['I_F']['equivalent'] else 'not shown'}") if last else "",
                         (f"{e['e_F_T']['median_D']:+.3f} [{e['e_F_T']['ci'][0]:+.3f}, {e['e_F_T']['ci'][1]:+.3f}]: "
                          f"{'equivalent' if e['e_F_T']['equivalent'] else 'not shown'}") if last else ""])
    notes = ["Family 2 (18 contrasts, Holm): G is computed against the second method of the pair; equivalence only for "
             "SMC-FR vs FR with the predeclared margins (95 % CI of median D inside the margin).  All numbers from "
             "results/paper_campaign/analysis/prod/table1.json."]
    _write_table(out, "table3b_contrasts", "Table 3b. Experiment I: direct contrasts and SMC-FR vs FR equivalence",
                 header, rows, notes, tex_cols="p{2.4cm}llrrlp{3.4cm}p{3.4cm}")


def _wq(st):
    """median [q25, q75] (reached/n when some seeds are censored) of a quantile_inf stats dict."""
    if not st or not st.get("n"):
        return "–"
    t = f"{_g(_wv(st['median']))} [{_g(_wv(st['q25']))}, {_g(_wv(st['q75']))}]"
    return t + (f" ({st['reached']}/{st['n']})" if "reached" in st and st["reached"] < st["n"] else "")


def _wsp(x):
    """A speed-up dict of the layer's summary (speedup_paired), as given: ratio [lo, hi]; None = n.i."""
    if not x:
        return "–"
    if "status" in x:
        return x["status"]
    r = x.get("ratio")
    if r is None:
        return "n.i. [n.i., n.i.]"
    r = _wv(r)
    rs = "0‡" if r == 0 else ("∞" if math.isinf(r) else f"{r:.3f}")
    lo = "n.i." if x.get("lo") is None else f"{_wv(x['lo']):.3f}"
    hi = "n.i." if x.get("hi") is None else f"{_wv(x['hi']):.3f}"
    return f"{rs} [{lo}, {hi}]"


def _we(x):
    x = _wv(x)
    if not math.isfinite(x):
        return "∞" if x > 0 else "–"
    e = int(math.floor(math.log10(x))) if x > 0 else 0
    return f"{x / 10 ** e:.2g}e{e}"


def _wsys(S, s):
    code, name = WC_NAME[s]
    return f"{code} {name}"


def _whw_row(S, a):
    """Hardware of one row's runs (user rule: every wall-clock number names its hardware)."""
    if S["layer"] == "alanine":
        return "A100-SXM4-40GB + 2 EPYC 7713 cores"
    t = "/".join(str(x) for x in a.get("threads", [])) or "?"
    return f"EPYC 7713, {t} cores"


def _wblank(rows, k=2):
    """Show the first k columns only where they change (the LaTeX group rules key on column 0)."""
    out, prev = [], [None] * k
    for r in rows:
        cur = list(r[:k])
        out.append([("" if all(cur[i] == prev[i] for i in range(j + 1)) else cur[j]) for j in range(k)] + list(r[k:]))
        prev = cur
    return out


def _t4a_row(S, s, view, vlab, m):
    """Table 4a row: system, view, method, N, hardware, seeds, completion wall, ÷ ABF, bench µs, overhead, selection
    share, force evaluations to mid, Ibar_F^wall."""
    ref = S["views"][view].get("abf", {}).get("stats", {}).get("completion_wall_s", {})
    a = S["views"][view].get(m) or {}
    st = a.get("stats", {})
    N = a.get("N") or ([S["N_fixed"]] if view == "fixed" else [S["allocation"].get(m, {}).get("N")])
    b = a.get("bench_at_config") or {}
    rel = "–"
    if view == "fixed" and st.get("completion_wall_s", {}).get("n") and ref.get("n"):
        rel = f"{_wv(st['completion_wall_s']['median']) / _wv(ref['median']):.3f}"
    ov = _wv(b.get("ratio"))
    sh = _wv(b.get("selection_share"))
    ib = st.get("Ibar_F_wall", {})
    cov = [c for c in a.get("per_seed", {}).get("W_star_covered", []) if c is False]
    ibt = (_wq(ib) if ib.get("n") else ("pending ($W^*$)" if not math.isfinite(_wv(S["W_star"]["W_star_s"])) else "–"))
    if cov:
        ibt += f" ({len(cov)} run{'s' if len(cov) > 1 else ''} ended before $W^*$)"
    return [_wsys(S, s), vlab, LABEL[m], str(N[0]) if N and N[0] is not None else "–", _whw_row(S, a),
            f"{len(a.get('seeds', []))}/{a.get('n_expected', '?')}",
            _wq({k: v for k, v in st.get("completion_wall_s", {}).items() if k != "reached"}),
            rel, _g(b["us"], 3) if b.get("us") is not None and math.isfinite(_wv(b["us"])) else "–",
            f"{100 * (ov - 1):+.1f} %" if math.isfinite(ov) else "–",
            f"{100 * sh:.1f} %" if math.isfinite(sh) else "–",
            _we(st.get("force_evals_mid", {}).get("median")), ibt]


def _t4b_row(S, s, view, vlab, m):
    """Table 4b row: system (ε), view, method, N, hardware, seeds, W_loose / W_mid / W_strict, S vs ABF x 3."""
    sp = S["speedup"].get(view, {})
    a = S["views"][view].get(m) or {}
    st = a.get("stats", {})
    if m == "abf":
        S3 = ["1 (reference)"] * 3
    else:
        x = sp.get(m) if S["layer"] == "cpu" else sp.get(f"{m}_vs_abf")
        S3 = [_wsp((x or {}).get(n)) for n in S["names"]]
    N = a.get("N") or ([S["N_fixed"]] if view == "fixed" else [S["allocation"].get(m, {}).get("N")])
    thr = " / ".join(f"{S['thresholds'][n]:g}" for n in S["names"])
    return ([f"{_wsys(S, s)} (ε {thr}{WC_UNIT[s].replace('(', '').replace(')', '')})", vlab, LABEL[m],
             str(N[0]) if N and N[0] is not None else "–", _whw_row(S, a),
             f"{len(a.get('seeds', []))}/{a.get('n_expected', '?')}"]
            + [_wq(st.get(f"W_{n}")) for n in S["names"]] + S3)


def table4(d, out):
    """Table 4. Experiment II: measured timing, force evaluations, overhead, time to accuracy and speed-up, from
    summaries/wallclock.json (analyze.py --wallclock); speed-ups copied as the layers' confirm summaries give them.
    The five methods only; ABF-w10 is in the supplementary Table S2."""
    W = _wc_load(d)
    if W is None:
        return
    # 4a: timing, force evaluations, overhead
    header = ["system", "view", "method", "N", "hardware per run", "seeds", "completion wall (s) median [IQR]",
              "÷ ABF", "bench µs / walker-step", "overhead vs ABF (bench)", "selection share (bench)",
              "force evals to mid", "$\\bar I_F^{wall}(W^*)$ median [IQR]"]
    rows = []
    for s in WC_ROWS:
        S = W["systems"][s]
        for view, vlab in (("fixed", "fixed replica"), ("chosen", "best allocation")):
            for m in [x for x in _order() if x in S["methods"]]:
                rows.append(_t4a_row(S, s, view, vlab, m))
    hw = {s: W["systems"][s]["hardware"] for s in WC_ROWS}
    al_bench = W["systems"]["alanine_phi"]["bench"]["arms"]
    notes = [
        "Hardware (from the run records): B1, B3: one NSCC ASPIRE 2A CPU node, 2 × " + ", ".join(hw["gateway"]["cpu_model"])
        + ", each run pinned to whole 8-core CCDs, parallel (OpenMP, counter-noise) engine on every confirmation run "
          "(cores per run as listed; best allocation: the bench's fastest implementation and thread count at the "
          "chosen N); B4: " + hw["alanine_phi"]["text"] + " per run"
        + (" (" + "; ".join(hw["alanine_phi"].get("details", [])) + ")" if hw["alanine_phi"].get("details") else "")
        + ".",
        "Fixed replica: $N_{fixed}$ walkers over the Experiment I horizon (B1 N 2048 × 1.6e6 steps, B3 N 1024 × 3e5 steps, "
        "B4 N 2048 × 100 ps); best allocation: each method at its pilot-chosen N (smallest pilot median $W_{mid}$) for "
        "B / N walker-steps or about 1.15 × $W_{cap}$, whichever is shorter, $W_\\epsilon$ above $W_{cap}$ censored ($W_{cap}$ 60 s "
        "CPU, 480 s A100).  Completion wall: timed wall at the run's last save; ÷ ABF: ratio of median completion walls "
        "in the fixed view (same N and horizon).",
        "Bench: median wall per walker-step of the method at the run's (N, cores) over 3 bench repeats (CPU) or 3 bench "
        "seeds (A100); overhead vs ABF: that ÷ ABF's at the same N and cores, minus 1; selection share: KDE scoring + "
        "selection time over the bench window's total (CPU timer split).  On the A100 the methods differ by at most "
        f"{max(abs(_wv(x['ratio_matched']) - 1) for m, a in al_bench.items() if m in _order() for x in a.values()) * 100:.1f} % "
        "at any bench N (3 seeds): no measurable overhead.",
        "Force evals to mid: N × steps at the $W_{mid}$ save, median over seeds (∞: the median is censored).",
        "$\\bar I_F^{wall}(W^*)$ = $(1/W^*)\\int_0^{W^*} e_F(w)\\,dw$ ($e_{flat}$ before the first save), $W^*$ = floor(min over "
        "methods of the median fixed-replica completion wall): B1 "
        + "; B3 ".join(f"{_g(_wv(W['systems'][s]['W_star']['W_star_s']))} s (argmin {W['systems'][s]['W_star']['argmin_arm']})"
                       if math.isfinite(_wv(W["systems"][s]["W_star"]["W_star_s"])) else "pending"
                       for s in ("gateway", "lta"))
        + "; B4 " + (f"{_g(_wv(W['systems']['alanine_phi']['W_star']['W_star_s']))} s "
                     f"(argmin {W['systems']['alanine_phi']['W_star']['argmin_arm']})"
                     if math.isfinite(_wv(W["systems"]["alanine_phi"]["W_star"]["W_star_s"])) else
                     "pending (all 16 confirmation seeds needed)") + ".",
    ]
    for s in WC_ROWS:
        st = _wc_status(W["systems"][s])
        if st:
            notes.append(f"{WC_NAME[s][0]} {st}: the confirmation was still running when this table was made "
                         f"(summary source: {W['systems'][s]['speedup_source']}).")
    notes.append("A run that ended before $W^*$ holds its final error up to $W^*$ (expB_common.ibar_wall).")
    notes.append("A strong-ABF configuration with a 10 ps ramp (ABF-w10) is reported in the supplementary material "
                 "(Table S2).")
    _write_table(out, "table4a_wallclock_cost", "Table 4a. Experiment II: measured timing, force evaluations and "
                 "computational overhead (AMD EPYC 7713 CPU runs for B1 and B3; NVIDIA A100-SXM4-40GB + 2 host cores "
                 "for B4)", header, _wblank(rows), notes,
                 tex_cols="p{2.0cm}p{1.3cm}lrp{2.0cm}lp{2.0cm}rrrrrp{2.6cm}")
    # 4b: time to accuracy and speed-up vs ABF
    header = ["system (ε loose / mid / strict)", "view", "method", "N", "hardware per run", "seeds", "$W_{loose}$ (s)",
              "$W_{mid}$ (s)", "$W_{strict}$ (s)",
              "S loose [95 % CI]", "S mid [95 % CI]", "S strict [95 % CI]"]
    rows = []
    for s in WC_ROWS:
        S = W["systems"][s]
        for view, vlab in (("fixed", "fixed replica"), ("chosen", "best allocation")):
            for m in [x for x in _order() if x in S["methods"]]:
                rows.append(_t4b_row(S, s, view, vlab, m))
    notes = ["$W_\\epsilon$: timed wall-clock seconds at the first save after which $e_F$ ≤ ε at every later save "
             "(process start-up and the initial ensemble excluded); median [IQR] over seeds by quantile_inf (censored "
             "seeds = +∞; (reached/n) when some are censored).  Fixed replica: censored at the end of the horizon; "
             "best allocation: censored at $W_{cap}$.",
             "S = median $W_\\epsilon$(method) / median $W_\\epsilon$(ABF) over the paired confirmation seeds (< 1: "
             "the method reaches ε sooner), 95 % percentile CI from a paired bootstrap (10 000 resamples, numpy "
             "default_rng(20261213)); PREREGISTRATION §6.1.  Copied as written by wc_cpu.speedup_paired / "
             "wc_alanine.speedups in the layers' confirm/summary.json; n.i. = not identifiable (a censored median in "
             "the ratio or in the bootstrap); ‡ ratio 0: the method's median is finite and ABF's is +∞; 'incomplete': "
             "seeds still missing (the layer computes no speed-up then).",
             "Hardware as in Table 4a: AMD EPYC 7713 (B1, B3; cores per run in Table 4a), NVIDIA A100-SXM4-40GB + 2 "
             "host cores of AMD EPYC 7713 per run (B4)."]
    for s in WC_ROWS:
        st = _wc_status(W["systems"][s])
        if st:
            notes.append(f"{WC_NAME[s][0]} {st}: still running; speed-ups not yet computed by the layer.")
    notes.append("A strong-ABF configuration with a 10 ps ramp (ABF-w10) is reported in the supplementary material "
                 "(Table S2, with each method's speed-up against it).")
    _write_table(out, "table4b_wallclock_speedup", "Table 4b. Experiment II: time to accuracy and speed-up against ABF (AMD EPYC 7713 CPU runs for "
                 "B1 and B3; NVIDIA A100-SXM4-40GB + 2 host cores for B4)",
                 header, _wblank(rows), notes,
                 tex_cols="p{2.2cm}p{1.3cm}lrp{2.0cm}lp{2.0cm}p{2.0cm}p{2.0cm}p{1.9cm}p{1.9cm}p{1.9cm}")


def tableS1(d, out):
    """Supplementary Table S1: Experiment I, strong-ABF configuration ABF-w10 on B4-B6: its own Ibar_F and e_F(T)
    quartiles and the preregistered secondary comparisons (descriptive, no tests), all from table1.json."""
    T = d.table1
    al = d.bench["alanine"]
    arm = {(r["block"], r["method"]): r for r in T["arms"]}
    sec = {(r["block"], r["method"], r["ref"]): r for r in T["secondary"]}
    header = ["benchmark", "row", "n", "$\\bar I_F$ median [IQR]", "$e_F(T)$ median [IQR]",
              "median G [95 % CI]", "wins"]
    rows = []
    for b in ("alanine_phi", "alanine_psi", "alanine_2d"):
        a = arm[(b, "abf_w10")]
        q, qe = a["I_F_quartiles"], a["e_F_T_quartiles"]
        I = d.seeds(b, "abf_w10", "I_F")
        if not np.allclose(np.percentile(I, [25, 50, 75]), q, rtol=1e-12, atol=0):
            raise SystemExit(f"tableS1: {b} abf_w10 quartiles differ from table1.json")
        bl = f"{BENCH[b][0]} {BENCH[b][1]} (kJ/mol)"
        r = sec[(f"{b}_vs_w10", "abf_w10", "abf")]
        rows.append([bl, "ABF-w10 (vs ABF)", str(a["n"]), f"{_g(q[1])} [{_g(q[0])}, {_g(q[2])}]",
                     f"{_g(qe[1])} [{_g(qe[0])}, {_g(qe[2])}]",
                     f"{r['median_G']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]", f"{r['wins']}/{r['n']}"])
        for m in SEL:
            r = sec[(f"{b}_vs_w10", m, "abf_w10")]
            rows.append([bl, f"{LABEL[m]} vs ABF-w10", str(r["n"]), "–", "–",
                         f"{r['median_G']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]", f"{r['wins']}/{r['n']}"])
    notes = [W10_NOTE + ".",
             f"ABF-w10: ABF with a {al['strong_abf']['abf_warmup_steps'] * al['base_1d']['dt']:g} ps ramp "
             f"(abf_warmup_steps {al['strong_abf']['abf_warmup_steps']:,} at Δt {al['base_1d']['dt'] * 1000:g} fs) "
             f"instead of {al['base_1d']['abf_warmup_steps'] * al['base_1d']['dt']:g} ps, otherwise the production "
             "configuration; 32 paired production seeds (the same seeds as every other arm).",
             "$\\bar I_F$ and $e_F(T)$ quartiles: results/paper_campaign/analysis/prod/table1.json → arms (equal to the "
             "per-seed values of summaries/per_seed.json, checked).",
             "G = ($\\bar I_F$(row method) − $\\bar I_F$(reference)) / $\\bar I_F$(reference) per paired seed; median G, its 95 % "
             "paired-bootstrap CI (10 000 resamples) and wins (seeds with G < 0, i.e. the row method lower) copied from "
             "table1.json → secondary (blocks alanine_*_vs_w10).  Preregistered secondary comparisons: descriptive, no "
             "test, no Holm adjustment."]
    _write_table(os.path.join(out, "supplementary"), "tableS1_abf_w10_exp1",
                 "Table S1. Supplementary: strong-ABF configuration ABF-w10, Experiment I (B4–B6)", header,
                 _wblank(rows, 1), notes, tex_cols="p{3.0cm}lrlll r")


def tableS2(d, out):
    """Supplementary Table S2: Experiment II on B4 with ABF-w10: its own rows (both views) and every selection
    method's speed-up against it (the former Table 4c), from summaries/wallclock.json."""
    W = _wc_load(d)
    if W is None:
        return
    s = "alanine_phi"
    S = W["systems"][s]
    if "abf_w10" not in S["methods"]:
        return
    header = ["view", "N", "hardware per run", "seeds", "completion wall (s) median [IQR]", "÷ ABF",
              "overhead vs ABF (bench)", "force evals to mid", "$\\bar I_F^{wall}(W^*)$ median [IQR]",
              "$W_{loose}$ (s)", "$W_{mid}$ (s)", "$W_{strict}$ (s)", "S loose vs ABF [95 % CI]", "S mid vs ABF [95 % CI]",
              "S strict vs ABF [95 % CI]"]
    rows = []
    for view, vlab in (("fixed", "fixed replica"), ("chosen", "best allocation")):
        ra = _t4a_row(S, s, view, vlab, "abf_w10")
        rb = _t4b_row(S, s, view, vlab, "abf_w10")
        rows.append([vlab, ra[3], ra[4], ra[5], ra[6], ra[7], ra[9], ra[11], ra[12]] + rb[6:])
    thr = " / ".join(f"{S['thresholds'][n]:g}" for n in S["names"])
    part_a = (f"Table S2a. Supplementary: ABF-w10 in Experiment II, B4 alanine dipeptide φ (ε {thr} kJ/mol; "
              f"{_wc_hw(S)})", header, rows,
              [W10_NOTE + ".",
               "Columns as in Tables 4a and 4b; S = median $W_\\epsilon$(ABF-w10) / median $W_\\epsilon$(ABF) over the 16 "
               "paired confirmation seeds with its 95 % paired-bootstrap CI, copied from "
               "results/paper_campaign/wallclock/alanine/confirm/summary.json (wc_alanine.speedups).  W* "
               f"{_g(_wv(S['W_star']['W_star_s']))} s for every arm."],
              "lrp{2.0cm}lp{2.0cm}rrrp{2.4cm}p{1.6cm}p{1.6cm}p{1.6cm}p{1.9cm}p{1.9cm}p{1.9cm}")
    header = ["view", "contrast", "N", "hardware per run", "seeds", "S loose [95 % CI]", "S mid [95 % CI]",
              "S strict [95 % CI]"]
    rows = []
    for view, vlab in (("fixed", "fixed replica"), ("chosen", "best allocation")):
        sp = S["speedup"].get(view, {})
        for m in [x for x in SEL if x in S["methods"]]:
            a = S["views"][view].get(m) or {}
            N = a.get("N") or ([S["N_fixed"]] if view == "fixed" else [S["allocation"].get(m, {}).get("N")])
            x = sp.get(f"{m}_vs_abf_w10") or {}
            rows.append([vlab, f"{LABEL[m]} vs ABF-w10", str(N[0]) if N and N[0] is not None else "–", _whw_row(S, a),
                         f"{len(a.get('seeds', []))}/{a.get('n_expected', '?')}"] + [_wsp(x.get(n)) for n in S["names"]])
    part_b = ("Table S2b. Supplementary: speed-up of each selection method against ABF-w10 (formerly Table 4c)", header,
              _wblank(rows, 1),
              ["S as in Table 4b with ABF-w10 as the reference (wc_alanine.SPEEDUP_REFS; secondary, descriptive); "
               "hardware: " + S["hardware"]["text"] + " per run."],
              "p{1.6cm}lrp{2.0cm}lp{2.2cm}p{2.2cm}p{2.2cm}")
    _write_tables(os.path.join(out, "supplementary"), "tableS2_wallclock_abf_w10", [part_a, part_b])

# ----------------------------------------------------------------------------------------------------------- main
FIGS = {"fig1": fig1, "fig2": fig2, "fig3a": fig3a, "fig3b": fig3b, "fig3c": fig3c, "fig4": fig4, "fig5": fig5,
        "fig6": fig6, "figS1": figS1}
TABLES = {"table1": table1, "table2": table2, "table3": table3, "table4": table4, "tableS1": tableS1, "tableS2": tableS2}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summaries", default=os.path.join(ROOT, "results", "paper_campaign", "summaries"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "paper_campaign"))
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    d = Data(a.summaries)
    if d.verify.get("passed") is False:
        raise SystemExit("summaries failed their verification against table1.json (verify.json)")
    only = set(filter(None, a.only.split(",")))
    for n, fn in FIGS.items():
        if not only or n in only:
            fn(d, os.path.join(a.out, "figures"))
    for n, fn in TABLES.items():
        if not only or n in only:
            fn(d, os.path.join(a.out, "tables"))


if __name__ == "__main__":
    main()
