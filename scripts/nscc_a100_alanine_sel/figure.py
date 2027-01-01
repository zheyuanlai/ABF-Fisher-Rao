"""The five-method alanine (xi = phi) wall-clock figure: wallclock_alanine.{pdf,png,csv} and summary.json.

    python scripts/nscc_a100_alanine_sel/figure.py             # K = 16 with 32 seeds, every other K with 8 (368 records)
    python scripts/nscc_a100_alanine_sel/figure.py --eight     # the study as planned: 8 seeds at every K, into <out>/eight_seeds
    python scripts/nscc_a100_alanine_sel/figure.py --partial   # development: whatever is there, into <out>/partial

K = 16 (user decision 2027-01-01): seeds 662000-07 of the study + 662008-31 of docs/nscc_a100/ALANINE_K16_EXTENSION.md, all
of them.  The extension ran ABF and SMC only: with the cap floor(0.05 K) = 0 birth-death, diffusion and linear selection
make no replacement and follow ABF save for save (asserted here on the first eight seeds), so they are given ABF's 32 runs.

Every statistic is recomputed here from the saved (wall_s_at_save, e_F) of each run.  W = the first save with
e_F <= 0.5 kJ/mol at it and at every later save, +inf if none; quantiles keep the +inf runs (historical analyze.qinf).
Curves: pointwise median and quartiles over the seeds, each run interpolated between its own saves (log e_F), from the
first save after step 0 to the earliest final save among the seeds (no extrapolation).  W is read at the saves.  Clock: the engine's timed start (initialisation excluded).
"""
import csv
import glob
import json
import math
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sel_common as SC  # noqa: E402
from analyze import qinf  # noqa: E402  (scripts/nscc_a100_alanine)

EPS = 0.5
OUT = os.path.join(SC.ROOT, "figures", "nscc_a100_alanine_sel")
METHODS = ("abf", "diffusion", "linear", "fr", "smc")
HIST = ("abf", "fr", "smc")
EXT_ROOT = os.path.join(SC.ROOT, "results", "nscc_a100_alanine_k16")
EXT_SEEDS = tuple(range(662008, 662032))
CAPPED = ("diffusion", "linear", "fr")         # no replacement at K = 16
# palette of every figure of the paper campaign (scripts/paper_campaign/plot.py)
COL = {"abf": "#333333", "diffusion": "#D55E00", "linear": "#009E73", "fr": "#0072B2", "smc": "#AA3377"}
LABEL = {"abf": "ABF", "diffusion": "Diffusion selection", "linear": "Linear selection",
         "fr": "Logarithmic selection (birth\N{EN DASH}death)", "smc": "Logarithmic selection (SMC)"}
SHORT = {"abf": "ABF", "diffusion": "Diffusion", "linear": "Linear", "fr": "Log. (b\N{EN DASH}d)", "smc": "Log. (SMC)"}
INK, INK2, GRID = "#222222", "#666666", "#E6E6E6"
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.default": "regular"})


def read(root, m, K, s):
    """One run record, checked, with its endpoint recomputed from the saves; None if it does not exist."""
    p = os.path.join(root, "prod", f"{m}{K}", f"s{s}.json")
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    j = r["job"]
    w, e = np.asarray(r["wall_s_at_save"], float), np.asarray(r["e_F"], float)
    assert r["status"] == "complete" and (j["method"], j["N"], j["seed"]) == (m, K, s)
    assert j["n_steps"] * K == 204_800_000 and j["save_every"] == min(4000, 204_800_000 // (200 * K))
    assert j["wall_cap_s"] == 900 and len(w) == len(e) and np.isfinite(e).all() and (np.diff(w) > 0).all()
    assert r["steps_done"] == j["n_steps"] or (r["truncated"] and w[-1] > 900)
    i = SC.AC.persistent_index(e, EPS)
    W = float(w[i]) if i >= 0 else math.inf
    assert W == float(r["endpoints"]["W_mid"])            # the record's own endpoint, recomputed
    hw = r["hardware"]
    return dict(seed=s, w=w, e=e, W=W, i=i, steps=r["save_step"][i] if i >= 0 else math.inf,
                ms=r["c_ss_ms_per_step"], events=r["total_events"], e_final=float(e[-1]),
                w_final=float(w[-1]), steps_done=r["steps_done"], card_s=r["wall_total_s"]
                + r["start_overhead_s"], host=r["host"], gpu=hw["gpu"], torch=hw["torch"],
                cpu=hw["cpu_model"], uuid=hw["gpu_uuid"], ncore=hw["n_pinned_physical_cores"],
                driver=hw.get("driver"), init_wall=r["init_wall_s"], src=os.path.basename(root))


def load(partial, eight):
    """runs[m, K] (what is plotted) and the 128 diffusion / linear runs of the study."""
    runs = {(m, K): [x for x in (read(SC.HIST_ROOT if m in HIST else SC.OUT_ROOT, m, K, s) for s in SC.SEEDS) if x]
            for m in METHODS for K in SC.K_LADDER}
    n_hist, n_new = (sum(len(R) for (m, _), R in runs.items() if (m in HIST) == h) for h in (True, False))
    new = [x for m in SC.ARMS for K in SC.K_LADDER for x in runs[m, K]]
    ext = {m: [] if eight else [x for x in (read(EXT_ROOT, m, 16, s) for s in EXT_SEEDS) if x] for m in ("abf", "smc")}
    n_ext = sum(map(len, ext.values()))
    al = [x for R in (*runs.values(), *ext.values()) for x in R]
    for k in ("gpu", "torch", "cpu", "ncore"):
        assert len({x[k] for x in al}) == 1, (k, {x[k] for x in al})
    print(f"records: {n_hist} historical + {n_new} new + {n_ext} extension = {len(al)}; {al[0]['gpu']}, torch "
          f"{al[0]['torch']}, {al[0]['ncore']} cores of {al[0]['cpu']}; drivers {sorted({x['driver'] for x in al})}")
    if not partial and (n_hist, n_new, n_ext) != (192, 128, 0 if eight else 48):
        raise SystemExit("incomplete: 192 + 128 records are needed, and the 48 of the K = 16 extension without --eight")
    if not eight:
        for m in CAPPED:
            for x, y in zip(runs[m, 16], runs["abf", 16]):
                n = min(len(x["e"]), len(y["e"]))
                assert partial or (x["seed"] == y["seed"] and x["events"] == 0 and np.array_equal(x["e"][:n], y["e"][:n]))
        for m in ext:
            runs[m, 16] = runs[m, 16] + ext[m]
        for m in CAPPED:
            runs[m, 16] = [dict(x, src=x["src"] + ":abf16") for x in runs["abf", 16]]
    return runs, new


def band(R, n=400):
    t0, t1 = max(x["w"][1] for x in R), min(x["w"][-1] for x in R)        # save 0 is step 0 (flat estimate)
    g = np.geomspace(t0, t1, n)
    g[0], g[-1] = t0, t1
    E = np.array([np.exp(np.interp(g, x["w"], np.log(x["e"]))) for x in R])
    return (g, *np.percentile(E, [25, 50, 75], axis=0))


def boot_ratio(a, b, rng, n=10_000):
    """Ratio of medians a / b with an unpaired percentile bootstrap, +inf runs kept (as in the historical study)."""
    A = np.array([qinf(x, 50) for x in rng.choice(a, (n, len(a)))])
    B = np.array([qinf(x, 50) for x in rng.choice(b, (n, len(b)))])
    with np.errstate(invalid="ignore"):
        r = A / B
    return qinf(a, 50) / qinf(b, 50), *[qinf(r[~np.isnan(r)], q) for q in (2.5, 97.5)]


def main():
    partial, eight = "--partial" in sys.argv, "--eight" in sys.argv
    out = os.path.join(OUT, *(["eight_seeds"] if eight else []), *(["partial"] if partial else []))
    os.makedirs(out, exist_ok=True)
    runs, new = load(partial, eight)
    stat = {k: dict(n=len(R), cens=sum(math.isinf(x["W"]) for x in R),
                    q=[qinf([x["W"] for x in R], q) for q in (25, 50, 75)]) for k, R in runs.items() if R}
    best = {}
    for m in METHODS:
        c = [(stat[m, K]["q"][1], K) for K in SC.K_LADDER if (m, K) in stat]
        if c:
            best[m] = min(c)                       # smallest median; ties to the smaller K

    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.15), sharex=True, sharey=True)
    for k, (ax, K) in enumerate(zip(axes.flat, SC.K_LADDER)):
        rows = []
        for z, m in enumerate(METHODS):
            if (m, K) not in stat:
                continue
            same = runs[m, K][0]["src"].endswith(":abf16")          # ABF's own runs: drawn once, as ABF
            if not same:
                g, lo, mid, hi = band(runs[m, K])
                ax.fill_between(g, lo, hi, color=COL[m], alpha=0.13, lw=0, zorder=2)
                ax.plot(g, mid, color=COL[m], lw=1.5 if m == "abf" else 1.2, zorder=3 + 0.1 * z)
            s = stat[m, K]
            if math.isfinite(s["q"][1]):
                if not same:
                    ax.axvline(s["q"][1], color=COL[m], ls=":", lw=0.9, zorder=2.5)
                v = f"{s['q'][1]:.0f}" + (f" ({s['cens']}/{s['n']} cens.)" if s["cens"] else "")
                v += " (= ABF)" if same else ""
            else:
                v = f"cens. {s['cens']}/{s['n']}"
            rows.append((m, v, best[m][1] == K and math.isfinite(s["q"][1])))
        ax.axhline(EPS, color=INK2, ls="--", lw=0.8, zorder=2.4)
        y = 0.035 + 0.066 * (len(rows) - 1)
        ax.text(0.03, y + 0.075, "median time (s)", transform=ax.transAxes, fontsize=5.8, color=INK2, va="bottom")
        for m, v, b in rows:
            fw = "bold" if b else "normal"
            ax.text(0.03, y, SHORT[m], transform=ax.transAxes, fontsize=5.8, color=COL[m], va="bottom", fontweight=fw)
            ax.text(0.37, y, v, transform=ax.transAxes, fontsize=5.8, color=COL[m], va="bottom", fontweight=fw)
            y -= 0.066
        ax.text(0, 1.03, f"({chr(97 + k)})", transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
        ns = {len(runs[m, K]) for m in METHODS}
        ax.text(0.135, 1.03, f"$K={K}$" + (f"  ({max(ns)} seeds)" if ns != {len(SC.SEEDS)} else ""),
                transform=ax.transAxes, fontsize=7.5, va="bottom")
    ax = axes[0, 0]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(3, 1100)
    ax.set_ylim(0.045, 9)
    ax.xaxis.set_major_locator(FixedLocator([10, 100, 1000]))
    ax.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 5]))
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a.set_minor_formatter(NullFormatter())
    for a in axes[1]:
        a.set_xlabel("wall-clock time (s)")
    for a in axes[:, 0]:
        a.set_ylabel(r"$e_F$ (kJ/mol)")
    H = [Line2D([], [], color=COL[m], lw=1.5 if m == "abf" else 1.2, label=LABEL[m]) for m in METHODS]
    H += [Line2D([], [], color=INK2, ls="--", lw=0.8, label=r"$\varepsilon=0.5$ kJ/mol"),
          Line2D([], [], color=INK2, ls=":", lw=0.9, label="median time to accuracy")]
    fig.legend(handles=H, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), columnspacing=1.6, handlelength=1.8)
    fig.subplots_adjust(left=0.062, right=0.985, bottom=0.088, top=0.845, wspace=0.09, hspace=0.24)
    for ext, kw in (("pdf", {}), ("png", dict(dpi=600))):
        fig.savefig(os.path.join(out, f"wallclock_alanine.{ext}"), **kw)
    plt.close(fig)

    def f(x):
        return "inf" if isinstance(x, float) and math.isinf(x) else (f"{x:.6g}" if isinstance(x, float) else x)
    with open(os.path.join(out, "wallclock_alanine.csv"), "w", newline="") as fh:
        c = csv.writer(fh, lineterminator="\n")
        c.writerow("row method K seed time_to_accuracy_s q25_s q75_s n_seeds n_censored censored steps_to_accuracy "
                   "final_e_F_kJmol last_save_s steps_done ms_per_step events best_K source host gpu_uuid".split())
        for m in METHODS:
            for K in SC.K_LADDER:
                for x in runs[m, K]:
                    c.writerow(["seed", m, K, x["seed"], f(x["W"]), "", "", "", "", int(math.isinf(x["W"])),
                                f(x["steps"]), f(x["e_final"]), f(x["w_final"]), x["steps_done"], f(x["ms"]),
                                x["events"], "", x["src"], x["host"], x["uuid"]])
                if (m, K) in stat:
                    s, R = stat[m, K], runs[m, K]
                    c.writerow(["summary", m, K, "", f(s["q"][1]), f(s["q"][0]), f(s["q"][2]), s["n"], s["cens"],
                                int(math.isinf(s["q"][1])), f(float(qinf([x["steps"] for x in R], 50))),
                                f(float(np.median([x["e_final"] for x in R]))), "", "",
                                f(float(np.median([x["ms"] for x in R]))),
                                f(float(np.median([x["events"] for x in R]))), int(best[m][1] == K),
                                "+".join(sorted({x["src"] for x in R})), "", ""])

    rng = np.random.default_rng(20261210)
    W = {k: np.array([x["W"] for x in R]) for k, R in runs.items() if R}
    S = dict(eps=EPS, best={m: dict(K=b[1], median_s=b[0]) for m, b in best.items()}, ratio_to_abf_best={},
             ratio_to_abf_equal_K={}, new_runs={})
    print(f"\n{'K':>5} " + " ".join(f"{SHORT[m]:>22}" for m in METHODS))
    for K in SC.K_LADDER:
        print(f"{K:>5} " + " ".join(
            f"{stat[m, K]['q'][1]:7.1f} [{stat[m, K]['q'][0]:.0f},{stat[m, K]['q'][2]:.0f}] c{stat[m, K]['cens']}".rjust(22)
            if (m, K) in stat else "-".rjust(22) for m in METHODS))
    for m in METHODS:
        if m in best:
            print(f"best {m}: K = {best[m][1]}, {best[m][0]:.1f} s")
    for m in METHODS[1:]:
        if m in best:
            r = boot_ratio(W[m, best[m][1]], W["abf", best["abf"][1]], rng)
            S["ratio_to_abf_best"][m] = r
            print(f"best-K ratio {m} / abf: {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]")
        S["ratio_to_abf_equal_K"][m] = {K: stat[m, K]["q"][1] / stat["abf", K]["q"][1]
                                        for K in SC.K_LADDER if (m, K) in stat and math.isfinite(stat["abf", K]["q"][1])}
        print(f"equal-K ratio {m} / abf:", {K: round(v, 3) for K, v in S["ratio_to_abf_equal_K"][m].items()})
    print("median ms/step:", {m: [round(float(np.median([x['ms'] for x in runs[m, K]])), 2) for K in SC.K_LADDER
                                  if runs[m, K]] for m in METHODS})
    S["n_seeds"] = {K: len(runs["abf", K]) for K in SC.K_LADDER}
    S["new_runs"] = dict(n=len(new), censored=sum(math.isinf(x["W"]) for x in new),
                         card_hours_in_runs=sum(x["card_s"] for x in new) / 3600, hosts=len({x["host"] for x in new}),
                         gpus=len({x["uuid"] for x in new}))
    print("new runs:", S["new_runs"])
    SC.jdump(S, os.path.join(out, "summary.json"))
    print("wrote", os.path.relpath(out, SC.ROOT), sorted(os.path.basename(p) for p in glob.glob(out + "/*.*")))


if __name__ == "__main__":
    main()
