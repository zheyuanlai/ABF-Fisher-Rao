"""Analysis of the NSCC A100 alanine wall-clock study (results/nscc_a100_alanine/analysis/).

    python scripts/nscc_a100_alanine/analyze.py bench      # throughput per (method, N): bench_summary.json, bench_tables.md
    python scripts/nscc_a100_alanine/analyze.py prod       # production: prod_summary.json, prod_tables.md
    python scripts/nscc_a100_alanine/analyze.py sweep      # threshold sweep (production)
    python scripts/nscc_a100_alanine/analyze.py smoke      # development smoke runs (60 s cap)

Every table names the hardware of its runs, read from the records (GPU model, host CPU model, cores pinned, cores of
the PBS job, hosts); the analysis stops if the runs of one table used more than one GPU model.

Statistics as in scripts/vanda_a40/analyze.py: medians and quartiles with censored runs counted as +inf, the best arm
of a method = argmin over N of the median W_mid (ties to the smaller N), ratios of medians with an unpaired
10 000-resample percentile bootstrap.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ala_common as AC  # noqa: E402

AN = os.path.join(AC.OUT_ROOT, "analysis")
CLOCKS = ("", "_e2e", "_full")
CLOCK_NAME = {"": "timed", "_e2e": "e2e", "_full": "full"}
CONTRASTS = (("fr", "abf"), ("smc", "abf"), ("smc", "fr"))


def jload(p):
    with open(p) as f:
        return json.load(f)


def records(kind, config):
    out = []
    for p in sorted(glob.glob(os.path.join(AC.OUT_ROOT, kind, config, "s*.json"))):
        r = jload(p)
        if r.get("status") == "complete":
            out.append(r)
    return out


def qinf(x, q):
    """Quantile with +inf entries (censored runs): the order statistic by linear interpolation, inf if it touches one."""
    x = np.sort(np.asarray(x, float))
    if x.size == 0:
        return math.nan
    pos = q / 100.0 * (x.size - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if math.isinf(x[hi]):
        return math.inf if (hi == lo or pos > lo) else float(x[lo])
    return float(x[lo] + (x[hi] - x[lo]) * (pos - lo))


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if math.isinf(x):
        return "not reached"
    return f"{x:.{d}g}"


def hardware(recs):
    """Hardware of a set of records: the distinct (GPU, CPU model, pinned cores, job cores) labels, hosts, GPU UUIDs."""
    hws = [r.get("hardware") or {} for r in recs]
    gpus = sorted({h.get("gpu", "?") for h in hws})
    return dict(gpus=gpus, labels=sorted({AC.hw_label(h) for h in hws}), short=sorted({AC.hw_label(h, True) for h in hws}),
                cpu_models=sorted({h.get("cpu_model", "?") for h in hws}), hosts=sorted({h.get("host", "?") for h in hws}),
                gpu_uuids=sorted({h.get("gpu_uuid", "?") for h in hws}), drivers=sorted({h.get("driver", "?") for h in hws}),
                torch=sorted({h.get("torch", "?") for h in hws}), n_pinned=sorted({h.get("n_pinned_physical_cores") or h.get("n_pinned_cpus", 0) for h in hws}))


def hw_lines(recs, what):
    """Markdown lines stating the hardware; raises if the records mix GPU models (they would not be one study)."""
    h = hardware(recs)
    if len(h["gpus"]) != 1:
        raise SystemExit(f"{what}: records from more than one GPU model: {h['gpus']}")
    if len(h["torch"]) != 1:
        raise SystemExit(f"{what}: records from more than one torch build: {h['torch']}")
    return [f"**Hardware ({what}, from the {len(recs)} records):** " + "; ".join(h["labels"]) +
            f".  Driver {', '.join(h['drivers'])}; torch {', '.join(h['torch'])}; {len(h['hosts'])} GPU node(s), "
            f"{len(h['gpu_uuids'])} distinct A100 card(s).  The engine runs on the GPU; the host process (Python, kernel "
            f"launches, CUDA-graph replay) is pinned to {', '.join(map(str, h['n_pinned']))} CPU core(s).\n"]


def W_of(recs, name, clock=""):
    return np.array([AC.num(r["endpoints"][f"W_{name}{clock}"]) for r in recs], float)


# ------------------------------------------------------------------------------------------------ bench
def bench():
    X = AC.load_config()
    S = AC.spec(X)
    rows = []
    for N in sorted(S["N_ladder"]):
        for m in AC.methods_for(N):
            R = records("bench", f"{m}{N}")
            if not R:
                continue
            c = np.array([r["c_ss_ms_per_step"] for r in R])
            rows.append(dict(N=N, method=m, n=len(R), c_ss_ms=float(np.median(c)), c_ss_min=float(c.min()),
                             c_ss_max=float(c.max()), us_per_walker_step=float(np.median(c)) * 1e3 / N,
                             start_overhead_s=float(np.median([r["start_overhead_s"] for r in R])),
                             graph_capture_s=float(np.median([r["graph_capture_s"] for r in R])),
                             init_wall_s=float(np.median([r["init_wall_s"] for r in R])),
                             peak_cuda_gib=float(np.max([r["peak_cuda_gib"] for r in R])),
                             full_run_s=float(np.median(c)) * 1e-3 * AC.n_steps_for(S, N),
                             hardware=hardware(R)["short"]))
    os.makedirs(AN, exist_ok=True)
    AC.jdump(dict(rows=rows), os.path.join(AN, "bench_summary.json"))
    allR = [r for N in sorted(S["N_ladder"]) for m in AC.methods_for(N) for r in records("bench", f"{m}{N}")]
    L = ["# A100 throughput of the alanine engine (benchmark windows)\n", *hw_lines(allR, "benchmark"),
         f"Steady-state cost per step over the second half of a {S['bench_steps']}-step window, one seed per process "
         "(median over the repeats; min-max in brackets).  'full run' = c_ss x n_steps(N), the wall time the whole "
         "budget would take at that rung.\n",
         "| N | method | hardware | repeats | ms / step | us / walker-step | full run | start overhead (s) | "
         "graph capture (s) | initial ensemble (s) | peak GPU GiB |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        fr = r["full_run_s"]
        frs = f"{fr:.0f} s" if fr < 600 else (f"{fr / 60:.0f} min" if fr < 7200 else f"{fr / 3600:.1f} h")
        L.append(f"| {r['N']} | {AC.LABEL[r['method']]} | {' / '.join(r['hardware'])} | {r['n']} | "
                 f"{r['c_ss_ms']:.3f} [{r['c_ss_min']:.3f}, "
                 f"{r['c_ss_max']:.3f}] | {r['us_per_walker_step']:.2f} | {frs} | {r['start_overhead_s']:.1f} | "
                 f"{r['graph_capture_s']:.1f} | {r['init_wall_s']:.1f} | {r['peak_cuda_gib']:.2f} |")
    with open(os.path.join(AN, "bench_tables.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


# ------------------------------------------------------------------------------------------------ production
def arm_summary(R, S):
    out = dict(n=len(R), n_truncated=int(sum(r["truncated"] for r in R)),
               T_done_ps=float(np.median([r["T_done_ps"] for r in R])),
               wall_total_s=float(np.median([r["wall_total_s"] for r in R])),
               c_ss_ms=float(np.median([r["c_ss_ms_per_step"] for r in R])),
               final_e_F=[float(np.percentile([r["final_e_F"] for r in R], q)) for q in (25, 50, 75)],
               events=float(np.median([r["total_events"] for r in R])),
               start_overhead_s=float(np.median([r["start_overhead_s"] for r in R])),
               init_wall_s=float(np.median([r["init_wall_s"] for r in R])),
               hardware=hardware(R)["short"], hosts=hardware(R)["hosts"])
    for name in AC.THR_NAMES:
        for ck in CLOCKS:
            W = W_of(R, name, ck)
            out[f"W_{name}{ck}"] = [qinf(W, q) for q in (25, 50, 75)]
        out[f"cens_{name}"] = int(np.isinf(W_of(R, name)).sum())
    return out


def prod_arms(kind="prod"):
    S = AC.spec()
    arms = {}
    for N in sorted(S["N_ladder"]):
        for m in AC.methods_for(N):
            R = records(kind, f"{m}{N}")
            if R:
                arms[f"{m}{N}"] = dict(method=m, N=N, T_N_ps=AC.n_steps_for(S, N) * S["dt"], recs=R)
    return S, arms


def best_arm(arms, method, name="mid", clock=""):
    """argmin over N of the median W (censored = inf; ties to the smaller N); None if every arm is censored."""
    best = None
    for a in sorted((a for a in arms.values() if a["method"] == method), key=lambda a: a["N"]):
        med = qinf(W_of(a["recs"], name, clock), 50)
        if math.isfinite(med) and (best is None or med < best[0]):
            best = (med, a["N"])
    return best


def boot_ratio(Wa, Wb, n_boot, seed):
    """median(Wa) / median(Wb), percentile 95 % CI and two-sided bootstrap p for ratio = 1 (unpaired)."""
    rng = np.random.default_rng(seed)
    r0 = qinf(Wa, 50) / qinf(Wb, 50)
    ia = rng.integers(0, len(Wa), (n_boot, len(Wa)))
    ib = rng.integers(0, len(Wb), (n_boot, len(Wb)))
    ma = np.array([qinf(Wa[i], 50) for i in ia])
    mb = np.array([qinf(Wb[i], 50) for i in ib])
    with np.errstate(invalid="ignore", divide="ignore"):
        rr = ma / mb
    rr = np.where(np.isnan(rr), np.inf, rr)
    lo, hi = np.percentile(rr, [2.5, 97.5])
    p = 2 * min(np.mean(rr >= 1), np.mean(rr <= 1))
    return dict(ratio=float(r0), ci=[float(lo), float(hi)], p=float(min(1.0, p)))


def prod(kind="prod"):
    X = AC.load_config()
    S, arms = prod_arms(kind)
    summ = {k: dict(method=a["method"], N=a["N"], T_N_ps=a["T_N_ps"], **arm_summary(a["recs"], S))
            for k, a in arms.items()}
    best = {}
    for name in AC.THR_NAMES:
        for ck in CLOCKS:
            best[f"{name}{ck}"] = {m: best_arm(arms, m, name, ck) for m in AC.METHODS}
    contrasts = {}
    nb, bs = int(X["analysis"]["n_boot"]), int(X["analysis"]["boot_seed"])
    for name in AC.THR_NAMES:
        for ck in CLOCKS:
            for a, b in CONTRASTS:
                ba, bb = best[f"{name}{ck}"][a], best[f"{name}{ck}"][b]
                if ba is None or bb is None:
                    continue
                Wa = W_of(arms[f"{a}{ba[1]}"]["recs"], name, ck)
                Wb = W_of(arms[f"{b}{bb[1]}"]["recs"], name, ck)
                contrasts[f"{a}_vs_{b}/{name}{ck}"] = dict(N_a=ba[1], N_b=bb[1], **boot_ratio(Wa, Wb, nb, bs))
    os.makedirs(AN, exist_ok=True)
    AC.jdump(dict(kind=kind, thresholds=S["thresholds"], arms=summ, best=best, contrasts=contrasts),
             os.path.join(AN, f"{kind}_summary.json"))
    thr = S["thresholds"]
    allR = [r for a in arms.values() for r in a["recs"]]
    hwn = hardware(allR)["short"][0].replace(" + ", ", ") if allR else "?"
    L = [f"# Alanine dipeptide (xi = phi) on one A100: {kind} tables\n", *hw_lines(allR, kind),
         f"Budget B = {S['B']:,} walker-steps (N x T = {S['B'] * S['dt'] / 1000:g} walker-ns), wall cap "
         f"{S['wall_cap_s']:g} s per run.  W = wall seconds from the engine's timed start to persistent accuracy "
         f"(e_F <= threshold at every later save); thresholds loose {thr['loose']}, mid {thr['mid']}, strict "
         f"{thr['strict']} kJ/mol.  Median [25 %, 75 %] over the seeds; a run that never reaches the threshold counts "
         "as infinitely slow.\n",
         "| N | T_N (ps) | method | hardware | seeds | capped runs | simulated per walker (ps) | run wall (s) | "
         "ms / step | final e_F | W_loose | **W_mid** | W_strict | censored (loose / mid / strict) | events |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, a in summ.items():
        w = {n: f"{fmt(a[f'W_{n}'][1])} [{fmt(a[f'W_{n}'][0])}, {fmt(a[f'W_{n}'][2])}]" for n in AC.THR_NAMES}
        L.append(f"| {a['N']} | {a['T_N_ps']:g} | {AC.LABEL[a['method']]} | {' / '.join(a['hardware'])} | {a['n']} | "
                 f"{a['n_truncated']} | "
                 f"{a['T_done_ps']:.4g} | {a['wall_total_s']:.0f} | {a['c_ss_ms']:.2f} | {a['final_e_F'][1]:.3f} | "
                 f"{w['loose']} | **{w['mid']}** | {w['strict']} | {a['cens_loose']} / {a['cens_mid']} / "
                 f"{a['cens_strict']} | {a['events']:.0f} |")
    L += ["", "## Best rung per method (exploratory: chosen and estimated on the same seeds)\n",
          "| threshold | clock | " + " | ".join(AC.LABEL[m] for m in AC.METHODS) + " |", "|---|---|---|---|---|"]
    for name in AC.THR_NAMES:
        for ck in CLOCKS:
            b = best[f"{name}{ck}"]
            L.append(f"| {name} | {CLOCK_NAME[ck]} | " + " | ".join(
                "none" if b[m] is None else f"N = {b[m][1]}, {hwn}: {b[m][0]:.4g} s" for m in AC.METHODS) + " |")
    L += ["", "## Ratios of the best rungs (median W of the first / median W of the second; < 1: the first is faster)\n",
          "| contrast | threshold | clock | rungs | ratio [95 % CI] | bootstrap p |", "|---|---|---|---|---|---|"]
    for k, c in contrasts.items():
        ab, nc = k.split("/")
        a, b = ab.split("_vs_")
        name = nc.split("_")[0]
        ck = nc[len(name):]
        L.append(f"| {AC.LABEL[a]} vs {AC.LABEL[b]} | {name} | {CLOCK_NAME[ck]} | N {c['N_a']} vs N {c['N_b']} "
                 f"(both {hwn}) | "
                 f"{c['ratio']:.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}] | {c['p']:.4f} |")
    with open(os.path.join(AN, f"{kind}_tables.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


# ------------------------------------------------------------------------------------------------ threshold sweep
def sweep():
    S, arms = prod_arms("prod")
    thr = S["thresholds"]
    grid = np.unique(np.concatenate([np.logspace(math.log10(thr["strict"] / 1.25), math.log10(2 * thr["loose"]), 25),
                                     [thr[n] for n in AC.THR_NAMES]]))
    out = dict(thresholds=grid.tolist(), arms={}, best={})
    for k, a in arms.items():
        med = []
        for eps in grid:
            W = []
            for r in a["recs"]:
                i = AC.persistent_index(r["e_F"], float(eps))
                W.append(math.inf if i < 0 else float(r["wall_s_at_save"][i]))
            med.append(qinf(W, 50))
        out["arms"][k] = dict(method=a["method"], N=a["N"], W_median=med)
    for m in AC.METHODS:
        b = []
        for i in range(len(grid)):
            c = [(v["W_median"][i], v["N"]) for v in out["arms"].values() if v["method"] == m
                 and math.isfinite(v["W_median"][i])]
            b.append(min(c) if c else (math.inf, -1))
        out["best"][m] = dict(W=[x[0] for x in b], N=[x[1] for x in b])
    os.makedirs(AN, exist_ok=True)
    AC.jdump(out, os.path.join(AN, "threshold_sweep.json"))
    print(f"threshold sweep: {len(grid)} thresholds, {len(arms)} arms")


if __name__ == "__main__":
    what = sys.argv[1]
    {"bench": bench, "prod": prod, "sweep": sweep, "smoke": lambda: prod("smoke")}[what]()
