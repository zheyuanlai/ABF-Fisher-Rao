"""The analysis fixed in docs/nscc_a100/ALANINE_K16_EXTENSION.md (written before the runs finished).

    python scripts/nscc_a100_alanine_sel/analyze_k16.py
"""
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sel_common as SC  # noqa: E402
from analyze import qinf  # noqa: E402

EXT = os.path.join(SC.ROOT, "results", "nscc_a100_alanine_k16")
HIST = ("abf", "fr", "smc")
METHODS = ("abf", "diffusion", "linear", "fr", "smc")


def load(root, m, K):
    """(seeds, W, steps) of the arm; W recomputed from the saves and checked against the record."""
    out = []
    for p in sorted(glob.glob(os.path.join(root, "prod", f"{m}{K}", "s*.json"))):
        r = json.load(open(p))
        h, e, w = r["hardware"], np.array(r["e_F"], float), np.array(r["wall_s_at_save"], float)
        assert r["status"] == "complete" and h["gpu"] == "NVIDIA A100-SXM4-40GB" and h["torch"] == "2.6.0+cu124"
        assert h["n_pinned_physical_cores"] == 2 and r["job"]["save_every"] == min(4000, 204_800_000 // (200 * K))
        i = SC.AC.persistent_index(e, 0.5)
        W = float(w[i]) if i >= 0 else math.inf
        assert W == float(r["endpoints"]["W_mid"])
        out.append((r["job"]["seed"], W, r["save_step"][i] / 1e3 if i >= 0 else math.inf, r["c_ss_ms_per_step"]))
    return out


def med_rows(X, n):
    """Row medians keeping +inf."""
    X = np.sort(X, axis=1)
    a, b = X[:, (n - 1) // 2], X[:, n // 2]
    return np.where(np.isinf(b), np.where(n % 2, b, np.inf), (a + np.where(np.isinf(b), a, b)) / 2)


def boot(x, rng, n=10_000):
    return med_rows(rng.choice(np.asarray(x, float), (n, len(x))), len(x))


def ci(v):
    v = v[~np.isnan(v)]
    return [qinf(v, q) for q in (2.5, 97.5)]


def main():
    new = {m: load(EXT, m, 16) for m in ("abf", "smc")}
    old = {(m, K): load(SC.HIST_ROOT if m in HIST else SC.OUT_ROOT, m, K) for m in METHODS for K in SC.K_LADDER}
    for m in new:
        assert [s for s, *_ in new[m]] == list(range(662008, 662032)), (m, len(new[m]))
    S = {}
    for m in new:
        for name, R in (("old 8", old[m, 16]), ("new 24", new[m]), ("all 32", old[m, 16] + new[m])):
            W, st = [r[1] for r in R], [r[2] for r in R]
            c = ci(boot(W, np.random.default_rng(20261210)))
            S[f"{m} K16 {name}"] = dict(n=len(R), median=qinf(W, 50), ci=c, q25=qinf(W, 25), q75=qinf(W, 75),
                                        censored=sum(map(math.isinf, W)), median_ksteps=qinf(st, 50),
                                        within_40k_steps=sum(x <= 40 for x in st), ms=float(np.median([r[3] for r in R])))
            x = S[f"{m} K16 {name}"]
            print(f"{m:4s} K=16 {name}: median {x['median']:.1f} s [{c[0]:.0f}, {c[1]:.0f}], IQR {x['q25']:.0f}-{x['q75']:.0f}, "
                  f"censored {x['censored']}/{x['n']}, {x['median_ksteps']:.0f}k steps, <= 40k steps {x['within_40k_steps']}"
                  f"/{x['n']}, {x['ms']:.2f} ms/step")
        print("     new seeds, k steps:", sorted(r[2] for r in new[m]))
    for name in ("old 8", "all 32", "new 24"):
        def w16(m):
            k = "smc" if m == "smc" else "abf"
            if name == "old 8":
                return [r[1] for r in old[m, 16]]
            return [r[1] for r in (new[k] if name == "new 24" else old[k, 16] + new[k])]
        best = {}
        for m in METHODS:
            W = {K: ([r[1] for r in old[m, K]] if K != 16 else w16(m)) for K in SC.K_LADDER}
            b = min((qinf(W[K], 50), K) for K in W)
            best[m] = (b[0], b[1], W[b[1]])
        rng = np.random.default_rng(20261210)
        print(f"best K, K = 16 from {name}:")
        for m in METHODS:
            with np.errstate(invalid="ignore"):
                c = ci(boot(best[m][2], rng) / boot(best["abf"][2], rng))
            S[f"best {m}, K16 {name}"] = dict(K=best[m][1], median=best[m][0], ratio=best[m][0] / best["abf"][0], ci=c)
            print(f"   {m:9s} K = {best[m][1]:4d}  {best[m][0]:6.1f} s  ratio to ABF {best[m][0] / best['abf'][0]:.2f}"
                  + ("" if m == "abf" else f" [{c[0]:.2f}, {c[1]:.2f}]"))
    os.makedirs(os.path.join(EXT, "analysis"), exist_ok=True)
    SC.jdump(S, os.path.join(EXT, "analysis", "k16.json"))


if __name__ == "__main__":
    main()
