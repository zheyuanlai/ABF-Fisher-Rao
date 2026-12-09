"""Job lists of the Vanda A40 alanine study (results/vanda_a40_alanine/jobs/*.jsonl).

    python scripts/vanda_a40_alanine/plan.py probe     # development: one benchmark window per (method, N), seed 0
    python scripts/vanda_a40_alanine/plan.py bench     # benchmark: bench_repeats windows per (method, N)
    python scripts/vanda_a40_alanine/plan.py prod      # production: every rung, every method, the production seeds

Each list is preceded by the 'init' jobs of the (N, seed) pairs it needs.  Production is seed-major; within a seed
the (N, method) arms are permuted by default_rng(order_seed + seed), as in the gateway / LTA study.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ala_common as AC  # noqa: E402


def write(name, jobs):
    d = os.path.join(AC.OUT_ROOT, "jobs")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name + ".jsonl")
    with open(p, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"{p}: {len(jobs)} jobs")


def with_init(jobs):
    seen, out = set(), []
    for j in jobs:
        k = (j["N"], j["seed"])
        if k not in seen:
            seen.add(k)
            out.append(dict(kind="init", N=j["N"], seed=j["seed"]))
        out.append(j)
    return out


def main():
    what = sys.argv[1]
    X = AC.load_config()
    S = AC.spec(X)
    Ns = sorted(S["N_ladder"])
    if what == "probe":
        Ns = sorted(set(Ns) | set(X.get("probe_extra_N", [])))
        jobs = [AC.make_job("bench", m, N, 0, r=0, cfg=X) for N in Ns for m in AC.methods_for(N)]
        write("probe", with_init(jobs))
    elif what == "bench":
        seeds = X["bench"]["seeds"]
        jobs = [AC.make_job("bench", m, N, seeds[r], r=r, cfg=X)
                for r in range(len(seeds)) for N in Ns for m in AC.methods_for(N)]
        write("bench", with_init(jobs))
    elif what == "prod":
        lo, hi = X["production"]["seeds"]
        jobs = []
        for seed in range(lo, hi + 1):
            arms = [(N, m) for N in Ns for m in AC.methods_for(N)]
            perm = np.random.default_rng(int(X["production"]["order_seed"]) + seed).permutation(len(arms))
            jobs += [AC.make_job("prod", arms[i][1], arms[i][0], seed, cfg=X) for i in perm]
        cap = int(X.get("amendment_1", {}).get("max_save_steps", 0))      # Amendment 1: finer saves at small N
        for j in jobs:
            if cap and j["save_every"] > cap:
                j["save_every"] = cap
        write("prod", with_init(jobs))
    else:
        raise SystemExit(f"unknown list {what!r}")


if __name__ == "__main__":
    main()
