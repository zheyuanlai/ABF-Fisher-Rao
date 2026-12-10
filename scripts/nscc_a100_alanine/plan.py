"""Job lists of the NSCC A100 alanine study (results/nscc_a100_alanine/jobs/*.jsonl).

    python scripts/nscc_a100_alanine/plan.py smoke     # development: N = 64 and 2048, three methods, 60 s cap, seed 1
    python scripts/nscc_a100_alanine/plan.py probe     # development: one benchmark window per (method, N), seed 0
    python scripts/nscc_a100_alanine/plan.py bench     # benchmark: bench_repeats windows per (method, N)
    python scripts/nscc_a100_alanine/plan.py prod      # production: every rung, every method, the production seeds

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
    tmp = p + f".tmp{os.getpid()}"            # atomic: several PBS jobs (re)write the same deterministic list
    with open(tmp, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    os.replace(tmp, p)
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
    if what == "smoke":
        jobs = []
        for N in (64, 2048):
            for m in AC.methods_for(N):
                j = AC.make_job("prod", m, N, 1, cfg=X)
                j.update(kind="smoke", wall_cap_s=60.0)
                jobs.append(j)
        write("smoke", with_init(jobs))
    elif what == "probe":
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
        write("prod", with_init(jobs))
    else:
        raise SystemExit(f"unknown list {what!r}")


if __name__ == "__main__":
    main()
