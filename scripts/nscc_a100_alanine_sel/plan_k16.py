"""Job list of the K = 16 seed extension: ABF and SMC, seeds 662008-662031 (docs/nscc_a100/ALANINE_K16_EXTENSION.md).

    ALA_OUT_ROOT=$PWD/results/nscc_a100_alanine_k16 python scripts/nscc_a100_alanine_sel/plan_k16.py

The runs use scripts/nscc_a100_alanine/{runner,child,ala_common}.py unchanged (no ALA_COMMON layer); only the output
root and the seeds differ from the original study.  Each seed's initial ensemble is built once, by the original
procedure, before its two runs; the order of the two methods is random within a seed.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "nscc_a100_alanine"))
import ala_common as AC  # noqa: E402

K, SEEDS, ORDER_SEED = 16, range(662008, 662032), 20270102
HIST = os.path.join(AC.ROOT, "results", "nscc_a100_alanine")


def main():
    if os.path.basename(AC.OUT_ROOT.rstrip("/")) != "nscc_a100_alanine_k16":
        raise SystemExit("set ALA_OUT_ROOT to results/nscc_a100_alanine_k16")
    jobs = []
    for s in SEEDS:
        jobs.append(dict(kind="init", N=K, seed=s))
        ms = ["abf", "smc"]
        jobs += [AC.make_job("prod", ms[i], K, s) for i in np.random.default_rng(ORDER_SEED + s).permutation(2)]
    runs = [j for j in jobs if j["kind"] == "prod"]
    assert len(runs) == 48 and len({AC.job_key(j) for j in runs}) == 48
    for j in runs:
        h = json.load(open(os.path.join(HIST, "prod", j["config"], "s662000.json")))["job"]
        assert {k: v for k, v in h.items() if k != "seed"} == {k: v for k, v in j.items() if k != "seed"}
        assert not os.path.exists(os.path.join(HIST, "init", f"N{K}", f"s{j['seed']}.npz"))
    d = os.path.join(AC.OUT_ROOT, "jobs")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "prod.jsonl"), "w") as fh:
        fh.writelines(json.dumps(j) + "\n" for j in jobs)
    print(f"{d}/prod.jsonl: {len(runs)} runs + {len(jobs) - len(runs)} initial ensembles")


if __name__ == "__main__":
    main()
