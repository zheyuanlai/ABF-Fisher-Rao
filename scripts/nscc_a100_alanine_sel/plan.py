"""Job lists: `plan.py prod` (the 128 production runs, checked) and `plan.py smoke` (60 s runs, separate root)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sel_common as SC  # noqa: E402

SPEC = {"diffusion": dict(fr_rate=0.05, kde_bandwidth=0.67, laplacian_scale=1.2376321529231926, kde_kernel="images"),
        "linear": dict(fr_rate=0.06188160764615963, kde_bandwidth=0.67, kde_kernel="images")}
COMMON = dict(fr_every=500, fr_start_steps=0, score_clip=2.0, max_event_fraction=0.05, abf_warmup_steps=5000,
              init_equil_ps=20.0, dt=0.001, n_grid=97, temperature=300.0, cv="phi")


def check(jobs):
    B = 204_800_000
    assert len(jobs) == 128 and len({SC.job_key(j) for j in jobs}) == 128
    assert {(j["method"], j["N"], j["seed"]) for j in jobs} == {(a, K, s) for a in SC.ARMS for K in SC.K_LADDER
                                                                for s in SC.SEEDS}
    for j in jobs:
        assert j["N"] * j["n_steps"] == B and j["save_every"] == min(4000, B // (200 * j["N"]))
        assert j["wall_cap_s"] == 900 and os.path.exists(SC.init_path(j["N"], j["seed"])), j
        h = json.load(open(os.path.join(SC.HIST_ROOT, "prod", f"abf{j['N']}", f"s{j['seed']}.json")))["job"]
        assert all(h[k] == j[k] for k in ("n_steps", "save_every", "wall_cap_s", "seed", "N"))
    hist = SC._hist_engine_base()
    for a in SC.ARMS:
        b = SC.engine_base(a)
        assert SC.arm_knobs(a) == SPEC[a], (a, SC.arm_knobs(a))
        assert all(b[k] == v for k, v in COMMON.items())
        assert {k for k in b if b[k] != hist.get(k)} <= set(SPEC[a])      # nothing but the arm's own knobs differs


def main():
    d = os.path.join(SC.OUT_ROOT, "jobs")
    os.makedirs(d, exist_ok=True)
    if sys.argv[1] == "prod":
        jobs = []
        for s in SC.SEEDS:
            arms = [(K, a) for K in SC.K_LADDER for a in SC.ARMS]
            jobs += [SC.make_job(arms[i][1], arms[i][0], s)
                     for i in np.random.default_rng(SC.ORDER_SEED + s).permutation(len(arms))]
        check(jobs)
    else:
        jobs = [SC.make_job(a, K, 662000, kind="smoke", cap=60.0) for K in (16, 2048, 4096) for a in SC.ARMS]
    p = os.path.join(d, sys.argv[1] + ".jsonl")
    with open(p, "w") as fh:
        fh.writelines(json.dumps(j) + "\n" for j in jobs)
    print(f"{p}: {len(jobs)} jobs")


if __name__ == "__main__":
    main()
