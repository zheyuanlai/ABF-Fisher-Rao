"""Gate between the smoke and production (exit 1 on any failure).  At K = 16 the event cap floor(0.05 K) is 0, so both
arms must follow the historical ABF trajectory of the same seed save for save; at K = 2048 / 4096 they must act, and the
step cost must be that of the historical records."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sel_common as SC  # noqa: E402

bad = []
for K in (16, 2048, 4096):
    H = [json.load(open(os.path.join(SC.HIST_ROOT, "prod", f"{m}{K}", f"s{s}.json")))
         for m in ("abf", "fr", "smc") for s in SC.SEEDS]
    ms = np.array([h["c_ss_ms_per_step"] for h in H])
    h0 = H[0]
    for a in SC.ARMS:
        r = json.load(open(SC.job_paths(SC.make_job(a, K, 662000, kind="smoke", cap=60.0), SC.OUT_ROOT)["json"]))
        hw, n = r["hardware"], min(len(r["e_F"]), len(h0["e_F"]))
        de = float(np.abs(np.array(r["e_F"][:n]) - np.array(h0["e_F"][:n])).max())
        ck = dict(events=(r["total_events"] == 0) if K == 16 else (r["total_events"] > 0),
                  trajectory=de < 1e-3 if K == 16 else True,
                  cost=ms.min() * 0.85 < r["c_ss_ms_per_step"] < ms.max() * 1.15,
                  clock=abs(r["start_overhead_s"]) < 60 and r["wall_s_at_save"][0] >= 0,
                  gpu=hw["gpu"] == h0["hardware"]["gpu"], torch=hw["torch"] == h0["hardware"]["torch"],
                  cpu=hw["cpu_model"] == h0["hardware"]["cpu_model"], cores=hw["n_pinned_physical_cores"] == 2,
                  saves=r["save_step"][:n] == h0["save_step"][:n])
        bad += [f"{a}{K}:{k}" for k, v in ck.items() if not v]
        print(f"{a}{K}: saves {n} events {r['total_events']} max|de_F| vs ABF {de:.2e} ms/step "
              f"{r['c_ss_ms_per_step']:.3f} (historical {ms.min():.3f}-{ms.max():.3f}, median {np.median(ms):.3f}) "
              f"overhead {r['start_overhead_s']:.1f} s (hist {h0['start_overhead_s']:.1f}) driver {hw.get('driver')} "
              f"(hist {h0['hardware'].get('driver')}) {'FAIL' if any(not v for v in ck.values()) else 'ok'}")
print("SMOKE_FAILED " + " ".join(bad) if bad else "SMOKE_PASSED")
sys.exit(bool(bad))
