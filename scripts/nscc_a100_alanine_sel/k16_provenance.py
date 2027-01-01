"""Where a 160 s ABF median at K = 16 can come from: median W (e_F <= 0.5 kJ/mol, persistent) per K of every alanine
xi = phi wall-clock campaign on disk, recomputed from its records.  Read only.

    python scripts/nscc_a100_alanine_sel/k16_provenance.py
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

R = os.path.join(SC.ROOT, "results")
SETS = (("A100 study, 8 seeds 662000-07", "nscc_a100_alanine/prod/{m}{K}", ("abf", "fr", "smc")),
        ("A40 study (Vanda), 8 seeds 652000-07", "vanda_a40_alanine/prod/{m}{K}", ("abf", "fr", "smc")),
        ("paper campaign pilot, 4 seeds 9940200-03", "paper_campaign/wallclock/alanine/pilot/{m}_N{K}",
         ("abf", "fr", "smc")),
        ("paper campaign confirmation, 16 seeds 9940300-15", "paper_campaign/wallclock/alanine/confirm/{m}_N{K}_*",
         ("abf",)))
for name, pat, ms in SETS:
    print(name)
    for m in ms:
        row = []
        for K in SC.K_LADDER:
            W, ms_, st = [], [], []
            for p in sorted(glob.glob(os.path.join(R, pat.format(m=m, K=K), "s*[0-9].json"))):
                if "attempt" in p:
                    continue
                r = json.load(open(p))
                e, w = r["e_F"], r["wall_s_at_save"]
                i = SC.AC.persistent_index(np.array(e, float), 0.5)
                W.append(float(w[i]) if i >= 0 else math.inf)
                st.append(r["save_step"][i] / 1e3 if i >= 0 else math.inf)
                ms_.append(r["c_ss_ms_per_step"])
            if W:
                row.append(f"K{K}: {qinf(W, 50):.1f} s ({qinf(st, 50):.0f}k steps x {np.median(ms_):.2f} ms, n {len(W)})")
        print(f"  {m:4s} " + "; ".join(row))
