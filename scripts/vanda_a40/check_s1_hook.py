"""Check of the gateway S1 save-clock hook fix (amendment 1 of docs/vanda_a40/PREREGISTRATION.md).

scripts/mechanism/parallel_benchmark.py splits the gateway serial kernel _advance at the save steps to stamp the
wall clock.  The LRS commit 46986e4d inserted two parameters into _advance after is_fr, so the old positional hook
crashed on every gateway FR S1 run (ABF went through it unchanged).  The fixed hook finds its arguments by name.  This
script checks, bitwise, on long runs with many FR events and 40 save splits:
  (1) current engine through the fixed hook == current engine plain run_arm;
  (2) current engine == the NSCC-freeze engine (git a8173fef, the commit of results/nscc_a100/freeze/selection.json)
      for 'abf' and 'fr'.
    python scripts/vanda_a40/check_s1_hook.py        # prints HOOKCHECK PASS / FAIL
"""
import atexit
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
NSCC_COMMIT = "a8173fef"
for p in ("src", "scripts/mechanism", "scripts/final_campaign", "scripts/hybrid_short_T"):
    sys.path.insert(0, os.path.join(ROOT, p))
TMP = tempfile.mkdtemp(prefix="s1hook_")
atexit.register(shutil.rmtree, TMP, True)
with open(os.path.join(TMP, "gateway_ladder_numba_nscc.py"), "w") as f:
    f.write(subprocess.run(["git", "-C", ROOT, "show", f"{NSCC_COMMIT}:src/gateway_ladder_numba.py"],
                           capture_output=True, text=True, check=True).stdout)
os.environ["NUMBA_CACHE_DIR"] = os.path.join(TMP, "numba")     # set before numba is imported
sys.path.insert(0, TMP)
import hst_common as H  # noqa: E402
import parallel_benchmark as PB  # noqa: E402
import gateway_ladder_numba as E  # noqa: E402
import gateway_ladder_numba_nscc as O  # noqa: E402

CFG = dict(H.system_spec("gateway")["engine_cfg"])
CASES = (("fr", 64, 1200000), ("fr", 512, 150000), ("fr", 2, 6000000), ("fr", 2048, 40000), ("abf", 16, 1000000))


def arrays(res, pre=""):
    out = {}
    for k, v in res.items():
        if isinstance(v, dict):
            out.update(arrays(v, pre + k + "."))
        elif isinstance(v, np.ndarray) and v.dtype.kind in "fiub":
            out[pre + k] = v
    return out


def compare(a, b):
    A, B = arrays(a), arrays(b)
    keys = sorted(set(A) & set(B))
    bad = [k for k in keys if A[k].shape != B[k].shape or not np.array_equal(A[k], B[k], equal_nan=True)]
    return len(keys), bad, sorted(set(A) ^ set(B))


def main():
    ok = True
    for method, N, n in CASES:
        saves = np.unique(np.linspace(0, n, 41).astype(np.int64)[1:])
        plain = E.run_arm(CFG, method, N, 777, n, saves, diagnostics=False)
        clock = PB.SaveClock(saves)
        with PB.gateway_numba_clock(E, clock):
            clock.start()
            hooked = E.run_arm(CFG, method, N, 777, n, saves, diagnostics=False)
        old = O.run_arm(CFG, method, N, 777, n, saves, diagnostics=False)
        n1, bad1, x1 = compare(plain, hooked)
        n2, bad2, x2 = compare(plain, old)
        stamped = int(np.isfinite(clock.wall).sum())
        good = not bad1 and not bad2 and not x1 and not x2 and n1 > 0 and n2 > 0 and stamped == saves.size
        ok &= good
        print(f"{method} N={N} n_steps={n}: hooked==plain {not bad1} ({n1} arrays), stamps {stamped}/{saves.size}; "
              f"current==NSCC-freeze {not bad2} ({n2} arrays); FR events {int(plain['fr_opp_event_cum'][-1])} of "
              f"{int(plain['fr_opp_cum'][-1])} opportunities, deaths {int(plain['fr_deaths_cum'][-1])}"
              f"{'' if good else f'  BAD {bad1} {bad2} {x1} {x2}'}", flush=True)
    print("HOOKCHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
