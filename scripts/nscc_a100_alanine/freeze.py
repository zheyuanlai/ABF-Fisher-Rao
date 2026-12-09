"""sha256 manifest of the frozen design of the NSCC A100 alanine study (results/nscc_a100_alanine/freeze/design.json).

    python scripts/nscc_a100_alanine/freeze.py write     # on the login node, after the preregistration is final
    python scripts/nscc_a100_alanine/freeze.py check     # at the start of every production job; exit 3 on a change
"""
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ala_common as AC  # noqa: E402

FILES = AC.ENGINE_SOURCES + (
    "configs/nscc_a100_alanine/campaign.json", "configs/alanine_smc_wfr/alanine_smc_wfr.yaml",
    "docs/nscc_a100/ALANINE_PREREGISTRATION.md", "scripts/run_alanine_study.py",
    "scripts/nscc_a100_alanine/ala_common.py", "scripts/nscc_a100_alanine/child.py",
    "scripts/nscc_a100_alanine/runner.py", "scripts/nscc_a100_alanine/plan.py",
    "scripts/nscc_a100_alanine/analyze.py", "scripts/nscc_a100_alanine/tasks/stage.sh",
    "scripts/nscc_a100_alanine/pbs/gpu_task.pbs", "scripts/nscc_a100_alanine/env.sh",
    "deliverables/UROPS_2026_Alanine_CV/data/reference/reference_F2_kJ.csv", "results/alanine/reference/meta.json")
OUT = os.path.join(AC.OUT_ROOT, "freeze", "design.json")


def manifest():
    return {p: hashlib.sha256(open(os.path.join(AC.ROOT, p), "rb").read()).hexdigest() for p in FILES}


def main():
    """write [NAME]: a new manifest (design.json, or NAME.json for a dated amendment); check: against the newest."""
    import glob
    d = os.path.dirname(OUT)
    if sys.argv[1] == "write":
        out = os.path.join(d, (sys.argv[2] if len(sys.argv) > 2 else "design") + ".json")
        if os.path.exists(out):
            raise SystemExit(f"{out} exists: already frozen")
        os.makedirs(d, exist_ok=True)
        AC.jdump(dict(frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), engine_cfg=AC.engine_base(),
                      engine_cfg_digest=AC.engine_cfg_digest(), files=manifest()), out)
        print("wrote", out)
    else:
        newest = max(glob.glob(os.path.join(d, "*.json")), key=lambda p: json.load(open(p))["frozen_utc"])
        old = json.load(open(newest))["files"]
        bad = [p for p, h in manifest().items() if old.get(p) != h]
        if bad:
            print("FREEZE CHECK FAILED:", bad)
            sys.exit(3)
        print(f"freeze check ok ({len(old)} files, {os.path.basename(newest)})")


if __name__ == "__main__":
    main()
