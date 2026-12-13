#!/usr/bin/env python3
"""Audit of a campaign stage before its numbers are used (plan section 8; PREREGISTRATION §4, §7).

    python scripts/paper_campaign/audit.py cpu configs/paper_campaign/jobs_pilot.json [more job files] [--freeze C]
    python scripts/paper_campaign/audit.py alanine configs/paper_campaign/alanine_pilot_1d.yaml [--match pilot_phi_]
                                                                                            [--freeze C]
CPU job files: every job has a finished record and output; each benchmark of the stage ran ONE engine (sha256 in
the records) and every recorded commit has the same engine source; seeds complete per cell.
Alanine stage files: every stage has a finished manifest; every run file has the stage's seeds, the expected
horizon, the stage's engine method (not in the hash) and the engine config hash recomputed from the stage file (it
covers every knob at a non-default value, rng_seed and kde_kernel included); the recorded commits do not differ in src/alanine or the two runners (git diff on the login node); the
frozen-bias / init settings are those of the stage file.
--freeze C: every recorded commit must descend from C (production).  Prints AUDIT_PASSED / AUDIT_FAILED.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ENGINES = {"gateway": "src/gateway_ladder_numba.py", "lta": "src/lta_ladder_numba.py", "b2": "src/threewell_numba.py"}
ALA_CODE = ["src/alanine", "scripts/run_alanine_study.py", "scripts/run_alanine_1d_study.py"]


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)


def same_code(commits, paths):
    commits = sorted(c for c in commits if c)
    bad = []
    for c in commits[1:]:
        if git("diff", "--quiet", commits[0], c, "--", *paths).returncode != 0:
            bad.append(c)
    return bad


def descends(commits, freeze):
    return [c for c in commits if c and git("merge-base", "--is-ancestor", freeze, c).returncode != 0]


def audit_cpu(files, freeze):
    problems = []
    jobs = []
    for f in files:
        jobs += json.load(open(f))["jobs"]
    by_bench = {}
    for j in jobs:
        rp = os.path.join(ROOT, j["out"][:-4] + ".json")
        if not (os.path.exists(rp) and os.path.exists(os.path.join(ROOT, j["out"]))):
            problems.append(f"missing output {j['out']}")
            continue
        rec = json.load(open(rp))
        if rec.get("status") != "done":
            problems.append(f"not done {j['out']}: {rec.get('status')}")
            continue
        b = by_bench.setdefault(j["bench"], dict(sha=set(), commits=set(), cells={}))
        b["sha"].add(rec.get("engine_sha256"))
        b["commits"].add(rec.get("git_commit"))
        b.setdefault("bsha", set()).add(rec.get("benchmarks_sha256"))
        if not rec.get("git_commit"):
            problems.append(f"no commit recorded {j['out']}")
        b["cells"].setdefault(os.path.dirname(j["out"]), set()).add(int(j["seed"]))
    for bench, b in by_bench.items():
        if len(b["sha"]) != 1:
            problems.append(f"{bench}: {len(b['sha'])} engine hashes {sorted(map(str, b['sha']))}")
        diff = same_code(b["commits"], [ENGINES[bench], "scripts/paper_campaign/cells.py"])
        if diff:
            problems.append(f"{bench}: engine or cells.py differs between recorded commits ({diff})")
        if len(b["bsha"]) != 1:
            problems.append(f"{bench}: {len(b['bsha'])} benchmarks.json hashes")
        blocks = {}                      # a block = the cells of one output directory (prod/b2 vs prod/b2_leftwell)
        for cell, seeds in b["cells"].items():
            blocks.setdefault(os.path.dirname(cell), []).append(frozenset(seeds))
        for blk, seedsets in sorted(blocks.items()):
            if len(set(seedsets)) != 1:
                problems.append(f"{bench} {blk}: cells of one block do not share one seed set "
                                f"(sizes {sorted({len(s) for s in seedsets})})")
        if freeze:
            nd = descends(b["commits"], freeze)
            if nd:
                problems.append(f"{bench}: commits not descending from the freeze {freeze}: {nd}")
        print(f"{bench}: {sum(len(v) for v in b['cells'].values())} runs in {len(b['cells'])} cells, "
              f"engine {next(iter(b['sha']))[:12] if len(b['sha']) == 1 else 'MIXED'}, commits {sorted(b['commits'])}")
    return problems


def _sim_hash(cfg, spec, two_d):
    """The engine config hash the stage file asks for (every knob at a non-default value is in it)."""
    sys.path.insert(0, os.path.join(ROOT, "src"))
    if two_d:
        from alanine.core2d_ala import AlaSimConfig as Cfg
    else:
        from alanine.core1d_ala import Ala1DSimConfig as Cfg
    base = dict(cfg["base"])
    base.update(spec.get("overrides", {}))
    keys = set(Cfg.__dataclass_fields__)
    return Cfg(**{k: v for k, v in base.items() if k in keys}).config_hash()


def audit_alanine(stage_file, match, freeze):
    import yaml
    cfg = yaml.safe_load(open(stage_file))
    two_d = "cv" not in dict(cfg["base"], **next(iter(cfg["stages"].values())).get("overrides", {}))
    problems, commits = [], set()
    n = 0
    for st, spec in cfg["stages"].items():
        if not st.startswith(match):
            continue
        n += 1
        d = os.path.join(ROOT, cfg["output_root"], st)
        try:
            man = json.load(open(os.path.join(d, "run_manifest.json")))
        except (OSError, ValueError):
            problems.append(f"{st}: no manifest")
            continue
        if not man or not all(e.get("status") in ("ok", "skipped") for e in man):
            problems.append(f"{st}: manifest not all ok")
        steps = dict(cfg["base"], **spec.get("overrides", {}))["n_steps"]
        for e in man:
            p = os.path.join(ROOT, e["path"]) if not os.path.isabs(e["path"]) else e["path"]
            try:
                z = np.load(p, allow_pickle=True)
                meta = json.loads(str(z["meta"]))
            except (OSError, KeyError, ValueError) as ex:
                problems.append(f"{st}: unreadable {p}: {ex}")
                continue
            if [int(s) for s in z["seeds"]] != [int(s) for s in spec["seeds"]]:
                problems.append(f"{st}: seeds differ from the stage file")
            if int(meta["n_steps"]) != int(steps) or int(np.asarray(z["steps"])[-1]) != int(steps):
                problems.append(f"{st}: horizon {np.asarray(z['steps'])[-1]} != {steps}")
            if meta.get("method") not in spec.get("methods", []):
                problems.append(f"{st}: engine method {meta.get('method')} not in the stage's {spec.get('methods')}")
            if meta.get("config_hash") != _sim_hash(cfg, spec, two_d):
                problems.append(f"{st}: config hash {meta.get('config_hash')} != the stage file's "
                                f"{_sim_hash(cfg, spec, two_d)}")
            c = (meta.get("git") or {}).get("commit", "")
            if not c:
                problems.append(f"{st}: no commit recorded")
            commits.add(c)
            for k, v in spec.get("overrides", {}).items():
                if k in meta and meta[k] != v and not (isinstance(v, float) and abs(float(meta[k]) - v) < 1e-12):
                    problems.append(f"{st}: {k} = {meta[k]} in the run, {v} in the stage file")
    diff = same_code(commits, ALA_CODE)
    if diff:
        problems.append(f"alanine code differs between recorded commits ({diff})")
    if freeze:
        nd = descends(commits, freeze)
        if nd:
            problems.append(f"commits not descending from the freeze {freeze}: {nd}")
    print(f"{os.path.basename(stage_file)} [{match}]: {n} stages, commits {sorted(commits)}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("cpu", "alanine"))
    ap.add_argument("files", nargs="+")
    ap.add_argument("--match", default="")
    ap.add_argument("--freeze", default=None)
    a = ap.parse_args()
    if a.kind == "cpu":
        problems = audit_cpu(a.files, a.freeze)
    else:
        problems = []
        for f in a.files:
            problems += audit_alanine(f, a.match, a.freeze)
    for p in problems[:50]:
        print("  *", p)
    if len(problems) > 50:
        print(f"  ... {len(problems) - 50} more")
    print("AUDIT_PASSED" if not problems else f"AUDIT_FAILED ({len(problems)} problems)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
