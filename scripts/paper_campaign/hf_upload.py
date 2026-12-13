#!/usr/bin/env python3
"""Off-site copy of the paper campaign's raw results (scratch is purged) in a PRIVATE Hugging Face dataset repo.

    python scripts/paper_campaign/hf_upload.py manifest --label L          # sizes + sha256 -> raw_manifest/L.jsonl
    python scripts/paper_campaign/hf_upload.py upload --repo USER/NAME --label L
    python scripts/paper_campaign/hf_upload.py verify --repo USER/NAME --label L

Run in the env of scripts/paper_campaign/nscc/setup_hfup_env.sh, in a CPU job (scripts/paper_campaign/nscc/tasks/
hf_upload.sh), not on the login node.  The repo mirrors results/paper_campaign/<set>/... with paths unchanged; files
are uploaded byte for byte (no recompression), so the sha256 in the manifest is the one the run records refer to.
The manifest (results/paper_campaign/raw_manifest/<label>.jsonl) is committed to git: it is how a later session
knows what the Hub holds.  The token is read from HF_TOKEN_PATH (default ~/.cache/huggingface/token), which the user
writes in their own terminal; this script never prints it.  `upload` refuses a repo that is not private.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
BASE = os.path.join(ROOT, "results", "paper_campaign")
SETS = ("alanine", "pilot", "prod", "smoke", "wallclock", "validation")
EXCLUDE = ("*/claims/*", "*/.stale_*", "*/__pycache__/*", "*.pyc", "*/.cache/*", "raw_manifest/*")
MANIFEST_DIR = os.path.join(BASE, "raw_manifest")


def excluded(rel):
    return any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch("x/" + rel, p) for p in EXCLUDE)


def walk(sets, extra=()):
    for s in sets:
        top = os.path.join(BASE, s)
        for d, dirs, files in os.walk(top):
            dirs[:] = sorted(x for x in dirs if not excluded(os.path.relpath(os.path.join(d, x), BASE) + "/x"))
            for f in sorted(files):
                rel = os.path.relpath(os.path.join(d, f), BASE)
                if (not excluded(rel) and not any(fnmatch.fnmatch(rel, p) for p in extra)
                        and os.path.isfile(os.path.join(d, f))):
                    yield rel


def sha256(path, bs=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bs)
            if not b:
                return h.hexdigest()
            h.update(b)


def git_head():
    """HEAD commit read from .git (compute nodes have no git binary)."""
    try:
        h = open(os.path.join(ROOT, ".git", "HEAD")).read().strip()
        if h.startswith("ref: "):
            ref = h[5:]
            p = os.path.join(ROOT, ".git", ref)
            if os.path.exists(p):
                return open(p).read().strip()
            for line in open(os.path.join(ROOT, ".git", "packed-refs")):
                if line.rstrip().endswith(" " + ref):
                    return line.split()[0]
        return h
    except OSError:
        return None


def manifest_path(label):
    return os.path.join(MANIFEST_DIR, f"{label}.jsonl")


def cmd_manifest(a):
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    t0, n, tot = time.time(), 0, 0
    out = manifest_path(a.label)
    with open(out + ".tmp", "w") as f:
        for rel in walk(a.sets, a.exclude):
            p = os.path.join(BASE, rel)
            st = os.stat(p)
            f.write(json.dumps(dict(path=rel, size=st.st_size, sha256=sha256(p)), sort_keys=True) + "\n")
            n += 1
            tot += st.st_size
    os.replace(out + ".tmp", out)
    head = git_head()
    with open(manifest_path(a.label)[:-6] + ".meta.json", "w") as f:
        json.dump(dict(label=a.label, sets=a.sets, exclude=list(EXCLUDE) + list(a.exclude), files=n, bytes=tot,
                       git_commit=head, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), f, indent=1)
        f.write("\n")
    print(f"manifest {os.path.relpath(out, ROOT)}: {n} files, {tot / 1e9:.3f} GB, {time.time() - t0:.0f} s")


def load_manifest(label):
    with open(manifest_path(label)) as f:
        return [json.loads(l) for l in f if l.strip()]


def api():
    from huggingface_hub import HfApi
    tp = os.environ.get("HF_TOKEN_PATH") or os.path.expanduser("~/.cache/huggingface/token")
    if not os.path.isfile(tp):
        raise SystemExit(f"no token file at {tp}: the user stores it there in their own terminal")
    with open(tp) as f:
        tok = f.read().strip()
    return HfApi(token=tok)


def cmd_upload(a):
    A = api()
    info = A.repo_info(a.repo, repo_type="dataset")
    if not getattr(info, "private", False):
        raise SystemExit(f"{a.repo} is not private: refusing to upload unpublished results")
    man = load_manifest(a.label)
    t0 = time.time()
    esc = lambda p: "".join("[" + c + "]" if c in "[]*?" else c for c in p)   # exact-path fnmatch patterns
    ci = A.upload_folder(repo_id=a.repo, repo_type="dataset", folder_path=BASE,
                         allow_patterns=[esc(m["path"]) for m in man]
                         + [f"raw_manifest/{a.label}.jsonl", f"raw_manifest/{a.label}.meta.json"],
                         commit_message=f"paper campaign raw results, manifest {a.label} ({len(man)} files)")
    print(f"uploaded {len(man)} files of manifest {a.label} to dataset {a.repo} in {time.time() - t0:.0f} s: {ci}")


def cmd_verify(a):
    A = api()
    man = load_manifest(a.label)
    remote = {}
    for s in sorted({m["path"].split("/", 1)[0] for m in man}):
        for e in A.list_repo_tree(a.repo, path_in_repo=s, recursive=True, expand=True, repo_type="dataset"):
            if hasattr(e, "size"):
                lfs = getattr(e, "lfs", None)
                sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
                remote[e.path] = (e.size, sha)
    missing = [m["path"] for m in man if m["path"] not in remote]
    badsize = [m["path"] for m in man if m["path"] in remote and remote[m["path"]][0] != m["size"]]
    badsha = [m["path"] for m in man if m["path"] in remote and remote[m["path"]][1]
              and remote[m["path"]][1] != m["sha256"]]
    nsha = sum(1 for m in man if m["path"] in remote and remote[m["path"]][1])
    print(f"verify {a.label} on {a.repo}: {len(man)} files, missing {len(missing)}, size mismatch {len(badsize)}, "
          f"sha256 checked {nsha} mismatch {len(badsha)}")
    for p in (missing + badsize + badsha)[:20]:
        print("  ", p)
    ok = not (missing or badsize or badsha)
    print("HF_VERIFY_PASSED" if ok else "HF_VERIFY_FAILED")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("manifest")
    m.add_argument("--label", required=True)
    m.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    m.add_argument("--exclude", nargs="*", default=[], help="extra fnmatch patterns on paths relative to "
                   "results/paper_campaign, e.g. 'alanine/prod_*' while production still writes there")
    for name in ("upload", "verify"):
        p = sp.add_parser(name)
        p.add_argument("--repo", required=True)
        p.add_argument("--label", required=True)
    a = ap.parse_args(argv)
    return {"manifest": cmd_manifest, "upload": cmd_upload, "verify": cmd_verify}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
