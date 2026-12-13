#!/usr/bin/env python3
"""Alanine mean-force references of the paper campaign (plan section 2; stages ref_phi, ref_psi, ref_2d, sign_2d_* of
configs/paper_campaign/alanine_{1d,2d}.yaml), from the windowed ABF accumulators of the frozen-bias runs.

Reference: pooled over seeds and the window [t0, t1] (default [10, 100] ps), the mean force in every bin is
sum(delta fs) / sum(delta cs), delta = accumulator(t1) - accumulator(t0) (2-D: both components).  A xi-only bias does
not change the conditional mean of the instantaneous force, so the estimate is method-neutral.  Standard errors from
the seed-to-seed spread of the per-seed bin means (count-weighted).

Acceptance (written in make_alanine.py before the runs):
  halves     the two half-windows agree: RMS over bins (with >= MIN_COUNT samples in both halves) of
             z = (m1 - m2) / sqrt(se1^2 + se2^2) is below 1.5, per component;
  hidden     (psi only) the hidden phi > 0 walker fraction is flat: |mean(second half) - mean(first half)| below
             3 x its seed-to-seed standard error;
  clip       the force-clip fraction of every run is 0;
  sign       sign_2d_frozen vs sign_2d_zero (common start): the frozen run's KL of the walker marginal from uniform,
             averaged over the saves in [5, 10] ps, is below the zero field's in the median over seeds.
Outputs results/paper_campaign/alanine/reference/{mean_force_ref.npz, summary.json}.  Login node (reads npz only).

    python scripts/paper_campaign/alanine_reference.py [--root results/paper_campaign/alanine] [--window 10 100]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MIN_COUNT = 1000.0


def _load(stage_dir):
    f = sorted(glob.glob(os.path.join(stage_dir, "raw", "*.npz")))
    if len(f) != 1:
        raise SystemExit(f"{stage_dir}: expected one run file, found {len(f)}")
    d = np.load(f[0], allow_pickle=True)
    return d, json.loads(str(d["meta"])), f[0]


def _idx(t, x):
    k = int(np.argmin(np.abs(t - x)))
    if abs(t[k] - x) > 1e-6:
        raise SystemExit(f"no save at t = {x} ps")
    return k


def _window(fs, cs, a, b):
    """Per-seed and pooled bin means over saves a..b; fs (S, R, ..., [C]) sums, cs (S, R, ...) counts."""
    dfs, dcs = fs[b].astype(float) - fs[a].astype(float), cs[b].astype(float) - cs[a].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        per = dfs / dcs[..., None]                               # (R, ..., C)
        pooled = dfs.sum(0) / dcs.sum(0)[..., None]
    w = dcs / np.maximum(dcs.sum(0, keepdims=True), 1e-300)      # count weights per seed
    R = dcs.shape[0]
    dev = np.where(np.isfinite(per), per - pooled[None], 0.0)
    var = (w[..., None] * dev ** 2).sum(0) * R / max(R - 1, 1)   # weighted spread of seed means
    se = np.sqrt(var / R)
    return pooled, se, dcs.sum(0), per


def _halves(fs, cs, a, b, m):
    p1, s1, c1, _ = _window(fs, cs, a, m)
    p2, s2, c2, _ = _window(fs, cs, m, b)
    ok = (c1 >= MIN_COUNT) & (c2 >= MIN_COUNT)
    z = (p1 - p2) / np.sqrt(s1 ** 2 + s2 ** 2)
    rms = [float(np.sqrt(np.mean(z[..., c][ok] ** 2))) for c in range(z.shape[-1])]
    return rms, int(ok.sum())


def one_d(root, cv, t0, t1):
    d, meta, path = _load(os.path.join(root, f"ref_{cv}"))
    t = np.asarray(d["times"], float)
    a, b = _idx(t, t0), _idx(t, t1)
    m = a + (b - a) // 2                                          # the save at (or just before) the midpoint
    fs = np.asarray(d["acc_fs"])[..., None]                       # (S, R, n, 1)
    cs = np.asarray(d["acc_cs"])
    pooled, se, cnt, _ = _window(fs, cs, a, b)
    rms, nb = _halves(fs, cs, a, b, m)
    rec = dict(stage=f"ref_{cv}", path=os.path.relpath(path, ROOT), seeds=len(meta["seeds"]), window_ps=[t[a], t[b]],
               clip_fraction=float(meta["clip_fraction"]), halves_rms_z=rms, halves_bins=nb,
               min_count=float(cnt.min()), git=meta.get("git"), config_hash=meta.get("config_hash"))
    rec["pass_halves"] = all(r < 1.5 for r in rms)
    rec["pass_clip"] = rec["clip_fraction"] == 0.0
    if cv == "psi":
        jh = np.asarray(d["joint_hist"], float)                    # (S, R, n_phi, n_psi)
        n = jh.shape[-2]
        pos = (-np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n) > 0
        frac = jh[:, :, pos, :].sum((-1, -2)) / jh.sum((-1, -2))   # (S, R)
        h1, h2 = frac[a:m + 1].mean(0), frac[m:b + 1].mean(0)      # per seed
        diff = h2 - h1
        se_d = diff.std(ddof=1) / np.sqrt(diff.size)
        rec.update(hidden_phi_pos_first=float(h1.mean()), hidden_phi_pos_second=float(h2.mean()),
                   hidden_diff=float(diff.mean()), hidden_diff_se=float(se_d),
                   pass_hidden=bool(abs(diff.mean()) < 3 * se_d))
    rec["accepted"] = all(v for k, v in rec.items() if k.startswith("pass_"))
    return rec, dict(mean_force=pooled[..., 0], se=se[..., 0], counts=cnt, grid=np.asarray(d["grid"]))


def two_d(root, t0, t1):
    d, meta, path = _load(os.path.join(root, "ref_2d"))
    t = np.asarray(d["times"], float)
    a, b = _idx(t, t0), _idx(t, t1)
    m = a + (b - a) // 2                                          # the save at (or just before) the midpoint
    fs = np.stack([np.asarray(d["acc_f1s"]), np.asarray(d["acc_f2s"])], -1)   # (S, R, n, n, 2)
    cs = np.asarray(d["acc_csum"])
    pooled, se, cnt, _ = _window(fs, cs, a, b)
    rms, nb = _halves(fs, cs, a, b, m)
    rec = dict(stage="ref_2d", path=os.path.relpath(path, ROOT), seeds=len(meta["seeds"]), window_ps=[t[a], t[b]],
               clip_fraction=float(meta["clip_fraction"]), halves_rms_z=rms, halves_bins=nb,
               frozen=meta.get("frozen"), git=meta.get("git"), config_hash=meta.get("config_hash"))
    rec["pass_halves"] = all(r < 1.5 for r in rms)
    rec["pass_clip"] = rec["clip_fraction"] == 0.0
    rec["accepted"] = rec["pass_halves"] and rec["pass_clip"]
    return rec, dict(mean_force=pooled, se=se, counts=cnt, grid=np.asarray(d["grid"]))


def sign(root):
    out = {}
    for lab in ("frozen", "zero"):
        d, meta, _ = _load(os.path.join(root, f"sign_2d_{lab}"))
        t = np.asarray(d["times"], float)
        k = (t >= 5 - 1e-9) & (t <= 10 + 1e-9)
        out[lab] = np.asarray(d["kl_uniform"], float)[k].mean(0)  # per seed
        out[lab + "_seeds"] = np.asarray(d["seeds"]).tolist()
    if out["frozen_seeds"] != out["zero_seeds"]:
        raise SystemExit("sign pair: seeds differ")
    diff = out["frozen"] - out["zero"]
    return dict(kl_frozen_median=float(np.median(out["frozen"])), kl_zero_median=float(np.median(out["zero"])),
                frozen_below_zero_seeds=int(np.sum(diff < 0)), seeds=int(diff.size),
                pass_sign=bool(np.median(diff) < 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "results", "paper_campaign", "alanine"))
    ap.add_argument("--window", type=float, nargs=2, default=(10.0, 100.0))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out_dir = a.out or os.path.join(a.root, "reference")
    recs, arrays = [], {}
    for cv in ("phi", "psi"):
        r, arr = one_d(a.root, cv, *a.window)
        recs.append(r)
        arrays.update({f"{cv}_{k}": v for k, v in arr.items()})
    r, arr = two_d(a.root, *a.window)
    recs.append(r)
    arrays.update({f"2d_{k}": v for k, v in arr.items()})
    sg = sign(a.root)
    summ = dict(window_ps=list(a.window), min_count=MIN_COUNT, references=recs, sign=sg,
                accepted=bool(all(x["accepted"] for x in recs) and sg["pass_sign"]))
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "mean_force_ref.npz"), **arrays)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1, default=float)
    for x in recs:
        print(f"{x['stage']}: halves RMS z {[round(v, 2) for v in x['halves_rms_z']]} over {x['halves_bins']} bins; "
              f"clip {x['clip_fraction']:.2e}" + (f"; hidden phi>0 {x['hidden_phi_pos_first']:.3f} -> "
                                                    f"{x['hidden_phi_pos_second']:.3f} (diff {x['hidden_diff']:+.4f} "
                                                    f"+- {x['hidden_diff_se']:.4f})" if "hidden_diff" in x else "")
              + f" -> {'accepted' if x['accepted'] else 'NOT accepted'}")
    print(f"sign: kl frozen {sg['kl_frozen_median']:.4f} vs zero {sg['kl_zero_median']:.4f}, frozen lower in "
          f"{sg['frozen_below_zero_seeds']}/{sg['seeds']} -> {'pass' if sg['pass_sign'] else 'FAIL'}")
    print("ALANINE_REFERENCE", "ACCEPTED" if summ["accepted"] else "NOT ACCEPTED")


if __name__ == "__main__":
    main()
