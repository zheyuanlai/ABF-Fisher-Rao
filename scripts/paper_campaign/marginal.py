#!/usr/bin/env python3
"""Paper campaign: the reaction-coordinate MARGINAL error e_xi(t) = ||p_hat_t - u||_{L2}, estimated by a binned
Gaussian KDE of the walkers' instantaneous histogram (reporting change of 2026-12-17, PREREGISTRATION §8 item 4).

Why a KDE.  The raw-histogram estimator of ||p_t - u|| has a variance term (1 - 1/K) / (N w) that, at the campaign's
N and cell widths, is as large as the signal itself (alanine phi: 0.086 for N = 2048 on 97 bins, against final errors of
0.09-0.10; the 97 x 97 alanine grid: 0.341, so the 2-D curves sit on that floor from 20 ps on).  A Gaussian KDE with
bandwidth h keeps the large-scale deviations from uniform and suppresses the sampling noise by about w / (2 sqrt(pi) h)
(1-D).  Every selection method of the campaign acts on a smoothed marginal as well (FR / Linear / Diffusion: a binned
KDE; SMC-FR: coarse cells), so a smoothed read-out is also closer to what the methods target.

One evaluation bandwidth per benchmark, the SAME for every arm: h = sigma0, the anchor (smallest) bandwidth rung of
the benchmark's calibration ladder (configs/paper_campaign/benchmarks.json <bench>.selection_anchor.sigma0, fixed at
the campaign freeze, before any production run): gateway, B2, LTA 0.1; alanine 0.15 rad.  The arms' own selection
bandwidths differ (frozen.json) and are NOT used, so no arm is scored with its own estimator.  Sensitivity:
h = (2/3) sigma0 and (4/3) sigma0, and the raw histogram (h -> 0).

Estimator.  The saved counts c_k on the K equal cells (engine hist_inst / marg_hist * N) are smoothed with the
exact heat kernel of the domain, evaluated at the cell centres (binned KDE):
  periodic CV (LTA, alanine phi / psi)  wrapped Gaussian summed over every 2 pi image;
  torus (alanine (phi, psi))            the product of the periodic kernels along each axis;
  reflecting interval (gateway, B2)     Neumann image kernel (method of images; mass and constants preserved).
Each column of the kernel matrix is normalised to a unit-mass density on the grid, so p_hat = A c / N integrates to
one.  For the alanine engines this is exactly the selection estimator (src/alkanes/periodic.kde_marginal: bin_counts on
the same 97 bins, then kernel_matrix(..., 'images') and normalisation), evaluated at the common h.

Reference level.  iid_level(bench, h, N) is the exact RMS of ||p_hat - u|| for N INDEPENDENT walkers drawn from the
uniform law (multinomial counts on the K equal cells):
  E||p_hat - u||^2 = w^d [ ||A pi - u||^2 + (1/N) (sum_k pi_k sum_i A_ik^2 - ||A pi||^2) ],   pi_k = 1/K,
with the Kronecker factorisation on the torus.  At h -> 0 it is the multinomial floor sqrt((1 - 1/K) / (N w)).  It is a
reference level, not a bound: walkers that share ancestry after selection are not independent, and a method that
equalises occupancy can sit below it.

  python scripts/paper_campaign/marginal.py --selftest     # analytic + Monte Carlo checks (seconds)
"""
from __future__ import annotations

import functools
import json
import math
import os

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
BENCHMARKS_JSON = os.path.join(ROOT, "configs", "paper_campaign", "benchmarks.json")
TWO_PI = 2.0 * math.pi
# engine key -> (cells per axis, lo, hi, kind); the cells are the engines' saved histogram cells
GEOM = {"gateway": (180, -1.8, 1.8, "interval"),
        "b2": (120, -3.0, 3.0, "interval"),
        "lta": (180, -math.pi, math.pi, "periodic"),
        "phi": (97, -math.pi, math.pi, "periodic"),
        "psi": (97, -math.pi, math.pi, "periodic"),
        "2d": (97, -math.pi, math.pi, "torus")}
ANCHOR = {"gateway": "gateway", "b2": "b2", "lta": "lta", "phi": "alanine", "psi": "alanine", "2d": "alanine"}
SENS = (("exi_kde_lo", 2.0 / 3.0), ("exi", 1.0), ("exi_kde_hi", 4.0 / 3.0))   # metric -> h / sigma0
N_IMAGES_SIGMA = 12.0


def sigma0(engine):
    """The evaluation bandwidth of panel (c): the benchmark's calibration anchor selection_anchor.sigma0."""
    with open(BENCHMARKS_JSON) as f:
        B = json.load(f)
    return float(B[ANCHOR[engine]]["selection_anchor"]["sigma0"])


def bandwidths(engine):
    """{metric: h} of the KDE read-outs (exi = sigma0; exi_kde_lo / _hi = 2/3 and 4/3 sigma0)."""
    s = sigma0(engine)
    return {m: f * s for m, f in SENS}


def cell_width(engine):
    K, lo, hi, kind = GEOM[engine]
    return (hi - lo) / K


@functools.lru_cache(maxsize=64)
def _kernel(engine, h):
    """(K, K) matrix A: column k = unit-mass density on the cell centres of a point mass in cell k (h > 0); 1/w * I
    for h = 0 (the raw histogram)."""
    K, lo, hi, kind = GEOM[engine]
    L = hi - lo
    w = L / K
    if h <= 0.0:
        return np.eye(K) / w
    x = (np.arange(K) + 0.5) * w                      # cell centres measured from lo
    d = x[:, None] - x[None, :]
    M = int(math.ceil((N_IMAGES_SIGMA * h + L) / L)) + 1
    G = np.zeros((K, K))
    if kind == "interval":
        a = x[:, None] + x[None, :]
        for m in range(-M, M + 1):
            G += np.exp(-0.5 * ((d - 2.0 * m * L) / h) ** 2) + np.exp(-0.5 * ((a - 2.0 * m * L) / h) ** 2)
    else:
        for m in range(-M, M + 1):
            G += np.exp(-0.5 * ((d - m * L) / h) ** 2)
    A = G / (G.sum(0, keepdims=True) * w)
    A.setflags(write=False)
    return A


def density(engine, counts, h):
    """p_hat on the cell centres from counts (..., K) (or (..., K, K) on the torus); any positive scaling of the counts
    (e.g. fractions) gives the same p_hat."""
    K, lo, hi, kind = GEOM[engine]
    c = np.asarray(counts, float)
    A = _kernel(engine, float(h))
    w = cell_width(engine)
    if kind == "torus":
        f = c / c.sum((-1, -2), keepdims=True)
        X = (f.reshape(-1, K) @ A.T).reshape(f.shape)                       # smooth along the last axis
        return np.swapaxes((np.swapaxes(X, -1, -2).reshape(-1, K) @ A.T).reshape(f.shape), -1, -2)  # 1/w per axis in A
    f = c / c.sum(-1, keepdims=True)
    return f @ A.T


def l2_uniform(engine, counts, h):
    """||p_hat - u||_{L2(domain)} per row (rows: every leading axis)."""
    K, lo, hi, kind = GEOM[engine]
    w = cell_width(engine)
    L = hi - lo
    p = density(engine, counts, h)
    if kind == "torus":
        return np.sqrt((((p - 1.0 / L ** 2) ** 2) * w * w).sum((-1, -2)))
    return np.sqrt((((p - 1.0 / L) ** 2) * w).sum(-1))


def curves(engine, counts):
    """{metric: e_xi per row}: exi (h = sigma0, panel (c)), exi_kde_lo / exi_kde_hi (sensitivity) and exi_hist
    (raw histogram, the definition used before 2026-12-17)."""
    out = {m: l2_uniform(engine, counts, h) for m, h in bandwidths(engine).items()}
    out["exi_hist"] = l2_uniform(engine, counts, 0.0)
    return out


def iid_level(engine, h, N):
    """Exact RMS of ||p_hat - u|| for N independent uniform walkers (multinomial counts on the K equal cells)."""
    K, lo, hi, kind = GEOM[engine]
    L = hi - lo
    w = cell_width(engine)
    A = _kernel(engine, float(h))
    pi = np.full(K, 1.0 / K)
    m = A @ pi                                         # E p_hat per axis
    s2 = float((A * A).sum(0) @ pi)                    # sum_k pi_k sum_i A_ik^2
    q2 = float(m @ m)                                  # ||A pi||^2
    if kind == "torus":
        bias = float((((np.outer(m, m) - 1.0 / L ** 2) ** 2)).sum()) * w * w
        var = (s2 * s2 - q2 * q2) * w * w / N
    else:
        bias = float(((m - 1.0 / L) ** 2).sum()) * w
        var = (s2 - q2) * w / N
    return math.sqrt(bias + var)


def levels(engine, N):
    """{metric: dict(value, h, ...)} reference levels of every e_xi read-out."""
    K, lo, hi, kind = GEOM[engine]
    out = {}
    hs = dict(bandwidths(engine), exi_hist=0.0)
    for m, h in hs.items():
        out[m] = dict(value=iid_level(engine, h, N), h=h, N=int(N), K=K, w=cell_width(engine), kind=kind,
                      domain=[lo, hi])
    return out


DEF_EXI = ("e_xi(t) = ||p_hat_t - u||_{L2(D)}: p_hat_t is the binned Gaussian KDE of the N walkers' INSTANTANEOUS "
           "histogram at the save (engine counts on the K equal cells; exact heat kernel of the domain evaluated at "
           "the cell centres: periodic image sum on the circle, its product on the torus, Neumann images on a "
           "reflecting interval; each cell's kernel normalised to unit mass), u = 1/|D| the UNIFORM density (the "
           "selection target of every method). Evaluation bandwidth h = sigma0, the benchmark's calibration anchor "
           "(benchmarks.json selection_anchor.sigma0: gateway / B2 / LTA 0.1, alanine 0.15 rad), the same for every "
           "arm (scripts/paper_campaign/marginal.py). Sensitivity: exi_kde_lo / exi_kde_hi at 2/3 and 4/3 sigma0; "
           "exi_hist = the raw histogram (no smoothing; the definition used until 2026-12-17).")
DEF_LEVEL = ("iid-uniform level: exact RMS of e_xi for N independent walkers drawn from the uniform law (multinomial "
             "counts on the K cells) under the same estimator (marginal.iid_level); at h -> 0 the multinomial floor "
             "sqrt((1 - 1/K)/(N w)). A reference level, not a bound: walkers that share ancestry after selection are "
             "not independent, and a method that equalises occupancy can sit below it")


def _selftest():
    rng = np.random.default_rng(12345)
    ok = True
    # 1. histogram level = multinomial floor; known values
    for e, N, want in (("phi", 2048, 0.0864), ("2d", 2048, 0.341), ("gateway", 2048, 0.156), ("b2", 1000, 0.141),
                       ("lta", 1024, 0.167)):
        v = iid_level(e, 0.0, N)
        K = GEOM[e][0] ** (2 if e == "2d" else 1)
        w = cell_width(e) ** (2 if e == "2d" else 1)
        mf = math.sqrt((1 - 1 / K) / (N * w))
        good = abs(v - mf) < 1e-12 and abs(v - want) < 6e-4
        ok &= good
        print(f"  hist level {e:8s} N {N}: {v:.4f} (multinomial {mf:.4f}, expected {want})  {'ok' if good else 'FAIL'}")
    # 2. periodic KDE level = the continuous Fourier formula sqrt((sum_{k != 0} e^{-h^2 k^2}) / (2 pi N))
    for h in (0.10, 0.15, 0.20):
        v = iid_level("phi", h, 2048)
        ks = np.arange(1, 400)
        ref = math.sqrt(2 * np.exp(-(h * ks) ** 2).sum() / (TWO_PI * 2048))
        good = abs(v / ref - 1) < 2e-3
        ok &= good
        print(f"  KDE level phi h {h}: {v:.4f} vs Fourier {ref:.4f}  {'ok' if good else 'FAIL'}")
    # 3. mass, constants and symmetry
    for e in GEOM:
        h = sigma0(e)
        A = _kernel(e, h)
        w = cell_width(e)
        mass = np.abs(A.sum(0) * w - 1).max()
        const = np.abs(A @ np.full(GEOM[e][0], 1.0 / GEOM[e][0]) * (GEOM[e][2] - GEOM[e][1]) - 1).max()
        good = mass < 1e-12 and const < 1e-6
        ok &= good
        print(f"  kernel {e:8s} h {h:g}: unit mass dev {mass:.1e}, uniform preserved dev {const:.1e}  "
              f"{'ok' if good else 'FAIL'}")
    # 4. Monte Carlo: iid uniform walkers -> RMS e_xi matches iid_level (1-D, interval, torus)
    for e, N, reps in (("phi", 2048, 4000), ("gateway", 2048, 4000), ("b2", 1000, 4000), ("2d", 2048, 400)):
        K, lo, hi, kind = GEOM[e]
        Kc = K * K if kind == "torus" else K
        c = rng.multinomial(N, np.full(Kc, 1.0 / Kc), size=reps).astype(float)
        if kind == "torus":
            c = c.reshape(reps, K, K)
        for h in (0.0, sigma0(e)):
            mc = math.sqrt(float(np.mean(l2_uniform(e, c, h) ** 2)))
            ex = iid_level(e, h, N)
            tol = 4.0 / math.sqrt(reps)
            good = abs(mc / ex - 1) < tol
            ok &= good
            print(f"  Monte Carlo {e:8s} h {h:g}: {mc:.4f} vs exact {ex:.4f} (tol {100 * tol:.1f} %)  "
                  f"{'ok' if good else 'FAIL'}")
    # 5. alanine: identical to the engine's selection estimator (src/alkanes/periodic.kde_marginal) at the same h
    try:
        import sys
        sys.path.insert(0, os.path.join(ROOT, "src"))
        import torch
        from alkanes import periodic as per
        n = 97
        grid, dphi = per.periodic_grid(n, dtype=torch.float64)
        z = torch.as_tensor(rng.uniform(-math.pi, math.pi, size=(3, 2048)))
        z[0, :600] = torch.as_tensor(rng.normal(-1.4, 0.3, size=600)).remainder(TWO_PI) - math.pi
        p_eng = per.kde_marginal(z, per.kernel_matrix(grid, 0.15, "images"), n, dphi).numpy()
        cnt = per.bin_counts(z, n).numpy()
        d = float(np.abs(density("phi", cnt, 0.15) - p_eng).max())
        good = d < 1e-10
        ok &= good
        print(f"  alanine engine estimator (kde_marginal, images, h 0.15): max |dp| {d:.1e}  {'ok' if good else 'FAIL'}")
    except ImportError as exc:                                                     # pragma: no cover
        print(f"  engine comparison skipped ({exc})")
    print("MARGINAL_SELFTEST", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    import argparse
    import sys
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if _selftest() else 1)
    for e in GEOM:
        print(e, {m: round(h, 4) for m, h in bandwidths(e).items()},
              {m: round(v["value"], 4) for m, v in levels(e, 2048 if e not in ("b2", "lta") else
                                                          (1000 if e == "b2" else 1024)).items()})
