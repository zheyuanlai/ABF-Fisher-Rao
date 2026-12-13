#!/usr/bin/env python
"""Runner for the 1-D (incomplete-CV) alanine study: ABF vs ABF + uniform FR on phi OR psi alone.

Same GPU policy, init cache, CUDA-graph replay and artifact layout as scripts/run_alanine_study.py.
  CUDA_VISIBLE_DEVICES=3 python -u scripts/run_alanine_1d_study.py --config configs/alanine_1d/alanine_1d.yaml \
      --stage <stage> --init-cache <npz> --cuda-graph
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_alanine_study import (A_ATOMS, enforce_gpu_policy, git_provenance, init_c7eq,   # noqa: E402
                               init_reference_equilibrium, run_id, run_is_valid, save_atomic)
from alanine.basins import from_reference                                                # noqa: E402
from alanine.core1d_ala import (Ala1DSimConfig, BackboneCV1D, FourierBias,                # noqa: E402
                                TiltedBias, marginal_reference_1d, run_sampler_ala1d)
from alanine.dynamics import KB, SeedFailure                                             # noqa: E402
from alanine.forcefield import TorchFF, extract_parameters, parameter_hash               # noqa: E402
from alanine.graphed import GraphedCV, GraphedForces                                     # noqa: E402
from alanine.system import reference_minimum                                             # noqa: E402


def build_frozen_bias(sim, ref_path):
    """``frozen_label = "ref1d_fourier<K>"``: the K-mode least-squares Fourier fit of the FULL 1-D
    marginal of the 2-D MBAR reference for this CV; its exact derivative is the frozen bias force.
    ``"ref1d_fourier<K>_tilt<a>"`` adds ``kT log(1 + a cos z)`` (``TiltedBias``): equilibrium marginal
    ``(1 + a cos z) / 2 pi`` (docs/ALANINE_PHI_MARGINAL.md, init B)."""
    import re
    mt = re.fullmatch(r"ref1d_fourier(\d+)(?:_tilt([0-9.]+))?", sim.frozen_label)
    if mt is None:
        raise SystemExit(f"unsupported frozen_label {sim.frozen_label!r} (expected ref1d_fourier<K>[_tilt<a>])")
    refd = np.load(ref_path, allow_pickle=True)
    rmeta = json.load(open(os.path.join(os.path.dirname(ref_path), "meta.json")))
    kT, n = float(rmeta["kT_kJ"]), int(rmeta["n_grid"])
    if n != sim.n_grid:
        raise SystemExit(f"reference grid {n} != n_grid {sim.n_grid}")
    grid = -np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n
    F1 = marginal_reference_1d(refd["F"], kT, 0 if sim.cv == "phi" else 1)
    fb = FourierBias(F1, grid, int(mt.group(1)))
    meta = dict(label=sim.frozen_label, n_modes=fb.n_modes, a0=fb.a0, a=fb.a.tolist(), b=fb.b.tolist(),
                fit_residual_rms=fb.fit_residual_rms, reference=ref_path, kT=kT)
    if mt.group(2) is not None:
        tilt = float(mt.group(2))
        fb = TiltedBias(fb, tilt, KB * sim.temperature)
        meta.update(tilt=tilt, tilt_kT=KB * sim.temperature)
    return fb, meta


def load_replay(cfg, sim, seeds, init_cache, N):
    """Donor history for ``bias_mode: replay`` (docs/ALANINE_PHI_MARGINAL.md A1): the ``applied_hist`` of stage
    ``sim.replay_source`` in the same output root; refuses a donor with other seeds, init cache, rng or record step."""
    mp = os.path.join(cfg["output_root"], sim.replay_source, "run_manifest.json")
    if not os.path.exists(mp):
        raise SystemExit(f"replay donor {sim.replay_source!r}: no {mp}")
    ent = [e for e in json.load(open(mp)) if e.get("status") in ("ok", "skipped")]
    if len(ent) != 1:
        raise SystemExit(f"replay donor {sim.replay_source!r}: expected one valid run, found {len(ent)}")
    d = np.load(ent[0]["path"], allow_pickle=True)
    dm = json.loads(str(d["meta"]))
    checks = dict(seeds=([int(x) for x in dm["seeds"]], [int(x) for x in seeds]),
                  init_cache=(dm.get("init_cache"), init_cache), rng_seed=(int(dm["rng_seed"]), int(sim.rng_seed)),
                  record_step=(int(dm.get("record_applied_every", 0)), int(sim.replay_every)),
                  n_replicas=(int(dm["n_replicas"]), int(N)), cv=(dm["cv"], sim.cv))
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}
    if bad or int(dm["n_steps"]) < sim.n_steps or "applied_hist" not in d.files:
        raise SystemExit(f"replay donor {sim.replay_source!r} mismatch (donor, this stage): {bad}; "
                         f"donor n_steps {dm['n_steps']} vs {sim.n_steps}; has history {'applied_hist' in d.files}")
    H = d["applied_hist"]
    return H, dict(source=sim.replay_source, run_id=dm["run_id"], path=ent[0]["path"], shape=list(H.shape),
                   method=dm["method"], config_hash=dm["config_hash"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--init-cache", default=None)
    ap.add_argument("--cuda-graph", action="store_true")
    ap.add_argument("--init-only", action="store_true",
                    help="build (and, with --init-cache, save) the initial ensemble, then exit")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    stage_name = a.stage or cfg["stage"]
    st = cfg["stages"][stage_name]
    base = dict(cfg.get("base", {})); base.update(st.get("overrides", {}))
    out_root = os.path.join(cfg["output_root"], stage_name)
    os.makedirs(os.path.join(out_root, "raw", "_failures"), exist_ok=True)
    dtype = torch.float64
    N = int(base["n_replicas"]); seeds = list(st["seeds"]); R = len(seeds)
    # measured 1-D peak: 1.05 GiB at R*N = 16*2048, 0.26 GiB at 4*2048 (the 2-D engine's 1.35e-3 GiB per walker
    # overstated it ~40x and refused launches on a shared GPU with plenty of room)
    est_peak = 4.0e-5 * R * N
    if a.cpu:
        device, vis, free_gib = "cpu", "", 0.0
    else:
        vis, free_gib = enforce_gpu_policy(est_peak); device = "cuda"
    ref_path = cfg.get("reference", "results/alanine/reference/reference.npz")
    bm, ref_meta = from_reference(ref_path)
    system, X0 = reference_minimum()
    P = extract_parameters(system); phash = parameter_hash(P)
    if phash != ref_meta["param_hash"]:
        raise SystemExit(f"physics hash mismatch: run {phash} vs reference {ref_meta['param_hash']}")
    tff = TorchFF(P, device=device, dtype=dtype)
    labels = bm.label_tensor(device=device)
    keys = {f.name for f in Ala1DSimConfig.__dataclass_fields__.values()}
    sim = Ala1DSimConfig(**{k: v for k, v in base.items() if k in keys})
    cv = BackboneCV1D(sim.cv)
    frozen_bias, frozen_meta = None, {}
    if sim.bias_mode == "frozen":
        frozen_bias, frozen_meta = build_frozen_bias(sim, ref_path)
        print(f"  frozen bias {sim.frozen_label}: Fourier fit residual {frozen_meta['fit_residual_rms']:.3f} kJ/mol", flush=True)
    replay_hist, replay_meta = None, {}
    if sim.bias_mode == "replay":
        replay_hist, replay_meta = load_replay(cfg, sim, seeds, a.init_cache, N)
        print(f"  replay bias from {replay_meta['source']} ({replay_meta['run_id']}), history {replay_meta['shape']}", flush=True)
    methods = list(st["methods"]); init_mode = st.get("init", "c7eq"); prov = git_provenance()
    print(f"stage={stage_name} cv={sim.cv} methods={methods} init={init_mode} N={N} seeds={seeds} steps={sim.n_steps} "
          f"device={device} CUDA_VISIBLE_DEVICES={vis!r} free={free_gib:.1f} GiB", flush=True)
    print(f"  config_hash={sim.config_hash()} param_hash={phash} git={prov['commit'][:8]}{'+dirty' if prov['dirty'] else ''}", flush=True)
    if a.dry_run:
        for m in methods:
            spec = dict(stage=stage_name, method=m, init=init_mode, n_replicas=N, n_steps=sim.n_steps, seeds=seeds, cfg=sim.config_hash())
            print(f"  would run -> {run_id(spec)}.npz")
        return
    init = None
    if a.init_cache and os.path.exists(a.init_cache):
        cached = np.load(a.init_cache, allow_pickle=True); cmeta = json.loads(str(cached["meta"]))
        want = dict(init=init_mode, init_seed=int(st.get("init_seed", 4242)), R=R, N=N, seeds=[int(x) for x in seeds],
                    init_equil_ps=float(base.get("init_equil_ps", 20.0)), dt=sim.dt, gamma=sim.gamma,
                    temperature=sim.temperature, param_hash=phash)
        got = {k: cmeta.get(k) for k in want}
        if got != want:
            raise SystemExit(f"init cache {a.init_cache} was built for {got}, this stage needs {want}")
        init = torch.as_tensor(cached["init"], device=device, dtype=dtype)
        print(f"  init[{init_mode}] loaded from {a.init_cache}", flush=True)
    if init is None:
        t_init = time.perf_counter()
        if init_mode == "c7eq":
            init = init_c7eq(X0, tff, R, N, base.get("init_equil_ps", 20.0), sim.dt, sim.gamma, sim.temperature,
                             device, dtype, seed=st.get("init_seed", 4242))
        elif init_mode in ("reference_equilibrium", "reference_tilted"):
            # walkers from the 2-D reference law (run_alanine_study.py); 'reference_tilted' = the stationary law of the
            # frozen-bias run, exp(-(F2 - F_bias(xi)) / kT), F_bias the frozen bias potential on the CV axis
            refd = np.load(ref_path, allow_pickle=True)
            F2 = np.asarray(refd["F"], float)
            if init_mode == "reference_tilted":
                if frozen_bias is None or not hasattr(frozen_bias, "value"):
                    raise SystemExit("init reference_tilted needs bias_mode frozen with a plain ref1d_fourier bias")
                n2 = F2.shape[0]
                g = torch.as_tensor(-np.pi + (np.arange(n2) + 0.5) * 2 * np.pi / n2, dtype=dtype)
                Fb = frozen_bias.value(g).cpu().numpy().astype(float)
                F2 = F2 - (Fb[:, None] if sim.cv == "phi" else Fb[None, :])
            init = init_reference_equilibrium(X0, tff, F2, float(ref_meta["kT_kJ"]), R, N,
                                              base.get("init_equil_ps", 20.0), sim.dt, sim.gamma, sim.temperature,
                                              device, dtype, seed=st.get("init_seed", 4242))
        else:
            raise SystemExit("only the c7eq, reference_equilibrium and reference_tilted inits are built here")
        print(f"  init[{init_mode}] built in {time.perf_counter() - t_init:.0f}s", flush=True)
        if a.init_cache and not os.path.exists(a.init_cache):          # as scripts/run_alanine_study.py
            os.makedirs(os.path.dirname(os.path.abspath(a.init_cache)), exist_ok=True)
            save_atomic(a.init_cache, init=init.detach().cpu().numpy(), meta=json.dumps(dict(
                init=init_mode, init_seed=int(st.get("init_seed", 4242)), R=R, N=N,
                seeds=[int(x) for x in seeds], init_equil_ps=float(base.get("init_equil_ps", 20.0)),
                dt=sim.dt, gamma=sim.gamma, temperature=sim.temperature, param_hash=phash,
                built=time.strftime("%Y-%m-%dT%H:%M:%S"), git=prov, cuda_visible_devices=vis)))
            print(f"  init[{init_mode}] saved -> {a.init_cache}", flush=True)
    if a.init_only:
        print(f"  init-only: done ({'cache ' + a.init_cache if a.init_cache else 'not saved'})", flush=True)
        return
    force_fn, cv_run = None, cv
    if a.cuda_graph:
        if a.cpu:
            raise SystemExit("--cuda-graph needs a CUDA device")
        t_cap = time.perf_counter()
        force_fn = GraphedForces(tff, batch=R * N, device=device, dtype=dtype)
        cv_run = GraphedCV(cv, batch=R * N, beta=1.0 / (KB * sim.temperature), n_atoms=A_ATOMS, device=device, dtype=dtype)
        print(f"  cuda graphs captured in {time.perf_counter() - t_cap:.1f}s", flush=True)
    manifest = []
    for m in methods:
        spec = dict(stage=stage_name, method=m, init=init_mode, n_replicas=N, n_steps=sim.n_steps, seeds=seeds, cfg=sim.config_hash())
        rid = run_id(spec); path = os.path.join(out_root, "raw", rid + ".npz")
        if run_is_valid(path) and not a.overwrite:
            print(f"  skip (valid) {rid}", flush=True); manifest.append(dict(spec, run_id=rid, status="skipped", path=path)); continue
        try:
            t0 = time.perf_counter()
            out = run_sampler_ala1d(m, tff, cv_run, sim, seeds, init, labels, device, dtype=dtype,
                                    dump_dir=os.path.join(out_root, "raw", "_failures"), force_fn=force_fn,
                                    frozen_bias=frozen_bias,
                                    replay_hist=(None if replay_hist is None
                                                 else torch.as_tensor(replay_hist, device=device, dtype=dtype)))
            payload = {k: v for k, v in out.items() if isinstance(v, (np.ndarray, np.generic))}
            payload["meta"] = json.dumps(dict(spec, run_id=rid, param_hash=phash, config_hash=sim.config_hash(), reference=ref_path,
                                              cuda_visible_devices=vis, device=device, dtype="float64", basin_names=bm.names,
                                              basin_centres_deg=bm.centres_deg, git=prov, wall_seconds=out["wall_seconds"],
                                              ms_per_step=out["ms_per_step"], peak_cuda_gib=out["peak_cuda_gib"],
                                              clip_fraction=out["clip_fraction"], force_evaluations=out["force_evaluations"],
                                              aggregate_simulated_ps=out["aggregate_simulated_ps"], init_cache=a.init_cache,
                                              cuda_graph=bool(a.cuda_graph), frozen=frozen_meta, replay=replay_meta,
                                              **{k: getattr(sim, k) for k in keys}), default=float)
            save_atomic(path, **payload)
            manifest.append(dict(spec, run_id=rid, status="ok", path=path, wall_seconds=time.perf_counter() - t0, ms_per_step=out["ms_per_step"]))
        except SeedFailure as e:
            json.dump(dict(spec, run_id=rid, error=str(e), seed_index=e.seed_index, step=e.step, dump=e.dump_path),
                      open(os.path.join(out_root, "raw", "_failures", rid + ".json"), "w"), indent=2)
            print(f"  FAILED {rid}: {e}", flush=True); manifest.append(dict(spec, run_id=rid, status="failed", error=str(e)))
        except Exception as e:                                  # noqa: BLE001
            json.dump(dict(spec, run_id=rid, error=f"{type(e).__name__}: {e}"), open(os.path.join(out_root, "raw", "_failures", rid + ".json"), "w"), indent=2)
            print(f"  ERROR {rid}: {type(e).__name__}: {e}", flush=True); manifest.append(dict(spec, run_id=rid, status="error", error=str(e)))
    mp = os.path.join(out_root, "run_manifest.json")
    json.dump(manifest, open(mp, "w"), indent=2, default=str); print(f"wrote {mp}", flush=True)


if __name__ == "__main__":
    main()
