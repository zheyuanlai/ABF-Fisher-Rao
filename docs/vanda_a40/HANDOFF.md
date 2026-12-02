# Vanda A40 study: how to run, resume and audit

Read first: `PREREGISTRATION.md` (the design, with Amendment 1), then `RESULTS.md`. This file covers the mechanics.
The study is a port of the NSCC A100 study (`docs/nscc_a100/HANDOFF.md`), with the same engines and rules, on one
NUS HPC Vanda GPU-node socket per job.

## Code

| path | role |
|---|---|
| `src/gpu/*`, `src/parallel/*` | the NSCC engines, byte-identical to the NSCC freeze |
| `src/gateway_ladder_numba.py`, `src/lta_ladder_numba.py` | the validated serial engines (S1). They gained the opt-in LRS `laplacian` method; their `abf` / `fr` results are bitwise identical to the NSCC freeze (`check_s1_hook.py`) |
| `scripts/vanda_a40/va_common.py` | jobs, paths, signatures, the run child; every G1 job carries its A40 launch explicitly |
| `scripts/vanda_a40/child.py`, `runner.py` | one job per fresh process. GPU jobs one at a time. CPU jobs in exclusive 8-core slots of the socket, at most 4 concurrent. `--claims DIR` shares a job list between PBS jobs through atomic mkdir |
| `scripts/vanda_a40/wait_stage.py` | stage barrier: waits until every job of the given lists has a complete record |
| `scripts/vanda_a40/validate_gpu.py`, `validate_gpu_lta.py` | Stage I gates on the A40 (gateway FR / TRAJ at N <= 1024) |
| `scripts/vanda_a40/bench_gpu.py` | launch-tuning sweeps (0.25-scaled windows, LTA blocks <= 84) |
| `scripts/vanda_a40/plan.py` | job lists: `launch`, `bench`, `repro`, `prod`, `confirm` |
| `scripts/vanda_a40/route.py` | benchmark summary and the frozen routing (G1 only where both methods fit) |
| `scripts/vanda_a40/analyze.py` | `repro`, `prod`, `select`, `confirm` (Holm), `sweep` (threshold sweep) |
| `scripts/vanda_a40/freeze.py` | sha256 manifests per stage (design, routing, selection) |
| `scripts/vanda_a40/report.py`, `plot.py` | generated tables and figures A-H |
| `scripts/vanda_a40/check_s1_hook.py` | Amendment 1 check (gateway S1 save-clock hook) |
| `scripts/vanda_a40/pbs/gpu_task.pbs`, `tasks/*.sh` | the PBS wrapper (one A40 + 36 cores) and the task scripts; `tasks/pipeline.sh` is the whole study |
| `configs/vanda_a40/campaign.json`, `gpu_launch.json` | the frozen campaign and the tuned A40 launch table |

## Environment on Vanda

* `source scripts/vanda_a40/env.sh`. It sets:
  * CUDA 12.9 from NVHPC 26.1, `GPU_ARCH=sm_86`;
  * the uv venv `.venv` (Python 3.14, numpy 2.4.6, numba 0.68.0, scipy 1.17.1, torch 2.12 CPU);
  * per-CPU-model numba and gateway-kernel caches under `~/.cache/abffr_vanda`;
  * logs in `~/abffr_vanda_logs`.
* The CUDA libraries are built inside the GPU job (`tasks/build_gpu.sh`), tagged by source and flag hashes.
* `cache/lta/framework.npz` is gitignored: `python scripts/build_lta_framework.py --super 2`.

## The order the study ran

1. Development (not under `results/` except as named):
   * discovery jobs 1676042 (A40 node) and 1676050 (free CPU pool, rejected for timing);
   * `tasks/tune_validate.sh` (launch sweeps, `plan.py launch`, LTA Stage I);
   * then, on the login node, `freeze.py write --stage design`.
2. `tasks/pipeline.sh` in two PBS jobs (1676356, 1676357) submitted together:
   ```
   qsub -l walltime=36:00:00 -v TASK=scripts/vanda_a40/tasks/pipeline.sh scripts/vanda_a40/pbs/gpu_task.pbs   # x 2
   ```
   Each job runs every stage and shares the job lists with the other through `results/vanda_a40/claims/`:
   * gateway Stage I;
   * benchmark + reproduction -> barrier -> routing freeze;
   * production -> barrier -> selection freeze;
   * confirmation -> barrier -> analysis, tables, figures.

   A frozen decision is taken by whichever job reaches it first (`.lock_*`, `.done_*` in `results/vanda_a40/`).
3. Amendment 1 was applied during the benchmark. The hook fix took effect for every new child process. The 40
   superseded S1 records were moved to `results/vanda_a40/superseded/s1_hook_fix/` and their claims released, and
   the runners' second pass re-ran them.

## Resuming or re-running

* Re-submitting `pipeline.sh` is safe:
  * complete records are skipped;
  * the `once` decisions are taken only if their `.done_*` marker is absent;
  * the freeze checks stop the job if any frozen file changed.
* After a killed job, remove the claim directories of incomplete records before re-submitting, while no runner is
  active. Otherwise the barrier waits for them until its 24 h timeout.
* Analysis only (login node):
  ```
  for c in repro prod confirm sweep; do python scripts/vanda_a40/analyze.py $c; done
  python scripts/vanda_a40/report.py; python scripts/vanda_a40/plot.py
  ```
  This needs the `.npz` records, which are not in git (`*.npz` is gitignored). They are on Vanda under
  `results/vanda_a40/`.

## PBS and system facts learned on Vanda

* **Queues.** Only `auto_free` (routes to `gpu`, `cpu_serial`, `cpu_parallel`) is free:
  * direct submission to `gpu` or `batch_gpu` is refused;
  * `auto` and `interactive_gpu` bill the project.
* **Free `gpu` queue limits:** at most 2 running jobs per user, 2 GPUs, 36 cpus, 48 h.
* **Job shape:** `select=1:ncpus=36:ngpus=1` gives one A40 and the 36 cores of its socket, with the cpuset enforced.
  The A40 nodes have 2 x A40 and 2 x Xeon Platinum 8452Y (36 cores each, no SMT).
* **The free CPU pool is unsuitable for timing.** It is mostly shared Xeon Gold 6438N nodes, under heavy load, whose
  cpusets scatter over both sockets.
* **A40 shared memory:** 101 376 bytes per block. The gateway FR kernel at N = 2048 needs 111 712, so
  `cudaFuncSetAttribute` fails.
* **A stuck barrier from a stale NFS view (2026-12-02).** At the production barrier, one job (1676356) saw
  1055 / 1056 records complete for over 90 minutes. The other job and the login node saw 1056 / 1056, and the
  pipeline finished in the other job. The waiting job was deleted after `PIPELINE_DONE`.
  * If this recurs, check the record status from the login node before acting.
* **The login node `stdct-login-01` can fail.** On 2026-12-03 its root disk filled up (other users). Then `qstat`,
  `whoami` and `ssh` failed with "No user exists for uid". Compute jobs were unaffected. The node recovered within
  about two hours.
  * Monitoring that only reads the NFS logs keeps working through such an outage.
