# Stage I gates of the GPU engine on the A40 (generated)

## gateway

host GN-A40-002, 2026-12-02T14:58:25Z, 16 s

| gate | passed | key numbers |
|---|---|---|
| RNG1 | PASS | 1048576 doubles, bitwise True |
| RNG2 | PASS | 204800 normals, max abs diff 4.44e-16, bitwise fraction 0.862 |
| FR | PASS | 600 opportunities (N 16, 64, 512, 1024), 221 with events, mismatches 0 |
| TRAJ | PASS | abf64 40000 steps: counts identical over the whole run True, max rel dM (first quarter) 6.37e-11, deaths CPU/GPU 0/0, final position diff 1.39e-13<br>fr64 40000 steps: counts identical over the whole run True, max rel dM (first quarter) 6.37e-11, deaths CPU/GPU 2/2, final position diff 2.73e-13<br>fr512 20000 steps: counts identical over the whole run True, max rel dM (first quarter) 4.48e-11, deaths CPU/GPU 7/7, final position diff 3.46e-14<br>fr1024 12000 steps: counts identical over the whole run True, max rel dM (first quarter) 3.71e-11, deaths CPU/GPU 1/1, final position diff 5.51e-14 |
| INV | PASS | 8 launch configurations, identical True |
| DET | PASS |  |
| CTR | PASS | check_contract passed on every TRAJ GPU run |

## lta150

host GN-A40-004, 2026-12-02T14:36:55Z, 43 s

| gate | passed | key numbers |
|---|---|---|
| RNG1 | PASS | 1048576 doubles, bitwise True |
| RNG2 | PASS | 38400 normals, max abs diff 4.44e-16, bitwise fraction 0.862 |
| FORCE | PASS | G=8: max rel 2.84e-16, bins identical True; G=32: max rel 2.84e-16, bins identical True; G=128: max rel 2.84e-16, bins identical True; G=256: max rel 2.84e-16, bins identical True |
| FR | PASS | 600 opportunities (N 2, 16, 64, 256, 1024), 181 with events, mismatches 0, max score diff 8.88e-16 |
| TRAJ | PASS | fr16 40000 steps: counts identical over the whole run True, max rel dM (first quarter) 9.21e-12, deaths CPU/GPU 4/4, final position diff 1.89e-10<br>fr64 30000 steps: counts identical over the whole run True, max rel dM (first quarter) 2.38e-11, deaths CPU/GPU 6/6, final position diff 1.88e-13<br>abf256 24000 steps: counts identical over the whole run True, max rel dM (first quarter) 4.04e-11, deaths CPU/GPU 0/0, final position diff 6.71e-12<br>fr1024 23000 steps: counts identical over the whole run True, max rel dM (first quarter) 3.01e-11, deaths CPU/GPU 31/31, final position diff 4.16e-12 |
| INV | PASS | 4 launch configurations, identical True |
| DET | PASS |  |
| CTR | PASS | check_contract passed on every TRAJ GPU run |

