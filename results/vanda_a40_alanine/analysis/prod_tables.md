# Alanine dipeptide (xi = phi) on one A40: prod tables

Budget B = 204,800,000 walker-steps (N x T = 204.8 walker-ns), wall cap 900 s per run.  W = wall seconds from the engine's timed start to persistent accuracy (e_F <= threshold at every later save); thresholds loose 0.8, mid 0.5, strict 0.35 kJ/mol.  Median [25 %, 75 %] over the seeds; a run that never reaches the threshold counts as infinitely slow.

| N | T_N (ps) | method | seeds | capped runs | simulated per walker (ps) | run wall (s) | ms / step | final e_F | W_loose | **W_mid** | W_strict | censored (loose / mid / strict) | events |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 204800 | ABF | 8 | 8 | 394 | 905 | 2.29 | 0.357 | 304 [228, 417] | **638 [504, not reached]** | not reached [831, not reached] | 0 / 2 / 4 | 0 |
| 4 | 51200 | ABF | 8 | 8 | 368 | 903 | 2.44 | 0.417 | 104 [89.6, 411] | **829 [292, not reached]** | not reached [not reached, not reached] | 0 / 2 / 6 | 0 |
| 4 | 51200 | ABF + birth-death | 8 | 8 | 368 | 904 | 2.45 | 0.417 | 104 [88.4, 408] | **828 [287, not reached]** | not reached [not reached, not reached] | 0 / 2 / 6 | 0 |
| 4 | 51200 | ABF + SMC-WFR | 8 | 8 | 368 | 907 | 2.45 | 0.233 | 89.6 [82.1, 412] | **261 [96.4, 570]** | 486 [316, 826] | 0 / 1 / 1 | 4 |
| 16 | 12800 | ABF | 8 | 8 | 356 | 903 | 2.54 | 0.176 | 67.3 [51.9, 150] | **158 [89.5, 298]** | 285 [171, 728] | 0 / 0 / 1 | 0 |
| 16 | 12800 | ABF + birth-death | 8 | 8 | 356 | 905 | 2.54 | 0.176 | 66.7 [51.7, 152] | **159 [89.8, 299]** | 286 [171, 727] | 0 / 0 / 1 | 0 |
| 16 | 12800 | ABF + SMC-WFR | 8 | 8 | 356 | 907 | 2.55 | 0.238 | 103 [61.7, 166] | **256 [120, 354]** | 332 [156, 574] | 0 / 0 / 1 | 47 |
| 64 | 3200 | ABF | 8 | 8 | 344 | 905 | 2.62 | 0.197 | 85.3 [53.4, 119] | **164 [129, 183]** | 290 [209, 387] | 0 / 0 / 0 | 0 |
| 64 | 3200 | ABF + birth-death | 8 | 8 | 344 | 906 | 2.62 | 0.178 | 64.4 [63.7, 73.4] | **95.2 [92.3, 107]** | 184 [116, 209] | 0 / 0 / 0 | 156 |
| 64 | 3200 | ABF + SMC-WFR | 8 | 8 | 344 | 906 | 2.61 | 0.149 | 63.9 [60.6, 87.1] | **136 [116, 147]** | 195 [166, 222] | 0 / 0 / 0 | 204 |
| 128 | 1600 | ABF | 8 | 8 | 340 | 908 | 2.67 | 0.198 | 64.2 [61.9, 117] | **157 [139, 206]** | 253 [230, 326] | 0 / 0 / 0 | 0 |
| 128 | 1600 | ABF + birth-death | 8 | 8 | 338 | 906 | 2.68 | 0.205 | 65.4 [64.9, 75.9] | **129 [113, 148]** | 247 [148, 314] | 0 / 0 / 0 | 246 |
| 128 | 1600 | ABF + SMC-WFR | 8 | 8 | 340 | 908 | 2.67 | 0.187 | 65.2 [65, 69.3] | **125 [104, 132]** | 196 [170, 233] | 0 / 0 / 0 | 360 |
| 256 | 800 | ABF | 8 | 8 | 320 | 905 | 2.82 | 0.191 | 74 [67.9, 102] | **165 [159, 183]** | 281 [224, 299] | 0 / 0 / 0 | 0 |
| 256 | 800 | ABF + birth-death | 8 | 8 | 320 | 903 | 2.81 | 0.174 | 68.6 [68.1, 71.5] | **125 [114, 128]** | 187 [178, 210] | 0 / 0 / 0 | 406 |
| 256 | 800 | ABF + SMC-WFR | 8 | 8 | 320 | 904 | 2.82 | 0.150 | 68.2 [67.9, 68.7] | **102 [98.8, 106]** | 147 [133, 164] | 0 / 0 / 0 | 555 |
| 512 | 400 | ABF | 8 | 8 | 297 | 904 | 3.04 | 0.179 | 73.4 [71.4, 104] | **180 [170, 197]** | 260 [249, 295] | 0 / 0 / 0 | 0 |
| 512 | 400 | ABF + birth-death | 8 | 8 | 298 | 903 | 3.03 | 0.151 | 67.7 [67.3, 69.3] | **101 [97.7, 106]** | 150 [147, 161] | 0 / 0 / 0 | 658 |
| 512 | 400 | ABF + SMC-WFR | 8 | 8 | 296 | 903 | 3.04 | 0.165 | 70.5 [67.5, 73.5] | **98 [91.9, 110]** | 144 [133, 169] | 0 / 0 / 0 | 834 |
| 1024 | 200 | ABF | 8 | 0 | 200 | 702 | 3.51 | 0.207 | 77.4 [74.7, 79.1] | **193 [189, 208]** | 273 [266, 304] | 0 / 0 / 0 | 0 |
| 1024 | 200 | ABF + birth-death | 8 | 0 | 200 | 706 | 3.53 | 0.177 | 76.4 [74.2, 77.8] | **113 [106, 124]** | 188 [168, 194] | 0 / 0 / 0 | 920 |
| 1024 | 200 | ABF + SMC-WFR | 8 | 0 | 200 | 705 | 3.52 | 0.166 | 77.9 [77.7, 78.1] | **113 [110, 113]** | 168 [159, 179] | 0 / 0 / 0 | 1129 |
| 2048 | 100 | ABF | 8 | 0 | 100 | 460 | 4.60 | 0.300 | 100 [96.8, 105] | **254 [248, 262]** | 376 [368, 388] | 0 / 0 / 0 | 0 |
| 2048 | 100 | ABF + birth-death | 8 | 0 | 100 | 461 | 4.60 | 0.212 | 98.1 [96.2, 99.1] | **143 [140, 145]** | 206 [199, 211] | 0 / 0 / 0 | 1374 |
| 2048 | 100 | ABF + SMC-WFR | 8 | 0 | 100 | 461 | 4.60 | 0.211 | 99.5 [99.3, 100] | **149 [147, 151]** | 224 [212, 231] | 0 / 0 / 0 | 1516 |
| 4096 | 50 | ABF | 8 | 0 | 50 | 361 | 7.21 | 0.532 | 155 [152, 159] | **not reached [not reached, not reached]** | not reached [not reached, not reached] | 0 / 8 / 8 | 0 |
| 4096 | 50 | ABF + birth-death | 8 | 0 | 50 | 361 | 7.22 | 0.333 | 154 [150, 154] | **221 [216, 226]** | 340 [331, 344] | 0 / 0 / 0 | 2214 |
| 4096 | 50 | ABF + SMC-WFR | 8 | 0 | 50 | 361 | 7.22 | 0.317 | 154 [152, 155] | **223 [219, 225]** | 321 [316, 326] | 0 / 0 / 0 | 2391 |
| 8192 | 25 | ABF | 8 | 0 | 25 | 327 | 13.07 | 0.711 | 276 [274, 279] | **not reached [not reached, not reached]** | not reached [not reached, not reached] | 0 / 8 / 8 | 0 |
| 8192 | 25 | ABF + birth-death | 8 | 0 | 25 | 327 | 13.07 | 0.633 | 276 [275, 278] | **not reached [not reached, not reached]** | not reached [not reached, not reached] | 0 / 8 / 8 | 3050 |
| 8192 | 25 | ABF + SMC-WFR | 8 | 0 | 25 | 327 | 13.08 | 0.635 | 277 [276, 279] | **not reached [not reached, not reached]** | not reached [not reached, not reached] | 0 / 8 / 8 | 3338 |

## Best rung per method (exploratory: chosen and estimated on the same seeds)

| threshold | clock | ABF | ABF + birth-death | ABF + SMC-WFR |
|---|---|---|---|---|
| loose | timed | N = 128: 64.22 s | N = 64: 64.38 s | N = 64: 63.94 s |
| loose | e2e | N = 128: 70.44 s | N = 16: 72.56 s | N = 64: 69.51 s |
| loose | full | N = 128: 85.58 s | N = 16: 86.56 s | N = 64: 84.01 s |
| mid | timed | N = 128: 157.4 s | N = 64: 95.22 s | N = 512: 98.04 s |
| mid | e2e | N = 16: 163.3 s | N = 64: 101.6 s | N = 512: 103.7 s |
| mid | full | N = 16: 177.3 s | N = 64: 116 s | N = 256: 123.3 s |
| strict | timed | N = 128: 253 s | N = 512: 149.5 s | N = 512: 143.6 s |
| strict | e2e | N = 128: 259.4 s | N = 512: 155.2 s | N = 512: 150.8 s |
| strict | full | N = 128: 274.5 s | N = 512: 175.5 s | N = 256: 168.8 s |

## Ratios of the best rungs (median W of the first / median W of the second; < 1: the first is faster)

| contrast | threshold | clock | rungs | ratio [95 % CI] | bootstrap p |
|---|---|---|---|---|---|
| ABF + birth-death vs ABF | loose | timed | N 64 vs N 128 | 1.002 [0.510, 1.229] | 0.9178 |
| ABF + SMC-WFR vs ABF | loose | timed | N 64 vs N 128 | 0.996 [0.486, 1.471] | 0.7208 |
| ABF + SMC-WFR vs ABF + birth-death | loose | timed | N 64 vs N 64 | 0.993 [0.795, 1.455] | 0.8886 |
| ABF + birth-death vs ABF | loose | e2e | N 16 vs N 128 | 1.030 [0.483, 2.554] | 0.9820 |
| ABF + SMC-WFR vs ABF | loose | e2e | N 64 vs N 128 | 0.987 [0.513, 1.420] | 0.6968 |
| ABF + SMC-WFR vs ABF + birth-death | loose | e2e | N 64 vs N 16 | 0.958 [0.379, 1.534] | 0.8760 |
| ABF + birth-death vs ABF | loose | full | N 16 vs N 128 | 1.012 [0.529, 2.248] | 0.9636 |
| ABF + SMC-WFR vs ABF | loose | full | N 64 vs N 128 | 0.982 [0.564, 1.338] | 0.6202 |
| ABF + SMC-WFR vs ABF + birth-death | loose | full | N 64 vs N 16 | 0.970 [0.425, 1.442] | 0.9098 |
| ABF + birth-death vs ABF | mid | timed | N 64 vs N 128 | 0.605 [0.408, 0.796] | 0.0038 |
| ABF + SMC-WFR vs ABF | mid | timed | N 512 vs N 128 | 0.623 [0.417, 0.838] | 0.0046 |
| ABF + SMC-WFR vs ABF + birth-death | mid | timed | N 512 vs N 64 | 1.030 [0.846, 1.352] | 0.8592 |
| ABF + birth-death vs ABF | mid | e2e | N 64 vs N 16 | 0.622 [0.319, 1.206] | 0.2692 |
| ABF + SMC-WFR vs ABF | mid | e2e | N 512 vs N 16 | 0.635 [0.329, 1.217] | 0.2904 |
| ABF + SMC-WFR vs ABF + birth-death | mid | e2e | N 512 vs N 64 | 1.021 [0.854, 1.312] | 0.7202 |
| ABF + birth-death vs ABF | mid | full | N 64 vs N 16 | 0.654 [0.349, 1.182] | 0.2694 |
| ABF + SMC-WFR vs ABF | mid | full | N 256 vs N 16 | 0.695 [0.374, 1.215] | 0.2838 |
| ABF + SMC-WFR vs ABF + birth-death | mid | full | N 256 vs N 64 | 1.062 [0.896, 1.212] | 0.3738 |
| ABF + birth-death vs ABF | strict | timed | N 512 vs N 128 | 0.591 [0.403, 0.810] | 0.0002 |
| ABF + SMC-WFR vs ABF | strict | timed | N 512 vs N 128 | 0.568 [0.385, 0.791] | 0.0014 |
| ABF + SMC-WFR vs ABF + birth-death | strict | timed | N 512 vs N 512 | 0.960 [0.829, 1.229] | 0.6060 |
| ABF + birth-death vs ABF | strict | e2e | N 512 vs N 128 | 0.598 [0.410, 0.813] | 0.0000 |
| ABF + SMC-WFR vs ABF | strict | e2e | N 512 vs N 128 | 0.581 [0.397, 0.801] | 0.0014 |
| ABF + SMC-WFR vs ABF + birth-death | strict | e2e | N 512 vs N 512 | 0.972 [0.850, 1.218] | 0.5946 |
| ABF + birth-death vs ABF | strict | full | N 512 vs N 128 | 0.639 [0.445, 0.853] | 0.0002 |
| ABF + SMC-WFR vs ABF | strict | full | N 256 vs N 128 | 0.615 [0.418, 0.806] | 0.0002 |
| ABF + SMC-WFR vs ABF + birth-death | strict | full | N 256 vs N 512 | 0.962 [0.821, 1.119] | 0.4368 |
