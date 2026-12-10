# Alanine dipeptide (xi = phi) on one A100: prod tables

**Hardware (prod, from the 248 records):** NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713 (16-core PBS job); NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713 (32-core PBS job).  Driver 580.178.04; torch 2.6.0+cu124; 12 GPU node(s), 16 distinct A100 card(s).  The engine runs on the GPU; the host process (Python, kernel launches, CUDA-graph replay) is pinned to 2 CPU core(s).

Budget B = 204,800,000 walker-steps (N x T = 204.8 walker-ns), wall cap 900 s per run.  W = wall seconds from the engine's timed start to persistent accuracy (e_F <= threshold at every later save); thresholds loose 0.8, mid 0.5, strict 0.35 kJ/mol.  Median [25 %, 75 %] over the seeds; a run that never reaches the threshold counts as infinitely slow.

| N | T_N (ps) | method | hardware | seeds | capped runs | simulated per walker (ps) | run wall (s) | ms / step | final e_F | W_loose | **W_mid** | W_strict | censored (loose / mid / strict) | events |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 204800 | ABF | A100-SXM4-40GB + 2 host cores | 8 | 8 | 284 | 907 | 3.25 | 0.555 | 437 [322, not reached] | **not reached [420, not reached]** | not reached [not reached, not reached] | 3 / 4 / 6 | 0 |
| 4 | 51200 | ABF | A100-SXM4-40GB + 2 host cores | 8 | 8 | 288 | 909 | 3.17 | 0.259 | 96.6 [89.5, 331] | **328 [205, 575]** | 581 [296, 911] | 0 / 0 / 1 | 0 |
| 4 | 51200 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 8 | 8 | 272 | 906 | 3.32 | 0.258 | 111 [88.8, 338] | **389 [213, 591]** | 653 [293, not reached] | 0 / 0 / 2 | 0 |
| 4 | 51200 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 8 | 8 | 272 | 908 | 3.34 | 0.238 | 123 [94.4, 192] | **208 [155, 595]** | 404 [302, 759] | 0 / 1 / 1 | 2 |
| 16 | 12800 | ABF | A100-SXM4-40GB + 2 host cores | 8 | 8 | 274 | 906 | 3.32 | 0.201 | 78.7 [71.6, 90.8] | **108 [96.1, 129]** | 194 [110, 418] | 0 / 0 / 0 | 0 |
| 16 | 12800 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 8 | 8 | 276 | 908 | 3.31 | 0.192 | 81.7 [76.7, 96.2] | **109 [103, 133]** | 188 [123, 415] | 0 / 0 / 0 | 0 |
| 16 | 12800 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 8 | 8 | 280 | 904 | 3.20 | 0.167 | 101 [85.5, 147] | **183 [135, 246]** | 276 [205, 408] | 0 / 0 / 1 | 40 |
| 64 | 3200 | ABF | A100-SXM4-40GB + 2 host cores | 8 | 8 | 274 | 904 | 3.31 | 0.196 | 80.1 [77.5, 114] | **219 [174, 243]** | 325 [237, 508] | 0 / 0 / 0 | 0 |
| 64 | 3200 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 8 | 8 | 268 | 906 | 3.38 | 0.161 | 94.2 [89.8, 97.4] | **133 [116, 153]** | 197 [159, 259] | 0 / 0 / 0 | 132 |
| 64 | 3200 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 8 | 8 | 280 | 905 | 3.27 | 0.164 | 77.7 [72.8, 83.4] | **119 [93.3, 150]** | 161 [131, 234] | 0 / 0 / 0 | 184 |
| 128 | 1600 | ABF | A100-SXM4-40GB + 2 host cores | 8 | 8 | 270 | 908 | 3.36 | 0.217 | 142 [80.9, 148] | **240 [162, 268]** | 370 [256, 523] | 0 / 0 / 0 | 0 |
| 128 | 1600 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 8 | 8 | 272 | 905 | 3.34 | 0.192 | 83.9 [77, 94.1] | **163 [146, 177]** | 228 [203, 331] | 0 / 0 / 0 | 222 |
| 128 | 1600 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 8 | 8 | 278 | 905 | 3.26 | 0.163 | 78.9 [76.1, 81.6] | **132 [104, 195]** | 218 [161, 279] | 0 / 0 / 0 | 296 |
| 256 | 800 | ABF | A100-SXM4-40GB + 2 host cores | 8 | 8 | 264 | 910 | 3.45 | 0.178 | 138 [70.4, 144] | **209 [169, 224]** | 297 [254, 328] | 0 / 0 / 0 | 0 |
| 256 | 800 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 8 | 8 | 264 | 910 | 3.45 | 0.163 | 82.9 [78.9, 86.9] | **132 [121, 151]** | 199 [163, 228] | 0 / 0 / 0 | 364 |
| 256 | 800 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 8 | 8 | 264 | 906 | 3.43 | 0.159 | 82.9 [81.4, 83.2] | **125 [114, 133]** | 167 [166, 202] | 0 / 0 / 0 | 478 |
| 512 | 400 | ABF | A100-SXM4-40GB + 2 host cores | 8 | 8 | 255 | 903 | 3.55 | 0.197 | 134 [81.8, 143] | **224 [204, 241]** | 332 [287, 353] | 0 / 0 / 0 | 0 |
| 512 | 400 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 8 | 8 | 264 | 902 | 3.42 | 0.161 | 80.2 [78.3, 81.9] | **125 [115, 132]** | 184 [171, 192] | 0 / 0 / 0 | 626 |
| 512 | 400 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 8 | 8 | 261 | 904 | 3.45 | 0.160 | 79.6 [75.8, 81.3] | **127 [113, 139]** | 188 [171, 199] | 0 / 0 / 0 | 759 |
| 1024 | 200 | ABF | A100-SXM4-40GB + 2 host cores | 8 | 0 | 200 | 754 | 3.77 | 0.206 | 85.7 [78.9, 119] | **225 [212, 234]** | 337 [313, 344] | 0 / 0 / 0 | 0 |
| 1024 | 200 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 8 | 0 | 200 | 756 | 3.78 | 0.165 | 83.9 [79.4, 85.2] | **128 [112, 135]** | 184 [166, 199] | 0 / 0 / 0 | 942 |
| 1024 | 200 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 8 | 0 | 200 | 754 | 3.77 | 0.164 | 84.5 [80.1, 87.2] | **122 [117, 126]** | 182 [169, 196] | 0 / 0 / 0 | 1115 |
| 2048 | 100 | ABF | A100-SXM4-40GB + 2 host cores | 8 | 0 | 100 | 415 | 4.15 | 0.295 | 86.6 [84.8, 88.4] | **224 [212, 235]** | 335 [317, 344] | 0 / 0 / 0 | 0 |
| 2048 | 100 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 8 | 0 | 100 | 415 | 4.15 | 0.211 | 85.8 [84.2, 86.5] | **122 [120, 125]** | 179 [174, 189] | 0 / 0 / 0 | 1370 |
| 2048 | 100 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 8 | 0 | 100 | 419 | 4.19 | 0.208 | 88.7 [88.2, 89.3] | **128 [126, 133]** | 190 [177, 196] | 0 / 0 / 0 | 1518 |
| 4096 | 50 | ABF | A100-SXM4-40GB + 2 host cores | 8 | 0 | 50 | 255 | 5.11 | 0.534 | 109 [105, 111] | **not reached [not reached, not reached]** | not reached [not reached, not reached] | 0 / 7 / 8 | 0 |
| 4096 | 50 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 8 | 0 | 50 | 255 | 5.10 | 0.323 | 107 [106, 108] | **156 [154, 157]** | 231 [222, 233] | 0 / 0 / 0 | 2214 |
| 4096 | 50 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 8 | 0 | 50 | 254 | 5.06 | 0.329 | 108 [105, 110] | **158 [156, 159]** | 233 [231, 235] | 0 / 0 / 0 | 2424 |
| 8192 | 25 | ABF | A100-SXM4-40GB + 2 host cores | 8 | 0 | 25 | 186 | 7.41 | 0.733 | 157 [154, 161] | **not reached [not reached, not reached]** | not reached [not reached, not reached] | 0 / 8 / 8 | 0 |
| 8192 | 25 | ABF + birth-death | A100-SXM4-40GB + 2 host cores | 8 | 0 | 25 | 186 | 7.43 | 0.634 | 156 [154, 157] | **not reached [not reached, not reached]** | not reached [not reached, not reached] | 0 / 8 / 8 | 3056 |
| 8192 | 25 | ABF + SMC-WFR | A100-SXM4-40GB + 2 host cores | 8 | 0 | 25 | 185 | 7.40 | 0.637 | 157 [155, 158] | **not reached [not reached, not reached]** | not reached [not reached, not reached] | 0 / 8 / 8 | 3328 |

## Best rung per method (exploratory: chosen and estimated on the same seeds)

| threshold | clock | ABF | ABF + birth-death | ABF + SMC-WFR |
|---|---|---|---|---|
| loose | timed | N = 16, A100-SXM4-40GB, 2 host cores: 78.72 s | N = 512, A100-SXM4-40GB, 2 host cores: 80.15 s | N = 64, A100-SXM4-40GB, 2 host cores: 77.68 s |
| loose | e2e | N = 16, A100-SXM4-40GB, 2 host cores: 82.67 s | N = 512, A100-SXM4-40GB, 2 host cores: 85.7 s | N = 64, A100-SXM4-40GB, 2 host cores: 81.47 s |
| loose | full | N = 16, A100-SXM4-40GB, 2 host cores: 96.57 s | N = 16, A100-SXM4-40GB, 2 host cores: 99.56 s | N = 64, A100-SXM4-40GB, 2 host cores: 95.66 s |
| mid | timed | N = 16, A100-SXM4-40GB, 2 host cores: 108 s | N = 16, A100-SXM4-40GB, 2 host cores: 108.8 s | N = 64, A100-SXM4-40GB, 2 host cores: 119.4 s |
| mid | e2e | N = 16, A100-SXM4-40GB, 2 host cores: 111.6 s | N = 16, A100-SXM4-40GB, 2 host cores: 112.6 s | N = 64, A100-SXM4-40GB, 2 host cores: 123.7 s |
| mid | full | N = 16, A100-SXM4-40GB, 2 host cores: 125.4 s | N = 16, A100-SXM4-40GB, 2 host cores: 126.3 s | N = 64, A100-SXM4-40GB, 2 host cores: 139.5 s |
| strict | timed | N = 16, A100-SXM4-40GB, 2 host cores: 194.5 s | N = 2048, A100-SXM4-40GB, 2 host cores: 178.7 s | N = 64, A100-SXM4-40GB, 2 host cores: 160.6 s |
| strict | e2e | N = 16, A100-SXM4-40GB, 2 host cores: 198.4 s | N = 512, A100-SXM4-40GB, 2 host cores: 187.2 s | N = 64, A100-SXM4-40GB, 2 host cores: 165.1 s |
| strict | full | N = 16, A100-SXM4-40GB, 2 host cores: 212.1 s | N = 512, A100-SXM4-40GB, 2 host cores: 204.8 s | N = 64, A100-SXM4-40GB, 2 host cores: 179.3 s |

## Ratios of the best rungs (median W of the first / median W of the second; < 1: the first is faster)

| contrast | threshold | clock | rungs | ratio [95 % CI] | bootstrap p |
|---|---|---|---|---|---|
| ABF + birth-death vs ABF | loose | timed | N 512 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 1.018 [0.778, 1.162] | 0.7734 |
| ABF + SMC-WFR vs ABF | loose | timed | N 64 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 0.987 [0.754, 1.192] | 0.8708 |
| ABF + SMC-WFR vs ABF + birth-death | loose | timed | N 64 vs N 512 (both A100-SXM4-40GB, 2 host cores) | 0.969 [0.863, 1.149] | 0.4740 |
| ABF + birth-death vs ABF | loose | e2e | N 512 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 1.037 [0.794, 1.170] | 0.5836 |
| ABF + SMC-WFR vs ABF | loose | e2e | N 64 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 0.985 [0.767, 1.189] | 0.9158 |
| ABF + SMC-WFR vs ABF + birth-death | loose | e2e | N 64 vs N 512 (both A100-SXM4-40GB, 2 host cores) | 0.951 [0.872, 1.123] | 0.3650 |
| ABF + birth-death vs ABF | loose | full | N 16 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 1.031 [0.826, 1.257] | 0.5808 |
| ABF + SMC-WFR vs ABF | loose | full | N 64 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 0.991 [0.799, 1.184] | 0.9664 |
| ABF + SMC-WFR vs ABF + birth-death | loose | full | N 64 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 0.961 [0.820, 1.152] | 0.4422 |
| ABF + birth-death vs ABF | mid | timed | N 16 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 1.007 [0.722, 1.467] | 0.8054 |
| ABF + SMC-WFR vs ABF | mid | timed | N 64 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 1.106 [0.723, 1.534] | 0.7224 |
| ABF + SMC-WFR vs ABF + birth-death | mid | timed | N 64 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 1.098 [0.710, 1.488] | 0.8058 |
| ABF + birth-death vs ABF | mid | e2e | N 16 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 1.009 [0.730, 1.458] | 0.8024 |
| ABF + SMC-WFR vs ABF | mid | e2e | N 64 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 1.108 [0.734, 1.518] | 0.6632 |
| ABF + SMC-WFR vs ABF + birth-death | mid | e2e | N 64 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 1.098 [0.722, 1.474] | 0.7914 |
| ABF + birth-death vs ABF | mid | full | N 16 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 1.007 [0.751, 1.404] | 0.8030 |
| ABF + SMC-WFR vs ABF | mid | full | N 64 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 1.112 [0.761, 1.462] | 0.6244 |
| ABF + SMC-WFR vs ABF + birth-death | mid | full | N 64 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 1.104 [0.750, 1.427] | 0.7738 |
| ABF + birth-death vs ABF | strict | timed | N 2048 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 0.919 [0.385, 1.698] | 0.6736 |
| ABF + SMC-WFR vs ABF | strict | timed | N 64 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 0.826 [0.309, 1.924] | 0.7216 |
| ABF + SMC-WFR vs ABF + birth-death | strict | timed | N 64 vs N 2048 (both A100-SXM4-40GB, 2 host cores) | 0.899 [0.689, 1.438] | 0.8032 |
| ABF + birth-death vs ABF | strict | e2e | N 512 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 0.944 [0.394, 1.714] | 0.7266 |
| ABF + SMC-WFR vs ABF | strict | e2e | N 64 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 0.832 [0.318, 1.898] | 0.7216 |
| ABF + SMC-WFR vs ABF + birth-death | strict | e2e | N 64 vs N 512 (both A100-SXM4-40GB, 2 host cores) | 0.882 [0.682, 1.425] | 0.7494 |
| ABF + birth-death vs ABF | strict | full | N 512 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 0.965 [0.421, 1.668] | 0.8310 |
| ABF + SMC-WFR vs ABF | strict | full | N 64 vs N 16 (both A100-SXM4-40GB, 2 host cores) | 0.846 [0.339, 1.798] | 0.7216 |
| ABF + SMC-WFR vs ABF + birth-death | strict | full | N 64 vs N 512 (both A100-SXM4-40GB, 2 host cores) | 0.876 [0.693, 1.368] | 0.6612 |
