# Table 4c. Experiment II, alanine φ: speed-up against the strong-ABF arm ABF-w10 (secondary; NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713)

| system | view | contrast | N | hardware per run | seeds | S loose [95 % CI] | S mid [95 % CI] | S strict [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| B4 alanine dipeptide, $\xi=\phi$ | fixed replica | ABF-Diffusion vs ABF-w10 | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | incomplete | incomplete | incomplete |
|  |  | ABF-Linear vs ABF-w10 | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | incomplete | incomplete | incomplete |
|  |  | ABF-FR vs ABF-w10 | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | incomplete | incomplete | incomplete |
|  |  | ABF-SMC-FR vs ABF-w10 | 2048 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | incomplete | incomplete | incomplete |
|  | best allocation | ABF-Diffusion vs ABF-w10 | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 4/16 | incomplete | incomplete | incomplete |
|  |  | ABF-Linear vs ABF-w10 | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 1/16 | incomplete | incomplete | incomplete |
|  |  | ABF-FR vs ABF-w10 | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 3/16 | incomplete | incomplete | incomplete |
|  |  | ABF-SMC-FR vs ABF-w10 | 1024 | A100-SXM4-40GB + 2 EPYC 7713 cores | 1/16 | incomplete | incomplete | incomplete |

* S as in Table 4b with ABF-w10 as the reference (wc_alanine.SPEEDUP_REFS, secondary, descriptive); hardware: NVIDIA A100-SXM4-40GB + 2 host cores of AMD EPYC 7713 per run.
