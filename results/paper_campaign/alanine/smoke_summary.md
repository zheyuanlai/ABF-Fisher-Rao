# Alanine smoke summary (medians over the seeds of the batch)

| stage | method | R x N | I_F eq | I_F u | e_F eq (end) | events / N | near-clip | cap-hit | ESS age min | ms / step | peak GiB | psi: phi>0 frac end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| smoke_phi | abf | 16 x 2048 | 4.52 | 10.1 | 2.49 | 0 | 0 | 0 | 1 | 23.3 | 1.06 | – |
| smoke_phi | fr_uniform | 16 x 2048 | 4.47 | 10 | 2.42 | 0.142 | 0.0345 | 0 | 0.851 | 23.2 | 1.06 | – |
| smoke_phi | linear_uniform | 16 x 2048 | 4.39 | 9.99 | 2.39 | 0.275 | 0.148 | 0 | 0.749 | 23.2 | 1.06 | – |
| smoke_phi | diffusion_uniform | 16 x 2048 | 4.46 | 10.1 | 2.46 | 0.35 | 0.294 | 0 | 0.717 | 23.2 | 1.06 | – |
| smoke_phi | smc_uniform | 16 x 2048 | 4.49 | 10.1 | 2.45 | 0.165 | 0 | 0 | 0.835 | 23.3 | 1.06 | – |
| smoke_psi | abf | 16 x 2048 | 2.38 | 6.98 | 2.37 | 0 | 0 | 0 | 1 | 23.2 | 1.05 | 0.0122 |
| smoke_psi | fr_uniform | 16 x 2048 | 2.37 | 6.93 | 2.36 | 0.0652 | 0.00535 | 0 | 0.919 | 23.2 | 1.05 | 0.0117 |
| smoke_psi | linear_uniform | 16 x 2048 | 2.36 | 6.96 | 2.35 | 0.0876 | 0.00206 | 0 | 0.883 | 23.2 | 1.05 | 0.012 |
| smoke_psi | diffusion_uniform | 16 x 2048 | 2.37 | 6.97 | 2.37 | 0.359 | 0.273 | 0 | 0.721 | 23.2 | 1.05 | 0.0122 |
| smoke_psi | smc_uniform | 16 x 2048 | 2.36 | 6.92 | 2.35 | 0.0708 | 0 | 0 | 0.909 | 23.2 | 1.05 | 0.0122 |
| smoke_2d | abf | 8 x 2048 | 4.21 | 7.79 | 1.85 | 0 | 0 | 0 | 1 | 18.1 | 2.27 | – |
| smoke_2d | fr_uniform | 8 x 2048 | 4.25 | 7.91 | 1.92 | 0.151 | 0.0336 | 0 | 0.863 | 18.1 | 2.27 | – |
| smoke_2d | linear_uniform | 8 x 2048 | 4.14 | 7.7 | 1.84 | 0.32 | 0.227 | 0 | 0.723 | 18.1 | 2.27 | – |
| smoke_2d | diffusion_uniform | 8 x 2048 | 4.17 | 7.73 | 1.82 | 0.412 | 0.403 | 0 | 0.71 | 18.1 | 2.27 | – |
| smoke_2d | smc_uniform | 8 x 2048 | 4.1 | 7.62 | 1.79 | 0.175 | 0 | 0 | 0.846 | 18.1 | 2.27 | – |

problems: 0
