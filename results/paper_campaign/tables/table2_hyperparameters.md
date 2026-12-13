# Table 2. Frozen selection hyperparameters

| benchmark | method | κ/κ₀ | σ | engine knobs | κ (first-mode rate) | clip | cap / opportunity | interval | schedule | pilot median ratio | pilot R | pilot ESS min | pilot max family |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 entropic gateway | ABF-Diffusion | 4 | 0.97 | γ 1.5, a 7.487 | 5.977 | ±3 | 8 % | 0.004 t.u. | t ≥ 0, ramp 4 | 0.605 | 1.96 | 0.193 | 0.018 |
| B1 entropic gateway | ABF-Linear | 2 | 0.1 | γ 3 | 2.989 | ±3 | 8 % | 0.004 t.u. | t ≥ 0, ramp 4 | 0.570 | 4.21 | 0.255 | 0.020 |
| B1 entropic gateway | ABF-FR | 2 | 1.35 | γ 5.982 | 2.989 | ±3 | 8 % | 0.004 t.u. | t ≥ 0, ramp 4 | 0.602 | 2.06 | 0.271 | 0.014 |
| B1 entropic gateway | ABF-SMC-FR | – | – | γ 5.982 (= ABF-FR) | – | none | none | 0.004 t.u. | t ≥ 0, ramp 4; 45 cells, systematic resampling | – | – | – | – |
| B2 three-well bi-channel | ABF-Diffusion | 0.0004883 | 0.1 | γ 0.2, a 0.001781 | 9.752e-05 | ±2 | 2 % | 0.01 t.u. | t ≥ 0, ramp 20 | 1.004 | 0.292 | 0.957 | 0.003 |
| B2 three-well bi-channel | ABF-Linear | 0.25 | 2.25 | γ 0.09994 | 0.04993 | ±2 | 2 % | 0.01 t.u. | t ≥ 0, ramp 20 | 1.037 | 0.281 | 0.895 | 0.004 |
| B2 three-well bi-channel | ABF-FR | 0.125 | 0.88 | γ 0.02776 | 0.02497 | ±2 | 2 % | 0.01 t.u. | t ≥ 0, ramp 20 | 1.028 | 0.224 | 0.940 | 0.003 |
| B2 three-well bi-channel | ABF-SMC-FR | – | – | γ 0.02776 (= ABF-FR) | – | none | none | 0.01 t.u. | t ≥ 0, ramp 20; 30 cells, systematic resampling | – | – | – | – |
| B3 ethane / LTA 150 K | ABF-Diffusion | 4 | 1.18 | γ 0.2, a 7.984 | 0.796 | ±2 | 2 % | 5 steps | step ≥ 20,000, no ramp | 0.296 | 0.861 | 0.376 | 0.012 |
| B3 ethane / LTA 150 K | ABF-Linear | 8 | 1.18 | γ 3.194 | 1.592 | ±2 | 2 % | 5 steps | step ≥ 20,000, no ramp | 0.208 | 0.942 | 0.252 | 0.019 |
| B3 ethane / LTA 150 K | ABF-FR | 8 | 1.18 | γ 3.194 | 1.592 | ±2 | 2 % | 5 steps | step ≥ 20,000, no ramp | 0.195 | 0.911 | 0.252 | 0.020 |
| B3 ethane / LTA 150 K | ABF-SMC-FR | – | – | γ 3.194 (= ABF-FR) | – | none | none | 5 steps | step ≥ 20,000, no ramp; 45 cells, systematic resampling | – | – | – | – |
| B4 alanine dipeptide, $\xi=\phi$ | ABF-Diffusion | 1 | 0.67 | γ 0.05, a 1.238 | 0.04944 | ±2 | 5 % | 0.5 ps | t ≥ 0, no ramp | 0.865 | 0.861 | 0.782 | 0.003 |
| B4 alanine dipeptide, $\xi=\phi$ | ABF-Linear | 1 | 0.67 | γ 0.06188 | 0.04944 | ±2 | 5 % | 0.5 ps | t ≥ 0, no ramp | 0.855 | 0.682 | 0.806 | 0.003 |
| B4 alanine dipeptide, $\xi=\phi$ | ABF-FR | 1 | 0.15 | γ 0.05 | 0.04944 | ±2 | 5 % | 0.5 ps | t ≥ 0, no ramp | 0.858 | 0.697 | 0.811 | 0.003 |
| B4 alanine dipeptide, $\xi=\phi$ | ABF-SMC-FR | – | – | γ 0.05 (= ABF-FR) | – | none | none | 0.5 ps | t ≥ 0, no ramp; 24 cells, systematic resampling | – | – | – | – |
| B5 alanine dipeptide, $\xi=\psi$ | ABF-Diffusion | 0.125 | 1.18 | γ 0.05, a 0.248 | 0.00618 | ±2 | 5 % | 0.5 ps | t ≥ 0, no ramp | 1.001 | 0.0334 | 0.991 | 0.001 |
| B5 alanine dipeptide, $\xi=\psi$ | ABF-Linear | 0.125 | 0.15 | γ 0.00625 | 0.00618 | ±2 | 5 % | 0.5 ps | t ≥ 0, no ramp | 1.003 | 0.0457 | 0.981 | 0.001 |
| B5 alanine dipeptide, $\xi=\psi$ | ABF-FR | 0.125 | 0.67 | γ 0.007735 | 0.00618 | ±2 | 5 % | 0.5 ps | t ≥ 0, no ramp | 1.003 | 0.0317 | 0.991 | 0.001 |
| B5 alanine dipeptide, $\xi=\psi$ | ABF-SMC-FR | – | – | γ 0.007735 (= ABF-FR) | – | none | none | 0.5 ps | t ≥ 0, no ramp; 24 cells, systematic resampling | – | – | – | – |
| B6 alanine dipeptide, $\xi=(\phi,\psi)$ | ABF-Diffusion | 0.25 | 1.18 | γ 0.05, a 0.4959 | 0.01236 | ±2 | 5 % | 0.5 ps | t ≥ 0, no ramp | 1.001 | 0.103 | 0.965 | 0.001 |
| B6 alanine dipeptide, $\xi=(\phi,\psi)$ | ABF-Linear | 2 | 1.18 | γ 0.1984 | 0.09888 | ±2 | 5 % | 0.5 ps | t ≥ 0, no ramp | 0.978 | 0.902 | 0.713 | 0.003 |
| B6 alanine dipeptide, $\xi=(\phi,\psi)$ | ABF-FR | 0.25 | 1.18 | γ 0.0248 | 0.01236 | ±2 | 5 % | 0.5 ps | t ≥ 0, no ramp | 1.004 | 0.0854 | 0.971 | 0.001 |
| B6 alanine dipeptide, $\xi=(\phi,\psi)$ | ABF-SMC-FR | – | – | γ 0.0248 (= ABF-FR) | – | none | none | 0.5 ps | t ≥ 0, no ramp; 12 × 12 cells, systematic resampling | – | – | – | – |

* Source: results/paper_campaign/calibration/frozen.json (freeze commit 2cbc77e7) and the decision files; κ/κ₀ is the dose on the common first-mode axis (plan §4.1; κ₀ = the accepted FR rate at σ₀), κ = γ m(σ) (FR, Linear) or γ a λ₁ m(σ) (Diffusion), m(σ) = exp(−λ₁σ²/2).
* ABF-SMC-FR is not tuned: it runs at the frozen nominal FR rate $\gamma_{\rm FR}$ with fixed cells and no KDE, clip or cap.
* Pilot columns: medians over 8 pilot seeds of $\bar I_F$(rung) / $\bar I_F$(ABF), turnover R = replacements / N, the minimum windowed ancestor ESS/N and the maximum windowed family share (safety: ESS ≥ 0.15, family ≤ 0.10).
* KDE: image kernel (exact heat kernel) on every benchmark; scores centred as in plan §1 (gateway and B2 FR/Linear KL-centred, not recentred).
