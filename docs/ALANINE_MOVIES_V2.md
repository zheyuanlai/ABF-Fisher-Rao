# Alanine dipeptide movies v2: ABF vs ABF + Fisher–Rao on the Ramachandran plane

Three movies, one per collective variable: ξ = φ, ξ = ψ and ξ = (φ, ψ). Each shows the same seed run twice, with ABF
on the left and ABF + FR on the right. They replace the October movies (`results/alanine_movie/`), which were made
before the 1-D engine fix (`docs/ALANINE_1D_V2_AUDIT.md`) and at a different FR dose.

| movie | what it shows | 16-seed contrast (paired ΔI_F[1, 100], FR vs ABF) |
|---|---|---|
| `results/alanine_movie_v2/phi/alanine_phi_abf_vs_fr.mp4` (1280×1480, 28.6 s) | the C7ax → C5 reallocation and why it fixes the C5–C7eq shoulder's mean force | −12.6 % [−13.9, −10.9], 16/16 |
| `results/alanine_movie_v2/psi/alanine_psi_abf_vs_fr.mp4` (1280×1120, 28.6 s) | an incomplete CV: FR flattens ψ but cannot move the hidden φ, and slows it | +0.4 % [+0.4, +0.5], 1/16 (neutral on F; hidden φ > 0 mass −22 %, 16/16) |
| `results/alanine_movie_v2/2d/alanine_2d_abf_vs_fr.mp4` (1280×1120, 28.6 s) | the full CV: the same island flood and the same FR flow, but nothing hidden for FR to supply | −0.1 % [−0.9, +1.2], 8/16 (neutral) |

Analysis and predictions: `docs/ALANINE_BURNIN.md` §§10–11. Provenance accounting:
`results/alanine_movie_v2/provenance/PROVENANCE.md`.

## Runs

* Vacuum Ace-Ala-Nme, ff14SB, 300 K, BAOAB dt 1 fs, γ 1 ps⁻¹; 2048 walkers, 100 ps, all started in C7eq.
* Histogram ABF with a 5 ps ramp. FR: uniform target on ξ, rate 0.05, every 0.5 ps, from 0.5 ps.
* These are the Stage C block-A arms (seeds 100–115) re-run with output-only records. Configs
  `configs/alanine_movie/alanine_movie_v2{,_2d}.yaml`; each stage hashes equal to its Stage C arm. The runs are a
  statistical replicate of Stage C, not a bitwise one (GPU round-off, `docs/ALANINE_BURNIN.md` §10.3).
* Both arms use the same ramp (5 ps), so the two columns differ only by FR. The study's confirmatory comparison was
  against the best ABF (ramp 10): −11.6 % on ξ = φ, 32/32 (§9.2).
* **Movie seed.** Chosen before the runs (`results/alanine_burnin/movie_seed_choice.json`): the seed whose Stage C
  paired ΔI_F is closest to the block median. Its walkers are saved every 0.1 ps.
* **Frames.** Every 0.1 ps up to 40 ps (slow motion), then every 0.5 ps ("playback 5× faster" at the top right);
  20 fps; the last frame is held for 2.5 s.

## What each panel shows

* **Top: Ramachandran plane.** Every walker (φ, ψ) over the reference free energy F(φ, ψ) (dark blue = low F, white
  = high, steps of 4 kJ/mol, white above 56). The angles are periodic. In the FR column:
  * white dots = walkers FR never replaced;
  * lime dots = walkers FR gave birth to in C5; orange dots = walkers born elsewhere;
  * red × = an FR death, lime ring = an FR birth (each fades over 0.5 ps);
  * the box at the bottom right counts deaths and births so far.
* **Second row: histogram of ξ / uniform.** The walkers' marginal on ξ against the uniform target (dashed). Bars
  above 3 are clipped (▲). For ξ = (φ, ψ) it is a 12 × 12 heat map of log₂(histogram / uniform).
* **Mechanism row (ξ = φ only).**
  * *C7ax island* (45° ≤ φ < 90°): percentage of walkers, ABF blue, ABF + FR orange; FR's deaths there so far.
  * *C5* (φ < −105° or φ ≥ 135°): percentage of walkers; the lime band is the part of FR's C5 population that FR
    gave birth to; FR's births there so far.
  * *Hidden ψ at the shoulder* (φ cells −104° to −93°): fraction of the shoulder walkers with β-type ψ (ψ ≥ 110° or
    ψ < −150°), averaged over 1 ps. The lime band is the part carried by walkers born in C5. The dotted line is the
    target 0.45: ψ at equilibrium in each φ cell, φ flat across the four cells. (The unbiased-equilibrium value 0.38
    is not what flat-φ walkers converge to; `docs/ALANINE_BURNIN.md` §11.3.)
* **Bottom row: convergence of the movie seed.** Revealed up to the current time, log scale.
  * *Free energy e_F*: aligned L2 error against the reference, equilibrium-weighted (solid). For ξ = φ the
    uniformly weighted error is dashed.
  * *Mean force e_F′*: equilibrium-weighted error of the mean force.
  * *Marginal e_ξ*: total variation between the walkers' histogram and uniform; dotted = the finite-N floor.

## ξ = φ: what to watch (seed 112; its ΔI_F −12.4 %, block median −12.6 %)

1. **0–5 ps, ramp.** The bias switches on gradually. Both columns start from the same walkers. FR is active from
   0.5 ps; by 5 ps it has replaced about 6 % of them.
2. **5–12 ps, the island floods.** The new bias pushes walkers over the barrier at φ ≈ 0 into the C7ax island
   (φ > 0 holds about 90 % of walkers at 12 ps in both columns). C5 empties to under 10 %.
3. **8–30 ps, FR reallocates.** FR removes walkers from the island and its barriers and copies walkers in C5 and the
   shoulder. Over 5–30 ps, 71 % of deaths are in the island and 100 % are at φ ∈ [−30°, 135°); 51 % of births are
   in C5 and 24 % in the shoulder (16 seeds). ABF's walkers must instead cross the barriers back. FR's C5 population
   is ahead of ABF's from about 8 to 28 ps (by 5 % of all walkers at 15–20 ps). The lime band, walkers FR gave
   birth to in C5, is about the size of that lead.
4. **10–30 ps, the shoulder gets its hidden ψ.** Walkers born in C5 bring β-type ψ to the shoulder at φ ≈ −98°.
   Over 15–30 ps the shoulder's β fraction is 0.31 in ABF and 0.42 in ABF + FR (target 0.45). Walkers born in C5
   carry 72 % of FR's excess β samples there. The mean-force curves separate from about 10 ps on; e_F separates
   after about 25 ps.
5. **After 30 ps, ABF catches up on populations, not on the error.** ABF's C5 passes uniform (33 %) at 40 ps and
   reaches 38 % at 60 ps; FR's stays at 27–31 %, and FR's island stays slightly over-filled. FR's walkers follow a
   bias that still holds the island too low in F; ABF's walkers lag a bias that already over-corrects toward C5
   (§10). Both shoulders approach 0.45. FR's equilibrium-weighted errors stay lower to the end (16 seeds: e_F
   −27 %, e_F′ −40 % at 100 ps).
6. **What FR does not fix.** The dashed (uniformly weighted) e_F is *worse* with FR (16 seeds: +10.5 % integrated,
   0/16), and the marginal's TV is worse after 30 ps. Both come from the two barriers around the island, which hold
   about 1 % of the equilibrium weight. FR's bias keeps the error from the 0–10 ps flood there, while ABF's lagging
   walkers cancel it (§10). The gain is where the molecule lives, not everywhere on the circle.

## ξ = ψ: what to watch (seed 111)

Here φ is hidden: the bias acts on ψ only. There is no mechanism row; the box at the bottom left of each plane gives
the share of walkers at φ > 0. The FR counters still split deaths and births by the φ regions of the ξ = φ movie
("island" = 45° ≤ φ < 90°, "C5" by φ). The numbers below are 16-seed medians from these runs.

1. **The walkers stay at φ < 0.** ABF flattens ψ within the C5/C7eq/αR basin. The C7ax island (φ ≈ 75°,
   ψ ≈ −65°) can only be reached across φ barriers that the bias does not touch. At 100 ps 8.7 % of ABF's walkers
   are at φ > 0.
2. **FR flattens ψ faster.** TV to uniform −12.4 % over 5–30 ps, 16/16 seeds (watch ABF's histogram humps at
   10–30 ps).
3. **The free energy does not improve.** e_F +0.4 %, e_F′ +0.9 % (1/16 seeds better). Both arms sit at
   e_F ≈ 2.2 kJ/mol: they learn the φ < 0 conditional of F(ψ), not F(ψ) itself, and only crossing in φ fixes
   that.
4. **FR slows the hidden coordinate.** φ > 0 mass −21.9 % integrated over the run, 16/16 seeds; 0.087 vs 0.063 at
   100 ps (Stage C: 0.090 vs 0.064). Birth–death on ψ leaves the φ-distribution within each ψ bin unchanged, so it
   cannot carry walkers over the φ barrier; it only reshuffles them along ψ (`docs/ALANINE_BURNIN.md` §9.2–9.3).
5. So ξ = ψ is the counterexample in its plainest form: a flatter marginal with no better free energy.

## ξ = (φ, ψ): what to watch (seed 104)

Both angles are biased. The second row is a 12 × 12 heat map of log₂(histogram / uniform); much of the torus is
sterically excluded, so the marginal's TV floor (dotted, 0.105) is higher than in 1-D. The numbers below are 16-seed
medians from these runs.

1. **The same flood.** At 12 ps, 85 % (ABF) and 84 % (FR) of the movie seed's walkers are at φ > 0, as in the
   ξ = φ movie.
2. **The same kind of FR flow.** FR kills walkers in the over-filled island (469 of the seed's 1 314 deaths) and
   gives birth in C5 (542 births) and elsewhere.
3. **No effect on anything that is scored.** e_F −0.1 % (8/16), e_F′ −0.5 % (9/16), TV +0.2 % (6/16); the
   uniformly weighted e_F is +1.5 % (4/16). Both marginals reach the TV floor by about 30 ps.
4. **Why the ξ = φ mechanism does not carry over.** With ψ in the CV, the shoulder's β/α mix is resolved by the
   grid: each (φ, ψ) cell has its own mean force, and the coordinates left unbiased relax fast. Walkers born in C5
   bring no information the estimator lacks, so moving them sooner changes nothing. This is the condition in
   `docs/ALANINE_BURNIN.md` §10.4: FR helps only when the region it fills carries hidden-coordinate information the
   estimator is missing.

## Reproduce

Runs (one GPU each, about 40 min for a 1-D arm, about 50 min for a 2-D arm; `abffr` env):

```bash
python -u scripts/run_alanine_1d_study.py --config configs/alanine_movie/alanine_movie_v2.yaml --stage V_phi_fr --init-cache results/alanine_burnin/init/init_c7eq_seeds100-115_N2048.npz --cuda-graph
```

(likewise `V_phi_abf`, `V_psi_fr`, `V_psi_abf`; for ξ = (φ, ψ) `scripts/run_alanine_study.py` with
`alanine_movie_v2_2d.yaml` and `V2d_fr`, `V2d_abf`). Movies and provenance:

```bash
python scripts/make_alanine_movie_v2.py --case phi --workers 32
```

```bash
python scripts/analyze_alanine_provenance.py
```

The raw records (`results/alanine_movie_v2/V_*/raw/*.npz`) are not in git.
