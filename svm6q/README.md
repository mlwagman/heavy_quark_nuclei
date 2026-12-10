# svm6q: fully heavy dibaryons and tetraquarks in pNRQCD at LO and NLO

Stochastic variational method (SVM) with explicitly correlated Gaussians over the full colour-singlet space
times spin, antisymmetrised over identical quarks (720 permutations for six quarks).
H = Σ p²/2m + Σ_{i<j} T_i·T_j α_V(r_ij)/r_ij at LO or NLO (fixed order, μ0 = 4 α_s(μ0) m).
Energies are variational upper bounds with no statistical error. Atomic units: (2/3)α_s = m = 1.

## Results

**Heavy-quark limit (LO, any quark mass)** (`results/6b_LO.log`, K = 1500, α = 0.3 in units of m):
E_6Q − 2E_Ω ≤ −0.0275 a.u. = −1.28% of |2E_Ω|, i.e. B ≥ 0.0122 α_s² m_Q, with E_Ω = −1.0717794 a.u. (converged to 1e−8).
At equal masses, quarks of two flavours bind as strongly as identical ones: `hybrid.py` (union of the 6b basis and a
flavour-antisymmetrised basis) lowers the energy by 2e−7 m, < 0.02% of B.

**Colour structure** (`colour.py` on the 655k LO samples, `plots/fig_colour.py`): Σ_j⟨T_i·T_j⟩ = −C_F to 1e−15;
17% of the colour charge that neutralises a quark sits on the other baryon (= 3/4 × the 22.6% hidden-colour weight);
colour Casimir through the midplane 0.665 against 0.195 for two colour-singlet baryons at the same positions.

**Real quark masses, LO and NLO with scale variation** (`mass_summary.py`, `rediag_scale.py`, Fig. 4 / Table I).
m_Q and α_s(μ0) tuned at each order to 1S quarkonia (`tune_meson.py`; LO: m_b = 4.90 GeV, α = 0.331, m_c = 1.74 GeV,
α = 0.498; NLO: m_b = 5.04, α = 0.276, m_c = 1.92, α = 0.386), μ0 = 4 α_s(μ0) m_Q, μ ∈ [μ0/2, 2μ0] at fixed α_s(μ0) and
m_Q (one-loop running at LO, two-loop at NLO, n_f = 5 above m_b). B in MeV, without QED:

| m_Q (GeV) | LO | NLO | NLO GFMC | NLO B/\|2E_Ω\| |
|---|---|---|---|---|
| 1.92 | 5.3 [2.4, 20.7] | 9.4 [5.4, 18.2] | 10.1(1) | 0.71% |
| 5.04 | 6.6 [3.9, 13.5] | 9.9 [7.2, 13.7] | 10.2(1) | 0.80% |
| 15 | 11.3 [7.7, 18.0] | 14.4 [12.0, 17.1] | 15.1(4) | 0.87% |
| 50 | 22.6 [16.8, 32.3] | 27.2 [23.9, 30.3] | 30.8(8) | 0.92% |
| 172.5 | 50.8 [39.7, 67.3] | 58.0 [52.6, 62.8] | 64(2) | 0.96% |
| 1000 | 178 [147, 221] | 195 [182, 205] | 233(15) | 1.00% |

GFMC (`svmgfmc.py`, GPU) from the NLO variational state, averaged over 1 ≤ τ < 3 a.u. First-order QED: −3.6 MeV for
Ω_bbbΩ_bbb, −8.8 MeV for Ω_cccΩ_ccc (`qed.py`). NNLO (with 3- and 4-quark potentials), 1/m and spin-dependent
potentials and renormalon subtraction are left to future work.

**Two flavours at LO** (`flavour.py`, `collect_flavour.py`, Fig. 5a): six quarks, nb of mass 1 and 6 − nb of mass ρ,
antisymmetrised within each flavour; lowest threshold always flavour-segregated (bbb+bbc, bbb+bcc, bbb+ccc).
Five quarks of one flavour (ten degenerate groupings) stay bound by 1.2–1.5% for every mass ratio; four (four
degenerate groupings) bind only near equal masses and weakly at m_c/m_b = 0.38; three (one grouping) show no bound
state at the physical ratio up to K = 3000.

**Tetraquark** QQ Q̄Q̄, J = 0, equal masses: no state below the two-meson threshold (LO +0.0002 a.u. at K = 1200,
NLO +0.02 to +0.04 MeV at m_b). Frozen-hadron potentials (`results/tetra_cache.json`, Fig. 5b): Bargmann integral
2μ∫R|U| = 1.91 for two baryons and 0.69 for two mesons; critical scaling 0.73 against 2.12 (calibration to the exact
baryon binding 1.17).

**Structure at LO**: median baryon separation 3.04 a.u., tail e^{−2κR} with κ = 0.288 = (3mB)^{1/2}; asymptotic
normalisation A²/κ = 5.6 (2.8 × zero range); potential energy lowered only for R < 2.3; 99.8% of the colour-spin state
in the span of the ten products of two Ω.

## Code

- `svm.py` (System supports unequal masses, flavour groups and per-flavour spins), `gens.py`, `run_small.py`,
  `run_multi.py`, `flavour.py` (two flavours), `hybrid.py` (flavour + fully antisymmetric bases),
  `rediag_scale.py` (scale variation in a fixed basis), `mass_summary.py`, `collect_flavour.py`, `colour.py`,
  `analyze.py`, `degen.py`, `tune_meson.py`, `gfmc_pnrqcd.py`.
- `svm_trial.py` exports the SVM state (`SVM_NF`, `SVM_BC` for n_f and a basis made on another machine), `svmgfmc.py`
  runs GFMC from it (JAX, GPU), `gpu_sample.py` samples |Ψ|², `structure2.py` analyses the samples, `qed.py`.
- `proj2ch.py` writes the bound state as A[ψ_ΩΩ(R)|ΩΩ⟩ + ψ_CC(R)|CC⟩] (two colour-singlet or two colour-octet
  triplets, each with the free-Ω spatial wavefunction) by exact Gaussian projection; tables in `results/channels/`
  (LO in a.u., NLO b quarks at μ0, μ0/2, 2μ0 in fm).
- `plots/`: `fig1_density.py`, `fig_colour.py`, `fig_channels.py`, `fig3_split.py`, `fig3_structure.py`, `fig4_mass.py`, `fig5_endmatter.py`, `prlstyle.py`.

The colour-singlet basis comes from `eigh` on a degenerate space and depends on the LAPACK build and thread count.
Bases made elsewhere are mapped through the full 3^6 colour space (`SVM_BC` / Bc files); `svm_trial.py` and
`hybrid.py` check that the stored matrix elements are reproduced.

## How to run

```
python run_small.py --sys bbb --K 300 --order LO --alpha 0.3 --out out/bbb_LO.npz
python run_multi.py --sys 6b --cluster out/bbb_LO.npz --K 1500 --ncand 8 --refine_every 250 --refine_frac 0.15 \
    --order LO --alpha 0.3 --out out/6b_LO.npz
python flavour.py --nb 5 --rho 0.38019 --sb 0.5 --sc 0.5 --K 3000 --out out/fl_n5.npz     # two flavours
python hybrid.py out/fl_n3_r1.npz out/fl_n3_r1.log Bc_run.npz out/6b_LO.npz Bc_6b.npz out/hybrid.json
python rediag_scale.py out/6b_<tag>.npz out/bbb_<tag>.npz <alpha(f mu0)> <f*4*alpha0> <nf> <m_MeV> out.json NLO Bc.npz
SVM_NF=5 python svm_trial.py out/6b_<tag>.npz 6b NLO 1.0 <alpha0> 1500 trial.npz
python svmgfmc.py trial.npz --dtau <0.05 a.u.> --nstep 120 --nw 2048 --ngroup 8 --ntherm 3000 --guide 0.2 --out g.npz
python colour.py samples.npz colour_meta.npz results/colour_LO.npz
python proj2ch.py --six out/6b_LO.npz --bbb out/bbb_LO.npz --order LO --alpha 0.3 --bc Bc_*.npz --test --out channels_LO
python proj2ch.py --six out/6b_NLO_mu1.npz --bbb out/bbb_NLO_mu1.npz --order NLO --alpha 0.275771 --mu 1.103084 \
    --nf 4 --m 5039.57 --bc Bc_*.npz --out channels_NLO_b      # --rediag with alpha(f mu0), f mu0 for f = 1/2, 2
python mass_summary.py results results/scale results/gfmc_mass results/mass_summary.json
python plots/fig1_density.py results/wf_density_LO.npz plots/fig1.pdf
python plots/fig_colour.py results/colour_LO.npz plots/fig_colour.pdf
python plots/fig_channels.py results/channels/channels_LO.json 1.301 plots/fig2.pdf
python plots/fig3_split.py results/struct_LO.npz 1.301 0.02753 plots/fig3.pdf
python plots/fig4_mass.py results/mass_summary.json plots/fig4.pdf
python plots/fig5_endmatter.py results/flavour_summary.json results/tetra_cache.json 0.38019 plots/fig5.pdf
```
