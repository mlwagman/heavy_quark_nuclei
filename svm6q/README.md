# svm6q: fully heavy dibaryons and tetraquarks in pNRQCD at LO and NLO

Stochastic variational method (SVM) with explicitly correlated Gaussians over the full colour-singlet space
times spin, antisymmetrised over identical quarks (720 permutations for six quarks).
H = Σ p²/2m + Σ_{i<j} T_i·T_j α_V(r_ij)/r_ij at LO or NLO (fixed order, μ0 = 4 α_s(μ0) m).
Energies are variational upper bounds with no statistical error. Atomic units: (2/3)α_s = m = 1.

## Results

**LO, any quark mass** (`results/6b_LO.log`, K = 1500, α = 0.3 in units of m):
E_6Q − 2E_Ω ≤ −0.0275 a.u. = −1.28% of |2E_Ω|, with E_Ω = −1.0717794 a.u.
An independent code (`independent/`) gives −0.0274 a.u. at K = 1000 and the same E_Ω to nine digits.

**NLO, static potential** (`results/mscan_summary.json`, `results/*_NLO_mu*_an.json`, K = 1500).
m_Q and α_s tuned to the 1S quarkonium masses at m_c and m_b (`tune_meson.py`), α_s run from the b value above.

| m_Q (GeV) | n_f | α_s(μ0) | 2E_Ω − E_6Q (MeV) | / \|2E_Ω\| |
|---|---|---|---|---|
| 1.92 | 3 | 0.386 | 9.4 | 0.71% |
| 5.04 | 4 | 0.276 | 9.9 | 0.80% |
| 15 | 5 | 0.211 | 14.4 | 0.87% |
| 50 | 5 | 0.166 | 27.2 | 0.92% |
| 172.5 | 5 | 0.136 | 58.0 | 0.96% |
| 1000 | 5 | 0.107 | 195 | 1.00% |

The NLO Hamiltonian in units of m_Q depends only on α_s(μ0) and n_f. Four more couplings (the `*_pdg` entries,
α_s = 0.097 to 0.176, n_f = 5) lie on the same curve, which reaches the LO value at α_s → 0 (Fig. 2b).
At m_b: scale variation μ0/2 to 2μ0 gives 9.9 to 10.0 MeV, the m α⁴ terms at first order add 0.8 MeV,
GFMC from the variational state gives −0.0600(5) a.u. against −0.0583 (10.2(1) against 9.9 MeV).
First-order QED: +3.6 MeV for Ω_bbb Ω_bbb, +8.8 MeV for Ω_ccc Ω_ccc (`qed.py`, analytic ⟨Σ 1/r⟩).

**Structure at LO** (655k equilibrated samples, `gpu_sample.py`, `structure2.py`, `plots/span_struct.py`):
- median baryon separation 3.04 a.u. (free-baryon rms radius 1.30), tail e^{−2κR} with κ = 0.288 = (3 m B)^{1/2};
- weight outside 1⊗1 in the most compact partition 22.6(1)%; two antisymmetrised free baryons give a weight of the
  same size, so this is quark exchange;
- 99.8% of the state lies in the span of the ten products of colour-singlet spin-3/2 baryons (one per partition);
- potential energy below that of two free baryons only for R < 2.3; average −0.057(3) (virial value −0.055).
At NLO and m_b the median separation is 0.43 fm (`results/structure_NLO_bins.txt`).

**Tetraquark** QQ Q̄Q̄, J = 0, equal masses: no state below the two-meson threshold
(LO +0.0002 a.u. at K = 1200, NLO +0.02 to +0.04 MeV at m_b; `degen.py` for the first-order terms).

**Earlier GFMC** (heavy_quark_nuclei_gfmc_FV.py, single colour tensor trial states): the 1⊗1 product trial starts
0.16 a.u. above threshold, the average sign of the weights falls below one half by τ ≈ 15 a.u., and a binding of
0.0275 a.u. needs τ ≫ 36 a.u. `fastgfmc.py` reproduces that algorithm with colour in the five singlets.

## Code

- `svm.py`, `gens.py`, `run_small.py` (single hadron), `run_multi.py` (6Q, tetraquark), `analyze.py`, `degen.py`,
  `summary.py`, `tune_meson.py`, `gfmc_pnrqcd.py` (colour and spin conventions).
- `svm_trial.py` exports the SVM state (add `full` for the whole colour-spin vector), `svmgfmc.py` runs GFMC from it
  (JAX, GPU), `gpu_sample.py` samples |Ψ|², `structure2.py` analyses the samples, `qed.py` gives the QED shift.
- `check_mc.py`, `checks/`: Monte Carlo check of ⟨H⟩, antisymmetry and colour-singlet checks.
- `plots/`: `fig1_density.py` (3D quark density, needs pyvista; input from `wf_density.py`), `fig2_mass.py`,
  `fig3_structure.py`, `fig4_checks.py`, `span_struct.py`, `prlstyle.py`.

The colour-singlet basis comes from `eigh` on a degenerate space and depends on the LAPACK build and thread count.
`svm_trial.py` refuses to export unless the stored matrix elements are reproduced (laptop bases: Homebrew
Python 3.12/3.13, Symmetry bases: single-threaded).

## How to run

```
python run_small.py --sys bbb --K 300 --order LO --alpha 0.3 --out out/bbb_LO.npz
python run_multi.py --sys 6b --cluster out/bbb_LO.npz --K 1500 --ncand 8 --refine_every 250 --refine_frac 0.15 \
    --order LO --alpha 0.3 --out out/6b_LO.npz
python analyze.py out/6b_LO.npz 6b --order LO --alpha 0.3 --out out/6b_LO_an.json
python svm_trial.py out/6b_LO.npz 6b LO 1.0 0.3 1500 trial_full.npz full
python gpu_sample.py trial_full.npz init_samples.npz samples.npz --ntherm 3000
python structure2.py samples.npz trial_full.npz out/bbb_LO_an.json struct.npz
# NLO: python tune_meson.py NLO 1.0, then the same with --order NLO --mufac 1.0 --alpha <alpha> [--nf n]
python plots/fig2_mass.py results plots/fig2.pdf
python plots/fig3_structure.py results/struct_LO.npz 1.301 0.02753 plots/fig3.pdf
python plots/fig4_checks.py results independent results/gfmc plots/fig4.pdf
python plots/fig1_density.py results/wf_density_LO.npz plots/fig1.pdf
```
