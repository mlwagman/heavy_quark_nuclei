# svm6q: (bbb)(bbb) and bb b̄b̄ in pNRQCD at LO and NLO

Stochastic variational method (SVM) with explicitly correlated Gaussians, over the full colour-singlet space
times spin S = 0, fully antisymmetrised over identical quarks (720 permutations for 6b).
H0 = Σ p²/2m + Σ_{i<j} T_i·T_j α_V(r_ij)/r_ij at LO or NLO (fixed order, μ = 4 α m × mufac, nf = 4 at the b mass).
The m α⁴ terms (1/m, Darwin, spin-spin, p⁴, orbit-orbit, annihilation; tensor and spin-orbit vanish for L = 0)
are added at first order. SVM energies are variational upper bounds.

## Main result (LO, pure Coulomb with colour matrices)

α = 0.3, m = 1, K = 1500 basis states (`results/6b_LO.log`, `results/6b_LO_an.json`):

| | E (units of m) |
|---|---|
| 6b, J = 0 | −0.0868436 |
| 2 × Ω_bbb | −0.0857423 |
| Δ | −1.10 × 10⁻³ |

Δ = −0.0275 in the heavy-dibaryon paper's atomic units ((2/3)α = 1), which is 1.3% of |2E_bbb|.
At LO this ratio does not depend on α or m.

Why it was missed:
- The colour potential is a matrix. ⟨8⊗8|V|1⊗1⟩ ≠ 0 when the two baryons overlap, so the product of two singlet
  baryons is not an eigenstate (main.tex line 224 and line 701 say it is). The energy gain is second order,
  −|W|²/(E88 − E11), the colour analogue of the hydrogen van der Waals attraction.
- The paper's GFMC states sensitivity to binding ≳ 0.1 atomic units. Δ is 0.0275, and 1/Δ ≈ 36 atomic units is
  longer than the τ = 10 that was run.

Checks:
- Antisymmetry under every quark swap to 1e-14 and total colour Casimir 1e-30 (`checks/antisym_test.py`).
- Independent Metropolis evaluation of ⟨H0⟩ for a K = 250 basis (`check_mc.py`, `results/check_mc_6bLO_250.txt`):
  −0.086598 ± 0.000080 against the analytic −0.086736 for the same state, and 11σ below 2E_bbb.
  The bbb check agrees exactly.
- Without inter-baryon quark exchange (antisymmetrised only within each baryon, `SVM_GROUPS="0,1,2;3,4,5"`)
  the state is still bound, Δ ≤ −2.5 × 10⁻⁴ (`results/6b_LO_noexch.log`, still dropping at K = 1725).
  The exact energy without inter-baryon exchange is at or below the antisymmetrised one (bigger Hilbert space,
  same threshold), so quark exchange is not what binds. The smaller number is basis convergence: each
  antisymmetrised basis state carries 720 permuted Gaussians.

## Shape of the bound state (LO)

12000 samples of |Ψ|² (`sample.py`, `structure.py`, `results/6b_LO_samples.npz`). Atomic units.

- Two baryons of nearly free size: mean qq distance 1.91 inside a cluster, 1.99 in a free Ω.
- Baryon-baryon separation R: median 2.8, 10 to 90% range 1.8 to 4.8.
- 1⊗1 weight 0.74 and hidden colour (8⊗8) 0.26, concentrated at short R:

| R | share | hidden colour |
|---|---|---|
| < 1.5 | 0.04 | 0.60 |
| 1.5 – 2 | 0.13 | 0.50 |
| 2 – 2.5 | 0.21 | 0.40 |
| 2.5 – 3 | 0.19 | 0.27 |
| 3 – 4 | 0.25 | 0.14 |
| 4 – 5 | 0.10 | 0.03 |
| > 5 | 0.08 | 0.00 |

Below R ≈ 2 the baryons overlap, and part of the "hidden colour" there is the same antisymmetrised 1⊗1 state
seen in another partition. A GFMC trial that can capture this is |1⊗1⟩ + η g(R) |8⊗8⟩ with g falling off over R ≈ 3.

```
python structure.py results/6b_LO_samples.npz 0.3 results/bbb_LO_samples.npz
```

## NLO at the b mass

(m_b, α_s) tuned per μ to M(Υ(1S)) and M(η_b(1S)) with the same Hamiltonian (`tune_meson.py`, `tune_meson.json`).

| μ/μ₀ | α | m_b (MeV) | Δ static (MeV) | Δ static + first order (MeV) |
|---|---|---|---|---|
| 1/2 | 0.3118 | 5072.2 | −9.9 | −10.6 |
| 1 | 0.2758 | 5039.6 | −9.9 | −10.7 |
| 2 | 0.2511 | 5022.5 | −10.1 | −11.1 |

Files `results/{6b,bbb}_NLO_mu*_an.json`. The matrix elements are analytic, so there is no statistical error.
Δ still drops slowly with K (at LO by 1.1 × 10⁻⁵ m, about 0.05 MeV, from K = 1000 to 1500), and being variational
the true binding is at least the quoted value. With Ω_bbb at 14.4 GeV this is 0.08% of the baryon mass.

Tetraquark bb b̄b̄ (J = 0) at NLO: the lowest static state sits at threshold, +0.02 to +0.04 MeV above 2E_η_b,
so no bound state. Degenerate first-order perturbation theory in the 12 lowest static states
(`degen.py`, `results/tetra_NLO_mu*_degen.json`) moves these discretised threshold states by −0.6 to +1.3 MeV.
This is not binding.

## Other masses (NLO static, `results/6b_m*.log`)

| m (GeV) | α (b-tuned / PDG) | Δ/|2E_QQQ| | Δ (MeV) |
|---|---|---|---|
| 1.916 (c, tuned to charmonium) | 0.386 | 0.71% | −9.4 |
| 15 | 0.211 / 0.176 | 0.87 / 0.90% | −14 / −9 |
| 50 | 0.166 / 0.143 | 0.92 / 0.94% | −27 / −19 |
| 172.5 | 0.136 / 0.120 | 0.95 / 0.97% | −58 / −43 |
| 1000 | 0.107 / 0.097 | 1.00 / 1.01% | −194 / −154 |

At NLO the ratio rises from 0.7% at the charm mass towards the LO value, 1.3%, which it reaches only as α → 0.
The MeV numbers printed inside the logs use a fixed m = 4868.31 MeV. Multiply Δ/m by the actual mass instead.

## How to run

Python with numpy, scipy and jax (x64).

```
# bbb threshold, then 6b (LO, about 2 h for K = 1500)
python run_small.py --sys bbb --K 300 --order LO --alpha 0.3 --out out/bbb_LO.npz
python run_multi.py --sys 6b --cluster out/bbb_LO.npz --K 1500 --ncand 8 --refine_every 250 --refine_frac 0.15 \
    --order LO --alpha 0.3 --out out/6b_LO.npz
python analyze.py out/6b_LO.npz 6b LO --out out/6b_LO_an.json
python sample.py out/6b_LO.npz 6b LO 1.0 out/6b_LO_samples.npz
python check_mc.py out/6b_LO.npz 6b 250
PYTHONPATH=. python checks/antisym_test.py out/6b_LO.npz

# NLO: take alpha and m_b for each mufac from tune_meson.json
python tune_meson.py NLO 1.0
python run_small.py --sys bbb --K 300 --order NLO --mufac 1.0 --alpha 0.275771 --out out/bbb_NLO_mu1.npz
python run_multi.py --sys 6b --cluster out/bbb_NLO_mu1.npz --K 1500 --ncand 8 --refine_every 250 --refine_frac 0.15 \
    --order NLO --mufac 1.0 --alpha 0.275771 --out out/6b_NLO_mu1.npz
python summary.py 6b=out/6b_NLO_mu1_an.json bbb=out/bbb_NLO_mu1_an.json

# tetraquark: eta threshold, then tetra, then degenerate first order
python run_small.py --sys eta --K 80 --order NLO --mufac 1.0 --alpha 0.275771 --out out/eta_NLO_mu1.npz
python run_multi.py --sys tetra --cluster out/eta_NLO_mu1.npz --K 1200 --ncand 12 --refine_every 200 --refine_frac 0.2 \
    --order NLO --mufac 1.0 --alpha 0.275771 --out out/tetra_NLO_mu1.npz
python degen.py out/tetra_NLO_mu1.npz tetra --order NLO --mufac 1.0 --alpha 0.275771 --n 12 --out out/tetra_NLO_mu1_degen.json
```

The tetraquark spin basis and the colour bases come from `eigh` on degenerate spaces and can differ between machines.
Analyse a saved basis on the machine that built it.

`gfmc_pnrqcd.py` is the GFMC with explicit colour and spin vectors that defines the Hamiltonian and colour
conventions used here (`ana.py` reads its output).
