# Independent check of the LO 6b binding

Written from scratch by a separate agent that did not see the code in `svm6q/` or the repo.
Same Hamiltonian, in the paper's atomic units ((2/3)α = 1, m = 1): H = Σ p²/2 + Σ_{i<j} (3/2) T_i·T_j / r_ij.
Correlated Gaussians, colour from Gell-Mann matrices, spin explicit, all 720 permutations.

| | E |
|---|---|
| bbb, K = 250, S = 3/2 | −1.0717793661 |
| 6b, K = 1000, J = 0 | ≤ −2.17095693 |
| Δ = E_6 − 2E_3 | −0.02740 (1.28% of 2E_3) |

Δ against K: −0.0193 (150), −0.0243 (400), −0.0255 (650), −0.0272 (850), −0.0274 (1000).
Variational, so the true Δ can only be lower. The K trend does not extrapolate stably.

Checks (`validate6.py`, `mc6.py`, `mc3.py`, `task4.py`, logs here):
- Ψ evaluated directly from the full 3⁶ × 2⁶ tensors is antisymmetric under quark swaps to 1e-15,
  a colour singlet to 1e-15 and has S² = 0 to 1e-14.
- E_6 is unchanged for overlap cutoffs 1e-15 to 1e-9, and agrees with a Cholesky solve.
- 60000 Metropolis steps on |Ψ|²: ⟨H⟩ = −2.17025 ± 0.00114 against the analytic −2.170957,
  so Δ from MC alone is −0.0267 ± 0.0011.
- bbb: independent seeds agree to 1e-9, virial to 1e-8, MC within 1.1σ. Ps⁻ reproduces −0.262005.
- V between the two baryons acting on 1⊗1 has zero diagonal element and nonzero norm, all in hidden colour.
  It vanishes only when all inter-baryon distances are equal.

The 6b basis (16 MB) is not committed. `run6.py` rebuilds it.
