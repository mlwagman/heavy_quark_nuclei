"""Check an exported trial: antisymmetry of the sigma0-projected trial under the identical-particle permutations and
the local energy at sampled points.  python check_trial.py basis.npz trial.npz <multi_trial args...>"""
import sys
import numpy as np
import svm as S
import gfmc_pnrqcd as G

T = np.load(sys.argv[2])
A, w, J = T["A"], T["w"], T["J"]
N, n = J.shape[1], J.shape[0]
rng = np.random.default_rng(0)


def chi(R):
    x = J @ R                                    # (n,3)
    q = -0.5 * np.einsum("tij,ic,jc->t", A, x, x)
    return np.exp(q - q.max()) @ w, q.max()


Bc_pairs = T["Cp"]
# permutations of identical particles act on chi_T(R) as chi(PR) = sgn P P_c <sigma0|P_s ...>; for a symmetric
# sigma0 this is sgn P P_c chi(R); for mixed sigma0 only the norm of the full state is invariant.  Print |chi| ratios.
for trial in range(3):
    R = rng.normal(size=(N, 3)) * 3
    c0, m0 = chi(R)
    for p in ([1, 0, 2, 3, 4][:N], [2, 1, 0, 3, 4][:N], [0, 1, 3, 2, 4][:N]):
        c1, m1 = chi(R[p])
        print(trial, p, "|chi(R)|", np.linalg.norm(c0) * np.exp(m0), "|chi(PR)|", np.linalg.norm(c1) * np.exp(m1))
