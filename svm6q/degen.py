"""Degenerate first-order perturbation theory in the lowest n static eigenstates of a saved SVM basis.
For the tetraquark the static J=0 states are degenerate in spin (eta eta and Upsilon Upsilon at threshold),
so H1 must be diagonalised in the static low-lying space, not averaged in an arbitrary static vector.
usage: python degen.py basis.npz sys --order O --mufac f --alpha a [--n 8] [--out json]"""
import argparse
import json

import numpy as np
import jax.numpy as jnp

import svm as S

FO = ["onem", "darwin", "ss", "ann", "p4", "oo"]
ap = argparse.ArgumentParser()
ap.add_argument("basis"); ap.add_argument("sys")
ap.add_argument("--order", default="NLO"); ap.add_argument("--mufac", type=float, default=1.0)
ap.add_argument("--alpha", type=float, default=0.227325); ap.add_argument("--nf", type=int, default=4)
ap.add_argument("--n", type=int, default=8); ap.add_argument("--out", default=None)
a = ap.parse_args()
sy = S.System(a.sys, alpha=a.alpha, order=a.order, mufac=a.mufac, nf=a.nf)
m = S.SVM(sy, None, None)
m.load(a.basis)
E, V = m.E[:a.n], m.V[:, :a.n]
V = V / np.sqrt(np.einsum("ki,kl,li->i", V, m.S, V))
As, Us = np.array(m.As), np.array(m.Us)
K = len(As)
ldA = np.array([np.linalg.slogdet(x)[1] for x in As])
Qss, Qann = jnp.array(sy.Qss), jnp.array(sy.Qann)
M = {k: np.zeros((a.n, a.n)) for k in FO + ["S"]}
for l in range(K):
    Bp = sy.perm_B(jnp.array(As[l]))
    for x, y in S._chunks(l + 1):
        A, ld, U, k = S._pad(As, ldA, Us, x, y, sy.n, sy.D)
        o = sy.fo_block(A, ld, U, Bp, ldA[l], jnp.array(Us[l]), Qss, Qann)
        for key in M:
            v = np.asarray(o[key])[:k].copy()
            if y == l + 1:
                v[-1] *= 0.5
            av = v @ V[x:y]
            M[key] += np.outer(av, V[l]) + np.outer(V[l], av)
H1 = sum(M[k] for k in FO)
w, Y = np.linalg.eigh(np.diag(E) + H1)
res = dict(E_static=E.tolist(), S_check=np.diag(M["S"]).tolist(), H1_diag=np.diag(H1).tolist(),
           E_degen=w.tolist(), mix0=(Y[:, 0] ** 2).tolist(), terms={k: M[k].tolist() for k in FO})
print(json.dumps({k: res[k] for k in ["E_static", "S_check", "H1_diag", "E_degen", "mix0"]}))
if a.out:
    json.dump(res, open(a.out, "w"))
