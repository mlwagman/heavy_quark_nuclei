"""Export a multi.py ground state (tetra or penta, LO, any masses) as a GFMC trial for svmgfmc.py.

As svm_trial.py: Psi(x) = sum_{k,P} exp(-x^T A_kP x / 2) v_kP with v_kP = c_k sgn(P) (P_c x P_s) u_k, the walker spin
frozen at sigma_0 (the SVM's own spin vector) and the trial colour vector w_kP = v_kP sigma_0.  The spin space is the
span of the permuted SVM spin vectors (a fixed-S space for tetra, the flavour-block spin state for penta).
With --fullspin 1 the walker vector is the whole colour x spin vector v_kP (pair operators C_p x 1) instead.
Kinetic matrices use the mass-weighted Lam = J diag(1/m) J^T of svm.System.
Run on the machine and thread count that built the basis (colour basis from eigh); the stored S is checked.
usage: python multi_trial.py basis.npz out.npz --sys penta --masses 1 1 1 1 1 --groups 0,1,2,3 --gspins 4,1 1,0.5"""
import argparse

import numpy as np

import svm as S
import gfmc_pnrqcd as G

ap = argparse.ArgumentParser()
ap.add_argument("basis")
ap.add_argument("out")
ap.add_argument("--sys", required=True, choices=["tetra", "penta", "eta", "bbb"])
ap.add_argument("--masses", type=float, nargs="+", required=True)
ap.add_argument("--groups", nargs="*", default=[])
ap.add_argument("--gspins", nargs="*", default=None)
ap.add_argument("--spin1", type=int, default=0)
ap.add_argument("--alpha", type=float, default=0.3)
ap.add_argument("--fullspin", type=int, default=0, help="walker vector in colour x spin (H acts as 1 on spin) instead of "
                "freezing the spin at sigma_0; needed where the spin state has mixed symmetry")
a = ap.parse_args()
N = {"tetra": 4, "penta": 5, "eta": 2, "bbb": 3}[a.sys]
groups = [[int(i) for i in g.split(",")] for g in a.groups]
kw = dict(alpha=a.alpha, order="LO", masses=np.array(a.masses, float), groups=groups)
if a.gspins:
    kw["gspins"] = [(int(float(s.split(",")[0])), float(s.split(",")[1])) for s in a.gspins]
elif a.spin1:
    kw["chis"] = G.spin_vector(4, "tetra")[None, :]
sy = S.System(a.sys, **kw)
d = dict(np.load(a.basis))
chk = [0, 1, d["As"].shape[0] - 1]
Sc, _ = S.full_matrices(sy, d["As"][chk], d["Us"][chk])
assert np.allclose(Sc, d["S"][np.ix_(chk, chk)], rtol=1e-8, atol=1e-10), \
    "this Python builds a different colour basis than the one the basis file was made with"
As, Us = d["As"], d["Us"]
K = len(As)
E, V = S.canon(d["S"], d["H"])
c = V[:, 0]
perms = list(G.group_perms(N, groups))
assert len(perms) == sy.nP
Pfull = [G.perm_matrix(p, N, 2) for p, s in perms]
orbit = np.array([P @ ch for P in Pfull for ch in sy.chis]).T          # (2^N, nP*ds)
u_, s_, _ = np.linalg.svd(orbit, full_matrices=False)
Bs = u_[:, s_ > 1e-10 * s_[0]]                                         # orthonormal spin space of the state
Pc = [sy.Bc.T @ G.perm_matrix(p, N, 3) @ sy.Bc for p, s in perms]
Ps = [Bs.T @ P @ Bs for P in Pfull]
sg = [s for p, s in perms]
chi_in_Bs = Bs.T @ sy.chis.T                          # (dimS, ds)
assert np.allclose(Bs @ chi_in_Bs, sy.chis.T)
nrm = np.array([(np.pi ** sy.n / np.linalg.det(A)) ** -0.75 for A in As])
dimS = Bs.shape[1]
vecs = np.array([[s * np.kron(pc, ps) @ (u.reshape(sy.dc, sy.ds) @ chi_in_Bs.T).reshape(-1)
                  for s, pc, ps in zip(sg, Pc, Ps)] for u in Us]) * (c * nrm)[:, None, None]
sigma0 = chi_in_Bs[:, 0] / np.linalg.norm(chi_in_Bs[:, 0])
wc = vecs.reshape(K, len(perms), sy.dc, dimS) @ sigma0                    # (K, P, dc)
Cp = sy.Cp
if a.fullspin:     # |<sigma_0|Psi(R)>|^2 is not permutation invariant for mixed spin symmetry: carry the whole spin space
    wc, Cp = vecs, np.array([np.kron(C, np.eye(dimS)) for C in sy.Cp])
Aps = np.einsum("Pji,kjl,Plm->kPim", sy.T, As, sy.T)                    # T^T A T
BMB = np.einsum("kPij,jl,kPlm->kPim", Aps, sy.Lam, Aps)
trBM = np.einsum("kPij,ji->kP", Aps, sy.Lam)
np.savez(a.out, A=Aps.reshape(-1, sy.n, sy.n), BMB=BMB.reshape(-1, sy.n, sy.n), trBM=trBM.reshape(-1),
         w=wc.reshape(K * len(perms), -1), J=sy.J, Cp=Cp, pairs=np.array(sy.pairs), E_svm=E[0], K=K, alpha=a.alpha,
         order="LO", mufac=1.0, nf=4, mu=-1.0, qed=0.0, name=a.sys, masses=sy.m, dimS=dimS)
print(f"{a.sys} masses {list(sy.m)} K={K}: E_svm = {E[0]:.10f}  terms {K * len(perms)}  dc {sy.dc}  dimS {dimS}  "
      f"|w| {np.linalg.norm(wc):.3e}  saved {a.out}")
