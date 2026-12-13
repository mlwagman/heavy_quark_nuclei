"""Export an SVM ground state (first K basis states, re-diagonalised) as a GFMC trial for svmgfmc.py.

Psi(R) in (colour singlets) x (spin S space), as sample.py:  Psi(x) = sum_{k,P} exp(-x^T A_kP x / 2) v_kP,
A_kP = T_P^T A_k T_P (permuted Gaussian in Jacobi coordinates x = J R), v_kP = c_k sgn(P) (P_c x P_s) u_k.
H is spin independent at LO/NLO, so the GFMC walker spin is frozen at sigma_0 (the SVM's own spin vector)
and the trial is the colour vector chi_T(R) = Psi(R) sigma_0, w_kP = v_kP sigma_0.
Kinetic: -1/2 sum_i lap_i = -1/2 sum_ab Lam_ab grad_a.grad_b with Lam = J J^T, so for each Gaussian
lap g / g = x^T (A Lam A) x - 3 tr(Lam A).  Run on the machine that built the basis (colour basis from eigh).
usage: python svm_trial.py basis.npz sys order mufac alpha K out.npz [full]
"full" also saves the whole colour x spin vector v_kP (for gpu_sample.py) and the 1x1 colour vector of every
baryon partition in the singlet basis."""
import os
import sys

import numpy as np

import svm as S
import gfmc_pnrqcd as G

f, name, order, mufac, alpha, K, out = sys.argv[1:8]
mufac, alpha, K = float(mufac), float(alpha), int(K)
NF = int(os.environ.get("SVM_NF", "4"))
MU = float(os.environ.get("SVM_MU", "-1"))      # explicit mu/m (scale variation at fixed alpha(mu0)); <= 0: 4 alpha m mufac
QED = float(os.environ.get("SVM_QED", "0"))     # alpha_em Q_q^2 of the colour-blind QED potential on every pair
# two flavours (flavour.py states, LO): SVM_MASSES="1,1,1,1,1,0.38" SVM_GSPINS="5:0.5,1:0.5" SVM_SPIN0=1, with
# SVM_GROUPS="0,1,2,3,4;5" for the antisymmetrisation (read by svm.System and below)
MASSES = [float(x) for x in os.environ["SVM_MASSES"].split(",")] if os.environ.get("SVM_MASSES") else None
GSPINS = ([(int(g.split(":")[0]), float(g.split(":")[1])) for g in os.environ["SVM_GSPINS"].split(",")]
          if os.environ.get("SVM_GSPINS") else None)
sy = S.System(name, order=order, mufac=mufac, alpha=alpha, nf=NF, mu=MU, qed=QED, masses=MASSES, gspins=GSPINS,
              spin0=bool(int(os.environ.get("SVM_SPIN0", "0"))))
d = dict(np.load(f))
if os.environ.get("SVM_BC"):        # colour basis of the machine that built the file -> this machine's (same singlet space)
    d["Us"] = d["Us"] @ (sy.Bc.T @ np.load(os.environ["SVM_BC"])["Bc"]).T
# the colour (and tetra spin) bases come from eigh on degenerate spaces and depend on the LAPACK build:
# refuse to export unless this interpreter reproduces the stored matrix elements
chk = [0, 1, d["As"].shape[0] - 1]
Sc, _ = S.full_matrices(sy, d["As"][chk], d["Us"][chk])
assert np.allclose(Sc, d["S"][np.ix_(chk, chk)], rtol=1e-8, atol=1e-10), \
    "this Python builds a different colour basis than the one the basis file was made with"
As, Us = d["As"][:K], d["Us"][:K]
if MU > 0 or QED or os.environ.get("SVM_REDIAG"):     # Hamiltonian differs from the stored one: rebuild S, H
    d["S"], d["H"] = S.full_matrices(sy, d["As"][:K], d["Us"][:K])
E, V = S.canon(d["S"][:K, :K], d["H"][:K, :K])   # leading block = first K states (refine appends)
c = V[:, 0]
N = sy.N
SS = sum(G.two_site_matrix(G.PAULI, G.PAULI, i, j, N, 2) for i in range(N) for j in range(i + 1, N))
S2 = 0.75 * N * np.eye(2 ** N) + 0.5 * SS.real
Sval = {"6b": 0.0, "tetra": 0.0, "bbb": 1.5}[name]
w, Uu = np.linalg.eigh(S2)
Bs = Uu[:, np.abs(w - Sval * (Sval + 1)) < 1e-8]
if GSPINS is not None:                 # flavour-group spin vector (flavour.py): the spin space is that vector itself
    Bs = sy.chis.T / np.linalg.norm(sy.chis)
groups = G.SYSTEMS[sy.gsys][2]
if os.environ.get("SVM_GROUPS") and name == "6b":         # antisymmetrise only within these sets, as in the SVM run
    groups = [[int(i) for i in g_.split(",")] for g_ in os.environ["SVM_GROUPS"].split(";")]
perms = list(G.group_perms(N, groups))
assert len(perms) == sy.nP
Pc = [sy.Bc.T @ G.perm_matrix(p, N, 3) @ sy.Bc for p, s in perms]
Ps = [Bs.T @ G.perm_matrix(p, N, 2) @ Bs for p, s in perms]
sg = [s for p, s in perms]
chi_in_Bs = Bs.T @ sy.chis.T                          # (dimS, ds)
nrm = np.array([(np.pi ** sy.n / np.linalg.det(A)) ** -0.75 for A in As])
dimS = Bs.shape[1]
vecs = np.array([[s * np.kron(pc, ps) @ (u.reshape(sy.dc, sy.ds) @ chi_in_Bs.T).reshape(-1)
                  for s, pc, ps in zip(sg, Pc, Ps)] for u in Us]) * (c * nrm)[:, None, None]
sigma0 = chi_in_Bs[:, 0] / np.linalg.norm(chi_in_Bs[:, 0])
wc = vecs.reshape(K, len(perms), sy.dc, dimS) @ sigma0                    # (K, P, dc)
Aps = np.einsum("Pji,kjl,Plm->kPim", sy.T, As, sy.T)                    # T^T A T
BMB = np.einsum("kPij,jl,kPlm->kPim", Aps, sy.Lam, Aps)
trBM = np.einsum("kPij,ji->kP", Aps, sy.Lam)
extra = {}
if len(sys.argv) > 8 and sys.argv[8] == "full":
    extra["vfull"] = vecs.reshape(-1, sy.dc * dimS)
    extra["dimS"] = dimS
    if name == "6b":
        import itertools
        eps = G.colour_tensor("6b", "1x1").reshape(-1)
        parts, c11 = [], []
        for tri in itertools.combinations(range(6), 3):
            if 0 not in tri:
                continue
            rest = tuple(i for i in range(6) if i not in tri)
            v = sy.Bc.T @ (G.perm_matrix(np.array(tri + rest), 6, 3) @ eps)
            parts.append(tri + rest)
            c11.append(v / np.linalg.norm(v))
        extra["parts"], extra["c11"] = np.array(parts), np.array(c11)
np.savez(out, **extra, A=Aps.reshape(-1, sy.n, sy.n), BMB=BMB.reshape(-1, sy.n, sy.n), trBM=trBM.reshape(-1),
         w=wc.reshape(-1, sy.dc), J=sy.J, Cp=sy.Cp, pairs=np.array(sy.pairs), E_svm=E[0], K=K, alpha=alpha,
         order=order, mufac=mufac, nf=NF, mu=MU, qed=QED, name=name, masses=sy.m)
print(f"{name} {order} alpha={alpha} K={K}: E_svm = {E[0]:.10f}  terms {K * len(perms)}  dc {sy.dc}  saved {out}")
