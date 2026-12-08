"""Is the SVM 6b state antisymmetric under exchange of quarks?  Independent of perm_matrix:
the colour/spin tensors are permuted with np.swapaxes on the full 3^6 and 2^6 index spaces."""
import sys, numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import svm as S, gfmc_pnrqcd as G
sy = S.System("6b", alpha=0.3, order="LO")
d = np.load(sys.argv[1])  # a 6b basis, e.g. out/6b_LO.npz
nk = 60
As, Us = d["As"][:nk], d["Us"][:nk]
rng = np.random.default_rng(3)
c = rng.normal(size=nk)
N, n = sy.N, sy.n
SS = sum(G.two_site_matrix(G.PAULI, G.PAULI, i, j, N, 2) for i in range(N) for j in range(i + 1, N))
w, U = np.linalg.eigh(0.75 * N * np.eye(64) + 0.5 * SS.real)
Bs = U[:, np.abs(w) < 1e-8]                                # S=0 block, 64 x 5
perms = list(G.group_perms(N, G.SYSTEMS[sy.gsys][2]))
Pc = [sy.Bc.T @ G.perm_matrix(p, N, 3) @ sy.Bc for p, s in perms]
Ps = [Bs.T @ G.perm_matrix(p, N, 2) @ Bs for p, s in perms]
chi_in_Bs = Bs.T @ sy.chis.T
J, Jp = sy.J, np.linalg.pinv(sy.J)

def psi_full(x):
    out = np.zeros((sy.dc, Bs.shape[1]))
    for k in range(nk):
        u_full = (Us[k].reshape(sy.dc, sy.ds) @ chi_in_Bs.T).reshape(-1)
        for (p, s), pc, ps, T in zip(perms, Pc, Ps, sy.T):
            A = T.T @ As[k] @ T
            out += c[k] * np.exp(-0.5 * np.einsum("ia,ij,ja", x, A, x)) * (s * np.kron(pc, ps) @ u_full).reshape(sy.dc, -1)
    return (sy.Bc @ out @ Bs.T).reshape((3,) * N + (2,) * N)   # full colour x spin tensor

r = rng.normal(size=(N, 3)) * 2.0
x = J @ r
psi = psi_full(x)
print("|psi| =", np.linalg.norm(psi))
for i, j in [(0, 1), (0, 3), (2, 5), (1, 4)]:
    r2 = r.copy(); r2[[i, j]] = r2[[j, i]]
    psi2 = psi_full(J @ r2)
    swapped = np.swapaxes(np.swapaxes(psi, i, j), N + i, N + j)    # exchange colour and spin labels of i, j
    print(f"swap {i}<->{j}: |psi(Pr) + P psi(r)|/|psi| = {np.linalg.norm(psi2 + swapped)/np.linalg.norm(psi):.2e}"
          f"   |psi(Pr) - P psi(r)|/|psi| = {np.linalg.norm(psi2 - swapped)/np.linalg.norm(psi):.2e}")
# colour singlet check: total colour Casimir on the state
T8 = G.gellmann()
cas = 0
for a in range(8):
    v = sum(np.moveaxis(np.tensordot(T8[a], psi, axes=([1], [i])), 0, i) for i in range(N))
    cas += np.vdot(v, v).real
print("total colour Casimir <C2>/|psi|^2 =", cas / np.vdot(psi, psi).real)
