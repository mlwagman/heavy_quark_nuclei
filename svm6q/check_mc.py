"""Independent Monte Carlo check of the SVM H0 matrix elements for a small 6b (or tetra) basis.

Psi(x) is built explicitly in (colour singlets) x (full spin S-subspace), the energy
<Psi|H0|Psi>/<Psi|Psi> is sampled by Metropolis on |Psi|^2 with the analytic Laplacian of each
Gaussian and the pair potential alpha_V(r)/r T_i.T_j applied directly. Compared with the
Rayleigh quotient from the analytic matrix elements of svm.py for the same coefficients.
usage: python check_mc.py basis.npz sys nk
"""
import sys
import numpy as np
import svm as S
import gfmc_pnrqcd as G

f, name, nk = sys.argv[1], sys.argv[2], int(sys.argv[3])
sy = S.System(name)
d = np.load(f)
As, Us = d["As"][:nk], d["Us"][:nk]
Sm, Hm = S.full_matrices(sy, As, Us)
E, V = S.canon(Sm, Hm)
c = V[:, 0]
print("analytic Rayleigh quotient E =", E[0])

N = sy.N
# spin: full S subspace (orthonormal basis) so that P_s acts within it
SS = sum(G.two_site_matrix(G.PAULI, G.PAULI, i, j, N, 2) for i in range(N) for j in range(i + 1, N))
S2 = 0.75 * N * np.eye(2 ** N) + 0.5 * SS.real
Sval = {"6b": 0.0, "tetra": 0.0, "bbb": 1.5}[name]
w, U = np.linalg.eigh(S2)
Bs = U[:, np.abs(w - Sval * (Sval + 1)) < 1e-8]
# restrict to M = 0 (or M = S) states for a compact rep: just keep the whole S block
perms = list(G.group_perms(N, G.SYSTEMS[sy.gsys][2]))
Pc = [sy.Bc.T @ G.perm_matrix(p, N, 3) @ sy.Bc for p, s in perms]
Ps = [Bs.T @ G.perm_matrix(p, N, 2) @ Bs for p, s in perms]
sg = [s for p, s in perms]
chi_in_Bs = Bs.T @ sy.chis.T          # (dimS, ds)
vecs = []                             # per k, per P: internal vector (dc*dimS)
Aps = []
for A, u in zip(As, Us):
    uu = u.reshape(sy.dc, sy.ds)
    u_full = (uu @ chi_in_Bs.T).reshape(-1)  # (dc*dimS)
    vecs.append([s * np.kron(pc, ps) @ u_full for s, pc, ps in zip(sg, Pc, Ps)])
    Aps.append([T.T @ A @ T for T in sy.T])
vecs = np.array(vecs)                 # (K, P, Dfull)
Aps = np.array(Aps)                   # (K, P, n, n)
nrm = np.array([(np.pi ** sy.n / np.linalg.det(A)) ** -0.75 for A in As])  # normalised Gaussians (as svm)
dimS = Bs.shape[1]
Cfull = [np.kron(C, np.eye(dimS)) for C in sy.Cp]
Lam = sy.Lam


def psi_and_hpsi(x):
    """x: (n,3)."""
    Ax = np.einsum("kPij,ja->kPia", Aps, x)
    q = np.einsum("ia,kPia->kP", x, Ax)
    g = np.exp(-0.5 * q) * (c * nrm)[:, None]
    lap = 0.5 * (3 * np.einsum("ij,kPji->kP", Lam, Aps) - np.einsum("ij,kPia,kPja->kP", Lam, Ax, Ax))
    psi = np.einsum("kP,kPd->d", g, vecs)
    tpsi = np.einsum("kP,kPd->d", g * lap, vecs)
    r = np.linalg.norm(np.einsum("pi,ia->pa", sy.W, x), axis=1)
    vp = sy.alpha_V(r) / r
    vpsi = sum(v * (C @ psi) for v, C in zip(vp, Cfull))
    return psi, tpsi + vpsi


rng = np.random.default_rng(0)
x = rng.normal(size=(sy.n, 3)) * 5
p, hp = psi_and_hpsi(x)
lp = np.log(p @ p)
step = 1.5
num, den, acc = [], [], 0
nsteps = int(sys.argv[4]) if len(sys.argv) > 4 else 60000
for it in range(nsteps):
    y = x + rng.normal(size=x.shape) * step
    py, hy = psi_and_hpsi(y)
    ly = np.log(py @ py)
    if np.log(rng.uniform()) < ly - lp:
        x, p, hp, lp = y, py, hy, ly
        acc += 1
    if it > 2000 and it % 5 == 0:
        num.append(p @ hp / (p @ p))
num = np.array(num)
nb = 20
b = num[: len(num) // nb * nb].reshape(nb, -1).mean(1)
print(f"MC: E = {b.mean():.6f} +- {b.std(ddof=1)/np.sqrt(nb):.6f}  (acc {acc/nsteps:.2f}, {len(num)} samples)")
