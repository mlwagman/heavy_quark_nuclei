"""Two-channel form of the 6Q ground state, |Psi> = A[ psi_OO(R) |Omega Omega> + psi_CC(R) |CC> ].

Fixed partition A = {0,1,2}, B = {3,4,5}; the 6b Jacobi coordinates of svm.py are already the channel coordinates
(x1, x2 internal to A, x3, x4 internal to B, x5 = R = c_B - c_A).
Channels in colour x spin (colour singlets x total S = 0, 25 states):
  |OO>  both triplets colour singlets (spin 3/2 each), coupled to S = 0
  |CC>  both triplets colour octets with spin 1/2, coupled to a colour singlet with S = 0
  each antisymmetric in colour x spin within its triplet.  Sign convention: the totally antisymmetric colour-spin
  state (all six quarks in one orbital) is (|OO> + 2|CC>)/sqrt(5), and psi_OO > 0 at large R.
Both blocks carry the same permutation-symmetric spatial function phi(x1, x2) = sum_n a_n exp(-beta_n Q/2),
Q = sum_{i<j} r_ij^2 = (3/2) x1^2 + 2 x2^2, normalised; by default fitted to the free Omega of the same order and
coupling (--block fit), or a single Gaussian (--block gauss --s s) with each quark smeared as exp(-(r_i - c)^2/(2 s^2))
about the baryon centre (beta = 1/(3 s^2), s in a.u.).
  psi_c(R) = <phi_A phi_B chi_c delta(x5 - R) | Psi>,   <Psi|Psi> = 1,
exact Gaussian integrals over x1..x4 (Schur complement) for every basis term and permutation.
w_c = 10 int |psi_c|^2 d^3R is 1 for two free baryons far apart (phi exact); the ten groupings are not orthogonal
where the baryons overlap, so w_OO + w_CC need not be 1.
Units: code lengths in 1/m; output R in a.u. (length 1/((2/3) alpha_au m)) and, with --m, in fm.
usage: python proj2ch.py --six six.npz --bbb bbb.npz --order NLO --alpha a --mu mu_over_m --nf 4 --m 5039.57
           --bc Bc_a.npz Bc_b.npz --out prefix [--rediag] [--test]"""
import argparse
import json
import math
import time

import numpy as np

import svm as S
import gfmc_pnrqcd as G

ap = argparse.ArgumentParser()
ap.add_argument("--six", required=True)
ap.add_argument("--bbb", required=True)
ap.add_argument("--order", default="NLO")
ap.add_argument("--alpha", type=float, required=True)
ap.add_argument("--mu", type=float, default=-1.0, help="mu in units of m (<= 0: 4 alpha m)")
ap.add_argument("--nf", type=int, default=4)
ap.add_argument("--m", type=float, default=0.0, help="quark mass in MeV (fm output)")
ap.add_argument("--alpha_au", type=float, default=None, help="alpha defining the a.u. of the output (default --alpha)")
ap.add_argument("--bc", nargs="*", default=[], help="candidate colour bases of the machine that built six.npz")
ap.add_argument("--rediag", action="store_true", help="recompute S, H with this alpha and mu (scale variation)")
ap.add_argument("--block", default="fit", choices=["fit", "gauss"])
ap.add_argument("--s", type=float, default=0.7, help="--block gauss: quark smearing radius in a.u.")
ap.add_argument("--nphi", type=int, default=8)
ap.add_argument("--Rmax", type=float, default=30.0, help="a.u.")
ap.add_argument("--nR", type=int, default=241)
ap.add_argument("--test", action="store_true")
ap.add_argument("--out", required=True)
a = ap.parse_args()
t0 = time.time()
L = 2 / 3 * (a.alpha_au or a.alpha)            # a.u. length in code units is 1/L
HBARC = 197.3269804
TWOPI6 = (2 * math.pi) ** 6
log = []


def say(*s):
    msg = " ".join(str(x) for x in s)
    print(msg, flush=True)
    log.append(msg)


def nrm(A, n):
    return (math.pi ** n / np.linalg.det(A)) ** -0.75


def ov(A, B):
    """<g_A|g_B> of normalised Gaussians, n Jacobi vectors in 3D."""
    n = A.shape[-1]
    return (2 ** n * np.sqrt(np.linalg.det(A) * np.linalg.det(B)) / np.linalg.det(A + B)) ** 1.5


DQ = np.diag([1.5, 2.0])                       # Q = sum_{i<j} r_ij^2 of a triplet in (x1, x2)

# ---------------------------------------------------------------- free Omega and the block function phi
sy3 = S.System("bbb", alpha=a.alpha, order=a.order, nf=a.nf, mu=a.mu)
d3 = dict(np.load(a.bbb))
if a.rediag:
    S3, H3 = S.full_matrices(sy3, d3["As"], d3["Us"])
else:
    S3, H3 = d3["S"], d3["H"]
E3, V3 = S.canon(S3, H3)
c3 = V3[:, 0]
q3 = sy3.Q0[:, 0, 0]
assert np.allclose(q3, q3[0]), "baryon colour-spin factor not permutation invariant"
f3 = q3.sum() / math.sqrt(len(q3))              # <Gsym|psi_Omega> = f3 sum_k c_k u_k <Gsym|g_k>
cu3 = c3 * d3["Us"][:, 0]


def omega_overlap(betas):
    """Gram matrix of normalised hyperradial Gaussians and their overlaps with the normalised free Omega."""
    Ds = [b * DQ for b in betas]
    gram = np.array([[ov(x, y) for y in Ds] for x in Ds])
    bvec = np.array([f3 * np.sum(cu3 * np.array([ov(x, A) for A in d3["As"]])) for x in Ds])
    return gram, bvec


if a.block == "fit":
    betas = np.geomspace(0.01, 20.0, a.nphi) * L ** 2           # a.u.^-2 -> code units
    gram, bvec = omega_overlap(betas)
    coef = np.linalg.solve(gram, bvec)
    coef /= math.sqrt(coef @ gram @ coef)
    phi_ov = float(coef @ bvec)
    bmax = np.geomspace(0.003, 60.0, 16) * L ** 2
    g2, b2 = omega_overlap(bmax)
    phi_ov_max = float(math.sqrt(b2 @ np.linalg.lstsq(g2, b2, rcond=1e-13)[0]))
else:
    betas = np.array([1 / (3 * a.s ** 2)]) * L ** 2
    gram, bvec = omega_overlap(betas)
    coef = np.array([1.0])
    phi_ov, phi_ov_max = float(bvec[0]), float("nan")
alph = coef * np.array([nrm(b * DQ, 2) for b in betas])          # phi = sum alph_n exp(-beta_n Q / 2)
say(f"bbb {a.order} alpha={a.alpha}: E_Omega = {E3[0]:.8f} m;  <phi|Omega> = {phi_ov:.6f}"
    f"  (best hyperradial {phi_ov_max:.6f});  block {a.block}")

# ---------------------------------------------------------------- 6Q state, colour basis check
sy = S.System("6b", alpha=a.alpha, order=a.order, nf=a.nf, mu=a.mu)
d = dict(np.load(a.six))
chk = [0, 1, d["As"].shape[0] - 1]
Us = None
for f in [None] + a.bc:
    U = d["Us"] if f is None else d["Us"] @ (sy.Bc.T @ np.load(f)["Bc"]).T
    Sc, _ = S.full_matrices(sy, d["As"][chk], U[chk])
    if np.allclose(Sc, d["S"][np.ix_(chk, chk)], rtol=1e-8, atol=1e-10):
        Us = U
        say("colour basis of the basis file:", f or "this machine")
        break
assert Us is not None, "no candidate colour basis reproduces the stored overlaps"
As = d["As"]
K = len(As)
if a.rediag:
    t = time.time()
    S6, H6 = S.full_matrices(sy, As, Us)
    say(f"re-diagonalised 6b at alpha={a.alpha} mu={a.mu}: {time.time() - t:.0f}s")
else:
    S6, H6 = d["S"], d["H"]
E6, V6 = S.canon(S6, H6)
c6 = V6[:, 0]
B_m = 2 * E3[0] - E6[0]
say(f"6b: E = {E6[0]:.8f} m, B = {B_m:.4e} m" + (f" = {B_m * a.m:.3f} MeV" if a.m else "")
    + f", B/|2E_Omega| = {100 * B_m / abs(2 * E3[0]):.4f}%")

# ---------------------------------------------------------------- colour x spin: channels
N = 6
SS = sum(G.two_site_matrix(G.PAULI, G.PAULI, i, j, N, 2) for i in range(N) for j in range(i + 1, N)).real
w, Uu = np.linalg.eigh(0.75 * N * np.eye(2 ** N) + 0.5 * SS)
Bs = Uu[:, np.abs(w) < 1e-8]
dimS, dc = Bs.shape[1], sy.dc
I_c, I_s = np.eye(dc), np.eye(dimS)


def transp(i, j):
    p = np.arange(N)
    p[i], p[j] = j, i
    return np.kron(sy.Bc.T @ G.perm_matrix(p, N, 3) @ sy.Bc, Bs.T @ G.perm_matrix(p, N, 2) @ Bs)


def spin2(tri):
    return Bs.T @ (2.25 * np.eye(2 ** N) + 0.5 * sum(G.two_site_matrix(G.PAULI, G.PAULI, i, j, N, 2).real
                                                     for i, j in ((tri[0], tri[1]), (tri[0], tri[2]), (tri[1], tri[2])))) @ Bs


pidx = {tuple(p): k for k, p in enumerate(sy.pairs)}
CasA = 4 * I_c + 2 * sum(sy.Cp[pidx[p]] for p in ((0, 1), (0, 2), (1, 2)))
CasB = 4 * I_c + 2 * sum(sy.Cp[pidx[p]] for p in ((3, 4), (3, 5), (4, 5)))
S2A, S2B = spin2((0, 1, 2)), spin2((3, 4, 5))
TA = [transp(0, 1), transp(1, 2), transp(3, 4), transp(4, 5)]


def common(ops):
    """Unique vector v with O v = t v for every (O, t); asserts a one-dimensional solution space."""
    M = sum((O - t * np.eye(len(O))).T @ (O - t * np.eye(len(O))) for O, t in ops)
    ev, X = np.linalg.eigh(M)
    nz = int(np.sum(ev < 1e-9))
    assert nz == 1, f"solution space has dimension {nz}"
    return X[:, 0]


chi_OO = common([(np.kron(CasA, I_s), 0), (np.kron(CasB, I_s), 0)] + [(T, -1) for T in TA])
chi_CC = common([(np.kron(CasA, I_s), 3), (np.kron(CasB, I_s), 3), (np.kron(I_c, S2A), 0.75),
                 (np.kron(I_c, S2B), 0.75)] + [(T, -1) for T in TA])
chi_A = common([(transp(i, i + 1), -1) for i in range(N - 1)])
s2_OO = float(chi_OO @ np.kron(I_c, S2A) @ chi_OO)
say(f"channels unique; S_A^2 in OO = {s2_OO:.6f} (15/4 expected); <OO|CC> = {chi_OO @ chi_CC:.1e}")
pa = np.array([chi_A @ chi_OO, chi_A @ chi_CC]) ** 2
say(f"all six quarks in one orbital: OO {pa[0]:.6f}, CC {pa[1]:.6f} (1/5, 4/5 expected), sum {pa.sum():.6f}")

# ---------------------------------------------------------------- expansion Psi = sum_{k,P} exp(-x A_kP x/2) v_kP
chi_in_Bs = Bs.T @ sy.chis.T                                   # (dimS, ds)
perms = list(G.group_perms(N, G.SYSTEMS[sy.gsys][2]))
assert len(perms) == sy.nP
Ps = [Bs.T @ G.perm_matrix(p, N, 2) @ Bs for p, s in perms]
sg = np.array([s for p, s in perms], float)
Qcs = np.array([s * np.kron(pc, ps) for s, pc, ps in zip(sg, sy.Pc, Ps)])          # (P, 25, 25), as svm_trial.py


def expand(As, Us, c):
    """Terms of sum_k c_k A[g_k u_k] / sqrt(|G|) (norm 1 when c^T S c = 1): matrices (T, 5, 5), vectors (T, 25)."""
    nr = np.array([nrm(A, sy.n) for A in As])
    u25 = np.einsum("kcs,ts->kct", Us.reshape(len(As), dc, sy.ds), chi_in_Bs).reshape(len(As), -1)
    v = np.einsum("Pij,kj->kPi", Qcs, u25) * (c * nr / math.sqrt(sy.nP))[:, None, None]
    Ap = np.einsum("Pji,kjl,Plm->kPim", sy.T, As, sy.T)
    return Ap.reshape(-1, sy.n, sy.n), v.reshape(-1, dc * dimS)


Rau = np.linspace(0, a.Rmax, a.nR)
Rc = Rau / L                                   # code units
R2 = Rc ** 2


def project(Ap, v, chis, alph, betas, chunk=40000):
    """psi_c(R) on the grid (code units), c over the rows of chis."""
    proj = v @ chis.T                          # (T, nc)
    out = np.zeros((len(chis), len(Rc)))
    for n_, bn in enumerate(betas):
        for m_, bm in enumerate(betas):
            Dm = np.zeros((5, 5))
            Dm[:2, :2], Dm[2:4, 2:4] = bn * DQ, bm * DQ
            for s0 in range(0, len(Ap), chunk):
                M = Ap[s0:s0 + chunk] + Dm
                Mi = np.linalg.inv(M)
                s55 = Mi[:, 4, 4]
                det_ii = np.linalg.det(M) * s55
                pre = alph[n_] * alph[m_] * TWOPI6 * det_ii ** -1.5
                E = np.exp(-0.5 * np.outer(1 / s55, R2))
                out += (proj[s0:s0 + chunk] * pre[:, None]).T @ E
    return out


def weights(psi):
    return 10 * np.trapezoid(4 * math.pi * Rc ** 2 * psi ** 2, Rc, axis=-1)


chis = np.array([chi_OO, chi_CC])
res = dict(args=vars(a), K=K, E_6b=float(E6[0]), E_bbb=float(E3[0]), B_m=float(B_m),
           B_MeV=float(B_m * a.m) if a.m else None, au_in_code=1 / L,
           au_in_fm=(HBARC / a.m / L) if a.m else None,
           phi=dict(beta_au=list(betas / L ** 2), coef_normalised=list(coef), overlap=phi_ov,
                    best_hyperradial_overlap=phi_ov_max), checks={})

# ---------------------------------------------------------------- tests of the projection
if a.test:
    for name, beta_au, gam in (("one orbital", 0.15, None), ("separated", 0.15, 0.15 * 9 / 100)):
        b = beta_au * L ** 2
        g = 9 * b if gam is None else gam * L ** 2
        At = np.diag([3 * b, 4 * b, 3 * b, 4 * b, g])[None]
        Ut = sy.colour_vec("1x1").reshape(1, -1)
        St, _ = S.full_matrices(sy, At, Ut)
        ct = np.array([1 / math.sqrt(St[0, 0])])
        Apt, vt = expand(At, Ut, ct)
        pt = project(Apt, vt, chis, np.array([nrm(2 * b * DQ, 2)]), np.array([2 * b]))
        wt = weights(pt)
        say(f"test {name}: w_OO = {wt[0]:.5f}, w_CC = {wt[1]:.5f}  (expected {'2, 8' if gam is None else 'about 1, 0'})")
        res["checks"][f"test_{name}"] = list(wt)

# ---------------------------------------------------------------- the ground state
t = time.time()
Ap, v = expand(As, Us, c6)
psi = project(Ap, v, chis, alph, betas)
say(f"projection: {len(Ap)} terms x {len(betas) ** 2} block pairs, {time.time() - t:.0f}s")
tail = (Rau > 6) & (Rau < 10)
if np.mean(psi[0][tail]) < 0:
    psi[0] *= -1
    chi_OO *= -1
if chi_A @ chi_OO < 0:
    chi_A *= -1
if chi_A @ chi_CC < 0:
    psi[1] *= -1
    chi_CC *= -1
w_c = weights(psi)
psi_au = psi * L ** -1.5                     # a.u.^-3/2
dens = 4 * math.pi * Rau ** 2 * psi_au ** 2  # per a.u.
share = psi[1] ** 2 / (psi[0] ** 2 + psi[1] ** 2 + 1e-300)
kfit = (Rau > 5) & (Rau < 10)
kappa = -np.polyfit(Rau[kfit], np.log(np.abs(Rau[kfit] * psi_au[0][kfit])), 1)[0]
ipk = int(np.argmax(dens[1]))


def first_R(mask):
    i = np.where(mask)[0]
    return float(Rau[i[0]]) if len(i) else float("nan")


gone = first_R((Rau > Rau[ipk]) & (dens[1] < 0.01 * dens[1, ipk]))
share_lt = first_R((Rau > Rau[ipk]) & (share < 0.01))
bins = [(1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (4.0, 5.0), (6.0, 8.0)]
sb = {}
for lo, hi in bins:
    m_ = (Rau >= lo) & (Rau <= hi)
    sb[f"{lo}-{hi}"] = float(np.average(share[m_], weights=(dens[0] + dens[1])[m_]))
say(f"w_OO = {w_c[0]:.5f}, w_CC = {w_c[1]:.5f};  CC density peaks at R = {Rau[ipk]:.2f} a.u., below 1% of its peak"
    f" beyond {gone:.2f} a.u., CC share below 1% beyond {share_lt:.2f} a.u.")
say(f"tail kappa (5-10 a.u.) = {kappa:.4f} a.u.;  CC share by R bin: " + ", ".join(f"{k} {x:.3f}" for k, x in sb.items()))
res.update(w_OO=float(w_c[0]), w_CC=float(w_c[1]), kappa_tail_au=float(kappa), R_CC_peak_au=float(Rau[ipk]),
           R_CC_dens_1pct_au=float(gone), R_CC_share_1pct_au=float(share_lt), CC_share_bins=sb,
           R_au=list(Rau), psi_OO_au=list(psi_au[0]), psi_CC_au=list(psi_au[1]), dens_OO_au=list(dens[0]),
           dens_CC_au=list(dens[1]), CC_share=list(share))
res["checks"].update(chi_unique=True, S2A_in_OO=s2_OO, one_orbital_shares=list(pa))
fmu = None
if a.m:
    fmu = HBARC / a.m / L                    # fm per a.u.
    res.update(R_fm=list(Rau * fmu), psi_OO_fm=list(psi_au[0] * fmu ** -1.5), psi_CC_fm=list(psi_au[1] * fmu ** -1.5))
res["log"], res["t"] = log, time.time() - t0
json.dump(res, open(a.out + ".json", "w"), indent=1)
hdr = [f"Two-channel form of the 6Q ground state, {a.order}, alpha_s = {a.alpha}, mu/m = {a.mu}, n_f = {a.nf}"
       + (f", m_Q = {a.m} MeV" if a.m else " (universal, atomic units)"),
       "|Psi> = A[ psi_OO(R) |Omega Omega> + psi_CC(R) |CC> ], R = distance between the centres of the two triplets.",
       "OO: two colour-singlet spin-3/2 triplets coupled to S=0.  CC: two colour-octet spin-1/2 triplets coupled to a",
       "colour singlet with S=0.  Each triplet antisymmetric in colour x spin.  Sign: the totally antisymmetric",
       "colour-spin state is (|OO> + 2|CC>)/sqrt(5); psi_OO > 0.",
       "Both triplets carry phi(r1,r2,r3) = sum_n a_n exp(-beta_n sum_{i<j} r_ij^2 / 2) (normalised), "
       + ("fitted to the free Omega" if a.block == "fit" else f"quark smearing s = {a.s} a.u."),
       "  beta_n [a.u.^-2]: " + " ".join(f"{x:.6g}" for x in betas / L ** 2),
       "  a_n (normalised Gaussians): " + " ".join(f"{x:.6g}" for x in coef),
       f"  <phi|Omega> = {phi_ov:.5f}",
       f"Psi normalised to 1.  w_c = 10 int |psi_c|^2 d^3R: w_OO = {w_c[0]:.4f}, w_CC = {w_c[1]:.4f} (1 and 0 for"
       " two free baryons far apart).",
       "1 a.u. = 1/((2/3) alpha_s m) = " + (f"{fmu:.5f} fm" if fmu else "atomic unit")]
if fmu:
    tab = np.c_[Rau * fmu, psi_au[0] * fmu ** -1.5, psi_au[1] * fmu ** -1.5, Rau]
    cols = "R [fm]   psi_OO [fm^-3/2]   psi_CC [fm^-3/2]   R [a.u.]"
else:
    tab = np.c_[Rau, psi_au[0], psi_au[1]]
    cols = "R [a.u.]   psi_OO [a.u.^-3/2]   psi_CC [a.u.^-3/2]"
np.savetxt(a.out + ".txt", tab, fmt="%.6e", header="\n".join(hdr + ["columns: " + cols]))
say(f"saved {a.out}.json/.txt  ({time.time() - t0:.0f}s)")
