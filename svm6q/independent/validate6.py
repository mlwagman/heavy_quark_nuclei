"""Validation of a six-quark SVM state.
(b) pointwise antisymmetry under swapping position+colour+spin of two quarks, colour singlet, S=0
    -- wavefunction evaluated DIRECTLY from the definition (permuting r and full 3^6 x 2^6 tensors),
       independent of the T_P / D(P) machinery, and compared to the reduced evaluation used in MC
(c) stability of E vs overlap-eigenvalue cutoff
(d) Metropolis Monte Carlo <H> vs analytic Rayleigh quotient
"""
import sys, time
import numpy as np
from ecg import Basis, lowest_eig, permute_tensor, SQ2PI, ALPHA
from six import geo, cs

fn = sys.argv[1]
nmc = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
d = np.load(fn)
As, Xs, H, S = d['A'], d['X'], d['H'], d['S']
E3 = float(d['E3'])
K = len(As)
print(f'file {fn}: K={K}, 2E3={2*E3:.10f}')

b = Basis(geo, cs)
for A, X in zip(As, Xs):
    b.add(A, X)

# ---------------- rebuild matrices from scratch and check (c)
t = time.time()
H2, S2 = b.full_matrices()
print(f'rebuild time {time.time()-t:.0f}s;  max|H-H_svm|/max|H| = {np.abs(H2-H).max()/np.abs(H).max():.2e}, '
      f'max|S-S_svm| = {np.abs(S2-S).max():.2e}')
H, S = H2, S2
print('(c) cutoff scan on normalised overlap eigenvalues:')
dn = 1 / np.sqrt(np.diag(S))
wS = np.linalg.eigvalsh(S * dn[:, None] * dn[None, :])
print(f'    overlap eigenvalues: min {wS.min():.3e}  max {wS.max():.3e}  cond {wS.max()/wS.min():.3e}')
for cut in [1e-15, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5]:
    e, c, nk, _ = lowest_eig(H, S, cut)
    print(f'    cut {cut:.0e}: kept {nk:4d}/{K}  E6 = {e:.8f}  Delta = {e-2*E3:+.6f}')
E6, coef, nk, _ = lowest_eig(H, S, 1e-13)
# also via scipy generalized eigensolver (Cholesky), no cutoff
from scipy.linalg import eigh
try:
    eg = eigh(H * dn[:, None] * dn[None, :], S * dn[:, None] * dn[None, :], eigvals_only=True, subset_by_index=[0, 0])[0]
    print(f'    scipy Cholesky generalized eigh (no cutoff): {eg:.8f}')
except Exception as ex:
    print('    scipy eigh failed', ex)
print(f'E6 = {E6:.8f}  Delta = {E6-2*E3:+.6f}  Delta/|2E3| = {(E6-2*E3)/abs(2*E3):+.5f}')
norm2 = coef @ S @ coef
print(f'Rayleigh quotient check: {coef @ H @ coef / norm2:.8f}')
B = np.array(b.B); Y = np.array(b.Y); ld = np.array(b.ldA)
# normalisation of the spatial Gaussians used in matrix elements: (det(2A)/(2pi)^n)^(3/4) -> drop (2pi) const
gnorm = np.exp(0.75 * (geo.n * np.log(2.0) + ld))          # spatial |G|^2 integral = (2pi)^{3n/2}/det(2A)^{3/2}
cn = coef * gnorm


# ---------------- reduced evaluation (uses T_P and D(P))
def psi_red(x):
    """x (5,3) -> Psi (dc,ds)"""
    q = np.einsum('kpab,ac,bc->kp', B, x, x)
    g = np.exp(-0.5 * q) * cn[:, None]
    return np.einsum('kp,kpab->ab', g, Y)


Lam = geo.Lam
trLB = np.einsum('ab,kpba->kp', Lam, B)


def local(x):
    q = np.einsum('kpab,ac,bc->kp', B, x, x)
    g = np.exp(-0.5 * q) * cn[:, None]
    psi = np.einsum('kp,kpab->ab', g, Y)
    Bx = np.einsum('kpab,bc->kpac', B, x)
    quad = np.einsum('kpac,ab,kpbc->kp', Bx, Lam, Bx)
    tg = -0.5 * (quad - 3 * trLB) * g                 # T acting on Gaussian
    Tpsi = np.einsum('kp,kpab->ab', tg, Y)
    rq = np.linalg.norm(np.einsum('qa,ac->qc', geo.W, x), axis=1)
    Vop = ALPHA * np.einsum('q,qab->ab', 1 / rq, cs.TT)
    Vpsi = Vop @ psi
    n2 = np.sum(psi * psi)
    return n2, np.sum(psi * Tpsi) / n2, np.sum(psi * Vpsi) / n2, psi


# ---------------- (b) direct evaluation from definition


def psi_direct(r):
    """r (6,3) -> full tensor (3^6 x 2^6), from Psi = sum_k c_k sum_P sgn(P) P[G_k chi_k]"""
    out = np.zeros((3,) * 6 + (2,) * 6)
    for p, sg in zip(geo.perms, geo.signs):
        rp = r[p]                                     # (P f)(r) = f(r_p(1),...,r_p(6))
        xp = geo.jacobi(rp)
        g = np.exp(-0.5 * np.einsum('kab,ac,bc->k', As, xp, xp)) * cn
        chi = (cs.cvec @ np.einsum('k,kab->ab', g, Xs) @ cs.svec.T).reshape((3,) * 6 + (2,) * 6)
        p12 = np.concatenate([p, p + 6])
        out += sg * permute_tensor(chi, p12)
    return out.reshape(729, 64)


rng = np.random.default_rng(11)
print('(b) pointwise checks at random configurations:')
for trial in range(3):
    r = rng.normal(scale=1.5, size=(6, 3))
    t = time.time()
    psi = psi_direct(r)
    x = geo.jacobi(r)
    pr = cs.cvec @ psi_red(x) @ cs.svec.T
    print(f'  config {trial}: |Psi| = {np.linalg.norm(psi):.4e}; |Psi_direct - Psi_reduced|/|Psi| = '
          f'{np.linalg.norm(psi-pr)/np.linalg.norm(psi):.2e}  ({time.time()-t:.1f}s)')
    for (i, j) in [(0, 1), (0, 4), (2, 5), (3, 4)]:
        rs = r.copy(); rs[[i, j]] = r[[j, i]]
        psis = psi_direct(rs).reshape((3,) * 6 + (2,) * 6)
        ax = list(range(12)); ax[i], ax[j] = ax[j], ax[i]; ax[6 + i], ax[6 + j] = ax[6 + j], ax[6 + i]
        psis = np.transpose(psis, ax).reshape(729, 64)
        print(f'     swap ({i+1},{j+1}): |Psi_swapped + Psi|/|Psi| = {np.linalg.norm(psis+psi)/np.linalg.norm(psi):.2e}'
              f'   |Psi_swapped - Psi|/|Psi| = {np.linalg.norm(psis-psi)/np.linalg.norm(psi):.2f}')
    gres = max(np.linalg.norm(cs.Gfull[a] @ psi) for a in range(8)) / np.linalg.norm(psi)
    sres = np.linalg.norm(psi @ cs.S2full.T) / np.linalg.norm(psi)
    print(f'     colour: max_a |T^a_tot Psi|/|Psi| = {gres:.2e};  spin: |S^2 Psi|/|Psi| = {sres:.2e}')

# ---------------- (d) Metropolis MC
if nmc > 0:
    Tan = None
    # analytic kinetic / potential split
    bT = Basis(geo, cs, alpha=0.0)
    for A, X in zip(As, Xs):
        bT.add(A, X)
    HT, _ = bT.full_matrices()
    Tav = coef @ HT @ coef / norm2
    print(f'(d) analytic: <H> = {E6:.6f}  <T> = {Tav:.6f}  <V> = {E6-Tav:.6f}')
    x = rng.normal(scale=1.0, size=(5, 3))
    n2, tl, vl, _ = local(x)
    step = 0.35
    acc = 0
    Ts, Vs = [], []
    t = time.time()
    nburn = 2000
    for it in range(nburn + nmc):
        xn = x + step * rng.normal(size=x.shape)
        n2n, tln, vln, _ = local(xn)
        if rng.random() < n2n / n2:
            x, n2, tl, vl = xn, n2n, tln, vln
            acc += 1
        if it < nburn and it % 200 == 199:
            ar = acc / 200
            step *= np.exp(ar - 0.5)
            acc = 0
        if it >= nburn:
            Ts.append(tl); Vs.append(vl)
    Ts = np.array(Ts); Vs = np.array(Vs); Es = Ts + Vs

    def blockerr(a):
        errs = []
        for nb in [10, 20, 40, 80]:
            m = len(a) // nb * nb
            bm = a[:m].reshape(nb, -1).mean(1)
            errs.append(bm.std(ddof=1) / np.sqrt(nb))
        return max(errs)

    print(f'    MC ({nmc} samples, step {step:.3f}, acc {acc/nmc:.2f}, {time.time()-t:.0f}s): '
          f'<H> = {Es.mean():.5f} +- {blockerr(Es):.5f}   <T> = {Ts.mean():.5f} +- {blockerr(Ts):.5f}   '
          f'<V> = {Vs.mean():.5f} +- {blockerr(Vs):.5f}')
    print(f'    (E_MC - E_analytic)/sigma = {(Es.mean()-E6)/blockerr(Es):+.2f};  MC Delta = {Es.mean()-2*E3:+.5f}')
