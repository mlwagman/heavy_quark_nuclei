"""Six-quark setup: geometry, colour-spin, special states, cluster coordinates."""
import numpy as np
from ecg import Geometry, ColourSpin, Basis, jacobi_U

geo = Geometry(6)
cs = ColourSpin(6, 0, 0, geo.perms)

# |1x1> colour and (3/2 x 3/2)_0 spin in the reduced bases
eps = np.zeros((3, 3, 3))
for (a, b, c), s in {(0, 1, 2): 1, (1, 2, 0): 1, (2, 0, 1): 1, (0, 2, 1): -1, (2, 1, 0): -1, (1, 0, 2): -1}.items():
    eps[a, b, c] = s
c11 = cs.cvec.T @ (np.einsum('abc,def->abcdef', eps, eps).ravel() / 6)
up = np.array([1.0, 0.0]); dn = np.array([0.0, 1.0])
uuuddd = np.einsum('a,b,c,d,e,f->abcdef', up, up, up, dn, dn, dn).ravel()
s33 = cs.svec.T @ uuuddd
s33 /= np.linalg.norm(s33)
X11 = np.outer(c11, s33)

# cluster Jacobi coordinates y: (r1-r2, (r1+r2)/2-r3, r4-r5, (r4+r5)/2-r6, R_A-R_B)
Uy = np.zeros((6, 6))
Uy[0, :2] = [1, -1]; Uy[1, :3] = [0.5, 0.5, -1]
Uy[2, 3:5] = [1, -1]; Uy[3, 3:6] = [0.5, 0.5, -1]
Uy[4, :3] = 1 / 3; Uy[4, 3:] = -1 / 3
Uy[5, :] = 1 / 6
# x = U r, y = Uy r  ->  y = (Uy U^-1) x  on relative part
Myx = (Uy @ np.linalg.inv(geo.U))[:5, :5]


def A_from_cluster(Ay):
    """exp(-y^T Ay y/2) -> exp(-x^T Ax x/2)"""
    return Myx.T @ Ay @ Myx


def cs_antisym_projector():
    P = np.einsum('p,pab,pcd->acbd', geo.signs, cs.Dc, cs.Ds).reshape(25, 25) / len(geo.signs)
    return P


if __name__ == '__main__':
    print('dc', cs.dc, 'ds', cs.ds, 'singlet resid', cs.singlet_resid)
    P = cs_antisym_projector()
    print('trace of colour-spin antisymmetriser', np.trace(P), ' idempotent', np.abs(P @ P - P).max())
    print('|c11|', np.linalg.norm(c11), ' S^2 of s33 ok:',
          np.linalg.norm(cs.S2full @ (cs.svec @ s33)))
    print('Myx block check (CM-free):', np.abs((Uy @ np.linalg.inv(geo.U))[:5, 5]).max())
    import time
    b = Basis(geo, cs)
    rng = np.random.default_rng(0)
    for k in range(64):
        A = geo.A_from_pairwidths(1 / np.exp(rng.uniform(0, 2, 15)) ** 2)
        X = rng.normal(size=(5, 5))
        b.add(A, X)
    A = geo.A_from_pairwidths(1 / np.exp(rng.uniform(0, 2, 15)) ** 2)
    X = rng.normal(size=(5, 5))
    t = time.time()
    h, s = b.row_vs_basis(A, X)
    dt = time.time() - t
    print(f'row vs 64 functions: {dt:.3f}s  -> {dt/64/720*1e6:.2f} us per Gaussian integral set')
    # symmetry check <k|HA|l> = <l|HA|k>
    h2 = np.array([b.row(b.As[l], b.Xs[l], b.prep(A, X)[0][None], b.prep(A, X)[1][None],
                         np.array([b.prep(A, X)[2]]))[0][0] for l in range(5)])
    print('hermiticity', np.abs(h[:5] - h2).max(), np.abs(h[:5]).max())
