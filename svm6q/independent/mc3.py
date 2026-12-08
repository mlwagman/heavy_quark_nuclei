"""Metropolis MC check of <H> for the converged 3-quark state (colour eps, S=3/2, space symmetric)."""
import sys
import numpy as np
from ecg import Geometry, SQ2PI

fn = sys.argv[1]; nmc = int(sys.argv[2])
d = np.load(fn)
As, c, E = d['A'], d['coef'], float(d['E'])
geo = Geometry(3)
B = np.einsum('pji,kjl,plm->kpim', geo.T, As, geo.T)        # T^T A T
ld = np.linalg.slogdet(As)[1]
cn = c * np.exp(0.75 * (2 * np.log(2) + ld))
trLB = np.einsum('ab,kpba->kp', geo.Lam, B)


def local(x):
    q = np.einsum('kpab,ac,bc->kp', B, x, x)
    g = np.exp(-0.5 * q) * cn[:, None]
    psi = g.sum()
    Bx = np.einsum('kpab,bc->kpac', B, x)
    quad = np.einsum('kpac,ab,kpbc->kp', Bx, geo.Lam, Bx)
    Tpsi = (-0.5 * (quad - 3 * trLB) * g).sum()
    r = np.linalg.norm(np.einsum('qa,ac->qc', geo.W, x), axis=1)
    V = -np.sum(1 / r)                                         # alpha * (-2/3) = -1 per pair
    return psi * psi, Tpsi / psi, V


rng = np.random.default_rng(5)
x = rng.normal(size=(2, 3)) * 2
n2, tl, vl = local(x)
step, acc, Es, Ts = 0.8, 0, [], []
nburn = 5000
for it in range(nburn + nmc):
    xn = x + step * rng.normal(size=x.shape)
    n2n, tln, vln = local(xn)
    if rng.random() < n2n / n2:
        x, n2, tl, vl = xn, n2n, tln, vln
        acc += 1
    if it < nburn and it % 500 == 499:
        step *= np.exp(acc / 500 - 0.5); acc = 0
    if it >= nburn:
        Es.append(tl + vl); Ts.append(tl)
Es = np.array(Es); Ts = np.array(Ts)
nb = 50
bm = Es[:len(Es) // nb * nb].reshape(nb, -1).mean(1)
err = bm.std(ddof=1) / np.sqrt(nb)
bt = Ts[:len(Ts) // nb * nb].reshape(nb, -1).mean(1)
print(f'E3 analytic {E:.8f};  MC {Es.mean():.6f} +- {err:.6f}  ({(Es.mean()-E)/err:+.2f} sigma); '
      f'<T>_MC = {Ts.mean():.5f} +- {bt.std(ddof=1)/np.sqrt(nb):.5f} (virial: -E = {-E:.6f})')
