"""Metropolis MC estimate of <H> for the six-quark SVM state, compared to the analytic Rayleigh quotient.
Local energy E_L = Psi(x).(H Psi)(x) / |Psi(x)|^2 with Psi in C^(dc x ds) (colour singlets x spin S=0)."""
import sys, time
import numpy as np
from ecg import Basis, lowest_eig, ALPHA
from six import geo, cs

fn = sys.argv[1]; nmc = int(sys.argv[2]); seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
d = np.load(fn)
As, Xs, H, S = d['A'], d['X'], d['H'], d['S']
E3 = float(d['E3'])
E6, coef, nk, _ = lowest_eig(H, S, 1e-13)
b = Basis(geo, cs)
for A, X in zip(As, Xs):
    b.add(A, X)
K = len(As)
B = np.array(b.B).reshape(K * 720, 25)
Y = np.array(b.Y).reshape(K * 720, 25)
Bm = np.array(b.B)
BLB = np.einsum('kpab,bc,kpcd->kpad', Bm, geo.Lam, Bm).reshape(K * 720, 25)
trLB = np.einsum('ab,kpba->kp', geo.Lam, Bm).ravel()
del Bm
ld = np.array(b.ldA)
cn = np.repeat(coef * np.exp(0.75 * (geo.n * np.log(2.0) + ld)), 720)
TT = cs.TT.reshape(15, 25)


def local(x):
    xx = (x @ x.T).ravel()
    g = np.exp(-0.5 * (B @ xx)) * cn
    psi = (g @ Y).reshape(5, 5)
    tg = -0.5 * (BLB @ xx - 3 * trLB) * g
    Tpsi = (tg @ Y).reshape(5, 5)
    rq = np.linalg.norm(geo.W @ x, axis=1)
    Vop = ALPHA * ((1 / rq) @ TT).reshape(5, 5)
    n2 = np.sum(psi * psi)
    return n2, np.sum(psi * Tpsi) / n2, np.sum(psi * (Vop @ psi)) / n2


rng = np.random.default_rng(seed)
x = rng.normal(scale=1.0, size=(5, 3))
n2, tl, vl = local(x)
step, acc = 0.4, 0
Ts, Vs = [], []
t0 = time.time()
nburn = 5000
for it in range(nburn + nmc):
    xn = x + step * rng.normal(size=x.shape)
    n2n, tln, vln = local(xn)
    if rng.random() < n2n / n2:
        x, n2, tl, vl = xn, n2n, tln, vln
        acc += 1
    if it < nburn and it % 250 == 249:
        step *= np.exp(acc / 250 - 0.5); acc = 0
    if it == nburn - 1:
        acc = 0
    if it >= nburn:
        Ts.append(tl); Vs.append(vl)
Ts = np.array(Ts); Vs = np.array(Vs); Es = Ts + Vs


def blockerr(a):
    out = []
    for nb in [25, 50, 100, 200]:
        m = len(a) // nb * nb
        bm = a[:m].reshape(nb, -1).mean(1)
        out.append(bm.std(ddof=1) / np.sqrt(nb))
    return max(out), out


bT = Basis(geo, cs, alpha=0.0)
for A, X in zip(As, Xs):
    bT.add(A, X)
HT, _ = bT.full_matrices()
Tav = coef @ HT @ coef / (coef @ S @ coef)
eE, eEs = blockerr(Es)
print(f'K={K}: analytic <H> = {E6:.6f}  <T> = {Tav:.6f}  <V> = {E6-Tav:.6f}   (2E3 = {2*E3:.6f})')
print(f'MC {nmc} steps (step {step:.3f}, acc {acc/nmc:.2f}, {time.time()-t0:.0f}s): <H> = {Es.mean():.5f} +- {eE:.5f} '
      f'(block errs {np.round(eEs,5).tolist()})  <T> = {Ts.mean():.5f} +- {blockerr(Ts)[0]:.5f}  '
      f'<V> = {Vs.mean():.5f} +- {blockerr(Vs)[0]:.5f}')
print(f'(E_MC - E_an)/sigma = {(Es.mean()-E6)/eE:+.2f};   MC Delta = {Es.mean()-2*E3:+.5f} +- {eE:.5f}')
np.savez(fn.replace('.npz', f'_mc{seed}.npz'), T=Ts, V=Vs)
