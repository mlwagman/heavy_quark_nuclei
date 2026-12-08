"""E_3: three-quark colour singlet, S=3/2, full S3 antisymmetrisation (space x colour x spin)."""
import os, sys, time
import numpy as np
from ecg import Geometry, ColourSpin, Basis, lowest_eig
from svm import SVM

geo = Geometry(3)
cs = ColourSpin(3, 1.5, 1.5, geo.perms)
print('dc, ds =', cs.dc, cs.ds, ' singlet resid', cs.singlet_resid)
print('T_i.T_j on singlet:', cs.TT.ravel())
print('sign(P)*Dc*Ds:', (geo.signs * cs.Dc[:, 0, 0] * cs.Ds[:, 0, 0]))
b = Basis(geo, cs)
X = np.ones((1, 1))
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 3
Kmax = int(sys.argv[2]) if len(sys.argv) > 2 else 200
rng = np.random.default_rng(seed)


def gen(rng):
    bw = np.exp(rng.uniform(np.log(0.01), np.log(40.0), 3))
    return geo.A_from_pairwidths(1 / bw ** 2), X


s = SVM(b, gen, rng, cut=1e-14, lin_tol=1e-10)
t0 = time.time()
hist = []
for K in range(1, Kmax + 1):
    s.add_one(30)
    if K % 10 == 0:
        print(K, f"{s.E:.12f}", f"{time.time()-t0:.1f}s", flush=True)
        hist.append((K, s.E))
for c in range(6):
    s.refine(20)
    print('refine', c, f"{s.E:.12f}", flush=True)
    hist.append((Kmax, s.E))
H, S = b.full_matrices()
E, coef, nk, cond = lowest_eig(H, S, 1e-14)
print('rebuild E', f"{E:.12f}", 'kept', nk, 'cond', cond)
for cut in [1e-16, 1e-14, 1e-12, 1e-10, 1e-8]:
    print('cut', cut, f"{lowest_eig(H, S, cut)[0]:.12f}", lowest_eig(H, S, cut)[2])
np.savez(f'basis3_s{seed}_K{Kmax}.npz', A=np.array(b.As), X=np.array(b.Xs), H=H, S=S, E=E, coef=coef,
         hist=np.array(hist))
