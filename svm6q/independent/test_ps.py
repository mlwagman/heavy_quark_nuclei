"""Validate the Gaussian integrals on Ps^- (e+ e- e-, all m=1). Known E = -0.2620050702..."""
import numpy as np
from ecg import Geometry, Basis, lowest_eig
from svm import SVM


class DummyCS:
    pass


geo = Geometry(3)
# restrict permutation group to {id, swap(1,2)} : spatially symmetric for the e- pair (spin singlet)
keep = [i for i, p in enumerate(geo.perms) if p[0] == 0]
geo.perms = geo.perms[keep]; geo.T = geo.T[keep]; geo.signs = np.ones(len(keep))
cs = DummyCS()
cs.dc = cs.ds = 1
cs.Dc = np.ones((len(keep), 1, 1)); cs.Ds = np.ones((len(keep), 1, 1))
# pairs (0,1),(0,2),(1,2): charges -1,-1,+1
cs.TT = np.array([[[-1.0]], [[-1.0]], [[1.0]]])
b = Basis(geo, cs, alpha=1.0)


def gen(rng):
    bw = np.exp(rng.uniform(np.log(0.05), np.log(30.0), 3))
    return geo.A_from_pairwidths(1 / bw ** 2), np.ones((1, 1))


rng = np.random.default_rng(1)
s = SVM(b, gen, rng)
for K in range(1, 121):
    s.add_one(20)
    if K % 20 == 0:
        print(K, f"{s.E:.10f}", flush=True)
for c in range(3):
    s.refine(10)
    print('refine', c, f"{s.E:.10f}", flush=True)
H, S = b.full_matrices()
print('rebuild consistency', np.abs(H - s.H).max(), np.abs(S - s.S).max())
print('E from rebuild', lowest_eig(H, S)[0], ' ref -0.2620050702')
