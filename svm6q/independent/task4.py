"""Task 4: is |1x1> = eps(123)eps(456)/6 an eigenvector of V_AB = sum_{i in A, j in B} w_ij T_i.T_j ?"""
import numpy as np
from ecg import Geometry, ColourSpin

geo = Geometry(6)
cs = ColourSpin(6, 0, 0, geo.perms[:1], store_full=True)
print('colour singlets dc =', cs.dc, ' spin S=0 ds =', cs.ds, ' singlet residual', cs.singlet_resid)
eps = np.zeros((3, 3, 3))
for (a, b, c), s in {(0, 1, 2): 1, (1, 2, 0): 1, (2, 0, 1): 1, (0, 2, 1): -1, (2, 1, 0): -1, (1, 0, 2): -1}.items():
    eps[a, b, c] = s
v11 = np.einsum('abc,def->abcdef', eps, eps).ravel() / 6
print('norm |1x1> =', np.linalg.norm(v11), ' in singlet space:', np.linalg.norm(cs.cvec @ (cs.cvec.T @ v11) - v11))
rng = np.random.default_rng(7)
M = np.full((3, 3), -1 / 12) + np.eye(3) * (1 / 6 + 1 / 12)
for trial in range(3):
    w = rng.uniform(0.2, 2.0, (3, 3)) if trial < 2 else np.ones((3, 3))
    V = np.zeros(729, dtype=complex)
    for i in range(3):
        for j in range(3, 6):
            V += w[i, j - 3] * (cs.TTfull[(i, j)] @ v11)
    exp = np.vdot(v11, V).real
    nrm = np.linalg.norm(V)
    resid = np.linalg.norm(V - exp * v11)
    pred = np.sqrt(8 * np.einsum('ij,kl,ik,jl->', w, w, M, M))
    print(f'w={np.round(w,3).tolist()}\n  <1x1|V_AB|1x1> = {exp:.3e}   |V_AB|1x1>| = {nrm:.6f}   '
          f'|(V-<V>)|1x1>| = {resid:.6f}   analytic sqrt(8 w.(M x M).w) = {pred:.6f}')
# single pair
V = cs.TTfull[(0, 3)] @ v11
print('single pair T_1.T_4: <V> =', np.vdot(v11, V).real, ' |V|1x1>|^2 =', np.linalg.norm(V) ** 2, ' (2/9 =', 2 / 9, ')')
