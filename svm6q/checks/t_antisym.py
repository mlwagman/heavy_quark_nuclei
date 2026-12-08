"""Direct check that sum_P sign(P) [g(T_P x) (P_c x P_s) u] is antisymmetric under exchange of identical particles."""
import numpy as np, svm as S, gens, gfmc_pnrqcd as G
for name, (i, j) in [('bbb', (0, 1)), ('tetra', (0, 2)), ('tetra', (1, 3)), ('6b', (2, 4))]:
    sy = S.System(name); rng = np.random.default_rng(3)
    class M: pass
    mm = M(); mm.rng = rng
    A, u = gens.generic(sy, 1, 10)(mm)
    N = sy.N
    perms = list(G.group_perms(N, G.SYSTEMS[sy.gsys][2]))
    def psi(R):
        x = sy.J @ R
        out = 0
        uu = u.reshape(sy.dc, sy.ds)
        for (p, s), T in zip(perms, sy.T):
            y = T @ x
            g = np.exp(-0.5 * np.einsum('ia,ij,ja->', y, A, y))
            col = sy.Bc @ uu                         # (3^N, ds)
            st = col @ sy.chis                       # (3^N, 2^N)
            st = G.perm_matrix(p, N, 3) @ st @ G.perm_matrix(p, N, 2).T
            out = out + s * g * st
        return out
    R = rng.normal(size=(N, 3)) * 2
    R2 = R.copy(); R2[[i, j]] = R[[j, i]]
    sw = list(range(N)); sw[i], sw[j] = j, i
    a = psi(R2); b = G.perm_matrix(np.array(sw), N, 3) @ psi(R) @ G.perm_matrix(np.array(sw), N, 2).T
    print(name, (i, j), 'norm', np.linalg.norm(a), ' |Psi(swapped R) + swap Psi(R)| =', np.linalg.norm(a + b))
