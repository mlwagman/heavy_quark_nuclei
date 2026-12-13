"""Colour algebra for two-cluster systems: Omega-Omega (QQQ)(QQQ) and eta-eta (Q Qbar)(Q Qbar).

Builds the 1x1 state and an orthonormal basis of 8x8 total-singlet states, and the colour
matrices needed for the frozen-cluster polarisation calculation:
  C[i,j,s]    = <S_s | T_i.T_j | 11>          (i in A, j in B)
  MAB[i,j]    = <S_s | T_i.T_j | S_t>         (4x4 or 1x1)
  MINT[(p,q)] = <S_s | T_p.T_q | S_t>         (p,q in the same cluster)
  c1[(p,q)]   = <11 | T_p.T_q | 11>           (intra-cluster singlet factors)
"""
import numpy as np
import itertools

lam = np.zeros((8, 3, 3), complex)
lam[0][0, 1] = lam[0][1, 0] = 1
lam[1][0, 1] = -1j; lam[1][1, 0] = 1j
lam[2][0, 0] = 1; lam[2][1, 1] = -1
lam[3][0, 2] = lam[3][2, 0] = 1
lam[4][0, 2] = -1j; lam[4][2, 0] = 1j
lam[5][1, 2] = lam[5][2, 1] = 1
lam[6][1, 2] = -1j; lam[6][2, 1] = 1j
lam[7] = np.diag([1, 1, -2]) / np.sqrt(3)
t = lam / 2


def apply1(M, psi, p):
    out = np.tensordot(M, psi, axes=([1], [p]))
    return np.moveaxis(out, 0, p)


def gen(kind):
    """generator matrices for a quark ('q') or antiquark ('qb')"""
    if kind == 'q':
        return t
    return -np.transpose(t, (0, 2, 1))


def TT(psi, p, q, kinds):
    """apply T_p . T_q to psi"""
    out = np.zeros(psi.shape, complex)
    for a in range(8):
        out += apply1(gen(kinds[p])[a], apply1(gen(kinds[q])[a], psi, q), p)
    return out


def build(system):
    if system == 'baryon':
        kinds = ['q'] * 6
        A, B = [0, 1, 2], [3, 4, 5]
        eps = np.zeros((3, 3, 3))
        for perm in itertools.permutations(range(3)):
            sgn = np.linalg.det(np.eye(3)[list(perm)])
            eps[perm] = sgn
        one = eps.astype(complex) / np.sqrt(6)
        # octet bases: rho ~ (T1-T2)|1>, lambda ~ (T1+T2-2T3)|1>
        def oct_states(local):
            res = []
            for coeffs in ([1, -1, 0], [1, 1, -2]):
                vecs = []
                for a in range(8):
                    v = sum(c * apply1(t[a], one, p) for c, p in zip(coeffs, range(3)))
                    vecs.append(v)
                nrm = np.sqrt(np.vdot(vecs[0], vecs[0]).real)
                res.append([v / nrm for v in vecs])
            return res
        octA = oct_states(None)
        octB = octA
        oneA = oneB = one
    elif system == 'bm':
        kinds = ['q'] * 4 + ['qb']
        A, B = [0, 1, 2], [3, 4]
        eps = np.zeros((3, 3, 3))
        for perm in itertools.permutations(range(3)):
            eps[perm] = np.linalg.det(np.eye(3)[list(perm)])
        oneA = eps.astype(complex) / np.sqrt(6)
        octA = []
        for coeffs in ([1, -1, 0], [1, 1, -2]):
            vecs = [sum(c * apply1(t[a], oneA, p) for c, p in zip(coeffs, range(3))) for a in range(8)]
            nrm = np.sqrt(np.vdot(vecs[0], vecs[0]).real)
            octA.append([v / nrm for v in vecs])
        oneB = np.eye(3, dtype=complex) / np.sqrt(3)
        vecs = [apply1(t[a], oneB, 0) for a in range(8)]
        nrm = np.sqrt(np.vdot(vecs[0], vecs[0]).real)
        octB = [[v / nrm for v in vecs]]
    else:
        kinds = ['q', 'qb', 'q', 'qb']
        A, B = [0, 1], [2, 3]
        one = np.eye(3, dtype=complex) / np.sqrt(3)
        vecs = [apply1(t[a], one, 0) for a in range(8)]
        nrm = np.sqrt(np.vdot(vecs[0], vecs[0]).real)
        octA = [[v / nrm for v in vecs]]
        octB = octA
        oneA = oneB = one
    nA = len(A)
    full11 = np.multiply.outer(oneA, oneB)
    S = []
    for al in range(len(octA)):
        for be in range(len(octB)):
            v = sum(np.multiply.outer(octA[al][a], octB[be][a]) for a in range(8)) / np.sqrt(8)
            S.append(v)
    nS = len(S)
    # orthonormality check
    G = np.array([[np.vdot(x, y) for y in S] for x in S])
    assert np.allclose(G, np.eye(nS)), G
    for x in S:
        assert abs(np.vdot(full11, x)) < 1e-12
    npart = len(kinds)
    C = np.zeros((nA, len(B), nS))
    MAB = np.zeros((nA, len(B), nS, nS))
    for ii, i in enumerate(A):
        for jj, j in enumerate(B):
            v = TT(full11, i, j, kinds)
            proj = np.array([np.vdot(s, v) for s in S])
            assert np.max(abs(proj.imag)) < 1e-12
            # check V|11> lies in span S
            resid = v - sum(p * s for p, s in zip(proj, S))
            assert np.linalg.norm(resid) < 1e-12, np.linalg.norm(resid)
            C[ii, jj] = proj.real
            for tt_, s_t in enumerate(S):
                w = TT(s_t, i, j, kinds)
                col = np.array([np.vdot(s, w) for s in S])
                assert np.max(abs(col.imag)) < 1e-12
                MAB[ii, jj, :, tt_] = col.real
    MINT = {}
    c1 = {}
    for cl in (A, B):
        for p, q in itertools.combinations(cl, 2):
            M = np.zeros((nS, nS))
            for tt_, s_t in enumerate(S):
                w = TT(s_t, p, q, kinds)
                col = np.array([np.vdot(s, w) for s in S])
                assert np.max(abs(col.imag)) < 1e-12
                M[:, tt_] = col.real
            MINT[(p, q)] = M
            c1[(p, q)] = np.vdot(full11, TT(full11, p, q, kinds)).real
    return dict(kinds=kinds, A=A, B=B, C=C, MAB=MAB, MINT=MINT, c1=c1, nS=nS)


if __name__ == '__main__':
    for sysn in ('meson', 'baryon'):
        d = build(sysn)
        print('=====', sysn, 'nS =', d['nS'])
        print('singlet intra factors', d['c1'])
        C = d['C']
        nA, nB = C.shape[:2]
        # check sum rule: sum_s C_ij C_kl = c_ik c_jl / 8
        G = np.einsum('ijs,kls->ijkl', C, C)
        print('|T_i.T_j|11>|^2 diag:', np.round([G[i, j, i, j] for i in range(nA) for j in range(nB)], 6))
        print('cross (i=k, j!=l):', G[0, 0, 0, 1], ' (i!=k, j!=l):', G[0, 0, 1, 1])
        # 8x8 inter-cluster sum T_A.T_B
        TAB = sum(d['MAB'][i, j] for i in range(nA) for j in range(nB))
        print('T_A.T_B in 8x8 block:\n', np.round(TAB, 6))
        for k, M in d['MINT'].items():
            print('intra pair', k, 'octet block:\n', np.round(M, 6))
        # intra sum per cluster
        Asum = sum(M for (p, q), M in d['MINT'].items() if p in d['A'])
        print('sum intra A (8x8 block):\n', np.round(Asum, 6))
        print('MAB[0,0]:\n', np.round(d['MAB'][0, 0], 6))
