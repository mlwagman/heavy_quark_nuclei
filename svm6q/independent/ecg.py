"""Independent ECG/SVM machinery for N identical heavy quarks, LO pNRQCD Coulomb.

H = sum_i p_i^2/2 + alpha sum_{i<j} T_i.T_j / r_ij,  m=1, alpha=1.5.
Basis: A[ exp(-x^T A x/2) * chi ],  chi in (colour singlets) x (spin S,M),
A = antisymmetriser over S_N acting on space, colour and spin together.

Conventions
-----------
Permutation pi (tuple) acts on N-particle objects as
   (P f)(r_1..r_N ; a_1..a_N) = f(r_pi(1)..r_pi(N) ; a_pi(1)..a_pi(N)).
Spatially (Pi r)_i = r_pi(i), so in Jacobi coords x -> T_P x with
T_P = (U Pi U^-1)[:n,:n].  On colour/spin tensors new[i] = old[i_pi].
"""
import itertools
import numpy as np

ALPHA = 1.5
SQ2PI = np.sqrt(2.0 / np.pi)


# ---------------------------------------------------------------- group
def perms_and_signs(N):
    perms = np.array(list(itertools.permutations(range(N))))
    signs = np.array([(-1) ** sum(1 for i in range(N) for j in range(i + 1, N) if p[i] > p[j])
                      for p in perms], dtype=float)
    return perms, signs


def permute_tensor(t, p):
    """new[i_0..i_{N-1}] = t[i_p(0)..i_p(N-1)]"""
    pinv = np.argsort(p)
    return np.transpose(t, axes=pinv)


# ---------------------------------------------------------------- geometry
def jacobi_U(N):
    U = np.zeros((N, N))
    for k in range(1, N):
        U[k - 1, :k] = 1.0 / k
        U[k - 1, k] = -1.0
    U[N - 1, :] = 1.0 / N
    return U


class Geometry:
    def __init__(self, N):
        self.N = N
        self.n = N - 1
        U = jacobi_U(N)
        Ui = np.linalg.inv(U)
        self.U, self.Ui = U, Ui
        self.Lam = (U @ U.T)[:N - 1, :N - 1]          # m=1
        self.pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
        self.W = np.array([Ui[i, :N - 1] - Ui[j, :N - 1] for i, j in self.pairs])
        self.perms, self.signs = perms_and_signs(N)
        Ts = []
        for p in self.perms:
            Pi = np.zeros((N, N))
            Pi[np.arange(N), p] = 1.0
            M = U @ Pi @ Ui
            assert np.abs(M[:N - 1, N - 1]).max() < 1e-12
            assert np.abs(M[N - 1, :N - 1]).max() < 1e-12
            Ts.append(M[:N - 1, :N - 1])
        self.T = np.array(Ts)

    def jacobi(self, r):
        """r: (..., N, 3) -> x: (..., n, 3)"""
        return np.einsum('kn,...nc->...kc', self.U[:self.n], r)

    def A_from_pairwidths(self, alph):
        """exp(-sum_{i<j} alph_ij r_ij^2 /2)"""
        return np.einsum('q,qa,qb->ab', alph, self.W, self.W)


# ---------------------------------------------------------------- colour / spin
def gellmann():
    l = np.zeros((8, 3, 3), dtype=complex)
    l[0][0, 1] = l[0][1, 0] = 1
    l[1][0, 1] = -1j; l[1][1, 0] = 1j
    l[2][0, 0] = 1; l[2][1, 1] = -1
    l[3][0, 2] = l[3][2, 0] = 1
    l[4][0, 2] = -1j; l[4][2, 0] = 1j
    l[5][1, 2] = l[5][2, 1] = 1
    l[6][1, 2] = -1j; l[6][2, 1] = 1j
    l[7] = np.diag([1, 1, -2]) / np.sqrt(3)
    return l


def one_body(op, i, N, d):
    mats = [np.eye(d, dtype=complex)] * N
    mats = list(mats)
    mats[i] = op
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def two_body(op1, i, op2, j, N, d):
    mats = [np.eye(d, dtype=complex) for _ in range(N)]
    mats[i] = op1; mats[j] = op2
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def null_space_real(M, tol=1e-9):
    Mr = M.real
    assert np.abs(M.imag).max() < 1e-12
    w, v = np.linalg.eigh(Mr)
    return v[:, np.abs(w) < tol], w


class ColourSpin:
    """Colour singlet space x spin (S,M) space for N quarks."""

    def __init__(self, N, S, M, perms, store_full=False):
        self.N = N
        T = gellmann() / 2
        G = [sum(one_body(T[a], i, N, 3) for i in range(N)) for a in range(8)]   # total generators
        Cas = sum(G[a] @ G[a] for a in range(8))
        self.cvec, _ = null_space_real(Cas)                    # (3^N, dc)
        self.dc = self.cvec.shape[1]
        # exact colour singlet check
        self.singlet_resid = max(np.abs(G[a] @ self.cvec).max() for a in range(8))
        pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
        self.TT = []
        self.TTfull = {}
        for (i, j) in pairs:
            TiTj = sum(two_body(T[a], i, T[a], j, N, 3) for a in range(8))
            if store_full: self.TTfull[(i, j)] = TiTj
            m = self.cvec.T @ TiTj @ self.cvec
            assert np.abs(m.imag).max() < 1e-12
            self.TT.append(m.real)
        self.TT = np.array(self.TT)                            # (npairs, dc, dc)
        # spin
        sig = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]) / 2
        Sf = np.array([sum(one_body(sig[c], i, N, 2) for i in range(N)) for c in range(3)])
        S2 = sum(Sf[c] @ Sf[c] for c in range(3))
        Q = (S2 - S * (S + 1) * np.eye(2 ** N)) @ (S2 - S * (S + 1) * np.eye(2 ** N)).conj().T \
            + (Sf[2] - M * np.eye(2 ** N)) @ (Sf[2] - M * np.eye(2 ** N))
        self.svec, _ = null_space_real(Q, tol=1e-8)
        self.ds = self.svec.shape[1]
        self.S2full, self.Szfull, self.Gfull = S2, Sf[2], G
        # permutation reps
        self.Dc = np.array([self._rep(self.cvec, p, 3) for p in perms])
        self.Ds = np.array([self._rep(self.svec, p, 2) for p in perms])

    def _rep(self, vecs, p, d):
        N = self.N
        out = np.zeros((vecs.shape[1], vecs.shape[1]))
        Pv = np.array([permute_tensor(vecs[:, b].reshape((d,) * N), p).ravel() for b in range(vecs.shape[1])]).T
        out = vecs.T @ Pv
        assert np.abs(out @ out.T - np.eye(out.shape[0])).max() < 1e-10
        return out

    def full_tensor(self, X):
        """X (dc,ds) -> full colour x spin tensor (3^N, 2^N)"""
        return self.cvec @ X @ self.svec.T


# ---------------------------------------------------------------- matrix elements
class Basis:
    """Stores basis functions and computes H,S rows."""

    def __init__(self, geo, cs, perm_weight=None, alpha=ALPHA):
        self.geo, self.cs, self.alpha = geo, cs, alpha
        self.n = geo.n
        # sign(P) included in permutation weight
        self.sgn = geo.signs
        self.As, self.Xs = [], []
        self.B, self.Y, self.ldA = [], [], []
        self.WT = geo.W.T.copy()

    def prep(self, A, X):
        g, cs = self.geo, self.cs
        B = np.einsum('pji,jk,pkl->pil', g.T, A, g.T)           # T^T A T
        Y = np.einsum('pab,bc,pdc->pad', cs.Dc, X, cs.Ds)        # Dc X Ds^T
        Y = Y * self.sgn[:, None, None]
        ld = np.linalg.slogdet(A)[1]
        return B, Y, ld

    def add(self, A, X, prep=None):
        if prep is None:
            prep = self.prep(A, X)
        B, Y, ld = prep
        self.As.append(A); self.Xs.append(X)
        self.B.append(B); self.Y.append(Y); self.ldA.append(ld)

    def row(self, A, X, Bl, Yl, ldl):
        """<A,X | H,1 | sum_P sgn(P) P[G_l X_l]> for stacked l. Bl (L,np,n,n), Yl (L,np,dc,ds), ldl (L,)
        returns h (L,), s (L,) ; spatial Gaussians normalised to 1."""
        n = self.n
        ldk = np.linalg.slogdet(A)[1]
        C = A[None, None] + Bl
        Lc = np.linalg.cholesky(C)
        ldC = 2 * np.log(np.diagonal(Lc, axis1=-2, axis2=-1)).sum(-1)
        Ci = np.linalg.inv(C)
        Ssp = np.exp(1.5 * (n * np.log(2.0) + 0.5 * (ldk + ldl[:, None]) - ldC))   # (L,np)
        ALB = np.matmul(A @ self.geo.Lam, Bl)
        kin = 1.5 * np.einsum('lpik,lpki->lp', ALB, Ci, optimize=True)            # (3/2) Tr(A Lam B C^-1)
        CW = np.matmul(Ci, self.WT)
        q = np.einsum('qa,lpaq->lpq', self.geo.W, CW, optimize=True)              # w^T C^-1 w
        inv_r = SQ2PI / np.sqrt(q)
        Yf = Yl.reshape(Yl.shape[0], Yl.shape[1], -1)
        ov_cs = Yf @ X.ravel()
        TX = np.einsum('qba,bc->qac', self.cs.TT, X).reshape(len(self.cs.TT), -1)
        pot_cs = Yf @ TX.T
        s = (Ssp * ov_cs).sum(1)
        h = (Ssp * (kin * ov_cs + self.alpha * (inv_r * pot_cs).sum(2))).sum(1)
        return h, s

    def row_vs_basis(self, A, X, chunk=64):
        L = len(self.As)
        if L == 0:
            return np.zeros(0), np.zeros(0)
        hs, ss = [], []
        for a in range(0, L, chunk):
            b = min(L, a + chunk)
            h, s = self.row(A, X, np.array(self.B[a:b]), np.array(self.Y[a:b]), np.array(self.ldA[a:b]))
            hs.append(h); ss.append(s)
        return np.concatenate(hs), np.concatenate(ss)

    def diag(self, A, X, prep=None):
        if prep is None:
            prep = self.prep(A, X)
        B, Y, ld = prep
        h, s = self.row(A, X, B[None], Y[None], np.array([ld]))
        return h[0], s[0]

    def full_matrices(self, chunk=64):
        K = len(self.As)
        H = np.zeros((K, K)); S = np.zeros((K, K))
        for k in range(K):
            Bl = np.array(self.B[:k + 1]); Yl = np.array(self.Y[:k + 1]); ld = np.array(self.ldA[:k + 1])
            hh, ss = [], []
            for a in range(0, k + 1, chunk):
                b = min(k + 1, a + chunk)
                h, s = self.row(self.As[k], self.Xs[k], Bl[a:b], Yl[a:b], ld[a:b])
                hh.append(h); ss.append(s)
            H[k, :k + 1] = np.concatenate(hh); S[k, :k + 1] = np.concatenate(ss)
            H[:k + 1, k] = H[k, :k + 1]; S[:k + 1, k] = S[k, :k + 1]
        return H, S


def lowest_eig(H, S, cut=1e-12):
    """Canonical orthogonalisation with relative cutoff on overlap eigenvalues."""
    d = 1.0 / np.sqrt(np.diag(S))
    Hn = H * d[:, None] * d[None, :]
    Sn = S * d[:, None] * d[None, :]
    w, v = np.linalg.eigh(Sn)
    keep = w > cut * w.max()
    Xm = v[:, keep] / np.sqrt(w[keep])
    Ho = Xm.T @ Hn @ Xm
    e, c = np.linalg.eigh(Ho)
    coef = (Xm @ c[:, 0]) * d
    return e[0], coef, keep.sum(), w.min() / w.max()
