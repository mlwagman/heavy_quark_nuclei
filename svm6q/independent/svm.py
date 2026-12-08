"""Stochastic variational method driver (Varga-Suzuki style)."""
import numpy as np
from ecg import lowest_eig


class SVM:
    def __init__(self, basis, gen, rng, cut=1e-13, lin_tol=1e-9):
        self.b, self.gen, self.rng = basis, gen, rng
        self.H = np.zeros((0, 0)); self.S = np.zeros((0, 0))
        self.cut, self.lin_tol = cut, lin_tol
        self.E = np.inf

    def _trial_energy(self, h, s, hd, sd):
        K = self.H.shape[0]
        H = np.empty((K + 1, K + 1)); S = np.empty((K + 1, K + 1))
        H[:K, :K] = self.H; S[:K, :K] = self.S
        H[K, :K] = H[:K, K] = h; S[K, :K] = S[:K, K] = s
        H[K, K] = hd; S[K, K] = sd
        if sd <= 0:
            return np.inf, H, S
        if K > 0:
            # linear dependence test: 1 - <new|P_old|new>
            d = 1 / np.sqrt(np.diag(S))
            Sn = S * d[:, None] * d[None, :]
            try:
                y = np.linalg.solve(Sn[:K, :K], Sn[:K, K])
                if 1 - Sn[K, :K] @ y < self.lin_tol:
                    return np.inf, H, S
            except np.linalg.LinAlgError:
                return np.inf, H, S
        e = lowest_eig(H, S, self.cut)[0]
        return e, H, S

    def add_one(self, ntrial):
        best = (np.inf, None)
        for _ in range(ntrial):
            A, X = self.gen(self.rng)
            prep = self.b.prep(A, X)
            hd, sd = self.b.diag(A, X, prep)
            h, s = self.b.row_vs_basis(A, X)
            e, H, S = self._trial_energy(h, s, hd, sd)
            if e < best[0]:
                best = (e, (A, X, prep, H, S))
        if best[1] is None:
            return False
        A, X, prep, H, S = best[1]
        self.b.add(A, X, prep)
        self.H, self.S, self.E = H, S, best[0]
        return True

    def refine(self, ntrial, idxs=None):
        """Replace function k by best random trial if energy decreases."""
        K = self.H.shape[0]
        idxs = range(K) if idxs is None else idxs
        nimp = 0
        for k in idxs:
            keep = [i for i in range(K) if i != k]
            Hk = self.H[np.ix_(keep, keep)]; Sk = self.S[np.ix_(keep, keep)]
            sub = _Sub(self.b, keep)
            best = (self.E, None)
            for _ in range(ntrial):
                A, X = self.gen(self.rng)
                prep = self.b.prep(A, X)
                hd, sd = self.b.diag(A, X, prep)
                h, s = sub.row(A, X)
                svm2 = _Tmp(Hk, Sk, self.cut, self.lin_tol)
                e, H, S = SVM._trial_energy(svm2, h, s, hd, sd)
                if e < best[0] - 1e-14:
                    best = (e, (A, X, prep, h, s, hd, sd))
            if best[1] is not None:
                A, X, prep, h, s, hd, sd = best[1]
                self.b.As[k] = A; self.b.Xs[k] = X
                self.b.B[k], self.b.Y[k], self.b.ldA[k] = prep
                hfull = np.empty(K); sfull = np.empty(K)
                hfull[keep] = h; sfull[keep] = s; hfull[k] = hd; sfull[k] = sd
                self.H[k, :] = self.H[:, k] = hfull
                self.S[k, :] = self.S[:, k] = sfull
                self.E = best[0]
                nimp += 1
        return nimp


class _Tmp:
    def __init__(self, H, S, cut, lin_tol):
        self.H, self.S, self.cut, self.lin_tol = H, S, cut, lin_tol


class _Sub:
    def __init__(self, b, keep):
        self.b = b
        self.Bl = np.array([b.B[i] for i in keep])
        self.Yl = np.array([b.Y[i] for i in keep])
        self.ld = np.array([b.ldA[i] for i in keep])

    def row(self, A, X, chunk=64):
        hs, ss = [], []
        for a in range(0, len(self.ld), chunk):
            h, s = self.b.row(A, X, self.Bl[a:a + chunk], self.Yl[a:a + chunk], self.ld[a:a + chunk])
            hs.append(h); ss.append(s)
        return np.concatenate(hs), np.concatenate(ss)
