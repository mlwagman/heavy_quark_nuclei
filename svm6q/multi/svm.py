"""Stochastic variational method (Suzuki-Varga) with explicitly correlated Gaussians for
heavy (anti)quarks in pNRQCD: H0 = sum p^2/2 + sum_{i<j} T_i.T_j alpha_V(r_ij)/r_ij, units m = 1.

Basis element k: Phi_k = A[ exp(-x^T A_k x / 2) u_k ],  x = Jacobi coordinates (CM removed),
u_k a vector in (colour singlets) x (spin basis of fixed S, M), A = sum_P sign(P) P over
permutations of identical particles acting on space x colour x spin.
<Phi_k|O|Phi_l> is evaluated as <g_k u_k| O |sum_P sign P (g_l u_l)> (A^2 = |G| A, constant dropped).

Pair functions f(r_ij) reduce to the Gaussian variance sig^2 = w^T C^-1 w of r_ij.
Hamiltonian and colour conventions follow gfmc_pnrqcd.py.
"""
import math
import os
import sys

sys.dont_write_bytecode = True  # do not write into the GFMC directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # gfmc_pnrqcd.py sits next to this file
import gfmc_pnrqcd as G  # noqa: E402

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.linalg import eigh  # noqa: E402

jax.config.update("jax_enable_x64", True)
CA, CF = 3.0, 4.0 / 3.0
EG = 0.5772156649015329
SQ2PI = math.sqrt(2 / math.pi)
E1 = 0.5 * (math.log(2) - EG)                      # <ln s / s>_{c=1} / <1/s>
E2 = 0.25 * ((math.log(2) - EG) ** 2 + math.pi ** 2 / 6)  # <ln^2 s / s> / <1/s>
MB = 4868.31

# ------------------------------------------------------------------ systems
JAC = {
    "meson": [[-1, 1]],
    "bbb": [[-1, 1, 0], [-.5, -.5, 1]],
    "6b": [[-1, 1, 0, 0, 0, 0], [-.5, -.5, 1, 0, 0, 0], [0, 0, 0, -1, 1, 0], [0, 0, 0, -.5, -.5, 1],
           [-1 / 3, -1 / 3, -1 / 3, 1 / 3, 1 / 3, 1 / 3]],
    # q0 qbar1 q2 qbar3: x1 = r1-r0, x2 = r3-r2, x3 = CM(23)-CM(01)
    "tetra": [[-1, 1, 0, 0], [0, 0, -1, 1], [-.5, -.5, .5, .5]],
    # q0 q1 q2 (baryon) q3 qbar4 (meson): x4 = CM(34) - CM(012)
    "penta": [[-1, 1, 0, 0, 0], [-.5, -.5, 1, 0, 0], [0, 0, 0, -1, 1], [-1 / 3, -1 / 3, -1 / 3, .5, .5]],
}
SYS = {  # gfmc system, spin kind, clusters (blocks of Jacobi indices), cluster system
    "eta": ("meson", "eta"), "upsilon": ("meson", "upsilon"), "bbb": ("bbb", "bbb"),
    "6b": ("6b", "6b"), "tetra": ("tetra", "tetra"), "penta": ("penta", "penta"),
}


def group_spin(gspins, couple0=False):
    """Spin vector for consecutive flavour groups [(n, S), ...]: each group in |S, M=S>, built from
    n/2 - S singlet pairs followed by spins up.  H does not act on spin, so only the permutation symmetry
    of each group's spin state matters (it fixes the allowed symmetry of the colour-space wavefunction)."""
    up, dn = np.array([1, 0.0]), np.array([0, 1.0])
    sing = (np.kron(up, dn) - np.kron(dn, up)) / math.sqrt(2)
    v = np.ones(1)
    for g, (n, s) in enumerate(gspins):
        k = int(round(n / 2 - s))
        assert 0 <= k and 2 * k <= n
        for _ in range(k):
            v = np.kron(v, sing)
        for _ in range(n - 2 * k):
            v = np.kron(v, dn if (couple0 and g == 1) else up)
    if couple0:                     # |S_b, S_b> |S_c, -S_c> projected on total S = 0 (needs S_b = S_c)
        N = int(round(np.log2(v.size)))
        SS = sum(G.two_site_matrix(G.PAULI, G.PAULI, i, j, N, 2) for i in range(N) for j in range(i + 1, N))
        w, U = np.linalg.eigh(0.75 * N * np.eye(2 ** N) + 0.5 * SS.real)
        P = U[:, np.abs(w) < 1e-8]
        v = P @ (P.T @ v)
        v = v / np.linalg.norm(v)
    return v


def spin_basis(N, kind):
    """Orthonormal vectors spanning the (S, M) subspace needed (all of it where the
    identical-particle group acts reducibly)."""
    v = G.spin_vector(N, kind)
    if kind != "tetra":
        return v[None, :]
    # S=0 for 4 spins: 2-dim; second vector from another seed state
    SS = sum(G.two_site_matrix(G.PAULI, G.PAULI, i, j, N, 2) for i in range(N) for j in range(i + 1, N))
    S2 = 0.75 * N * np.eye(2 ** N) + 0.5 * SS.real
    w, U = np.linalg.eigh(S2)
    P = U[:, np.abs(w) < 1e-8]
    return P.T.copy()


class System:
    def __init__(self, name, alpha=0.227325, order="NLO", nf=4, mu=-1.0, mufac=1.0, masses=None, groups=None, gspins=None,
                 spin0=False, chis=None, qed=0.0):
        """masses, groups, gspins: unequal-mass (mixed-flavour) systems; quarks of one flavour are consecutive,
        groups lists the identical-quark sets and gspins the spin (n, S) of each flavour block (LO only)."""
        self.name = name
        gsys, spink = SYS[name]
        self.gsys = gsys
        N, anti, groups0, clusters = G.SYSTEMS[gsys]
        groups = groups0 if groups is None else groups
        self.N, self.anti = N, anti
        self.m = np.ones(N) if masses is None else np.asarray(masses, float)
        assert masses is None or order == "LO"
        J = np.array(JAC[gsys], float)
        self.J = J
        self.n = n = J.shape[0]
        Jp = np.linalg.pinv(J)
        assert np.allclose(J @ Jp, np.eye(n))
        self.Lam = J @ np.diag(1 / self.m) @ J.T     # sum_i p_i^2 / 2 m_i on functions of x
        self.V = J.copy()                     # p_i = -i sum_k J_ki grad_k  -> v_i = J[:, i]
        Bc, pairs, Cp = G.colour_space(anti)
        self.Bc, self.pairs, self.Cp = Bc, pairs, Cp
        self.W = np.array([Jp[i] - Jp[j] for i, j in pairs])   # r_ij = W_p . x
        self.np = len(pairs)
        self.qqbar = np.array([anti[i] != anti[j] for i, j in pairs])
        if chis is None:
            chis = spin_basis(N, spink) if gspins is None else group_spin(gspins, spin0)[None, :]
        self.chis = chis
        self.dc, self.ds = Bc.shape[1], chis.shape[0]
        self.D = self.dc * self.ds
        # permutations
        # SVM_GROUPS="0,1,2;3,4,5" antisymmetrises only within those sets (mechanism test: no inter-baryon exchange)
        if os.environ.get("SVM_GROUPS") and name == "6b":
            groups = [[int(i) for i in g_.split(",")] for g_ in os.environ["SVM_GROUPS"].split(";")]
        perms = list(G.group_perms(N, groups))
        self.nP = len(perms)
        T, sg, Pc, Ss = [], [], [], []
        SSop = [G.two_site_matrix(G.PAULI, G.PAULI, i, j, N, 2) for i, j in pairs]
        SSs = []
        for p, s in perms:
            Pi = np.zeros((N, N))
            Pi[np.arange(N), p] = 1
            T.append(J @ Pi @ Jp)
            assert s == G.perm_sign(p)
            sg.append(s)
            Pc.append(Bc.T @ G.perm_matrix(p, N, 3) @ Bc)
            Ps = G.perm_matrix(p, N, 2)
            Ss.append(chis.conj() @ Ps @ chis.T)
            SSs.append([chis.conj() @ (M @ (Ps @ chis.T)) for M in SSop])
        self.T = np.array(T)
        self.sg = np.array(sg, float)
        self.Pc = np.array(Pc)
        self.Ss = np.real_if_close(np.array(Ss))
        self.SSs = np.real_if_close(np.array(SSs))           # (P, pair, ds, ds)
        assert np.isrealobj(self.Ss) and np.isrealobj(self.SSs)
        # colour-spin factors (P, D, D): overlap/kinetic, and per pair
        self.Q0 = np.array([s * np.kron(pc, ss) for s, pc, ss in zip(self.sg, self.Pc, self.Ss)])
        self.Qp = np.array([[s * np.kron(C @ pc, ss) for C in Cp] for s, pc, ss in zip(self.sg, self.Pc, self.Ss)])
        self.Qss = np.array([[s * np.kron(C @ pc, sss) for C, sss in zip(Cp, ssl)]
                             for s, pc, ssl in zip(self.sg, self.Pc, self.SSs)])
        P8 = [(2 / 3) * (C + 4 / 3 * np.eye(self.dc)) * q for C, q in zip(Cp, self.qqbar)]
        self.Qann = np.array([[s * np.kron(P8m @ pc, 3 * ss + sss) for P8m, sss in zip(P8, ssl)]
                              for s, pc, ss, ssl in zip(self.sg, self.Pc, self.Ss, self.SSs)])
        # coupling (identical to gfmc_pnrqcd.coupling with its defaults)
        import argparse
        a = argparse.Namespace(alpha=alpha, nf=nf, mu=mu, mufac=mufac)
        co = G.coupling(a)
        self.alpha, self.order, self.co = alpha, order, co
        self.qed = qed      # QED static potential qed/r_ij on every pair (alpha_em Q_q^2 for one flavour), colour-blind
        x = alpha / (4 * math.pi)
        b0, b1, a1, a2 = co["b0"], co["b1"], co["a1"], co["a2"]
        q = [1.0, 0.0, 0.0]
        if order in ("NLO", "NNLO"):
            q[0] += x * a1
            q[1] += x * 2 * b0
        if order == "NNLO":
            q[0] += x ** 2 * (b0 ** 2 * math.pi ** 2 / 3 + a2)
            q[1] += x ** 2 * 2 * (b1 + 2 * b0 * a1)
            q[2] += x ** 2 * 4 * b0 ** 2
        self.qL = q
        self.l0 = math.log(co["mu"] * math.exp(EG))
        self._build()

    # alpha_V(r) as a function of r (for checks)
    def alpha_V(self, r):
        L = self.l0 + np.log(r)
        return self.alpha * (self.qL[0] + self.qL[1] * L + self.qL[2] * L ** 2)

    def colour_vec(self, name):
        c = self.Bc.T @ G.colour_tensor(self.gsys, name).reshape(-1)
        return c / np.linalg.norm(c)

    # -------------------------------------------------------------- jax kernels
    def _build(self):
        n, nP, npair = self.n, self.nP, self.np
        T = jnp.array(self.T)
        W = jnp.array(self.W)
        Lam = jnp.array(self.Lam)
        Vv = jnp.array(self.V)
        Q0, Qp = jnp.array(self.Q0), jnp.array(self.Qp)
        al, q, l0 = self.alpha, self.qL, self.l0
        qed = float(self.qed)

        def inv_logdet(C):
            """Unrolled Gauss-Jordan for SPD (..., n, n)."""
            M = [[C[..., i, j] for j in range(n)] for i in range(n)]
            Iv = [[jnp.ones_like(C[..., 0, 0]) if i == j else jnp.zeros_like(C[..., 0, 0]) for j in range(n)] for i in range(n)]
            ld = 0.0
            for k in range(n):
                piv = M[k][k]
                ld = ld + jnp.log(piv)
                ip = 1.0 / piv
                M[k] = [m * ip for m in M[k]]
                Iv[k] = [m * ip for m in Iv[k]]
                for i in range(n):
                    if i == k:
                        continue
                    f = M[i][k]
                    M[i] = [a - f * b for a, b in zip(M[i], M[k])]
                    Iv[i] = [a - f * b for a, b in zip(Iv[i], Iv[k])]
            Ci = jnp.stack([jnp.stack(r, -1) for r in Iv], -2)
            return Ci, ld

        self.inv_logdet = inv_logdet

        def vstat(s2):
            s = jnp.sqrt(s2)
            lam = l0 + jnp.log(s)
            return al * SQ2PI / s * (q[0] + q[1] * (lam + E1) + q[2] * (lam ** 2 + 2 * lam * E1 + E2))

        # VEFF_TABLE=file.npz (r in 1/m, alpha_eff): static potential c alpha_eff(r)/r from a table (MRS scheme),
        # Gaussian average by Gauss-Laguerre in t = u^2/2: <alpha_eff(r)/r> = sqrt(2/pi)/s int e^-t alpha_eff(s sqrt(2t)) dt
        if os.environ.get("VEFF_TABLE"):
            _d = np.load(os.environ["VEFF_TABLE"])
            _lr, _ae = jnp.array(np.log(_d["r"])), jnp.array(_d["alpha_eff"])
            # int_0^inf e^-t g dt with t = e^y (log singularity at t -> 0): Gauss-Legendre in y on [-24, 4.6]
            _y, _wy = np.polynomial.legendre.leggauss(int(os.environ.get("VEFF_NQ", "96")))
            _y = -24 + (_y + 1) * 14.3
            _t, _w = np.exp(_y), _wy * 14.3 * np.exp(_y) * np.exp(-np.exp(_y))
            _t, _w = jnp.array(_t), jnp.array(_w)

            def vstat(s2):
                s = jnp.sqrt(s2)
                rr = s[..., None] * jnp.sqrt(2 * _t)
                ae = jnp.interp(jnp.log(rr), _lr, _ae)
                return SQ2PI / s * jnp.sum(_w * ae, -1)

            # default: fit alpha_eff = c0 + sum_k c_k exp(-r^2/b_k^2), whose Gaussian averages are exact
            # (b^2/(b^2 + 2 s^2) per term), so H is a genuine operator and the variational bound holds.
            # Quadrature noise (~1e-6) breaks the bound once the overlap is ill conditioned.
            if os.environ.get("VEFF_QUAD", "0") != "1":
                _r = np.asarray(_d["r"])
                _sel = (_r >= 1e-4) & (_r <= 2e3)
                _r, _a = _r[_sel], np.asarray(_d["alpha_eff"])[_sel]
                _b = np.exp(np.linspace(np.log(3e-5), np.log(1e4), 70))
                _A = np.hstack([np.ones((len(_r), 1)), np.exp(-(_r[:, None] / _b) ** 2)])
                _c = np.linalg.solve(_A.T @ _A + 1e-10 * np.eye(_A.shape[1]), _A.T @ _a)
                _c0, _ck, _b2 = float(_c[0]), jnp.array(_c[1:]), jnp.array(_b ** 2)

                def vstat(s2):
                    s = jnp.sqrt(s2)
                    return SQ2PI / s * (_c0 + jnp.sum(_ck * _b2 / (_b2 + 2 * s2[..., None]), -1))

        self.vstat = vstat

        def perm_B(B):
            return jnp.einsum("Pki,kl,Plj->Pij", T, B, T)

        self.perm_B = jax.jit(perm_B)

        def geo(A, ldA, Bp, ldB):
            """A (K,n,n), Bp (P,n,n) -> C^-1, ov (K,P), s2 (K,P,npair)."""
            C = A[:, None] + Bp[None]
            Ci, ldC = inv_logdet(C)
            ov = jnp.exp(1.5 * (n * math.log(2) + 0.5 * (ldA[:, None] + ldB) - ldC))
            s2 = jnp.einsum("pi,kPij,pj->kPp", W, Ci, W)
            return C, Ci, ov, s2

        def h0_block(A, ldA, U, Bp, ldB, u):
            C, Ci, ov, s2 = geo(A, ldA, Bp, ldB)
            kin = 1.5 * jnp.einsum("kij,jl,Plm,kPmi->kP", A, Lam, Bp, Ci)
            v = vstat(s2)                                       # (K,P,p)
            q0 = jnp.einsum("kd,Pde,e->kP", U, Q0, u)
            qp = jnp.einsum("kd,Ppde,e->kPp", U, Qp, u)
            S = jnp.sum(ov * q0, 1)
            H = jnp.sum(ov * (kin * q0 + jnp.sum(v * qp, -1)), 1)
            if qed:
                H = H + jnp.sum(ov * q0 * qed * jnp.sum(SQ2PI / jnp.sqrt(s2), -1), 1)
            return S, H

        self.h0_block = jax.jit(h0_block)

        def fo_block(A, ldA, U, Bp, ldB, u, Qss, Qann):
            """All operators needed at first order; returns dict of (K,) arrays."""
            C, Ci, ov, s2 = geo(A, ldA, Bp, ldB)
            kin = 1.5 * jnp.einsum("kij,jl,Plm,kPmi->kP", A, Lam, Bp, Ci)
            s = jnp.sqrt(s2)
            q0 = jnp.einsum("kd,Pde,e->kP", U, Q0, u)
            qp = jnp.einsum("kd,Ppde,e->kPp", U, Qp, u)
            qss = jnp.einsum("kd,Ppde,e->kPp", U, Qss, u)
            qan = jnp.einsum("kd,Ppde,e->kPp", U, Qann, u)
            dl = (2 * math.pi * s2) ** -1.5
            out = {}
            out["S"] = jnp.sum(ov * q0, 1)
            out["kin"] = jnp.sum(ov * kin * q0, 1)
            out["stat"] = jnp.sum(ov * jnp.sum(vstat(s2) * qp, -1), 1)
            out["coul"] = jnp.sum(ov * jnp.sum(al * SQ2PI / s * qp, -1), 1)   # LO static
            out["onem"] = jnp.sum(ov * jnp.sum(CA * al ** 2 / (2 * s2) * qp, -1), 1)
            out["darwin"] = jnp.sum(ov * jnp.sum(-math.pi * al * dl * qp, -1), 1)
            out["ss"] = jnp.sum(ov * jnp.sum(-(2 * math.pi * al / 3) * dl * qss, -1), 1)
            out["ann"] = jnp.sum(ov * jnp.sum((math.pi * al / 4) * dl * qan, -1), 1)
            # p^4: sum_i <p_i^2 g_A | p_i^2 g_B>
            X = jnp.einsum("kij,jN->kiN", A, Vv)                # A v_i
            Y = jnp.einsum("Pij,jN->PiN", Bp, Vv)               # B' v_i
            bA = jnp.einsum("iN,kiN->kN", Vv, X)
            bB = jnp.einsum("iN,PiN->PN", Vv, Y)
            CiX = jnp.einsum("kPij,kjN->kPiN", Ci, X)
            CiY = jnp.einsum("kPij,PjN->kPiN", Ci, Y)
            sXX = jnp.einsum("kiN,kPiN->kPN", X, CiX)
            sYY = jnp.einsum("PiN,kPiN->kPN", Y, CiY)
            sXY = jnp.einsum("kiN,kPiM->kPNM", X, CiY)          # (A v_N)^T C^-1 (B' v_M)
            dXY = jnp.diagonal(sXY, axis1=2, axis2=3)
            p4 = (9 * bA[:, None] * bB[None] - 9 * bA[:, None] * sYY - 9 * bB[None] * sXX
                  + 9 * sXX * sYY + 6 * dXY ** 2)
            out["p4"] = jnp.sum(ov * (-jnp.sum(p4, -1) / 8) * q0, 1)
            # orbit-orbit: -(c al/2) 1/2 (<p_i K p_j> + <p_j K p_i>), K = (1 + rr)/r
            sXr = jnp.einsum("kPiN,pi->kPNp", CiX, W)
            sYr = jnp.einsum("kPiN,pi->kPNp", CiY, W)
            Ii = np.array([i for i, j in self.pairs])
            Jj = np.array([j for i, j in self.pairs])
            pidx = np.arange(npair)
            Er = 2 * s * SQ2PI
            Eir = SQ2PI / s

            def aKb(i, j):
                sar = sXr[:, :, i, pidx]
                sbr = sYr[:, :, j, pidx]
                sab = sXY[:, :, i, j]
                return sar * sbr / s2 ** 2 * 2 * Er + 4 * (sab - sar * sbr / s2) * Eir

            oo = 0.5 * (aKb(Ii, Jj) + aKb(Jj, Ii))
            out["dsum"] = jnp.sum(ov * jnp.sum(dl, -1) * q0, 1)                 # <sum_p delta(r_p)>
            out["invr"] = jnp.sum(ov * jnp.sum(SQ2PI / s, -1) * q0, 1)          # <sum_p 1/r_p>
            out["oo"] = jnp.sum(ov * jnp.sum(-(al / 2) * oo * qp, -1), 1)
            return out

        self.fo_block = jax.jit(fo_block)

        def rad_block(A, ldA, U, Bp, ldB, u, rgrid, Qx):
            """<sum_pairs r^2>, pair-averaged density of r_ij on rgrid, internal operator Qx (P,D,D)."""
            C, Ci, ov, s2 = geo(A, ldA, Bp, ldB)
            q0 = jnp.einsum("kd,Pde,e->kP", U, Q0, u)
            qx = jnp.einsum("kd,Pde,e->kP", U, Qx, u)
            r2 = jnp.sum(ov * q0 * jnp.sum(3 * s2, -1), 1)
            dens = (2 * math.pi * s2[..., None]) ** -1.5 * jnp.exp(-rgrid ** 2 / (2 * s2[..., None]))
            pr = jnp.sum((ov * q0)[..., None] * jnp.mean(dens, 2), 1)   # pair-averaged density
            return r2, pr, jnp.sum(ov * qx, 1)

        self.rad_block = jax.jit(rad_block)

    # -------------------------------------------------------------- basis utilities
    def A_from_pairs(self, alpha_p):
        return np.einsum("p,pi,pj->ij", alpha_p, self.W, self.W)


CH = 64  # bra chunk


def _chunks(K):
    for a in range(0, K, CH):
        yield a, min(a + CH, K)


def _pad(As, ldA, Us, a, b, n, D):
    k = b - a
    A = np.tile(np.eye(n), (CH, 1, 1))
    ld = np.zeros(CH)
    U = np.zeros((CH, D))
    A[:k], ld[:k], U[:k] = As[a:b], ldA[a:b], Us[a:b]
    return jnp.array(A), jnp.array(ld), jnp.array(U), k


def row(sy, As, ldA, Us, B, u):
    """S_kl, H_kl for all basis k (rows) against new element (B,u) as ket."""
    Bp = sy.perm_B(jnp.array(B))
    ldB = float(np.linalg.slogdet(B)[1])
    K = len(As)
    S, H = np.zeros(K), np.zeros(K)
    for a, b in _chunks(K):
        A, ld, U, k = _pad(As, ldA, Us, a, b, sy.n, sy.D)
        s, h = sy.h0_block(A, ld, U, Bp, ldB, jnp.array(u))
        S[a:b], H[a:b] = np.asarray(s)[:k], np.asarray(h)[:k]
    s0, h0 = sy.h0_block(jnp.array(B)[None], jnp.array([ldB]), jnp.array(u)[None], Bp, ldB, jnp.array(u))
    return S, H, float(s0[0]), float(h0[0])


def full_matrices(sy, As, Us, which="h0", c=None):
    """Full matrices (h0) or expectation values in state c (first order)."""
    K = len(As)
    ldA = np.array([np.linalg.slogdet(A)[1] for A in As])
    if which == "h0":
        S, H = np.zeros((K, K)), np.zeros((K, K))
        for l in range(K):
            Bp = sy.perm_B(jnp.array(As[l]))
            for a, b in _chunks(l + 1):                  # k <= l, then symmetrise
                A, ld, U, k = _pad(As, ldA, Us, a, b, sy.n, sy.D)
                s, h = sy.h0_block(A, ld, U, Bp, ldA[l], jnp.array(Us[l]))
                S[a:b, l], H[a:b, l] = np.asarray(s)[:k], np.asarray(h)[:k]
        iu = np.triu_indices(K, 1)
        S[iu[1], iu[0]] = S[iu]
        H[iu[1], iu[0]] = H[iu]
        return S, H
    acc = None
    Qss, Qann = jnp.array(sy.Qss), jnp.array(sy.Qann)
    for l in range(K):
        Bp = sy.perm_B(jnp.array(As[l]))
        for a, b in _chunks(l + 1):                       # k <= l only (Hermitian operators)
            A, ld, U, k = _pad(As, ldA, Us, a, b, sy.n, sy.D)
            o = sy.fo_block(A, ld, U, Bp, ldA[l], jnp.array(Us[l]), Qss, Qann)
            wk = 2.0 * c[a:b] * c[l]
            if b == l + 1:
                wk[-1] *= 0.5
            o = {key: float(np.dot(wk, np.asarray(v)[:k])) for key, v in o.items()}
            acc = o if acc is None else {key: acc[key] + o[key] for key in acc}
    return acc


def radial(sy, As, Us, c, rgrid, Qx):
    K = len(As)
    ldA = np.array([np.linalg.slogdet(A)[1] for A in As])
    r2, pr, x = 0.0, 0.0, 0.0
    Qx = jnp.array(Qx)
    for l in range(K):
        Bp = sy.perm_B(jnp.array(As[l]))
        for a, b in _chunks(K):
            A, ld, U, k = _pad(As, ldA, Us, a, b, sy.n, sy.D)
            y1, y2, y3 = sy.rad_block(A, ld, U, Bp, ldA[l], jnp.array(Us[l]), jnp.array(rgrid), Qx)
            r2 += float(np.dot(c[a:b], np.asarray(y1)[:k]) * c[l])
            x += float(np.dot(c[a:b], np.asarray(y3)[:k]) * c[l])
            pr = pr + c[l] * (c[a:b] @ np.asarray(y2)[:k])
    return r2, pr, x


# ------------------------------------------------------------------ eigen machinery
def canon(S, H, tol=1e-11):
    d = np.sqrt(np.abs(np.diag(S)))
    Sn = S / np.outer(d, d)
    Hn = H / np.outer(d, d)
    w, U = np.linalg.eigh(Sn)
    keep = w > tol * w.max()
    X = U[:, keep] / np.sqrt(w[keep])
    E, Y = np.linalg.eigh(X.T @ Hn @ X)
    V = (X @ Y) / d[:, None]
    return E, V


def secular(E, g, dd):
    """lowest root of dd - lam - sum g^2/(E - lam), lam <= E0."""
    g2 = g * g
    f = lambda lam: dd - lam - np.sum(g2 / (E - lam))
    hi = E[0] - 1e-14 * max(1.0, abs(E[0]))
    if f(hi) >= 0:
        return min(E[0], dd) if dd < E[0] and g2.sum() == 0 else E[0]
    lo = min(E[0], dd) - math.sqrt(g2.sum()) - 1e-3
    while f(lo) < 0:
        lo -= 10 * (abs(lo) + 1e-3)
    return brentq(f, lo, hi, xtol=1e-15, rtol=1e-15)


class SVM:
    def __init__(self, sy, gen, rng, ncand=10, tol=1e-7):
        self.sy, self.gen, self.rng, self.ncand, self.tol = sy, gen, rng, ncand, tol
        self.As, self.Us, self.ld = [], [], []
        self.S = np.zeros((0, 0))
        self.H = np.zeros((0, 0))
        self.E = self.V = None
        self.hist = []
        self.stalled = False

    @property
    def K(self):
        return len(self.As)

    def trial(self, B, u):
        n, D = self.sy.n, self.sy.D
        As = np.array(self.As) if self.K else np.zeros((0, n, n))
        Us = np.array(self.Us) if self.K else np.zeros((0, D))
        S, H, s0, h0 = row(self.sy, As, np.array(self.ld), Us, B, u)
        if s0 < 1e-8:      # Pauli-forbidden / vanishing after antisymmetrisation
            return None
        if self.K == 0:
            return h0 / s0, (S, H, s0, h0, None)
        sig = self.V.T @ S
        eta = self.V.T @ H
        nu = s0 - sig @ sig
        if nu < self.tol * s0:
            return None
        g = (eta - self.E * sig) / math.sqrt(nu)
        dd = (h0 - 2 * sig @ eta + np.sum(self.E * sig ** 2)) / nu
        return secular(self.E, g, dd), (S, H, s0, h0, (sig, nu, g, dd))

    def add(self, B, u, data):
        S, H, s0, h0, aux = data
        K = self.K
        self.As.append(B)
        self.Us.append(u)
        self.ld.append(np.linalg.slogdet(B)[1])
        Sn = np.zeros((K + 1, K + 1))
        Hn = np.zeros((K + 1, K + 1))
        Sn[:K, :K], Hn[:K, :K] = self.S, self.H
        Sn[:K, K] = Sn[K, :K] = S
        Hn[:K, K] = Hn[K, :K] = H
        Sn[K, K], Hn[K, K] = s0, h0
        self.S, self.H = Sn, Hn
        if aux is None or (K + 1) % 50 == 0:
            self.E, self.V = canon(Sn, Hn)
            return
        sig, nu, g, dd = aux
        m = len(self.E)
        Hb = np.zeros((m + 1, m + 1))
        Hb[np.arange(m), np.arange(m)] = self.E
        Hb[:m, m] = Hb[m, :m] = g
        Hb[m, m] = dd
        Eb, Y = eigh(Hb)
        Vx = np.zeros((K + 1, m + 1))
        Vx[:K, :m] = self.V
        Vx[:K, m] = -self.V @ sig / math.sqrt(nu)
        Vx[K, m] = 1 / math.sqrt(nu)
        self.E, self.V = Eb, Vx @ Y

    def grow(self, nadd, log=None):
        for _ in range(nadd):
            best = None
            for _ in range(self.ncand):
                B, u = self.gen(self)
                r = self.trial(B, u)
                if r is not None and (best is None or r[0] < best[0]):
                    best = (r[0], B, u, r[1])
            if best is None:
                self.nfail = getattr(self, "nfail", 0) + 1
                if self.nfail > 50:
                    self.stalled = True
                    return
                continue
            self.add(best[1], best[2], best[3])
            if best[0] < self.E[0] - 1e-6 * abs(self.E[0]) or abs(self.E[0]) > 1e3:
                raise RuntimeError(f"bordered update inconsistent: {best[0]} vs {self.E[0]}")
            self.hist.append((self.K, self.E[0]))
            if log:
                log(self)

    def remove(self, i):
        keep = [j for j in range(self.K) if j != i]
        self.As = [self.As[j] for j in keep]
        self.Us = [self.Us[j] for j in keep]
        self.ld = [self.ld[j] for j in keep]
        self.S, self.H = self.S[np.ix_(keep, keep)], self.H[np.ix_(keep, keep)]
        self.E, self.V = canon(self.S, self.H)

    def refine(self, idx, ncand=None, log=None):
        """Try to replace element i by a better random candidate (Varga-Suzuki refinement)."""
        ncand = ncand or self.ncand
        nimp = 0
        for i in idx:
            if i >= self.K:
                continue
            E_old = self.E[0]
            Bi, ui = self.As[i], self.Us[i]
            self.remove(i)
            best = None
            for _ in range(ncand):
                B, u = self.gen(self)
                r = self.trial(B, u)
                if r is not None and (best is None or r[0] < best[0]):
                    best = (r[0], B, u, r[1])
            if best is not None and best[0] < E_old - 1e-14:
                self.add(best[1], best[2], best[3])
                nimp += 1
            else:
                n, D = self.sy.n, self.sy.D
                Sr, Hr, s0, h0 = row(self.sy, np.array(self.As).reshape(-1, n, n), np.array(self.ld),
                                     np.array(self.Us).reshape(-1, D), Bi, ui)
                self.add(Bi, ui, (Sr, Hr, s0, h0, None))
            self.hist.append((self.K, self.E[0]))
        self.E, self.V = canon(self.S, self.H)
        if log:
            log(self)
        return nimp

    def ground(self):
        E, V = canon(self.S, self.H)
        return E[0], V[:, 0]

    def save(self, f):
        np.savez(f, As=np.array(self.As), Us=np.array(self.Us), S=self.S, H=self.H, hist=np.array(self.hist))

    def load(self, f):
        d = np.load(f)
        self.As, self.Us = list(d["As"]), list(d["Us"])
        self.ld = [np.linalg.slogdet(A)[1] for A in self.As]
        self.S, self.H = d["S"], d["H"]
        self.hist = [tuple(x) for x in d["hist"]]
        self.E, self.V = canon(self.S, self.H)


def first_order(sy, svm):
    E0, c = svm.ground()
    c = c / math.sqrt(c @ svm.S @ c)
    o = full_matrices(sy, np.array(svm.As), np.array(svm.Us), which="fo", c=c)
    return E0, o
