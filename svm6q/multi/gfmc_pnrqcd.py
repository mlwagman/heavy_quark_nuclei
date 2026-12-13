"""GFMC for heavy quarks/antiquarks in pNRQCD through m alpha^4 (all 1/m, 1/m^2 terms).

Walker: positions R (N,3) and a complex internal vector S of shape (dc, 2,...,2):
dc colour singlets times the full spin space of N spin-1/2 particles.

Propagated exactly by the GFMC (local in R):
  static  c a_V(r)/r (LO/NLO/NNLO fixed order) + NNLO channel pieces delta a_2^R / r
  1/m     C_A c a^2 / (2 m (r^2+eps^2))                     (Wilson-loop scheme)
  Darwin  -pi c a delta_eps(r) / m^2
  spin    -(2 pi c a/3m^2) s_i.s_j delta_eps(r)
  tensor  -(c a/(4 m^2)) S_ij(rhat) / (r^2+eps^2)^{3/2}
  annih.  (pi a/(4 m^2)) (3 + s_i.s_j) P_8 delta_eps(r)    (q qbar pairs only)
Measured at first order (mixed and extrapolated estimators), not propagated:
  kinetic -sum p^4/(8 m^3); orbit-orbit -(c a/2m^2) p_i.K.p_j, K=(1+rhat rhat)/r;
  spin-orbit with individual momenta.
c = T_i.T_j (antiquark generators -T^*), s = Pauli matrices, units m = 1.
The trial is antisymmetrised over permutations of identical particles
(quarks among quarks, antiquarks among antiquarks) in space x colour x spin.
"""
import argparse
import itertools
import json
import math
import os
import time
from functools import partial

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

CA, CF = 3.0, 4.0 / 3.0
LETTERS = "abcdefghij"
PAULI = onp.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


# ---------------------------------------------------------------- colour and spin algebra
def gellmann():
    l = onp.zeros((8, 3, 3), dtype=complex)
    l[0][0, 1] = l[0][1, 0] = 1
    l[1][0, 1], l[1][1, 0] = -1j, 1j
    l[2][0, 0], l[2][1, 1] = 1, -1
    l[3][0, 2] = l[3][2, 0] = 1
    l[4][0, 2], l[4][2, 0] = -1j, 1j
    l[5][1, 2] = l[5][2, 1] = 1
    l[6][1, 2], l[6][2, 1] = -1j, 1j
    l[7] = onp.diag([1, 1, -2]) / math.sqrt(3)
    return l / 2


def two_site_matrix(op_a, op_b, i, j, N, d):
    eye = onp.eye(d ** N).reshape((d,) * N + (d ** N,))
    out = 0
    for A, B in zip(op_a, op_b):
        t = onp.moveaxis(onp.tensordot(A, eye, axes=([1], [i])), 0, i)
        t = onp.moveaxis(onp.tensordot(B, t, axes=([1], [j])), 0, j)
        out = out + t.reshape(d ** N, d ** N)
    return out


def perm_matrix(perm, N, d):
    """(P chi)[x] = chi[x[perm]]."""
    idx = onp.arange(d ** N).reshape((d,) * N)
    src = onp.transpose(idx, axes=onp.argsort(perm))
    P = onp.zeros((d ** N, d ** N))
    P[onp.arange(d ** N), src.reshape(-1)] = 1
    return P


def perm_sign(p):
    s, p = 1, list(p)
    for i in range(len(p)):
        while p[i] != i:
            j = p[i]
            p[i], p[j] = p[j], p[i]
            s = -s
    return s


def colour_space(anti):
    N = len(anti)
    T = gellmann()
    Tq = [(-T.conj() if a else T) for a in anti]
    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    TT = {p: two_site_matrix(Tq[p[0]], Tq[p[1]], p[0], p[1], N, 3).real for p in pairs}
    C2 = N * CF * onp.eye(3 ** N) + 2 * sum(TT.values())
    w, v = onp.linalg.eigh(C2)
    Bc = v[:, onp.abs(w) < 1e-8]
    Cp = onp.array([Bc.T @ TT[p] @ Bc for p in pairs])
    return Bc, pairs, Cp


def eps3():
    e = onp.zeros((3, 3, 3))
    for p in itertools.permutations(range(3)):
        e[p] = perm_sign(p)
    return e


def colour_tensor(system, name):
    """Colour wavefunction as a full 3^N tensor (paper conventions)."""
    e, d = eps3(), onp.eye(3)
    if system == "6b":
        if name == "1x1":
            return onp.einsum("ijk,lmn->ijklmn", e, e)
        if name == "AAA":
            return onp.einsum("ijm,kln->ijklmn", e, e) - onp.einsum("ijn,klm->ijklmn", e, e)
        if name == "AAS":
            return onp.einsum("ijm,kln->ijklmn", e, e) + onp.einsum("ijn,klm->ijklmn", e, e)
        if name == "SSS":
            return (onp.einsum("ikm,jln->ijklmn", e, e) + onp.einsum("ikn,jlm->ijklmn", e, e)
                    + onp.einsum("jkm,iln->ijklmn", e, e) + onp.einsum("jkn,ilm->ijklmn", e, e))
    if system == "tetra":  # order q0 qbar1 q2 qbar3
        if name == "1x1":
            return onp.einsum("ab,cd->abcd", d, d)
        if name == "3bar3":
            return onp.einsum("ace,bde->abcd", e, e)
        if name == "66bar":
            return onp.einsum("ab,cd->abcd", d, d) + onp.einsum("ad,cb->abcd", d, d)
    if system == "penta":  # q0 q1 q2 (baryon) q3 qbar4 (meson)
        if name == "1x1":
            return onp.einsum("ijk,lm->ijklm", e, d)
    if system == "bbb":
        return e
    if system == "meson":
        return d
    raise ValueError(name)


def spin_vector(N, kind):
    """Trial spin vector on (C^2)^N with the right total S (projected numerically)."""
    SS = sum(two_site_matrix(PAULI, PAULI, i, j, N, 2) for i in range(N) for j in range(i + 1, N))
    S2 = 0.75 * N * onp.eye(2 ** N) + 0.5 * SS.real
    up, dn = onp.array([1, 0.0]), onp.array([0, 1.0])
    sing = (onp.kron(up, dn) - onp.kron(dn, up)) / math.sqrt(2)
    if kind == "bbb":
        v, S = onp.kron(onp.kron(up, up), up), 1.5
    elif kind == "6b":
        v, S = onp.kron(onp.kron(onp.kron(up, up), up), onp.kron(onp.kron(dn, dn), dn)), 0.0
    elif kind == "tetra":
        v, S = onp.kron(sing, sing), 0.0
    elif kind == "eta":
        v, S = sing, 0.0
    elif kind == "upsilon":
        v, S = onp.kron(up, up), 1.0
    w, U = onp.linalg.eigh(S2)
    P = U[:, onp.abs(w - S * (S + 1)) < 1e-8]
    v = P @ (P.T.conj() @ v)
    return v / onp.linalg.norm(v)


# ---------------------------------------------------------------- systems and trials
SYSTEMS = {
    #          N  anti          identical groups        clusters (trial)
    "bbb":   (3, [0, 0, 0], [[0, 1, 2]], [(0, 1, 2)]),
    "6b":    (6, [0] * 6, [[0, 1, 2, 3, 4, 5]], [(0, 1, 2), (3, 4, 5)]),
    "meson": (2, [0, 1], [], [(0, 1)]),
    "tetra": (4, [0, 1, 0, 1], [[0, 2], [1, 3]], [(0, 1), (2, 3)]),
    "penta": (5, [0, 0, 0, 0, 1], [[0, 1, 2, 3]], [(0, 1, 2), (3, 4)]),
}


def group_perms(N, groups):
    gens = [list(itertools.permutations(g)) for g in groups]
    for choice in itertools.product(*gens) if gens else [()]:
        p = list(range(N))
        s = 1
        for g, img in zip(groups, choice):
            for a, b in zip(g, img):
                p[a] = b
            s *= perm_sign([g.index(x) for x in img])
        yield onp.array(p), s


def build_trial(system, Bc, colour, spin_kind, weights):
    """Psi_T(R) = sum_k exp(-sum_{i<j} W^k_ij r_ij) u_k (u_k in dc x 2^N)."""
    N, anti, groups, _ = SYSTEMS[system]
    col = colour_tensor(system, colour).reshape(-1)
    c0 = Bc.T @ col
    assert onp.linalg.norm(c0) > 1e-8 and abs(onp.linalg.norm(c0) - onp.linalg.norm(col)) < 1e-8, "colour state not a singlet"
    chi0 = onp.kron(c0 / onp.linalg.norm(c0), spin_vector(N, spin_kind))
    terms = {}
    for p, s in group_perms(N, groups):
        Pc = Bc.T @ perm_matrix(p, N, 3) @ Bc
        Ps = perm_matrix(p, N, 2)
        Wp = weights[onp.ix_(p, p)]
        key = onp.round(Wp, 12).tobytes()
        u = s * (onp.kron(Pc, Ps) @ chi0)
        t = terms.setdefault(key, [Wp, 0])
        t[1] = t[1] + u
    Ws = onp.array([t[0] for t in terms.values()])
    us = onp.array([t[1] for t in terms.values()])
    keep = onp.linalg.norm(us, axis=1) > 1e-10
    assert keep.any(), "trial vanishes after antisymmetrisation"
    return Ws[keep], us[keep]


def trial_weights(system, a, b, clusters):
    N = SYSTEMS[system][0]
    W = onp.full((N, N), 1.0 / b)
    for cl in clusters:
        for i in cl:
            for j in cl:
                W[i, j] = 1.0 / a
    onp.fill_diagonal(W, 0)
    return W


# ---------------------------------------------------------------- Hamiltonian
def coupling(args):
    al, nf = args.alpha, args.nf
    Nc = 3
    b0 = 11 / 3 * Nc - 2 / 3 * nf
    b1 = 34 / 3 * Nc ** 2 - 20 / 3 * Nc * nf / 2 - 2 * CF * nf
    a1 = 31 / 9 * Nc - 10 / 9 * nf
    z3 = 1.2020569031595942
    a2 = ((4343 / 162 + 6 * math.pi ** 2 - math.pi ** 4 / 4 + 22 / 3 * z3) * Nc ** 2
          - (1798 / 81 + 56 / 3 * z3) * Nc * nf / 2 - (55 / 3 - 16 * z3) * CF * nf / 2 + (10 / 9 * nf) ** 2)
    mu = (args.mu if args.mu > 0 else 4 * al) * args.mufac
    h = 12 - math.pi ** 2
    da = {k: al * (al / (4 * math.pi)) ** 2 * (-v * math.pi ** 2 * h) for k, v in
          {"3bar": 1.5, "6": 7.5, "8": 9.0}.items()}
    return dict(b0=b0, b1=b1, a1=a1, a2=a2, mu=mu, da=da)


def make_model(args, system, Bc, pairs, Cp, Ws, us):
    N, anti, _, _ = SYSTEMS[system]
    dc = Bc.shape[1]
    ns = 2 ** N
    co = coupling(args)
    al, eps, order = args.alpha, args.eps, args.order
    I = jnp.array([p[0] for p in pairs])
    J = jnp.array([p[1] for p in pairs])
    qqbar = onp.array([anti[i] != anti[j] for i, j in pairs])
    Cp_j = jnp.array(Cp)
    Ws_j = jnp.array(Ws)
    us_j = jnp.array(us.reshape((len(us), dc) + (2,) * N), dtype=jnp.complex128)
    sw = dict(c1m=args.c1m, dar=args.cdar, ss=args.css, ten=args.cten, ann=args.cann)

    # channel decomposition of NNLO pieces and annihilation: f = A + B c per pair
    # H-diagram two-body piece: channel value c_R * delta a_2^R / r, written as (A + B c)/r.
    # Only together with the three- and four-body H terms (--hfam 1); alone it fakes a 1/R tail.
    if order == "NNLO" and args.hfam:
        v3b, v6 = -2 / 3 * co["da"]["3bar"], 1 / 3 * co["da"]["6"]
        v8 = 1 / 6 * co["da"]["8"]
        Bqq, Bqqb = v6 - v3b, v8 / 1.5
        dC = onp.where(qqbar, Bqqb, Bqq)
        dI = onp.where(qqbar, 4 / 3 * Bqqb, v3b + 2 / 3 * Bqq)
    else:
        dI = dC = onp.zeros(len(pairs))
    dI, dC = jnp.array(dI), jnp.array(dC)
    qq_j = jnp.array(qqbar.astype(float))

    def alpha_V(r):
        L = jnp.log(co["mu"] * jnp.exp(jnp.euler_gamma) * r)
        x = al / (4 * jnp.pi)
        f = 1.0
        if order in ("NLO", "NNLO"):
            f = f + x * (co["a1"] + 2 * co["b0"] * L)
        if order == "NNLO":
            f = f + x ** 2 * (co["b0"] ** 2 * (4 * L ** 2 + jnp.pi ** 2 / 3)
                              + 2 * (co["b1"] + 2 * co["b0"] * co["a1"]) * L + co["a2"])
        return al * f

    def delta(r):
        return jnp.exp(-(r / eps) ** 2) / (jnp.pi ** 1.5 * eps ** 3)

    def geom(R):
        d = R[I] - R[J]
        r = jnp.sqrt(jnp.sum(d * d, -1))
        return d, r, d / r[:, None]

    def colour_V(R, lam):
        """Spin-independent part: (dc x dc) matrix."""
        _, r, _ = geom(R)
        vc = alpha_V(r) / r + dC / r + lam * (sw["c1m"] * CA * al ** 2 / (2 * (r ** 2 + eps ** 2))
                                             - sw["dar"] * jnp.pi * al * delta(r))
        vI = dI / r
        return jnp.einsum("p,pab->ab", vc, Cp_j) + jnp.sum(vI) * jnp.eye(dc)

    sig = jnp.array(PAULI)
    sdots = jnp.einsum("axX,ayY->xyXY", sig, sig)  # sigma_i . sigma_j as (2,2,2,2)
    id4 = jnp.einsum("xX,yY->xyXY", jnp.eye(2), jnp.eye(2)).astype(jnp.complex128)

    def spin_ops(R, lam):
        """Per pair: (A_p, B_p) spin ops (P,2,2,2,2); V_s = sum_p C_p x A_p + 1 x B_p."""
        _, r, n = geom(R)
        sn = jnp.einsum("pa,axX->pxX", n, sig)
        S12 = 3 * jnp.einsum("pxX,pyY->pxyXY", sn, sn) - sdots[None]
        dl = delta(r)
        A = lam * (sw["ss"] * (-2 * jnp.pi * al / 3) * dl[:, None, None, None, None] * sdots[None]
                   + sw["ten"] * (-al / 4) / ((r ** 2 + eps ** 2) ** 1.5)[:, None, None, None, None] * S12)
        X = 3 * id4 + sdots
        ann = lam * sw["ann"] * (jnp.pi * al / 4) * dl * qq_j  # times P_8 = (2/3)(c + 4/3)
        A = A + (2 / 3) * ann[:, None, None, None, None] * X[None]
        B = (2 / 3) * (4 / 3) * ann[:, None, None, None, None] * X[None]
        return A, B

    # einsum strings for operators on spin sites (static, built once)
    spin_ax = LETTERS[:N]

    def pair_str(i, j):
        src = "C" + spin_ax
        out = list(src)
        out[1 + i], out[1 + j] = "X", "Y"
        return f"{spin_ax[i]}{spin_ax[j]}XY," + "".join(out) + "->" + src

    pair_strs = [pair_str(i, j) for i, j in pairs]

    def site_str(i):
        src = "C" + spin_ax
        out = list(src)
        out[1 + i] = "X"
        return f"{spin_ax[i]}X," + "".join(out) + "->" + src

    site_strs = [site_str(i) for i in range(N)]
    col_str = "CD,D" + spin_ax + "->C" + spin_ax

    def apply_colour(M, S):
        return jnp.einsum(col_str, M, S)

    def apply_spin_V(R, S, lam):
        A, B = spin_ops(R, lam)
        out = jnp.zeros_like(S)
        for p, s in enumerate(pair_strs):
            out = out + apply_colour(Cp_j[p], jnp.einsum(s, A[p], S)) + jnp.einsum(s, B[p], S)
        return out

    def apply_V(R, S, lam):
        return apply_colour(colour_V(R, lam), S) + apply_spin_V(R, S, lam)

    def propagate(R, S, dtau):
        w, v = jnp.linalg.eigh(colour_V(R, args.lam))
        Uc = (v * jnp.exp(-0.25 * dtau * w)) @ v.T
        S = apply_colour(Uc, S)
        x = S
        acc = S
        for k in range(1, 4):  # exp(-dtau/2 V_s) to third order
            x = apply_spin_V(R, x, args.lam) * (-0.5 * dtau / k)
            acc = acc + x
        return apply_colour(Uc, acc)

    # ---- trial wavefunction pieces
    eyeN = jnp.eye(N)

    def logf_terms(R):
        D = R[:, None, :] - R[None, :, :]
        r = jnp.sqrt(jnp.sum(D * D, -1) + eyeN)
        return -0.5 * jnp.einsum("kij,ij->k", Ws_j, r * (1 - eyeN)), D, r

    def f_terms(R):
        lf, D, r = logf_terms(R)
        rhat = D / r[..., None]
        g = -jnp.einsum("kij,ijx->kix", Ws_j, rhat)
        lap = -jnp.einsum("kij,ij->k", Ws_j, 2 * (1 - eyeN) / r)
        f = jnp.exp(lf)
        return f, f * (jnp.sum(g ** 2, axis=(1, 2)) + lap), f[:, None, None] * g

    def psiT(R):
        f, _, _ = f_terms(R)
        return jnp.tensordot(f, us_j, axes=1)

    def inner(a, b):
        return jnp.sum(jnp.conj(a) * b)

    def local(R, S):
        f, lf, _ = f_terms(R)
        pt = jnp.tensordot(f, us_j, axes=1)
        den = inner(pt, S)
        kin = -0.5 * inner(jnp.tensordot(lf, us_j, axes=1), S)
        lamv = args.lam
        VS = apply_V(R, S, lamv)
        pot = inner(pt, VS)
        # parts (always lam = 1 so the size of each term is recorded)
        _, r, _ = geom(R)
        parts = []
        for name, vc in [("static", alpha_V(r) / r + dC / r),
                         ("onem", CA * al ** 2 / (2 * (r ** 2 + eps ** 2))),
                         ("darwin", -jnp.pi * al * delta(r))]:
            M = jnp.einsum("p,pab->ab", vc, Cp_j) + (jnp.sum(dI / r) * jnp.eye(dc) if name == "static" else 0)
            parts.append(inner(pt, apply_colour(M, S)))
        parts.append(inner(pt, apply_spin_V(R, S, 1.0)))
        return den, kin, pot, jnp.array(parts)

    # ---- first-order non-local operators acting on the trial: (O Psi_T)(R)
    def f_single(R, k):
        lf, _, _ = logf_terms(R)
        return jnp.exp(lf[k])

    def nonlocal_psi(R):
        """Return (p4 Psi_T, orbit-orbit Psi_T, spin-orbit Psi_T), each (dc,2..2)."""
        K = Ws_j.shape[0]
        _, r, n = geom(R)

        def per_term(k):
            fk = lambda X: f_single(X.reshape(N, 3), k)
            x = R.reshape(-1)
            H = jax.hessian(fk)(x).reshape(N, 3, N, 3)
            gk = jax.grad(fk)(x).reshape(N, 3)
            # p^4: sum_i lap_i lap_i f, derivatives only in particle i's coordinates
            def lap_i(Xi, i):
                g = lambda Y: fk(R.at[i].set(Y).reshape(-1))
                return jnp.trace(jax.hessian(g)(Xi))
            p4 = 0.0
            for i in range(N):
                p4 = p4 + jnp.trace(jax.hessian(lambda Y: lap_i(Y, i))(R[i]))
            # cusp: lap(1/r) = -4 pi delta gives sum_{i<j} 16 pi W_ij delta(r_ij) f
            p4 = p4 + 16 * jnp.pi * jnp.sum(Ws_j[k][I, J] * delta(r)) * fk(x)
            # orbit-orbit: (c a/2) K_ab d_i^a d_j^b f per pair (c applied later)
            Kab = (jnp.eye(3)[None] + n[:, :, None] * n[:, None, :]) / jnp.sqrt(r ** 2 + eps ** 2)[:, None, None]
            Hij = H[I, :, J, :]
            oo = (al / 2) * jnp.einsum("pab,pab->p", Kab, Hij)
            # spin-orbit vectors: (r x grad_k f) for k = i, j
            d = R[I] - R[J]
            rxi = jnp.cross(d, gk[I])
            rxj = jnp.cross(d, gk[J])
            return p4, oo, rxi, rxj

        p4, oo, rxi, rxj = jax.vmap(per_term)(jnp.arange(K))
        out_p4 = jnp.tensordot(-p4 / 8, us_j, axes=1)
        out_oo = jnp.zeros_like(us_j[0])
        for p in range(len(pairs)):
            out_oo = out_oo + apply_colour(Cp_j[p], jnp.tensordot(oo[:, p], us_j, axes=1))
        # spin-orbit: -(c a/(4 r^3))[s_i.(r x p_i) - s_j.(r x p_j)] + (c a/(2 r^3))[s_i.(r x p_j) - s_j.(r x p_i)]
        # with p = -i grad.
        inv3 = 1 / (r ** 2 + eps ** 2) ** 1.5
        out_so = jnp.zeros_like(us_j[0])
        for p, (i, j) in enumerate(pairs):
            vi = (-0.25 * rxi[:, p] + 0.5 * rxj[:, p]) * (-1j) * al * inv3[p]   # multiplies sigma_i
            vj = (0.25 * rxj[:, p] - 0.5 * rxi[:, p]) * (-1j) * al * inv3[p]    # multiplies sigma_j
            acc = jnp.zeros_like(us_j[0])
            for k in range(K):
                Oi = jnp.einsum("a,axX->xX", vi[k], sig)
                Oj = jnp.einsum("a,axX->xX", vj[k], sig)
                acc = acc + jnp.einsum(site_strs[i], Oi, us_j[k]) + jnp.einsum(site_strs[j], Oj, us_j[k])
            out_so = out_so + apply_colour(Cp_j[p], acc)
        return out_p4, out_oo, out_so

    def nonlocal_local(R, S):
        a, b, c = nonlocal_psi(R)
        return jnp.array([inner(a, S), inner(b, S), inner(c, S)])

    return dict(propagate=propagate, psiT=psiT, local=local, nonlocal_local=nonlocal_local, dc=dc)


# ---------------------------------------------------------------- Monte Carlo
def metropolis(key, psiT, N, nw, scale, n_therm):
    def logp(R):
        p = psiT(R)
        return jnp.log(jnp.sum(jnp.abs(p) ** 2) + 1e-300)

    logp_b = jax.vmap(logp)
    R = jax.random.normal(key, (nw, N, 3)) * scale
    lp = logp_b(R)

    def body(carry, k):
        R, lp, acc = carry
        k1, k2 = jax.random.split(k)
        Rn = R + jax.random.normal(k1, R.shape) * scale * 0.6 / N
        lpn = logp_b(Rn)
        ok = jnp.log(jax.random.uniform(k2, (nw,))) < lpn - lp
        return (jnp.where(ok[:, None, None], Rn, R), jnp.where(ok, lpn, lp), acc + ok.mean()), None

    (R, lp, acc), _ = jax.lax.scan(body, (R, lp, 0.0), jax.random.split(key, n_therm))
    return R - R.mean(axis=1, keepdims=True), acc / n_therm


def make_gfmc(model, dtau, resample_every, meas_every, n_meas_w):
    prop_b = jax.vmap(lambda R, S: model["propagate"](R, S, dtau))
    psiT_b = jax.vmap(model["psiT"])
    local_b = jax.vmap(model["local"])
    nl_b = jax.vmap(model["nonlocal_local"])
    ip = lambda a, b: jnp.sum((jnp.conj(a) * b).reshape(a.shape[0], -1), axis=1)

    def measure_nl(R, S, Om, den):
        Rs, Ss, O, dn = R[:n_meas_w], S[:n_meas_w], Om[:n_meas_w], den[:n_meas_w]
        v = nl_b(Rs, Ss) / dn[:, None]
        return jnp.sum(O[:, None] * v, axis=0), jnp.sum(O)

    def step(carry, inp):
        R, S, om = carry
        k, t = inp
        k1, k2, k3 = jax.random.split(k, 3)
        S1 = prop_b(R, S)
        eta = jax.random.normal(k1, R.shape) * jnp.sqrt(dtau)
        eta = eta - eta.mean(axis=1, keepdims=True)
        Rp, Rm = R + eta, R - eta
        Sp, Sm = prop_b(Rp, S1), prop_b(Rm, S1)
        gp, gm = ip(psiT_b(Rp), Sp), ip(psiT_b(Rm), Sm)
        q = jnp.abs(gp) / (jnp.abs(gp) + jnp.abs(gm) + 1e-300)
        up = jax.random.uniform(k2, q.shape) < q
        R = jnp.where(up[:, None, None], Rp, Rm)
        S = jnp.where(up.reshape((-1,) + (1,) * (S.ndim - 1)), Sp, Sm)
        om = om / (2 * jnp.where(up, q, 1 - q))
        nrm = jnp.sqrt(jnp.real(ip(S, S)))
        S = S / nrm.reshape((-1,) + (1,) * (S.ndim - 1))
        om = om * nrm
        den, kin, pot, parts = local_b(R, S)
        Om = om * den
        ln = jnp.log(jnp.mean(jnp.abs(Om)))
        om, Om = om / jnp.exp(ln), Om / jnp.exp(ln)

        def resample(a):
            R, S, om, Om, den = a
            p = jnp.abs(Om) / jnp.sum(jnp.abs(Om))
            idx = jax.random.choice(k3, Om.shape[0], (Om.shape[0],), p=p)
            Omn = Om[idx] / jnp.abs(Om[idx]) * jnp.mean(jnp.abs(Om))
            return R[idx], S[idx], Omn / den[idx], Omn, idx

        def keep(a):
            R, S, om, Om, den = a
            return R, S, om, Om, jnp.arange(Om.shape[0])

        R, S, om, Om, idx = jax.lax.cond((t + 1) % resample_every == 0, resample, keep, (R, S, om, Om, den))
        kin, pot, parts, den = kin[idx], pot[idx], parts[idx], den[idx]
        nl, nlO = jax.lax.cond(t % meas_every == 0, measure_nl,
                               lambda *a: (jnp.zeros(3, jnp.complex128), jnp.complex128(0)), R, S, Om, den)
        out = dict(sumO=jnp.sum(Om), sumE=jnp.sum(Om * (kin + pot) / den),
                   sumP=jnp.sum(Om[:, None] * parts / den[:, None], axis=0),
                   sumabs=jnp.sum(jnp.abs(Om)), nl=nl, nlO=nlO)
        return (R, S, om), out

    @partial(jax.jit, static_argnums=(2,))
    def init(R0, key, _):
        S0 = psiT_b(R0)
        nrm = jnp.sqrt(jnp.real(ip(S0, S0)))
        S0 = S0 / nrm.reshape((-1,) + (1,) * (S0.ndim - 1))
        om0 = 1.0 / ip(psiT_b(R0), S0)
        den0 = ip(psiT_b(R0), S0)
        nl0, nlO0 = measure_nl(R0, S0, om0 * den0, den0)
        return (R0, S0, om0), nl0 / nlO0

    @partial(jax.jit, static_argnums=(2, 3))
    def segment(carry, key, n_step, t0):
        return jax.lax.scan(step, carry, (jax.random.split(key, n_step), t0 + jnp.arange(n_step)))

    return init, segment, psiT_b, ip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="bbb", choices=list(SYSTEMS))
    ap.add_argument("--colour", default=None)
    ap.add_argument("--spin", default=None, help="bbb|6b|tetra|eta|upsilon")
    ap.add_argument("--alpha", type=float, default=0.227325)
    ap.add_argument("--order", default="NLO", choices=["LO", "NLO", "NNLO"])
    ap.add_argument("--nf", type=int, default=4)
    ap.add_argument("--mu", type=float, default=-1)
    ap.add_argument("--mufac", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1.0)
    for c in ["c1m", "cdar", "css", "cten", "cann"]:
        ap.add_argument("--" + c, type=float, default=1.0)
    ap.add_argument("--eps", type=float, default=1.0)
    ap.add_argument("--hfam", type=int, default=0, help="include the H-diagram family (needs 3- and 4-body terms)")
    ap.add_argument("--a", type=float, default=-1)
    ap.add_argument("--b", type=float, default=-1)
    ap.add_argument("--wmode", default="cluster", choices=["cluster", "colour"])
    ap.add_argument("--wfloor", type=float, default=0.17)
    ap.add_argument("--nw", type=int, default=2000)
    ap.add_argument("--dtau", type=float, default=0.5)
    ap.add_argument("--nstep", type=int, default=400)
    ap.add_argument("--resample", type=int, default=10)
    ap.add_argument("--meas", type=int, default=20)
    ap.add_argument("--nmeas", type=int, default=200)
    ap.add_argument("--ntherm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snap", type=float, nargs="*", default=[], help="tau values for walker snapshots")
    ap.add_argument("--nsnap", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    system = args.system
    N, anti, groups, clusters = SYSTEMS[system]
    colour = args.colour or "1x1"
    spin = args.spin or {"bbb": "bbb", "6b": "6b", "tetra": "tetra", "meson": "eta"}[system]
    kappa = {"bbb": 2 / 3, "6b": 2 / 3, "meson": CF, "tetra": CF}[system] * args.alpha
    a = args.a if args.a > 0 else 2 / kappa
    b = args.b if args.b > 0 else a
    if colour in ("AAA", "AAS", "SSS"):
        clusters = [(0, 1), (2, 3), (4, 5)]
    if colour in ("3bar3", "66bar"):
        clusters = [(0, 2), (1, 3)]
    t0 = time.time()
    Bc, pairs, Cp = colour_space(anti)
    if args.wmode == "colour":
        # paper prescription: a_ij = 2/(|c_ij| alpha) from the trial colour state, floor for c_ij >= 0
        c0 = Bc.T @ colour_tensor(system, colour).reshape(-1)
        c0 = c0 / onp.linalg.norm(c0)
        W = onp.zeros((N, N))
        for (i, j), C in zip(pairs, Cp):
            cij = float(c0 @ C @ c0)
            W[i, j] = W[j, i] = max(-cij, args.wfloor * (2 / 3 if system != "tetra" else CF)) * args.alpha / 2
        print("trial pair colour factors / weights:", onp.round(W, 4).tolist(), flush=True)
    else:
        W = trial_weights(system, a, b, clusters)
    Ws, us = build_trial(system, Bc, colour, spin, W)
    print(f"{system} {colour} spin={spin}: {Bc.shape[1]} colour singlets x {2**N} spin; "
          f"{len(Ws)} trial terms; setup {time.time()-t0:.1f}s", flush=True)
    model = make_model(args, system, Bc, pairs, Cp, Ws, us)
    k0, k1 = jax.random.split(jax.random.PRNGKey(args.seed))
    R0, acc = metropolis(k0, model["psiT"], N, args.nw, a, args.ntherm)
    print(f"metropolis acceptance {float(acc):.2f}", flush=True)
    init, segment, psiT_b, ip = make_gfmc(model, args.dtau, args.resample, args.meas, min(args.nmeas, args.nw))
    t0 = time.time()
    carry, nl0 = init(R0, k1, 0)
    snaps = sorted(int(round(x / args.dtau)) for x in args.snap) if args.snap else []
    bounds = [b for b in snaps if 0 < b < args.nstep] + [args.nstep]
    outs, done, keys = [], 0, jax.random.split(k1, len(bounds))
    snapdata = {}
    for kk, b in zip(keys, bounds):
        carry, o = segment(carry, kk, b - done, done)
        outs.append(o)
        done = b
        if b in snaps:
            R, S, om = carry
            n = min(args.nsnap, R.shape[0])
            den = ip(psiT_b(R[:n]), S[:n])
            snapdata[f"snap{b}_R"], snapdata[f"snap{b}_S"] = onp.asarray(R[:n]), onp.asarray(S[:n])
            snapdata[f"snap{b}_Om"] = onp.asarray(om[:n] * den)
    out = {k: onp.concatenate([onp.asarray(o[k]) for o in outs]) for k in outs[0]}
    print(f"GFMC {args.nstep} steps x {args.nw} walkers in {time.time()-t0:.1f}s", flush=True)
    m = onp.asarray(out["nlO"]) != 0
    res = dict(tau=(onp.arange(args.nstep) + 1) * args.dtau,
               E=onp.real(out["sumE"] / out["sumO"]),
               parts=onp.real(out["sumP"] / out["sumO"][:, None]),
               sign=onp.real(out["sumO"]) / out["sumabs"],
               nl_tau=((onp.arange(args.nstep) + 1) * args.dtau)[m],
               nl=onp.real(out["nl"][m] / out["nlO"][m][:, None]), nl0=onp.real(onp.asarray(nl0)),
               args=json.dumps(vars(args) | dict(a=a, b=b, colour=colour, spin=spin)), **snapdata)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    onp.savez(args.out, **res)
    n = len(res["E"])
    print(f"E(tau_max) {res['E'][-1]:.6f}; mean last third {res['E'][2*n//3:].mean():.6f}; sign_min {res['sign'].min():.3f}; "
          f"nonlocal(p4,oo,so) VMC {onp.round(res['nl0'],6)} last {onp.round(res['nl'][-1],6)}")


if __name__ == "__main__":
    main()
