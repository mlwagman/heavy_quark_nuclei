"""Frozen-cluster colour polarisation at fixed cluster separation R.

Space: {psi0 |11>} + span{ f_k(x) psi0 } with f_k colour-vectors in the 8x8 total-singlet space,
  f_k = Ftil_rho(x) * P_m(sigma_A, sigma_B),  Ftil_rho = sum_{i in A, j in B} wtil_rho(|x_i-y_j|) C_ij,
  wtil_rho(d) = alpha (1-exp(-d/rho))/d  (regularised copy of V_AB|11>; V_AB psi0 itself has infinite
  kinetic energy), sigma = (sum of intra-cluster distances)/mean.
Cluster CMs are clamped at 0 and R z; quark exchange between clusters is not included.
All matrix elements by exact sampling of psi0^2 = |psi_A|^2 |psi_B|^2 (common random numbers).
Kinetic matrix via <f psi|T_int|g psi> = sum_i (1/2m)<grad_i^int f . grad_i^int g> + <f.g (T_int psi)/psi>,
and (T_int psi)/psi = E_L - V_singlet.
"""
import numpy as np
import sys, time, json
from colour import build
from hadrons import sample_meson, sample_baryon, ALPHA

E0_ONE = {'meson': -1.0, 'baryon': -1.071424}
SBAR = {'meson': 1.5, 'baryon': 6.0}  # <sum intra r>
TYPES = {'meson': ('meson', 'meson'), 'baryon': ('baryon', 'baryon'), 'bm': ('baryon', 'meson')}
SAMPLER = {'meson': sample_meson, 'baryon': sample_baryon}


def g_and_dg(u):
    g = np.where(u > 1e-4, -np.expm1(-u) / np.maximum(u, 1e-300), 1 - u / 2 + u * u / 6)
    dg = np.where(u > 1e-3, (np.exp(-u) * (1 + u) - 1) / np.maximum(u, 1e-300) ** 2, -0.5 + u / 3 - u * u / 8)
    return g, dg


def run(system, R, N, rhos=(0.3, 1.0, 3.0), npoly=4, chunk=20000, seed=0, verbose=False, kappa=0.7, pm_rhos=(),
        polyset='sym'):
    """system 'meson', 'baryon' (identical clusters) or 'bm' (baryon A, meson B).  polyset 'sym' multiplies by
    symmetric polynomials in the cluster sizes (sA+sB, sA sB, sA^2+sB^2, ...), 'asym' by 1, sA, sB, sA sB."""
    tA, tB = TYPES[system]
    col = build(system)
    A, B, C, MAB, MINT, c1, nS = col['A'], col['B'], col['C'], col['MAB'], col['MINT'], col['c1'], col['nS']
    nA, nB = len(A), len(B)
    P = nA + nB
    E0 = E0_ONE[tA] + E0_ONE[tB]
    rng = np.random.default_rng(seed)
    NPM = 3
    K = len(rhos) * npoly + len(pm_rhos) * NPM
    acc = dict(h=np.zeros(K), S=np.zeros((K, K)), T=np.zeros((K, K)), EL=np.zeros((K, K)),
               Vint=np.zeros((K, K)), VAB=np.zeros((K, K)), b2=0.0)
    batches = []
    nchunks = int(np.ceil(N / chunk))
    intra_pairs = [(p, q) for (p, q) in MINT.keys()]
    for ic in range(nchunks):
        n = chunk
        xa, ela = SAMPLER[tA](n, rng)
        xb, elb = SAMPLER[tB](n, rng)
        xa = xa / kappa; xb = xb / kappa
        def lw(x):
            if x.shape[1] == 2:
                s = np.linalg.norm(x[:, 0] - x[:, 1], axis=1)
                return -2 * (1 - kappa) * s - 3 * np.log(kappa)
            s = sum(np.linalg.norm(x[:, p] - x[:, q], axis=1) for p, q in ((0, 1), (0, 2), (1, 2)))
            return -(1 - kappa) * s - 6 * np.log(kappa)
        wt = np.exp(lw(xa) + lw(xb))
        xb = xb + np.array([0, 0, R])
        X = np.concatenate([xa, xb], axis=1)  # (n,P,3)
        dEL = ela + elb - E0
        # inter-cluster
        F = np.zeros((n, nS))
        MABx = np.zeros((n, nS, nS))
        Ft = np.zeros((len(rhos), n, nS))
        diagsq = np.zeros(n); diagRB = np.zeros(n)
        cB = xb.mean(axis=1)
        gFt = np.zeros((len(rhos), n, P, 3, nS))
        for ii, i in enumerate(A):
            for jj, j in enumerate(B):
                rv = X[:, i] - X[:, j]
                d = np.linalg.norm(rv, axis=1)
                rh = rv / d[:, None]
                F += (ALPHA / d)[:, None] * C[ii, jj]
                cc = np.sum(C[ii, jj] ** 2)
                diagsq += cc * (ALPHA / d) ** 2
                c_ = np.linalg.norm(X[:, i] - cB, axis=1); b_ = np.linalg.norm(X[:, j] - cB, axis=1)
                diagRB += cc * ALPHA ** 2 * np.log((c_ + b_) / np.abs(c_ - b_)) / (2 * c_ * b_)
                MABx += (ALPHA / d)[:, None, None] * MAB[ii, jj]
                for kr, rho in enumerate(rhos):
                    g, dg = g_and_dg(d / rho)
                    w = ALPHA * g / rho
                    dw = ALPHA * dg / rho ** 2
                    Ft[kr] += w[:, None] * C[ii, jj]
                    gv = (dw[:, None] * rh)[:, :, None] * C[ii, jj][None, None, :]  # (n,3,nS)
                    gFt[kr, :, i] += gv
                    gFt[kr, :, j] -= gv
        # internal projection (clamp cluster CMs)
        for cl in (A, B):
            m = gFt[:, :, cl].mean(axis=2, keepdims=True)
            gFt[:, :, cl] -= m
        # intra-cluster
        Mint = np.zeros((n, nS, nS))
        V1 = np.zeros(n)
        sA = np.zeros(n); sB = np.zeros(n)
        gs = np.zeros((n, P, 3))  # gradient of sigma_A (for p in A) or sigma_B (p in B)
        for (p, q) in intra_pairs:
            rv = X[:, p] - X[:, q]
            d = np.linalg.norm(rv, axis=1)
            Mint += (ALPHA / d)[:, None, None] * MINT[(p, q)]
            V1 += c1[(p, q)] * ALPHA / d
            sbar = SBAR[tA] if p in A else SBAR[tB]
            rh = rv / d[:, None] / sbar
            if p in A:
                sA += d / sbar
            else:
                sB += d / sbar
            gs[:, p] += rh
            gs[:, q] -= rh
        inA = np.zeros(P, bool); inA[A] = True
        # polynomial multipliers and their gradients
        if polyset == 'asym':
            gA = np.where(inA[None, :, None], gs, 0.0); gB = np.where(inA[None, :, None], 0.0, gs)
            polys = [np.ones(n), sA, sB, sA * sB][:npoly]
            gpol = [np.zeros((n, P, 3)), gA, gB, np.where(inA[None, :, None], sB[:, None, None] * gs, sA[:, None, None] * gs)][:npoly]
        else:
          polys = [np.ones(n), sA + sB, sA * sB, sA ** 2 + sB ** 2, sA ** 3 + sB ** 3, sA * sB * (sA + sB)][:npoly]
          gpol = [np.zeros((n, P, 3)), gs.copy(),
                np.where(inA[None, :, None], sB[:, None, None] * gs, sA[:, None, None] * gs),
                np.where(inA[None, :, None], 2 * sA[:, None, None] * gs, 2 * sB[:, None, None] * gs),
                np.where(inA[None, :, None], 3 * sA[:, None, None] ** 2 * gs, 3 * sB[:, None, None] ** 2 * gs),
                np.where(inA[None, :, None], (2 * sA * sB + sB ** 2)[:, None, None] * gs, (2 * sA * sB + sA ** 2)[:, None, None] * gs)][:npoly]
        fk = np.zeros((K, n, nS))
        gk = np.zeros((K, n, P, 3, nS))
        k = len(rhos) * npoly
        if len(pm_rhos):
            # per-quark multipliers t_p = (sum of distances from p to its cluster partners)/mean
            TBAR = 2 * SBAR[system] / len(A) if system == 'baryon' else SBAR[system]
            tq = np.zeros((n, P)); gt = np.zeros((n, P, P, 3))
            for (p, q) in intra_pairs:
                rv = X[:, p] - X[:, q]; d = np.linalg.norm(rv, axis=1); rh = rv / d[:, None] / TBAR
                tq[:, p] += d / TBAR; tq[:, q] += d / TBAR
                gt[:, p, p] += rh; gt[:, p, q] -= rh
                gt[:, q, q] -= rh; gt[:, q, p] += rh
            for kr, rho in enumerate(pm_rhos):
                fpm = np.zeros((NPM, n, nS)); gpm = np.zeros((NPM, n, P, 3, nS))
                for ii, i in enumerate(A):
                    for jj, j in enumerate(B):
                        rv = X[:, i] - X[:, j]; d = np.linalg.norm(rv, axis=1); rh = rv / d[:, None]
                        g, dg = g_and_dg(d / rho)
                        w = ALPHA * g / rho; dw = ALPHA * dg / rho ** 2
                        ti, tj = tq[:, i], tq[:, j]
                        mults = [ti + tj, ti * tj, ti ** 2 + tj ** 2]
                        gm = [gt[:, i] + gt[:, j], tj[:, None, None] * gt[:, i] + ti[:, None, None] * gt[:, j],
                              2 * ti[:, None, None] * gt[:, i] + 2 * tj[:, None, None] * gt[:, j]]
                        for q_ in range(NPM):
                            fpm[q_] += (w * mults[q_])[:, None] * C[ii, jj]
                            gw = np.zeros((n, P, 3))
                            gw[:, i] += (dw * mults[q_])[:, None] * rh
                            gw[:, j] -= (dw * mults[q_])[:, None] * rh
                            gw += w[:, None, None] * gm[q_]
                            gpm[q_] += gw[:, :, :, None] * C[ii, jj][None, None, None, :]
                for cl in (A, B):
                    gpm[:, :, cl] -= gpm[:, :, cl].mean(axis=2, keepdims=True)
                for q_ in range(NPM):
                    fk[k] = fpm[q_]; gk[k] = gpm[q_]; k += 1
        k = 0
        for kr in range(len(rhos)):
            for m in range(npoly):
                fk[k] = Ft[kr] * polys[m][:, None]
                gk[k] = gFt[kr] * polys[m][:, None, None, None] + gpol[m][:, :, :, None] * Ft[kr][:, None, None, :]
                k += 1
        loc = {}
        sw = np.sqrt(wt)
        fk = fk * sw[None, :, None]
        gk = gk * sw[None, :, None, None, None]
        loc['h'] = np.einsum('kns,ns->k', fk, F * sw[:, None])
        loc['S'] = np.einsum('kns,lns->kl', fk, fk)
        G = gk.reshape(K, -1)
        loc['T'] = 0.5 * (G @ G.T)
        loc['EL'] = np.einsum('kns,lns,n->kl', fk, fk, dEL)
        Mi = Mint - V1[:, None, None] * np.eye(nS)[None]
        loc['Vint'] = np.einsum('kns,nst,lnt->kl', fk, Mi, fk)
        loc['VAB'] = np.einsum('kns,nst,lnt->kl', fk, MABx, fk)
        # <V_AB^2> = sum_{ij,kl} (C_ij.C_kl) <w_ij w_kl>; diagonal terms Rao-Blackwellised over B orientation
        FF = np.sum(F * F, axis=1) - diagsq + diagRB
        loc['b2'] = np.sum(wt * FF)
        for key in acc:
            acc[key] = acc[key] + loc[key]
        batches.append({key: loc[key] / n for key in loc})
    for key in acc:
        acc[key] = acc[key] / (nchunks * chunk)
    return acc, batches


def solve(acc, which=None, with_VAB=True):
    K = len(acc['h'])
    idx = np.arange(K) if which is None else np.array(which)
    h = acc['h'][idx]
    S = acc['S'][np.ix_(idx, idx)]
    H0 = (acc['T'] + acc['EL'] + acc['Vint'])[np.ix_(idx, idx)]
    H = H0 + (acc['VAB'][np.ix_(idx, idx)] if with_VAB else 0)
    # canonical orthogonalisation
    ev, U = np.linalg.eigh(S)
    keep = ev > 1e-9 * ev.max()
    X = U[:, keep] / np.sqrt(ev[keep])
    Hb = X.T @ H @ X
    hb = X.T @ h
    H0b = X.T @ H0 @ X
    full = np.zeros((len(hb) + 1, len(hb) + 1))
    full[0, 1:] = hb; full[1:, 0] = hb; full[1:, 1:] = Hb
    Emin = np.linalg.eigvalsh(full)[0]
    E2_H0 = -hb @ np.linalg.solve(H0b, hb)
    try:
        E2_H = -hb @ np.linalg.solve(Hb, hb) if np.all(np.linalg.eigvalsh(Hb) > 0) else np.nan
    except Exception:
        E2_H = np.nan
    return Emin, E2_H0, E2_H


if __name__ == '__main__':
    system = sys.argv[1]
    R = float(sys.argv[2])
    N = int(float(sys.argv[3]))
    t0 = time.time()
    acc, batches = run(system, R, N)
    Emin, E2a, E2b = solve(acc)
    print(system, R, 'Emin-E0 = %.6g, E2(H0) = %.6g, E2(H0+VAB) = %.6g, b2 = %.5g, t=%.1fs' % (Emin, E2a, E2b, acc['b2'], time.time() - t0))
