"""Fast GFMC for 6b and bbb at LO/NLO with the algorithm of the paper code (heavy_quark_nuclei_gfmc_FV.py).

Trial  Psi_T = f(R) |chi>,  f = exp(-sum_intra r/a0 - sum_inter r/(a0 afac)),  a0 = 2 spoila / V_B,
       |chi> = 1x1 (6b, baryons (012)(345)) or eps (bbb), as --wavefunction product/compact --color 1x1/1.
       --antisym 1: the same state antisymmetrised over space x colour x spin with each baryon in spin 3/2
       and total S = 0 (the physical J = 0 trial). H is spin independent at LO/NLO, so the walker spin stays
       sigma_0 and the trial reduces to an R-dependent colour vector chi_T(R) = sum_q f_q(R) v_q over the
       10 baryon partitions q, v_q = sum_{P in q} sgn(P) <P sigma_0|sigma_0> P chi.
Step   (written for f<chi|S>; with --antisym read <chi_T(R)|S>)  W /= f(R)<chi|S>;  S -> exp(-dtau V(R)/2) S;  R_pm = R +- xi, xi ~ N(0, dtau);
       S_pm = exp(-dtau V(R_pm)/2) S;  w_pm = f(R_pm) <chi|S_pm>;  pick + with p = |w+|/(|w+|+|w-|);
       W = sign(w_sel)(|w+|+|w-|)/2.  Mixed estimator E = sum W E_L / sum W,
       E_L = -lap f/(2f) + <chi|V|S>/<chi|S>.  Resampling on |W| every --resample steps, keeping the sign.
Colour lives in the singlet basis (5 states for 6b), where V(R) = sum_p alpha_V(r_p) T_i.T_j / r_p is 5x5.
exp(-dtau V/2) is exact (default) or the paper code's 1 - dtau V/2 + dtau^2 V^2/8 (--taylor 1).
Units m = 1; at LO alpha = 1.5 gives the paper's atomic units. Walkers are split into independent groups
(resampled separately) so one run gives its own error bar.
usage: python fastgfmc.py --system 6b --order LO --alpha 1.5 --afac 5.82843 --spoila 1.00033 --out f.npz
"""
import argparse
import itertools
import math
import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gfmc_pnrqcd as G  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--system", default="6b", choices=["6b", "bbb"])
ap.add_argument("--order", default="LO", choices=["LO", "NLO"])
ap.add_argument("--alpha", type=float, default=1.5)
ap.add_argument("--mu", type=float, default=1.0, help="NLO scale in units of m (paper code --mu)")
ap.add_argument("--nf", type=int, default=4)
ap.add_argument("--log_mu_r", type=float, default=0.5, help="sets the trial Bohr radius, as the paper code")
ap.add_argument("--spoila", type=float, default=1.0)
ap.add_argument("--afac", type=float, default=1.0)
ap.add_argument("--dtau", type=float, default=0.1)
ap.add_argument("--nstep", type=int, default=1000)
ap.add_argument("--nw", type=int, default=1000, help="walkers per group")
ap.add_argument("--ngroup", type=int, default=16)
ap.add_argument("--resample", type=int, default=10)
ap.add_argument("--ntherm", type=int, default=3000)
ap.add_argument("--taylor", type=int, default=0)
ap.add_argument("--antisym", type=int, default=0)
ap.add_argument("--cp", type=int, default=0, help="constrained path: drop walkers whose <chi_T|S> turns negative")
ap.add_argument("--guide", type=float, default=0.0, help="eps of the nodeless guiding function; 0 = |<chi_T|S>|")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

Nc, CF = 3, 4 / 3
b0 = 11 - 2 * a.nf / 3
a1 = 31 / 3 - 10 * a.nf / 9
VB = a.alpha * CF / (Nc - 1)
if a.order == "NLO":
    VB *= 1 + a.alpha / (4 * math.pi) * (a1 + 2 * b0 * a.log_mu_r)
a0 = 2 * a.spoila / VB

N = 6 if a.system == "6b" else 3
Bc, pairs, Cp = G.colour_space(G.SYSTEMS[a.system][1])
chi0 = G.colour_tensor("6b", "1x1") if N == 6 else G.eps3()
Cp = jnp.array(Cp)
pi_, pj_ = jnp.array([p[0] for p in pairs]), jnp.array([p[1] for p in pairs])
L = "abcdef"[:N]


def permute(T, p):                              # (P T)[x_0..x_N-1] = T[x_p(0)..x_p(N-1)]
    return np.einsum("".join(L[p[k]] for k in range(N)) + "->" + L, T)


def spin0():                                    # two spin-3/2 baryons coupled to S = 0 (6b); spin 3/2 (bbb)
    up, dn = np.array([1.0, 0]), np.array([0, 1.0])
    def dicke(k):                               # 3 spins, k down, symmetric
        v = np.zeros((2, 2, 2))
        for idx in itertools.product((0, 1), repeat=3):
            if sum(idx) == k:
                v[idx] = 1
        return v / np.linalg.norm(v)
    if N == 3:
        return dicke(0)
    return sum((-1) ** k * np.einsum("abc,def->abcdef", dicke(k), dicke(3 - k)) for k in range(4)) / 2


sig = spin0()
part_of = {}
for p in itertools.permutations(range(N)) if (a.antisym and N == 6) else [tuple(range(N))]:
    q = frozenset(p[:3]) if N == 6 else frozenset(range(3))
    q = min(q, frozenset(range(N)) - q, key=sorted) if N == 6 else q
    c = G.perm_sign(p) * np.sum(permute(sig, p) * sig) if a.antisym else 1.0
    part_of.setdefault(q, np.zeros(Bc.shape[1]))
    part_of[q] += c * (Bc.T @ permute(chi0, p).reshape(-1))
parts = list(part_of)
V_q = np.array([part_of[q] for q in parts])
V_q /= np.max(np.abs(V_q))
inv_a_q = np.array([[1 / a0 if ((i in q) == (j in q)) else 1 / (a0 * a.afac) for i, j in pairs] for q in parts])
if a.antisym and N == 6:
    ref = Bc.T @ chi0.reshape(-1)
    k0 = parts.index(frozenset(range(3)))
    print(f"{len(parts)} partitions; v_(012) parallel to 1x1: {abs(V_q[k0] @ ref) / np.linalg.norm(V_q[k0]) / np.linalg.norm(ref):.12f}")
V_q, inv_a_q = jnp.array(V_q), jnp.array(inv_a_q)
inc = np.zeros((len(pairs), N))
for k, (i, j) in enumerate(pairs):
    inc[k, i], inc[k, j] = 1, -1
inc = jnp.array(inc)


def dist(R):                                   # (..., N, 3) -> d (..., P, 3), r (..., P)
    d = R[..., pi_, :] - R[..., pj_, :]
    return d, jnp.sqrt(jnp.sum(d * d, -1))


def alpha_V(r):
    if a.order == "LO":
        return a.alpha * jnp.ones_like(r)
    return a.alpha * (1 + a.alpha / (4 * math.pi) * (2 * b0 * jnp.log(r * math.exp(np.euler_gamma) * a.mu) + a1))


def lq(R):                                      # log f_q(R) per partition, (..., Q)
    return -jnp.einsum("qp,...p->...q", inv_a_q, dist(R)[1])


def logpsi(R, S):                               # log |<chi_T(R)|S>|
    l = lq(R)
    m = jnp.max(l, -1)
    return m + jnp.log(jnp.abs(jnp.einsum("...q,...q->...", jnp.exp(l - m[..., None]), S @ V_q.T)))


def logguide(R, S):                             # log g, g^2 = <chi_T|S>^2 + eps^2 |chi_T|^2 |S|^2 (importance only)
    if a.guide == 0:
        return logpsi(R, S)
    l = lq(R)
    m = jnp.max(l, -1)
    e = jnp.exp(l - m[..., None])
    ov = jnp.einsum("...q,...q->...", e, S @ V_q.T)
    n = jnp.linalg.norm(jnp.einsum("...q,qa->...a", e, V_q), axis=-1) * jnp.linalg.norm(S, axis=-1)
    return m + 0.5 * jnp.log(ov ** 2 + a.guide ** 2 * n ** 2)


def logf(R):                                    # log |chi_T(R)| for the Metropolis start
    l = lq(R)
    m = jnp.max(l, -1)
    return m + jnp.log(jnp.linalg.norm(jnp.einsum("...q,qa->...a", jnp.exp(l - m[..., None]), V_q), axis=-1))


def chiT(R):
    l = lq(R)
    v = jnp.einsum("...q,qa->...a", jnp.exp(l - jnp.max(l, -1, keepdims=True)), V_q)
    return v / jnp.linalg.norm(v, axis=-1, keepdims=True)


def Vmat(R):
    r = dist(R)[1]
    return jnp.einsum("...p,pab->...ab", alpha_V(r) / r, Cp)


def expV(R):
    V = Vmat(R)
    if a.taylor:
        I = jnp.eye(V.shape[-1])
        return I - a.dtau / 2 * V + a.dtau ** 2 / 8 * V @ V
    lam, U = jnp.linalg.eigh(V)
    return jnp.einsum("...ak,...k,...bk->...ab", U, jnp.exp(-a.dtau / 2 * lam), U)


def kin_q(R):                                   # -lap f_q / (2 f_q) per partition, (..., Q)
    d, r = dist(R)
    g = jnp.einsum("pk,...qp,...pc->...qkc", inc, -inv_a_q / r[..., None, :], d)
    return -0.5 * (jnp.sum(g * g, (-2, -1)) - jnp.einsum("qp,...p->...q", 4 * inv_a_q, 1 / r))


def measure(R, S, logP):
    l = lq(R)
    lw = logP + jnp.max(l, -1)
    e = jnp.exp(l - jnp.max(l, -1, keepdims=True))
    VS = jnp.einsum("...ab,...b->...a", Vmat(R), S)
    ov = jnp.sum(e * (S @ V_q.T), -1)
    num = jnp.sum(e * (kin_q(R) * (S @ V_q.T) + VS @ V_q.T), -1)
    s = jnp.exp(lw - jnp.max(lw))
    W = s * ov
    return jnp.sum(s * num) / jnp.sum(W), jnp.sum(W) / jnp.sum(jnp.abs(W))


def step(carry, key):
    R, S, logP = carry
    k1, k2 = jax.random.split(key)
    Sh = jnp.einsum("wab,wb->wa", expV(R), S)
    xi = math.sqrt(a.dtau) * jax.random.normal(k1, R.shape)
    Rp, Rm = R + xi, R - xi
    Sp = jnp.einsum("wab,wb->wa", expV(Rp), Sh)
    Sm = jnp.einsum("wab,wb->wa", expV(Rm), Sh)
    lp = logguide(Rp, Sp)
    lm = logguide(Rm, Sm)
    take = jax.random.uniform(k2, lp.shape) < jax.nn.sigmoid(lp - lm)
    Rn = jnp.where(take[:, None, None], Rp, Rm)
    Sn = jnp.where(take[:, None], Sp, Sm)
    ln = jnp.where(take, lp, lm)
    logP = logP + jnp.logaddexp(lp, lm) - math.log(2) - ln
    if a.cp:
        l = lq(Rn)
        ovn = jnp.sum(jnp.exp(l - jnp.max(l, -1, keepdims=True)) * (Sn @ V_q.T), -1)
        logP = jnp.where(ovn > 0, logP, -jnp.inf)
    nS = jnp.linalg.norm(Sn, axis=-1)
    return (Rn, Sn / nS[:, None], logP + jnp.log(nS)), measure(Rn, Sn / nS[:, None], logP + jnp.log(nS))


def resample(carry, key):
    R, S, logP = carry
    lw = logP + logguide(R, S)
    p = jnp.exp(lw - jnp.max(lw))
    idx = jax.random.choice(key, lw.shape[0], (lw.shape[0],), p=p / jnp.sum(p))
    lmean = jnp.log(jnp.mean(p)) + jnp.max(lw)
    R, S = R[idx], S[idx]
    return R, S, lmean - logguide(R, S)


@jax.jit
def block(carry, key):                          # resample steps, then resample the population
    keys = jax.random.split(key, a.resample + 1)
    carry, (E, sg) = jax.lax.scan(step, carry, keys[:-1])
    return resample(carry, keys[-1]), E, sg


@jax.jit
def metro(R, key, eps):
    k1, k2 = jax.random.split(key)
    Rn = R + eps * jax.random.normal(k1, R.shape)
    acc = jnp.log(jax.random.uniform(k2, R.shape[:-2])) < 2 * (logf(Rn) - logf(R))
    return jnp.where(acc[..., None, None], Rn, R), jnp.mean(acc)


t0 = time.time()
key = jax.random.PRNGKey(a.seed)
key, k = jax.random.split(key)
R = a0 * jax.random.normal(k, (a.ngroup, a.nw, N, 3))
eps = 0.3 * a0
for it in range(a.ntherm):
    key, k = jax.random.split(key)
    R, acc = metro(R, k, eps)
    if it % 100 == 99 and it < a.ntherm // 2:
        eps *= math.exp(acc - 0.5)
R = R - jnp.mean(R, -2, keepdims=True)
S = chiT(R)
logP = -logpsi(R, S)                            # walker amplitude c = 1/|chi_T(R)|, so W = 1 at tau = 0
t_vmc = time.time() - t0
vblock = jax.jit(jax.vmap(block))
vmeas = jax.jit(jax.vmap(measure))
E0, s0 = vmeas(R, S, logP)
Es, sgs = [np.array(E0)[:, None]], [np.array(s0)[:, None]]
carry = (R, S, logP)
nblock = a.nstep // a.resample
for b in range(nblock):
    key, k = jax.random.split(key)
    carry, E, sg = vblock(carry, jax.random.split(k, a.ngroup))
    Es.append(np.array(E))
    sgs.append(np.array(sg))
E = np.concatenate(Es, 1)
sg = np.concatenate(sgs, 1)
tau = np.arange(E.shape[1]) * a.dtau
np.savez(a.out, E=E, sign=sg, tau=tau, args=str(vars(a)), a0=a0, eps=eps)
Em, Ee = E.mean(0), E.std(0, ddof=1) / math.sqrt(a.ngroup)
late = tau >= tau[-1] / 2
pg = E[:, late].mean(1)
print(f"{a.system} {a.order} dtau={a.dtau} nw={a.nw}x{a.ngroup}: VMC E(0) = {Em[0]:.5f} +- {Ee[0]:.5f}; "
      f"E(tau >= {tau[-1] / 2:g}) = {pg.mean():.5f} +- {pg.std(ddof=1) / math.sqrt(a.ngroup):.5f}; "
      f"sign {sg[:, -1].mean():.3f}; acc-tuned eps {eps:.3f}; t = {t_vmc:.0f}s + {time.time() - t0 - t_vmc:.0f}s")
