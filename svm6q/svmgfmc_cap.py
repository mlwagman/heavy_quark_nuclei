"""GFMC for the 6b (or bbb) at LO/NLO starting from an SVM trial (svm_trial.py), JAX on CPU or GPU.

Same step as fastgfmc.py (the paper code's algorithm: symmetric split exp(-dtau V/2), fwd/bwd heat-bath
kinetic step, importance |<chi_T(R)|S>|, mixed estimator, resampling on |W| keeping the sign), with the
trial colour vector chi_T(R) = sum_{kP} exp(-x^T A_kP x/2) w_kP of the SVM ground state (hidden colour
included).  Colour in the singlet basis; exp(-dtau V/2) exact.  Units m = 1, energies in m.
The trial is evaluated in walker chunks so a (walkers x K*720) block fits in memory.
usage: python svmgfmc.py trial.npz --dtau 2.5 --nstep 1000 --nw 4096 --ngroup 16 --out run.npz
"""
import argparse
import math
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
ap = argparse.ArgumentParser()
ap.add_argument("trial")
ap.add_argument("--dtau", type=float, default=2.5)
ap.add_argument("--nstep", type=int, default=1000)
ap.add_argument("--nw", type=int, default=4096, help="walkers per group")
ap.add_argument("--ngroup", type=int, default=16)
ap.add_argument("--chunk", type=int, default=4096, help="walkers per trial evaluation block")
ap.add_argument("--resample", type=int, default=10)
ap.add_argument("--ntherm", type=int, default=1500)
ap.add_argument("--guide", type=float, default=0.0, help="eps of the nodeless guiding function g^2 = ov^2 + eps^2 |chi_T|^2 |S|^2")
ap.add_argument("--init", default="", help="sample.py npz (|Psi_SVM|^2 samples) to start the walkers from")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--vcap", type=float, default=0.0, help="cap the colour-potential eigenvalues in the propagator at "
                "-vcap/sqrt(dtau) (Umrigar-Nightingale-Runge); 0 = bare Coulomb, whose weight exp(dtau c/2r) has no "
                "finite average near quark coalescence")
ap.add_argument("--out", required=True)
a = ap.parse_args()

T = np.load(a.trial)
alpha, order = float(T["alpha"]), str(T["order"])
A, BMB, trBM, wv = (jnp.array(T[k]) for k in ("A", "BMB", "trBM", "w"))
J, Cp = jnp.array(T["J"]), jnp.array(T["Cp"])
pairs = np.array(T["pairs"])
pi_, pj_ = jnp.array(pairs[:, 0]), jnp.array(pairs[:, 1])
N, n, dc = J.shape[1], J.shape[0], wv.shape[1]
nf, mufac = int(T["nf"]), float(T["mufac"])
b0, a1 = 11 - 2 * nf / 3, 31 / 3 - 10 * nf / 9
mu0 = float(T["mu"]) if "mu" in T.files else -1.0
mu = (mu0 if mu0 > 0 else 4 * alpha) * mufac     # svm.System convention
qed = float(T["qed"]) if "qed" in T.files else 0.0   # colour-blind QED potential qed/r on every pair
masses = jnp.array(T["masses"]) if "masses" in T.files else jnp.ones(N)   # quark masses in units of m
isqm = (1 / jnp.sqrt(masses))[:, None]
print(f"trial K={int(T['K'])} terms {A.shape[0]}  E_svm = {float(T['E_svm']):.8f}  devices {jax.devices()}")


def alpha_V(r):
    if order == "LO":
        return alpha * jnp.ones_like(r)
    return alpha * (1 + alpha / (4 * math.pi) * (2 * b0 * jnp.log(r * math.exp(np.euler_gamma) * mu) + a1))


def Vmat(R):
    d = R[..., pi_, :] - R[..., pj_, :]
    r = jnp.sqrt(jnp.sum(d * d, -1))
    V = jnp.einsum("...p,pab->...ab", alpha_V(r) / r, Cp)
    if qed:
        V = V + qed * jnp.sum(1 / r, -1)[..., None, None] * jnp.eye(dc)
    return V


VCAP = a.vcap / math.sqrt(a.dtau) if a.vcap > 0 else None


def expV(R):
    lam, U = jnp.linalg.eigh(Vmat(R))
    if VCAP is not None:
        lam = jnp.maximum(lam, -VCAP)
    return jnp.einsum("...ak,...k,...bk->...ab", U, jnp.exp(-a.dtau / 2 * lam), U)


def _gram(R):
    x = jnp.einsum("aN,wNc->wac", J, R)
    return jnp.einsum("wac,wbc->wab", x, x).reshape(R.shape[0], -1)


def _trial(R):                                  # (w,N,3) -> lmax (w,), chi (w,dc) with chi_T = e^lmax chi
    q = -0.5 * _gram(R) @ A.reshape(A.shape[0], -1).T
    m = jnp.max(q, -1)
    return m, jnp.exp(q - m[:, None]) @ wv


def _trial_kin(R):                              # also lap chi (same scale)
    Gm = _gram(R)
    q = -0.5 * Gm @ A.reshape(A.shape[0], -1).T
    m = jnp.max(q, -1)
    e = jnp.exp(q - m[:, None])
    q2 = Gm @ BMB.reshape(BMB.shape[0], -1).T
    return m, e @ wv, (e * (q2 - 3 * trBM)) @ wv


def chunked(f, R):
    sh = R.shape[:-2]
    Rf = R.reshape(-1, a.chunk, N, 3)
    outs = jax.lax.map(f, Rf)
    return tuple(o.reshape(sh + o.shape[2:]) for o in outs)


def logpsi(R, S):
    m, chi = chunked(_trial, R)
    return m + jnp.log(jnp.abs(jnp.sum(chi * S, -1)))


def logguide(R, S):                             # importance function; = logpsi for guide 0
    m, chi = chunked(_trial, R)
    ov = jnp.sum(chi * S, -1)
    if a.guide == 0:
        return m + jnp.log(jnp.abs(ov))
    n2 = jnp.sum(chi * chi, -1) * jnp.sum(S * S, -1)
    return m + 0.5 * jnp.log(ov ** 2 + a.guide ** 2 * n2)


def measure(R, S, logP):                        # per group: sum W E_L / sum W, sign
    m, chi, lchi = chunked(_trial_kin, R)
    VS = jnp.einsum("...ab,...b->...a", Vmat(R), S)
    ov = jnp.sum(chi * S, -1)
    num = -0.5 * jnp.sum(lchi * S, -1) + jnp.sum(chi * VS, -1)
    lw = logP + m
    s = jnp.exp(lw - jnp.max(lw, -1, keepdims=True))
    return jnp.sum(s * num, -1) / jnp.sum(s * ov, -1), jnp.sum(s * ov, -1) / jnp.sum(s * jnp.abs(ov), -1)


def step(carry, key):
    R, S, logP = carry                          # (G, nw, ...)
    k1, k2 = jax.random.split(key)
    Sh = jnp.einsum("...ab,...b->...a", expV(R), S)
    xi = math.sqrt(a.dtau) * jax.random.normal(k1, R.shape) * isqm     # free diffusion of mass m_i
    Rp, Rm = R + xi, R - xi
    Sp = jnp.einsum("...ab,...b->...a", expV(Rp), Sh)
    Sm = jnp.einsum("...ab,...b->...a", expV(Rm), Sh)
    lp, lm = logguide(Rp, Sp), logguide(Rm, Sm)
    take = jax.random.uniform(k2, lp.shape) < jax.nn.sigmoid(lp - lm)
    Rn = jnp.where(take[..., None, None], Rp, Rm)
    Sn = jnp.where(take[..., None], Sp, Sm)
    logP = logP + jnp.logaddexp(lp, lm) - math.log(2) - jnp.where(take, lp, lm)
    nS = jnp.linalg.norm(Sn, axis=-1)
    carry = (Rn, Sn / nS[..., None], logP + jnp.log(nS))
    return carry, measure(*carry)


def resample(carry, key):
    R, S, logP = carry
    lw = logP + logguide(R, S)
    p = jnp.exp(lw - jnp.max(lw, -1, keepdims=True))
    keys = jax.random.split(key, R.shape[0])
    idx = jax.vmap(lambda k, pp: jax.random.choice(k, pp.shape[0], (pp.shape[0],), p=pp / jnp.sum(pp)))(keys, p)
    lmean = jnp.log(jnp.mean(p, -1)) + jnp.max(lw, -1)
    take = lambda X: jnp.take_along_axis(X, idx.reshape(idx.shape + (1,) * (X.ndim - 2)), 1)
    R, S = take(R), take(S)
    return R, S, lmean[:, None] - logguide(R, S)


@jax.jit
def block(carry, key):
    keys = jax.random.split(key, a.resample + 1)
    carry, (E, sg) = jax.lax.scan(step, carry, keys[:-1])
    return resample(carry, keys[-1]), E.T, sg.T


@jax.jit
def metro(R, lp, key, eps):
    k1, k2 = jax.random.split(key)
    Rn = R + eps * jax.random.normal(k1, R.shape)
    m, chi = chunked(_trial, Rn)
    ln = 2 * (m + 0.5 * jnp.log(jnp.sum(chi * chi, -1)))
    acc = jnp.log(jax.random.uniform(k2, lp.shape)) < ln - lp
    return jnp.where(acc[..., None, None], Rn, R), jnp.where(acc, ln, lp), jnp.mean(acc)


t0 = time.time()
key = jax.random.PRNGKey(a.seed)
key, k = jax.random.split(key)
if a.init:                                      # samples of the full SVM state, randomly rotated and reused
    R0 = np.load(a.init)["R"]
    R0 = R0 - R0.mean(1, keepdims=True)
    rng = np.random.default_rng(a.seed)
    idx = rng.integers(0, len(R0), a.ngroup * a.nw)
    Q = np.linalg.qr(rng.normal(size=(len(idx), 3, 3)))[0]
    R = jnp.array(np.einsum("wNc,wdc->wNd", R0[idx], Q).reshape(a.ngroup, a.nw, N, 3))
else:
    R = 6.0 * jax.random.normal(k, (a.ngroup, a.nw, N, 3)) / alpha
m, chi = chunked(_trial, R)
lp = 2 * (m + 0.5 * jnp.log(jnp.sum(chi * chi, -1)))
eps = 0.3 / alpha
for it in range(a.ntherm):
    key, k = jax.random.split(key)
    R, lp, acc = metro(R, lp, k, eps)
    if it % 50 == 49 and it < a.ntherm // 2:
        eps *= math.exp(float(acc) - 0.5)
R = R - jnp.mean(R, -2, keepdims=True)
m, chi = chunked(_trial, R)
S = chi / jnp.linalg.norm(chi, axis=-1, keepdims=True)
logP = -logpsi(R, S)
t_vmc = time.time() - t0
E0, s0 = jax.jit(measure)(R, S, logP)
Es, sgs = [np.array(E0)[:, None]], [np.array(s0)[:, None]]
carry = (R, S, logP)
for b in range(a.nstep // a.resample):
    key, k = jax.random.split(key)
    carry, E, sg = block(carry, k)
    Es.append(np.array(E))
    sgs.append(np.array(sg))
    if b % 20 == 0:
        print(f"  tau {(b + 1) * a.resample * a.dtau:7.1f}  E {np.mean(E[:, -1]):+.6f}  sign {np.mean(sg[:, -1]):.3f}  "
              f"t {time.time() - t0:.0f}s", flush=True)
E = np.concatenate(Es, 1)
sg = np.concatenate(sgs, 1)
tau = np.arange(E.shape[1]) * a.dtau
np.savez(a.out, E=E, sign=sg, tau=tau, args=str(vars(a)), E_svm=float(T["E_svm"]), K=int(T["K"]), alpha=alpha)
late = tau >= tau[-1] / 2
pg = E[:, late].mean(1)
print(f"VMC E(0) = {E[:, 0].mean():.7f} +- {E[:, 0].std(ddof=1) / math.sqrt(a.ngroup):.7f} (E_svm {float(T['E_svm']):.7f}); "
      f"E(tau >= {tau[-1] / 2:g}) = {pg.mean():.7f} +- {pg.std(ddof=1) / math.sqrt(a.ngroup):.7f}; sign {sg[:, -1].mean():.3f}; "
      f"eps {eps:.2f}; t = {t_vmc:.0f}s + {time.time() - t0 - t_vmc:.0f}s")
