"""High-statistics Metropolis samples of |Psi_SVM|^2 on GPU (or CPU), from a full-vector trial export
(svm_trial.py ... full).  Psi(R) is the whole (colour singlets) x (spin) vector.  Saves per sample the lab
positions R and Psi, for analysis on the machine that built the basis (structure2.py).
Walkers start from sample.py output (randomly rotated); each walker is an independent chain, so errors can be
computed over walkers.
usage: python gpu_sample.py trial_full.npz init_samples.npz out.npz [--nw 16384 --ntherm 400 --nsave 30 --every 20]"""
import argparse
import math
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
ap = argparse.ArgumentParser()
ap.add_argument("trial")
ap.add_argument("init")
ap.add_argument("out")
ap.add_argument("--nw", type=int, default=16384)
ap.add_argument("--chunk", type=int, default=2048)
ap.add_argument("--ntherm", type=int, default=400)
ap.add_argument("--nsave", type=int, default=30)
ap.add_argument("--every", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

T = np.load(a.trial)
A, V, J = jnp.array(T["A"]), jnp.array(T["vfull"]), jnp.array(T["J"])
N = J.shape[1]


def _psi(R):
    x = jnp.einsum("aN,wNc->wac", J, R)
    G = jnp.einsum("wac,wbc->wab", x, x).reshape(R.shape[0], -1)
    q = -0.5 * G @ A.reshape(A.shape[0], -1).T
    m = jnp.max(q, -1)
    return m, jnp.exp(q - m[:, None]) @ V


def psi(R):
    out = jax.lax.map(_psi, R.reshape(-1, a.chunk, N, 3))
    return out[0].reshape(-1), out[1].reshape(-1, V.shape[1])


@jax.jit
def logp(R):
    m, v = psi(R)
    return 2 * m + jnp.log(jnp.sum(v * v, -1))


TRIS = jnp.array([list(t) for t in __import__("itertools").combinations(range(N), N // 2)]) if N == 6 else None


@jax.jit
def cluster_move(R, lp, key, epsc):
    """rigidly shift the quarks of one randomly chosen triplet (symmetric proposal, any partition)."""
    k1, k2, k3 = jax.random.split(key, 3)
    pick = jax.random.randint(k1, (R.shape[0],), 0, TRIS.shape[0])
    mask = jnp.zeros((R.shape[0], N)).at[jnp.arange(R.shape[0])[:, None], TRIS[pick]].set(1.0)
    Rn = R + mask[..., None] * (epsc * jax.random.normal(k2, (R.shape[0], 1, 3)))
    ln = logp(Rn)
    acc = jnp.log(jax.random.uniform(k3, lp.shape)) < ln - lp
    return jnp.where(acc[:, None, None], Rn, R), jnp.where(acc, ln, lp), jnp.mean(acc)


@jax.jit
def sweep(R, lp, key, eps):
    k1, k2 = jax.random.split(key)
    Rn = R + eps * jax.random.normal(k1, R.shape)
    ln = logp(Rn)
    acc = jnp.log(jax.random.uniform(k2, lp.shape)) < ln - lp
    return jnp.where(acc[:, None, None], Rn, R), jnp.where(acc, ln, lp), jnp.mean(acc)


rng = np.random.default_rng(a.seed)
R0 = np.load(a.init)["R"]
R0 = R0 - R0.mean(1, keepdims=True)
idx = rng.integers(0, len(R0), a.nw)
Q = np.linalg.qr(rng.normal(size=(a.nw, 3, 3)))[0]
R = jnp.array(np.einsum("wNc,wdc->wNd", R0[idx], Q))
lp = logp(R)
key = jax.random.PRNGKey(a.seed)
eps = float(np.sqrt(np.mean(R0 ** 2))) * 0.15
t0 = time.time()
epsc = 2.0 * eps
for it in range(a.ntherm):
    key, k, kc = jax.random.split(key, 3)
    R, lp, acc = sweep(R, lp, k, eps)
    if TRIS is not None:
        R, lp, accc = cluster_move(R, lp, kc, epsc)
    if it % 25 == 24 and it < a.ntherm * 3 // 4:
        eps *= math.exp(float(acc) - 0.5)
        if TRIS is not None:
            epsc *= math.exp(float(accc) - 0.3)
    if it % 250 == 249:
        print(f"  therm {it + 1}: eps {eps:.3f} acc {float(acc):.2f} cluster eps {epsc:.3f} acc {float(accc) if TRIS is not None else 0:.2f}", flush=True)
print(f"thermalised {a.ntherm} sweeps in {time.time() - t0:.0f}s, eps {eps:.3f}, acceptance {float(acc):.2f}", flush=True)
Rs, Ps, accs = [], [], []
for s in range(a.nsave):
    for it in range(a.every):
        key, k, kc = jax.random.split(key, 3)
        R, lp, acc = sweep(R, lp, k, eps)
        if TRIS is not None:
            R, lp, _ = cluster_move(R, lp, kc, epsc)
        accs.append(float(acc))
    m, v = jax.jit(psi)(R)
    Rs.append(np.array(R, np.float32))
    Ps.append(np.array(v / jnp.linalg.norm(v, axis=-1, keepdims=True), np.float32))
    print(f"  save {s + 1}/{a.nsave}  t {time.time() - t0:.0f}s", flush=True)
Rs, Ps = np.stack(Rs, 1), np.stack(Ps, 1)            # (walker, save, ...)
np.savez(a.out, R=Rs, psi=Ps, eps=eps, acc=np.mean(accs), every=a.every, alpha=float(T["alpha"]), K=int(T["K"]))
print(f"saved {Rs.shape[0]} walkers x {Rs.shape[1]} saves, acceptance {np.mean(accs):.2f}, t {time.time() - t0:.0f}s")
