"""Candidate generators for the stochastic basis growth."""
import numpy as np


def loguni(rng, lo, hi, size=None):
    return np.exp(rng.uniform(np.log(lo), np.log(hi), size))


def generic(sy, bmin, bmax, colour="random"):
    """A = sum_pairs w w^T / b^2, b log-uniform; internal vector random or fixed."""
    def gen(svm):
        rng = svm.rng
        b = loguni(rng, bmin, bmax, sy.np)
        A = sy.A_from_pairs(1 / b ** 2)
        return A, internal(sy, rng, colour)
    return gen


def internal(sy, rng, colour):
    if sy.D == 1:
        return np.ones(1)
    if isinstance(colour, np.ndarray) and colour.size == sy.D:
        return colour
    if isinstance(colour, np.ndarray):          # colour vector, random spin
        s = rng.normal(size=sy.ds)
        u = np.kron(colour, s / np.linalg.norm(s))
        return u
    u = rng.normal(size=sy.D)
    return u / np.linalg.norm(u)


def product(sy, blocks, cluster_bases, relrange, inter=None, colour=None, pcol=0.5):
    """Two-cluster candidate: A = blockdiag(A_c1, A_c2, a_rel) in the cluster Jacobi set.
    blocks: list of index lists of Jacobi coords for cluster 1, cluster 2, relative.
    cluster_bases: callable(rng) -> cluster A (from an optimised cluster basis).
    inter: optional (bmin, bmax) for extra random correlations on all pairs (distortion)."""
    def gen(svm):
        rng = svm.rng
        A = np.zeros((sy.n, sy.n))
        for blk in blocks[:2]:
            A[np.ix_(blk, blk)] = cluster_bases(rng)
        b = loguni(rng, *relrange)
        A[blocks[2][0], blocks[2][0]] = 1 / b ** 2
        if inter is not None and rng.uniform() < 0.5:
            bb = loguni(rng, inter[0], inter[1], sy.np)
            mask = rng.uniform(size=sy.np) < 0.3
            A = A + sy.A_from_pairs(mask / bb ** 2)
        if colour is not None and rng.uniform() < pcol:
            u = internal(sy, rng, colour)
        else:
            u = internal(sy, rng, "random")
        return A, u
    return gen


def mixture(gens, probs):
    probs = np.array(probs, float) / np.sum(probs)

    def gen(svm):
        k = svm.rng.choice(len(gens), p=probs)
        return gens[k](svm)
    return gen


def from_basis(As, weights, jitter=0.15):
    """Sample a cluster A from an optimised basis, weight ~ |c_k| sqrt(S_kk), with a random rescale."""
    p = np.abs(weights) / np.abs(weights).sum()

    def f(rng):
        k = rng.choice(len(As), p=p)
        return As[k] * np.exp(rng.normal() * jitter)
    return f
