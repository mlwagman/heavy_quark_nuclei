"""SVM for mixed-flavour fully heavy dibaryons at LO: nb quarks of mass 1 and 6 - nb of mass rho.

Quarks 0..nb-1 have mass 1, the others mass rho; the wavefunction is antisymmetrised within each flavour only.
The Hamiltonian does not act on spin, so the spin enters only through the spin of each flavour block (sb, sc),
which fixes the permutation symmetry the colour-space wavefunction must have.
Threshold: lowest pair of baryons, min_k E(k) + E(nb - k), with E(k) the baryon with k quarks of mass 1
(3-body SVMs, computed here).  Candidates: products of two baryons for every grouping of the six quarks into
two triplets (cluster functions from the 3-body bases of the right flavour content, relabelled), plus random
pair correlations.
usage: python flavour.py --nb 3 --rho 0.38 --sb 1.5 --sc 1.5 --out out/fl_3_0.38.npz"""
import argparse
import itertools
import json
import os
import time

import numpy as np

import svm as S
import gens

ap = argparse.ArgumentParser()
ap.add_argument("--nb", type=int, required=True)
ap.add_argument("--rho", type=float, required=True)
ap.add_argument("--sb", type=float, required=True)
ap.add_argument("--sc", type=float, required=True)
ap.add_argument("--alpha", type=float, default=0.3)
ap.add_argument("--K", type=int, default=1500)
ap.add_argument("--K3", type=int, default=200)
ap.add_argument("--ncand", type=int, default=8)
ap.add_argument("--step", type=int, default=25)
ap.add_argument("--refine_every", type=int, default=250)
ap.add_argument("--refine_frac", type=float, default=0.15)
ap.add_argument("--probs", type=float, nargs=3, default=[0.55, 0.25, 0.20])
ap.add_argument("--rel", type=float, nargs=2, default=[1.0, 400.0])
ap.add_argument("--inter", type=float, nargs=2, default=[2.0, 60.0])
ap.add_argument("--gen", type=float, nargs=2, default=[0.5, 60.0])
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--spin0", type=int, default=0, help="couple the two flavour spins to total S = 0 (for hybrid.py)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
nb, rho = a.nb, a.rho
mass = np.array([1.0] * nb + [rho] * (6 - nb))
t0 = time.time()
logf = a.out.replace(".npz", ".log")


def log(msg):
    with open(logf, "a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)


# ------------------------------------------------------------------ baryons
def baryon(k):
    """Baryon with k quarks of mass 1 and 3 - k of mass rho; the identical pair is put first."""
    if k in (0, 3):
        ms, grp, gsp = [1.0 if k == 3 else rho] * 3, [[0, 1, 2]], [(3, 1.5)]
    else:
        mp, ms_ = (1.0, rho) if k == 2 else (rho, 1.0)
        ms, grp, gsp = [mp, mp, ms_], [[0, 1]], [(2, 1.0), (1, 0.5)]
    sy = S.System("bbb", alpha=a.alpha, order="LO", masses=ms, groups=grp, gspins=gsp)
    f3 = a.out.replace(".npz", f"_b{k}.npz")
    m = S.SVM(sy, gens.generic(sy, 0.05, 300), np.random.default_rng(100 + k), ncand=20)
    if os.path.exists(f3):
        m.load(f3)
    else:
        while m.K < a.K3 and not m.stalled:
            m.grow(25)
        for _ in range(2):
            m.refine(range(m.K))
        m.save(f3)
    E, c = m.ground()
    return E, gens.from_basis(np.array(m.As), c * np.sqrt(np.diag(m.S)))


ks = range(max(0, nb - 3), min(3, nb) + 1)
bar = {k: baryon(k) for k in ks}
thr = {k: bar[k][0] + bar[nb - k][0] for k in ks}
kthr = min(thr, key=thr.get)
Ethr = thr[kthr]
log(f"# nb={nb} rho={rho} (sb,sc)=({a.sb},{a.sc}) baryons " + " ".join(f"E{k}={bar[k][0]:.10f}" for k in ks)
    + f"  thresholds {json.dumps({k: round(v, 10) for k, v in thr.items()})}  lowest k={kthr}  args {json.dumps(vars(a))}")

# ------------------------------------------------------------------ six quarks
groups = [g for g in ([list(range(nb)), list(range(nb, 6))]) if len(g) > 1]
gsp = [(n, s) for n, s in ((nb, a.sb), (6 - nb, a.sc)) if n > 0]
sy = S.System("6b", alpha=a.alpha, order="LO", masses=mass, groups=groups, gspins=gsp, spin0=bool(a.spin0))
u11 = sy.colour_vec("1x1")
Jp = np.linalg.pinv(sy.J)
parts = [tri for tri in itertools.combinations(range(6), 3)]


def relabel(p):
    Pi = np.zeros((6, 6))
    Pi[np.arange(6), p] = 1
    T = sy.J @ Pi @ Jp
    Pc = sy.Bc.T @ S.G.perm_matrix(np.array(p), 6, 3) @ sy.Bc
    return T, Pc


def order(tri):
    """Triplet ordered with its identical pair first (the layout of the 3-body bases)."""
    b = [i for i in tri if i < nb]
    c = [i for i in tri if i >= nb]
    return (b + c) if len(b) >= 2 else (c + b)


REL = {}
for tri in parts:
    rest = tuple(i for i in range(6) if i not in tri)
    p = tuple(order(tri)) + tuple(order(rest))
    REL[tri] = (p, sum(i < nb for i in tri), sum(i < nb for i in rest)) + relabel(p)


def pair_product(inter):
    def gen(svm):
        rng = svm.rng
        tri = parts[rng.integers(len(parts))]
        p, k1, k2, T, Pc = REL[tri]
        A = np.zeros((5, 5))
        A[np.ix_([0, 1], [0, 1])] = bar[k1][1](rng)
        A[np.ix_([2, 3], [2, 3])] = bar[k2][1](rng)
        A[4, 4] = 1 / gens.loguni(rng, *a.rel) ** 2
        if inter is not None and rng.uniform() < 0.5:
            bb = gens.loguni(rng, inter[0], inter[1], sy.np)
            A = A + sy.A_from_pairs((rng.uniform(size=sy.np) < 0.3) / bb ** 2)
        u = u11 if rng.uniform() < 0.6 else gens.internal(sy, rng, "random")
        return T.T @ A @ T, Pc @ u
    return gen


gen = gens.mixture([pair_product(None), pair_product(a.inter), gens.generic(sy, *a.gen)], a.probs)
m = S.SVM(sy, gen, np.random.default_rng(a.seed), ncand=a.ncand)
if os.path.exists(a.out):
    m.load(a.out)
    m.rng = np.random.default_rng(a.seed + m.K)
    if os.environ.get("SVM_BC"):      # basis made on another machine: map its colour vectors into this machine's basis
        Cv = sy.Bc.T @ np.load(os.environ["SVM_BC"])["Bc"]
        m.Us = [u @ Cv.T for u in m.Us]
        log(f"# resumed at K={m.K} with colour vectors mapped from {os.environ['SVM_BC']}")
np.savez(a.out.replace(".npz", "_Bc.npz"), Bc=sy.Bc)    # colour basis of the vectors saved from here on
last_ref = m.K
while m.K < a.K and not m.stalled:
    m.grow(min(a.step, a.K - m.K))
    log(f"K={m.K:5d} E0={m.E[0]:.10f} Delta={m.E[0] - Ethr:+.3e} ratio={100 * (Ethr - m.E[0]) / abs(Ethr):+.4f}% t={time.time() - t0:.0f}s")
    if m.K - last_ref >= a.refine_every:
        idx = m.rng.choice(m.K, int(a.refine_frac * m.K), replace=False)
        n = m.refine(sorted(idx, reverse=True))
        log(f"  refine: replaced {n}/{len(idx)} E0={m.E[0]:.10f} Delta={m.E[0] - Ethr:+.3e} t={time.time() - t0:.0f}s")
        last_ref = m.K
    m.save(a.out)
m.save(a.out)
json.dump(dict(nb=nb, rho=rho, sb=a.sb, sc=a.sc, alpha=a.alpha, K=m.K, E0=float(m.E[0]), Ethr=float(Ethr), kthr=int(kthr),
               baryons={int(k): float(bar[k][0]) for k in ks}, thresholds={int(k): float(v) for k, v in thr.items()},
               ratio_pct=float(100 * (Ethr - m.E[0]) / abs(Ethr))), open(a.out.replace(".npz", ".json"), "w"), indent=1)
