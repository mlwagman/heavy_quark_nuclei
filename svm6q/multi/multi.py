"""SVM for fully heavy tetraquarks and pentaquarks of one or two flavours at LO, against the lowest two-hadron threshold.

tetra: q0 qbar1 q2 qbar3, two mesons (slots 0,1) and (2,3).
penta: q0 q1 q2 q3 qbar4, baryon (slots 0,1,2) and meson (slots 3,4).
Masses per particle (heavy = 1), identical-particle groups and the spin of each flavour block are given explicitly.
The Hamiltonian does not act on spin, so the spin enters only through the permutation symmetry it imposes.
Threshold: lowest over the groupings of the particles into two colour-singlet hadrons, with baryons from 3-body SVMs
and mesons exact (E = -mu (C_F alpha)^2 / 2).  Candidates: products of the two hadrons' bases for every grouping
(relabelled), the same with extra random correlations, and random pair correlations.
usage: python multi.py --sys penta --masses 1 1 1 1 1 --groups 0,1,2,3 --gspins 4,1 1,0.5 --out out/p.npz"""
import argparse
import itertools
import json
import math
import os
import time

import numpy as np

import svm as S
import gens

ap = argparse.ArgumentParser()
ap.add_argument("--sys", required=True, choices=["tetra", "penta"])
ap.add_argument("--masses", type=float, nargs="+", required=True)
ap.add_argument("--groups", nargs="*", default=[], help="identical sets, e.g. 0,2 1,3")
ap.add_argument("--gspins", nargs="*", default=None, help="consecutive flavour blocks n,S (penta); tetra: full S=0")
ap.add_argument("--spin1", type=int, default=0, help="tetra: a single S=0 spin vector (no identical pairs)")
ap.add_argument("--alpha", type=float, default=0.3)
ap.add_argument("--K", type=int, default=1500)
ap.add_argument("--K3", type=int, default=200)
ap.add_argument("--ncand", type=int, default=8)
ap.add_argument("--step", type=int, default=25)
ap.add_argument("--refine_every", type=int, default=250)
ap.add_argument("--refine_frac", type=float, default=0.15)
ap.add_argument("--probs", type=float, nargs=3, default=[0.55, 0.25, 0.20])
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", required=True)
a = ap.parse_args()
N = {"tetra": 4, "penta": 5}[a.sys]
mass = np.array(a.masses, float)
assert len(mass) == N
groups = [[int(i) for i in g.split(",")] for g in a.groups]
anti = S.G.SYSTEMS[a.sys][1]
CFa = 4 / 3 * a.alpha
mlight = mass.min()
sc = max(1.0, 1 / mlight)                         # light hadrons are larger: stretch the upper length scales
REL, INTER, GEN = (1.0, 400.0 * sc), (2.0, 60.0 * sc), (0.5, 60.0 * sc)
t0 = time.time()
logf = a.out.replace(".npz", ".log")


def log(msg):
    with open(logf, "a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)


def ident(i, j):
    return any(i in g and j in g for g in groups) or i == j


# ------------------------------------------------------------------ hadrons
def meson(mq, mqb):
    """Meson basis (2-body SVM) and its exact energy."""
    sy = S.System("eta", alpha=a.alpha, order="LO", masses=[mq, mqb])
    m = S.SVM(sy, gens.generic(sy, 0.02, 80 * sc), np.random.default_rng(7), ncand=20)
    while m.K < 40 and not m.stalled:
        m.grow(10)
    E, c = m.ground()
    mu = mq * mqb / (mq + mqb)
    return -mu * CFa ** 2 / 2, gens.from_basis(np.array(m.As), c * np.sqrt(np.diag(m.S))), E


BAR = {}


def baryon(ms):
    """Baryon with masses ms in the layout of its basis (identical pair first)."""
    key = tuple(ms)
    if key in BAR:
        return BAR[key]
    if ms[0] == ms[1] == ms[2]:
        grp, gsp = [[0, 1, 2]], [(3, 1.5)]
    else:
        assert ms[0] == ms[1], ms
        grp, gsp = [[0, 1]], [(2, 1.0), (1, 0.5)]
    sy = S.System("bbb", alpha=a.alpha, order="LO", masses=list(ms), groups=grp, gspins=gsp)
    f3 = a.out.replace(".npz", "_b" + "_".join(f"{x:g}" for x in ms) + ".npz")
    m = S.SVM(sy, gens.generic(sy, 0.05, 300 * sc), np.random.default_rng(100), ncand=20)
    if os.path.exists(f3):
        m.load(f3)
    else:
        while m.K < a.K3 and not m.stalled:
            m.grow(25)
        for _ in range(2):
            m.refine(range(m.K))
        m.save(f3)
    E, c = m.ground()
    BAR[key] = (E, gens.from_basis(np.array(m.As), c * np.sqrt(np.diag(m.S))))
    return BAR[key]


# groupings: particle in each canonical slot
quarks = [i for i in range(N) if not anti[i]]
if a.sys == "tetra":
    raw = [(0, 1, 2, 3), (0, 3, 2, 1)]
else:
    raw = []
    for j in quarks:
        tri = [i for i in quarks if i != j]
        # baryon slots: identical pair first, odd one last
        tri.sort(key=lambda i: (sum(ident(i, k) for k in tri) < 2, i))
        raw.append(tuple(tri) + (j, 4))
GRP = []
for p in raw:
    if a.sys == "tetra":
        h1 = ("m",) + meson(mass[p[0]], mass[p[1]])
        h2 = ("m",) + meson(mass[p[2]], mass[p[3]])
    else:
        h1 = ("b",) + baryon([mass[i] for i in p[:3]])
        h2 = ("m",) + meson(mass[p[3]], mass[p[4]])
    GRP.append((p, h1, h2, h1[1] + h2[1]))
Ethr = min(g[3] for g in GRP)
log(f"# {a.sys} masses {list(mass)} groups {groups} thresholds "
    + " ".join(f"{''.join(map(str, g[0]))}:{g[3]:.10f}" for g in GRP) + f"  args {json.dumps(vars(a))}")
for g in GRP:
    for h in (g[1], g[2]):
        if h[0] == "m":
            log(f"#   meson basis E={h[3]:.10f} exact {h[1]:.10f}")

# ------------------------------------------------------------------ the multiquark system
kw = dict(alpha=a.alpha, order="LO", masses=mass, groups=groups)
if a.sys == "penta":
    kw["gspins"] = [tuple(float(x) for x in s.split(",")) for s in a.gspins]
    kw["gspins"] = [(int(n), s) for n, s in kw["gspins"]]
elif a.spin1:
    kw["chis"] = S.G.spin_vector(4, "tetra")[None, :]
sy = S.System(a.sys, **kw)
u11 = sy.colour_vec("1x1")
Jp = np.linalg.pinv(sy.J)
blocks = {"tetra": ([0], [1], 2), "penta": ([0, 1], [2], 3)}[a.sys]


def relabel(p):
    Pi = np.zeros((N, N))
    Pi[np.arange(N), p] = 1
    T = sy.J @ Pi @ Jp
    Pc = sy.Bc.T @ S.G.perm_matrix(np.array(p), N, 3) @ sy.Bc
    return T, Pc


RL = [relabel(g[0]) for g in GRP]


def pair_product(inter):
    def gen(svm):
        rng = svm.rng
        k = rng.integers(len(GRP))
        _, h1, h2, _ = GRP[k]
        T, Pc = RL[k]
        A = np.zeros((sy.n, sy.n))
        b1, b2, r = blocks
        A[np.ix_(b1, b1)] = h1[2](rng)
        A[np.ix_(b2, b2)] = h2[2](rng)
        A[r, r] = 1 / gens.loguni(rng, *REL) ** 2
        if inter is not None and rng.uniform() < 0.5:
            bb = gens.loguni(rng, inter[0], inter[1], sy.np)
            A = A + sy.A_from_pairs((rng.uniform(size=sy.np) < 0.3) / bb ** 2)
        if rng.uniform() < 0.6:
            u = gens.internal(sy, rng, Pc @ u11)
        else:
            u = gens.internal(sy, rng, "random")
        return T.T @ A @ T, u
    return gen


gen = gens.mixture([pair_product(None), pair_product(INTER), gens.generic(sy, *GEN)], a.probs)
m = S.SVM(sy, gen, np.random.default_rng(a.seed), ncand=a.ncand)
if os.path.exists(a.out):
    m.load(a.out)
    m.rng = np.random.default_rng(a.seed + m.K)
np.savez(a.out.replace(".npz", "_Bc.npz"), Bc=sy.Bc)
last_ref = m.K
while m.K < a.K and not m.stalled:
    try:
        m.grow(min(a.step, a.K - m.K))
    except RuntimeError as e:        # near-dependent candidate: bordered update off by roundoff, redo the eigenproblem
        m.E, m.V = S.canon(m.S, m.H)
        log(f"  {e}; canonical re-diagonalisation E0={m.E[0]:.10f}")
    log(f"K={m.K:5d} E0={m.E[0]:.10f} Delta={m.E[0] - Ethr:+.3e} ratio={100 * (Ethr - m.E[0]) / abs(Ethr):+.4f}% "
        f"t={time.time() - t0:.0f}s")
    if m.K - last_ref >= a.refine_every:
        idx = m.rng.choice(m.K, int(a.refine_frac * m.K), replace=False)
        n = m.refine(sorted(idx, reverse=True))
        log(f"  refine: replaced {n}/{len(idx)} E0={m.E[0]:.10f} Delta={m.E[0] - Ethr:+.3e} t={time.time() - t0:.0f}s")
        last_ref = m.K
    m.save(a.out)
m.save(a.out)
json.dump(dict(sys=a.sys, masses=list(mass), groups=groups, gspins=a.gspins, alpha=a.alpha, K=m.K, E0=float(m.E[0]),
               Ethr=float(Ethr), thresholds={"".join(map(str, g[0])): float(g[3]) for g in GRP},
               ratio_pct=float(100 * (Ethr - m.E[0]) / abs(Ethr)), hist=m.hist[::25]),
          open(a.out.replace(".npz", ".json"), "w"), indent=1)
