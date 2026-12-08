"""SVM for 6b (vs 2 Omega_bbb) or tetra (vs 2 eta_b).
Candidates: (i) cluster products blockdiag(A_c1, A_c2, a_rel) with A_c drawn from the optimised
cluster basis (wide a_rel reproduces the two-hadron threshold), (ii) the same with random extra
inter-cluster correlations, (iii) fully random pair correlations (compact / hidden-colour).
Internal colour(-spin) vector: the cluster-product singlet or a random vector in the full singlet space."""
import argparse
import json
import os
import time

import numpy as np

import svm as S
import gens

ap = argparse.ArgumentParser()
ap.add_argument("--sys", default="6b")
ap.add_argument("--order", default="NLO")
ap.add_argument("--cluster", required=True, help="cluster basis npz (bbb or eta)")
ap.add_argument("--K", type=int, default=300)
ap.add_argument("--ncand", type=int, default=8)
ap.add_argument("--step", type=int, default=25)
ap.add_argument("--refine_every", type=int, default=100)
ap.add_argument("--refine_frac", type=float, default=0.25)
ap.add_argument("--probs", type=float, nargs=3, default=[0.55, 0.25, 0.20])
ap.add_argument("--rel", type=float, nargs=2, default=[1.0, 400.0])
ap.add_argument("--inter", type=float, nargs=2, default=[2.0, 60.0])
ap.add_argument("--gen", type=float, nargs=2, default=[0.5, 60.0])
ap.add_argument("--mufac", type=float, default=1.0)
ap.add_argument("--alpha", type=float, default=0.227325)
ap.add_argument("--nf", type=int, default=4)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", required=True)
ap.add_argument("--resume", type=int, default=1)
a = ap.parse_args()

sy = S.System(a.sys, alpha=a.alpha, order=a.order, mufac=a.mufac, nf=a.nf)
csys = {"6b": "bbb", "tetra": "eta"}[a.sys]
cy = S.System(csys, alpha=a.alpha, order=a.order, mufac=a.mufac, nf=a.nf)
cm = S.SVM(cy, None, None)
cm.load(a.cluster)
Ethr, cvec = cm.ground()
Ethr2 = 2 * Ethr
wts = cvec * np.sqrt(np.diag(cm.S))
cl = gens.from_basis(np.array(cm.As), wts)
if a.sys == "6b":
    blocks = [[0, 1], [2, 3], [4]]
    u_prod = sy.colour_vec("1x1")
else:
    blocks = [[0], [1], [2]]
    sprod = sy.chis @ S.G.spin_vector(4, "tetra")  # (q0 qbar1)_0 (q2 qbar3)_0 in the spin basis
    u_prod = np.kron(sy.colour_vec("1x1"), sprod)
gen = gens.mixture([gens.product(sy, blocks, cl, a.rel, None, u_prod, 0.6),
                    gens.product(sy, blocks, cl, a.rel, a.inter, u_prod, 0.4),
                    gens.generic(sy, a.gen[0], a.gen[1])], a.probs)

m = S.SVM(sy, gen, np.random.default_rng(a.seed), ncand=a.ncand)
logf = a.out.replace(".npz", ".log")
if a.resume and os.path.exists(a.out):
    m.load(a.out)
    m.rng = np.random.default_rng(a.seed + m.K)
t0 = time.time()


def log(msg):
    with open(logf, "a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)


log(f"# {a.sys} {a.order} threshold 2E = {Ethr2:.10f}  args {json.dumps(vars(a))}")
last_ref = m.K
while m.K < a.K and not m.stalled:
    m.grow(min(a.step, a.K - m.K))
    log(f"K={m.K:5d} E0={m.E[0]:.10f} Delta={m.E[0]-Ethr2:+.3e} ({(m.E[0]-Ethr2)*S.MB:+.3f} MeV) t={time.time()-t0:.0f}s")
    if m.K - last_ref >= a.refine_every:
        idx = m.rng.choice(m.K, int(a.refine_frac * m.K), replace=False)
        n = m.refine(sorted(idx, reverse=True))
        log(f"  refine: replaced {n}/{len(idx)} E0={m.E[0]:.10f} Delta={m.E[0]-Ethr2:+.3e} t={time.time()-t0:.0f}s")
        last_ref = m.K
    m.save(a.out)
m.save(a.out)
