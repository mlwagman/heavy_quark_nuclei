"""Grow + refine an SVM basis for bbb or meson; save basis and history."""
import sys, time, math, json, numpy as np, argparse
import svm as S, gens
ap = argparse.ArgumentParser()
ap.add_argument('--sys', default='bbb'); ap.add_argument('--order', default='NLO')
ap.add_argument('--K', type=int, default=150); ap.add_argument('--ncand', type=int, default=20)
ap.add_argument('--bmin', type=float, default=0.01); ap.add_argument('--bmax', type=float, default=300)
ap.add_argument('--nref', type=int, default=3); ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--out', required=True); ap.add_argument('--mufac', type=float, default=1.0); ap.add_argument('--alpha', type=float, default=0.227325); ap.add_argument('--nf', type=int, default=4)
ap.add_argument('--resume', default=''); ap.add_argument('--fo', type=int, default=1)
a = ap.parse_args()
sy = S.System(a.sys, alpha=a.alpha, order=a.order, mufac=a.mufac, nf=a.nf)
m = S.SVM(sy, gens.generic(sy, a.bmin, a.bmax), np.random.default_rng(a.seed), ncand=a.ncand)
t = time.time()
if a.resume:
    m.load(a.resume)
step = 25
while m.K < a.K and not m.stalled:
    m.grow(min(step, a.K - m.K))
    print(f'K={m.K} E0={m.E[0]:.10f}  t={time.time()-t:.0f}s', flush=True)
for it in range(a.nref):
    n = m.refine(range(m.K))
    print(f'refine {it}: replaced {n}, K={m.K} E0={m.E[0]:.10f} t={time.time()-t:.0f}s', flush=True)
m.save(a.out)
if a.fo:
    E0, o = S.first_order(sy, m)
    print('E0', E0); print(json.dumps(o))
    json.dump(dict(E0=E0, fo=o, K=m.K), open(a.out.replace('.npz', '_fo.json'), 'w'))
