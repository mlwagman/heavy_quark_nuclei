"""SVM for six identical quarks, colour singlet, S=0, full S6 antisymmetrisation."""
import sys, time, argparse
import numpy as np
from ecg import Basis, lowest_eig
from svm import SVM
import six
from six import geo, cs, X11, A_from_cluster

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--K', type=int, default=150)
ap.add_argument('--ntrial', type=int, default=10)
ap.add_argument('--pclus', type=float, default=0.7)
ap.add_argument('--p11', type=float, default=0.4)
ap.add_argument('--refine', type=int, default=0)
ap.add_argument('--pcross', type=float, default=0.5)
ap.add_argument('--puni', type=float, default=0.0)
ap.add_argument('--restart', type=str, default='')
ap.add_argument('--out', type=str, default='basis6')
ap.add_argument('--E3', type=str, default='basis3_s3_K200.npz')
args = ap.parse_args()

d3 = np.load(args.E3)
A3 = d3['A']; c3 = d3['coef']; S3 = d3['S']
w3 = np.abs(c3) * np.sqrt(np.diag(S3)); w3 /= w3.sum()
E3 = float(d3['E'])
print('E3 =', E3, ' 2E3 =', 2 * E3, flush=True)

pairsAB = [q for q, (i, j) in enumerate(geo.pairs) if i < 3 <= j]


def rand_X(rng):
    if rng.random() < args.p11:
        return X11.copy()
    X = rng.normal(size=(5, 5))
    return X / np.linalg.norm(X)


def gen(rng):
    if rng.random() < args.pclus:
        i, j = rng.choice(len(A3), 2, p=None if rng.random() < args.puni else w3)
        fa, fb = np.exp(rng.normal(0, 0.15, 2)) if rng.random() < 0.5 else (1.0, 1.0)
        bR = np.exp(rng.uniform(np.log(0.3), np.log(25.0)))
        Ay = np.zeros((5, 5))
        Ay[:2, :2] = A3[i] * fa; Ay[2:4, 2:4] = A3[j] * fb; Ay[4, 4] = 1 / bR ** 2
        A = A_from_cluster(Ay)
        if rng.random() < args.pcross:
            al = np.zeros(15)
            bx = np.exp(rng.uniform(np.log(1.0), np.log(30.0), 9))
            al[pairsAB] = 1 / bx ** 2
            A = A + geo.A_from_pairwidths(al)
    else:
        bw = np.exp(rng.uniform(np.log(0.05), np.log(12.0), 15))
        A = geo.A_from_pairwidths(1 / bw ** 2)
    return A, rand_X(rng)


b = Basis(geo, cs)
rng = np.random.default_rng(args.seed)
s = SVM(b, gen, rng, cut=1e-13, lin_tol=1e-10)
if args.restart:
    d = np.load(args.restart)
    for A, X in zip(d['A'], d['X']):
        b.add(A, X)
    s.H, s.S = d['H'], d['S']
    s.E = lowest_eig(s.H, s.S, 1e-13)[0]
    print('restart K', len(b.As), 'E', s.E, flush=True)


def save(tag=''):
    np.savez(f'{args.out}.npz', A=np.array(b.As), X=np.array(b.Xs), H=s.H, S=s.S, E=s.E, E3=E3)


t0 = time.time()
K0 = len(b.As)
while len(b.As) < args.K:
    s.add_one(args.ntrial)
    K = len(b.As)
    if K % 5 == 0:
        print(K, f"E6={s.E:.8f}  Delta={s.E-2*E3:+.6f}  {time.time()-t0:.0f}s", flush=True)
    if K % 25 == 0:
        save()
for c in range(args.refine):
    nimp = s.refine(args.ntrial)
    print('refine', c, f"E6={s.E:.8f}  Delta={s.E-2*E3:+.6f}  nimp={nimp}  {time.time()-t0:.0f}s", flush=True)
    save()
save()
print('done', len(b.As), s.E, flush=True)
