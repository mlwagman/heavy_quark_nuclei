"""Frozen-cluster adiabatic potential on an R grid (one process per R): python grid2.py system polyset N nproc [seed] [R...]"""
import numpy as np, sys, os, time
from multiprocessing import Pool
from frozen2 import run

OUT = 'grid_out2'


def job(args):
    system, polyset, R, N, npoly, seed = args
    fn = f'{OUT}/{system}_{polyset}_R{R:06.2f}_s{seed}.npz'
    if os.path.exists(fn):
        return fn
    t0 = time.time()
    acc, batches = run(system, R, N, npoly=npoly, kappa=0.7, seed=seed, polyset=polyset)
    bt = {k: np.array([b[k] for b in batches]) for k in batches[0]}
    np.savez(fn, R=R, N=N, **acc, **{'batch_' + k: v for k, v in bt.items()})
    print(system, polyset, R, 'done %.0fs' % (time.time() - t0), flush=True)
    return fn


if __name__ == '__main__':
    system, polyset = sys.argv[1], sys.argv[2]
    N = int(float(sys.argv[3]))
    nproc = int(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    Rs = [float(x) for x in sys.argv[6:]] or [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.5, 4, 4.5,
                                              5, 5.5, 6, 7, 8, 9, 10, 12, 15, 20]
    os.makedirs(OUT, exist_ok=True)
    with Pool(nproc) as p:
        list(p.imap_unordered(job, [(system, polyset, float(R), N, 4, seed) for R in Rs]))
