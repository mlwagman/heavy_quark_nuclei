"""Recompute H0 for a different static potential (order / mu) in an existing basis; save as a new basis
file (variational in that basis; can be grown further with run_multi/run_small --resume)."""
import sys, time, numpy as np, svm as S
f, sysn, order, mufac, out = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
sy = S.System(sysn, order=order, mufac=mufac)
d = np.load(f)
t = time.time()
Sm, Hm = S.full_matrices(sy, d["As"], d["Us"])
E, V = S.canon(Sm, Hm)
print(f"{sysn} {order} mufac={mufac} K={len(d['As'])} E0={E[0]:.10f}  (S reproduced: {np.abs(Sm-d['S']).max():.1e})  t={time.time()-t:.0f}s")
np.savez(out, As=d["As"], Us=d["Us"], S=Sm, H=Hm, hist=np.array([(len(d['As']), E[0])]))
