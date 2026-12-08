import sys, time, math, numpy as np
import svm as S, gens
order = sys.argv[1]; spin = sys.argv[2] if len(sys.argv)>2 else 'eta'
sy = S.System(spin, order=order)
rng = np.random.default_rng(1)
m = S.SVM(sy, gens.generic(sy, 0.002, 300), rng, ncand=20)
t=time.time()
m.grow(int(sys.argv[3]) if len(sys.argv)>3 else 40)
[m.refine(range(m.K)) for _ in range(3)]
print(order, spin, 'K', m.K, 'E0 %.10f'%m.E[0], 'time %.1f'%(time.time()-t))
E0, o = S.first_order(sy, m)
print({k: round(v,9) for k,v in o.items()})
