import numpy as np, time, svm as S, gens
for name in ['tetra','6b']:
    sy = S.System(name)
    rng = np.random.default_rng(0)
    g = gens.generic(sy, 1, 30)
    class M: pass
    mm = M(); mm.rng = rng
    els = [g(mm) for _ in range(6)]
    As = np.array([e[0] for e in els]); Us = np.array([e[1] for e in els])
    t=time.time(); Sm, Hm = S.full_matrices(sy, As, Us); 
    print(name, 'nP', sy.nP, 'D', sy.D, 'asym S', np.abs(Sm-Sm.T).max(), 'asym H', np.abs(Hm-Hm.T).max(), 'eigS', np.linalg.eigvalsh(Sm).round(5), 't', time.time()-t)
    # timing for a row with K=256
    As2 = np.repeat(As, 43, 0)[:256]; Us2 = np.repeat(Us,43,0)[:256]; ld = np.array([np.linalg.slogdet(A)[1] for A in As2])
    S.row(sy, As2, ld, Us2, As[0], Us[0]); t=time.time()
    for _ in range(3): S.row(sy, As2, ld, Us2, As[1], Us[1])
    print('row K=256 time', (time.time()-t)/3)
