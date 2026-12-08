import numpy as np, sys, json
def blockerr(x, nb=20):
    n=len(x)//nb*nb; b=x[-n:].reshape(nb,-1).mean(1); return b.mean(), b.std(ddof=1)/np.sqrt(nb)
for f in sys.argv[1:]:
    d=np.load(f); E=d['E']; t=d['tau']; m=t>t[-1]*float(0.5)
    mu,er=blockerr(E[m]); a=json.loads(str(d['args']))
    print(f"{f}: E = {mu:.6f} +- {er:.6f}  (tau>{t[-1]/2:.0f}, sign {d['sign'][-1]:.3f})")
