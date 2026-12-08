"""Ground state of a saved SVM basis: E0, first-order m alpha^4 shifts, pair-distance distribution,
cluster-colour projector weight (and its value for two separated hadrons).
usage: python analyze.py basis.npz sys order [--fo 0/1] [--out json]"""
import argparse
import json
import math

import numpy as np

import svm as S
import gfmc_pnrqcd as G

ap = argparse.ArgumentParser()
ap.add_argument("basis")
ap.add_argument("sys")
ap.add_argument("--order", default="NLO")
ap.add_argument("--mufac", type=float, default=1.0)
ap.add_argument("--alpha", type=float, default=0.227325)
ap.add_argument("--nf", type=int, default=4)
ap.add_argument("--fo", type=int, default=1)
ap.add_argument("--rad", type=int, default=1)
ap.add_argument("--out", default=None)
a = ap.parse_args()

sy = S.System(a.sys, alpha=a.alpha, order=a.order, mufac=a.mufac, nf=a.nf)
m = S.SVM(sy, None, None)
m.load(a.basis)
E0, c = m.ground()
c = c / math.sqrt(c @ m.S @ c)
res = dict(sys=a.sys, order=a.order, K=m.K, E0=E0)
print(f"{a.sys} {a.order} K={m.K} E0={E0:.10f}")

if a.fo:
    o = S.full_matrices(sy, np.array(m.As), np.array(m.Us), which="fo", c=c)
    o["virial_check_kin+stat-E0"] = o["kin"] + o["stat"] - E0
    o["tensor"] = 0.0
    o["spin_orbit"] = 0.0
    o["colour_at_contact"] = o["darwin"] / (-math.pi * sy.alpha) / o["dsum"]   # <sum c delta>/<sum delta>
    o["colour_coulomb_avg"] = o["coul"] / sy.alpha / o["invr"]                 # <sum c/r>/<sum 1/r>
    o["sum_first_order"] = sum(o[k] for k in ["onem", "darwin", "ss", "ann", "p4", "oo"])
    res["fo"] = o
    print(json.dumps({k: round(v, 9) for k, v in o.items()}, indent=1))

if a.rad:
    N = sy.N
    clusters = {"6b": [(0, 1, 2), (3, 4, 5)], "tetra": [(0, 1), (2, 3)], "bbb": [(0, 1, 2)]}.get(a.sys, [tuple(range(N))])
    Qx = sy.Q0
    rgrid = np.linspace(0, 1500, 6001)
    r2, pr, w11 = S.radial(sy, np.array(m.As), np.array(m.Us), c, rgrid, Qx)
    Pr = 4 * np.pi * rgrid ** 2 * pr
    res["rms_pair"] = math.sqrt(r2 / sy.np)
    res["rgrid"] = rgrid.tolist()
    res["P_r"] = Pr.tolist()
    res["norm_P_r"] = float(np.trapezoid(Pr, rgrid))
    print(f"rms pair distance {res['rms_pair']:.3f}   (P(r) norm on grid {res['norm_P_r']:.4f})")
    for rc in (15, 30, 60):
        res[f"frac_pairs_r<{rc}"] = float(np.trapezoid(Pr[rgrid <= rc], rgrid[rgrid <= rc]))
        print(f"fraction of pairs with r < {rc}: {res[f'frac_pairs_r<{rc}']:.4f}")
    imax = int(np.argmax(Pr))
    print("P(r) peak at r =", rgrid[imax])

if a.out:
    json.dump(res, open(a.out, "w"))
