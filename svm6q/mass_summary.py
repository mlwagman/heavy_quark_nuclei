"""Binding of Omega_QQQ Omega_QQQ against the quark mass at LO and NLO with scale variation, and NLO GFMC.

LO: B = 0.02753 a.u. x (2/3 alpha)^2 m (Eq. 2); m and alpha_s(mu0) tuned at LO to the 1S quarkonia at m_c and m_b,
    alpha_s run at one loop (n_f = 5) from the bottom tune to mu0 = 4 alpha m above; mu varied in [mu0/2, 2 mu0] at
    fixed alpha_s(mu0) and m with one-loop running.
NLO: central values from results/mscan_summary.json and the m_b analysis files; mu varied with two-loop running at fixed
    alpha_s(mu0) and m (rediag_scale.py, files sv/sv_<tag>_f<0.5|2.0>.json).
GFMC: svmgfmc.py runs from the NLO variational states; energy averaged over imaginary times 1 <= tau < 3 a.u.,
    error from the spread over walker groups; B = 2 E_bbb(variational) - E_6Q(GFMC).
usage: python mass_summary.py results sv_dir gfmc_dir out.json"""
import glob
import json
import math
import os
import sys

import numpy as np

res, svd, gfd, out = sys.argv[1:5]
B_AU, E_OM = 0.02753, 1.0717794
LO_TUNE = {"c": (0.49817, 1738.46, 3), "b": (0.330633, 4900.78, 4)}


def run(a, L, nf, loops):
    b0, b1 = 11 - 2 * nf / 3, 102 - 38 * nf / 3
    n, h = 4000, L / 4000
    f = lambda a: -2 * a * (b0 * a / (4 * math.pi) + (b1 * (a / (4 * math.pi)) ** 2 if loops > 1 else 0))
    for _ in range(n):
        k1 = f(a); k2 = f(a + h * k1 / 2); k3 = f(a + h * k2 / 2); k4 = f(a + h * k3)
        a += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return a


def lo(alpha, m):
    u = (2 / 3 * alpha) ** 2 * m
    return B_AU * u, 2 * E_OM * u


rows = [r for r in json.load(open(os.path.join(res, "mscan_summary.json"))) if not r["tag"].endswith("pdg")]
a6, a3 = (json.load(open(os.path.join(res, f"{s}_NLO_mu1_an.json"))) for s in ("6b", "bbb"))
rows.append(dict(tag="NLO_mu1", m=5.0396, alpha=0.275771, nf=4, d0=a6["E0"] - 2 * a3["E0"], thr0=2 * a3["E0"]))
rows.sort(key=lambda r: r["m"])
table = []
ab, mb, _ = LO_TUNE["b"]
for r in rows:
    m = r["m"] * 1000
    e = dict(tag=r["tag"], m_MeV=m, nf=r["nf"], alpha_NLO=r["alpha"])
    # NLO central and scale variation
    e["B_NLO"] = -r["d0"] * m
    e["ratio_NLO"] = -100 * r["d0"] / abs(r["thr0"])
    for f in (0.5, 2.0):
        p = os.path.join(svd, f"sv_{r['tag']}_f{f}.json")
        if os.path.exists(p):
            s = json.load(open(p))
            e[f"B_NLO_f{f}"], e[f"ratio_NLO_f{f}"] = s["B_MeV"], s["ratio_pct"]
    # LO
    if r["tag"].startswith("m1.916"):
        a0, mlo, nf = LO_TUNE["c"]
    elif r["tag"] == "NLO_mu1":
        a0, mlo, nf = LO_TUNE["b"]
    else:
        mlo, nf = m, 5
        a0 = 0.2
        for _ in range(60):
            a0 = run(ab, math.log(4 * a0 * mlo / (4 * ab * mb)), 5, 1)
    e.update(m_LO=mlo, alpha_LO=a0, B_LO=lo(a0, mlo)[0], ratio_LO=100 * B_AU / (2 * E_OM))
    for f in (0.5, 2.0):
        e[f"B_LO_f{f}"] = lo(run(a0, math.log(f), nf, 1), mlo)[0]
    # GFMC
    gf = glob.glob(os.path.join(gfd, f"{r['tag']}*.npz"))
    if gf:
        Es = []
        for g in gf:
            d = np.load(g)
            u = (2 / 3 * float(d["alpha"])) ** 2                     # energy unit (a.u.) in units of m
            tau = np.arange(d["E"].shape[1]) * eval(str(d["args"]))["dtau"] * u        # imaginary time in a.u.
            w = (tau >= 1) & (tau < 3)
            Es.append(d["E"][:, w].mean(1))
        Es = np.concatenate(Es)
        Eg, dE = Es.mean(), Es.std(ddof=1) / math.sqrt(len(Es))
        thr = r["thr0"]
        e["B_GFMC"], e["B_GFMC_err"] = (thr - Eg) * m, dE * m
        e["ratio_GFMC"] = 100 * (thr - Eg) / abs(thr)
        e["ratio_GFMC_err"] = 100 * dE / abs(thr)
    table.append(e)
json.dump(table, open(out, "w"), indent=1)
for e in table:
    print(f"{e['tag']:14s} m={e['m_MeV'] / 1000:8.3f}  LO {e['B_LO']:7.2f} [{e['B_LO_f2.0']:.2f},{e['B_LO_f0.5']:.2f}]  "
          f"NLO {e['B_NLO']:7.2f} [{e.get('B_NLO_f2.0', float('nan')):.2f},{e.get('B_NLO_f0.5', float('nan')):.2f}]  "
          f"GFMC {e.get('B_GFMC', float('nan')):.2f}({e.get('B_GFMC_err', float('nan')):.2f})")
