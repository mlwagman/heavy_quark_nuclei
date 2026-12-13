"""Summary of the tetraquark and pentaquark runs: variational (multi.py) and GFMC (svmgfmc.py from multi_trial.py).

GFMC energy: average of E(tau) over 1 <= tau < 3 a.u. per walker group, error from the spread over groups (as
mass_summary.py); sign = average sign at tau = 3 a.u.  B = E_thr - E, in % of |E_thr|.  Code units: heavy mass 1,
alpha 0.3; 1 a.u. of time = 1/((2/3) alpha)^2.
E_thr is the lowest two-hadron threshold the run's spin sector can reach: with three identical quarks in total spin
1/2 the grouping whose baryon is those three quarks (an Omega, spin 3/2) is not accessible.
usage: python multi_summary.py out_dir gfmc_dir multi_summary.json"""
import glob
import json
import math
import os
import re
import sys

import numpy as np

od, gd, outf = sys.argv[1:4]
ALPHA = 0.3
U = (2 / 3 * ALPHA) ** 2


def label(tag, rho):
    phys = {0.38: ("b", "c"), 2.63: ("c", "b"), 1.0: ("b", "b")}
    H, L = phys.get(rho, ("Q", "q"))
    if tag == "t_QQqq":
        return f"{H}{H} {L}bar {L}bar" if rho in phys else "QQ qbar qbar"
    if tag == "t_QqQq":
        return f"{H}{L} {H}bar {L}bar" if rho in phys else "Qq Qbar qbar"
    if tag == "t_QQQq":
        return f"{H}{H} {H}bar {L}bar" if rho in phys else "QQ Qbar qbar"
    if tag == "p_QQQQQ":
        return "bbbb bbar"
    if tag == "p_QQQQq":
        return f"{H}{H}{H}{H} {L}bar"
    if tag == "p_QQQqQ":
        return f"{H}{H}{H}{L} {H}bar"
    return tag


rows = []
for lf in sorted(glob.glob(os.path.join(od, "[tp]_*.log"))):
    name = os.path.basename(lf)[:-4]
    L = open(lf).read().splitlines()
    head = L[0]
    args = json.loads(head.split("args ")[1])
    thr = {k: float(v) for k, v in re.findall(r"(\d{4,5}):(-?\d+\.\d+)", head)}
    gsp = args.get("gspins") or []
    if any(s.startswith("3,0.5") for s in gsp):
        thr.pop("01234", None)                       # Omega of the three identical quarks needs their spin 3/2
    Ethr = min(thr.values())
    ks = [(int(re.search(r"K=\s*(\d+)", l).group(1)), float(re.search(r"E0=(-?\d+\.\d+)", l).group(1)))
          for l in L if l.startswith("K=")]
    tag = name.split("_r")[0].split("_S")[0].split("_s")[0]
    m = np.array(args["masses"])
    rho = float(m.min() if m.min() < 1 else m.max()) if len(set(m)) > 1 else 1.0
    if args["sys"] == "tetra":
        spin = "S=0 (any)" if args.get("spin1") else "S=0"
    else:
        s = gsp[0].split(",")
        spin = f"S_{s[0]}Q={s[1]}"
    e = dict(name=name, label=label(tag, round(rho, 2)), system=args["sys"], rho=rho, masses=list(m), spin=spin,
             E_thr=Ethr)
    tf = os.path.join(od, "..", "trials", name + ".npz")
    if os.path.exists(tf):
        T = np.load(tf)
        e["K"], e["E_svm"] = int(T["K"]), float(T["E_svm"])
    else:
        e["K"], e["E_svm"] = ks[-1]
    e["B_var_pct"] = 100 * (Ethr - e["E_svm"]) / abs(Ethr)
    gfs = sorted(glob.glob(os.path.join(gd, name + ".npz")) + [f for f in glob.glob(os.path.join(gd, "seeds", name + "_s*.npz"))
                                                                if re.fullmatch(re.escape(name) + r"_s3\d\.npz", os.path.basename(f))])
    if gfs:
        Eg, Em, sg3, E12, E23 = [], [], [], [], []
        for gf in gfs:                                   # every seed adds its walker groups
            d = np.load(gf)
            tau = d["tau"] * U
            w = (tau >= 1) & (tau < 3)
            Eg.append(d["E"][:, w].mean(1))
            Em.append(np.median(d["E"][:, w], 1))       # robust diagnostic: median over the window's time slices
            sg3.append(d["sign"][:, int(np.argmin(abs(tau - 3)))])
            E12.append(d["E"][:, (tau >= 1) & (tau < 2)].mean(1))
            E23.append(d["E"][:, (tau >= 2) & (tau < 3)].mean(1))
        Eg, Em = np.concatenate(Eg), np.concatenate(Em)
        ng = len(Eg)
        e["n_runs"], e["n_groups"] = len(gfs), ng
        e["E_gfmc"], e["E_gfmc_err"] = float(Eg.mean()), float(Eg.std(ddof=1) / math.sqrt(ng))
        e["B_gfmc_pct"] = 100 * (Ethr - e["E_gfmc"]) / abs(Ethr)
        e["B_gfmc_pct_err"] = 100 * e["E_gfmc_err"] / abs(Ethr)
        e["sign_tau3"] = float(np.concatenate(sg3).mean())
        e["E_gfmc_1to2"], e["E_gfmc_2to3"] = float(np.concatenate(E12).mean()), float(np.concatenate(E23).mean())
        e["E_gfmc_median"], e["E_gfmc_median_err"] = float(Em.mean()), float(Em.std(ddof=1) / math.sqrt(ng))
        e["B_gfmc_median_pct"] = 100 * (Ethr - e["E_gfmc_median"]) / abs(Ethr)
        e["B_gfmc_median_pct_err"] = 100 * e["E_gfmc_median_err"] / abs(Ethr)
    rows.append(e)
json.dump(rows, open(outf, "w"), indent=1)
print(f"{'state':26s} {'label':18s} {'rho':>5s} {'spin':10s} {'K':>5s} {'E_thr':>11s} {'B_var%':>8s} "
      f"{'B_gfmc%':>16s} {'ng':>3s} {'sign3':>6s} {'E(1-2)':>11s} {'E(2-3)':>11s} {'B_median%':>16s}")
for e in rows:
    g = (f"{e['B_gfmc_pct']:+8.3f}({e['B_gfmc_pct_err']:.3f})" if "B_gfmc_pct" in e else " " * 16)
    print(f"{e['name']:26s} {e['label']:18s} {e['rho']:5.2f} {e['spin']:10s} {e['K']:5d} {e['E_thr']:11.7f} "
          f"{e['B_var_pct']:+8.3f} {g:>16s} {e.get('n_groups', 0):3d} {e.get('sign_tau3', float('nan')):6.3f} "
          f"{e.get('E_gfmc_1to2', float('nan')):11.7f} {e.get('E_gfmc_2to3', float('nan')):11.7f} "
          + (f"{e['B_gfmc_median_pct']:+8.3f}({e['B_gfmc_median_pct_err']:.3f})" if "B_gfmc_median_pct" in e else ""))
