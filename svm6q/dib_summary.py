"""Dibaryon GFMC (gfmc3/) against the variational result: thresholds from mass_summary.json (central masses), sv/*.json
(scale variations), qed/*_run.json and fl/*.json (two flavours, LO, in % of threshold).  Window 1 <= tau < 3 a.u.
usage: python dib_summary.py [dir]"""
import glob
import json
import math
import os
import sys

import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "gfmc3"
MS = {e["tag"]: e for e in json.load(open("mass_summary.json"))}


def window(f):
    d = np.load(f)
    u = (2 / 3 * float(d["alpha"])) ** 2
    tau = np.arange(d["E"].shape[1]) * eval(str(d["args"]))["dtau"] * u
    E = d["E"][:, (tau >= 1) & (tau < 3)].mean(1)
    return E.mean(), E.std(ddof=1) / math.sqrt(len(E)), float(d["E_svm"])


for f in sorted(glob.glob(f"{D}/*.npz")):
    n = os.path.basename(f)[:-4]
    e, s, esvm = window(f)
    if n in MS:
        m = MS[n]["m_MeV"]
        thr = esvm + MS[n]["B_NLO"] / m
    elif os.path.exists(f"sv/sv_{n}.json"):
        j = json.load(open(f"sv/sv_{n}.json"))
        m, thr = j["m_MeV"], 2 * j["E_bbb"]
    elif os.path.exists(f"qed/{n}.json"):
        j = json.load(open(f"qed/{n}.json"))
        m, thr = j["m_MeV"], 2 * j["E_bbb"]
    elif os.path.exists(f"fl/{n}.json"):
        j = json.load(open(f"fl/{n}.json"))
        m, thr = None, j["Ethr"]
    else:
        print(n, "no threshold")
        continue
    if m:
        print(f"{n:24s} B_var {m * (thr - esvm):8.2f} MeV  B_GFMC {m * (thr - e):8.2f}({m * s:.2f}) MeV  "
              f"gain {100 * (esvm - e) / (thr - esvm):+6.1f}%")
    else:
        print(f"{n:24s} B_var {100 * (thr - esvm) / abs(thr):+8.3f} %    B_GFMC {100 * (thr - e) / abs(thr):+8.3f}"
              f"({100 * s / abs(thr):.3f}) %")
