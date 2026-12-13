"""Dibaryon B at dt (gfmc3/ or the gfmc3r/ rerun) and dt/2 (gfmc3dt2/), linear extrapolation to dt = 0, and the shift from
the window 1 <= tau < 3 a.u. to tau >= 8 a.u. in the long runs (gfmclong/).  B in MeV, or % of threshold for two flavours.
usage: python dibdt.py"""
import glob
import json
import math
import os

import numpy as np

MS = {e["tag"]: e for e in json.load(open("mass_summary.json"))}


def thr_of(n, esvm):
    if n in MS:
        return MS[n]["m_MeV"], esvm + MS[n]["B_NLO"] / MS[n]["m_MeV"]
    for p in (f"sv/sv_{n}.json", f"qed/{n}.json"):
        if os.path.exists(p):
            j = json.load(open(p))
            return j["m_MeV"], 2 * j["E_bbb"]
    j = json.load(open(f"fl/{n}.json"))
    return None, j["Ethr"]


def groups(f, lo, hi):
    d = np.load(f)
    u = (2 / 3 * float(d["alpha"])) ** 2
    tau = np.arange(d["E"].shape[1]) * eval(str(d["args"]))["dtau"] * u
    return d["E"][:, (tau >= lo) & (tau < hi)].mean(1), float(d["E_svm"])


def ms(x):
    return x.mean(), x.std(ddof=1) / math.sqrt(len(x))


def fmt(m, t, e, s):
    return f"{m * (t - e):8.2f}({m * s:.2f})" if m else f"{100 * (t - e) / abs(t):+7.3f}({100 * s / abs(t):.3f})%"


print("reruns at dt, new seed (gfmc3r) against gfmc3")
for f in sorted(glob.glob("gfmc3r/*.npz")):
    n = os.path.basename(f)[:-4]
    g, esvm = groups(f, 1, 3)
    m, t = thr_of(n, esvm)
    print(f"  {n:24s} var {fmt(m, t, esvm, 0)}  gfmc3 {fmt(m, t, *ms(groups('gfmc3/' + n + '.npz', 1, 3)[0]))}  rerun {fmt(m, t, *ms(g))}")
print("dt -> 0")
for f in sorted(glob.glob("gfmc3dt2/*.npz")):
    n = os.path.basename(f)[:-4]
    g2, esvm = groups(f, 1, 3)
    m, t = thr_of(n, esvm)
    e1, s1 = ms(groups("gfmc3/" + n + ".npz", 1, 3)[0])
    if os.path.exists("gfmc3r/" + n + ".npz"):                      # average the two seeds at dt
        e1b, s1b = ms(groups("gfmc3r/" + n + ".npz", 1, 3)[0])
        w = (1 / s1 ** 2, 1 / s1b ** 2)
        e1, s1 = (w[0] * e1 + w[1] * e1b) / sum(w), 1 / math.sqrt(sum(w))
    e2, s2 = ms(g2)
    print(f"  {n:24s} var {fmt(m, t, esvm, 0)}  dt {fmt(m, t, e1, s1)}  dt/2 {fmt(m, t, e2, s2)}  "
          f"dt0 {fmt(m, t, 2 * e2 - e1, math.hypot(2 * s2, s1))}")
print("long imaginary time: window 1-3 a.u. against tau >= 8 a.u.")
for f in sorted(glob.glob("gfmclong/*.npz")):
    n = os.path.basename(f)[:-4]
    w, esvm = groups(f, 1, 3)
    late, _ = groups(f, 8, 1e9)
    try:
        m, t = thr_of({"LO_s41": "LO", "LO_s42": "LO", "c": "m1.916_ctune"}.get(n, n), esvm)
    except FileNotFoundError:
        m, t = None, None
    sh = ms(late - w)
    line = f"  {n:24s} shift {sh[0]:+.6f}({sh[1]:.6f})"
    if t is not None:
        line += f"  window {fmt(m, t, *ms(w))}  late {fmt(m, t, *ms(late))}"
    print(line)
