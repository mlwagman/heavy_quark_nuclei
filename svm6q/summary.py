"""Results table from analyze.py json files: E0, first-order shifts, Delta in MeV."""
import json
import sys

MB = 4868.31
KEYS = ["kin", "stat", "onem", "darwin", "ss", "ann", "p4", "oo", "sum_first_order"]


def load(f):
    return json.load(open(f))


def row(name, d):
    fo = d.get("fo", {})
    s = f"{name:10s} K={d['K']:5d} E0={d['E0']:+.7f}"
    for k in KEYS[2:]:
        s += f" {k}={fo.get(k, float('nan')):+.6f}"
    return s


files = dict(arg.split("=") for arg in sys.argv[1:])
D = {k: load(v) for k, v in files.items()}
for k, d in D.items():
    print(row(k, d))
for multi, thr in [("6b", "bbb"), ("tetra", "eta")]:
    if multi in D and thr in D:
        a, b = D[multi], D[thr]
        d0 = a["E0"] - 2 * b["E0"]
        print(f"\n{multi} - 2 {thr}: Delta(H0) = {d0:+.3e} m = {d0*MB:+.2f} MeV")
        if "fo" in a and "fo" in b:
            for k in KEYS[2:]:
                dk = a["fo"][k] - 2 * b["fo"][k]
                print(f"   shift {k:16s} {dk:+.3e} m = {dk*MB:+.2f} MeV")
            d1 = d0 + a["fo"]["sum_first_order"] - 2 * b["fo"]["sum_first_order"]
            print(f"   Delta(H0 + first order) = {d1:+.3e} m = {d1*MB:+.2f} MeV")
