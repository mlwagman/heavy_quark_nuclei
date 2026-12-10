"""Collect flavour.py runs (final json, or the last line of a running log) into one summary for plots/fig4_flavour.py.
Adds the six-identical-quark LO value (results/6b_LO_an.json, results/bbb_LO_an.json) as ratio_6b.
usage: python collect_flavour.py results out.json run1.log [run2.log ...]"""
import json
import os
import re
import sys

res, out, logs = sys.argv[1], sys.argv[2], sys.argv[3:]
a, b = (json.load(open(os.path.join(res, f"{s}_LO_an.json"))) for s in ("6b", "bbb"))
r6 = 100 * (2 * b["E0"] - a["E0"]) / abs(2 * b["E0"])
rows = []
for f in logs:
    lines = open(f).read().splitlines()
    head = [l for l in lines if l.startswith("# nb=")][-1]
    args = json.loads(head.split("args ")[1])
    thr = json.loads(head.split("thresholds ")[1].split("  lowest")[0])
    last = [l for l in lines if l.startswith("K=")][-1]
    K = int(re.search(r"K=\s*(\d+)", last).group(1))
    E0 = float(re.search(r"E0=(-?[\d.]+)", last).group(1))
    Ethr = min(thr.values())
    ths = sorted(set(round(v, 10) for v in thr.values()))
    rows.append(dict(nb=args["nb"], rho=args["rho"], sb=args["sb"], sc=args["sc"], K=K, E0=E0, Ethr=Ethr,
                     ratio_pct=100 * (Ethr - E0) / abs(Ethr),
                     gap_pct=100 * (ths[1] - ths[0]) / abs(ths[0]) if len(ths) > 1 else None, ratio_6b=r6))
rows.sort(key=lambda r: (-r["nb"], r["rho"]))
json.dump(rows, open(out, "w"), indent=1)
for r in rows:
    print(f"nb={r['nb']} rho={r['rho']:<7} K={r['K']:5d} B/|Ethr|={r['ratio_pct']:+.3f}%  next threshold +{r['gap_pct'] or 0:.1f}%")
