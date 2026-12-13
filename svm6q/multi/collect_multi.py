"""Table of the multi.py runs from their logs: python collect_multi.py out/*.log"""
import re
import sys

for f in sorted(sys.argv[1:]):
    L = open(f).read().splitlines()
    head = [l for l in L if l.startswith("# ")]
    rows = [l for l in L if l.startswith("K=")]
    if not rows:
        print(f, "no rows yet")
        continue
    thr = re.findall(r"(\d+):(-?\d+\.\d+)", head[0])
    Ethr = min(float(v) for _, v in thr)
    pts = [(int(re.search(r"K=\s*(\d+)", l).group(1)), float(re.search(r"ratio=([+-]\d+\.\d+)", l).group(1))) for l in rows]
    K, r = pts[-1]
    prev = [p for p in pts if p[0] <= K // 2]
    rh = prev[-1][1] if prev else float("nan")
    trend = " ".join(f"{k}:{v:+.3f}" for k, v in pts[::max(1, len(pts) // 6)])
    print(f"{f.split('/')[-1]:28s} Ethr={Ethr:.8f}  K={K:5d}  ratio={r:+.4f}%  (K/2: {rh:+.4f}%)  [{trend}]")
