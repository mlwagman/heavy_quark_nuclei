"""Shape of the 6b ground state from sample.py output: baryon-baryon separation R (between the centres of the
natural two-triplet partition), hidden-colour weight 1 - w11 and mean intra-cluster qq distance in bins of R.
Lengths in the paper's atomic units, r_au = (2/3) alpha m r.
usage: python structure.py 6b_samples.npz ALPHA [bbb_samples.npz]
ALPHA is the coupling the basis was built at (the alpha field in sample.py output is the System default)."""
import itertools
import sys

import numpy as np

d = np.load(sys.argv[1])
au = 2 / 3 * float(sys.argv[2])
R, w11, dist, part = d["R"], d["w11"], d["dist"] * au, d["part"]
parts = [(tri, tuple(i for i in range(6) if i not in tri)) for tri in itertools.combinations(range(6), 3) if 0 in tri]
intra = np.array([np.mean([np.linalg.norm(Rw[i] - Rw[j]) for cl in parts[k] for i, j in itertools.combinations(cl, 2)])
                  for Rw, k in zip(R, part)]) * au
print(f"samples {len(R)}: 1x1 weight {w11.mean():.3f}, hidden colour {1 - w11.mean():.3f}")
print(f"R: mean {dist.mean():.2f}, percentiles 10/50/90 = {np.round(np.percentile(dist, [10, 50, 90]), 2)}")
print(f"intra-cluster qq distance: mean {intra.mean():.2f}")
if len(sys.argv) > 3:
    b = np.load(sys.argv[3])
    rb = np.array([np.mean([np.linalg.norm(Rw[i] - Rw[j]) for i, j in itertools.combinations(range(3), 2)]) for Rw in b["R"]])
    print(f"free bbb qq distance: mean {rb.mean() * au:.2f}")
print(" R bin      share  hidden  intra-qq")
edges = [0, 1.5, 2, 2.5, 3, 4, 5, 7, np.inf]
for lo, hi in zip(edges[:-1], edges[1:]):
    s = (dist >= lo) & (dist < hi)
    if s.any():
        print(f"{lo:4.1f}-{hi:<4.1f}  {s.mean():6.3f}  {1 - w11[s].mean():6.3f}  {intra[s].mean():6.2f}")
