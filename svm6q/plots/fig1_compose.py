"""Crop the two renders to a common vertical extent (keeps the physical scale identical in panels a and b),
write the hidden-colour colour bar, and print the sizes used by fig1.tex.
usage: python plots/fig1_compose.py render_dir"""
import os
import sys

import numpy as np
from PIL import Image

d = sys.argv[1]
ims = {k: Image.open(os.path.join(d, f"render_{k}.png")).convert("RGBA") for k in ("far", "near")}
H = ims["far"].size[1]
assert ims["near"].size[1] == H
rows, cols = [], {}
for k, im in ims.items():
    a = np.array(im)[..., 3] > 8
    ys, xs = np.where(a)
    rows += [ys.min(), ys.max()]
    cols[k] = (xs.min(), xs.max())
y0, y1 = max(min(rows) - 20, 0), min(max(rows) + 20, H)
for k, im in ims.items():
    x0, x1 = cols[k]
    c = im.crop((max(x0 - 20, 0), y0, min(x1 + 20, im.size[0]), y1))
    c.save(os.path.join(d, f"crop_{k}.png"))
    print(k, c.size)
# colour bar grey -> magenta (same map as render3d.HC), spans CLIM of render3d (set to 0 .. 0.003 for w_pol)
from matplotlib.colors import LinearSegmentedColormap
HC = LinearSegmentedColormap.from_list("hc", ["#AEB6C0", "#C79BDA", "#A8328F"])
g = (HC(np.linspace(0, 1, 512))[None, :, :3] * 255).astype(np.uint8)
Image.fromarray(np.repeat(g, 24, 0)).save(os.path.join(d, "cbar.png"))
