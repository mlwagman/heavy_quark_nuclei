"""Paper Fig. 1: intrinsic quark density of the LO Omega-Omega bound state (wf_density.py output), in 3D.

Isosurfaces of the one-quark density in the body frame of the two baryons, cut open along the plane through the
baryon-baryon axis; the cut face shows the density with the same colour scale and contours at the isosurface levels.
Parallel projection, so the rulers (projected with the camera) are exact everywhere.  Atomic units.
usage: python plots/fig1_density.py wf_density.npz out.pdf"""
import os
import sys

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap, Normalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prlstyle import COL, W1, setup  # noqa: E402

pv.OFF_SCREEN = True
plt = setup()
d = np.load(sys.argv[1])
out = sys.argv[2]
D3, c = d["D3"], d["c"]
h = c[1] - c[0]
LEVELS = (0.03, 0.12, 0.35)
VMAX = 0.5
CMAP = LinearSegmentedColormap.from_list("dens", ["#f4f7fb", "#cfe0f1", "#8fbbe0", "#4a8fcb", "#1f5fa8", "#0b3674", "#06204a"])
norm = Normalize(0, VMAX)
col = lambda v: CMAP(norm(v))[:3]

grid = pv.ImageData(dimensions=D3.shape, spacing=(h, h, h), origin=(c[0], c[0], c[0]))
grid.point_data["d"] = D3.ravel(order="F")

W = int(os.environ.get('RW', 3200)); H = int(W / 2.68)
pl = pv.Plotter(window_size=(W, H))
pl.set_background("white")
pl.enable_anti_aliasing("ssaa")
pl.enable_depth_peeling(16)
pl.remove_all_lights()
for pos, inten in (((6, -14, 16), 0.85), ((-12, -8, 4), 0.35), ((2, 10, 6), 0.25)):
    pl.add_light(pv.Light(position=pos, focal_point=(0, 0, 0), light_type="scene light", intensity=inten))
SHELL = {LEVELS[0]: ("#a9bedb", 1.0), LEVELS[1]: ("#5b8fc7", 1.0), LEVELS[2]: ("#143f82", 1.0)}
for lev in LEVELS:
    s = grid.contour([lev], scalars="d").smooth(n_iter=120, relaxation_factor=0.08)
    back = s.clip(normal=(0, -1, 0), origin=(0, 0, 0))                              # y > 0
    low = s.clip(normal=(0, 1, 0), origin=(0, 0, 0)).clip(normal=(0, 0, 1), origin=(0, 0, 0))   # y < 0, z < 0
    for part in (back, low):
        if part.n_points:
            pl.add_mesh(part, color=SHELL[lev][0], opacity=SHELL[lev][1], smooth_shading=True, ambient=0.35, diffuse=0.75,
                        specular=0.3, specular_power=30)
# cut faces: vertical (y = 0, z > 0) and horizontal (z = 0, y < 0), coloured by the density
fy = grid.slice(normal=(0, 1, 0), origin=(0, 1e-3, 0))
fz = grid.slice(normal=(0, 0, 1), origin=(0, 0, 1e-3))
faces = [fy.clip(normal=(0, 0, -1), origin=(0, 0, 0)), fz.clip(normal=(0, 1, 0), origin=(0, 0, 0))]
for f in faces:
    pl.add_mesh(f.clip_scalar(scalars="d", value=LEVELS[0], invert=False), scalars="d", cmap=CMAP, clim=(0, VMAX),
                lighting=False, show_scalar_bar=False)
    for lev in LEVELS:
        ln = f.contour([lev], scalars="d")
        if ln.n_points:
            pl.add_mesh(ln.tube(radius=0.013), color="#0a1c3a" if lev < LEVELS[-1] else "#e6eef8", lighting=False)
print("bounds back/low check:", [np.round(p.bounds, 1) for p in (back, low)], [np.round(f.bounds, 1) for f in faces])

fold = pv.Line((-4.4, 0, 0), (4.4, 0, 0)).tube(radius=0.008)
pl.add_mesh(fold, color="#0a1c3a", lighting=False, opacity=0.55)
az, el = np.deg2rad(0.0), np.deg2rad(33.0)
n = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
F = np.array([0.0, 0.0, -0.2])
pl.camera.position = tuple(F + 40 * n)
pl.camera.focal_point = tuple(F)
pl.camera.up = (0, 0, 1)
pl.enable_parallel_projection()
PS = 2.2
pl.camera.parallel_scale = PS
img = pl.screenshot(transparent_background=True, return_img=True)
pl.close()

dvec = -n
r = np.cross(dvec, [0, 0, 1.0]); r /= np.linalg.norm(r)
u = np.cross(r, dvec)
proj = lambda p: np.array([(np.asarray(p, float) - F) @ r, (np.asarray(p, float) - F) @ u])

half_w = PS * W / H
fw = W1
BOT = 0.34
fh = fw * H / W + BOT
fig = plt.figure(figsize=(fw, fh))
ax = fig.add_axes([0, BOT / fh, 1, fw * H / W / fh])
ax.imshow(img, extent=[-half_w, half_w, -PS, PS], interpolation="lanczos", zorder=1)
ax.set(xlim=(-half_w, half_w), ylim=(-PS, PS)); ax.axis("off")
ink = COL["black"]
tk = 0.09
# x ruler: horizontal line below the hull (parallel projection: exact at any depth)
yb = proj((0, 0, -1.65))[1] - 0.42
ax.plot([-5, 5], [yb, yb], color=ink, lw=0.6, zorder=3)
for t in range(-5, 6):
    ax.plot([t, t], [yb, yb - (tk if t % 2 else 1.6 * tk)], color=ink, lw=0.6, zorder=3)
    if t % 2 == 0:
        ax.text(t, yb - 2.4 * tk, f"${t}$", ha="center", va="top", fontsize=7, color=ink)
ax.text(5.2, yb, r"$x$ (a.u.)", ha="left", va="center", fontsize=7.5, color=ink)
# rho ruler in the vertical cut plane (foreshortened by cos el, as the face itself)
xl = -5.2
p0, p2 = proj((0, 0, 0))[1], proj((0, 0, 2))[1]
ax.plot([xl, xl], [p0, p2], color=ink, lw=0.6, zorder=3)
for t in (0, 1, 2):
    yy = proj((0, 0, t))[1]
    ax.plot([xl, xl - 1.6 * tk], [yy, yy], color=ink, lw=0.6, zorder=3)
    ax.text(xl - 2.6 * tk, yy, f"${t}$", ha="right", va="center", fontsize=7, color=ink)
ax.text(xl - 0.42, p2 + 0.13, r"$\rho$ (a.u.)", ha="left", va="bottom", fontsize=7.5, color=ink)
# diameter of a free baryon for scale
r_om = float(os.environ.get("R_OMEGA", "1.30"))
xs0, ys0 = 3.25, proj((0, 0, 0))[1] + 1.55
ax.annotate("", xy=(xs0, ys0), xytext=(xs0 + 2 * r_om, ys0), zorder=3,
            arrowprops=dict(arrowstyle="|-|,widthA=0.25,widthB=0.25", lw=0.6, color=ink, shrinkA=0, shrinkB=0))
ax.text(xs0 + r_om, ys0 + 0.1, r"$2r_\Omega$", ha="center", va="bottom", fontsize=7.5, color=ink)
# colour bar
cax = fig.add_axes([0.22, 0.2 / fh, 0.56, 0.048 / fh])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax, orientation="horizontal")
cb.set_ticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
cb.ax.tick_params(labelsize=7, length=2, width=0.5)
cb.outline.set_linewidth(0.5)
for lev in LEVELS:
    cax.plot([lev, lev], [0, 1], color="white" if lev > 0.2 else ink, lw=0.7)
cb.set_label(r"quark density (a.u.$^{-3}$)", fontsize=7.5, labelpad=1.5)
fig.savefig(out, dpi=600)
fig.savefig(out.replace(".pdf", ".png"), dpi=220)
print("saved", out)
