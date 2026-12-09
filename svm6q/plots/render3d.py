"""3D renders for the mechanism figure (PyVista/VTK, off screen), drawn to scale from the LO wavefunction.

far : two free Omega's (quark density of the free baryon, rms radius r_rms) far apart.
near: the bound state in the body frame of the two baryons (axis = x, origin midway).  The two clouds are the
      sampled quark densities of baryon A and B, revolved about the axis, and coloured by the mean hidden-colour
      weight 1 - w11 of the samples contributing at each point (grey = 1x1, magenta = hidden colour).
Quark spheres sit at the mean intra-baryon geometry; the gluon marks exchange between the baryons.
usage: python plots/render3d.py samples6b.npz samplesbbb.npz ALPHA outdir"""
import itertools
import os
import sys

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

pv.OFF_SCREEN = True
f6, f3, alpha, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
L = 2 / 3 * alpha
d6, d3 = np.load(f6), np.load(f3)
R3 = d3["R"].reshape(-1, 3, 3) * L
r_rms = float(np.sqrt(np.mean(np.sum((R3 - R3.mean(1, keepdims=True)) ** 2, -1))))
R_med = float(np.median(d6["dist"] * L))
QCOL = {"r": "#E0442B", "g": "#22A35A", "b": "#2D6FD2"}
GLUON = "#F2B134"
HC = LinearSegmentedColormap.from_list("hc", ["#AEB6C0", "#C79BDA", "#A8328F"])
HALF, NZ, NR = 5.0, 140, 70
ZOOM = 1.3
CLIM = tuple(float(x) for x in os.environ.get("CLIM", "0.05,0.38").split(","))


def bodyframe():
    parts = [(tri, tuple(i for i in range(6) if i not in tri)) for tri in itertools.combinations(range(6), 3) if 0 in tri]
    zs, rs, hs, tags = [], [], [], []
    colv = d6["col"] if "col" in d6.files else 1 - d6["w11"]
    for x, q, w in zip(d6["R"] * L, d6["part"], colv):
        A, B = list(parts[q][0]), list(parts[q][1])
        c1, c2 = x[A].mean(0), x[B].mean(0)
        ex = (c2 - c1) / np.linalg.norm(c2 - c1)
        for idx, tag in ((A, 0), (B, 1)):
            y = x[idx] - 0.5 * (c1 + c2)
            zz = y @ ex
            zs += list(zz); rs += list(np.linalg.norm(y - np.outer(zz, ex), axis=1)); hs += [w] * 3; tags += [tag] * 3
    return np.array(zs), np.array(rs), np.array(hs), np.array(tags)


def spin3d(z, r, wts=None, nphi=12, n=120, sm=1.6, seed=0):
    """3D density grid from (z, rho) points by spinning each point about the axis (nphi random azimuths)."""
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0, 2 * np.pi, (len(z), nphi))
    X = np.repeat(z[:, None], nphi, 1).ravel()
    Y, Z = (r[:, None] * np.cos(phi)).ravel(), (r[:, None] * np.sin(phi)).ravel()
    w = None if wts is None else np.repeat(wts[:, None], nphi, 1).ravel()
    edges = np.linspace(-HALF, HALF, n + 1)
    H = np.histogramdd(np.column_stack([X, Y, Z]), bins=[edges] * 3, weights=w)[0]
    return gaussian_filter(H, sm), edges


def to_grid(H, edges):
    c = 0.5 * (edges[1:] + edges[:-1])
    g = pv.ImageData(dimensions=H.shape, spacing=(c[1] - c[0],) * 3, origin=(c[0],) * 3)
    return g, H.ravel(order="F")


def quark(pl, c, col, rad=0.23):
    pl.add_mesh(pv.Sphere(radius=rad, center=c, theta_resolution=80, phi_resolution=80), color=col, smooth_shading=True,
                ambient=0.28, diffuse=0.75, specular=0.55, specular_power=38)


def gluon(pl, a, b, turns=6.5, amp=0.085):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0, 1, 900)
    ax = (b - a) / np.linalg.norm(b - a)
    u = np.cross(ax, [0, 0, 1.0]); u /= np.linalg.norm(u); v = np.cross(ax, u)
    env = np.sin(np.pi * t) ** 0.35
    pts = a + t[:, None] * (b - a) + amp * env[:, None] * (np.cos(2 * np.pi * turns * t)[:, None] * u + np.sin(2 * np.pi * turns * t)[:, None] * v)
    pl.add_mesh(pv.Spline(pts, 1600).tube(radius=0.03, n_sides=24), color=GLUON, smooth_shading=True,
                ambient=0.3, specular=0.6, specular_power=30)


def triangle(center, tilt, spin, s):
    """three quarks on a triangle of circumradius s around center, plane tilted from the y-z plane."""
    ang = np.deg2rad(np.array([90.0, 210.0, 330.0]) + spin)
    pts = np.stack([np.zeros(3), np.cos(ang), np.sin(ang)], 1) * s
    t = np.deg2rad(tilt)
    Ry = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    return [np.asarray(center) + Ry @ p for p in pts]


def plotter():
    pl = pv.Plotter(window_size=(2000, 1200))
    pl.set_background("white")
    pl.remove_all_lights()
    pl.add_light(pv.Light(position=(4, -6, 9), light_type="scene light", intensity=0.75))
    pl.add_light(pv.Light(position=(-6, -4, 2), light_type="scene light", intensity=0.35))
    pl.add_light(pv.Light(position=(0, 8, 4), light_type="scene light", intensity=0.25))
    pl.enable_anti_aliasing("ssaa")
    pl.enable_depth_peeling(12)
    return pl


s_tri = float(np.mean([np.linalg.norm(x - x.mean(0), axis=1).mean() for x in R3]))     # mean quark distance from centre
z, r, h, tag = bodyframe()
cam = [(1.6, -11.5, 4.6), (0, 0, 0), (0, 0, 1)]

# ---- far: two free baryons (density of the free Omega, same scale)
pl = plotter()
Rfree = R3 - R3.mean(1, keepdims=True)
rf = np.linalg.norm(Rfree.reshape(-1, 3), axis=1)
D1 = np.histogram(rf, bins=NR, range=(0, HALF))[0] / np.maximum((np.arange(NR) + 0.5) ** 2, 1)
D1 = gaussian_filter(D1.astype(float), 1.2)
for c, spin, tilt in ((np.array([-3.25, 0, 0]), 10, 28), (np.array([3.25, 0, 0]), 70, -32)):
    xs = np.linspace(-HALF, HALF, 110)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    RR = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    D = D1[np.clip((RR / HALF * NR).astype(int), 0, NR - 1)]; D[RR >= HALF] = 0
    g = pv.ImageData(dimensions=D.shape, spacing=(xs[1] - xs[0],) * 3, origin=tuple(c - HALF))
    g.point_data["d"] = (D / D.max()).ravel(order="F")
    for lev, op in ((0.08, 0.16), (0.30, 0.26)):
        pl.add_mesh(g.contour([lev], scalars="d").smooth(n_iter=100), color="#A7B0BB", opacity=op, smooth_shading=True,
                    ambient=0.45, diffuse=0.6, specular=0.15)
    for p, col in zip(triangle(c, tilt, spin, s_tri), "rgb"):
        quark(pl, p, QCOL[col])
pl.window_size = (2900, 1200)
pl.camera_position = [(0.0, -11.5, 4.6), (0, 0, 0), (0, 0, 1)]
pl.camera.zoom(ZOOM)
pl.screenshot(os.path.join(out, "render_far.png"), transparent_background=True)
pl.close()

# ---- near: bound state, clouds coloured by hidden colour
pl = plotter()
for k in (0, 1):
    m = tag == k
    dens, edges = spin3d(z[m], r[m], seed=k)
    hcw, _ = spin3d(z[m], r[m], h[m], seed=k)
    g, D = to_grid(dens / dens.max(), edges)
    _, Hc = to_grid(hcw / np.maximum(dens, 1e-9), edges)
    g.point_data["d"] = D
    g.point_data["hc"] = Hc
    for lev, op in ((0.08, 0.17), (0.30, 0.30)):
        surf = g.contour([lev], scalars="d").smooth(n_iter=100)
        surf = surf.sample(g)
        pl.add_mesh(surf, scalars="hc", cmap=HC, clim=CLIM, opacity=op, smooth_shading=True,
                    ambient=0.5, specular=0.12, show_scalar_bar=False)
cA, cB = np.array([-R_med / 2, 0, 0]), np.array([R_med / 2, 0, 0])
qa, qb = triangle(cA, 18, 0, s_tri), triangle(cB, -22, 35, s_tri)
for p, col in zip(qa, "rgb"):
    quark(pl, p, QCOL[col])
for p, col in zip(qb, "gbr"):
    quark(pl, p, QCOL[col])
ia = int(np.argmax([p[0] for p in qa])); ib = int(np.argmin([p[0] for p in qb]))
gluon(pl, qa[ia], qb[ib])
pl.window_size = (2500, 1200)
pl.camera_position = cam
pl.camera.zoom(ZOOM)
pl.screenshot(os.path.join(out, "render_near.png"), transparent_background=True)
pl.close()
print(f"r_rms = {r_rms:.3f}, mean quark-centre distance = {s_tri:.3f}, R_med = {R_med:.3f}")
