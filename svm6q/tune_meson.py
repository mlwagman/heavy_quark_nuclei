"""Tune (m_b pole, alpha_s(mu_p)) per scheme variation to M(Upsilon(1S)) = 9460.40 and M(eta_b(1S)) = 9398.7 MeV.

Same Hamiltonian as gfmc_pnrqcd / svm: static alpha_V at ORDER with mu = 4 alpha m mufac, plus every
m alpha^4 term at first order in the static 1S state (m = 1, reduced mass 1/2, c = -C_F):
  1/m      C_A c alpha^2 / (2 r^2)
  Darwin   -pi c alpha |psi(0)|^2
  spin-spin -(2 pi c alpha / 3) <s.s> |psi(0)|^2, <s.s> = -3 (eta), +1 (Upsilon)
  p^4      -2 <p^4>/8, <p^4> = <(E - V)^2>   (p^2 = 2 mu (E - V), 2 mu = 1)
  orbit-orbit +(c alpha/2) <p.K.p> = c alpha int r R'^2 dr  (K = (1 + rr)/r, S wave)
Tensor and spin-orbit vanish for L = 0, octet annihilation vanishes on a singlet.
Exact radial solve on a grid (finite differences, O(h^2), checked against Coulomb).
usage: python tune_meson.py [ORDER MUFAC ETA_SHIFT_MeV]
"""
import argparse
import json
import math
import sys

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

import gfmc_pnrqcd as g

M_UPS, M_ETA = 9460.40, 9398.7
CF, CA = 4 / 3, 3.0


NF = 4


def solve(alpha, order, mufac, nf=None, h=0.004, rmax=150.0):
    nf = NF if nf is None else nf
    co = g.coupling(argparse.Namespace(alpha=alpha, nf=nf, mu=-1, mufac=mufac))
    r = np.arange(1, int(rmax / h) + 1) * h
    L = np.log(co["mu"] * np.exp(np.euler_gamma) * r)
    x = alpha / (4 * math.pi)
    f = np.ones_like(r)
    if order in ("NLO", "NNLO"):
        f = f + x * (co["a1"] + 2 * co["b0"] * L)
    if order == "NNLO":
        f = f + x ** 2 * (co["b0"] ** 2 * (4 * L ** 2 + math.pi ** 2 / 3)
                          + 2 * (co["b1"] + 2 * co["b0"] * co["a1"]) * L + co["a2"])
    V = -CF * alpha * f / r
    # -u'' + V u = E u   (1/(2 mu) = 1)
    E, U = eigh_tridiagonal(2 / h ** 2 + V, -np.ones(len(r) - 1) / h ** 2, select="i", select_range=(0, 0))
    E, u = E[0], U[:, 0]
    u = u / math.sqrt(np.sum(u ** 2) * h)
    if u[np.argmax(abs(u))] < 0:
        u = -u
    R = u / r
    psi0sq = (u[0] / r[0]) ** 2 / (4 * math.pi)       # R(0)^2/(4 pi), R(0) = u'(0)
    psi0sq = (np.polyfit(r[:6], R[:6], 2)[-1]) ** 2 / (4 * math.pi)
    dR = np.gradient(R, h)
    c = -CF
    fo = dict(
        onem=float(np.sum(u ** 2 * CA * c * alpha ** 2 / (2 * r ** 2)) * h),
        darwin=float(-math.pi * c * alpha * psi0sq),
        ss_unit=float(-(2 * math.pi * c * alpha / 3) * psi0sq),   # times <s.s>
        p4=float(-2 / 8 * np.sum(u ** 2 * (E - V) ** 2) * h),
        oo=float(c * alpha * np.sum(r * dR ** 2 * r ** 0) * h),
    )
    return E, fo


def eps(alpha, order, mufac):
    E, fo = solve(alpha, order, mufac)
    base = E + fo["onem"] + fo["darwin"] + fo["p4"] + fo["oo"]
    return base + fo["ss_unit"], base - 3 * fo["ss_unit"], E, fo   # Upsilon, eta


def tune(order, mufac, shift=0.0):
    target = M_UPS / (M_ETA - shift)
    a = brentq(lambda a: (2 + eps(a, order, mufac)[0]) / (2 + eps(a, order, mufac)[1]) - target, 0.12, 0.40, xtol=1e-7)
    eu, ee, E0, fo = eps(a, order, mufac)
    m = M_UPS / (2 + eu)
    return dict(order=order, mufac=mufac, eta_shift=shift, alpha=a, m_b=m, mu_GeV=4 * a * m * mufac / 1000,
                hf=m * (eu - ee), E0=E0, fo=fo, E_ups_MeV=m * eu)


def check():
    # LO Coulomb: E = -(CF a)^2/4, |psi0|^2 = 1/(pi a^3) with a = 2/(CF alpha); 1S m alpha^4 pieces (units (CF alpha)^4)
    al = 0.3
    E, fo = solve(al, "LO", 1.0)
    k4 = (CF * al) ** 4
    print("LO check: E", E, "exact", -(CF * al) ** 2 / 4)
    print("  darwin/k4", fo["darwin"] / k4, "exact 1/8;  oo/k4", fo["oo"] / k4, "exact -1/8;  p4/k4", fo["p4"] / k4,
          "exact -5/64;  ss_unit/k4", fo["ss_unit"] / k4, "exact 1/12;  onem/(CF^3 CA al^4)",
          fo["onem"] / (CF ** 3 * CA * al ** 4), "exact -1/4")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        res = tune(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 0.0)
        print(json.dumps(res))
