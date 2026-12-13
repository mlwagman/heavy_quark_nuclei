"""Radial s-wave problem in the cluster separation R with an adiabatic potential U(R)."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import eigh_tridiagonal


def make_U(Rg, Ug, tail_power=6):
    Rg = np.asarray(Rg, float); Ug = np.asarray(Ug, float)
    o = np.argsort(Rg); Rg, Ug = Rg[o], Ug[o]
    Ug = np.minimum(Ug, -1e-14)
    f = PchipInterpolator(Rg, np.log(-Ug))
    Rm, Um = Rg[-1], Ug[-1]

    def U(R):
        R = np.asarray(R, float)
        out = np.where(R <= Rm, -np.exp(f(np.clip(R, Rg[0], Rm))), Um * (Rm / np.maximum(R, 1e-9)) ** tail_power)
        return out
    return U


def ground(U, mu, lam=1.0, L=80.0, h=0.004):
    R = np.arange(1, int(L / h)) * h
    d = 1 / (mu * h * h) + lam * U(R)
    e = -np.ones(len(R) - 1) / (2 * mu * h * h)
    w = eigh_tridiagonal(d, e, select='i', select_range=(0, 0), eigvals_only=True)
    return w[0]


def nodes_zero_energy(U, mu, lam, L=200.0, h=0.002):
    """count nodes of the E=0 solution (Numerov), plus one if the asymptotic line crosses zero beyond L"""
    R = np.arange(0, int(L / h) + 1) * h
    k2 = -2 * mu * lam * U(np.maximum(R, 1e-9))  # u'' = -k2 u
    u = np.zeros_like(R); u[1] = h
    c = h * h / 12
    for n in range(1, len(R) - 1):
        u[n + 1] = (2 * u[n] * (1 - 5 * c * k2[n]) - u[n - 1] * (1 + c * k2[n - 1])) / (1 + c * k2[n + 1])
    nn = np.sum(np.sign(u[1:-1]) != np.sign(u[2:]))
    slope = (u[-1] - u[-2]) / h
    if slope * u[-1] < 0:
        nn += 1
    a_s = R[-1] - u[-1] / slope
    return nn, a_s


def critical_lambda(U, mu, lo=0.01, hi=100.0, it=50):
    for _ in range(it):
        mid = np.sqrt(lo * hi)
        if nodes_zero_energy(U, mu, mid)[0] >= 1:
            hi = mid
        else:
            lo = mid
    return np.sqrt(lo * hi)


def lam_for_binding(U, mu, EB, lo=0.01, hi=100.0, it=40):
    for _ in range(it):
        mid = np.sqrt(lo * hi)
        if ground(U, mu, mid) < -EB:
            hi = mid
        else:
            lo = mid
    return np.sqrt(lo * hi)
