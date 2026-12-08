"""Tune (m_b pole, alpha_s(mu_p)) per scheme variation to M(Upsilon(1S)) and M(eta_b(1S)) with the
full Hamiltonian: static (order) + all first-order m alpha^4 terms.  M_S = m (2 + eps_S(alpha)),
eps in units of m from the SVM meson solve.  The ratio fixes alpha, then m follows.
usage: python tune.py ORDER MUFAC [dM_hf shift in MeV]
"""
import json
import math
import sys

import numpy as np
from scipy.optimize import brentq

import gens
import svm as S

M_UPS, M_ETA = 9460.40, 9398.7   # PDG MeV; eta_b(1S) +- 2.0, Upsilon(1S) +- 0.1
FO = ["onem", "darwin", "ss", "ann", "p4", "oo"]


def eps(name, alpha, order, mufac, K=60):
    sy = S.System(name, alpha=alpha, order=order, mufac=mufac)
    m = S.SVM(sy, gens.generic(sy, 0.01, 300), np.random.default_rng(1), ncand=20)
    while m.K < K and not m.stalled:
        m.grow(min(20, K - m.K))
    for _ in range(2):
        m.refine(range(m.K))
    E0, o = S.first_order(sy, m)
    return E0, {k: float(o[k]) for k in FO}


_memo = {}


def total(name, alpha, order, mufac):
    """H0 is spin independent: Upsilon shares the eta wavefunction; sigma.sigma = +1 (S=1) vs -3 (S=0).
    Tensor and spin-orbit vanish at first order for L = 0; octet annihilation vanishes on a singlet."""
    key = (alpha, order, mufac)
    if key not in _memo:
        _memo[key] = eps("eta", alpha, order, mufac)
    E0, o = _memo[key]
    o = dict(o)
    if name == "upsilon":
        o["ss"] = -o["ss"] / 3
    return E0 + sum(o.values()), E0, o


def main():
    order, mufac = sys.argv[1], float(sys.argv[2])
    shift = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    m_eta = M_ETA - shift
    target = M_UPS / m_eta
    cache = {}

    def f(a):
        eu, _, _ = total("upsilon", a, order, mufac)
        ee, _, _ = total("eta", a, order, mufac)
        cache[a] = (eu, ee)
        return (2 + eu) / (2 + ee) - target

    lo, hi = 0.15, 0.45
    a = brentq(f, lo, hi, xtol=1e-6)
    eu, E0u, ou = total("upsilon", a, order, mufac)
    ee, E0e, oe = total("eta", a, order, mufac)
    m = M_UPS / (2 + eu)
    res = dict(order=order, mufac=mufac, eta_shift=shift, alpha=a, m_b=m, mu_p_GeV=4 * a * m * mufac / 1000,
               hf_MeV=m * (eu - ee), eps_ups=eu, eps_eta=ee, E0_ups=E0u, E0_eta=E0e, fo_ups=ou, fo_eta=oe)
    print(json.dumps(res), flush=True)
    tag = f"{order}_mu{mufac:g}" + (f"_hf{shift:+g}" if shift else "")
    json.dump(res, open(f"out/tune_{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
