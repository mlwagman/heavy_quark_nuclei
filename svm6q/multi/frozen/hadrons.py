"""Exact samplers of |psi|^2 for the free hadrons (CM at origin), units m=1, alpha=1.5.

meson (eta): psi ~ exp(-r), r = |x_Q - x_Qbar|; exact ground state, E=-1.
baryon (Omega): psi ~ exp(-beta sum r_ij); beta=1/2 satisfies all cusp conditions.
  |psi|^2 = exp(-sum r_ij) is sampled exactly through perimeter coordinates
  z1=r12+r13-r23 etc. (density ~ (z1+z2)(z1+z3)(z2+z3) exp(-sum z), a Gamma mixture).
"""
import numpy as np

ALPHA = 1.5


def random_rotations(n, rng):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.empty((n, 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - z * w); R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w); R[:, 2, 1] = 2 * (y * z + x * w); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def sample_meson(n, rng):
    r = rng.gamma(3.0, 0.5, size=n)
    u = rng.normal(size=(n, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    rel = r[:, None] * u
    pos = np.stack([rel / 2, -rel / 2], axis=1)  # (n, 2, 3): Q, Qbar
    EL = -np.ones(n)
    return pos, EL


def sample_baryon(n, rng):
    # mixture: 6 perms of exponents (2,1,0) with weight 2 each, (1,1,1) with weight 2
    perms = [(2, 1, 0), (2, 0, 1), (1, 2, 0), (0, 2, 1), (1, 0, 2), (0, 1, 2), (1, 1, 1)]
    wts = np.array([2, 2, 2, 2, 2, 2, 2], float); wts /= wts.sum()
    comp = rng.choice(len(perms), size=n, p=wts)
    ex = np.array(perms)[comp]  # (n,3)
    z = rng.gamma(ex + 1.0, 1.0)
    r12 = (z[:, 0] + z[:, 1]) / 2
    r13 = (z[:, 0] + z[:, 2]) / 2
    r23 = (z[:, 1] + z[:, 2]) / 2
    x3 = (r12 ** 2 + r13 ** 2 - r23 ** 2) / (2 * r12)
    y3 = np.sqrt(np.clip(r13 ** 2 - x3 ** 2, 0, None))
    pos = np.zeros((n, 3, 3))
    pos[:, 1, 0] = r12
    pos[:, 2, 0] = x3; pos[:, 2, 1] = y3
    pos -= pos.mean(axis=1, keepdims=True)
    R = random_rotations(n, rng)
    pos = np.einsum('nab,npb->npa', R, pos)
    # local energy for beta=1/2: E_L = -3/4 - (1/4) sum cos(theta_i)
    c1 = (r12 ** 2 + r13 ** 2 - r23 ** 2) / (2 * r12 * r13)
    c2 = (r12 ** 2 + r23 ** 2 - r13 ** 2) / (2 * r12 * r23)
    c3 = (r13 ** 2 + r23 ** 2 - r12 ** 2) / (2 * r13 * r23)
    EL = -0.75 - 0.25 * (c1 + c2 + c3)
    return pos, EL


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    n = 4_000_000
    pos, EL = sample_baryon(n, rng)
    print('baryon <E_L> (beta=1/2) = %.6f +- %.6f   (exact -1.0717794)' % (EL.mean(), EL.std() / np.sqrt(n)))
    rij = [np.linalg.norm(pos[:, i] - pos[:, j], axis=1) for i, j in ((0, 1), (0, 2), (1, 2))]
    S = sum(1 / r for r in rij).mean()
    Csum = (-4 * (EL + 0.75)).mean()
    # E(beta) under scaling: E = (2b-1)(2b) S - b^2 (3 + C)
    bopt = 2 * S / (8 * S - 2 * (3 + Csum))
    Eb = lambda b: (2 * b - 1) * 2 * b * S - b * b * (3 + Csum)
    print('  <sum 1/r_ij> = %.5f, <sum cos> = %.5f, beta_opt = %.5f, E(beta_opt) = %.6f' % (S, Csum, bopt, Eb(bopt)))
    rcm2 = (pos ** 2).sum(-1).mean()
    print('  rms quark distance from CM = %.4f, <r_ij> = %.4f, <1/r_ij> = %.4f, <r_ij^2> = %.4f' % (
        np.sqrt(rcm2), np.mean(rij[0]), np.mean(1 / rij[0]), np.mean(rij[0] ** 2)))
    print('  <sum_i x_i^2> = %.4f   (Q = 2 sum x^2 = %.4f)' % ((pos ** 2).sum(-1).sum(-1).mean(), 2 * (pos ** 2).sum(-1).sum(-1).mean()))
    print('  <s>=<sum r_ij> = %.4f' % (sum(rij).mean()))
    pos, EL = sample_meson(n, rng)
    r = np.linalg.norm(pos[:, 0] - pos[:, 1], axis=1)
    print('meson: <r>=%.4f <r^2>=%.4f <1/r>=%.4f rms quark dist from CM = %.4f' % (
        r.mean(), (r ** 2).mean(), (1 / r).mean(), np.sqrt((pos ** 2).sum(-1).mean())))
