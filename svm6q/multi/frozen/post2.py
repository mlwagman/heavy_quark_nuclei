"""U(R) from the frozen-cluster grid, radial problem, Bargmann integral: python post2.py system polyset mu [seed]"""
import numpy as np, glob, sys, json
from radial import make_U, ground, critical_lambda

KEYS = ['h', 'S', 'T', 'EL', 'Vint', 'VAB', 'b2']


def emin(m):
    K = len(m['h'])
    h = m['h']; S = m['S']
    H = m['T'] + m['EL'] + m['Vint'] + m['VAB']
    ev, U = np.linalg.eigh(S)
    keep = ev > 1e-9 * ev.max()
    X = U[:, keep] / np.sqrt(ev[keep])
    Hb = X.T @ H @ X; hb = X.T @ h
    full = np.zeros((len(hb) + 1,) * 2)
    full[0, 1:] = hb; full[1:, 0] = hb; full[1:, 1:] = Hb
    w, v = np.linalg.eigh(full)
    return w[0], 1 - v[0, 0] ** 2


def load(system, polyset, seed=0):
    rows = []
    for f in sorted(glob.glob(f'grid_out2/{system}_{polyset}_R*_s{seed}.npz')):
        z = np.load(f)
        m = {k: z[k] for k in KEYS}
        E, P88 = emin(m)
        nb = z['batch_h'].shape[0]
        G = 10
        jk = []
        for g in np.array_split(np.arange(nb), G):
            keep = np.setdiff1d(np.arange(nb), g)
            jk.append(emin({k: z['batch_' + k][keep].mean(0) for k in KEYS})[0])
        jk = np.array(jk)
        rows.append(dict(R=float(z['R']), U=E, err=float(np.sqrt((G - 1) / G * np.sum((jk - jk.mean()) ** 2))), P88=P88))
    return sorted(rows, key=lambda r: r['R'])


if __name__ == '__main__':
    system, polyset, mu = sys.argv[1], sys.argv[2], float(sys.argv[3])
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    rows = load(system, polyset, seed)
    R = np.array([r['R'] for r in rows]); U = np.array([r['U'] for r in rows])
    for r in rows:
        print('R=%5.2f U=%+.4e (%.1e) P88=%.3f' % (r['R'], r['U'], r['err'], r['P88']))
    Uf = make_U(R, U)
    Rq = np.linspace(0, 60, 600001)
    barg = 2 * mu * np.trapezoid(Rq * np.abs(Uf(Rq)), Rq)
    E = ground(Uf, mu); lc = critical_lambda(Uf, mu)
    print(f'{system} {polyset} mu={mu}: Bargmann 2mu int R|U| = {barg:.3f}  E(lam=1) = {E:.5f}  lam_c = {lc:.3f}')
    json.dump(dict(rows=rows, mu=mu, bargmann=barg, E=E, lam_c=lc), open(f'post2_{system}_{polyset}.json', 'w'), indent=1)
