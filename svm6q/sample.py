"""Metropolis samples of |Psi|^2 for an SVM ground state (Psi explicit in colour singlets x spin-S space).
Outputs per sample: lab positions R, Psi vector (dc, dimS); for 6b also the natural two-triplet partition
(smallest sum of intra-cluster r^2), the 1x1 weight in that partition, and the inter-cluster distance.
usage: python sample.py basis.npz sys order mufac out.npz [nwalk nstep]"""
import sys
import time
import itertools
import numpy as np
import jax
import jax.numpy as jnp
import svm as S
import gfmc_pnrqcd as G

f, name, order, mufac, out = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
nw = int(sys.argv[6]) if len(sys.argv) > 6 else 200
nstep = int(sys.argv[7]) if len(sys.argv) > 7 else 800
sy = S.System(name, order=order, mufac=mufac)
d = np.load(f)
As, Us = d["As"], d["Us"]
E, V = S.canon(d["S"], d["H"])
c = V[:, 0]
N = sy.N
SS = sum(G.two_site_matrix(G.PAULI, G.PAULI, i, j, N, 2) for i in range(N) for j in range(i + 1, N))
S2 = 0.75 * N * np.eye(2 ** N) + 0.5 * SS.real
Sval = {"6b": 0.0, "tetra": 0.0, "bbb": 1.5, "eta": 0.0, "upsilon": 1.0}[name]
w, Uu = np.linalg.eigh(S2)
Bs = Uu[:, np.abs(w - Sval * (Sval + 1)) < 1e-8]
perms = list(G.group_perms(N, G.SYSTEMS[sy.gsys][2]))
Pc = [sy.Bc.T @ G.perm_matrix(p, N, 3) @ sy.Bc for p, s in perms]
Ps = [Bs.T @ G.perm_matrix(p, N, 2) @ Bs for p, s in perms]
sg = [s for p, s in perms]
chi_in_Bs = Bs.T @ sy.chis.T
nrm = np.array([(np.pi ** sy.n / np.linalg.det(A)) ** -0.75 for A in As])
vecs = np.array([[s * np.kron(pc, ps) @ (u.reshape(sy.dc, sy.ds) @ chi_in_Bs.T).reshape(-1)
                  for s, pc, ps in zip(sg, Pc, Ps)] for u in Us]) * (c * nrm)[:, None, None]
Aps = np.array([[T.T @ A @ T for T in sy.T] for A in As])
dimS = Bs.shape[1]
Aps_j, vecs_j = jnp.array(Aps), jnp.array(vecs)


@jax.jit
def psi(x):  # x (W,n,3)
    q = jnp.einsum("wia,kPij,wja->wkP", x, Aps_j, x)
    return jnp.einsum("wkP,kPd->wd", jnp.exp(-0.5 * q), vecs_j)


rng = np.random.default_rng(5)
x = rng.normal(size=(nw, sy.n, 3)) * 6
p = np.array(psi(jnp.array(x)))
lp = np.log(np.sum(p * p, 1))
step = 1.2
xs, ps = [], []
t0 = time.time()
acc = 0
for it in range(nstep):
    y = x + rng.normal(size=x.shape) * step
    py = np.array(psi(jnp.array(y)))
    ly = np.log(np.sum(py * py, 1))
    ok = np.log(rng.uniform(size=nw)) < ly - lp
    x[ok], p[ok], lp[ok] = y[ok], py[ok], ly[ok]
    acc += ok.mean()
    if it >= 200 and it % 10 == 0:
        xs.append(x.copy())
        ps.append(p.copy())
print(f"sampling done in {time.time()-t0:.0f}s, acceptance {acc/nstep:.2f}")
xs = np.concatenate(xs)
ps = np.concatenate(ps).reshape(-1, sy.dc, dimS)
Jp = np.linalg.pinv(sy.J)
R = np.einsum("Ni,wia->wNa", Jp, xs)
res = dict(R=R, psi=ps, Bc=sy.Bc, E0=E[0], Cp=sy.Cp, pairs=np.array(sy.pairs), anti=np.array(sy.anti), alpha=sy.alpha)
if name == "6b":
    eps = G.colour_tensor("6b", "1x1").reshape(-1)
    parts, cvecs = [], []
    for tri in itertools.combinations(range(6), 3):
        if 0 not in tri:
            continue
        rest = tuple(i for i in range(6) if i not in tri)
        perm = np.array(tri + rest)
        # colour state eps(tri) eps(rest): (P chi)[x] = chi[x[perm]] places eps on these slots
        cv = sy.Bc.T @ (G.perm_matrix(perm, 6, 3) @ eps)
        e3 = G.eps3()
        letters = "abcdef"
        ref = np.einsum(f"{''.join(letters[i] for i in tri)},{''.join(letters[i] for i in rest)}->abcdef", e3, e3).reshape(-1)
        assert np.allclose(G.perm_matrix(perm, 6, 3) @ eps, ref)
        parts.append((tri, rest))
        cvecs.append(cv / np.linalg.norm(cv))
    cvecs = np.array(cvecs)
    w11, dist, best = [], [], []
    for Rw, pw in zip(R, ps):
        cost = [sum(np.sum((Rw[i] - Rw[j]) ** 2) for cl in pr for i, j in itertools.combinations(cl, 2)) for pr in parts]
        k = int(np.argmin(cost))
        tri, rest = parts[k]
        w11.append(np.sum((cvecs[k] @ pw) ** 2) / np.sum(pw ** 2))
        dist.append(np.linalg.norm(Rw[list(tri)].mean(0) - Rw[list(rest)].mean(0)))
        best.append(k)
    res.update(w11=np.array(w11), dist=np.array(dist), part=np.array(best))
    # check the partition colour vectors: tri = (0,1,2) must equal the reference 1x1
    assert abs(abs(cvecs[0] @ sy.colour_vec("1x1")) - 1) < 1e-10
    w11 = np.array(w11)
    print(f"1x1 weight in the natural partition: mean {w11.mean():.4f} +- {w11.std()/np.sqrt(len(w11)/10):.4f}; "
          f"hidden colour {1-w11.mean():.4f}")
    q = np.percentile(dist, [10, 25, 50, 75, 90])
    print(f"inter-cluster distance |CM1-CM2|: mean {np.mean(dist):.2f}, rms {np.sqrt(np.mean(np.array(dist)**2)):.2f}, "
          f"percentiles 10/25/50/75/90 = {np.round(q, 2)}")
np.savez(out, **res)
print("samples", len(R))
