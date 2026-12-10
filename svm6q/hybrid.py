"""Variational bound for a mixed-flavour six-quark state in the union of two bases:
flavour-antisymmetrised functions A_G[g u chi] (a flavour.py basis) and fully antisymmetrised functions A_6[g u chi]
(the equal-mass 6b basis, rescaled to the harmonic-mean mass).

Both are valid trial functions, since a function antisymmetric under all 720 permutations is antisymmetric within each
flavour.  With Phi = A_G psi / |G|^1/2 and Psi = A_6 phi / 720^1/2 (H commutes with A_G, A_G A_6 = |G| A_6):
  <Phi|O|Phi'> = <psi|O A_G|psi'>,   <Phi|O|Psi> = (|G|/720)^1/2 <psi|O A_6|phi>,
  <Psi|H|Psi'> = <phi|Hbar A_6|phi'>,   Hbar = (1/720) sum_P P H P^-1 = T(mbar) + V,  1/mbar = mean of 1/m_i.
Spin: the flavour functions carry the flavour spins (S_b, S_c) of the flavour.py run coupled to total S = 0 (which leaves
their matrix elements unchanged), the fully antisymmetrised ones the S = 0 vector of the 6b system; the cross block uses
both as a two-dimensional spin space.
Colour vectors are converted between machines through the full 3^6 colour space (bases from eigh are build dependent).
usage: python hybrid.py group.npz group.json group_Bc.npz six.npz six_Bc.npz out.json"""
import json
import math
import sys
import time

import numpy as np
import jax.numpy as jnp

import svm as S

fG, fGj, fGbc, f6, f6bc, out = sys.argv[1:7]
if fGj.endswith(".json"):
    info = json.load(open(fGj))
else:                                   # header of a running flavour.py log
    h = open(fGj).readline()
    info = json.loads(h.split("args ")[1])
    thr = json.loads(h.split("thresholds ")[1].split("  lowest")[0])
    info["Ethr"] = min(thr.values())
dG, d6 = np.load(fG), np.load(f6)
nb, rho, alpha = info["nb"], info["rho"], info["alpha"]
mass = np.array([1.0] * nb + [rho] * (6 - nb))
mbar = 1 / np.mean(1 / mass)
groups = [g for g in ([list(range(nb)), list(range(nb, 6))]) if len(g) > 1]
gsp = [(n, s_) for n, s_ in ((nb, info["sb"]), (6 - nb, info["sc"])) if n > 0]
chiG = S.group_spin(gsp, True)
chi6 = S.G.spin_vector(6, "6b")
syG = S.System("6b", alpha=alpha, order="LO", masses=mass, groups=groups, chis=chiG[None])     # flavour antisymmetriser
syF = S.System("6b", alpha=alpha, order="LO", masses=mass, chis=np.array([chiG, chi6]))        # 720 permutations
syM = S.System("6b", alpha=alpha, order="LO", masses=[mbar] * 6)                                # 720, mass mbar
Bc = syG.Bc
conv = lambda f: Bc.T @ np.load(f)["Bc"]                                        # other machine's colour basis -> this one
AG, UG = dG["As"], dG["Us"] @ conv(fGbc).T
A6, U6 = d6["As"] * mbar ** 2, d6["Us"] @ conv(f6bc).T
nG, n6 = len(AG), len(A6)
ldG = np.array([np.linalg.slogdet(A)[1] for A in AG])
ld6 = np.array([np.linalg.slogdet(A)[1] for A in A6])
t0 = time.time()

# flavour block, recomputed with the S = 0 spin vector; must equal the stored one (same spin sector)
SGG, HGG = S.full_matrices(syG, AG, UG)
dev = np.abs(SGG - dG["S"]).max() / np.abs(dG["S"]).max()
print(f"G block {nG}: deviation from stored {dev:.2e}  t={time.time() - t0:.0f}s", flush=True)
# cross block
SG6, HG6 = np.zeros((nG, n6)), np.zeros((nG, n6))
UG2, U62 = np.kron(UG, [1.0, 0.0]), np.kron(U6, [0.0, 1.0])
for l in range(n6):
    Bp = syF.perm_B(jnp.array(A6[l]))
    for a, b in S._chunks(nG):
        A, ld, U, k = S._pad(AG, ldG, UG2, a, b, 5, syF.D)
        s, h = syF.h0_block(A, ld, U, Bp, ld6[l], jnp.array(U62[l]))
        SG6[a:b, l], HG6[a:b, l] = np.asarray(s)[:k], np.asarray(h)[:k]
print(f"cross block t={time.time() - t0:.0f}s", flush=True)
S66, H66 = S.full_matrices(syM, A6, U6)
print(f"6 block t={time.time() - t0:.0f}s", flush=True)
f = math.sqrt(syG.nP / 720)
Sm = np.block([[SGG, f * SG6], [f * SG6.T, S66]])
Hm = np.block([[HGG, f * HG6], [f * HG6.T, H66]])
E6 = S.canon(S66, H66)[0][0]
EG = S.canon(SGG, HGG)[0][0]
E = S.canon(Sm, Hm)[0][0]
dn = np.sqrt(np.diag(Sm))
smin = np.linalg.eigvalsh(Sm / np.outer(dn, dn))[0]
print("lowest eigenvalue of the normalised overlap matrix", smin)
Ethr = info["Ethr"]
res = dict(nb=nb, rho=rho, alpha=alpha, mbar=mbar, KG=nG, K6=n6, E_group=EG, E_six=E6, E_hybrid=E, Ethr=Ethr,
           ratio_group=100 * (Ethr - EG) / abs(Ethr), ratio_six=100 * (Ethr - E6) / abs(Ethr),
           ratio_hybrid=100 * (Ethr - E) / abs(Ethr), G_block_dev=dev, overlap_min_eig=smin)
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
