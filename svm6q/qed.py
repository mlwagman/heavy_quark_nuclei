"""First-order QED shift of E_6b - 2E_Omega: alpha_em e_q^2 [<sum_15 1/r>_6b - 2 <sum_3 1/r>_Omega], from |Psi|^2 samples.
Samples in units 1/m.  usage: python qed.py s6b.npz sbbb.npz m_GeV"""
import sys, itertools, numpy as np
d6, d3, m = np.load(sys.argv[1]), np.load(sys.argv[2]), float(sys.argv[3])
def invr(R, N):
    return np.array([sum(1 / np.linalg.norm(x[i] - x[j]) for i, j in itertools.combinations(range(N), 2)) for x in R])
R6 = d6["R"].reshape(-1, 6, 3); R3 = d3["R"].reshape(-1, 3, 3)
s6, s3 = invr(R6, 6), invr(R3, 3)
def err(x, nb=20):
    b = np.array_split(x, nb); mu = np.array([v.mean() for v in b]); return mu.std(ddof=1) / np.sqrt(nb)
D = s6.mean() - 2 * s3.mean(); De = np.hypot(err(s6), 2 * err(s3))
aem, hbarc = 1 / 137.036, 0.1973269804
for q, e2 in (("b", 1 / 9), ("c", 4 / 9)):
    dE = aem * e2 * D * m * 1000          # <1/r> in units of m -> MeV
    print(f"{q} (m={m} GeV): Delta<sum 1/r> = {D:.4f}({De:.4f}) m ; Delta E_QED = {dE:+.2f}({aem*e2*De*m*1000:.2f}) MeV ; net charges Q_A Q_B = {9*e2:.0f}")
