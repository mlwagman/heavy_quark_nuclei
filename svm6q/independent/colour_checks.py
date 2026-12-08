"""Colour-algebra sanity checks built from Gell-Mann matrices."""
import numpy as np
from ecg import gellmann, two_body
from six import geo, cs
T = gellmann() / 2
t2 = sum(np.kron(T[a], T[a]) for a in range(8))
P = np.zeros((9, 9))
for i in range(3):
    for j in range(3):
        P[3 * i + j, 3 * j + i] = 1
print('Fierz: |sum_a T^a x T^a - (P/2 - 1/6)| =', np.abs(t2 - (P / 2 - np.eye(9) / 6)).max())
print('Tr(T^a T^b) = delta/2:', np.abs(np.einsum('aij,bji->ab', T, T) - np.eye(8) / 2).max())
tot = cs.TT.sum(0)
print('sum_{i<j} T_i.T_j on 6q singlets = -4*1 :', np.abs(tot + 4 * np.eye(5)).max())
w = np.linalg.eigvalsh(cs.TT[0])
print('T_1.T_2 eigenvalues on singlets (expect -2/3 [3bar] and +1/3 [6]):', np.round(w, 6))
