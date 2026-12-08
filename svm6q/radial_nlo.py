"""Exact 2-body QQbar singlet with c alpha_V(r)/r (same coupling as svm.System): finite differences + Richardson."""
import sys, numpy as np
from scipy.linalg import eigh_tridiagonal
import svm as S
order = sys.argv[1]
sy = S.System('eta', order=order)
def E(h, Rmax=400):
    r = np.arange(1, int(Rmax/h))*h
    V = -4/3*sy.alpha_V(r)/r
    w,_ = eigh_tridiagonal(2/h**2+V, -np.ones(len(r)-1)/h**2, select='i', select_range=(0,0))
    return w[0]
e1,e2,e3 = E(0.02),E(0.01),E(0.005)
r12 = (4*e2-e1)/3; r23=(4*e3-e2)/3
print(order, 'h=.02,.01,.005:', e1,e2,e3, ' Richardson:', r12, r23, ' R2:', (16*r23-r12)/15)
