"""Meson basis (2-body SVM, LO) for GFMC threshold checks: python make_meson.py m_q m_qbar out.npz"""
import sys

import numpy as np

import svm as S
import gens

mq, mqb, out = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
sy = S.System("eta", alpha=0.3, order="LO", masses=[mq, mqb])
m = S.SVM(sy, gens.generic(sy, 0.02, 200), np.random.default_rng(7), ncand=20)
while m.K < 40 and not m.stalled:
    m.grow(10)
m.save(out)
mu = mq * mqb / (mq + mqb)
print("meson", mq, mqb, "E", m.E[0], "exact", -mu * (4 / 3 * 0.3) ** 2 / 2)
