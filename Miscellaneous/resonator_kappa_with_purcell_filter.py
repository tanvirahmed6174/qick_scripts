# -*- coding: utf-8 -*-
"""
Created on Wed Oct  1 13:27:26 2025

@author: Tanvir
"""

import numpy as np
import matplotlib.pyplot as plt

def kappa_r(g, delta, kappa_f):
    M = np.array([[0, g],
                  [g, delta - 1j*kappa_f/2]])
    eigvals = np.linalg.eigvals(M)
    return -2 * np.imag(eigvals)

g = 50.0
# g = 15.0

kappa_f = 150

delta_list = np.linspace(-100, 100, 500)
kappa_r_1 = []
kappa_r_2 = []

for d in delta_list:
    vals = kappa_r(g, d, kappa_f)
    kappa_r_1.append(vals[0])
    kappa_r_2.append(vals[1])

plt.plot(delta_list, kappa_r_1, label=r'$\kappa_{r,1}$')
plt.plot(delta_list, kappa_r_2, label=r'$\kappa_{r,2}$')
plt.axhline(0, color='k', linestyle='--', linewidth=0.8)
plt.xlabel(r'$\delta$')
plt.ylabel(r'$\kappa_r$')
plt.title(r'$\kappa_r$ vs $\delta$ (g=%.2f, $\kappa_f$=%.2f)' % (g, kappa_f))
plt.legend()
plt.grid(True)
plt.show()
