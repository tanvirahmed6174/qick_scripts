# -*- coding: utf-8 -*-
"""
Created on Sun Mar 31 20:44:22 2024

@author: wanglab2
"""

import numpy as np
# import lmfit
import os
import time
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.pyplot as pl

def S21(x,w0):
    S21 = 1e5/(1j*(x-w0) + k/2)
    return S21

# x = np.linspace(8.02e9, 8.04e9, 1001)
# wg = 8.03e9
# k = 1.2e6

# cavity_g = S21(x,wg)

# ro_freq = 8.0297e9

# ro_g = S21(ro_freq,wg)
# pl.figure(figsize = (10,10))
# pl.plot(cavity_g.real, cavity_g.imag)
# pl.scatter(ro_g.real, ro_g.imag)

# we = 8.029e9
# cavity_e = S21(x,we)

# ro_e = S21(ro_freq,we)

# pl.plot(cavity_e.real, cavity_e.imag)
# pl.scatter(ro_e.real, ro_e.imag)

# wf = 8.028e9
# cavity_f = S21(x,wf)

# ro_f = S21(ro_freq,wf)

# pl.plot(cavity_f.real, cavity_f.imag)
# pl.scatter(ro_f.real, ro_f.imag)

x = np.linspace(8.02e9, 8.04e9, 1001)
wg = 8.031e9
# k = 1.2e6
k = 0.02e6

cavity_g = S21(x,wg)

ro_freq = np.linspace(8.025e9, 8.035e9, 1001)

ro_g = S21(ro_freq,wg)
pl.figure(figsize = (13,4))
pl.subplot(133)
pl.plot(cavity_g.real, cavity_g.imag, '--', color = 'grey')
# pl.scatter(ro_g.real, ro_g.imag)

we = 8.029e9
cavity_e = S21(x,we)
ro_e = S21(ro_freq,we)
# pl.scatter(ro_e.real, ro_e.imag)

dif = abs(ro_e-ro_g)
dif_max = dif.argmax()
print(ro_freq[dif_max])
ro_g_max = S21(ro_freq[dif_max],wg)
ro_e_max = S21(ro_freq[dif_max],we)
pl.scatter(ro_e_max.real, ro_e_max.imag)
pl.scatter(ro_g_max.real, ro_g_max.imag)
pl.xlabel('I')
# pl.ylabel('Q')
# pl.legend()
pl.show()

x = x/1e9
# pl.figure()
pl.subplot(132)
pl.plot(x, -np.angle(ro_e), color = 'tab:green')
pl.plot(x, -np.angle(ro_g), color = 'tab:purple')
pl.xlabel('Frequency')
pl.ylabel('Phase')
plt.tick_params(axis='both', which='both', bottom=False, top=False, left=False, right=False, labelbottom=False, labelleft=False)
# plt.



# pl.figure()
pl.subplot(131)
pl.plot(x, np.abs(ro_e), color = 'tab:green')
pl.plot(x, np.abs(ro_g), color = 'tab:purple')
pl.xlabel('Frequency')

pl.ylabel('Amplitude')
plt.tick_params(axis='both', which='both', bottom=False, top=False, left=False, right=False, labelbottom=False, labelleft=False)

pl.tight_layout()