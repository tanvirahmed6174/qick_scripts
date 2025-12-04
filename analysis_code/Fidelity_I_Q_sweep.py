# -*- coding: utf-8 -*-
"""
Created on Mon Sep  8 10:48:22 2025

@author: Tanvir
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from lmfit import minimize, Parameters, report_fit
from matplotlib.colors import TwoSlopeNorm
from scipy.spatial import cKDTree



QA = np.loadtxt("C:/_Data/datas/20250914/231840_SSR_with_cancelation.txt")
X = QA[0:51, :]
Y = QA[51:102, :]
# Z = QA[153:204, :]
Z_Ig = QA[204:255, :]
Z_Ie = QA[255:306, :]
Z_Qg = QA[306:357, :]
Z_Qe = QA[357:408, :]

x = X[0]
y = Y[:, 0]

def zero_intersection(X, Y, ZI, ZQ):
    # get zero-level contours for both datasets
    csI = plt.contour(X, Y, ZI, levels=[0])
    csQ = plt.contour(X, Y, ZQ, levels=[0])
    curveI = csI.collections[0].get_paths()[0].vertices
    curveQ = csQ.collections[0].get_paths()[0].vertices
    # plt.close()  # no need to display

    # find closest pair of points between curves (approx intersection)
    tree = cKDTree(curveQ)
    dist, idx = tree.query(curveI)
    i_min = np.argmin(dist)
    return tuple(curveI[i_min])  # (x, y)

# ---- Usage ----
xi, yi = zero_intersection(X, Y, Z_Ie-Z_Ig, Z_Qe-Z_Qg)
print(f"Intersection point: I={xi:.3f}, Q={yi:.3f}")

fig, ax = plt.subplots(figsize=(6,5))

# draw pcolormesh and keep its handle
mesh = ax.pcolormesh(
    X, Y, Z_Ie - Z_Ig,
    shading='auto',
    cmap='bwr',
    norm=TwoSlopeNorm(
        vcenter=0,
        vmin=(Z_Ie - Z_Ig).min(),
        vmax=(Z_Ie - Z_Ig).max()
    )
)

# add scatter; it won't affect the colorbar now
ax.scatter(xi, yi, s=100, color='k', edgecolors='white')

# explicitly pass the pcolormesh handle to colorbar
fig.colorbar(mesh, ax=ax, label='Z')

ax.set_title("I_e - I_g")
ax.set_xlabel("Cancel drive I")
ax.set_ylabel("Cancel drive Q")
fig.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(6,5))

# draw pcolormesh and keep its handle
mesh = ax.pcolormesh(
    X, Y, Z_Qe - Z_Qg,
    shading='auto',
    cmap='bwr',
    norm=TwoSlopeNorm(
        vcenter=0,
        vmin=(Z_Qe - Z_Qg).min(),
        vmax=(Z_Qe - Z_Qg).max()
    )
)

# add scatter; it won't affect the colorbar now
ax.scatter(xi, yi, s=100, color='k', edgecolors='white')

# explicitly pass the pcolormesh handle to colorbar
fig.colorbar(mesh, ax=ax, label='Z')

ax.set_title("Q_e - Q_g")
ax.set_xlabel("Cancel drive I")
ax.set_ylabel("Cancel drive Q")
fig.tight_layout()
plt.show()


fig, ax = plt.subplots(figsize=(6,5))

# draw pcolormesh and keep its handle
mesh = ax.pcolormesh(
    X, Y, np.sqrt((Z_Qe - Z_Qg)**2 + (Z_Ie - Z_Ig)**2),
    shading='auto',
    # cmap='bwr',
    # norm=TwoSlopeNorm(
    #     # vcenter=0,
    #     vmin=((Z_Qe - Z_Qg)**2 + (Z_Ie - Z_Ig)**2).min(),
    #     vmax=((Z_Qe - Z_Qg)**2 + (Z_Ie - Z_Ig)**2).max()
    # )
)

# add scatter; it won't affect the colorbar now
ax.scatter(xi, yi, s=100, color='k', edgecolors='white')

# explicitly pass the pcolormesh handle to colorbar
fig.colorbar(mesh, ax=ax, label='Z')

ax.set_title("(Q_e - Q_g)^2 + (I_e - I_g)^2")
ax.set_xlabel("Cancel drive I")
ax.set_ylabel("Cancel drive Q")
fig.tight_layout()
plt.show()

