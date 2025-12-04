# -*- coding: utf-8 -*-
"""
Created on Thu Mar 21 14:11:15 2024

@author: user
"""
from scipy import signal
import lmfit
import os
import time
from datetime import datetime
start_time = datetime.now()
from matplotlib import gridspec
import matplotlib.pyplot as plt
import numpy as np

def linear_fit(params, x, data):
    est = params['m']*x + params['b']
    return (data-est)

# data = np.loadtxt('C:/_data/datas/20240321/163332weep_data_T1_T2_freq.txt')
# data = np.loadtxt('C:/_Data/datas/20250408/102346_sweep_result.txt')
# data0 = np.loadtxt('C:/_Data/datas/20250129/000215_sweep_result.txt')
# data1 = np.loadtxt('C:/_Data/datas/20250129/094536_sweep_result.txt')
# data2 = np.loadtxt('C:/_Data/datas/20250129/115208_sweep_result.txt')
data = np.loadtxt('C:/_Data/datas/20250218/174017_sweep_result.txt')


# data0 = np.loadtxt('C:/_Data/datas/20250423/061150_sweep_result.txt')
# data1 = np.loadtxt('C:/_Data/datas/20250423/093518_sweep_result.txt')
# data2 = np.loadtxt('C:/_Data/datas/20250423/101502_sweep_result.txt')
# data3 = np.loadtxt('C:/_Data/datas/20250423/114749_sweep_result.txt')

# data1 = np.loadtxt('C:/_Data/datas/20250413/162120_sweep_result.txt')
# data2 = np.loadtxt('C:/_Data/datas/20250413/211208_sweep_result.txt')



# data = np.concatenate([data0, data1,data2,data3])
# data = np.concatenate([data1,data2])
# data = np.loadtxt('C:/_Data/datas/20250506/162519_sweep_result.txt')
# data = np.loadtxt('C:/_Data/datas/20250520/125413_sweep_result.txt')


# data = data[:29]
# data = np.concatenate([data0, data1,data2])
# Xx = data[:,0]
# yx4 = data[:,1]
# yxs4 = data[:,2]
# yx1 = data[:,3]
# yxs1 = data[:,4]
# yx5 = data[:,5]
# yxs5 = data[:,6]

Xx = data[:,0] ##current
yx4 = data[:,1]  ## qubit frequency
yx1 = data[:,2] ## T1
yx6 = data[:,3] ## T2
yx5 = data[:,4]  ##T2 echo

# Xx = data[:,0] ##current temperary due to lack of qubit frequency
# yx4 = np.array([407.458,407.416,407.447,407.446,407.490,407.508,407.394,407.411,407.450,407.423,407.483,
#                 407.461,407.471,407.453,407.423,407.430,407.477,407.526,407.488,407.487,407.543])
# yx1 = data[:,1] ## T1
# yx6 = data[:,2] ## T2
# yx5 = data[:,3]  ##T2 echo

# half_flux_current  = -2.0612
# zero_flux_current = -4.446

# half_flux_current = 17
# zero_flux_current = -4.5

half_flux_current  = 1.6365
zero_flux_current = -1.6

# half_flux_current  = 5.522
# zero_flux_current = 0.0

phi = -(Xx-half_flux_current)/(zero_flux_current-half_flux_current)/2+0.5
# phi = Xx

df_dphi = np.diff(yx4)/np.diff(phi)/1000

# index = [True]*len(Xx)

# index = np.logical_and(index, yx4<408)# T2E<2T1
# # index = np.logical_and(index, yx1>5)
# # index = np.logical_and(index, df_dphi>-0.5)



# Xx = Xx[index]  ##current
# yx4 = yx4[index]  ## qubit frequency
# # yxs4 = yxs4[index]
# yx1 = yx1[index]  ## T1
# # yxs1 = yxs1[index]
# yx6 = yx6[index] ## T2
# yx5 = yx5[index]   ##T2 echo
# # yxs5 = yxs5[index]
# phi = phi[index]

coeffs = np.polyfit(phi, yx4, deg=3)
fit_fn = np.poly1d(coeffs)

slope_fn = np.polyder(fit_fn)
slopes = slope_fn(phi)
plt.figure()
plt.scatter(phi, yx4, label='Data')
plt.plot(phi, fit_fn(phi), color='orange', label='Fitted Line')


# plt.figure()
# plt.plot(yx4[0:-1],df_dphi)
# plt.plot(yx4[0:],slope_fn(phi)/1000)
# plt.xlabel('frequency')
# plt.ylabel('df/dphi')


#take the fitting result to be df_dphi
df_dphi = slope_fn(phi)/1000

index = [True]*len(Xx)
# index = abs(np.diff(yx4))<4
# # index = np.concatenate([[True],np.logical_or(index[:-1],index[1:]),[True]])
# index = np.concatenate([index[:],[True]])

index = np.logical_and(index, yx5<2*yx1)# T2E<2T1
index = np.logical_and(index, yx1>5)
index = np.logical_and(index, yx5>3)

# index = np.logical_and(index, df_dphi>-0.5)



Xx = Xx[index]  ##current
yx4 = yx4[index]  ## qubit frequency
# yxs4 = yxs4[index]
yx1 = yx1[index]  ## T1
# yxs1 = yxs1[index]
yx6 = yx6[index] ## T2
yx5 = yx5[index]   ##T2 echo
# yxs5 = yxs5[index]
phi = phi[index]

# df_dphi = df_dphi[index[0:-1]]
df_dphi = df_dphi[index]

fq_max = np.max(yx4)
ifq_max = np.argmax(yx4)

# phi = np.arccos((yx4+Ec)**2/(fq_max + Ec)**2)/np.pi

# phi[:ifq_max] = - phi[:ifq_max]


plt.figure(figsize=(6,5))

# plt.figure(figsize=(12,8))

# plt.subplot(221)
# plt.scatter(phi,yx4 ,marker = 'o') 
# # plt.legend() 
# # plt.xlabel("current")
# plt.xlabel(r'$\Phi_{ext}/\Phi_{0}$')
# plt.ylabel("Frequency (MHz)")

# plt.subplot(222)
# plt.scatter(phi,yx1 ,marker = 'o',label = 'T1') 
# plt.legend() 
# plt.xlabel(r'$\Phi_{ext}/\Phi_{0}$')
# plt.ylabel("T1 ($\mu$s)")
# plt.subplot(223)
# plt.scatter(phi,yx5 ,marker = 'o', label = 'T2E ($\mu$s)') 
# # plt.scatter(phi,yx6 ,marker = 'o', label = 'T2 ($\mu$s)') 
# plt.legend() 
# plt.ylim(np.min(yx5)-5,np.max(yx5)+5)

# plt.ylabel("T2 ($\mu$s)")
# plt.xlabel(r'$\Phi_{ext}/\Phi_{0}$')

# plt.subplot(224)
Gamma_phi=1/np.array(yx5)-1/np.array(yx1)/2

# Gamma_phi_err = np.sqrt(1/(yx5)**2 * (yxs5/yx5)**2 + 1/4/(yx4)**2 * (yxs4/yx4)**2)
# phi = np.arccos((yx4+Ec)**2/(fq_max + Ec)**2)/np.pi
# df_dphi = (fq_max + Ec)*1/2*(np.cos(phi * np.pi))**(-1/2) *(-np.sin(phi*np.pi))/1000 * np.pi



# plt.scatter(df_dphi,Gamma_phi[:-1],marker = 'o') 
plt.scatter(df_dphi,Gamma_phi,marker = 'o') 

# plt.xlabel(r'$\Phi_{ext}/\Phi_{0}$')
plt.xlabel(r'$df_q/d\Phi_{ext}$')
plt.ylabel('Purely dephaing rate')

# m, b = np.polyfit(np.abs(df_dphi), Gamma_phi[:-1], 1)
m, b = np.polyfit(np.abs(df_dphi), Gamma_phi, 1)

params = lmfit.Parameters()
params.add('m',value=m)
params.add('b', value=0)#,vary = False)
# result1 = lmfit.minimize(linear_fit, params, args=(np.abs(df_dphi), Gamma_phi[:-1]))
result1 = lmfit.minimize(linear_fit, params, args=(np.abs(df_dphi), Gamma_phi))


lmfit.report_fit(result1.params)
m = result1.params['m'].value
b = result1.params['b'].value
plt.plot(df_dphi[df_dphi>=0], m*df_dphi[df_dphi>=0]+b,label=r"k=(%.2f +/- %.2f)$\mu \Phi_{0}$,"%(m*1000,result1.params['m'].stderr*1000))
plt.plot(df_dphi[df_dphi<=0], -m*df_dphi[df_dphi<=0]+b,label = r" $\sqrt{A_{\phi}}$ = %.2f +/- %.2f $\mu \Phi_{0}$"%(m*1000/2/3.14/np.sqrt(np.log(2)),result1.params['m'].stderr*1000/2/3.14/np.sqrt(np.log(2))))

plt.legend()
# fig.tight_layout() 
date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_T1T2ECHOMANY.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)

kwargs = dict()
plt.savefig(fn, **kwargs)
    
  


