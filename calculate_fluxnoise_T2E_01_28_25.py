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
# data = np.loadtxt('C:/_Data/datas/20250206/120247_sweep_result.txt')
# data0 = np.loadtxt('C:/_Data/datas/20250129/000215_sweep_result.txt')
# data1 = np.loadtxt('C:/_Data/datas/20250129/094536_sweep_result.txt')
# data2 = np.loadtxt('C:/_Data/datas/20250129/115208_sweep_result.txt')
# data = np.loadtxt('C:/_Data/datas/20250206/190429_sweep_result.txt')
data = np.loadtxt('C:/_Data/datas/20250218/174017_sweep_result.txt')
# data = np.loadtxt('C:/_Data/datas/20250219/125452_sweep_result.txt')

# data0 = np.loadtxt('C:/_Data/datas/20250423/061150_sweep_result.txt')
# data1 = np.loadtxt('C:/_Data/datas/20250423/093518_sweep_result.txt')
# data2 = np.loadtxt('C:/_Data/datas/20250423/101502_sweep_result.txt')
# data3 = np.loadtxt('C:/_Data/datas/20250423/114749_sweep_result.txt')

# data1 = np.loadtxt('C:/_Data/datas/20250413/162120_sweep_result.txt')
# data2 = np.loadtxt('C:/_Data/datas/20250413/211208_sweep_result.txt')


# data = np.concatenate([data0, data1,data2,data3])
# data = np.concatenate([data1,data2])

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


# Xx =  np.linspace(-2.0825,-2.0835,11)
# yx4 = np.array([407.439, 407.39, 407.45, 407.431, 407.434,  407.45, 407.448,   407.428, 407.445,  407.469, 407.509 ])
# yx5 = np.array([9.64, 12.1, 14.2, 12.5, 9.32, 10.5, 6.96, 5.8, 6.32, 6.53, 6.52  ])
# yx1 = np.linspace(100, 110,11)
# yx6 = np.array([np.float64(7.788187441489017),
#  np.float64(10.303260710151047),
#  np.float64(8.956094240140603),
#  np.float64(7.407483256784636),
#  np.float64(7.799780212052421),
#  np.float64(8.146574433294235),
#  np.float64(6.4170017477816135),
#  np.float64(5.13532626209629),
#  np.float64(6.441864068850522),
#  np.float64(4.400941690434808),
#  np.float64(4.17322018908535)])

half_flux_current  = 1.6365
zero_flux_current = -1.6

# half_flux_current  = -2.0828
# zero_flux_current = -4.6328

phi = (Xx-half_flux_current)/(zero_flux_current-half_flux_current)/2+0.5

df_dphi = np.diff(yx4)/np.diff(phi)/1000
df_dphi = list(df_dphi)
df_dphi.append(0)
df_dphi = np.array(df_dphi)
# index = abs(np.diff(yx4))<400
index1 = np.logical_and(df_dphi>-10, abs(yx5)<100)
index2 = np.logical_and(index1, abs(yx6)<60)
index = np.logical_and(index2, abs(2*yx1)>abs(yx5))


# index = np.concatenate([[True],np.logical_or(index[:-1],index[1:]),[True]])
# index = np.concatenate([index[:],[True]])

# index = np.logical_and(index, df_dphi>0)


Xx = Xx[index]  ##current
yx4 = yx4[index]  ## qubit frequency
# yxs4 = yxs4[index]
yx1 = yx1[index]  ## T1
# yxs1 = yxs1[index]
yx6 = yx6[index] ## T2
yx5 = yx5[index]   ##T2 echo
# yxs5 = yxs5[index]
phi = phi[index]
df_dphi = df_dphi[index]

fq_max = np.max(yx4)
ifq_max = np.argmax(yx4)

# phi = np.arccos((yx4+Ec)**2/(fq_max + Ec)**2)/np.pi

# phi[:ifq_max] = - phi[:ifq_max]



plt.figure(figsize=(12,8))

plt.subplot(221)
plt.scatter(phi,yx4 ,marker = 'o') 
plt.legend() 
# plt.xlabel("current")
plt.xlabel(r'$\Phi_{ext}/\Phi_{0}$')
plt.ylabel("Frequency")

plt.subplot(222)
plt.scatter(phi,yx1 ,marker = 'o',label = 'T1') 
plt.legend() 
plt.xlabel(r'$\Phi_{ext}/\Phi_{0}$')
plt.ylabel("T1")
plt.subplot(223)
plt.scatter(phi,yx5 ,marker = 'o', label = 'T2E') 
plt.scatter(phi,yx6 ,marker = 'o', label = 'T2') 
plt.legend() 

plt.ylabel("T2")
plt.xlabel(r'$\Phi_{ext}/\Phi_{0}$')

plt.subplot(224)
Gamma_phi=1/np.array(yx5)-1/np.array(yx1)/2

# Gamma_phi_err = np.sqrt(1/(yx5)**2 * (yxs5/yx5)**2 + 1/4/(yx4)**2 * (yxs4/yx4)**2)
# phi = np.arccos((yx4+Ec)**2/(fq_max + Ec)**2)/np.pi
# df_dphi = (fq_max + Ec)*1/2*(np.cos(phi * np.pi))**(-1/2) *(-np.sin(phi*np.pi))/1000 * np.pi



plt.scatter(df_dphi[:-1],Gamma_phi[:-1],marker = 'o') 
# plt.xlabel(r'$\Phi_{ext}/\Phi_{0}$')
plt.xlabel(r'$df_q/d\Phi_{ext}$')
plt.ylabel('Purely dephaing rate')

m, b = np.polyfit(df_dphi[df_dphi>0], Gamma_phi[df_dphi>0], 1)
params = lmfit.Parameters()
params.add('m',value=m)
params.add('b', value=0)#,vary = False)
result1 = lmfit.minimize(linear_fit, params, args=(np.abs(df_dphi[df_dphi>0]), Gamma_phi[df_dphi>0]))

lmfit.report_fit(result1.params)
m = result1.params['m'].value
b = result1.params['b'].value
plt.plot(df_dphi[df_dphi>0], m*df_dphi[df_dphi>0]+b,label=r"k=(%.2f+/-%.2f)$\mu \Phi_{0}$"%(m*1000,result1.params['m'].stderr*1000))
plt.plot(df_dphi[df_dphi<=0], -m*df_dphi[df_dphi<=0]+b)

plt.legend()
# fig.tight_layout() 
date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_T1T2ECHOMANY.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)

kwargs = dict()
plt.savefig(fn, **kwargs)
    
  


