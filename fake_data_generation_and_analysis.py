#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan 18 15:21:31 2024

@author: yingyingwang
"""



import matplotlib.pyplot as plt
from scipy.signal import lombscargle
from numpy.linalg import inv
import numpy as np
import lmfit
import os
import time
from datetime import datetime
from matplotlib import gridspec
from scipy import signal 
from datetime import datetime
from itertools import compress
from scipy.interpolate import interp1d

def exp_decay(params, x, data):
       est = params['ofs'] + params['amplitude'] * np.exp(-x / params['tau'].value)
       return data - est

def line_fit(params, x, data):
       est = params['b'] + params['k'] * x
       return data - est

def autocorr1(x,lags):
    '''manualy compute, non partial'''

#    mean=np.mean(x)
#    var=np.var(x)
#    xp=x-mean
#    corr=[1. if l==0 else np.sum(xp[l:]*xp[:-l])/len(x)/var for l in lags]
    
    mean=np.mean(x)
    var=np.average((x-mean)**2)
    xp=x-mean
    corr=[1. if l==0 else np.sum(xp[l:]*xp[:-l])/len(x)/var for l in lags]

    return np.array(corr)

   
def autocorr2(x,lags):
    '''manualy compute, non partial'''

#    mean=np.mean(x)
#    var=np.var(x)
#    xp=x-mean
#    corr=[1. if l==0 else np.sum(xp[l:]*xp[:-l])/len(x)/var for l in lags]
    
    mean=np.mean(x)
    var=np.average(x**2)
    xp=x
    corr=[1. if l==0 else np.sum(xp[l:]*xp[:-l])/len(x)/var for l in lags]

    return np.array(corr)


def crosscorr2(x,y,lags):
    '''manualy compute, non partial'''

#    print(len(x[:-1]),len(y[1:]))
    var=np.average(x**2)
    
    corr=[1. if l==0 else np.sum(x[:-l]*y[l:])/len(x)/var for l in lags]

    return np.array(corr)

T_list = []

T_exp_list = []
T_err_list = []
for n in [int(1e6)]*1:
#    n = int(1e5)
    x = np.linspace(0,50,int(n+1))
    
    m = x[1] - x[0]

    
    params =np.array([0.16,0.16,
                      0.16,0.16])* m*1000


    Gamma12 = params[1]
   
    Gamma21 = params[2]
   
    Gamma1 = Gamma12
    Gamma2 = Gamma21
    
    Gamma_array = np.asarray([[Gamma1, Gamma12, ],
                              [Gamma21, Gamma2, ],
                              ])   
    Gamma_array = Gamma_array/m/1000
    rand = np.random.rand(n)
    
    y1 = np.zeros(n + 1)
    y_raw = np.zeros(n + 1)
    
    y1[0] = 1
    
    y_raw[0] = 0
    
    for i in range(n):
        if y1[i] == 1:
            y1[i+1] = 1 * (rand[i] > (Gamma12))+ 2 * (rand[i] <= (Gamma12))
            y_raw[i+1] = y_raw[i]
            
        if y1[i] == 2:
            y1[i+1] = 2 * (rand[i] > (Gamma21))+ 1 * (rand[i] <= (Gamma21) )
            y_raw[i+1] = 1 - y_raw[i]
        
    
    
    # plt.figure()
    # plt.plot(x, y1, "o-",markersize=3, label = 'parity') 
    # plt.plot(x, y_raw, "o-",markersize=3, label = 'raw') 
    # plt.xlim(0,0.1)
    
    s1 = np.logical_and(y1 == 1, True)
    s2 = np.logical_and(y1 == 2, True)
    ss = [s1,s2]
    
    P_list = np.asarray([np.sum(s1)/n,np.sum(s2)/n])
    print('probobilities',P_list)
    P_array = P_list.reshape(2,1) @ P_list[:,None].T    
    
    lag = np.concatenate([np.arange(0,40,1),np.arange(40,200,5),np.arange(200,500,15)])
#    lag = np.arange(0,10,1)
    

    
    y_raw_noise = y_raw + np.random.normal(0, 0.9, n+1)
        
        
    y = s1
    
    cii=autocorr1(y,lag)
    cii_raw = autocorr1(y_raw_noise,lag)

    X_c=lag*m*1000
    plt.figure()
    labels = ['parity','raw']
    for iy, Y_c in enumerate([cii,cii_raw]):

        yfit = Y_c[Y_c > 0.01]
        xfit = X_c[Y_c > 0.01]


        plt.plot(X_c, Y_c, "o",markersize=3,label=labels[iy])  
#        plt.plot(X_c, cii_raw, "o",markersize=3,label='raw_data') 
        
        params = lmfit.Parameters()
        params.add('ofs', value=Y_c[-1])#,vary = False)
        params.add('amplitude', value=1)#-ofs_list[q],vary = False )
        params.add('tau', value=X_c[-1]/2.0, min=1e-9)
        result = lmfit.minimize(exp_decay, params, args=(xfit[3:], yfit[3:]))
        lmfit.report_fit(result.params)
        # tau_cal = X_c[np.argmin(np.abs(Y_c - Y_c[0]*np.exp(-1)))] - X_c[0]
        tau = result.params['tau'].value / 0.5
        if result.params['tau'].stderr is None:
            
            text=' fit tau = %.03f ms,\n tau =%.3f '%(result.params['tau'].value,tau)
                   
        else:
            if iy == 0:
                text=' fit tau = %.03f ms +/- %.03f ms,\n tau =%.3f  '%(result.params['tau'].value, result.params['tau'].stderr,tau)
            else:
                text=' fit tau = %.03f ms +/- %.03f ms, '%(result.params['tau'].value, result.params['tau'].stderr)

        
        plt.plot(X_c, -exp_decay(result.params, X_c, 0),linewidth=2, label=text,)
    
    plt.legend(loc=0)
    
    plt.xlabel('time (ms) ')
    plt.ylabel('Auto-correlation') 
    
    T_exp_list.append(result.params['tau'].value)
    
    

#    y_raw_noise = y_raw + np.random.normal(0, 0.9, n+1)

    t = x
    y_for_ana = np.ravel(y_raw_noise)
    plt.figure()
    plt.scatter(t[0:2000]*1e3, y1[0:2000]-1 )
    plt.scatter(t[0:2000]*1e3, y_for_ana[0:2000],s = 3,color = 'r' )
    plt.show()
    
    


    
    
    omega = np.fft.fft(y_for_ana)
    freq = np.fft.fftfreq(y_for_ana.size, 1)
    
    
    freq, pdensity = signal.periodogram(y_for_ana)   
        
    xs1=freq*1/(t[1] - t[0])
    ys=pdensity
    
    amp0 = (np.max(ys) - np.min(ys))/0.9991
    fftys = np.abs(np.fft.fft(ys - np.average(ys)))
    fftfs = np.fft.fftfreq(len(ys), xs1[1]-xs1[0])
    f0 = np.abs(fftfs[np.argmax(fftys)])
    
    def hybrid_psw(params, x, data):
        
        S2L = params['ofs'] +params['amplitude']*params['kappa']/((x**2*np.pi**2+params['kappa']**2))
        est = S2L
        return data - est
    
    params = lmfit.Parameters()
    params.add('ofs',value=0,min=-1e-11)
    params.add('amplitude', value=np.max(ys)/80)
    params.add('kappa', value=80)
    result = lmfit.minimize(hybrid_psw, params, args=(xs1[0:len(ys)//2], ys[0:len(ys)//2]))
    lmfit.report_fit(result.params)
    
    F1=result.params['kappa'].value
    T1=1/F1*1e3
    if result.params['kappa'].stderr is not None:
        T1_err = result.params['kappa'].stderr/(F1**2)
    else:
        T1_err = 10
            
    T=round(T1,3)
    T_err_list.append(T1_err)
    T_list.append(T)
    print('T=',T)
    
    plt.figure()
    plt.legend(loc=0)
    
    # plt.plot(xs1, ys, "-o", linestyle='None',markersize=3)
    plt.plot(xs1, ys, "-o",markersize=4)
    plt.plot(xs1[0:len(ys)//2], -hybrid_psw(result.params, xs1[0:len(ys)//2], 0),label=f'T={str(T)}ms')
    plt.xlabel('Frequency (Hz)', fontsize=14)
    plt.ylabel('Sqp(1/Hz)', fontsize=14)
    # plt.ylim([1e-10,1e-1])
    plt.xscale('log')
    plt.yscale('log')
    plt.legend()
    plt.show()
    
    powerdens, freqs1 = plt.psd(y_for_ana,Fs = 1/.00005 ,label = 'plt.psd')
    plt.plot(freqs1, powerdens, label = 'powerdens')
    plt.legend()
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Frequency(Hz)')
    plt.ylabel('Power')
    plt.title('PSD using matplotlib')
    plt.show()
    
    
    
    
if len(T_list)>1:
    plt.figure()
    
    #plt.errorbar(range(len(T_list)),T_list,yerr = T_err_list, label='fitting T')
    plt.scatter(range(len(T_list)),np.array(T_list)/2, label=f'fitting T/2 from PSW, avg = {.5*np.sum(T_list)/len(T_list)}')
    plt.scatter(range(len(T_list)),T_exp_list, label=f'fitting T from exp, avg = {np.sum(T_exp_list)/len(T_exp_list)}')
    plt.xlabel('dataset #')
    plt.ylabel('tau')
    
    plt.legend()