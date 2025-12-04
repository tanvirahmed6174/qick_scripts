# -*- coding: utf-8 -*-
"""
Created on Wed Sep 13 11:28:00 2023

@author: wanglab2
"""

#%% imports and connection


import Pyro4
# import sys
# sys.path.append('../qick/qick_lib/')

import scipy.optimize as sciopt
# import lmfit
from qick import QickConfig
import qick as qk
from pprint import pprint
from scipy import signal
import numpy as np
# import lmfit
import os
os.chdir(r'C:\qick_scripts_PC6')
import time
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.pyplot as pl
from tqdm import tqdm
import lmfit
import os
from single_qubit import PulseSequences





# import mclient
# from attrdict import AttrDict
from single_qubit import QICK_pulse_grapher
# from single_qubit import PulseSequences

Pyro4.config.SERIALIZER = "pickle"
Pyro4.config.PICKLE_PROTOCOL_VERSION=4

ns_host = "192.168.0.102"  # change board use
ns_port = 8888
# ns_host = "wanglab-router-1.physics.umass.edu"  # change board use
# ns_port = 14003
# ns_host = "wanglab-router-1.physics.umass.edu"
# ns_host = "172.24.55.20"
# ns_port = 14003
proxy_name = "myqick"

ns = Pyro4.locateNS(host=ns_host, port=ns_port)



# print the nameserver entries: you should see the QickSoc proxy
for k,v in ns.list().items():
    print(k,v)


# a = ns.lookup(proxy_name)    
# a.host = ns_host
# a.port = 14103


soc = Pyro4.Proxy(ns.lookup(proxy_name))
soccfg = QickConfig(soc.get_cfg())
print(soccfg)


#%%  channels and parameters

hw_cfg={"ro_ch":0,  #
        "ro_ch_nqz":1,
        "qubit_ch": 2,
        "qubit_ch_nqz":1,
        "cavity_ch": 4,
        "cavity_ch_nqz":2,
        "fwm_ch":6,
        "fwm_ch_nqz":1,
        "chi_ch":6,
        "chi_ch_nqz":1,
        "output_ch":[0],
        # 'DC_ch' : 2,
        # 'qubit2_ch_nqz' : 2,
        
          # 'DC_ch': 6,
        }

# 


readout_cfg={
    "ro_length":3000, # [Clock ticks]
    "ro_adc_length":int(3000/1.4),
    "f_res": 50.8, # [MHz]
    # "f_res": 52.1, # [MHz]
    # "ro_phase": 3866282529,
    "ro_phase": 1011636182,
    "adc_trig_offset": 200, # [Clock ticks]
    "ro_gain": 10000, # 1 - 32000
    "ar_delay": 3,
    "threshold":2.02,#-1.65,
    # "cavity_length": soccfg.us2cycles(0, gen_ch=hw_cfg["ro_ch"])
    }


g_average = (-1.3335479926712304+0.5148478586639351j)
e_average = (-0.7732261617221448+0.5218088366454288j)

pi_gain= int(23691)#integer
# pi_gain= int(2930)#integer
# pi_gain = int(1429*0.6) #selective 600 us sigma 
# pi_gain= 6652#integer
pi_gain_ef = 855




qubit_cfg={
    'pulse_type':'gaussian', #gaussian or square
    "sigma":soccfg.us2cycles(0.2, gen_ch=hw_cfg['qubit_ch']),
    # "sigma": 1,
    "sigma_selective": soccfg.us2cycles(0.5, gen_ch=hw_cfg['qubit_ch']),
    "pi_gain_selective":pi_gain//5,
    "pi_gain":pi_gain,
    "pi2_gain":pi_gain//2, 
    # "f_ge" :295.89, #301.23, #at -2.4 mA
    "f_ge" :295.3, #301.23, #at -2.4 mA
    "sigma_ef":soccfg.us2cycles(0.05, gen_ch=hw_cfg['qubit_ch']),
    "f_ef" :3861.8,
    "relax_delay": 200,
    "pi_ef":pi_gain_ef,   #int
    "chi_qs":-6.3,
    
}

###0 flux

# pi_gain= int(14404)#integer
# # pi_gain = int(1429*0.6) #selective 600 us sigma 
# # pi_gain= 6652#integer
# pi_gain_ef = 1980
# qubit_cfg={
#     'pulse_type':'gaussian', #gaussian or square
#     "sigma":soccfg.us2cycles(0.25, gen_ch=hw_cfg['qubit_ch']),
#     # "sigma": 1,
#     "sigma_selective": soccfg.us2cycles(0.05, gen_ch=hw_cfg['qubit_ch']),
#     "pi_gain_selective":pi_gain,
#     "pi_gain":pi_gain,
#     "pi2_gain":pi_gain//2, 
#     "f_ge" :5234.77, #301.23, #at -2.4 mA
#     "sigma_ef":soccfg.us2cycles(0.05, gen_ch=hw_cfg['qubit_ch']),
#     "f_ef" :3836.22,
#     "relax_delay": 100,
#     "pi_ef":pi_gain_ef,   #int
#     "chi_qs":-0.9,
    
# }

cavity_cfg={
    'pulse_type_c':'square', #gaussian or square
    "sigma_cav":soccfg.us2cycles(0.46, gen_ch=hw_cfg['cavity_ch']),
    "sigma_selective_cav": soccfg.us2cycles(0.05, gen_ch=hw_cfg['cavity_ch']),
    "pi_gain_cav":int(6000),
    # "f_ge" :3556.3,
    # "f_01" :3037.6,
    # "f_01" :6178.3,
    "f_01" :6178.16, #0 flux
    "f_12" :6177.2,
    "sigma_12":soccfg.us2cycles(0.5, gen_ch=hw_cfg['cavity_ch']),
    "pi_gain_12":int(10000)

    # "f_01" :4620.88,
    
    # "f_ge" :4808.25
}

fwm_cfg={
    "sigma_fwm":soccfg.us2cycles(1, gen_ch=hw_cfg['fwm_ch']),
    "sigma_selective_fwm": soccfg.us2cycles(1, gen_ch=hw_cfg['fwm_ch']),
    # "f_ge" :3556.3,
    # "f_fwm" :1632, #f state to 6 GHz storage 
    # "f_fwm":4840.61, # e state to 6 GHz storage and readout mode through 3 photon exchange
    "f_fwm":1790, # e state to 6 GHz storage and readout mode through 3 photon exchange
    # "f_01" :6125.62,
    # "f_01" :3089,
    "pi_gain_fwm":int(15000)
    # "f_ge" :4808.25
}


chi_cfg={
    "sigma_chi":soccfg.us2cycles(2, gen_ch=hw_cfg['fwm_ch']),
   
    "f_chi":800, # e state to 6 GHz storage and readout mode through 3 photon exchange
    # "f_01" :6125.62,
    # "f_01" :3089,
    "pi_gain_chi":int(15000)
    # "f_ge" :4808.25
}


def Gaussfit(params, x, y):
    est = params['Amp'] * np.exp(-(x-params['freq'])**2/(2 * params['kappa']**2)) + params['off']
    
    return y - est

def gaussian_sum(params, x, data):
    g1 = params['amp1'] * np.exp(-.5 * ((x - params['mean1']) / params['std1']) ** 2)
    g2 = params['amp2'] * np.exp(-.5 * ((x - params['mean2']) / params['std2']) ** 2)
    return data - (g1 + g2)


def hist(data=None, plot=True, ran=1.0, title = None,set_thres = False):
    
    ig = data[0]
    qg = data[1]
    ie = data[2]
    qe = data[3]

    numbins = 100
    
    xg, yg = np.median(ig), np.median(qg)
    xe, ye = np.median(ie), np.median(qe)

    if plot==True:
        fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(16, 6))
        fig.tight_layout()

        axs[0].scatter(ig, qg, label='g', color='b', marker='*',alpha = 0.1)
        axs[0].scatter(ie, qe, label='e', color='r', marker='*',alpha = 0.1)
        axs[0].scatter(xg, yg, color='k', marker='o')
        axs[0].scatter(xe, ye, color='k', marker='o')
        axs[0].set_xlabel('I (a.u.)')
        axs[0].set_ylabel('Q (a.u.)')
        axs[0].legend(loc='upper right')
        axs[0].set_title('Unrotated')
        axs[0].axis('equal')
    """Compute the rotation angle"""
    theta = -np.arctan2((ye-yg),(xe-xg))
    
    if set_thres is False:
        theta = 0
    """Rotate the IQ data"""
    ig_new = ig*np.cos(theta) - qg*np.sin(theta)
    qg_new = ig*np.sin(theta) + qg*np.cos(theta) 
    ie_new = ie*np.cos(theta) - qe*np.sin(theta)
    qe_new = ie*np.sin(theta) + qe*np.cos(theta)
    
    """New means of each blob"""
    xg, yg = np.median(ig_new), np.median(qg_new)
    xe, ye = np.median(ie_new), np.median(qe_new)
    
    if set_thres:
        print(f'g_average = {xg + 1j * yg}')
        print(f'e_average = {xe + 1j * ye}')       
    
    #print(xg, xe)
    
    xlims = [np.min(ig_new), np.max(ie_new)]
    ylims = [np.min(qg_new), np.max(qe_new)]

    if plot==True:
        axs[1].scatter(ig_new, qg_new, label='g', color='b', marker='*')
        axs[1].scatter(ie_new, qe_new, label='e', color='r', marker='*')
        axs[1].scatter(xg, yg, color='k', marker='o')
        axs[1].scatter(xe, ye, color='k', marker='o')    
        axs[1].set_xlabel('I (a.u.)')
        axs[1].legend(loc='lower right')
        axs[1].set_title('Rotated')
        axs[1].axis('equal')

        """X and Y ranges for histogram"""
        
        ng, binsg, pg = axs[2].hist(ig_new, bins=numbins, range = xlims, color='b', label='g', alpha=0.5)
        ne, binse, pe = axs[2].hist(ie_new, bins=numbins, range = xlims, color='r', label='e', alpha=0.5)
        axs[2].set_xlabel('I(a.u.)')       
        
    else:        
        ng, binsg = np.histogram(ig_new, bins=numbins, range = xlims)
        ne, binse = np.histogram(ie_new, bins=numbins, range = xlims)

    """Compute the fidelity using overlap of the histograms"""
    contrast = np.abs((( np.cumsum(ng) + np.sum(ne) - np.cumsum(ne)) / (ng.sum() + ne.sum())))
    # print(ng, ne, np.cumsum(ng),contrast)
    tind=contrast.argmax()
    threshold=binsg[tind]
    fid = contrast[tind]
    axs[2].set_title(f"Fidelity = {fid*100:.2f}%")
    if title is not None:
        plt.suptitle(title)
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_hist.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)


    g_project = ig_new
    e_project = ie_new
          
          
    # g_hist, g_bins, patches = ax[IQ].hist(g_project, bins=100, alpha=.4, color='b',orientation = orientation[IQ])
    # e_hist, e_bins, patches = ax[IQ].hist(e_project, bins=100, alpha=.4, color='r',orientation = orientation[IQ])
    g_bins = binsg
    e_bins = binse
    g_hist = ng
    e_hist = ne
    lim = np.max([abs(g_bins),abs(e_bins)])
    xs = [g_bins[:-1], e_bins[:-1]]
    g_center = g_bins[np.argmax(g_hist)]
    e_center = e_bins[np.argmax(e_hist)]
    colors = ['b', 'r']
    means = []
    stds = []
    amps = []
    lines = []
    save_ge = []
    for i, ys in enumerate([g_hist, e_hist]):
        params = lmfit.Parameters()
        params.add('amp1', value=ys[np.argmin(np.abs(xs[i] - g_center))], min=0, max = 1e-8+ys[np.argmin(np.abs(xs[i] - g_center))] * 10)
        params.add('mean1', value=g_center, max = g_center + np.std(xs[i]),min =g_center - np.std(xs[i]))# vary=False)
        params.add('std1', value=np.std(xs[i])/2, max =lim, min=1e-7)
        params.add('amp2', value=ys[np.argmin(np.abs(xs[i] - e_center))], min=0,max =1e-8+ ys[np.argmin(np.abs(xs[i] - e_center))] * 10)
        params.add('mean2', value=e_center, max = e_center + np.std(xs[i]),min =e_center - np.std(xs[i]))# vary=False)
        params.add('std2', value=np.std(xs[i])/2, max =lim, min=1e-7)
        result = lmfit.minimize(gaussian_sum, params, args=(xs[i], ys),method = 'nelder')
        amps += [result.params['amp1'], result.params['amp2']]
        means += [result.params['mean1'], result.params['mean2']]
        stds += [result.params['std1'], result.params['std2']]
        lmfit.report_fit(result.params)
        print('residue = %s'%(np.sum(abs(gaussian_sum(result.params, xs[i], ys)))))

        axs[2].plot(xs[i], -gaussian_sum(result.params, xs[i], 0), color=colors[i], linestyle='dashed',)
            
        lines += [-gaussian_sum(result.params, xs[i], 0)]
        
    index_g = np.argmax(amps[0:2])
    index_e = np.argmax(amps[2:]) + 2
    
    # index_g = np.argmin(np.abs(means[0:2] - g_center))
    # index_e = np.argmin(np.abs(means[2:] - e_center)) + 2
    threshold = (means[index_g]+means[index_e])/2
    save_ge.append([means[index_g].value,stds[index_g].value,means[index_e].value,stds[index_e].value])
    print(threshold)
    plt.axvline(threshold)
    threshold_indices = [np.where(g_bins == g_bins[np.abs(g_bins-threshold).argmin()])[0][0], np.where(e_bins == e_bins[np.abs(e_bins-threshold).argmin()])[0][0]]
    
    if means[index_g] < means[index_e]:
        ge_error_prob = np.sum(g_hist[threshold_indices[0]:])/np.sum(g_hist)
    #    ge_errors += [ge_error_prob]
        eg_error_prob = np.sum(e_hist[:threshold_indices[1]])/np.sum(e_hist)
        
    else:
        ge_error_prob = np.sum(g_hist[:threshold_indices[0]])/np.sum(g_hist)
    #    ge_errors += [ge_error_prob]
        eg_error_prob = np.sum(e_hist[threshold_indices[1]:])/np.sum(e_hist)        
    #    eg_errors += [eg_error_prob]
    
    fidelity = 1 - (ge_error_prob + eg_error_prob)/2
    # F_list.append(fidelity)
    if fidelity < 0.5:
        fidelity = 1 - fidelity
    #    fidelities += [fidelity]
    print('Fidelity = ', fidelity)
    print('|g>-|e> error = ', ge_error_prob)
    print('|e>-|g> error = ', eg_error_prob)
    
    SNR = np.abs(means[index_e] - means[index_g]) / (stds[index_e] + stds[index_g])*2
    print('SNR = ', SNR)





    return fid, threshold, theta, xg + 1j * yg, xe + 1j * ye

def hist_reset(data=None, plot=True, ran=1.0, title = None,set_thres = False):
    
    ig = data[0]
    qg = data[1]
    ie = data[2]
    qe = data[3]
    iar = data[4]
    qar = data[5]

    numbins = 100
    
    xg, yg = np.median(ig), np.median(qg)
    xe, ye = np.median(ie), np.median(qe)
    xar, yar = np.median(iar), np.median(qar)

    if plot==True:
        fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(16, 5))
        fig.tight_layout()

        axs[0].scatter(ig, qg, label='g', color='b', marker='*',alpha = 0.1)
        axs[0].scatter(ie, qe, label='e', color='r', marker='*',alpha = 0.1)
        axs[0].scatter(iar, qar, label='g after reset', color='g', marker='*',alpha = 0.1)
        axs[0].scatter(xg, yg, color='k', marker='o')
        axs[0].scatter(xe, ye, color='k', marker='o')
        axs[0].scatter(xar, yar, color='y', marker='o')
        axs[0].set_xlabel('I (a.u.)')
        axs[0].set_ylabel('Q (a.u.)')
        axs[0].legend(loc='upper right')
        axs[0].set_title('Unrotated')
        axs[0].axis('equal')
    """Compute the rotation angle"""
    theta = -np.arctan2((ye-yg),(xe-xg))
    """Rotate the IQ data"""
    ig_new = ig*np.cos(theta) - qg*np.sin(theta)
    qg_new = ig*np.sin(theta) + qg*np.cos(theta) 
    ie_new = ie*np.cos(theta) - qe*np.sin(theta)
    qe_new = ie*np.sin(theta) + qe*np.cos(theta)
    iar_new = iar*np.cos(theta) - qar*np.sin(theta)
    qar_new = iar*np.sin(theta) + qar*np.cos(theta)
    
    """New means of each blob"""
    xg, yg = np.median(ig_new), np.median(qg_new)
    xe, ye = np.median(ie_new), np.median(qe_new)
    xar, yar = np.median(iar_new), np.median(qar_new)
    
    if set_thres:
        print(f'g_average = {xg + 1j * yg}')
        print(f'e_average = {xe + 1j * ye}') 
        print(f'g_after_reset_average = {xar + 1j * yar}')
    
    #print(xg, xe)
    
    xlims = [xg-ran, xe+ran]
    ylims = [yg-ran, yg+ran]

    if plot==True:
        axs[1].scatter(ig_new, qg_new, label='g', color='b', marker='*')
        axs[1].scatter(ie_new, qe_new, label='e', color='r', marker='*')
        axs[1].scatter(iar_new, qar_new, label='g after reset', color='g', marker='*')
        axs[1].scatter(xg, yg, color='k', marker='o')
        axs[1].scatter(xe, ye, color='k', marker='o')    
        axs[1].scatter(xar, yar, color='y', marker='o') 
        axs[1].set_xlabel('I (a.u.)')
        axs[1].legend(loc='lower right')
        axs[1].set_title('Rotated')
        axs[1].axis('equal')

        """X and Y ranges for histogram"""
        
        ng, binsg, pg = axs[2].hist(ig_new, bins=numbins, range = xlims, color='b', label='g', alpha=0.5)
        ne, binse, pe = axs[2].hist(ie_new, bins=numbins, range = xlims, color='r', label='e', alpha=0.5)
        nar, binsar, par = axs[2].hist(iar_new, bins=numbins, range = xlims, color='g', label='g after reset', alpha=0.5)

        axs[2].set_xlabel('I(a.u.)')       
        
    else:        
        ng, binsg = np.histogram(ig_new, bins=numbins, range = xlims)
        ne, binse = np.histogram(ie_new, bins=numbins, range = xlims)
        nar, binsar = np.histogram(iar_new, bins=numbins, range = xlims)


    """Compute the fidelity using overlap of the histograms"""
    contrast = np.abs((( np.cumsum(ng) + np.sum(ne) - np.cumsum(ne)) / (ng.sum() + ne.sum())))
    contrast_reset = np.abs((( np.cumsum(nar) + np.sum(ne) - np.cumsum(ne)) / (nar.sum() + ne.sum())))
    # print(ng, ne, np.cumsum(ng),contrast)
    tind=contrast.argmax()
    tind_reset=contrast_reset.argmax()
    threshold=binsg[tind]
    fid = contrast[tind]
    fid_reset = contrast_reset[tind_reset]
    axs[2].set_title(f"Normal Fidelity = {fid*100:.2f}%, reset Fidelity = {fid_reset*100:.1f}%")
    
    if title is not None:
        plt.suptitle(title)
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_hist_reset.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
          
          
    return fid, fid_reset, threshold, theta, xg + 1j * yg, xe + 1j * ye, xar + 1j * yar


def hist_g(data=None, plot=True, ran=1.0, title = None,set_thres = False):
    
    ig = data[0]
    qg = data[1]


    numbins = 100
    
    xg, yg = np.median(ig), np.median(qg)

    if plot==True:
        fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(16, 6))
        fig.tight_layout()

        axs[0].scatter(ig, qg, label='g', color='b', marker='*',alpha = 0.1)
        axs[0].scatter(xg, yg, color='k', marker='o')
        axs[0].set_xlabel('I (a.u.)')
        axs[0].set_ylabel('Q (a.u.)')
        axs[0].legend(loc='upper right')
        axs[0].set_title('Unrotated')
        axs[0].axis('equal')
        
    """Compute the rotation angle"""
    theta_list = np.linspace(0,np.pi, 41)
    spread = np.zeros(len(theta_list))
    for itheta, theta in enumerate(theta_list):
        ig_new = ig*np.cos(theta) - qg*np.sin(theta)
        qg_new = ig*np.sin(theta) + qg*np.cos(theta) 

        spread[itheta] = np.std(ig_new)

    theta = theta_list[np.argmax(spread)]
    
    if set_thres is False:
        theta = 0
    """Rotate the IQ data"""
    ig_new = ig*np.cos(theta) - qg*np.sin(theta)
    qg_new = ig*np.sin(theta) + qg*np.cos(theta) 

    
    """New means of each blob"""
    xg, yg = np.median(ig_new), np.median(qg_new)
    
    if set_thres:
        print(f'g_average = {xg + 1j * yg}')
    
    #print(xg, xe)
    
    xlims = [np.min(ig_new), np.max(ig_new)]
    ylims = [np.min(qg_new), np.max(qg_new)]

    if plot==True:
        axs[1].scatter(ig_new, qg_new, label='g', color='b', marker='*')
        axs[1].scatter(xg, yg, color='k', marker='o')
        axs[1].set_xlabel('I (a.u.)')
        axs[1].legend(loc='lower right')
        axs[1].set_title('Rotated')
        axs[1].axis('equal')

        """X and Y ranges for histogram"""
        
        ng, binsg, pg = axs[2].hist(ig_new, bins=numbins, range = xlims, color='b', label='g', alpha=0.5)
        axs[2].set_xlabel('I(a.u.)')       
        
    else:        
        ng, binsg = np.histogram(ig_new, bins=numbins, range = xlims)

    """Compute the fidelity using overlap of the histograms"""

    if title is not None:
        plt.suptitle(title)



    g_project = ig_new
          
          
    # g_hist, g_bins, patches = ax[IQ].hist(g_project, bins=100, alpha=.4, color='b',orientation = orientation[IQ])
    # e_hist, e_bins, patches = ax[IQ].hist(e_project, bins=100, alpha=.4, color='r',orientation = orientation[IQ])
    g_bins = binsg
    g_hist = ng
    lim = np.max(abs(g_bins))
    xs = g_bins[:-1]
    g_center = g_bins[np.argmax(g_hist[0:len(g_hist)//2])]
    e_center = g_bins[len(g_hist)//2 + np.argmax(g_hist[len(g_hist)//2:])]

    colors = ['b', 'r']

    ys = g_hist
    params = lmfit.Parameters()
    params.add('amp1', value=ys[np.argmin(np.abs(xs - g_center))], min=0, max = 1e-8+ys[np.argmin(np.abs(xs - g_center))] * 10)
    params.add('mean1', value=g_center, max = g_center + np.std(xs),min =g_center - np.std(xs))# vary=False)
    params.add('std1', value=np.std(xs)/2, max =lim, min=1e-7)
    params.add('amp2', value=ys[np.argmin(np.abs(xs - e_center))], min=0,max =1e-8+ ys[np.argmin(np.abs(xs - e_center))] * 10)
    params.add('mean2', value=e_center, max = e_center + np.std(xs),min =e_center - np.std(xs))# vary=False)
    params.add('std2', value=np.std(xs)/2, max =lim, min=1e-7)
    result = lmfit.minimize(gaussian_sum, params, args=(xs, ys),method = 'nelder')

    lmfit.report_fit(result.params)
    print('residue = %s'%(np.sum(abs(gaussian_sum(result.params, xs, ys)))))

    axs[2].plot(xs, -gaussian_sum(result.params, xs, 0), color=colors[0], linestyle='dashed',)
        
        


    threshold = (result.params['mean1']+ result.params['mean2'])/2
    print(threshold)
    plt.axvline(threshold)
        

    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_hist.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)


    return threshold, theta, xg + 1j * yg



def exp_decay(params, x, data):
    est = params['ofs'] + params['amplitude'] * np.exp(-x / params['tau'].value)
    return data - est

def moving_average(ys, n):
    
    ys_ave = [np.average(ys[i:i+n]) for i in range(len(ys)-n + 1)]
    return np.array(ys_ave)


def autocorr(x,lags):
    '''manualy compute, non partial'''

    mean=np.mean(x)
    var=np.var(x)
    xp=x-mean
    corr=[1. if l==0 else np.sum(xp[l:]*xp[:-l])/len(x)/var for l in lags]

    return np.array(corr)
    
#%% TOF
class LoopbackProgram(qk.AveragerProgram):
    def initialize(self):
        cfg=self.cfg   
#         self.declare_gen(ch=cfg["jpa_ch"], nqz=1) #JPA
        self.declare_gen(ch=cfg["ro_ch"], nqz=1) #Readout
#         self.declare_gen(ch=cfg["qubit_ch"], nqz=1) #Qubit
      #  self.declare_gen(ch=cfg["storage_ch"], nqz=1) #Storage

        for ch in [0,1]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["readout_length"],
                                  freq=cfg["frequency"], gen_ch=cfg["ro_ch"])

        freq=self.freq2reg(cfg["frequency"], gen_ch=cfg["ro_ch"], ro_ch=0)  # convert frequency to dac frequency (ensuring it is an available adc frequency)
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=freq, phase=0, gain=cfg["pulse_gain"],
                                length=cfg["pulse_length"])
        
        self.synci(200)  # give processor some time to configure pulses
    
    def body(self):
        cfg=self.cfg   
        self.measure(pulse_ch=cfg["ro_ch"], 
              adcs=[0],
              adc_trig_offset=cfg["adc_trig_offset"],
              t=0,
              wait=True,
              syncdelay=self.us2cycles(cfg["relax_delay"]))        

expt_config={
        "reps":1, # --Fixed
        "pulse_length":100, # [Clock ticks]
        "readout_length":1000, # [Clock ticks]
        "pulse_gain": 30000, # [DAC units]
        "frequency": 8030.6, # [MHz]
        "adc_trig_offset": 0, # [Clock ticks]
        "soft_avgs": 5000
        }


config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_config}
prog =LoopbackProgram(soccfg, config)
adc1, adc2 = prog.acquire_decimated(soc, load_pulses=True, progress=True)
# adc1, adc2 = prog.acquire(soc, load_pulses=True, progress=True, debug=False)

# Plot results.
plt.figure()
plt.subplot(111, title=f"Averages = {config['soft_avgs']}", xlabel="Clock ticks", ylabel="Transmission (adc levels)")
plt.plot(adc1[0], label="I value; ADC 0")
plt.plot(adc1[1], label="Q value; ADC 0")
#plt.plot(adc2[0], label="I value; ADC 1")
#plt.plot(adc2[1], label="Q value; ADC 1")
plt.legend()
plt.axvline(readout_cfg["adc_trig_offset"])


#%% cavity Spectroscopy
if 1: # cavity Spec.                 
    from single_qubit import cavity_spec
    expt_cfg={"reps":20000,
              "center":50, # Mhz 
              "span":6 #Mhz
            #   "center":5000, "span":10000
            , "expts":50
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    config['relax_delay'] = 5  #us
    # config['ro_length'] = 5000
    # config['ro_adc_length'] = 4000

    
    start = datetime.now()
    fig, axes = plt.subplots(2,1)
    qubit_pulse_list = [False]
    two_mode = False
    # for ro_gain in [9000,13000,14000,15000]:
    # for ro_gain in [10000,20000,30000]:
    for iro, ro_gain in enumerate(np.linspace(10000,30000,1)):
    # for w_freq in np.linspace(8664.5e6,10050e6,1):
        # config['qubit_gain'] = 0#int(qubit_cfg['pi_gain']/2)

        # WindFreak.do_set_frequency(w_freq)
        
        config['ro_gain'] = int(ro_gain)
        
        S21_complex = np.zeros([2,expt_cfg["expts"]],dtype = 'complex')
        
        
    
        
        for iqubit, qubit_pulse in enumerate(qubit_pulse_list):
            config['relax_delay'] = 5  #us
            if qubit_pulse:
                config['relax_delay'] = 30
                
            fpts=expt_cfg["center"] + expt_cfg["span"]*np.linspace(-0.5, 0.5, expt_cfg["expts"])
            
            amps=[]
            phases = []
            avgi_list = []
            avgq_list = []
            for f in tqdm(fpts):
                config["frequency"]=f
                # config["frequency"] = readout_cfg['f_res']
                # WindFreak
            
                rspec=cavity_spec.SingleToneSpectroscopyProgram(soccfg, config,prePulse_ge=qubit_pulse)
                avgi,avgq=rspec.acquire(soc, load_pulses=True)
                amp=np.abs(avgi[0][0]+1j*avgq[0][0])
                amps.append(amp)
                avgi_list.append(avgi[0][0])
                avgq_list.append(avgq[0][0])
                
                phase = np.angle(avgi[0][0]+1j*avgq[0][0])
                phases.append(phase)
            amps=np.array(amps)
            phases = np.array(phases)
            
            end = datetime.now()  
            print('runtime = ')
            print(end-start)
            axes[0].plot(fpts, amps,'o-', label=config['ro_gain'])
            axes[0].legend()
            
            
            xs=fpts
            freqs=fpts
            ys=amps
            def S21(params, x, y):
                est = np.sqrt(params['kappa_prod'])/(-1j*(x-params['omega_c'])-(params['kappa_a'])/2.0 )
            
                est = est + params['roff'] + 1j*params['ioff']
                
                return np.abs(est) - y
            
            def S21_2m(params, x, y):
                est1 = np.sqrt(params['kappa_prod'])/(-1j*(x-params['omega_c'])-(params['kappa_a'])/2.0 )
                
                est2 = np.sqrt(params['kappa_prod2'])/(-1j*(x-params['omega_c2'])-(params['kappa_a2'])/2.0 )
                
                est = est1 + est2 + params['roff'] + 1j*params['ioff']
                
                return np.abs(est) - y
            
            
            params = lmfit.Parameters()
            
            if ys.mean() < 0.5*(ys.max() + ys.min()):
                omega_0 = xs[np.argmax(ys)]
            else:
                omega_0 = xs[np.argmin(ys)]
                
            params.add('kappa_prod', value= (np.max(np.abs(amps))*0.2)**2.001, min = 0)#,vary = False)
            params.add('omega_c', value=omega_0*1.02,min = omega_0*0.998, max = omega_0 * 1.02)#,vary = False)
            params.add('kappa_a', value=0.2, min = 0)#, max = 4e6)#,vary = False)
            params.add('roff',value = amps[0])#,vary = False)
            params.add('ioff',value = amps[0])#, vary = False)
                            
            if two_mode:
                params.add('kappa_prod2', value= (np.max(np.abs(amps))*0.2)**2.001, min = 0)#,vary = False)
                params.add('omega_c2', value=omega_0*1.02,min = omega_0*0.998, max = omega_0 * 1.02)#,vary = False)
                params.add('kappa_a2', value=0.2, min = 0)#, max = 4e6)#,vary = False)
                result = lmfit.minimize(S21_2m, params, args=(xs, ys))
                lmfit.report_fit(result.params)
                
                plt.figure()
                fitdata = np.sqrt(result.params['kappa_prod'].value)/(-1j*(freqs-result.params['omega_c'].value)-(result.params['kappa_a'].value)/2.0 )
                fitdata2 = np.sqrt(result.params['kappa_prod2'].value)/(-1j*(freqs-result.params['omega_c2'].value)-(result.params['kappa_a2'].value)/2.0 )

                fitdata = fitdata +fitdata2+ result.params['roff'].value + 1j*result.params['ioff'].value
                plt.plot(xs, np.abs(fitdata), '--',label = 'freq = %s MHz\n kappa = %s MHz,freq = %s MHz\n kappa = %s MHz'%(result.params['omega_c'].value,result.params['kappa_a'].value,result.params['omega_c2'].value,result.params['kappa_a2'].value))
                plt.plot(xs, ys,  "-o",markersize=4,label ='ro gain = %s'%(config['ro_gain'] ))
                plt.xlabel('frequency (MHz)')
                # plt.title('resonator spec.%s'%(w_freq))
                plt.legend()
                plt.show()
                
            else:
                result = lmfit.minimize(S21, params, args=(xs, ys))
                lmfit.report_fit(result.params)
                print(('total Q: ',result.params['omega_c'].value/result.params['kappa_a'].value))
            
                plt.figure()
                fitdata = np.sqrt(result.params['kappa_prod'].value)/(-1j*(freqs-result.params['omega_c'].value)-(result.params['kappa_a'].value)/2.0 )
                fitdata = fitdata + result.params['roff'].value + 1j*result.params['ioff'].value
                plt.plot(xs, np.abs(fitdata), '--',label = 'freq = %s MHz\n kappa = %s MHz'%(result.params['omega_c'].value,result.params['kappa_a'].value))
                plt.plot(xs, ys,  "-o",markersize=4,label ='ro gain = %s'%(config['ro_gain'] ))
                plt.xlabel('frequency (MHz)')
                # plt.title('resonator spec.%s'%(w_freq))
                plt.legend()
                plt.show()
            
            
            
            phases1 = np.unwrap(phases)
            if iro == 0 and iqubit == 0:
                a,b = np.polyfit(fpts, phases1,1)
            
           
            
            axes[1].plot(fpts, phases1 - (a*fpts+b),'o-', label=config['ro_gain'])
            axes[1].set_xlabel("freq (MHz)")
            axes[1].legend()
            max_freq=fpts[np.argmax(amps)]
            print(max_freq)
        # plt.show()
        # max_freq=fpts[np.argmin(amps)]
        # print('min', max_freq)
            S21_complex[iqubit] = amps * np.exp(1j * phases/180 * np.pi)
                    
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_cavity_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            QA = np.concatenate([fpts,amps, phases])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_cavity_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)
        if len(qubit_pulse_list) == 2:
            axes[0].plot(xs, abs(S21_complex[1] - S21_complex[0]),  "-o",markersize=4, label = 'g,e,difference')
        plt.legend()
    # bla
    if len(qubit_pulse_list) == 2 or iro>2 :
        date = time.localtime()
        fig.show()
        fn = os.path.join(r'C:\_Data', 'images/%s_cavity_spec_overlap.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)


#%% cavity Spectroscopy sweeping yoko
if 1: # cavity Spec.                 
    from single_qubit import cavity_spec
    expt_cfg={"reps":40000,             
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    config['relax_delay'] = 3  #us
    # config['ro_length'] = 3000
    
    
    
    start = datetime.now()
    fig, axes = plt.subplots(2,1)
    qubit_pulse_list = [False]
    two_mode = False
    # for ro_gain in [9000,13000,14000,15000]:
    # for ro_gain in [10000,20000,30000]:
    voltage_list = np.linspace(-3.05,-3.2,41)
    N_VEC = np.arange(len(voltage_list))
    f_r=[]
    # import mclient
    # yoko = mclient.instruments['yoko']
    fig, axes = plt.subplots(2,1)

    for ro_gain in np.linspace(10000,7000,1):
    # config['ro_gain'] = int(ro_gain)
    # yoko.set_voltage(voltage_list[N])
    
# for w_freq in np.linspace(8664.5e6,10050e6,1):
    # config['qubit_gain'] = ro_gain#int(qubit_cfg['pi_gain']/2)

    # WindFreak.do_set_frequency(w_freq)
    
        config['ro_gain'] = int(ro_gain)
        
        # S21_complex = np.zeros([2,expt_cfg["expts"]],dtype = 'complex')
            
        
        
        for iqubit, qubit_pulse in enumerate(qubit_pulse_list):
            if qubit_pulse:
                config['relax_delay'] = 100
                
            
            amps=[]
            phases = []
            avgi_list = []
            avgq_list = []
            for current in voltage_list:
                config["frequency"]=50.8
                # config["frequency"] = readout_cfg['f_res']
                yoko.do_ramp_current(current)
                time.sleep(1)
                # WindFreak
            
                rspec=cavity_spec.SingleToneSpectroscopyProgram(soccfg, config,prePulse_ge=qubit_pulse)
                avgi,avgq=rspec.acquire(soc, load_pulses=True)
                amp=np.abs(avgi[0][0]+1j*avgq[0][0])
                amps.append(amp)
                avgi_list.append(avgi[0][0])
                avgq_list.append(avgq[0][0])
                
                phase = np.angle(avgi[0][0]+1j*avgq[0][0])
                phases.append(phase)
            amps=np.array(amps)
            phases =np.array(phases)
            xs=voltage_list
            end = datetime.now()  
            print('runtime = ')
            print(end-start)
            axes[0].plot(xs, amps,'o-', label=config['ro_gain'])
            axes[0].legend()
            


            
            axes[1].plot(xs, phases ,'o-', label=config['ro_gain'])
            axes[1].set_xlabel('yoko current (mA)')
            axes[1].legend()
            # max_freq=fpts[np.argmax(amps)]
            # print(max_freq)
        # plt.show()
        # max_freq=fpts[np.argmin(amps)]
        # print('min', max_freq)
         
                    
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_cavity_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            QA = np.concatenate([fpts,amps, phases])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_cavity_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)
        
        plt.legend()
#%% cavity Spectroscopy with storage drive
if 1: # cavity Spec.                 
    from single_qubit import cavspec_storage
    expt_cfg={"reps":6000,
              "center":50.5, # Mhz 
              "span":6 #Mhz
            #   "center":5000, "span":10000
            , "expts":50
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**cavity_cfg, **expt_cfg, **fwm_cfg} #combine configs
    
    
    config['relax_delay'] = 50  #us
    config['ro_length'] = 5000
    config['ro_adc_length'] = config['ro_length']/1.4
    
    
    start = datetime.now()
    fig, axes = plt.subplots(2,1)
    qubit_pulse_list = [False, True]
    two_mode = False
    # for ro_gain in [9000,13000,14000,15000]:
    # for ro_gain in [10000,20000,30000]:
    for pi_gain_cav in [0,7000]:
    # for w_freq in np.linspace(8664.5e6,10050e6,1):
        
        # WindFreak.do_set_frequency(w_freq)
        
        # config['pi_gain_cav'] = pi_gain_cav
        config["pi_gain_cav"] = pi_gain_cav
        # config["f_01"] = config["f_fwm"]
        config["sigma_cav"] = 200
        config['ro_gain'] = 10000

        
        S21_complex = np.zeros([2,expt_cfg["expts"]],dtype = 'complex')
        
        
        
        for iqubit, qubit_pulse in enumerate(qubit_pulse_list):
            # if qubit_pulse:
            config['relax_delay'] = 100
                
            fpts=expt_cfg["center"] + expt_cfg["span"]*np.linspace(-0.5, 0.5, expt_cfg["expts"])
            
            amps=[]
            phases = []
            avgi_list = []
            avgq_list = []
            for f in tqdm(fpts):
                config["frequency"]=f
                # WindFreak
            
                rspec=cavspec_storage.SingleToneSpectroscopyProgram(soccfg, config,prePulse_ge=qubit_pulse)
                avgi,avgq=rspec.acquire(soc, load_pulses=True)
                amp=np.abs(avgi[0][0]+1j*avgq[0][0])
                amps.append(amp)
                avgi_list.append(avgi[0][0])
                avgq_list.append(avgq[0][0])
                
                phase = np.angle(avgi[0][0]+1j*avgq[0][0])
                phases.append(phase)
            amps=np.array(amps)
            
            end = datetime.now()  
            print('runtime = ')
            print(end-start)
            qubit_state = ['e' if qubit_pulse else 'g']
            axes[0].plot(fpts, amps,'o-', label='%s, '%(config['pi_gain_cav']) + 'qubit in ' + qubit_state[0],)
            axes[0].legend()
            
            
            xs=fpts
            freqs=fpts
            ys=amps
                      
            params = lmfit.Parameters()
                                            
            phases = np.unwrap(phases)
            a,b = np.polyfit(fpts, phases,1)
            
            axes[1].plot(fpts, phases - (a*fpts+b),'o-', label='%s, '%(config['pi_gain_cav']) + 'qubit in ' + qubit_state[0], )
            axes[1].set_xlabel("freq (MHz)")
            axes[1].legend()
            max_freq=fpts[np.argmax(amps)]
            print(max_freq)
        # plt.show()
        # max_freq=fpts[np.argmin(amps)]
        # print('min', max_freq)
            S21_complex[iqubit] = amps * np.exp(1j * phases/180 * np.pi)
                    
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_cavity_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            QA = np.concatenate([fpts,amps, phases])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_cavity_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)
            plt.legend()
    # bla


#%% cavity Spectroscopy sweep LO
if 1: # cavity Spec.                 
    from single_qubit import cavity_spec
    import mclient
    WindFreak = mclient.instruments['WindFreak']
    expt_cfg={"reps":3000,
               "center":8558e6, 
              "span":20e6,
            #   "center":5000, "span":10000
              "expts":100
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    config['relax_delay'] = 5  #us
    config['ro_length'] = 500
    
    
    start = datetime.now()
    fig, axes = plt.subplots(2,1)
    qubit_pulse_list = [False,True]
    two_mode = False
    # for ro_gain in [9000,13000,14000,15000]:
    for ro_gain in [10000]:
    # for ro_gain in [5000]:
    # for w_freq in np.linspace(8664.5e6,10050e6,1):
        
        # WindFreak.do_set_frequency(w_freq)
        
        config['ro_gain'] = ro_gain
        
        S21_complex = np.zeros([2,expt_cfg["expts"]],dtype = 'complex')
        
        
        
        for iqubit, qubit_pulse in enumerate(qubit_pulse_list):
            if qubit_pulse:
                config['relax_delay'] = 90
                
            fpts=expt_cfg["center"] + expt_cfg["span"]*np.linspace(-0.5, 0.5, expt_cfg["expts"])
            
            amps=[]
            phases = []
            avgi_list = []
            avgq_list = []
            for f in tqdm(fpts):
                config["frequency"]=config['f_res']
                WindFreak.set_frequency(f)
            
                rspec=cavity_spec.SingleToneSpectroscopyProgram(soccfg, config,prePulse_ge=qubit_pulse)
                avgi,avgq=rspec.acquire(soc, load_pulses=True)
                amp=np.abs(avgi[0][0]+1j*avgq[0][0])
                amps.append(amp)
                avgi_list.append(avgi[0][0])
                avgq_list.append(avgq[0][0])
                
                phase = np.angle(avgi[0][0]+1j*avgq[0][0])
                phases.append(phase)
            amps=np.array(amps)
            
            end = datetime.now()  
            print('runtime = ')
            print(end-start)
            xs=(fpts + config['f_res'] *1e6)/1e6
            freqs=xs
            ys=amps
            
            axes[0].plot(xs, amps,'o-', label=config['ro_gain'])
            axes[0].legend()
            
            

            def S21(params, x, y):
                est = np.sqrt(params['kappa_prod'])/(-1j*(x-params['omega_c'])-(params['kappa_a'])/2.0 )
            
                est = est + params['roff'] + 1j*params['ioff']
                
                return np.abs(est) - y
            
            def S21_2m(params, x, y):
                est1 = np.sqrt(params['kappa_prod'])/(-1j*(x-params['omega_c'])-(params['kappa_a'])/2.0 )
                
                est2 = np.sqrt(params['kappa_prod2'])/(-1j*(x-params['omega_c2'])-(params['kappa_a2'])/2.0 )
                
                est = est1 + est2 + params['roff'] + 1j*params['ioff']
                
                return np.abs(est) - y
            
            
            params = lmfit.Parameters()
            
            if ys.mean() < 0.5*(ys.max() + ys.min()):
                omega_0 = xs[np.argmax(ys)]
            else:
                omega_0 = xs[np.argmin(ys)]
                
            params.add('kappa_prod', value= (np.max(np.abs(amps))*0.2)**2.001, min = 0)#,vary = False)
            params.add('omega_c', value=omega_0*1.02,min = omega_0*0.998, max = omega_0 * 1.02)#,vary = False)
            params.add('kappa_a', value=0.2, min = 0)#, max = 4e6)#,vary = False)
            params.add('roff',value = amps[0])#,vary = False)
            params.add('ioff',value = amps[0])#, vary = False)
                            
            if two_mode:
                params.add('kappa_prod2', value= (np.max(np.abs(amps))*0.2)**2.001, min = 0)#,vary = False)
                params.add('omega_c2', value=omega_0*1.02,min = omega_0*0.998, max = omega_0 * 1.02)#,vary = False)
                params.add('kappa_a2', value=0.2, min = 0)#, max = 4e6)#,vary = False)
                result = lmfit.minimize(S21_2m, params, args=(xs, ys))
                lmfit.report_fit(result.params)
                
                plt.figure()
                fitdata = np.sqrt(result.params['kappa_prod'].value)/(-1j*(freqs-result.params['omega_c'].value)-(result.params['kappa_a'].value)/2.0 )
                fitdata2 = np.sqrt(result.params['kappa_prod2'].value)/(-1j*(freqs-result.params['omega_c2'].value)-(result.params['kappa_a2'].value)/2.0 )

                fitdata = fitdata +fitdata2+ result.params['roff'].value + 1j*result.params['ioff'].value
                plt.plot(xs, np.abs(fitdata), '--',label = 'freq = %s MHz\n kappa = %s MHz,freq = %s MHz\n kappa = %s MHz'%(result.params['omega_c'].value,result.params['kappa_a'].value,result.params['omega_c2'].value,result.params['kappa_a2'].value))
                plt.plot(xs, ys,  "-o",markersize=4,label ='ro gain = %s'%(config['ro_gain'] ))
                plt.xlabel('frequency (MHz)')
                # plt.title('resonator spec.%s'%(w_freq))
                plt.legend()
                plt.show()
                
            else:
                result = lmfit.minimize(S21, params, args=(xs, ys))
                lmfit.report_fit(result.params)
                print(('total Q: ',result.params['omega_c'].value/result.params['kappa_a'].value))
            
                plt.figure()
                fitdata = np.sqrt(result.params['kappa_prod'].value)/(-1j*(freqs-result.params['omega_c'].value)-(result.params['kappa_a'].value)/2.0 )
                fitdata = fitdata + result.params['roff'].value + 1j*result.params['ioff'].value
                plt.plot(xs, np.abs(fitdata), '--',label = 'freq = %s MHz\n kappa = %s MHz'%(result.params['omega_c'].value,result.params['kappa_a'].value))
                plt.plot(xs, ys,  "-o",markersize=4,label ='ro gain = %s'%(config['ro_gain'] ))
                plt.xlabel('frequency (MHz)')
                # plt.title('resonator spec.%s'%(w_freq))
                plt.legend()
                plt.show()
            
            
            
            phases = np.unwrap(phases)
            a,b = np.polyfit(xs, phases,1)
            
            axes[1].plot(xs, phases - (a*fpts+b),'o-', label=config['ro_gain'])
            axes[1].set_xlabel("freq (MHz)")
            axes[1].legend()
            max_freq=xs[np.argmax(amps)]
            print(max_freq)
        # plt.show()
        # max_freq=fpts[np.argmin(amps)]
        # print('min', max_freq)
            S21_complex[iqubit] = amps * np.exp(1j * phases/180 * np.pi)
                    
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_cavity_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            QA = np.concatenate([fpts,amps, phases])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_cavity_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)
        if len(qubit_pulse_list) == 2:
            axes[0].plot(xs, abs(S21_complex[1] - S21_complex[0]),  "-o",markersize=4, label = 'g,e,difference')
        plt.legend()
    # bla


#%% 2D cavity Spectroscopy
if 1: # cavity Spec.
    from single_qubit import cavity_spec       
    
    
    expt_cfg={"reps":2000,
              # "center":7185, # Mhz 
              "center":50, # Mhz 

              "span":10 #Mhz
            #   "center":5000, "span":10000
            , "expts":100
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    config['relax_delay'] = 2
    config['ro_length'] = 2000
    
    
    # fig, axes = plt.subplots(2,1)
    # for ro_gain in np.linspace(3000,8000,1):
    # for ro_gain in [3000]:
    # voltage_list = np.linspace(-1,2.2, 41)
    voltage_list = np.linspace(0.18, 0.22, 41)
    QD=np.zeros(config['expts'])
    QE=np.zeros(config['expts'])
    N_VEC = np.arange(len(voltage_list))
    f_r=[]
    # import mclient
    # yoko = mclient.instruments['yoko']
    for N in N_VEC:
        # plt.close()
        fig, axes = plt.subplots(2,1)
        print('N:',N)
        # config['ro_gain'] = int(ro_gain)
        # yoko.set_voltage(voltage_list[N])
        yoko.do_ramp_current(voltage_list[N])
        for qubit_pulse in [False]:
            fpts=expt_cfg["center"] + expt_cfg["span"]*np.linspace(-0.5, 0.5, expt_cfg["expts"])
            
            amps=[]
            phases = []
            avgi_list = []
            avgq_list = []
            for f in tqdm(fpts):
                config["frequency"]=f
            
                rspec=cavity_spec.SingleToneSpectroscopyProgram(soccfg, config,prePulse_ge=qubit_pulse)
                avgi,avgq=rspec.acquire(soc, load_pulses=True)
                amp=np.abs(avgi[0][0]+1j*avgq[0][0])
                amps.append(amp)
                avgi_list.append(avgi[0][0])
                avgq_list.append(avgq[0][0])
                
                phase = np.angle(avgi[0][0]+1j*avgq[0][0])
                phases.append(phase)
            amps=np.array(amps)
            
                    
            axes[0].plot(fpts, amps,'o-', label=config['ro_gain'])
            axes[0].legend()
            
            
            xs=fpts
            freqs=fpts
            ys=amps
            # def S21(params, x, y):
            #     est = np.sqrt(params['kappa_prod'])/(-1j*(x-params['omega_c'])-(params['kappa_a'])/2.0 )
            
            #     est = est + params['roff'] + 1j*params['ioff']
                
            #     return np.abs(est) - y
            
            
            # params = lmfit.Parameters()
            
            # params.add('kappa_prod', value= (np.max(np.abs(amps))*0.2)**2.001, min = 0)#,vary = False)
            # params.add('omega_c', value=fpts[np.argmax(np.abs(amps))]*1.000002,min = fpts[np.argmax(np.abs(amps))]*0.9998, max = fpts[np.argmax(np.abs(amps))] * 1.0002)#,vary = False)
            # params.add('kappa_a', value=0.2, min = 0)#, max = 4e6)#,vary = False)
            # params.add('roff',value = amps[0])#,vary = False)
            # params.add('ioff',value = amps[0])#, vary = False)
                            
                            
            # result = lmfit.minimize(S21, params, args=(xs, ys))
            # lmfit.report_fit(result.params)
            # print(('total Q: ',result.params['omega_c'].value/result.params['kappa_a'].value))
            # f_r.append(result.params['omega_c'].value)
            
            
            
            # plt.figure()
            # fitdata = np.sqrt(result.params['kappa_prod'].value)/(-1j*(freqs-result.params['omega_c'].value)-(result.params['kappa_a'].value)/2.0 )
            # fitdata = fitdata + result.params['roff'].value + 1j*result.params['ioff'].value
            # plt.plot(xs, np.abs(fitdata), '--',label = 'freq = %s MHz\n kappa = %s MHz'%(result.params['omega_c'].value,result.params['kappa_a'].value))
            # plt.plot(xs, ys,  "-o",markersize=4)
            # plt.xlabel('frequency (MHz)')
            # plt.title('resonator spec.')
            # plt.show()
            # plt.legend()
            
            
            phases = np.unwrap(phases)
            a,b = np.polyfit(fpts, phases,1)
            
            axes[1].plot(fpts, phases - (a*fpts+b),'o-', label=config['ro_gain'])
            axes[1].set_xlabel("freq (MHz)")
            axes[1].legend()
            # max_freq=fpts[np.argmax(amps)]
            # print(max_freq)
            QD=np.column_stack([QD,amps])
            QE=np.column_stack([QE,phases])
        # plt.show()
        # max_freq=fpts[np.argmin(amps)]
        # print('min', max_freq)
    
                    
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_cavity_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            QA = np.concatenate([fpts,amps, phases])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_cavity_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)
            plt.close('all')
    # yoko.set_voltage(0)
    # fre_list=np.array(fre_list)
    QD=QD[:,1:N+2]  
    QE=QE[:,1:N+2]  
    X1=voltage_list[:N+1]
    '''
    fr=np.array(f_r)
    fr_min=X1[np.argmin(fr)]
    fr_max=X1[np.argmax(fr)]
    A_66=1/(fr_max-fr_min)/2
    B_66=-fr_max*A_66
    phi=X1*A_66+B_66
    print("A66",round(A_66,4))
    '''
    
  
    plt.figure(figsize=(13,10))
    X=X1
    Y=fpts
    X,Y = np.meshgrid(X,Y)
  
    Z=QD
    plt.subplot(211)
    plt.pcolormesh(X,Y,Z)
    plt.colorbar()
    plt.ylabel('Freqeuncy')
    
    Z2=QE
    plt.subplot(212)
    plt.pcolormesh(X,Y,Z2)
    plt.colorbar()
    plt.ylabel('Freqeuncy')
    # plt.xlabel('time (hour)')
    # plt.xlabel('current')
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_cavity_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    DataALL=np.column_stack([X,Y,Z,Z2])
    fit_a=False
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_2d_sweep_cavity_ssb.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, DataALL)
    
    
    # plt.figure()
    # for i in range(len(QE)):
    #     plt.plot(X1,QE[i])
    
    
    if fit_a:
        Datafit=np.column_stack([phi,fr])
    
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_2d_fit.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, Datafit)
        
        plt.figure(figsize=(9,5))
        plt.plot(phi,fr,'-o')
        plt.ylabel('Freqeuncy')
        plt.xlabel(r'$\Phi$0')
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_fit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
    else:
        Datafit=np.column_stack([X1,fr])
    
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_2d__VOL_fit.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, Datafit)
        
        plt.figure(figsize=(9,5))
        plt.plot(X1,fr,'-o')
        plt.ylabel('Freqeuncy')
        plt.xlabel('vlot')
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_fit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)

    

#%% Fast  flux dc offset vs 2D cavity Spectroscopy
if 1: # cavity Spec.
    from single_qubit import cavity_spec_with_flux
    
    
    expt_cfg={"reps":3000,
              "center":7184, # Mhz 
              "span":8 #Mhz
            #   "center":5000, "span":10000
            , "expts":100
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**DC_cfg,**expt_cfg} #combine configs
    
    
    config['relax_delay'] = 10
    config['ro_length'] = 3000
    config['ro_gain'] = 1000
    config['DC_length'] = 3100
    
    fig, axes = plt.subplots(2,1)
    # for ro_gain in np.linspace(3000,8000,1):
    # for ro_gain in [3000]:
    voltage_list = np.linspace(-30000, 30000, 11)
    # voltage_list = [-30000]
    QD=np.zeros(config['expts'])
    N_VEC = np.arange(len(voltage_list))
    for N in N_VEC:
        plt.close()
        print('N:',N)
        config['DC_gain'] = int(voltage_list[N])

        for qubit_pulse in [False]:
            fpts=expt_cfg["center"] + expt_cfg["span"]*np.linspace(-0.5, 0.5, expt_cfg["expts"])
            
            amps=[]
            phases = []
            avgi_list = []
            avgq_list = []
            for f in tqdm(fpts):
                config["frequency"]=f
            
                rspec=cavity_spec_with_flux.SingleToneSpectroscopyProgram_with_offset(soccfg, config,prePulse_ge=qubit_pulse)
                avgi,avgq=rspec.acquire(soc, load_pulses=True)
                amp=np.abs(avgi[0][0]+1j*avgq[0][0])
                amps.append(amp)
                avgi_list.append(avgi[0][0])
                avgq_list.append(avgq[0][0])
                
                phase = np.angle(avgi[0][0]+1j*avgq[0][0])
                phases.append(phase)
            amps=np.array(amps)
            
                    
            axes[0].plot(fpts, amps,'o-', label=config['ro_gain'])
            axes[0].legend()
            
            
            xs=fpts
            freqs=fpts
            ys=amps
            def S21(params, x, y):
                est = np.sqrt(params['kappa_prod'])/(-1j*(x-params['omega_c'])-(params['kappa_a'])/2.0 )
            
                est = est + params['roff'] + 1j*params['ioff']
                
                return np.abs(est) - y
            
            
            params = lmfit.Parameters()
            
            params.add('kappa_prod', value= (np.max(np.abs(amps))*0.5)**2.001, min = 0)#,vary = False)
            params.add('omega_c', value=fpts[np.argmax(np.abs(amps))]*1.00002,min = fpts[np.argmax(np.abs(amps))]*0.9998, max = fpts[np.argmax(np.abs(amps))] * 1.0002)#,vary = False)
            params.add('kappa_a', value=1, min = 0)#, max = 4e6)#,vary = False)
            params.add('roff',value = amps[0])#,vary = False)
            params.add('ioff',value = amps[0])#, vary = False)
                            
            result = lmfit.minimize(S21, params, args=(xs, ys))
            lmfit.report_fit(result.params)
            print(('total Q: ',result.params['omega_c'].value/result.params['kappa_a'].value))
            
            plt.figure()
            fitdata = np.sqrt(result.params['kappa_prod'].value)/(-1j*(freqs-result.params['omega_c'].value)-(result.params['kappa_a'].value)/2.0 )
            fitdata = fitdata + result.params['roff'].value + 1j*result.params['ioff'].value
            plt.plot(xs, np.abs(fitdata), '--',label = 'freq = %s MHz\n kappa = %s MHz'%(result.params['omega_c'].value,result.params['kappa_a'].value))
            plt.plot(xs, ys,  "-o",markersize=4)
            plt.xlabel('frequency (MHz)')
            plt.title('resonator spec.')
            plt.show()
            plt.legend()
            
            
            phases = np.unwrap(phases)
            a,b = np.polyfit(fpts, phases,1)
            
            axes[1].plot(fpts, phases - (a*fpts+b),'o-', label=config['ro_gain'])
            axes[1].set_xlabel("freq (MHz)")
            axes[1].legend()
            max_freq=fpts[np.argmax(amps)]
            print(max_freq)
            QD=np.column_stack([QD,amps])
        # plt.show()
        # max_freq=fpts[np.argmin(amps)]
        # print('min', max_freq)
    
                    
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_cavity_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            QA = np.concatenate([fpts,amps, phases])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_cavity_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)
    yoko.set_voltage(0.0)
    # fre_list=np.array(fre_list)
    QD=QD[:,1:N+2]  
    X1=voltage_list[:N+1]
    
    
    # X1 = np.linspace(-1,1,201)
    
  
             

    plt.figure(figsize=(13,5))
    X=X1
    Y=fpts
    X,Y = np.meshgrid(X,Y)
  
    Z=QD
    plt.pcolormesh(X,Y,Z)
    plt.colorbar()
    plt.ylabel('Freqeuncy')
    # plt.xlabel('time (hour)')
    # plt.xlabel('current')
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_cavity_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)    
    
    
#%% Qubit spectro
if 1: #Qubit spectro
    from single_qubit import Qubit_spec
    
    span = 110
    center = 345
    # center = 213#440.5
    npts = 100
   
    
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":30,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain'])
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain'])
    cfg['qubit_gain'] = 30000
    cfg['sigma_selective'] = cfg['sigma']*3
    # cfg['sigma_selective'] = 1
    cfg['relax_delay'] = 3#us
    # cfg['pulse_type'] = 'square'
    # cfg['ro_gain'] = 4000
    # cfg['ro_length'] =1000
    # cfg['f_res'] =50.1
    print(cfg)
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),

    qspec_ge=Qubit_spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
    expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
    

    # print(config)
    fig, axes = plt.subplots(2,1,)#figsize=(13,13))
    plt.suptitle('qubit spectroscopy')
    #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
    #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
    
    amp = np.abs(avgi[0][0]+1j*avgq[0][0])
    phase = np.angle((avgi[0][0]+1j*avgq[0][0]), deg=True)
    
    axes[0].plot(expt_pts, amp,'o-', label='amp')
    axes[1].plot(expt_pts, phase,'o-', label='phase')
    # plt.axvline(qubit_cfg["f_ge"]);
    
    fmax = expt_pts[np.argmax( np.abs(avgi[0][0]+1j*avgq[0][0]))]
    # plt.axvline(fmax);
    # print(fmax)
    
    
    def func(x, *p):
        x0, sigma, bg, amp = p
        return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
    
    
    if amp.mean() < 0.5*(amp.max() + amp.min()):
        x0 = [expt_pts[amp.argmax()], 2, amp.mean(), amp.max()-amp.min()]
    else:
        x0 = [expt_pts[amp.argmin()], 2, amp.mean(), -amp.max()+amp.min()]   
    pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
    axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
    print(pres)
    axes[0].legend()
    
    if phase.mean() < 0.5*(phase.max() + phase.min()):
        x0 = [expt_pts[phase.argmax()],2, phase.mean(), phase.max()-phase.min()]     
    else:
        x0 = [expt_pts[phase.argmin()],2, phase.mean(), -phase.max()+phase.min()]      
    
    pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
    axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
    #axes[1].set_xlim(3080,3105)
    print(pres)
    axes[1].legend()
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([expt_pts,amp, phase])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)

#%% Qubit spectro ( active reset )
if 1: #Qubit spectro
    from single_qubit import active_reset_qubit_spec
    
    span = 100
    # center =6258.544
    center = 345#440.5
    npts = 100
   
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 100,"rounds":20,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
              'readouts_per_experiment':1
             }
    
    
            
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    cfg["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
    cfg['ar_delay'] = 3
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain_selective']//3)
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//25)
    cfg['qubit_gain'] = int(qubit_cfg['pi_gain'])
    cfg['sigma_selective'] = int( cfg['sigma'])
    # cfg['sigma_selective'] = cfg['sigma']
    cfg['relax_delay'] = 5 #us
    # cfg['ro_gain'] =2000
    # cfg['ro_length'] =1000
    print(cfg)
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),

    qspec_ge=active_reset_qubit_spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
    expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True,
                                            readouts_per_experiment=cfg['readouts_per_experiment'], )
    

    # print(config)
    fig, axes = plt.subplots(2,1,)#figsize=(13,13))
    plt.suptitle('qubit spectroscopy')
    #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
    #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
    
    amp = np.abs(avgi[0][0]+1j*avgq[0][0])
    amp = avgi[0][0]
    phase = np.angle((avgi[0][0]+1j*avgq[0][0]), deg=True)
    
    axes[0].plot(expt_pts,avgi[0][0],'o-', label='II')
    axes[1].plot(expt_pts, phase,'o-', label='phase')
    # plt.axvline(qubit_cfg["f_ge"]);
    
    fmax = expt_pts[np.argmax( np.abs(avgi[0][0]+1j*avgq[0][0]))]
    # plt.axvline(fmax);
    # print(fmax)
    
    
    def func(x, *p):
        x0, sigma, bg, amp = p
        return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
    
    
    if amp.mean() < 0.5*(amp.max() + amp.min()):
        x0 = [expt_pts[amp.argmax()], 1, amp.mean(), amp.max()-amp.min()]
    else:
        x0 = [expt_pts[amp.argmin()], 1, amp.mean(), -amp.max()+amp.min()]   
    pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
    axes[0].plot(expt_pts, func(expt_pts, *pres), label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
    print(pres)
    axes[0].legend()
    
    if phase.mean() < 0.5*(phase.max() + phase.min()):
        x0 = [expt_pts[phase.argmax()],1, phase.mean(), phase.max()-phase.min()]     
    else:
        x0 = [expt_pts[phase.argmin()],1, phase.mean(), -phase.max()+phase.min()]      
    
    pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
    axes[1].plot(expt_pts, func(expt_pts, *pres), label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
    #axes[1].set_xlim(3080,3105)
    print(pres)
    axes[1].legend()
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([expt_pts,amp, phase])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    
    
#%% Qubit spectro number splitting
if 1: #Qubit spectro number splitting
    from single_qubit import Qubit_spec_num
    from single_qubit import Qubit_spec_num_e
    
    span = 10
    center = 5100
    # center = 213#440.5
    npts = 50
   
    
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":10,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**cavity_cfg,**expt_cfg} #combine configs
    
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']*5)
    cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//5)
    # cfg['qubit_gain'] = 700
    cfg['sigma_selective'] = int(cfg['sigma']*5)
    # cfg['sigma_selective'] = 1000# cfg['sigma']
    cfg['relax_delay'] = 4 #us
    # cfg['ro_gain'] =10000
    # cfg['ro_length'] =3000
    # cfg["ro_adc_length"] = 3000
    # print(cfg)
    # cav_gains = np.linspace(3000,1000,1)
    delays = np.linspace(.01,30,1)
    
    save_amps = []
    save_freqs = []
    save_nbar = []
    qubit_in_e = False
    # for c_pow in cav_gains:
    for delay in delays:
        cfg['delay'] = delay
        cfg['pi_gain_cav'] = 0#int(c_pow)
        cfg["f_01"] = 6171.9

        
        cfg['sigma_cav'] = 100
        cfg['sigma_selective_cav'] = cfg['sigma_cav'] 
        print(cfg)
        qspec_ge=Qubit_spec_num.PulseProbeSpectroscopyProgram(soccfg, cfg)
        
        if qubit_in_e:
            print('qubit in e')
            qspec_ge=Qubit_spec_num_e.PulseProbeSpectroscopyProgram(soccfg, cfg)
        
        expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
        
    
        # print(config)
        fig, axes = plt.subplots(2,1,)#figsize=(13,13))
        plt.suptitle('qubit number splitting, cav gain = %s, cav sigma = %s'%(cfg['pi_gain_cav'],cfg['sigma_cav']))
        # axes[0].plot(expt_pts, amp,'o-', label='I')
        #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
        
        amp = np.abs(avgi[0][0]+1j*avgq[0][0])
        phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
        # phase = np.unwrap(phase)
        axes[0].plot(expt_pts, amp,'o-', label='amp')
        
        if np.max(phase) - np.min(phase) > 350:
            phase[phase<-150] = phase[phase<-150] + 360
        
        axes[1].plot(expt_pts, phase,'o-', label='phase')
        # plt.axvline(qubit_cfg["f_ge"]);
        
        fmax = expt_pts[np.argmax( np.abs(avgi[0][0]+1j*avgq[0][0]))]
        # plt.axvline(fmax);
        # print(fmax)
        
        
        double_peak_fitting = True
        xs = expt_pts
        if double_peak_fitting:
            def double_gaussian(params, x, data):
                dx1 = x-params['center1']
                dx2 = x-params['center2']
                dx3 = x-params['center3']
                dx4 = x-params['center4']
                dx5 = x-params['center5']
                est = (params['background'] + params['amp1'] * np.exp(-np.power(dx1, 2.) / (2 * np.power(params['sigma'], 2.)))
                                            + params['amp2'] * np.exp(-np.power(dx2, 2.) / (2 * np.power(params['sigma'], 2.)))
                                            + params['amp3'] * np.exp(-np.power(dx3, 2.) / (2 * np.power(params['sigma'], 2.)))
                                            + params['amp4'] * np.exp(-np.power(dx4, 2.) / (2 * np.power(params['sigma'], 2.)))
                                            + params['amp5'] * np.exp(-np.power(dx5, 2.) / (2 * np.power(params['sigma'], 2.))))
                return data - est
            
            for iy, ys in enumerate([amp, phase]):
          
          
                # params = lmfit.Parameters()
                # params.add('background', value=min(ys))
                # if ys.mean() < 0.5*(ys.max() + ys.min()):
                #     params.add('amp1', value=(np.max(ys)-np.min(ys))/1.1)
                #     params.add('amp2', value=(np.max(ys)-np.min(ys))/2)
                #     params.add('center1', value=xs[np.argmax(ys)], min=xs[0], max=xs[-1])
                #     params.add('center2', value=xs[np.argmax(ys)] + cfg['chi_qs'], min=xs[0], max=xs[-1])
                # else:   
                #     params.add('amp1', value=-(np.max(ys)-np.min(ys))/1.1)
                #     params.add('amp2', value=-(np.max(ys)-np.min(ys))/2)
                #     params.add('center1', value=xs[np.argmin(ys)], min=xs[0], max=xs[-1])
                #     params.add('center2', value=xs[np.argmin(ys)] -0.6, min=xs[0], max=xs[-1])
                # params.add('sigma', value=(xs[-1]-xs[0])/20, max=(xs[-1]-xs[0])/2)
               
                    
                # result = lmfit.minimize(double_gaussian, params, args=(xs, ys))
                # lmfit.report_fit(result.params)
            
                # fig.axes[iy].plot(xs, -double_gaussian(result.params, xs, 0),label=
                #                   'fit, f={:.10g} MHz  amp={:.10g} MHz,\n f={:.10g} MHz  amp={:.10g} MHz'.format(
                #                   result.params['center1'].value,result.params['amp1'].value,
                #                   result.params['center2'].value,result.params['amp2'].value,))
                # fig.canvas.draw()
                # axes[iy].legend()
                vary_freq = False
                chi_qs = -.61#cfg['chi_qs']
                params = lmfit.Parameters()
                params.add('background', value=min(ys))
                if ys.mean() < 0.5*(ys.max() + ys.min()):
                    params.add('amp1', value=(np.max(ys)-np.min(ys))/1.1)
                    params.add('amp2', value=(np.max(ys)-np.min(ys))/2)
                    params.add('center1', value=cfg['f_ge'], min=xs[0], max=xs[-1], vary = vary_freq)
                    params.add('center2', value=cfg['f_ge']+chi_qs*1, min=xs[0], max=xs[-1], vary = vary_freq)
                    params.add('center3', value=cfg['f_ge']+chi_qs*2, min=xs[0], max=xs[-1], vary = vary_freq)
                    params.add('center4', value=cfg['f_ge']+chi_qs*3, min=xs[0], max=xs[-1], vary = vary_freq)
                    params.add('center5', value=cfg['f_ge']+chi_qs*4, min=xs[0], max=xs[-1], vary = vary_freq)
                    # params.add('center2', expr = "center1 + 2")
                    params.add('amp3', value=(np.max(ys)-np.min(ys))/3)
                    params.add('amp4', value=(np.max(ys)-np.min(ys))/4,)
                    params.add('amp5', value=0, vary = False)#(np.max(ys)-np.min(ys))/5,)
                    # params.add('center3', expr = "center1 + 2* 2")
                else:   
                    params.add('amp1', value=-(np.max(ys)-np.min(ys))/1.1,)
                    params.add('amp2', value=-(np.max(ys)-np.min(ys))/2)
                    params.add('center1', value=cfg['f_ge'], min=xs[0], max=xs[-1], vary = vary_freq)
                    params.add('center2', value=cfg['f_ge']+chi_qs*1, min=xs[0], max=xs[-1], vary = vary_freq)
                    params.add('center3', value=cfg['f_ge']+chi_qs*2, min=xs[0], max=xs[-1], vary = vary_freq)
                    params.add('center4', value=cfg['f_ge']+chi_qs*3, min=xs[0], max=xs[-1], vary = vary_freq)
                    params.add('center5', value=cfg['f_ge']+chi_qs*4, min=xs[0], max=xs[-1], vary = vary_freq)
                    # params.add('center2', expr="center1 +2")
                    params.add('amp3', value=-(np.max(ys)-np.min(ys))/3,)
                    params.add('amp4', value=-(np.max(ys)-np.min(ys))/4,)
                    # params.add('amp5', value=-(np.max(ys)-np.min(ys))/5,)
                    params.add('amp5', value=0, vary = False)#(np.max(ys)-np.min(ys))/5,)

                    # params.add('center3', expr="center1 + 2 * 2")
                params.add('sigma', value=(xs[-1]-xs[0])/40, max=(xs[-1]-xs[0])/2)
               
                    
                result = lmfit.minimize(double_gaussian, params, args=(xs, ys))
                lmfit.report_fit(result.params)
            
                fig.axes[iy].plot(xs, -double_gaussian(result.params, xs, 0),label=
                                  'fit, f={:.5g} MHz  amp={:.5g} MHz,\n f={:.5g} MHz  amp={:.5g} MHz,\n f={:.5g} MHz  amp={:.5g} MHz,\n f={:.5g} MHz  amp={:.5g} MHz,\n f={:.5g} MHz  amp={:.5g} MHz'.format(
                                  result.params['center1'].value,result.params['amp1'].value,
                                  result.params['center2'].value,result.params['amp2'].value,
                                  result.params['center3'].value,result.params['amp3'].value,
                                  result.params['center4'].value,result.params['amp4'].value,
                                  result.params['center5'].value,result.params['amp5'].value,))
                fig.canvas.draw()
                axes[iy].legend()
                
                if iy == 0:
                    save_amps.append([result.params['amp1'].value,result.params['amp2'].value,
                                      result.params['amp3'].value,result.params['amp4'].value,
                                      result.params['amp5'].value])
                    save_freqs.append([result.params['center1'].value, result.params['center2'].value,
                                       result.params['center3'].value,result.params['center4'].value,result.params['center5'].value])
                    amps_fit = np.array([result.params['amp1'].value,result.params['amp2'].value,
                                      result.params['amp3'].value,result.params['amp4'].value,
                                      result.params['amp5'].value])
                    nbar = np.sum(amps_fit * np.linspace(0,4,5))/np.sum(amps_fit)
                    save_nbar.append(nbar)
        else:
            def func(x, *p):
                x0, sigma, bg, amp = p
                return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
            
            
            if amp.mean() < 0.5*(amp.max() + amp.min()):
                x0 = [expt_pts[amp.argmax()], 0.1, amp.mean(), amp.max()-amp.min()]
            else:
                x0 = [expt_pts[amp.argmin()], 0.1, amp.mean(), -amp.max()+amp.min()]   
            pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
            axes[0].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.5g} MHz  sigma={:.5g} MHz'.format(pres[0],pres[1]))
            print(pres)
            axes[0].legend()
            
            if phase.mean() < 0.5*(phase.max() + phase.min()):
                x0 = [expt_pts[phase.argmax()], 0.1, phase.mean(), phase.max()-phase.min()]     
            else:
                x0 = [expt_pts[phase.argmin()], 0.1, phase.mean(), -phase.max()+phase.min()]      
            
            pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
            axes[1].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.5g} MHz  sigma={:.5g} MHz'.format(pres[0],pres[1]))
            #axes[1].set_xlim(3080,3105)
            print(pres)
            axes[1].legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)

        QA = np.concatenate([save_freqs,save_amps])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_num_split_freq_amp.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        
        QA = np.concatenate([delays,save_nbar])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_num_split_nbar.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)

#%% Qubit spectro number splitting (active reset)
if 1: #Qubit spectro number splitting active reset
    from single_qubit import active_reset_qubit_spec_number_splitting
    
    span = 20
    
    # center =6258.544
    center = 288
    npts = 40
    cav_12 = False
    qubit_in_e = True
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":10,
              'cav_12' : cav_12, 'qubit_in_e': qubit_in_e,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    
            
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**cavity_cfg,**expt_cfg} #combine configs
    cfg["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
    cfg['ar_delay'] =2
    
    cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//2)
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain_selective'])
    # cfg['qubit_gain'] = 9000
    cfg['sigma_cav'] = 300
    cfg['sigma_selective'] = cfg['sigma']*2

    cfg['relax_delay'] = 200 #us
    if cav_12:
        cfg['sigma_12'] = 200
        cfg['pi_gain_12'] = 5000

    # cfg['f_01'] = 6169.4
    cfg['f_01'] = 6172
    cav_gains = np.linspace(2000,10000,1)
    delays = np.linspace(0, 50, 15)
    f_12_list = np.linspace(6170, 6195,1)
    save_amps = []
    save_freqs = []
    save_nbar = []
    
    
    cent_vary = False 

    # for isweep,f_12 in enumerate(f_12_list):    
    for isweep,delay in enumerate(delays):    
    # for isweep,c_pow in enumerate(cav_gains):
        # cfg['pi_gain_cav'] = int(c_pow)
        # cfg['f_12'] = f_12
        cfg['pi_gain_cav'] = 3000
        cfg['delay'] = delay
        # cfg["pulse_type"] = 'square'
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
        # cfg['f_01'] = 
        qspec_ge=active_reset_qubit_spec_number_splitting.PulseProbeSpectroscopyProgram(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
        
    
        # print(config)
        fig, axes = plt.subplots(2,1,)#figsize=(13,13))
        plt.suptitle('qubit spectroscopy #%s'%(isweep))
        #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
        #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
        ro_index = 1
        amp = np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index])
        amp = avgi[0][ro_index]
        phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg=True)
        
        axes[0].plot(expt_pts, amp,'o-', label='I')
        axes[1].plot(expt_pts, phase,'o-', label='phase')
        # plt.axvline(qubit_cfg["f_ge"]);
        
        fmax = expt_pts[np.argmax( np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index]))]
        # plt.axvline(fmax);
        # print(fmax)
        double_peak_fitting = False
        triple_peak_fitting = True
        single_peak_fitting = False
        xs = expt_pts
        if double_peak_fitting:
            def double_gaussian(params, x, data):
                dx1 = x-params['center1']
                dx2 = x-params['center2']
                est = (params['background'] + params['amp1'] * np.exp(-np.power(dx1, 2.) / (2 * np.power(params['sigma'], 2.)))
                                            + params['amp2'] * np.exp(-np.power(dx2, 2.) / (2 * np.power(params['sigma'], 2.))))
                return data - est
            
            for iy, ys in enumerate([amp, phase]):
      
                if np.average(ys) > (np.max(ys) + np.min(ys))/2:
                    fit_amp = -(np.max(ys)-np.min(ys))/1.1
                else:
                    fit_amp = (np.max(ys)-np.min(ys))/1.1
                params = lmfit.Parameters()
                params.add('background', value=min(ys))
                params.add('amp1', value=fit_amp)
                params.add('amp2', value=fit_amp/2)
                params.add('sigma', value=(xs[-1]-xs[0])/20, max=(xs[-1]-xs[0])/2)
                params.add('center1', value=cfg['f_ge'], min=xs[0], max=xs[-1], vary = cent_vary)
                params.add('center2', value=cfg['f_ge'] + cfg['chi_qs'], min=xs[0], max=xs[-1],vary = cent_vary)
                    
                result = lmfit.minimize(double_gaussian, params, args=(xs, ys))
                lmfit.report_fit(result.params)
            
                fig.axes[iy].plot(xs, -double_gaussian(result.params, xs, 0),label=
                                  'fit, f={:.10g} MHz  amp={:.10g} MHz,\n f={:.10g} MHz  amp={:.10g} MHz,'.format(
                                  result.params['center1'].value,result.params['amp1'].value,
                                  result.params['center2'].value,result.params['amp2'].value))
                fig.canvas.draw()
                axes[iy].legend()
                
                
                if iy == 0:
                    save_amps.append([result.params['amp1'].value,result.params['amp2'].value,
                                      ])
                    save_freqs.append([result.params['center1'].value, result.params['center2'].value,
                                       ])
                    amps_fit = np.array([result.params['amp1'].value,result.params['amp2'].value,
                                      ])
                    nbar = np.sum(amps_fit * np.linspace(0,1,2))/np.sum(amps_fit)
                    save_nbar.append(nbar)
        if triple_peak_fitting:
            def triple_gaussian(params, x, data):
                dx1 = x-params['center1']
                dx2 = x-params['center2']
                dx3 = x-params['center3']
                est = (params['background'] + params['amp1'] * np.exp(-np.power(dx1, 2.) / (2 * np.power(params['sigma'], 2.)))
                                            + params['amp2'] * np.exp(-np.power(dx2, 2.) / (2 * np.power(params['sigma'], 2.)))
                                            + params['amp3'] * np.exp(-np.power(dx3, 2.) / (2 * np.power(params['sigma'], 2.))))
                return data - est
            
            for iy, ys in enumerate([amp, phase]):
      
                if np.average(ys) > (np.max(ys) + np.min(ys))/2:
                    fit_amp = -(np.max(ys)-np.min(ys))/1.1
                else:
                    fit_amp = (np.max(ys)-np.min(ys))/1.1
                params = lmfit.Parameters()
                params.add('background', value=min(ys))
                params.add('amp1', value=fit_amp)
                params.add('amp2', value=fit_amp/2)
                params.add('amp3', value=fit_amp/4)
                params.add('sigma', value=(xs[-1]-xs[0])/20, max=(xs[-1]-xs[0])/2)
                params.add('center1', value=cfg['f_ge'], min=xs[0], max=xs[-1], vary = cent_vary)
                params.add('center2', value=cfg['f_ge'] + cfg['chi_qs'], min=xs[0], max=xs[-1],vary = cent_vary)
                params.add('center3', value=cfg['f_ge'] + cfg['chi_qs'] - 5, min=xs[0], max=xs[-1],vary = cent_vary)
                    
                result = lmfit.minimize(triple_gaussian, params, args=(xs, ys))
                lmfit.report_fit(result.params)
            
                fig.axes[iy].plot(xs, -triple_gaussian(result.params, xs, 0),label=
                                  'fit, f={:.10g} MHz  amp={:.10g} MHz,\n f={:.10g} MHz  amp={:.10g} MHz, \n f={:.10g} MHz  amp={:.10g} MHz'.format(
                                  result.params['center1'].value,result.params['amp1'].value,
                                  result.params['center2'].value,result.params['amp2'].value,
                                  result.params['center3'].value,result.params['amp3'].value,))
                fig.canvas.draw()
                axes[iy].legend()
                
                
                if iy == 0:
                    save_amps.append([result.params['amp1'].value,result.params['amp2'].value,result.params['amp3'].value
                                      ])
                    save_freqs.append([result.params['center1'].value, result.params['center2'].value,result.params['center3'].value
                                       ])
                    amps_fit = np.array([result.params['amp1'].value,result.params['amp2'].value,result.params['amp3'].value
                                      ])
                    nbar = np.sum(amps_fit * np.linspace(0,2,3))/np.sum(amps_fit)
                    save_nbar.append(nbar)
      
      
        if single_peak_fitting:        
        
            def func(x, *p):
                x0, sigma, bg, amp = p
                return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
            
            
            if amp.mean() < 0.5*(amp.max() + amp.min()):
                x0 = [expt_pts[amp.argmax()], 0.1, amp.mean(), amp.max()-amp.min()]
            else:
                x0 = [expt_pts[amp.argmin()], 0.1, amp.mean(), -amp.max()+amp.min()]   
            pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
            axes[0].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
            print(pres)
            axes[0].legend()
            
            if phase.mean() < 0.5*(phase.max() + phase.min()):
                x0 = [expt_pts[phase.argmax()], 0.1, phase.mean(), phase.max()-phase.min()]     
            else:
                x0 = [expt_pts[phase.argmin()], 0.1, phase.mean(), -phase.max()+phase.min()]      
            
            pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
            axes[1].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
            #axes[1].set_xlim(3080,3105)
            print(pres)
            axes[1].legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
    if isweep > 1:    
        QA = np.concatenate([save_freqs,save_amps])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_num_split_freq_amp.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        
        QA = np.concatenate([delays[0:len(save_nbar)],save_nbar])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_num_split_nbar.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
    
#%% Qubit spectro FWM pre seq (active reset)
if 1: #Qubit spectro number splitting active reset
    from single_qubit import Active_reset_FWM_preseq_spec
    
    span = 20
    
    # center =6258.544
    center = 213.5
    npts = 400
   
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 200,"rounds":5,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    
            
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**cavity_cfg,**expt_cfg} #combine configs
    cfg["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
    cfg['ar_delay'] =2
    
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//50)
    cfg['qubit_gain'] = int(qubit_cfg['pi_gain']/4.9)
    # cfg['qubit_gain'] = 9000
    cfg['sigma_selective'] = cfg['sigma']*4.9
    cfg['sigma_cav'] = 500
    cfg['relax_delay'] = 5 #us
    # cfg['ro_gain'] = 2000
    cav_gains = np.linspace(30000,15000,1)
    for c_pow in cav_gains:
        cfg['pi_gain_cav'] = int(c_pow)
        # cfg["pulse_type"] = 'square'
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
        # cfg['f_01'] = 
        qspec_ge=active_reset_qubit_spec_number_splitting.PulseProbeSpectroscopyProgram(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
        
    
        # print(config)
        fig, axes = plt.subplots(2,1,)#figsize=(13,13))
        plt.suptitle('qubit spectroscopy')
        #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
        #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
        ro_index = 1
        amp = np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index])
        amp = avgi[0][ro_index]
        phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg=True)
        
        axes[0].plot(expt_pts, amp,'o-', label='I')
        axes[1].plot(expt_pts, phase,'o-', label='phase')
        # plt.axvline(qubit_cfg["f_ge"]);
        
        fmax = expt_pts[np.argmax( np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index]))]
        # plt.axvline(fmax);
        # print(fmax)
        
        
        def func(x, *p):
            x0, sigma, bg, amp = p
            return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
        
        
        if amp.mean() < 0.5*(amp.max() + amp.min()):
            x0 = [expt_pts[amp.argmax()], 0.1, amp.mean(), amp.max()-amp.min()]
        else:
            x0 = [expt_pts[amp.argmin()], 0.1, amp.mean(), -amp.max()+amp.min()]   
        pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
        axes[0].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
        print(pres)
        axes[0].legend()
        
        if phase.mean() < 0.5*(phase.max() + phase.min()):
            x0 = [expt_pts[phase.argmax()], 0.1, phase.mean(), phase.max()-phase.min()]     
        else:
            x0 = [expt_pts[phase.argmin()], 0.1, phase.mean(), -phase.max()+phase.min()]      
        
        pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
        axes[1].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
        #axes[1].set_xlim(3080,3105)
        print(pres)
        axes[1].legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
    

#%% storage cav spectro  
if 1: #storage cav spectro
    from single_qubit import Storage_spec
    from single_qubit import Active_Reset_Storage_Spec
    from single_qubit.test_storage_qubit_same_channel import PulseProbeSpectroscopyProgram
    
    span =2
    center =6178
    # center = 3090
    npts = 100
   
    
    AR = False
    
    
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":5,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    
            
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**cavity_cfg,**expt_cfg} #combine configs
    
    cfg['qubit_gain'] =0
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']/2)
    # cfg['pulse_type_c'] = "square"
    cfg['pi_gain_cav'] = 3000
    # cfg['sigma_selective'] = cfg['sigma']*10
    cfg['sigma_cav'] = 500
    cfg['relax_delay'] = int(5) #us
    
    if AR:
        cfg["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
        cfg['ar_delay'] =3
        
    # cfg['ro_gain'] = 2000
    print(cfg)
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    if AR:
        qspec_ge=Active_Reset_Storage_Spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
        ro_index = 1
    else:
        # 
        # qspec_ge = PulseProbeSpectroscopyProgram(soccfg, cfg)
        qspec_ge=Storage_spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
        ro_index = 0
    
    # print(qspec_ge)
    expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
    

    # print(config)
    fig, axes = plt.subplots(2,1,)#figsize=(13,13))
    plt.suptitle('cavity spectroscopy')
    #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
    #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
    
    amp = np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index])
    phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg=True)
    
    if AR:
        axes[0].plot(expt_pts, avgi[0][ro_index],'o-', label='I')
        amp = avgi[0][ro_index]
    else:            
        axes[0].plot(expt_pts, amp,'o-', label='amp')
    axes[1].plot(expt_pts, phase,'o-', label='phase')
    # plt.axvline(qubit_cfg["f_ge"]);
    
    fmax = expt_pts[np.argmax( np.abs(avgi[0][0]+1j*avgq[0][0]))]
    # plt.axvline(fmax);
    # print(fmax)
    
    
    def func(x, *p):
        x0, sigma, bg, amp = p
        return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
    
    
    if amp.mean() < 0.5*(amp.max() + amp.min()):
        x0 = [expt_pts[amp.argmax()], 0.1*10, amp.mean(), amp.max()-amp.min()]
    else:
        x0 = [expt_pts[amp.argmin()], 0.1*10, amp.mean(), -amp.max()+amp.min()]   
    pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
    axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
    print(pres)
    axes[0].legend()
    
    if phase.mean() < 0.5*(phase.max() + phase.min()):
        x0 = [expt_pts[phase.argmax()], 0.1*10, phase.mean(), phase.max()-phase.min()]     
    else:
        x0 = [expt_pts[phase.argmin()], 0.1*10, phase.mean(), -phase.max()+phase.min()]      
    
    pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
    axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
    #axes[1].set_xlim(3080,3105)
    print(pres)
    axes[1].legend()
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_storage_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([expt_pts,amp, phase])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_storage_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    

#%% storage cav spectro 1-2
if 1: #storage cav spectro 1-2
    from single_qubit import storage_1_to_2_spec
    
    span =6
    center =6178
    # center = 3090
    npts = 100
   
    
    AR = True
    
    
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":5,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    
            
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**cavity_cfg,**expt_cfg} #combine configs
    cfg['cav_probe_gain'] = int(12000)
    
    cfg['qubit_gain'] =0
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']/2)
    # cfg['pulse_type_c'] = "square"
    cfg['pi_gain_cav'] = int(5000)
    
    cfg['sigma_cav'] = 200
    cfg['sigma_selective_cav'] = cfg['sigma_cav']
    cfg['relax_delay'] = int(70) #us
    
    if AR:
        cfg["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
        cfg['ar_delay'] =3
        
    # cfg['ro_gain'] = 2000
    print(cfg)
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    if AR:
        qspec_ge=storage_1_to_2_spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
        ro_index = 1
    else:
        # 
        # qspec_ge = PulseProbeSpectroscopyProgram(soccfg, cfg)
        qspec_ge=Storage_spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
        ro_index = 0
    
    # print(qspec_ge)
    expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
    

    # print(config)
    fig, axes = plt.subplots(2,1,)#figsize=(13,13))
    plt.suptitle('cavity spectroscopy')
    #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
    #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
    
    amp = np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index])
    phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg=True)
    
    if AR:
        axes[0].plot(expt_pts, avgi[0][ro_index],'o-', label='I')
        amp = avgi[0][ro_index]
    else:            
        axes[0].plot(expt_pts, amp,'o-', label='amp')
    axes[1].plot(expt_pts, phase,'o-', label='phase')
    # plt.axvline(qubit_cfg["f_ge"]);
    
    fmax = expt_pts[np.argmax( np.abs(avgi[0][0]+1j*avgq[0][0]))]
    # plt.axvline(fmax);
    # print(fmax)
    
    
    def func(x, *p):
        x0, sigma, bg, amp = p
        return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
    
    
    if amp.mean() < 0.5*(amp.max() + amp.min()):
        x0 = [expt_pts[amp.argmax()], 0.1*10, amp.mean(), amp.max()-amp.min()]
    else:
        x0 = [expt_pts[amp.argmin()], 0.1*10, amp.mean(), -amp.max()+amp.min()]   
    pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
    axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
    print(pres)
    axes[0].legend()
    
    if phase.mean() < 0.5*(phase.max() + phase.min()):
        x0 = [expt_pts[phase.argmax()], 0.1*10, phase.mean(), phase.max()-phase.min()]     
    else:
        x0 = [expt_pts[phase.argmin()], 0.1*10, phase.mean(), -phase.max()+phase.min()]      
    
    pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
    axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
    #axes[1].set_xlim(3080,3105)
    print(pres)
    axes[1].legend()
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_storage_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([expt_pts,amp, phase])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_storage_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
#%% chi matching with storage spec
if 1: 
    # from single_qubit import Active_Reset_Qubit_Spec_FWM_f
    from single_qubit import chi_matching_storage_spec
    
    
    span =8
    center =6028
    # center = 3036.5
    npts = 100
    
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 200,"rounds":5,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    AR = False
    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**cavity_cfg,**chi_cfg,**expt_cfg} #combine configs
    cfg["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
    cfg['ar_delay'] =2
    
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//10)
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain_selective'])
    cfg['qubit_gain'] = 10000
    cfg['sigma_selective'] = soccfg.us2cycles(2)#cfg['sigma']*10
    # cfg['sigma_cav'] = 500
    cfg['relax_delay'] = 3 #us
    # cfg['f_res'] = 49
    
    # cav_gains = np.linspace(30000,15000,1)
    chi_freqs = np.linspace(100 ,500, 1)
    QD=np.zeros(npts)
    QE=np.zeros(npts)
    X1 = chi_freqs
    # chi_gains = np.linspace(0,30000,31)
    # for f_pow in chi_gains:
        
    #     print(50 * '#')
    #     print(f_pow)
        
        
    # for chi_gain in chi_gains:
    for chi_freq in chi_freqs:
        print(50 * '#')
        print(chi_freq)
        cfg['pi_gain_chi'] = int(0000)#int(chi_gain) #7000#int(f_pow)
        cfg['f_chi'] = chi_freq
        cfg['sigma_chi'] = soccfg.us2cycles(2.5, gen_ch=hw_cfg['fwm_ch'])
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
        # cfg['f_01'] = 
        # if AR:
            # qspec_ge=Active_Reset_Qubit_Spec_FWM_f.PulseProbeSpectroscopyProgram(soccfg, cfg)
            # expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
            
        # else:
        qspec_chi=chi_matching_storage_spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_chi.acquire(soc,load_pulses=True,progress=True)
    
        # print(config)
        fig, axes = plt.subplots(2,1,)#figsize=(13,13))
        plt.suptitle('chi matching storage spec, drive freq @ %s'%(chi_freq))
        # plt.suptitle('chi matching storage spec, drive po @ %s'%(f_pow))
        #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
        #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
        ro_index = 1
        if AR:          
            amp = np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index])
            amp = avgi[0][ro_index]
            phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg=True)
        
        else:
            amp = np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index])
            phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg=True)
        
        axes[0].plot(expt_pts, amp,'o-', label='amp')
        axes[1].plot(expt_pts, phase,'o-', label='phase')
        
        QD=np.column_stack([QD,amp])
        QE=np.column_stack([QE,phase])
        # plt.axvline(qubit_cfg["f_ge"]);
        
        fmax = expt_pts[np.argmax( np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index]))]
        # plt.axvline(fmax);
        # print(fmax)
        double_peak_fitting = True
        xs = expt_pts
        if double_peak_fitting:
            def double_gaussian(params, x, data):
                dx1 = x-params['center1']
                dx2 = x-params['center2']
                est = (params['background'] + params['amp1'] * np.exp(-np.power(dx1, 2.) / (2 * np.power(params['sigma'], 2.)))
                                            + params['amp2'] * np.exp(-np.power(dx2, 2.) / (2 * np.power(params['sigma'], 2.))))
                return data - est
            
            for iy, ys in enumerate([amp, phase]):


                params = lmfit.Parameters()
                params.add('background', value=min(ys))
                params.add('amp1', value=(np.max(ys)-np.min(ys))/1.1)
                params.add('amp2', value=(np.max(ys)-np.min(ys))/2)
                params.add('sigma', value=(xs[-1]-xs[0])/20, max=(xs[-1]-xs[0])/2)
                params.add('center1', value=xs[np.argmax(ys)], min=xs[0], max=xs[-1])
                params.add('center2', value=xs[np.argmax(ys)] + config['chi_qs'], min=xs[0], max=xs[-1])
                    
                result = lmfit.minimize(double_gaussian, params, args=(xs, ys))
                lmfit.report_fit(result.params)
            
                fig.axes[iy].plot(xs, -double_gaussian(result.params, xs, 0),label=
                                  'fit, f={:.10g} MHz  amp={:.10g} MHz,\n f={:.10g} MHz  amp={:.10g} MHz'.format(
                                  result.params['center1'].value,result.params['amp1'].value,
                                  result.params['center2'].value,result.params['amp2'].value,))
                fig.canvas.draw()
                axes[iy].legend()
                


        else:
            def func(x, *p):
                x0, sigma, bg, amp = p
                return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
            
            
            if amp.mean() < 0.5*(amp.max() + amp.min()):
                x0 = [expt_pts[amp.argmax()], 0.1, amp.mean(), amp.max()-amp.min()]
            else:
                x0 = [expt_pts[amp.argmin()], 0.1, amp.mean(), -amp.max()+amp.min()]   
            pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
            axes[0].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
            print(pres)
            axes[0].legend()
            
            if phase.mean() < 0.5*(phase.max() + phase.min()):
                x0 = [expt_pts[phase.argmax()], 0.1, phase.mean(), phase.max()-phase.min()]     
            else:
                x0 = [expt_pts[phase.argmin()], 0.1, phase.mean(), -phase.max()+phase.min()]      
            
            pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
            axes[1].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
            #axes[1].set_xlim(3080,3105)
            print(pres)
            axes[1].legend()
            
            
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_chi_matching_storage_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_chi_matching_storage_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        
        if len(X1) > 2:
            plt.close()
        
    # X1 = chi_freqs[:]
    # X1 = chi_gains        
    if len(X1) > 1:
        QD1=QD[:,1:] 
        QE1=QE[:,1:]  
       

        
    
        plt.figure(figsize=(13,10))
        X=X1
        Y=expt_pts
        X,Y = np.meshgrid(X,Y)
        plt.subplot(211)
        Z=QD1
        plt.pcolormesh(X,Y,Z)#, vmax = 1.1, vmin = 0.8)
        plt.colorbar()
        plt.ylabel('Freqeuncy')
        # plt.xlabel('time (hour)')
        # plt.xlabel('drive gain')
        
        plt.subplot(212)
        Z2=QE1
        plt.pcolormesh(X,Y,Z2)
        plt.colorbar()
        plt.ylabel('Freqeuncy')
        # plt.xlabel('time (hour)')
        plt.xlabel('drive frequency')
        # plt.xlabel('drive gain')
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_chi_matching_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        DataALL=np.column_stack([X,Y,Z,Z2])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_2d_sweep_chi_matching_ssb.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, DataALL)    
        
        
        
#%% chi matching with Qubit spectro number splitting
if 1:
    from single_qubit import chi_matching_number_splitting
    
    span = 10
    center = 240
    # center = 213#440.5
    npts = 100
    QD=np.zeros(npts)
    QE=np.zeros(npts)
    
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":10,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    
    
            
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**cavity_cfg,**chi_cfg,**expt_cfg} #combine configs
    
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']*5)
    cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//15)
    # cfg['qubit_gain'] = 700
    cfg['sigma_selective'] = int(cfg['sigma']*15)
    # cfg['sigma_selective'] = 1000# cfg['sigma']
    cfg['relax_delay'] = 5 #us
    # cfg['ro_gain'] =10000
    # cfg['ro_length'] =1000
    # print(cfg)

    cfg["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
    cfg['ar_delay'] =3
    # cfg['f_chi'] = 1225
    # cfg['sigma_chi'] = soccfg.us2cycles(2.1, gen_ch=hw_cfg['chi_ch'])
    
    

    cav_gains = np.linspace(0,6000,1)
    chi_gains = np.linspace(0,16000,1)
    chi_freqs = np.linspace(1215,1230,1)
    X1 = chi_freqs

    # for c_pow in cav_gains:
    # for chi_gain in chi_gains:
    for chi_freq in chi_freqs:
        cfg['pi_gain_chi'] = 15000 #int(chi_gain)
        cfg['pi_gain_cav'] = 0#15000 #int(c_pow)
        cfg['f_chi'] = chi_freq

        # cfg["f_01"] = 6031.5
        cfg["f_01"] = 3036.5

        
        cfg['sigma_cav'] =soccfg.us2cycles(0.05, gen_ch=hw_cfg['cavity_ch'])
        cfg['sigma_chi'] = cfg['sigma_cav'] +  cfg['sigma_selective'] + soccfg.us2cycles(0.6, gen_ch=hw_cfg['chi_ch'])
        cfg['sigma_selective_cav'] = cfg['sigma_cav'] 
        print(cfg)
        qspec_ge=chi_matching_number_splitting.PulseProbeSpectroscopyProgram(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
        
    
        # print(config)
        fig, axes = plt.subplots(2,1,)#figsize=(13,13))
        plt.suptitle('qubit number splitting with chi drive')
        #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
        #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
        
        amp = np.abs(avgi[0][0]+1j*avgq[0][0])
        phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
        # phase = np.unwrap(phase)
        axes[0].plot(expt_pts, amp,'o-', label='amp')
        
        # cfg['f_ge'] = 258.76
        # for k in range(3):
        #     axes[0].axvline(x = cfg['f_ge'] + k * cfg['chi_qs'], ls = '--', color = 'k')
        
        if np.max(phase) - np.min(phase) > 350:
            phase[phase<-150] = phase[phase<-150] + 360
        
        axes[1].plot(expt_pts, phase,'o-', label='phase')
        # plt.axvline(qubit_cfg["f_ge"]);
        
        fmax = expt_pts[np.argmax( np.abs(avgi[0][0]+1j*avgq[0][0]))]
        # plt.axvline(fmax);
        # print(fmax)
        
        
        QD=np.column_stack([QD,amp])
        QE=np.column_stack([QE,phase])
        
        double_peak_fitting = True
        xs = expt_pts
        if double_peak_fitting:
            def double_gaussian(params, x, data):
                dx1 = x-params['center1']
                dx2 = x-params['center2']
                dx3 = x-params['center3']
                est = (params['background'] + params['amp1'] * np.exp(-np.power(dx1, 2.) / (2 * np.power(params['sigma'], 2.)))
                                            + params['amp2'] * np.exp(-np.power(dx2, 2.) / (2 * np.power(params['sigma'], 2.)))
                                            + params['amp3'] * np.exp(-np.power(dx3, 2.) / (2 * np.power(params['sigma'], 2.))))
                return data - est
            
            for iy, ys in enumerate([amp, phase]):
          
          
                params = lmfit.Parameters()
                params.add('background', value=min(ys))
                if ys.mean() < 0.5*(ys.max() + ys.min()):
                    params.add('amp1', value=(np.max(ys)-np.min(ys))/1.1)
                    params.add('amp2', value=(np.max(ys)-np.min(ys))/2)
                    params.add('center1', value=xs[np.argmax(ys)], min=xs[0], max=xs[-1])
                    params.add('center2', value=xs[np.argmax(ys)] + cfg['chi_qs'], min=xs[0], max=xs[-1])
                    params.add('amp3', value=(np.max(ys)-np.min(ys))/3)
                    params.add('center3', value=xs[np.argmax(ys)]+ 2* cfg['chi_qs'], min=xs[0], max=xs[-1])
                else:   
                    params.add('amp1', value=-(np.max(ys)-np.min(ys))/1.1)
                    params.add('amp2', value=-(np.max(ys)-np.min(ys))/2)
                    params.add('center1', value=xs[np.argmin(ys)], min=xs[0], max=xs[-1])
                    params.add('center2', value=xs[np.argmin(ys)] + cfg['chi_qs'], min=xs[0], max=xs[-1])
                    params.add('amp3', value=-(np.max(ys)-np.min(ys))/3)
                    params.add('center3', value=xs[np.argmin(ys)]+ 2* cfg['chi_qs'], min=xs[0], max=xs[-1])
                params.add('sigma', value=(xs[-1]-xs[0])/40, max=(xs[-1]-xs[0])/2)
               
                    
                result = lmfit.minimize(double_gaussian, params, args=(xs, ys))
                lmfit.report_fit(result.params)
            
                fig.axes[iy].plot(xs, -double_gaussian(result.params, xs, 0),label=
                                  'fit, f={:.10g} MHz  amp={:.10g} MHz,\n f={:.10g} MHz  amp={:.10g} MHz,\n f={:.10g} MHz  amp={:.10g} MHz'.format(
                                  result.params['center1'].value,result.params['amp1'].value,
                                  result.params['center2'].value,result.params['amp2'].value,
                                  result.params['center3'].value,result.params['amp3'].value,))
                fig.canvas.draw()
                axes[iy].legend()
                
          
          
        else:
            def func(x, *p):
                x0, sigma, bg, amp = p
                return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
            
            
            if amp.mean() < 0.5*(amp.max() + amp.min()):
                x0 = [expt_pts[amp.argmax()], 0.1, amp.mean(), amp.max()-amp.min()]
            else:
                x0 = [expt_pts[amp.argmin()], 0.1, amp.mean(), -amp.max()+amp.min()]   
            pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
            axes[0].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
            print(pres)
            axes[0].legend()
            
            if phase.mean() < 0.5*(phase.max() + phase.min()):
                x0 = [expt_pts[phase.argmax()], 0.1, phase.mean(), phase.max()-phase.min()]     
            else:
                x0 = [expt_pts[phase.argmin()], 0.1, phase.mean(), -phase.max()+phase.min()]      
            
            pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
            axes[1].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
            #axes[1].set_xlim(3080,3105)
            print(pres)
            axes[1].legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        
    # X1 = cav_gains[:]
    # X1 = chi_gains        
    if len(X1) > 1:
        QD1=QD[:,1:] 
        QE1=QE[:,1:]  
       

        
    
        plt.figure(figsize=(13,10))
        X=X1
        Y=expt_pts
        X,Y = np.meshgrid(X,Y)
        plt.subplot(211)
        Z=QD1
        plt.pcolormesh(X,Y,Z)#, vmax = 1.1, vmin = 0.8)
        plt.colorbar()
        plt.ylabel('Freqeuncy')
        # plt.xlabel('time (hour)')
        plt.xlabel('drive gain')
        
        plt.subplot(212)
        Z2=QE1
        plt.pcolormesh(X,Y,Z2)
        plt.colorbar()
        plt.ylabel('Freqeuncy')
        # plt.xlabel('time (hour)')
        # plt.xlabel('drive frequency')
        plt.xlabel('drive gain')
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_chi_matching_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        DataALL=np.column_stack([X,Y,Z,Z2])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_2d_sweep_chi_matching_ssb.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, DataALL)            
#%% FWM spec (active reset) f state
if 1: #Qubit spectro number splitting active reset
    from single_qubit import Active_Reset_FWM_Spec
    
    span = 50
    
    # center =6258.544
    center = 1750
    npts = 100
   
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":5,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    
            
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**cavity_cfg,**fwm_cfg,**expt_cfg} #combine configs
    cfg["reset_threshold"] = int(config["threshold"]*config["ro_length"])
    cfg['ar_delay'] =2
    
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//50)
    # cfg['qubit_gain'] = 9000


    cfg['relax_delay'] = 200 #us
    # cfg['ro_gain'] = 2000
    
    fwm_gains =np.linspace(1000, 32000, )
    # wf_freqs = np.linspace(11010, 14000, 1)
    for f_pow in fwm_gains:
    # for icount, wf_freq in enumerate(wf_freqs):
        # WindFreak.do_set_frequency(wf_freq*1e6)

        cfg['pi_gain_fwm'] = int(f_pow)
        cfg['sigma_fwm'] = soccfg.us2cycles(3, gen_ch=hw_cfg['fwm_ch'])
        # cfg["pulse_type"] = 'square'
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
        # cfg['f_01'] = 
        qspec_ge=Active_Reset_FWM_Spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
        
    
        # print(config)
        fig, axes = plt.subplots(2,1,)#figsize=(13,13))
        plt.suptitle('fwm spectroscopy # %s'%(icount))
        #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
        #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
        ro_index = 0
        amp = np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index])
        # amp = avgi[0][ro_index]
        phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg=True)
        
        axes[0].plot(expt_pts, amp,'o-', label='amp')
        axes[1].plot(expt_pts, phase,'o-', label='phase')
        # plt.axvline(qubit_cfg["f_ge"]);
        
        fmax = expt_pts[np.argmax( np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index]))]
        # plt.axvline(fmax);
        # print(fmax)
        
        
        def func(x, *p):
            x0, sigma, bg, amp = p
            return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
        
        
        if amp.mean() < 0.5*(amp.max() + amp.min()):
            x0 = [expt_pts[amp.argmax()], 0.1, amp.mean(), amp.max()-amp.min()]
        else:
            x0 = [expt_pts[amp.argmin()], 0.1, amp.mean(), -amp.max()+amp.min()]   
        pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
        axes[0].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
        print(pres)
        axes[0].legend()
        
        if phase.mean() < 0.5*(phase.max() + phase.min()):
            x0 = [expt_pts[phase.argmax()], 0.1, phase.mean(), phase.max()-phase.min()]     
        else:
            x0 = [expt_pts[phase.argmin()], 0.1, phase.mean(), -phase.max()+phase.min()]      
        
        pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
        axes[1].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
        #axes[1].set_xlim(3080,3105)
        print(pres)
        axes[1].legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_fwm_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_fwm_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        
        
        
#%% FWM Time Rabi (active reset) f state
from single_qubit import Active_Reset_FWM_Time_Rabi


if 1: #time rabi
   
    start = soccfg.us2cycles(4*0.0023, gen_ch=hw_cfg['qubit_ch'])
    end = soccfg.us2cycles(10, gen_ch=hw_cfg['qubit_ch'])
    ntps =101
    
    
    expt_cfg={
            "start":start, "step":max([1,(end-start)//(ntps-1)]),
            "expts":ntps, "reps": 100, "rounds":20
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**cavity_cfg,**fwm_cfg,**expt_cfg} #combine configs
    config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
    config['ar_delay'] =2
    expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]

    # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
    config['pi_gain_fwm'] =30000
    
    config['relax_delay'] = 200
    
    config['f_fwm'] =1471
    WindFreak.do_set_frequency(11000*1e6)

    print(config)
        
    
    results_amp=[]
    results_angle=[]
    results_proj=[]
    results_I = []
    for length in tqdm(expt_pts):
        config["sigma_fwm"]=length
    
        rabi=Active_Reset_FWM_Time_Rabi.TimeRabiSpectroscopyProgram(soccfg, config)
        avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
        ro_index = 1
        amp = np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index])
        Ivalue = avgi[0][ro_index]
        angle = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg=True)
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][ro_index]+1j*avgq[0][ro_index] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    
        results_amp.append(amp)
        results_angle.append(angle)
        results_proj.append(proj)
        results_I.append(Ivalue)
        
    results = results_amp
    xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=2)*4 *1000
    plt.figure()
    plt.subplot(111, title="Length Rabi Oscillations", xlabel="Pulse length (ns)",)# ylabel="Phase (deg)")
    plt.plot(xs,results,'o-')
    #plt.ylim([150,180])
    def fit_rabi(x, *p):
        ofs, period, amplitude = p
        est = ofs + amplitude * np.cos(2*np.pi*x /period)
        return est

    ys = np.array(results)
    # xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=2)*1000
    params = [ ys.mean(),xs[-1]/2, (ys.max()-ys.min())/2]
    pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
    plt.plot(xs, fit_rabi(xs, *pres), label='period={:.10g} ns '.format(pres[1]))
    print(pres)
    plt.legend()

    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_time_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([expt_pts,results_amp, results_angle])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)

#%% FWM spec (active reset) e state
if 1: #FWM spec e state with AR
    from single_qubit import Active_Reset_FWM_Spec_e
    import mclient
    WindFreak = mclient.instruments['WindFreak']
    span = 50
    
    # center =6258.544
    center = 1975
    npts = 100
    
    AR = True
    
    b_sub = True #plays pulse at chi and then subtracts pulse played at -chi, thus only giving signal when storage photon is added

    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":5,
              "AR":AR
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**cavity_cfg,**fwm_cfg,**expt_cfg} #combine configs
    cfg["reset_threshold"] = int(cfg["threshold"]*cfg["ro_adc_length"])
    cfg['ar_delay'] =2
    
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//50)
    # cfg['qubit_gain'] = 9000

    cfg['relax_delay'] = 50 #us
    cfg["chi_qs"] = 1.977
    # cfg['ro_gain'] = 2000
    fwm_gains = [30000]
    sig_lst = [3]
    # wf_freqs = [8000,9000,10000,11000,12000,13000,14000]
    wf_freqs = [9000]
    # c_freqs = [1500,2500,3500]
    # for f_pow in fwm_gains:
    for wf_freq in wf_freqs:
    # for c_freq in c_freqs:
        for sig_v in sig_lst:
            # center = c_freq
            # WindFreak.do_set_frequency(wf_freq*1e6)
            cfg['pi_gain_fwm'] = int(30000)
            # cfg['f_fwm'] = 4850.8
            cfg['sigma_fwm'] = soccfg.us2cycles(3, gen_ch=hw_cfg['fwm_ch'])
            # cfg["pulse_type"] = 'square'
            print(cfg)
            # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
            # cfg['f_01'] = 
            if b_sub:
                
                qspec_ge=Active_Reset_FWM_Spec_e.PulseProbeSpectroscopyProgram(soccfg, cfg)
                expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
                
                cfg["chi_qs"] = -1.977
                
                qspec_ge=Active_Reset_FWM_Spec_e.PulseProbeSpectroscopyProgram(soccfg, cfg)
                expt_pts_b, avgi_b, avgq_b = qspec_ge.acquire(soc,load_pulses=True,progress=True)
                
                cfg["chi_qs"] = 1.977
                
                avgi = np.asarray(avgi) - np.asarray(avgi_b)
                avgq = np.asarray(avgq) - np.asarray(avgq_b)
            
            else:
                qspec_ge=Active_Reset_FWM_Spec_e.PulseProbeSpectroscopyProgram(soccfg, cfg)
                expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
            
        
            # print(config)
            fig, axes = plt.subplots(2,1,)#figsize=(13,13))
            plt.suptitle('fwm spectroscopy')
            #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
            #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
            ro_index = 0
            
            amp = np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index])
            if AR:
                ro_index = 1
                amp = avgi[0][ro_index]
            phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg=True)
            label = ["amp" if AR is False else "I"]
            axes[0].plot(expt_pts, amp,'o-', label=label)
            axes[1].plot(expt_pts, phase,'o-', label='phase')
            # plt.axvline(qubit_cfg["f_ge"]);
            
            fmax = expt_pts[np.argmax( np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index]))]
            # plt.axvline(fmax);
            # print(fmax)
            
            
            def func(x, *p):
                x0, sigma, bg, amp = p
                return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
            
            
            if amp.mean() < 0.5*(amp.max() + amp.min()):
                x0 = [expt_pts[amp.argmax()], 0.1, amp.mean(), amp.max()-amp.min()]
            else:
                x0 = [expt_pts[amp.argmin()], 0.1, amp.mean(), -amp.max()+amp.min()]   
            pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
            axes[0].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
            print(pres)
            axes[0].legend()
            
            if phase.mean() < 0.5*(phase.max() + phase.min()):
                x0 = [expt_pts[phase.argmax()], 0.1, phase.mean(), phase.max()-phase.min()]     
            else:
                x0 = [expt_pts[phase.argmin()], 0.1, phase.mean(), -phase.max()+phase.min()]      
            
            pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
            axes[1].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
            #axes[1].set_xlim(3080,3105)
            print(pres)
            axes[1].legend()
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_fwm_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            QA = np.concatenate([expt_pts,amp, phase])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_fwm_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)
        
        
#%% FWM Time Rabi (active reset) e state
from single_qubit import Active_Reset_FWM_Time_Rabi_e
if 1: #time rabi
   
    start = soccfg.us2cycles(4*0.0023, gen_ch=hw_cfg['qubit_ch'])
    end = soccfg.us2cycles(2, gen_ch=hw_cfg['qubit_ch'])
    ntps =51
    AR = True
    expt_cfg={
            "start":start, "step":max([1,(end-start)//(ntps-1)]),
            "expts":ntps, "reps": 1000, "rounds":5,"AR":AR
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**cavity_cfg,**fwm_cfg,**expt_cfg} #combine configs
    config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
    config['ar_delay'] =2
    expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]

    # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
    config['pi_gain_fwm'] =30000
    # config['f_fwm'] = 4845
    config['relax_delay'] = 100
    
    
    fwm_freqs = np.asarray([1866])
    
    for fwm_freq in fwm_freqs:
        
        config['f_fwm'] =fwm_freq
        print(config)
        
        results_amp=[]
        results_angle=[]
        results_proj=[]
        results_I = []
        for length in tqdm(expt_pts):
            config["sigma_fwm"]=length
        
            rabi=Active_Reset_FWM_Time_Rabi_e.TimeRabiSpectroscopyProgram(soccfg, config)
            avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
            ro_index = 0
            if AR:
                ro_index = 1
                
            amp = np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index])
            Ivalue = avgi[0][ro_index]
            angle = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg=True)
            vproj = (e_average - g_average)/np.abs(e_average - g_average)
            proj_v = avgi[0][ro_index]+1j*avgq[0][ro_index] - g_average
            proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
            results_amp.append(amp)
            results_angle.append(angle)
            results_proj.append(proj)
            results_I.append(Ivalue)
            
        results = results_I
        plt.figure()
        plt.title("FWM rabi at freq = %f"%(fwm_freq))
        plt.subplot(111, title="Length Rabi Oscillations", xlabel="Pulse length (ns)",)# ylabel="Phase (deg)")
        plt.plot(soccfg.cycles2us(np.array(expt_pts)*4, gen_ch=2)*1000,results,'o-')
        #plt.ylim([150,180])
        ys = np.array(results)
        xs =soccfg.cycles2us(np.array(expt_pts)*4, gen_ch=2)*1000
        fit_rabi = False
            
        if fit_rabi:
            def fit_rabi(x, *p):
                ofs, period, amplitude = p
                est = ofs + amplitude * np.cos(2*np.pi*x /period)
                return est
        
    
            params = [ ys.mean(),xs[-1]/2, (ys.max()-ys.min())/2]
            pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
            plt.plot(xs, fit_rabi(xs, *pres), label='period={:.10g} ns '.format(pres[1]))
            print(pres)
            plt.legend()
        else:
            def fit_T1(x, *p):
                ofs, tau, amplitude = p
                est = ofs + amplitude *np.exp(-x/tau)
                return est
    
                
            params = [ys.mean(),xs[-1]/4, (ys.max()-ys.min())]
            pres, pcov = sciopt.curve_fit(fit_T1, xs, ys, params)
            # plt.plot(xs, fit_T1(xs, *pres), label='pi_amp={:.10g} MHz'.format(pres[1]/2))
            print(pres)
            plt.legend()   
            
            fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
            # plt.subplot(211)
            # plt.plot(xs, -exp_decay(result.params, xs, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result.params['tau'].value, result.params['tau'].stderr))
            ax0.legend(loc=0)
            ax0.plot(xs/1e3, ys, "-o",markersize=6)
            ax0.plot(xs/1e3, fit_T1(xs, *pres), label='tau={:.10g} us'.format(pres[1]/1e3))
            ax0.set_xlabel('delay (us) ')
            ax0.set_ylabel('Amps')
            # ax0.set_title('T1')
            ax0.legend()
            ax1.plot(xs, ys -fit_T1(xs, *pres) , marker='s')
    
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_time_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([expt_pts,results_amp, results_angle])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)


#%% Qubit spectro with FWM (active reset) e state
if 1: #Qubit spectro number splitting active reset
    from single_qubit import Active_Reset_Qubit_Spec_FWM
    from single_qubit import Qubit_spec_FWM
    
    
    span = 6
    
    # center =6258.544
    center = 261
    npts =100
    
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":10,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    
    AR = True
    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**cavity_cfg,**fwm_cfg,**expt_cfg} #combine configs
    cfg["reset_threshold"] = int(config["threshold"]*config["ro_length"])
    cfg['ar_delay'] =2
    
    cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//30)
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain_selective'])
    # cfg['qubit_gain'] = 9000
    cfg['sigma_selective'] = cfg['sigma']*30
    # cfg['sigma_cav'] = 500
    cfg['relax_delay'] = 50 #us
    # cfg['ro_gain'] = 2000
    cfg["chi_qs"] = 1.977
    # cav_gains = np.linspace(30000,15000,1)
    # fwm_sigs = np.asarray([.8])/4
    fwm_freqs = np.asarray([1900])
    fwm_sigs = np.asarray([12])/4
    # fwm_freqs = [2000]
    # for f_pow in cav_gains:
    # for fwm_len in fwm_sigs:
    for i, fwm_freq in enumerate(fwm_freqs):
        cfg['pi_gain_fwm'] = int(30000)
        cfg['f_fwm'] = fwm_freq
        cfg['sigma_fwm'] = soccfg.us2cycles(fwm_sigs[i], gen_ch=hw_cfg['fwm_ch'])
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
        # cfg['f_01'] = 
        if AR:

            qspec_ge=Active_Reset_Qubit_Spec_FWM.PulseProbeSpectroscopyProgram(soccfg, cfg)
            expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
        else:
            qspec_ge=Qubit_spec_FWM.PulseProbeSpectroscopyProgram(soccfg, cfg)
            expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
    
        # print(config)
        fig, axes = plt.subplots(2,1,)#figsize=(13,13))
        plt.suptitle('qubit spectroscopy')
        #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
        #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
        ro_index = 0
        if AR:          
            amp = np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index])
            amp = avgi[0][ro_index]
            phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg=True)
        
        else:
            amp = np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index])
            phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg=True)
        
        axes[0].plot(expt_pts, amp,'o-', label='I')
        axes[1].plot(expt_pts, phase,'o-', label='phase')
        # plt.axvline(qubit_cfg["f_ge"]);
        
        fmax = expt_pts[np.argmax( np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index]))]
        # plt.axvline(fmax);
        # print(fmax)
        double_peak_fitting = True
        xs = expt_pts
        if double_peak_fitting:
            def double_gaussian(params, x, data):
                dx1 = x-params['center1']
                dx2 = x-params['center2']
                est = (params['background'] + params['amp1'] * np.exp(-np.power(dx1, 2.) / (2 * np.power(params['sigma'], 2.)))
                                            + params['amp2'] * np.exp(-np.power(dx2, 2.) / (2 * np.power(params['sigma'], 2.))))
                return data - est
            
            for iy, ys in enumerate([amp, phase]):


                params = lmfit.Parameters()
                params.add('background', value=min(ys))
                params.add('amp1', value=(np.max(ys)-np.min(ys))/1.1)
                params.add('amp2', value=(np.max(ys)-np.min(ys))/2)
                params.add('sigma', value=(xs[-1]-xs[0])/20, max=(xs[-1]-xs[0])/2)
                params.add('center1', value=xs[np.argmax(ys)], min=xs[0], max=xs[-1])
                params.add('center2', value=xs[np.argmax(ys)] + config['chi_qs'], min=xs[0], max=xs[-1])
                    
                result = lmfit.minimize(double_gaussian, params, args=(xs, ys))
                lmfit.report_fit(result.params)
            
                fig.axes[iy].plot(xs, -double_gaussian(result.params, xs, 0),label=
                                  'fit, f={:.10g} MHz  amp={:.10g} MHz,\n f={:.10g} MHz  amp={:.10g} MHz'.format(
                                  result.params['center1'].value,result.params['amp1'].value,
                                  result.params['center2'].value,result.params['amp2'].value,))
                fig.canvas.draw()
                axes[iy].legend()
                


        else:
            def func(x, *p):
                x0, sigma, bg, amp = p
                return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
            
            
            if amp.mean() < 0.5*(amp.max() + amp.min()):
                x0 = [expt_pts[amp.argmax()], 0.1, amp.mean(), amp.max()-amp.min()]
            else:
                x0 = [expt_pts[amp.argmin()], 0.1, amp.mean(), -amp.max()+amp.min()]   
            pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
            axes[0].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
            print(pres)
            axes[0].legend()
            
            if phase.mean() < 0.5*(phase.max() + phase.min()):
                x0 = [expt_pts[phase.argmax()], 0.1, phase.mean(), phase.max()-phase.min()]     
            else:
                x0 = [expt_pts[phase.argmin()], 0.1, phase.mean(), -phase.max()+phase.min()]      
            
            pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
            axes[1].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
            #axes[1].set_xlim(3080,3105)
            print(pres)
            axes[1].legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        
#%% Qubit spectro with FWM (active reset) f state
if 1: #Qubit spectro number splitting active reset
    from single_qubit import Active_Reset_Qubit_Spec_FWM_f
    from single_qubit import Qubit_spec_FWM_f
    
    
    span = 6
    
    # center =6258.544
    center = 261
    npts =100
    
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":10,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    AR = True
    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**cavity_cfg,**fwm_cfg,**expt_cfg} #combine configs
    cfg["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
    cfg['ar_delay'] =2
    
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//30)
    cfg['qubit_gain'] = int(qubit_cfg['pi_gain_selective'])
    # cfg['qubit_gain'] = 9000
    # cfg['sigma_selective'] = cfg['sigma']*30
    # cfg['sigma_cav'] = 500
    cfg['relax_delay'] = 100 #us
    # cfg['f_res'] = 49
    
    # cav_gains = np.linspace(30000,15000,1)
    fwm_sigs = np.array([0.01,.234,0.468])/4
    
    # for f_pow in cav_gains:
    for fwm_len in fwm_sigs:
        cfg['pi_gain_fwm'] = int(1500)
        cfg['f_fwm'] = 1749
        cfg['sigma_fwm'] = soccfg.us2cycles(fwm_len, gen_ch=hw_cfg['fwm_ch'])
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
        # cfg['f_01'] = 
        if AR:
            qspec_ge=Active_Reset_Qubit_Spec_FWM_f.PulseProbeSpectroscopyProgram(soccfg, cfg)
            expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
        else:
            qspec_ge=Qubit_spec_FWM_f.PulseProbeSpectroscopyProgram(soccfg, cfg)
            expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
    
        # print(config)
        fig, axes = plt.subplots(2,1,)#figsize=(13,13))
        plt.suptitle('qubit spectroscopy')
        #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
        #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
        ro_index = 0
        if AR:          
            amp = np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index])
            amp = avgi[0][ro_index]
            phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg=True)
        
        else:
            amp = np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index])
            phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg=True)
        
        axes[0].plot(expt_pts, amp,'o-', label='I')
        axes[1].plot(expt_pts, phase,'o-', label='phase')
        # plt.axvline(qubit_cfg["f_ge"]);
        
        fmax = expt_pts[np.argmax( np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index]))]
        # plt.axvline(fmax);
        # print(fmax)
        double_peak_fitting = True
        xs = expt_pts
        if double_peak_fitting:
            def double_gaussian(params, x, data):
                dx1 = x-params['center1']
                dx2 = x-params['center2']
                est = (params['background'] + params['amp1'] * np.exp(-np.power(dx1, 2.) / (2 * np.power(params['sigma'], 2.)))
                                            + params['amp2'] * np.exp(-np.power(dx2, 2.) / (2 * np.power(params['sigma'], 2.))))
                return data - est
            
            for iy, ys in enumerate([amp, phase]):


                params = lmfit.Parameters()
                params.add('background', value=min(ys))
                params.add('amp1', value=(np.max(ys)-np.min(ys))/1.1)
                params.add('amp2', value=(np.max(ys)-np.min(ys))/2)
                params.add('sigma', value=(xs[-1]-xs[0])/20, max=(xs[-1]-xs[0])/2)
                params.add('center1', value=xs[np.argmax(ys)], min=xs[0], max=xs[-1])
                params.add('center2', value=xs[np.argmax(ys)] + config['chi_qs'], min=xs[0], max=xs[-1])
                    
                result = lmfit.minimize(double_gaussian, params, args=(xs, ys))
                lmfit.report_fit(result.params)
            
                fig.axes[iy].plot(xs, -double_gaussian(result.params, xs, 0),label=
                                  'fit, f={:.10g} MHz  amp={:.10g} MHz,\n f={:.10g} MHz  amp={:.10g} MHz'.format(
                                  result.params['center1'].value,result.params['amp1'].value,
                                  result.params['center2'].value,result.params['amp2'].value,))
                fig.canvas.draw()
                axes[iy].legend()
                


        else:
            def func(x, *p):
                x0, sigma, bg, amp = p
                return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
            
            
            if amp.mean() < 0.5*(amp.max() + amp.min()):
                x0 = [expt_pts[amp.argmax()], 0.1, amp.mean(), amp.max()-amp.min()]
            else:
                x0 = [expt_pts[amp.argmin()], 0.1, amp.mean(), -amp.max()+amp.min()]   
            pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
            axes[0].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
            print(pres)
            axes[0].legend()
            
            if phase.mean() < 0.5*(phase.max() + phase.min()):
                x0 = [expt_pts[phase.argmax()], 0.1, phase.mean(), phase.max()-phase.min()]     
            else:
                x0 = [expt_pts[phase.argmin()], 0.1, phase.mean(), -phase.max()+phase.min()]      
            
            pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
            axes[1].plot(expt_pts, func(expt_pts, *pres),  label='fit, f={:.10g} MHz  sigma={:.10g} MHz'.format(pres[0],pres[1]))
            #axes[1].set_xlim(3080,3105)
            print(pres)
            axes[1].legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)

#%% Qubit spectro loop
if 1: #Qubit spectro
    from single_qubit import Qubit_spec
    qub_amps = [30e3]
    qub_sigs = np.asarray([.05,.2,.5])
    ro_lens = [300,1000,2000]
    
    for i in range(len(qub_amps)):
        for j in range(len(qub_sigs)):
            for k in range(len(ro_lens)):
                span = 3000
                # center =6258.544
                center = 3500
                npts = 3000
               
                # qubit_cfg['sigma_selective'] =50
                expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":1,
                          # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
                         }
                
                
                
                cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
                
                # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//50)
                # cfg['qubit_gain'] = int(qubit_cfg['pi_gain'])
                cfg['qubit_gain'] = int(qub_amps[i])
                
                # cfg['sigma_selective'] = cfg['sigma']*5
                cfg['sigma_selective'] = soccfg.us2cycles(qub_sigs[j], gen_ch=hw_cfg['qubit_ch'])
                cfg['ro_length'] = int(ro_lens[k])
                cfg['relax_delay'] = 2 #us
                # cfg['ro_gain'] = 2000
                print(cfg)
                # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
            
                qspec_ge=Qubit_spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
                expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)#, debug=False)
                
            
                # print(config)
                fig, axes = plt.subplots(2,1,)#figsize=(13,13))
                plt.suptitle('qubit spectroscopy')
                #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
                #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
                
                amp = np.abs(avgi[0][0]+1j*avgq[0][0])
                phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
                
                axes[0].plot(expt_pts, amp,'o-', label='amp')
                axes[1].plot(expt_pts, phase,'o-', label='phase')
                # plt.axvline(qubit_cfg["f_ge"]);
                
                fmax = expt_pts[np.argmax( np.abs(avgi[0][0]+1j*avgq[0][0]))]
                # plt.axvline(fmax);
                # print(fmax)
                
                
                def func(x, *p):
                    x0, sigma, bg, amp = p
                    return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
                
                
                if amp.mean() < 0.5*(amp.max() + amp.min()):
                    x0 = [expt_pts[amp.argmax()], 0.1*10, amp.mean(), amp.max()-amp.min()]
                else:
                    x0 = [expt_pts[amp.argmin()], 0.1*10, amp.mean(), -amp.max()+amp.min()]   
                pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
                axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
                print(pres)
                axes[0].legend()
                
                if phase.mean() < 0.5*(phase.max() + phase.min()):
                    x0 = [expt_pts[phase.argmax()], 0.1*10, phase.mean(), phase.max()-phase.min()]     
                else:
                    x0 = [expt_pts[phase.argmin()], 0.1*10, phase.mean(), -phase.max()+phase.min()]      
                
                pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
                axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
                #axes[1].set_xlim(3080,3105)
                print(pres)
                axes[1].legend()
                
                date = time.localtime()
                fn = os.path.join(r'C:\_Data', 'images/%s_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                fdir = os.path.split(fn)[0]
                if not os.path.isdir(fdir):
                    os.makedirs(fdir)
                kwargs = dict()
                plt.savefig(fn, **kwargs)
                
                QA = np.concatenate([expt_pts,amp, phase])
                fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
                fdir = os.path.split(fn1)[0]
                if not os.path.isdir(fdir):
                    os.makedirs(fdir)
                kwargs = dict()
                np.savetxt(fn1, QA)
    
#%% RO photon estimation_Qubitspec
from single_qubit import Qubit_spec_with_ro_drive
from single_qubit import PulseSequences

# from single_qubit import SSR
def func(x, *p):
    x0, sigma, bg, amp = p
    return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))


qubit_freqs = []
cav_sweep_list = np.linspace(0,3000,5)
# readout_cfg['ro_gain'] = 8000
# ro_sweep_list = np.linspace(47.246,48.081,10)
# slopes = []
# for ro_sweep in ro_sweep_list:
    # readout_cfg['f_res'] = ro_sweep
    # qubit_freqs = []
for cav_sweep in cav_sweep_list:
       
    span = 15
    center =5240
    # center = 297.5
    npts = 100
    plot_seq = False
       
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,"rounds":5,
              "cavity_length": soccfg.us2cycles(2.5, gen_ch=hw_cfg["ro_ch"]),
              "sweep_ro":int(cav_sweep)
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//3)
    # cfg['qubit_gain'] = 9000
    cfg['sigma_selective'] = cfg['sigma']*3
    cfg['relax_delay'] = 30 #us
    # cfg['ro_gain'] = 2000
    print(cfg)
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    
    qspec_ge_photon=Qubit_spec_with_ro_drive.ROphoton(soccfg, cfg)
    if plot_seq:           
        pulse_obj = PulseSequences.PulseSequences(qspec_ge_photon)
        pulse_obj.plotPulsesGain("Qspec with cavity drive pulse sequences")
    
    expt_pts, avgi, avgq = qspec_ge_photon.acquire(soc,load_pulses=True,progress=True,)
    
    
    # print(config)
    fig, axes = plt.subplots(2,1,)#figsize=(13,13))
    plt.suptitle('qubit spectroscopy')
    #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
    #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
    
    amp = np.abs(avgi[0][0]+1j*avgq[0][0])
    phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
    # phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
    # amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    
    
    axes[0].plot(expt_pts, amp,'o-', label='amp')
    axes[1].plot(expt_pts, phase,'o-', label='phase')
    # plt.axvline(qubit_cfg["f_ge"]);
    
    fmax = expt_pts[np.argmax(np.abs(avgi[0][0]+1j*avgq[0][0]))]
    # plt.axvline(fmax);
    # print(fmax)

    
    if amp.mean() < 0.5*(amp.max() + amp.min()):
        x0 = [expt_pts[amp.argmax()], 0.1*10, amp.mean(), amp.max()-amp.min()]
    else:
        x0 = [expt_pts[amp.argmin()], 0.1*10, amp.mean(), -amp.max()+amp.min()]   
    pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
    axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.3f} MHz,cav_amp = {:.1f}'.format(pres[0],cav_sweep))
    # print(pres)
    axes[0].legend()
    qubit_freqs.append(pres[0])
    
    if phase.mean() < 0.5*(phase.max() + phase.min()):
        x0 = [expt_pts[phase.argmax()], 0.1*10, phase.mean(), phase.max()-phase.min()]     
    else:
        x0 = [expt_pts[phase.argmin()], 0.1*10, phase.mean(), -phase.max()+phase.min()]      
    
    pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
    axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.3f} MHz'.format(pres[0]))
    #axes[1].set_xlim(3080,3105)
    # print(pres)
    axes[1].legend()
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)

    QA = np.concatenate([expt_pts,amp, phase])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    plt.close('all')
time.sleep(1)
plt.figure()
plt.xlabel('Power of Cavity pulse')
# plt.ylabel('Qubit frequency shift (MHz)')

plt.ylabel('shifted frequency (MHz)')
chi = 1
m,n = np.polyfit(cav_sweep_list[:]**2, abs(qubit_freqs[:]-qubit_freqs[0])/chi, deg = 1)
    
plt.plot(cav_sweep_list[:]**2,m * cav_sweep_list[:]**2 + n, '--', label = 'slope = %.3f * 1e-7'%(m*1e7))
plt.plot(cav_sweep_list[:]**2,abs(qubit_freqs[:]-qubit_freqs[0])/chi)
plt.legend()

# plt.plot(cav_sweep_list[1:]**2,qubit_freqs[1:]-qubit_freqs[0])
plt.show()


date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_frequency_shift.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

QA = np.concatenate([expt_pts,amp, phase])
fn1 = os.path.join(r'C:\_Data', 'datas/%s_frequency_shift.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn1, QA)



#%% RO photon estimation_Qubitspec_change_ro_freq
from single_qubit import Qubit_spec_with_ro_drive
from single_qubit import SSR
def func(x, *p):
    x0, sigma, bg, amp = p
    return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))

cav_sweep_list = np.linspace(0,2000,2)
# ro_sweep_list = np.linspace(47.246,48.081,10)
# ro_sweep_list = np.linspace(46.244,47.144,20)
ro_sweep_list = np.linspace(47.5106,49.3,51)
slopes = []
for ro_sweep in ro_sweep_list:
    readout_cfg['f_res'] = ro_sweep
    qubit_freqs = []
    set_thres = True

    expt_cfg={
    "reps":3000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
    
           }
    

    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['relax_delay'] = 800
    if set_thres:
        config["ro_phase"] = 0
    print(config)
    ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True)
    di0, dq0, di1, dq1 = ssp.acquire(soc, load_pulses=True,progress=True, debug=False)

    

    
    fid, threshold, angle, g_rotate, e_rotate = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0)),
                                        title = None)
                                        # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
    


    if set_thres is False:
        g_average = np.average(di0[0]) + 1j * np.average(dq0[0])
        e_average = np.average(di0[1]) + 1j * np.average(dq0[1])
        print(f'g_average = {np.average(di0[0]) + 1j * np.average(dq0[0])}')
        print(f'e_average = {np.average(di0[1]) + 1j * np.average(dq0[1])}')
        
        
    else:
        g_average = g_rotate
        e_average = e_rotate    
        print(f'g_average = {g_rotate}')
        print(f'e_average = {e_rotate}')
        print(f'"ro_phase" : {soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)}')
    print('g amp :',np.abs(g_rotate))
    print('fidelity :', fid)
    print('angle :', angle)
    print('threshold:',threshold)


    if set_thres:
        readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
        readout_cfg["threshold"]=threshold
    for cav_sweep in cav_sweep_list:
           
        span = 10
        # center =6258.544
        center = 4825
        npts = 200
           
        # qubit_cfg['sigma_selective'] =50
        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,"rounds":1,
                  "cavity_length": soccfg.us2cycles(6, gen_ch=hw_cfg["ro_ch"]),
                  "sweep_ro":int(cav_sweep)
                  # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//20)
        # cfg['qubit_gain'] = 9000
        cfg['sigma_selective'] = cfg['sigma']*20
        cfg['relax_delay'] = 20 #us
        # cfg['ro_gain'] = 2000
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
        
        qspec_ge_photon=Qubit_spec_with_ro_drive.ROphoton(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_ge_photon.acquire(soc,load_pulses=True,progress=True, debug=False)
        
        
        # print(config)
        fig, axes = plt.subplots(2,1,)#figsize=(13,13))
        plt.suptitle('qubit spectroscopy')
        #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
        #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
        
        amp = np.abs(avgi[0][0]+1j*avgq[0][0])
        phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
        # phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
        # amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
        amp = proj
        axes[0].plot(expt_pts, amp,'o-', label='amp')
        axes[1].plot(expt_pts, phase,'o-', label='phase')
        # plt.axvline(qubit_cfg["f_ge"]);
        
        fmax = expt_pts[np.argmax(np.abs(avgi[0][0]+1j*avgq[0][0]))]
        # plt.axvline(fmax);
        # print(fmax)
    
        
        if amp.mean() < 0.5*(amp.max() + amp.min()):
            x0 = [expt_pts[amp.argmax()], 0.1*10, amp.mean(), amp.max()-amp.min()]
        else:
            x0 = [expt_pts[amp.argmin()], 0.1*10, amp.mean(), -amp.max()+amp.min()]   
        pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
        axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.3f} MHz,cav_amp = {:.1f}'.format(pres[0],cav_sweep))
        # print(pres)
        axes[0].legend()
        qubit_freqs.append(pres[0])
        
        if phase.mean() < 0.5*(phase.max() + phase.min()):
            x0 = [expt_pts[phase.argmax()], 0.1*10, phase.mean(), phase.max()-phase.min()]     
        else:
            x0 = [expt_pts[phase.argmin()], 0.1*10, phase.mean(), -phase.max()+phase.min()]      
        
        pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
        axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.3f} MHz'.format(pres[0]))
        #axes[1].set_xlim(3080,3105)
        # print(pres)
        axes[1].legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
    
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        plt.close('all')
    time.sleep(1)
    plt.figure()
    plt.xlabel('Power of Cavity pulse')
    # plt.ylabel('Qubit frequency shift (MHz)')
    
    plt.ylabel('nbar')
    # chi = 0.9
    chi = 0.8788
    m,n = np.polyfit(cav_sweep_list[:]**2, abs(qubit_freqs[:]-qubit_freqs[0])/chi, deg = 1)
        
    plt.plot(cav_sweep_list[:]**2,m * cav_sweep_list[:]**2 + n, '--', label = 'slope = %.3f * 1e-7'%(m*1e7))
    plt.plot(cav_sweep_list[:]**2,abs(qubit_freqs[:]-qubit_freqs[0])/chi)
    plt.legend()
    
    # plt.plot(cav_sweep_list[1:]**2,qubit_freqs[1:]-qubit_freqs[0])
    plt.show()
    
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_frequency_shift_ro_freq_%s.png'%(time.strftime('%Y%m%d/%H%M%S', date),ro_sweep))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([expt_pts,amp, phase])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_frequency_shift_ro_freq_%s.txt'%(time.strftime('%Y%m%d/%H%M%S', date),ro_sweep))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    slopes.append(m)
time.sleep(1)  
# date = time.localtime()
# fn = os.path.join(r'C:\_Data', 'images/%s_slopes_vs_ro_freq.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
# fdir = os.path.split(fn)[0]
# if not os.path.isdir(fdir):
#     os.makedirs(fdir)
# kwargs = dict()
# plt.savefig(fn, **kwargs)
plt.figure()
plt.xlabel('Readout frequency(MHz)')
plt.ylabel('slopes')
plt.plot(ro_sweep_list,slopes)
plt.legend()
plt.show()
date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_slopes_vs_ro_freq.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

#%% T1 with cavity pulse
# from single_qubit import Qubit_spec_with_ro_drive
# from single_qubit import T2Ramsey_with_RO_drive
from single_qubit import T1_with_RO_drive



def fit_T1(x, *p):
    ofs, tau, amplitude = p
    est = ofs + amplitude *np.exp(-x/tau)
    return est
 
qubit_T1= []
T1amps = []

cav_sweep_list = np.linspace(0,5000,11)
# times = np.linspace(0,600,121)
part1 = np.arange(0,5,0.05)
part2 = np.arange(5,100,5)
part3 = np.arange(100,400,10)
times = np.concatenate((part1,part2,part3))

expt_cfg={"reps": 1000,
    "relax_delay":800,
    "cav_length": soccfg.us2cycles(3, gen_ch=hw_cfg["ro_ch"]),
    "sweep_ro":0
    }
cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        

for cav_sweep in cav_sweep_list:
    set_thres = True

    expt_cfg={
    "reps":3000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
    
           }
    

    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['relax_delay'] = 800
    if set_thres:
        config["ro_phase"] = 0
    print(config)
    ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True)
    di0, dq0, di1, dq1 = ssp.acquire(soc, load_pulses=True,progress=True, debug=False)

    

    
    fid, threshold, angle, g_rotate, e_rotate = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0)),
                                        title = None)
                                        # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
    


    if set_thres is False:
        g_average = np.average(di0[0]) + 1j * np.average(dq0[0])
        e_average = np.average(di0[1]) + 1j * np.average(dq0[1])
        print(f'g_average = {np.average(di0[0]) + 1j * np.average(dq0[0])}')
        print(f'e_average = {np.average(di0[1]) + 1j * np.average(dq0[1])}')
        
        
    else:
        g_average = g_rotate
        e_average = e_rotate    
        print(f'g_average = {g_rotate}')
        print(f'e_average = {e_rotate}')
        print(f'"ro_phase" : {soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)}')
    print('g amp :',np.abs(g_rotate))
    print('fidelity :', fid)
    print('angle :', angle)
    print('threshold:',threshold)


    if set_thres:
        readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
        readout_cfg["threshold"]=threshold
    
    T1amps = []
    cfg['sweep_ro'] = int(cav_sweep)
    for delay_time in times:
        # expt_cfg={ "start":time, "reps": 1, 'expts':121,
        #     "relax_delay":600,"rounds": 500,
        #     "cav_length": soccfg.us2cycles(time+3, gen_ch=hw_cfg["ro_ch"]),
        #     "sweep_ro":cav_sweep
        #     }
        # cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        cfg['start'] = delay_time
        cfg["cav_length"] = soccfg.us2cycles(delay_time+1.3, gen_ch=hw_cfg["ro_ch"])
        
        # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
        # print(config)
        t1p=T1_with_RO_drive.T1Program(soccfg, cfg)
        
        avgi, avgq = t1p.acquire(soc, load_pulses=True, debug=False)
        
        # phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
        # amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
        T1amps.append(proj) 
        
        # t1p=T1.T1Program(soccfg, config)
        
        # x_pts, avgi, avgq = t1p.acquire(soc, load_pulses=True, progress=True, debug=False)
        
        # phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
        # amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
        # vproj = (e_average - g_average)/np.abs(e_average - g_average)
        # proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        # proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
                # config["frequency"]=f
            
                # rspec=cavity_spec.SingleToneSpectroscopyProgram(soccfg, config,prePulse_ge=qubit_pulse)
                # avgi,avgq=rspec.acquire(soc, load_pulses=True)
                # amp=np.abs(avgi[0][0]+1j*avgq[0][0])
                # amps.append(amp)
                # avgi_list.append(avgi[0][0])
                # avgq_list.append(avgq[0][0])
                
                # phase = np.angle(avgi[0][0]+1j*avgq[0][0])
                # phases.append(phase)
        
        
    
    xs=np.array(times)
    ys=np.array(T1amps)
    
        
    params = [ys.mean(),xs[-1]/4, (ys.max()-ys.min())]
    pres, pcov = sciopt.curve_fit(fit_T1, xs, ys, params)
    # plt.plot(xs, fit_T1(xs, *pres), label='pi_amp={:.10g} MHz'.format(pres[1]/2))
    print(pres)
    plt.legend()   
    
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    # plt.subplot(211)
    # plt.plot(xs, -exp_decay(result.params, xs, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result.params['tau'].value, result.params['tau'].stderr))
    ax0.legend(loc=0)
    ax0.plot(xs, ys, "-o",markersize=6)
    ax0.plot(xs, fit_T1(xs, *pres), label='T1={:.5g} us, cav_gain = {:.5g}'.format(pres[1],cav_sweep))
    ax0.set_xlabel('delay (us) ')
    ax0.set_ylabel('Amps')
    ax0.set_title('T1')
    ax0.legend()


    # params = [ phase.mean(), xs2[-1]/2, -(phase.max()-phase.min())]
    # pres, pcov = sciopt.curve_fit(fit_T1, xs2, ys2, params)
    # print(pres)
    # plt.legend() 
    
    # plt.subplot(212)
    # plt.plot(xs2, -exp_decay(result2.params, xs2, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result2.params['tau'].value, result2.params['tau'].stderr))
    # plt.legend(loc=0)
    # plt.plot(xs2, ys2, "-o",markersize=6)
    # plt.plot(xs, fit_T1(xs2, *pres),label='T1={:.10g} us'.format(pres[1]))
    # plt.xlabel('delay (us) ')
    # plt.ylabel('Phase')
    # plt.show()
    # plt.legend()
    ax1.plot(xs, ys -fit_T1(xs, *pres) , marker='s')

    qubit_T1.append(pres[1])
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T1.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,ys])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T1.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    if len(cav_sweep_list) > 2:
        plt.close()
    

date = time.localtime()    
plt.figure()
plt.xlabel('Power of Cavity pulse')
# plt.ylabel('Qubit frequency shift (MHz)')
plt.ylabel('T1')
# chi = 0.9
# m,n = np.polyfit(cav_sweep_list[:]**2, abs(qubit_freqs[:]-qubit_freqs[0])/chi, deg = 1)
    
# plt.plot(cav_sweep_list[:]**2,m * cav_sweep_list[:]**2 + n, '--', label = 'slope = %.3f * 1e-7'%(m*1e7))
plt.plot(cav_sweep_list[:]**2,qubit_T1,marker = 'o')
plt.legend()
# plt.plot(cav_sweep_list[:]**2,qubit_freqs[:]-qubit_freqs[0])
# plt.show()
fn1 = os.path.join(r'C:\_Data', 'images/%s_T1_with_ro.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn1, **kwargs)

#%% RO photon estimation_T2
from single_qubit import Qubit_spec_with_ro_drive
# from single_qubit import T2Ramsey_with_RO_drive_V2
from single_qubit import T2Ramsey_with_RO_drive
# from single_qubit import SSR

def func(x, *p):
    x0, sigma, bg, amp = p
    return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))

def t2_fit(params, x, data):
    '''
    Exponentially decaying sine fit function: a + b * exp(-c * x) * sin(d * x + e)

    parameters:
       ofs
       amp
       tau
       freq
       phi0
    '''

    sine = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
    exp = np.exp(-(x / params['tau'].value))
    est = params['ofs'].value + params['amp'].value * exp * sine
    return data - est
#

def double_sin_fit(params, x, data):
#    Double exponentially decaying sine
#    fit function: of + a1 * exp(-tau1 * x) * sin(f1 * x + phi1) + a2 * exp(-tau2 * x) * cos(f2 * x + phi2)

    exp1 = np.exp(-(x / params['tau'].value))
    exp2 = np.exp(-(x / params['tau2'].value))
    sin1 = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
    sin2 = np.sin(2 * np.pi * x * params['freq2'].value + params['phi2'].value)
    est = params['ofs'].value + params['amp'].value * exp1 * sin1 + params['amp2'].value * exp2 * sin2
    return data - est

 
qubit_freqs = []
cav_sweep_list = np.linspace(0,1500,8)
qubit_spec = False
for cav_sweep in cav_sweep_list:
    if qubit_spec:
       
        span = 20
        # center =6258.544
        center = 4823
        npts = 100
           
        # qubit_cfg['sigma_selective'] =50
        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,"rounds":1,
                  "cavity_length": soccfg.us2cycles(6, gen_ch=hw_cfg["ro_ch"]),
                  "sweep_ro":int(cav_sweep)
                  # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//20)
        # cfg['qubit_gain'] = 9000
        cfg['sigma_selective'] = cfg['sigma']*20
        cfg['relax_delay'] = 20 #us
        # cfg['ro_gain'] = 2000
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
        
        qspec_ge_photon=Qubit_spec_with_ro_drive.ROphoton(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_ge_photon.acquire(soc,load_pulses=True,progress=True, debug=False)

        
        # print(config)
        plt.figure()
        fig, axes = plt.subplots(2,1,)#figsize=(13,13))
        plt.suptitle('qubit spectroscopy')
        #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
        #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
        
        amp = np.abs(avgi[0][0]+1j*avgq[0][0])
        phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
        
        axes[0].plot(expt_pts, amp,'o-', label='amp')
        axes[1].plot(expt_pts, phase,'o-', label='phase')
        # plt.axvline(qubit_cfg["f_ge"]);
        
        fmax = expt_pts[np.argmax(np.abs(avgi[0][0]+1j*avgq[0][0]))]
        # plt.axvline(fmax);
        # print(fmax)
    
        
        if amp.mean() < 0.5*(amp.max() + amp.min()):
            x0 = [expt_pts[amp.argmax()], 0.1*10, amp.mean(), amp.max()-amp.min()]
        else:
            x0 = [expt_pts[amp.argmin()], 0.1*10, amp.mean(), -amp.max()+amp.min()]   
        pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
        axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.3f} MHz,cav_amp = {:.1f}'.format(pres[0],cav_sweep))
        # print(pres)
        axes[0].legend()
        qubit_freqs.append(pres[0])
        
        if phase.mean() < 0.5*(phase.max() + phase.min()):
            x0 = [expt_pts[phase.argmax()], 0.1*10, phase.mean(), phase.max()-phase.min()]     
        else:
            x0 = [expt_pts[phase.argmin()], 0.1*10, phase.mean(), -phase.max()+phase.min()]      
        
        # pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
        # axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.3f} MHz'.format(pres[0]))
        # qubit_freqs.append(pres[0])
        #axes[1].set_xlim(3080,3105)
        # print(pres)
        # axes[1].legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
    
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        
        plt.show()
    else:
         qubit_freqs.append(qubit_cfg['f_ge'])

    expt_cfg={"start": 0.01, "step": 0.02,#+3600000/(cfg['sweep_ro']+200)**3,
              "phase_step": soccfg.deg2reg(8*360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":100,
              "reps": 1, 
              "rounds":500,
              # "cavity_length": soccfg.us2cycles(cfg["start"]+4, gen_ch=hw_cfg["ro_ch"]),
               "cav_length": soccfg.us2cycles((0.02)*100+3, gen_ch=hw_cfg["ro_ch"]),
              "sweep_ro":int(cav_sweep)
           }
    # detuning = (8)/((0.01+3600000/(cfg['sweep_ro']+200)**3)*100)
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['f_ge'] = qubit_freqs[-1]
    # qubit_cfg['f_ge'] = config['f_ge']
    
    print(config)
    
    t2p=T2Ramsey_with_RO_drive.RamseyProgram_with_RO_drive(soccfg, config)
    pulse_obj = PulseSequences.PulseSequences(t2p)
    pulse_obj.plotPulsesGain("T2 Ramsey with cavity drive pulse sequences")
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True, debug=False)
    phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
    amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    # xs=x_pts
    ys=proj
    expt_pts=[soccfg.us2cycles(expt_cfg["start"]) + ii*soccfg.us2cycles(expt_cfg["step"]) for ii in range(expt_cfg["expts"])]
    xs = [soccfg.cycles2us(ii) for ii in expt_pts]
    xs=np.array(xs)
    detuning = (8)/(xs[-1])
    
    double_freq = True
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    ax0.set_title('T2')
    fig.axes[0].plot(xs, ys, 'ks', ms=3, linestyle='-', markerfacecolor='red')
    
    amp0 = (np.max(ys) - np.min(ys)) / 2
    fftys = np.abs(np.fft.fft(ys - np.average(ys)))
    fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
    f0 = np.abs(fftfs[np.argmax(fftys)])
    print('Delta f estimate: %.03f kHz' % (f0 * 1e6))
    
    params = lmfit.Parameters()
    params.add('ofs', value=np.average(ys))
    params.add('amp', value=amp0, min=0.001)
    params.add('tau', value=xs[-1], min=0.01, max=2e5)
    params.add('freq', value=f0, min=0)
    #    if meas.echotype == ECHO_NONE:
    #
    #        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
    #
    #    elif meas.echotype == ECHO_HAHN:
    #        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
    if ys[0] < np.average(ys):
        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)
    else:
        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Yingying changed phi0 to checking value of first point
    result = lmfit.minimize(t2_fit, params, args=(xs, ys))
    #    lmfit.report_fit(params)
    #    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
    lmfit.report_fit(result.params)
    
    double_freq = np.average(abs(t2_fit(result.params, xs, ys))) > 0.1 
    
    if double_freq == False:
        fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value, result.params['freq'].value*1e3))
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()
        qubit_freqs[-1] = qubit_freqs[-1] - result.params['freq'].value + detuning
    
    if double_freq == True:
    
        residues = t2_fit(result.params, xs, ys)
        amp0 = (np.max(residues) - np.min(residues)) / 2
        fftys = np.abs(np.fft.fft(residues - np.average(residues)))
        fftfs = np.fft.fftfreq(len(residues), xs[1]-xs[0])
        f0 = np.abs(fftfs[np.argmax(fftys)])
        # print 'Delta f estimate: %.03f kHz' % (f0 * 1e6)
    
        params2 = lmfit.Parameters()
        params2.add('ofs', value=amp0)
        params2.add('amp', value=amp0, min=0)
        params2.add('tau', value=xs[-1], min=0.001, max=200000)
        params2.add('freq', value=f0, min=0)
        params2.add('phi0', value=np.pi/2.0, min=-1.2*np.pi, max=1.2*np.pi)
        result = lmfit.minimize(t2_fit, params2, args=(xs, residues))
        lmfit.report_fit(result.params)
    #        fig.axes[1].plot(xs/1e3, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value/1000, result.params['freq'].value*1e6))
        fig.axes[1].legend()
    
        params3 = lmfit.Parameters()
        params3.add('ofs', value=params['ofs'].value)
        params3.add('amp', value=params['amp'].value, min=0, max=params['amp'].value*2)
        params3.add('tau', value=params['tau'].value, min=0.001, max=200000)
        params3.add('freq', value=params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi0', value=params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
        params3.add('amp2', value=result.params['amp'].value, min=0, max=params['amp'].value*2)
        # params3.add('tau2', value=result.params['tau'].value, min=0.001, max=200000)
        params3.add('tau2', expr = 'tau')
        params3.add('freq2', value=result.params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi2', value=result.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
    
        result = lmfit.minimize(double_sin_fit, params3, args=(xs,ys))
        lmfit.report_fit(result.params)
        text = 'Fit, tau1=%.03f us, df1=%.03f kHz, amp1=%.03f \nFit, tau2=%.03f us, df2=%.03f kHz, amp2=%.03f \nartificial detuning = %.03f MHz, f_ge = %.03f MHz'%(
            result.params['tau'].value, result.params['freq'].value*1e3, result.params['amp'].value, 
            result.params['tau2'].value, result.params['freq2'].value*1e3, result.params['amp2'].value,
            detuning,qubit_freqs[-1])
        fig.axes[0].plot(xs, -double_sin_fit(result.params, xs, 0), label=text)
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, double_sin_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()
        ratio = result.params['amp'].value/result.params['amp2'].value
        if ratio > 3:
            qubit_freqs[-1] = qubit_freqs[-1] - result.params['freq'].value + detuning
        elif ratio < 0.33:
            qubit_freqs[-1] = qubit_freqs[-1] - result.params['freq2'].value + detuning
        else:
            qubit_freqs[-1] = qubit_freqs[-1] - (result.params['freq'].value * ratio/(1+ratio) + result.params['freq2'].value * 1/(1+ratio)) + detuning
       # return params3
        # print((result.params['freq'].value*1e3 + result.params['freq2'].value*1e3)/2)
        delta_f = abs(result.params['freq'].value*1e3 - result.params['freq2'].value*1e3)
        print(2/delta_f/4*1e3)
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T2.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    # plt.close('all')
    
date = time.localtime()    
plt.figure()
plt.xlabel('Power of Cavity pulse')
# plt.ylabel('Qubit frequency shift (MHz)')
plt.ylabel('nbar')
chi = 0.81765
m,n = np.polyfit(cav_sweep_list[:]**2, abs(qubit_freqs[:]-qubit_freqs[0])/chi, deg = 1)
    
plt.plot(cav_sweep_list[:]**2,m * cav_sweep_list[:]**2 + n, '--', label = 'slope = %.3f * 1e-7'%(m*1e7))
plt.plot(cav_sweep_list[:]**2,abs(qubit_freqs[:]-qubit_freqs[0])/chi)
plt.legend()
# plt.plot(cav_sweep_list[:]**2,qubit_freqs[:]-qubit_freqs[0])
# plt.show()
fn1 = os.path.join(r'C:\_Data', 'images/%s_T2_frequency_shift_power.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn1, **kwargs)

#%% RO photon estimation_T2_change_ro_freq
from single_qubit import Qubit_spec_with_ro_drive
from single_qubit import T2Ramsey_with_RO_drive
# from single_qubit import SSR

def func(x, *p):
    x0, sigma, bg, amp = p
    return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))

def t2_fit(params, x, data):
    '''
    Exponentially decaying sine fit function: a + b * exp(-c * x) * sin(d * x + e)

    parameters:
       ofs
       amp
       tau
       freq
       phi0
    '''

    sine = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
    exp = np.exp(-(x / params['tau'].value))
    est = params['ofs'].value + params['amp'].value * exp * sine
    return data - est
#

def double_sin_fit(params, x, data):
#    Double exponentially decaying sine
#    fit function: of + a1 * exp(-tau1 * x) * sin(f1 * x + phi1) + a2 * exp(-tau2 * x) * cos(f2 * x + phi2)

    exp1 = np.exp(-(x / params['tau'].value))
    exp2 = np.exp(-(x / params['tau2'].value))
    sin1 = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
    sin2 = np.sin(2 * np.pi * x * params['freq2'].value + params['phi2'].value)
    est = params['ofs'].value + params['amp'].value * exp1 * sin1 + params['amp2'].value * exp2 * sin2
    return data - est


# qubit_freqs = []
cav_sweep_list = np.linspace(0,1200,5)
# ro_sweep_list = np.linspace(47.246,48.081,10)
ro_sweep_list = np.linspace(48.5,51,40)
qubit_spec = False
slopes = []
for ro_sweep in ro_sweep_list:
    readout_cfg['f_res'] = ro_sweep
    qubit_freqs = []
    set_thres = True

    expt_cfg={
    "reps":3000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
    
           }
    

    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['relax_delay'] = 600
    if set_thres:
        config["ro_phase"] = 0
    print(config)
    ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True)
    di0, dq0, di1, dq1 = ssp.acquire(soc, load_pulses=True,progress=True, debug=False)

    

    
    fid, threshold, angle, g_rotate, e_rotate = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0)),
                                        title = None)
                                        # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
    


    if set_thres is False:
        g_average = np.average(di0[0]) + 1j * np.average(dq0[0])
        e_average = np.average(di0[1]) + 1j * np.average(dq0[1])
        print(f'g_average = {np.average(di0[0]) + 1j * np.average(dq0[0])}')
        print(f'e_average = {np.average(di0[1]) + 1j * np.average(dq0[1])}')
        
        
    else:
        g_average = g_rotate
        e_average = e_rotate    
        print(f'g_average = {g_rotate}')
        print(f'e_average = {e_rotate}')
        print(f'"ro_phase" : {soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)}')
    print('g amp :',np.abs(g_rotate))
    print('fidelity :', fid)
    print('angle :', angle)
    print('threshold:',threshold)


    if set_thres:
        readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
        readout_cfg["threshold"]=threshold
    for cav_sweep in cav_sweep_list:
        if qubit_spec:
           
            span = 20
            # center =6258.544
            center = 4823
            npts = 100
               
            # qubit_cfg['sigma_selective'] =50
            expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":1,
                      "cavity_length": soccfg.us2cycles(6, gen_ch=hw_cfg["ro_ch"]),
                      "sweep_ro":int(cav_sweep)
                      # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
                     }
            
            cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            
            cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//20)
            # cfg['qubit_gain'] = 9000
            cfg['sigma_selective'] = cfg['sigma']*20
            cfg['relax_delay'] = 20 #us
            # cfg['ro_gain'] = 2000
            print(cfg)
            # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
            
            qspec_ge_photon=Qubit_spec_with_ro_drive.ROphoton(soccfg, cfg)
            expt_pts, avgi, avgq = qspec_ge_photon.acquire(soc,load_pulses=True,progress=True, debug=False)
            
            
            # print(config)
            plt.figure()
            fig, axes = plt.subplots(2,1,)#figsize=(13,13))
            plt.suptitle('qubit spectroscopy')
            #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
            #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
            
            amp = np.abs(avgi[0][0]+1j*avgq[0][0])
            phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
            vproj = (e_average - g_average)/np.abs(e_average - g_average)
            proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
            proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
            
            amp = proj
            
            axes[0].plot(expt_pts, amp,'o-', label='amp')
            axes[1].plot(expt_pts, phase,'o-', label='phase')
            # plt.axvline(qubit_cfg["f_ge"]);
            
            fmax = expt_pts[np.argmax(np.abs(avgi[0][0]+1j*avgq[0][0]))]
            # plt.axvline(fmax);
            # print(fmax)
        
            
            if amp.mean() < 0.5*(amp.max() + amp.min()):
                x0 = [expt_pts[amp.argmax()], 0.1*10, amp.mean(), amp.max()-amp.min()]
            else:
                x0 = [expt_pts[amp.argmin()], 0.1*10, amp.mean(), -amp.max()+amp.min()]   
            pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
            axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.3f} MHz,cav_amp = {:.1f}'.format(pres[0],cav_sweep))
            # print(pres)
            axes[0].legend()
            qubit_freqs.append(pres[0])
            
            if phase.mean() < 0.5*(phase.max() + phase.min()):
                x0 = [expt_pts[phase.argmax()], 0.1*10, phase.mean(), phase.max()-phase.min()]     
            else:
                x0 = [expt_pts[phase.argmin()], 0.1*10, phase.mean(), -phase.max()+phase.min()]      
            
            # pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
            # axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.3f} MHz'.format(pres[0]))
            # qubit_freqs.append(pres[0])
            #axes[1].set_xlim(3080,3105)
            # print(pres)
            # axes[1].legend()
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
        
            QA = np.concatenate([expt_pts,amp, phase])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)
            
            plt.show()
        else:
            qubit_freqs.append(qubit_cfg['f_ge'])
        
        expt_cfg={"start": 0, "step": 0.01,#+3600000/(cfg['sweep_ro']+200)**3,
                  "phase_step": soccfg.deg2reg(8*360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
                 "expts":100,
                  "reps": 1, 
                  "rounds":500,
                  # "cavity_length": soccfg.us2cycles(cfg["start"]+4, gen_ch=hw_cfg["ro_ch"]),
                  "cav_length": soccfg.us2cycles((0.01)*100+3, gen_ch=hw_cfg["ro_ch"]),
                  "sweep_ro":int(cav_sweep)
               }
        # detuning = (8)/((0.01+3600000/(cfg['sweep_ro']+200)**3)*100)
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        config['f_ge'] = qubit_freqs[-1]
        # qubit_cfg['f_ge'] = config['f_ge']
        
        print(config)
        
        t2p=T2Ramsey_with_RO_drive.RamseyProgram_with_RO_drive(soccfg, config)
        x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True, debug=False)
        phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
        amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))    
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        # xs=x_pts
        ys=proj
        expt_pts=[soccfg.us2cycles(expt_cfg["start"]) + ii*soccfg.us2cycles(expt_cfg["step"]) for ii in range(expt_cfg["expts"])]
        xs = [soccfg.cycles2us(ii) for ii in expt_pts]
        xs=np.array(xs)
        detuning = (8)/(xs[-1])
        
        # double_freq = True
        # double_freq = np.average(abs(t2_fit(result.params, xs, ys))) > 0.1 
        fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
        ax0.set_title('T2')
        fig.axes[0].plot(xs, ys, 'ks', ms=3, linestyle='-', markerfacecolor='red')
        
        amp0 = (np.max(ys) - np.min(ys)) / 2
        fftys = np.abs(np.fft.fft(ys - np.average(ys)))
        fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
        f0 = np.abs(fftfs[np.argmax(fftys)])
        print('Delta f estimate: %.03f kHz' % (f0 * 1e3))
        
        params = lmfit.Parameters()
        params.add('ofs', value=np.average(ys))
        params.add('amp', value=amp0, min=0.001)
        params.add('tau', value=xs[-1], min=0.01, max=2e5)
        params.add('freq', value=f0, min=0)
        #    if meas.echotype == ECHO_NONE:
        #
        #        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
        #
        #    elif meas.echotype == ECHO_HAHN:
        #        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
        if ys[0] < np.average(ys):
            params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)
        else:
            params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Yingying changed phi0 to checking value of first point
        result = lmfit.minimize(t2_fit, params, args=(xs, ys))
        #    lmfit.report_fit(params)
        #    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
        lmfit.report_fit(result.params)
        double_freq = np.average(abs(t2_fit(result.params, xs, ys))) > 0.1 
        
        if double_freq == False:
            fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz \nartificial detuning = %.03f MHz, f_ge = %.03f MHz'%(result.params['tau'].value, result.params['freq'].value*1e3,detuning,qubit_freqs[-1]))
            fig.axes[0].legend()
            fig.axes[0].set_ylabel('Intensity [AU]')
            fig.axes[0].set_xlabel('Time [us]')
            fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
            fig.canvas.draw()
            qubit_freqs[-1] = qubit_freqs[-1] - result.params['freq'].value + detuning
        
        if double_freq == True:
        
            residues = t2_fit(result.params, xs, ys)
            amp0 = (np.max(residues) - np.min(residues)) / 2
            fftys = np.abs(np.fft.fft(residues - np.average(residues)))
            fftfs = np.fft.fftfreq(len(residues), xs[1]-xs[0])
            f0 = np.abs(fftfs[np.argmax(fftys)])
            # print 'Delta f estimate: %.03f kHz' % (f0 * 1e6)
        
            params2 = lmfit.Parameters()
            params2.add('ofs', value=amp0)
            params2.add('amp', value=amp0, min=0)
            params2.add('tau', value=xs[-1], min=0.001, max=200000)
            params2.add('freq', value=f0, min=0)
            params2.add('phi0', value=np.pi/2.0, min=-1.2*np.pi, max=1.2*np.pi)
            result = lmfit.minimize(t2_fit, params2, args=(xs, residues))
            lmfit.report_fit(result.params)
        #        fig.axes[1].plot(xs/1e3, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value/1000, result.params['freq'].value*1e6))
            fig.axes[1].legend()
        
            params3 = lmfit.Parameters()
            params3.add('ofs', value=params['ofs'].value)
            params3.add('amp', value=params['amp'].value, min=0, max=params['amp'].value*2)
            params3.add('tau', value=params['tau'].value, min=0.001, max=200000)
            params3.add('freq', value=params['freq'].value, min=0)#, max=2e-3)
            params3.add('phi0', value=params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
            params3.add('amp2', value=result.params['amp'].value, min=0, max=params['amp'].value*2)
            # params3.add('tau2', value=result.params['tau'].value, min=0.001, max=200000)
            params3.add('tau2', expr = 'tau')
            params3.add('freq2', value=result.params['freq'].value, min=0)#, max=2e-3)
            params3.add('phi2', value=result.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
        
            result = lmfit.minimize(double_sin_fit, params3, args=(xs,ys))
            lmfit.report_fit(result.params)
            text = 'Fit, tau1=%.03f us, df1=%.03f kHz, amp1=%.03f \nFit, tau2=%.03f us, df2=%.03f kHz, amp2=%.03f \nartificial detuning = %.03f MHz, f_ge = %.03f MHz'%(
                result.params['tau'].value, result.params['freq'].value*1e3, result.params['amp'].value, 
                result.params['tau2'].value, result.params['freq2'].value*1e3, result.params['amp2'].value,
                detuning,qubit_freqs[-1])
            fig.axes[0].plot(xs, -double_sin_fit(result.params, xs, 0), label=text)
            fig.axes[0].legend()
            fig.axes[0].set_ylabel('Intensity [AU]')
            fig.axes[0].set_xlabel('Time [us]')
            fig.axes[1].plot(xs, double_sin_fit(result.params, xs, ys), marker='s')
            fig.canvas.draw()
            ratio = result.params['amp'].value/result.params['amp2'].value
            if ratio > 3:
                qubit_freqs[-1] = qubit_freqs[-1] - result.params['freq'].value + detuning
            elif ratio < 0.33:
                qubit_freqs[-1] = qubit_freqs[-1] - result.params['freq2'].value + detuning
            else:
                qubit_freqs[-1] = qubit_freqs[-1] - (result.params['freq'].value * ratio/(1+ratio) + result.params['freq2'].value * 1/(1+ratio)) + detuning
           # return params3
            print((result.params['freq'].value*1e3 + result.params['freq2'].value*1e3)/2)
            delta_f = abs(result.params['freq'].value*1e3 - result.params['freq2'].value*1e3)
            print(2/delta_f/4*1e3)
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_T2.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([xs,amp, phase,proj])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        plt.close('all')
        
    date = time.localtime()    
    plt.figure()
    plt.xlabel('Power of Cavity pulse')
    # plt.ylabel('Qubit frequency shift (MHz)')
    plt.ylabel('nbar')
    chi = 0.9
    m,n = np.polyfit(cav_sweep_list[:]**2, -(qubit_freqs[:]-qubit_freqs[0])/chi, deg = 1)
        
    plt.plot(cav_sweep_list[:]**2,m * cav_sweep_list[:]**2 + n, '--', label = 'slope = %.3f * 1e-7'%(m*1e7))
    plt.plot(cav_sweep_list[:]**2,-(qubit_freqs[:]-qubit_freqs[0])/chi)
    plt.legend()
    # plt.plot(cav_sweep_list[:]**2,qubit_freqs[:]-qubit_freqs[0])
    # plt.show()
    fn1 = os.path.join(r'C:\_Data', 'images/%s_T2_frequency_shift_power.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn1, **kwargs)
    slopes.append(m)
time.sleep(1)  
plt.figure()
plt.xlabel('Readout frequency(MHz)')
plt.ylabel('slopes')
# slopes = np.array(slopes)*0.835/0.912
plt.plot(ro_sweep_list,slopes)
plt.legend()
plt.show()
date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_slopes_vs_ro_freq_T2.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

#%% RO photon estimation_T2e
from single_qubit import T2E_with_RO_drive
from single_qubit import SSR
from single_qubit import Qubit_spec_with_ro_drive
def t2_fit(params, x, data):
    '''
    Exponentially decaying sine fit function: a + b * exp(-c * x) * sin(d * x + e)

    parameters:
       ofs
       amp
       tau
       freq
       phi0
    '''

    sine = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
    exp = np.exp(-(x / params['tau'].value))
    est = params['ofs'].value + params['amp'].value * exp * sine
    return data - est
#
# readout_cfg['f_res'] = 48.77

cav_sweep_list = np.linspace(800,2000,2)

ro_sweep_list = np.linspace(48.5,51.0,51)
    
# ro_sweep_list = np.linspace(46.332,47.144,20)

slopes = []
ssr = True
qubit_spec = False
for ro_sweep in ro_sweep_list:
    qubit_T2E = []
    readout_cfg['f_res'] = ro_sweep
    qubit_freqs = []
    
    if ssr:
        set_thres = True
    
        expt_cfg={
        "reps":3000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
        
               }
        
    
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        config['relax_delay'] = 800
        if set_thres:
            config["ro_phase"] = 0
        print(config)
        ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True)
        di0, dq0, di1, dq1 = ssp.acquire(soc, load_pulses=True,progress=True, debug=False)
    
        
    
        
        fid, threshold, angle, g_rotate, e_rotate = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0)),
                                            title = None)
                                            # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
        
    
    
        if set_thres is False:
            g_average = np.average(di0[0]) + 1j * np.average(dq0[0])
            e_average = np.average(di0[1]) + 1j * np.average(dq0[1])
            print(f'g_average = {np.average(di0[0]) + 1j * np.average(dq0[0])}')
            print(f'e_average = {np.average(di0[1]) + 1j * np.average(dq0[1])}')
            
            
        else:
            g_average = g_rotate
            e_average = e_rotate    
            print(f'g_average = {g_rotate}')
            print(f'e_average = {e_rotate}')
            print(f'"ro_phase" : {soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)}')
        print('g amp :',np.abs(g_rotate))
        print('fidelity :', fid)
        print('angle :', angle)
        print('threshold:',threshold)
    
    
        if set_thres:
            readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
            readout_cfg["threshold"]=threshold
    for cav_sweep in cav_sweep_list:
        if qubit_spec:
           
            span = 20
            # center =6258.544
            center = 4823
            npts = 100
               
            # qubit_cfg['sigma_selective'] =50
            expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":1,
                      "cavity_length": soccfg.us2cycles(6, gen_ch=hw_cfg["ro_ch"]),
                      "sweep_ro":int(cav_sweep)
                      # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
                     }
            
            cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            
            cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//20)
            # cfg['qubit_gain'] = 9000
            cfg['sigma_selective'] = cfg['sigma']*20
            cfg['relax_delay'] = 20 #us
            # cfg['ro_gain'] = 2000
            print(cfg)
            # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
            
            qspec_ge_photon=Qubit_spec_with_ro_drive.ROphoton(soccfg, cfg)
            expt_pts, avgi, avgq = qspec_ge_photon.acquire(soc,load_pulses=True,progress=True, debug=False)
            
            
            # print(config)
            plt.figure()
            fig, axes = plt.subplots(2,1,)#figsize=(13,13))
            plt.suptitle('qubit spectroscopy')
            #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
            #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
            
            amp = np.abs(avgi[0][0]+1j*avgq[0][0])
            phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
            vproj = (e_average - g_average)/np.abs(e_average - g_average)
            proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
            proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
            
            amp = proj
            
            axes[0].plot(expt_pts, amp,'o-', label='amp')
            axes[1].plot(expt_pts, phase,'o-', label='phase')
            # plt.axvline(qubit_cfg["f_ge"]);
            
            fmax = expt_pts[np.argmax(np.abs(avgi[0][0]+1j*avgq[0][0]))]
            # plt.axvline(fmax);
            # print(fmax)
        
            
            if amp.mean() < 0.5*(amp.max() + amp.min()):
                x0 = [expt_pts[amp.argmax()], 0.1*10, amp.mean(), amp.max()-amp.min()]
            else:
                x0 = [expt_pts[amp.argmin()], 0.1*10, amp.mean(), -amp.max()+amp.min()]   
            pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
            axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.3f} MHz,cav_amp = {:.1f}'.format(pres[0],cav_sweep))
            # print(pres)
            axes[0].legend()
            qubit_freqs.append(pres[0])
            
            if phase.mean() < 0.5*(phase.max() + phase.min()):
                x0 = [expt_pts[phase.argmax()], 0.1*10, phase.mean(), phase.max()-phase.min()]     
            else:
                x0 = [expt_pts[phase.argmin()], 0.1*10, phase.mean(), -phase.max()+phase.min()]      
            
            # pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
            # axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.3f} MHz'.format(pres[0]))
            # qubit_freqs.append(pres[0])
            #axes[1].set_xlim(3080,3105)
            # print(pres)
            # axes[1].legend()
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
        
            QA = np.concatenate([expt_pts,amp, phase])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)
            
            plt.show()
        else:
            qubit_freqs.append(qubit_cfg['f_ge'])    
    for cav_sweep in cav_sweep_list:
    
        '''T2E'''
        plot_seq = False
        expt_cfg={"start": 0, "step": 0.006+12000000/(cav_sweep/2.5+200)**3,
                  "phase_step": soccfg.deg2reg(6*360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
                  'N_echo': 1,
                 "expts":100,
                  "reps": 1, 
                  "rounds":2000,
                  # "cavity_length": soccfg.us2cycles(cfg["start"]+4, gen_ch=hw_cfg["ro_ch"]),
                  "cav_length": soccfg.us2cycles((0.012+24000000/(cav_sweep/2.5+200)**3)*100+2, gen_ch=hw_cfg["ro_ch"]),
                  "sweep_ro":int(cav_sweep)
               }
        # detuning = (8)/((0.01+3600000/(cfg['sweep_ro']+200)**3)*100)
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        # config['f_ge'] = qubit_freqs[-1]
        # qubit_cfg['f_ge'] = config['f_ge']
        
        print(config)
        
        t2p=T2E_with_RO_drive.T2E_with_RO_drive(soccfg, config)
        if plot_seq:           
            pulse_obj = PulseSequences.PulseSequences(t2p)
            pulse_obj.plotPulsesGain("T2 Echo with cavity drive pulse sequences")
        
        x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True, debug=False)
        phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
        amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))  
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
        ys=proj
        expt_pts=[soccfg.us2cycles(expt_cfg["start"]) + ii*soccfg.us2cycles(expt_cfg["step"]) for ii in range(expt_cfg["expts"])]
        xs = [soccfg.cycles2us(ii) for ii in expt_pts]
        xs=np.array(xs) * (2 * config['N_echo'])
        
        double_freq = False
        fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
        ax0.set_title('T2E, N_echo = %s'%(config['N_echo']))
        fig.axes[0].plot(xs, ys, 'ks', ms=3, linestyle='-', markerfacecolor='red')
        
        amp0 = (np.max(ys) - np.min(ys)) / 2
        fftys = np.abs(np.fft.fft(ys - np.average(ys)))
        fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
        f0 = np.abs(fftfs[np.argmax(fftys)])
        print('Delta f estimate: %.03f kHz' % (f0 * 1e6))
        
        params = lmfit.Parameters()
        params.add('ofs', value=np.average(ys))
        params.add('amp', value=amp0, min=0.001)
        params.add('tau', value=xs[-1], min=0.01, max=2e5)
        params.add('freq', value=f0, min=0)
        if ys[0] < np.average(ys):
            params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)
        else:
            params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Yingying changed phi0 to checking value of first point
        result = lmfit.minimize(t2_fit, params, args=(xs, ys))
        #    lmfit.report_fit(params)
        #    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
        lmfit.report_fit(result.params)
        
        if double_freq == False:
            fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz, cavity drive=%.03f'%(result.params['tau'].value, result.params['freq'].value*1e3, cav_sweep))
            fig.axes[0].legend()
            fig.axes[0].set_ylabel('Intensity [AU]')
            fig.axes[0].set_xlabel('Time [us]')
            fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
            fig.canvas.draw()
            qubit_T2E.append(result.params['tau'].value)
        
    
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_T2e_ro_gain_%s.png'%(time.strftime('%Y%m%d/%H%M%S', date),cav_sweep))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([xs,amp, phase,proj])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2e.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        plt.close('all')
        
    
    
    date = time.localtime()    
    if len(cav_sweep_list)>1:
        xs = np.concatenate([np.array([0]), cav_sweep_list])
        
        qubit_T2E_p = np.concatenate([np.array([170]), np.array(qubit_T2E)])
        Gamma = 1/qubit_T2E_p# - 1/(2 * 60)
        kappa = 1.1876      
        cav_freq_g = 50.314
        cav_freq_e = 49.496
        chi = cav_freq_g -cav_freq_e
        delta_r = ro_sweep - (cav_freq_g + cav_freq_e)/2
        nbar = Gamma/2/np.pi*(kappa**2 + chi**2 + 4 *  delta_r **2)/(kappa * chi**2)
        
        plt.figure()
        plt.xlabel('Power of Cavity pulse')
        plt.ylabel(r'$(n_+ + n_-)/2$')
        plt.plot(xs**2,nbar/2, marker = 'o')
        
        m,n = np.polyfit(xs[0:]**2, nbar[0:]/2, deg = 1)
        
        plt.plot(xs**2,m * xs**2 + n, '--', label = 'slope = %.3f * 1e-7'%(m*1e7))
        plt.legend()
        # plt.show()
        fn1 = os.path.join(r'C:\_Data', 'images/%s_T2E_power.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn1, **kwargs)
        
        slopes.append(m)
time.sleep(1)  
plt.figure()
plt.xlabel('Readout frequency(MHz)')
plt.ylabel('slopes')
plt.plot(ro_sweep_list,slopes)
plt.legend()
plt.show()
date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_slopes_vs_ro_freq_T2.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

#%% 2d Qubit spectro
if 1:#2d SSB
    from datetime import datetime
    from single_qubit import Qubit_spec   
    start_time = datetime.now()
    # span =10
    # center = 6258.544
    # center = 700
    npts = 100
   
    currents = np.linspace(-2.62,-2.52,11)
           
            
    QD=np.zeros(npts)
    fre_list=[]
    # currents = np.linspace(-.35, -.15, 31)
    N_VEC=np.arange(len(currents))
    for N in N_VEC:
        print('N:',N)
        center = 320
        span =100
        yoko.do_ramp_current(currents[N])
        # center = 6258.544
        # center = 3500 + N * 100
        # npts = 200
        
        # qubit_cfg['sigma_selective'] = 200 # int(qubit_cfg['sigma'])
        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,
                  # "probe_length":soccfg.us2cycles(2, gen_ch=2), 
                  "rounds": 10
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        # cfg['qubit_gain'] = int(qubit_cfg['pi_gain'])
        # cfg['qubit_gain'] = int(qubit_cfg['pi_gain'])
        cfg['qubit_gain'] = 9000
        # cfg['sigma_selective'] = 100# int(cfg['sigma'])
        cfg['sigma_selective'] = cfg['sigma']
        cfg['relax_delay'] = 5 #us
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    
        qspec_ge2d=Qubit_spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_ge2d.acquire(soc,load_pulses=True,progress=True)
        

        
        amp=np.abs(avgi[0][0]+1j*avgq[0][0])
        phases = np.angle(avgi[0][0]+1j*avgq[0][0])
        QA= np.column_stack([expt_pts,amp,phases])
        
        QD=np.column_stack([QD,phases])
        
        fig, axes = plt.subplots(2,1,figsize=(13,13))
        plt.suptitle('qubit spectroscopy')
        phase=phases
        axes[0].plot(expt_pts, amp,'o-', label='amp')
        axes[1].plot(expt_pts, phases,'o-', label='phase')
        # plt.axvline(qubit_cfg["f_ge"]);
        
        fmax = expt_pts[np.argmin( np.abs(avgi[0][0]+1j*avgq[0][0]))]
        # plt.axvline(fmax);
        print(fmax)
        
        
        def func(x, *p):
            x0, sigma, bg, amp = p
            return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
        
        x0 = [expt_pts[amp.argmin()], 0.1, amp.mean(), -amp.max()+amp.min()]
        pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
        axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
        print(pres)
        axes[0].legend()
        
        
        x0 = [expt_pts[phase.argmax()], 0.1, phase.mean(), phase.max()-phase.min()]
        # pres, pcov = sciopt.curve_fit(func, expt_pts, phases, x0)
        # axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
        #axes[1].set_xlim(3080,3105)
        # print(pres)
        axes[1].legend()
        fre_list.append(fmax)
        
        if N < 10:        
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
        
        # fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_ssb.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        # fdir = os.path.split(fn1)[0]
        # if not os.path.isdir(fdir):
        #     os.makedirs(fdir)
        # kwargs = dict()
        # np.savetxt(fn1, QA)
        
        plt.close()
        
        time.sleep(5)
    end_time = datetime.now()
    end_time1 = datetime.now()
    total_time = ((end_time1 - start_time).seconds + (end_time1 - start_time).microseconds*1e-6)/3600
    print('Duration: {}'.format(end_time1 - start_time))   
    fre_list=np.array(fre_list)
    QD=QD[:,1:N+2]  
#
    X1=N_VEC[0:N+2]/len(N_VEC)*total_time
    
    
    X1 = currents[0:N+1]
    
    # plt.figure()
    # plt.plot(X1,fre_list,'o',markersize=4)
    # plt.ylabel('Freqeuncy')
    # # plt.xlabel('time (hour)')
    # # plt.xlabel('current')    
    # date = time.localtime()
    # fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb_FIT.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    # fdir = os.path.split(fn)[0]
    # if not os.path.isdir(fdir):
    #     os.makedirs(fdir)
    # kwargs = dict()
    # plt.savefig(fn, **kwargs)
             

    plt.figure(figsize=(13,5))
    X=X1
    Y=expt_pts
    X,Y = np.meshgrid(X,Y)
  
    Z=QD
    plt.pcolormesh(X,Y,Z)
    plt.colorbar()
    plt.ylabel('Freqeuncy')
    # plt.xlabel('time (hour)')
    plt.xlabel('current')
    # plt.title('qubit_amp = %s, ro_amp = %s'%(q_amp, ro_amp))
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    DataALL=np.column_stack([X,Y,Z])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_2d_sweep_qubit_ssb.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, DataALL)
                
#%% 2d Qubit spectro w/o fitting
if 1:#2d SSB
    from datetime import datetime
    from single_qubit import Qubit_spec   
    start_time = datetime.now()
    # span =10
    # center = 6258.544
    # center = 700
    npts =200
    # ro_frqs = [50]
    # curs = [np.linspace(-.01, 0.01, 11)]
    freq_cents =  [6172]
    q_amps = [6000]
    ro_amps = [10000]
    # import mclient
    # yoko = mclient.instruments['yoko']
    for ir,ro_amp in enumerate(ro_amps):
        # readout_cfg['f_res'] = 50
        readout_cfg['ro_gain'] = int(ro_amp)
        
        for freq_c in freq_cents:
            for q_amp in q_amps:
                center = freq_c
                QD=np.zeros(npts)
                QE=np.zeros(npts)
                # currents =np.concatenate([np.linspace(-1.65,-1.55, 11), np.linspace(0.4,0.5,11)])
                currents =np.linspace(-3.2,-2.7, 51)
                N_VEC=np.arange(len(currents))
                for N in N_VEC:
                    print('N:',N)
                    span =40
                    yoko.do_ramp_current(currents[N])
                    # center = 6258.544
                    # center = 3500 + N * 100
                    # npts = 200
                    
                    # qubit_cfg['sigma_selective'] = 200 # int(qubit_cfg['sigma'])
                    
                    
                    # expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,
                    #           # "probe_length":soccfg.us2cycles(2, gen_ch=2), 
                    #           "rounds": 10
                    #          }
                    
                    # cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
                    # qubit_cfg['sigma_selective'] = int(qubit_cfg['sigma']*20)
                    # cfg['qubit_gain'] = int(q_amp)
                    # # cfg['pulse_type'] = 'square'
                    # cfg['relax_delay'] = 5
                        

                    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":10,
                              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
                             }
                    
                    
                            
                    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
                    
                    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain'])
                    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain'])*3
                    cfg['qubit_gain'] =q_amp
                    # cfg['sigma_selective'] = 300# int(cfg['sigma'])
                    cfg['sigma_selective'] = cfg['sigma']*4
                    cfg['relax_delay'] = 3 #us
                    # cfg['ro_gain'] = 1000
                    # cfg['ro_length'] =1000
                    print(cfg)
                    # print(cfg)
                    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
                
                    qspec_ge2d=Qubit_spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
                    expt_pts, avgi, avgq = qspec_ge2d.acquire(soc,load_pulses=True,progress=True)
                    
            
                    
                    amp=np.abs(avgi[0][0]+1j*avgq[0][0])
                    phases = np.angle(avgi[0][0]+1j*avgq[0][0])
                    QA= np.column_stack([expt_pts,amp,phases])
                    
                    QD=np.column_stack([QD,amp])
                    QE=np.column_stack([QE,phases])
                    
                    fig, axes = plt.subplots(2,1,figsize=(13,13))
                    plt.suptitle('qubit spectroscopy')
                    phase=phases
                    axes[0].plot(expt_pts, amp,'o-', label='amp')
                    axes[1].plot(expt_pts, phases,'o-', label='phase')
                    # plt.axvline(qubit_cfg["f_ge"]);
                    
                    fmax = expt_pts[np.argmin( np.abs(avgi[0][0]+1j*avgq[0][0]))]
                    # plt.axvline(fmax);
                    print(fmax)
                    
                    
                    
                            
                    date = time.localtime()
                    fn = os.path.join(r'C:\_Data', 'images/%s_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                    fdir = os.path.split(fn)[0]
                    if not os.path.isdir(fdir):
                        os.makedirs(fdir)
                    kwargs = dict()
                    plt.savefig(fn, **kwargs)
                    
                    # fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_ssb.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
                    # fdir = os.path.split(fn1)[0]
                    # if not os.path.isdir(fdir):
                    #     os.makedirs(fdir)
                    # kwargs = dict()
                    # np.savetxt(fn1, QA)
                    
                    plt.close()
                    
                    time.sleep(1)
                end_time = datetime.now()
                end_time1 = datetime.now()
                total_time = ((end_time1 - start_time).seconds + (end_time1 - start_time).microseconds*1e-6)/3600
                print('Duration: {}'.format(end_time1 - start_time))   
                # fre_list=np.array(fre_list)
                QD1=QD[:,1:N+2] 
                QE1=QE[:,1:N+2]  
            #
                X1=N_VEC[0:N+2]/len(N_VEC)*total_time
                
                
                X1 = currents[0:N+1]
                # X1 = np.linspace(0.37,0.395,51)
                
               
                         
            
                plt.figure(figsize=(13,10))
                X=X1
                Y=expt_pts
                X,Y = np.meshgrid(X,Y)
                plt.subplot(211)
                Z=QD1
                plt.pcolormesh(X,Y,Z)#, vmax = 1.1, vmin = 0.8)
                plt.colorbar()
                plt.ylabel('Freqeuncy')
                # plt.xlabel('time (hour)')
                plt.xlabel('current')
                plt.title('qubit_amp = %s, ro_amp = %s'%(q_amp, ro_amp))
                
                plt.subplot(212)
                Z2=QE1
                plt.pcolormesh(X,Y,Z2)
                plt.colorbar()
                plt.ylabel('Freqeuncy')
                # plt.xlabel('time (hour)')
                plt.xlabel('current')
                date = time.localtime()
                fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                fdir = os.path.split(fn)[0]
                if not os.path.isdir(fdir):
                    os.makedirs(fdir)
                kwargs = dict()
                plt.savefig(fn, **kwargs)
                
                DataALL=np.column_stack([X,Y,Z,Z2])
                fn1 = os.path.join(r'C:\_Data', 'datas/%s_2d_sweep_qubit_ssb.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
                fdir = os.path.split(fn1)[0]
                if not os.path.isdir(fdir):
                    os.makedirs(fdir)
                kwargs = dict()
                np.savetxt(fn1, DataALL)                



#%% Fast flux vs 2d Qubit spectro
if 1:#2d SSB
    from datetime import datetime
    class SingleToneSpectroscopyProgram_with_offset(qk.AveragerProgram):
        def __init__(self, soccfg, cfg, prePulse_ge=False):
        
            self.cfg = cfg
        
            self.prePulse_ge = prePulse_ge
            super().__init__(soccfg, self.cfg)
        def initialize(self):
            cfg=self.cfg   
            self.declare_gen(ch=cfg["ro_ch"], nqz=1) #Readout
            for ch in [0]: #configure the readout lengths and downconversion frequencies
                self.declare_readout(ch=ch, length=cfg["ro_length"],
                                     freq=cfg["frequency"], gen_ch=cfg["ro_ch"])
            
            freq=self.freq2reg(cfg["frequency"], gen_ch=cfg["ro_ch"], ro_ch=0)  # convert frequency to dac frequency (ensuring it is an available adc frequency)
            self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=freq, phase=0, gain=cfg["ro_gain"],
                                    length=cfg["ro_length"])
            self.f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
            if self.prePulse_ge:
                # define eg pi pulse
                self.add_gauss(ch=cfg["qubit_ch"], name="eg_gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
                self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                             phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                             gain=cfg["pi_gain"], 
                                             waveform="eg_gauss4w")
                self.set_pulse_registers(**self.piPulse_eg_kw)
                
            self.declare_gen(ch=cfg["DC_ch"], nqz=1) #DC

            
            f_DC=self.freq2reg(cfg["f_DC"], gen_ch=cfg["DC_ch"], ) 

        
            self.set_pulse_registers(ch=cfg["DC_ch"], style="const", freq=f_DC, phase=0, gain=cfg["DC_gain"], 
                                        length=cfg["DC_length"])
       
            self.sync_all(200)  # give processor some time to configure pulses
        
        def body(self):
            if self.prePulse_ge:
                self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
                self.sync_all(self.us2cycles(0.005)) # align channels and wait 50ns
            self.pulse(ch = self.cfg["DC_ch"])
            self.measure(pulse_ch=self.cfg["ro_ch"], t = 50,
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))                 
    
    
    class PulseProbeSpectroscopyProgram_with_offset(qk.RAveragerProgram):
        def initialize(self):
            cfg=self.cfg
            
            self.declare_gen(ch=cfg["ro_ch"], nqz=1) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=1) #Qubit
            for ch in [0]: #configure the readout lengths and downconversion frequencies
                self.declare_readout(ch=ch, length=cfg["ro_length"],
                                     freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
    
            self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
            self.r_freq=self.sreg(cfg["qubit_ch"], "freq")   # get frequency register for qubit_ch    
            
            f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
    
            self.f_start =self.freq2reg(cfg["start"], gen_ch=cfg["qubit_ch"])  # get start/step frequencies
            self.f_step =self.freq2reg(cfg["step"], gen_ch=cfg["qubit_ch"])
    
            # add qubit and readout pulses to respective channels
            if False: #square pulse
                self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=self.f_start, phase=0, gain=cfg["qubit_gain"], 
                                         length=cfg["probe_length"])
            else: # gaussian pulse
                self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma_selective"], length=(cfg["sigma_selective"]*4))
                self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=self.f_start, 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["qubit_gain"], 
                                         waveform="qubit")
                
                
                # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
                # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
                #                          waveform="qubit")
                
            self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                     length=cfg["ro_length"])
            
            self.declare_gen(ch=cfg["DC_ch"], nqz=1) #DC

            
            f_DC=self.freq2reg(cfg["f_DC"], gen_ch=cfg["DC_ch"], ) 

        
            self.set_pulse_registers(ch=cfg["DC_ch"], style="const", freq=f_DC, phase=0, gain=cfg["DC_gain"], 
                                        length=cfg["DC_length"])
       
            
            self.sync_all(self.us2cycles(1))
        
        def body(self):
            self.pulse(ch = self.cfg["DC_ch"])
            
            self.pulse(ch=self.cfg["qubit_ch"], t = 50, )  #play probe pulse
            # self.sync_all(self.us2cycles(0.5)) # align channels and wait 50ns
    
            #trigger measurement, play measurement pulse, wait for qubit to relax
            self.measure(pulse_ch=self.cfg["ro_ch"], t = int(50 + self.cfg["sigma_selective"]*4),
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))
    
        def update(self):
            self.mathi(self.q_rp, self.r_freq, self.r_freq, '+', self.f_step) # update frequency list index
    
   
    start_time = datetime.now()

    npts =300
    
    QD=np.zeros(npts)
    QE=np.zeros(npts)

    fre_list=[]
    N_VEC=np.arange(10)
        
    fig, axes = plt.subplots(2,1)

    voltage_list = np.linspace(0, 31000, 5)
    # voltage_list = [-30000]
    # QD=np.zeros(config['expts'])
    N_VEC = np.arange(len(voltage_list))




    for N in N_VEC:
        
        expt_cfg={"reps":3000,
                  "center":7185.5, # Mhz 
                  "span":4 #Mhz
                #   "center":5000, "span":10000
                , "expts":100
                 }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**DC_cfg,**expt_cfg} #combine configs
        
        
        config['relax_delay'] = 10
        config['ro_length'] = 3000
        config['ro_gain'] = 1000
        config['DC_length'] = 3100

        fig, axes = plt.subplots(2,1)
        # for ro_gain in np.linspace(3000,8000,1):
        # for ro_gain in [3000]:
        # voltage_list = np.linspace(-30000, 0, 11)
        # voltage_list = [-30000]
        # QD=np.zeros(config['expts'])

        print('N:',N)
        config['DC_gain'] = int(voltage_list[N])

        for qubit_pulse in [False]:
            fpts=expt_cfg["center"] + expt_cfg["span"]*np.linspace(-0.5, 0.5, expt_cfg["expts"])
            
            amps=[]
            phases = []
            avgi_list = []
            avgq_list = []
            for f in tqdm(fpts):
                config["frequency"]=f
            
                rspec=SingleToneSpectroscopyProgram_with_offset(soccfg, config,prePulse_ge=qubit_pulse)
                avgi,avgq=rspec.acquire(soc, load_pulses=True)
                amp=np.abs(avgi[0][0]+1j*avgq[0][0])
                amps.append(amp)
                avgi_list.append(avgi[0][0])
                avgq_list.append(avgq[0][0])
                
                phase = np.angle(avgi[0][0]+1j*avgq[0][0])
                phases.append(phase)
            amps=np.array(amps)
            
                    
            axes[0].plot(fpts, amps,'o-', label=config['ro_gain'])
            axes[0].legend()
            axes[1].plot(fpts, phase - (a*fpts+b),'o-', label=config['ro_gain'])
            axes[1].set_xlabel("freq (MHz)")
            axes[1].legend()   
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_cavity_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)

        
        
        center = 4800
        span =800



        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1,
                  # "probe_length":soccfg.us2cycles(2, gen_ch=2), 
                  "rounds": 1000
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**DC_cfg, **expt_cfg} #combine configs
        
        cfg['DC_gain'] = int(voltage_list[N])
        cfg['f_res'] =fpts[np.argmin(amps)]
        cfg['DC_length'] = 3400
        cfg['sigma_selective'] = cfg['sigma']
        cfg['qubit_gain'] = int(cfg["pi_gain"])

        # cfg['relax_delay'] = 100
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    
        qspec_geff2d=PulseProbeSpectroscopyProgram_with_offset(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_geff2d.acquire(soc,load_pulses=True,progress=True, debug=False)
        

        
        amp=np.abs(avgi[0][0]+1j*avgq[0][0])
        phases = np.angle(avgi[0][0]+1j*avgq[0][0])
        QA= np.column_stack([expt_pts,amp,phases])
        
        QD=np.column_stack([QD,phases])
        QE=np.column_stack([QE,amp])

        
        fig, axes = plt.subplots(2,1,figsize=(13,13))
        plt.suptitle('qubit spectroscopy')
        phase=phases
        axes[0].plot(expt_pts, amp,'o-', label='amp')
        axes[1].plot(expt_pts, phases,'o-', label='phase')
        # plt.axvline(qubit_cfg["f_ge"]);
        
        fmax = expt_pts[np.argmin( np.abs(avgi[0][0]+1j*avgq[0][0]))]
        # plt.axvline(fmax);
        print(fmax)
        
        
        def func(x, *p):
            x0, sigma, bg, amp = p
            return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
        
        x0 = [expt_pts[amp.argmin()], 0.1, amp.mean(), -amp.max()+amp.min()]
        pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
        axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
        print(pres)
        axes[0].legend()
        
        
        x0 = [expt_pts[phase.argmax()], 0.1, phase.mean(), phase.max()-phase.min()]
        pres, pcov = sciopt.curve_fit(func, expt_pts, phases, x0)
        axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
        #axes[1].set_xlim(3080,3105)
        print(pres)
        axes[1].legend()
        fre_list.append(fmax)
        
                
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        # fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_ssb.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        # fdir = os.path.split(fn1)[0]
        # if not os.path.isdir(fdir):
        #     os.makedirs(fdir)
        # kwargs = dict()
        # np.savetxt(fn1, QA)
        if N > 2:
            plt.close('all')
        
        time.sleep(5)
    end_time = datetime.now()
    end_time1 = datetime.now()
    total_time = ((end_time1 - start_time).seconds + (end_time1 - start_time).microseconds*1e-6)/3600
    print('Duration: {}'.format(end_time1 - start_time))   
    fre_list=np.array(fre_list)
    I_phase=False
    if I_phase:
        Z=QD[:,1:N+2]  
    else:
        Z=QE[:,1:N+2]  

    X1=voltage_list
    

    
    # X1 = np.linspace(-1,1,201)
    if N > 2:
    
        plt.figure()
        plt.plot(X1,fre_list,'o',markersize=4)
        plt.ylabel('Freqeuncy')
        # plt.xlabel('time (hour)')
        # plt.xlabel('current')    
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb_FIT.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
                 
    
        plt.figure(figsize=(13,5))
        X=X1
        Y=expt_pts
        X,Y = np.meshgrid(X,Y)
      
    
        
        avrag1=np.mean(Z,axis=0)
        Xw,Yw = np.meshgrid(avrag1,expt_pts)
        Z=Z-Xw
        
        plt.pcolormesh(X,Y,Z,vmax=0.1)
        plt.colorbar()
        plt.ylabel('Freqeuncy')
        # plt.xlabel('time (hour)')
        plt.xlabel('dc offset')
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
    
    
    
#%% Yoko vs 2d Qubit spectro
if 1:#2d SSB
    from datetime import datetime
    from single_qubit import cavity_spec            
    
    
    from single_qubit import Qubit_spec
   
    start_time = datetime.now()

    npts = 200
    
    QD=np.zeros(npts)
    QE=np.zeros(npts)
    fre_list=[]
    N_VEC=np.arange(10)
        
    fig, axes = plt.subplots(2,1)

    current_list = np.linspace(-1.7,4.4,1)
    cav_spec = True
    # voltage_list = [-30000]
    # QD=np.zeros(config['expts'])
    N_VEC = np.arange(len(current_list))


    import mclient
    yoko = mclient.instruments['yoko']

    for N in N_VEC:
        
        expt_cfg={"reps":3000,
                  "center":49, # Mhz 
                  
                  "span":2#Mhz
                #   "center":5000, "span":10000
                , "expts":100
                 }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        
        config['relax_delay'] = 20
   


        fig, axes = plt.subplots(2,1)
        # for ro_gain in np.linspace(3000,8000,1):
        # for ro_gain in [3000]:
        # voltage_list = np.linspace(-30000, 0, 11)
        # voltage_list = [-30000]
        # QD=np.zeros(config['expts'])

        print('N:',N)
        # yoko.set_voltage(voltage_list[N])
        yoko.do_ramp_current(current_list[N])
        if cav_spec:
            for qubit_pulse in [False]:
                fpts=expt_cfg["center"] + expt_cfg["span"]*np.linspace(-0.5, 0.5, expt_cfg["expts"])
                
                amps=[]
                phases = []
                avgi_list = []
                avgq_list = []
                for f in tqdm(fpts):
                    config["frequency"]=f
                
                    rspec=cavity_spec.SingleToneSpectroscopyProgram(soccfg, config,prePulse_ge=qubit_pulse)
                    avgi,avgq=rspec.acquire(soc, load_pulses=True)
                    amp=np.abs(avgi[0][0]+1j*avgq[0][0])
                    amps.append(amp)
                    avgi_list.append(avgi[0][0])
                    avgq_list.append(avgq[0][0])
                    
                    phase = np.angle(avgi[0][0]+1j*avgq[0][0])
                    phases.append(phase)
                amps=np.array(amps)
                # phases = np.array(phases)
                        
                axes[0].plot(fpts, amps,'o-', label=config['ro_gain'])
                axes[0].legend()
                            
                phases = np.unwrap(phases)
                a,b = np.polyfit(fpts, phases,1)
                
                axes[1].plot(fpts, phases - (a*fpts+b),'o-', label=config['ro_gain'])
                # axes[1].plot(fpts, phases ,'o-', label=config['ro_gain'])
                axes[1].set_xlabel("freq (MHz)")
                axes[1].legend()   
                
                date = time.localtime()
                fn = os.path.join(r'C:\_Data', 'images/%s_cavity_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                fdir = os.path.split(fn)[0]
                if not os.path.isdir(fdir):
                    os.makedirs(fdir)
                kwargs = dict()
                plt.savefig(fn, **kwargs)
                readout_cfg['f_res'] = fpts[np.argmin(amps)]
                

        
        
        center= 5700
        span = 200


        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 10000,
                  # "probe_length":soccfg.us2cycles(2, gen_ch=2), 
                  "rounds": 1
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg, **expt_cfg} #combine configs
        
        # cfg['f_res'] =fpts[np.argmin(amps)]
        cfg['sigma_selective'] = int(cfg['sigma'])*4
        cfg['qubit_gain'] = int(cfg["pi_gain"])
        cfg['relax_delay'] = 20

        # cfg['relax_delay'] = 100
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    
        qspec_gey2d=Qubit_spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_gey2d.acquire(soc,load_pulses=True,progress=True, debug=False)
        

        
        amp=np.abs(avgi[0][0]+1j*avgq[0][0])
        phases = np.angle(avgi[0][0]+1j*avgq[0][0])
        QA= np.column_stack([expt_pts,amp,phases])
        
        QD=np.column_stack([QD,phases])
        QE=np.column_stack([QE,amp])

        fig, axes = plt.subplots(2,1)
        plt.suptitle('qubit spectroscopy')
        phase=phases
        axes[0].plot(expt_pts, amp,'o-', label='amp')
        axes[1].plot(expt_pts, phases,'o-', label='phase')
        # plt.axvline(qubit_cfg["f_ge"]);
        
        fmax = expt_pts[np.argmin( np.abs(avgi[0][0]+1j*avgq[0][0]))]
        # plt.axvline(fmax);
        print(fmax)
        
        
        # def func(x, *p):
        #     x0, sigma, bg, amp = p
        #     return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
        
        # x0 = [expt_pts[amp.argmin()], 0.5, amp.mean(), -amp.max()+amp.min()]
        # pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
        # axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
        # print(pres)
        # axes[0].legend()
        
        
        # x0 = [expt_pts[phase.argmax()], 1, phase.mean(), phase.max()-phase.min()]
        # pres, pcov = sciopt.curve_fit(func, expt_pts, phases, x0)
        # axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
        # #axes[1].set_xlim(3080,3105)
        # print(pres)
        # axes[1].legend()
        fre_list.append(fmax)
        
        
        xs = expt_pts
        for iy, ys in enumerate([amp, phase]):
            params = lmfit.Parameters()
        
        
            if np.max(ys) + np.min(ys) < 2 * np.average(ys):
        #    if 0:
                params.add('Amp', value= -(np.max(ys)-np.min(ys)))
                params.add('freq', value=xs[np.argmin(ys)])
            else:
                
                params.add('Amp', value= (np.max(ys)-np.min(ys)))
                params.add('freq', value=xs[np.argmax(ys)])
        
            params.add('kappa', value=0.5, min = 0)#, max = 4e6)#,vary = False)
            params.add('off', value = np.average(ys))
        
                    
        #    datas = realdata[0,:]+ 1j*imagdata[0,:]    
            result = lmfit.minimize(Gaussfit, params, args=(xs,ys))
            # lmfit.report_fit(result.params)
            if result.params['freq'].stderr is not None:
                print(('fit freq: %s +/- %s  '%(result.params['freq'].value,result.params['freq'].stderr)))        
                fig.axes[iy].plot(xs, -Gaussfit(result.params, xs, 0), label='fit freq: %.3f +/- %.3f MHz '%(result.params['freq'].value,result.params['freq'].stderr))
                fig.axes[iy].legend()
            else:               
                 print(('fit freq: %s  '%(result.params['freq'].value)))               
                 fig.axes[iy].plot(xs, -Gaussfit(result.params, xs, 0), label='fit freq: %.3f MHz '%(result.params['freq'].value))
                 fig.axes[iy].legend()   
                        
        #    
        #    fig.axes[0].plot(-xs/1e6, ys)
            fig.axes[iy].set_xlabel('frequency (MHz)')
            # fig.axes[0].set_ylabel('Intensity (AU)')
            # fig.canvas.draw()               
                
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        # fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_ssb.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        # fdir = os.path.split(fn1)[0]
        # if not os.path.isdir(fdir):
        #     os.makedirs(fdir)
        # kwargs = dict()
        # np.savetxt(fn1, QA)
        
        plt.close('all')
        
        time.sleep(5)
    end_time = datetime.now()
    end_time1 = datetime.now()
    total_time = ((end_time1 - start_time).seconds + (end_time1 - start_time).microseconds*1e-6)/3600
    print('Duration: {}'.format(end_time1 - start_time))   
    fre_list=np.array(fre_list)
    Z=QD[:,1:N+2]  
    Z2=QE[:,1:N+2]  
    X1=current_list[0:len(fre_list)]
    

    
    # X1 = np.linspace(-1,1,201)
    
    plt.figure()
    plt.plot(X1,fre_list,'o',markersize=4)
    plt.ylabel('Freqeuncy')
    # plt.xlabel('time (hour)')
    # plt.xlabel('current')    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb_FIT.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
             


    X=X1
    Y=expt_pts
    X,Y = np.meshgrid(X,Y)
  

    
    avrag1=np.mean(Z,axis=0)
    avrag2=np.mean(Z2,axis=0)

    Xw,Yw = np.meshgrid(avrag1,expt_pts)
    Z=Z-Xw
    Xw,Yw = np.meshgrid(avrag2,expt_pts)
    Z2=Z2-Xw

    plt.figure(figsize=(13,7))
    plt.subplot(211) 
    plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
    plt.colorbar()
    plt.ylabel('Freqeuncy')
    # plt.xlabel('time (hour)')
    # plt.xlabel('dc offset')
    
    plt.subplot(212)
        
    plt.pcolormesh(X,Y,Z2)
    plt.colorbar()
    plt.ylabel('Freqeuncy (MHz)')
    # plt.xlabel('time (hour)')
    plt.xlabel('Yoko current (mA)')
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)    
    
    DataALL=np.column_stack([X,Y,Z,Z2])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s2Dssbc.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, DataALL)
    
    # yoko.do_ramp_current(0)

#%% ef Spec
 
if 1: # ef ssb
    from single_qubit import ef_spec, Active_Reset_EF_Spec

    span = 50
    center = 3850#4130.9-200
    npts = 100
    

    
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":2,
              # "probe_length":soccfg.us2cycles(1, gen_ch=0), 
               "qubit_gain":int(1000)
                # "qubit_gain":20000
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['relax_delay'] = 5
    config['sigma_selective'] = int(qubit_cfg['sigma_ef'])
    # config['qubit_gain'] = 20000
    # config['probe_length'] = soccfg.us2cycles(1.0, gen_ch=0)
    # config['ro_gain'] = 3000
    print(config)
    
    AR = True

    
    if AR:
        config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
        config['ar_delay'] =3
        
    # cfg['ro_gain'] = 2000
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    if AR:
        qspec_ef=Active_Reset_EF_Spec.PulseProbeSpectroscopyProgram(soccfg, config, prePulse_e=True)
        ro_index = 1
    else:
        qspec_ef=ef_spec.PulseProbeSpectroscopyProgram(soccfg, config, prePulse_e=True)
        ro_index = 0
        
    
    
    # t2p=T2Ramsey.RamseyProgram(soccfg, config)
    x_pts, avgi, avgq= qspec_ef.acquire(soc, load_pulses=True,progress=True)
    phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg =True)
    amp = np.abs((avgi[0][ro_index]+1j*avgq[0][ro_index]))    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    # xs=x_pts
    ys=amp
    if AR:
        ys = avgi[0][ro_index]
    
    expt_pts = x_pts 
   
    fig, axes = plt.subplots(2,1)
    plt.suptitle('ef spectroscopy')
    #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
    #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
    if AR:
        axes[0].plot(expt_pts, avgi[0][ro_index],'o-', label='I')
    else:
        axes[0].plot(expt_pts, ys,'o-', label='amp')
    axes[1].plot(expt_pts, phase,'o-', label='phase')
    # plt.axvline(qubit_cfg["f_ge"]);
    
    
    fmax = expt_pts[np.argmax( np.abs(avgi[0][0]+1j*avgq[0][0]))]
    # plt.axvline(fmax);
    print(fmax)
    
    
    def func(x, *p):
        x0, sigma, bg, amp = p
        return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
    
    
    if ys.mean() > 0.5 * (ys.max() + ys.min()):
        x0 = [expt_pts[ys.argmin()], 3, ys.mean(), -(ys.max()-ys.min())]
    else:   
        x0 = [expt_pts[ys.argmax()], 3, ys.mean(), (ys.max()-ys.min())]
    pres, pcov = sciopt.curve_fit(func, expt_pts, ys, x0)
    axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz\n'.format(pres[0]) + f'amp = {pres[3]}')
    print(pres)
    axes[0].legend()
    
    
    x0p = [expt_pts[phase.argmax()], 3, phase.mean(), phase.max()-amp.min()]
    pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0p)
    axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
    #axes[1].set_xlim(3080,3105)
    print(pres)
    axes[1].legend()
    # qubit_cfg['f_ef'] = pres[0]
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_ef_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([expt_pts,amp, phase])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_ef_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)

#%% fh Spec
 
if 1: # fh ssb
    from single_qubit import fh_spec

    span = 200
    center = 2030#4130.9-200
    npts = 200
    


    
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 500,"rounds":6,
              # "probe_length":soccfg.us2cycles(1, gen_ch=0), 
              "qubit_gain":3000,#int(qubit_cfg['pi_ef'])
               # "qubit_gain":30000
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['relax_delay'] = 10
    config['sigma_selective'] = soccfg.us2cycles(0.3, gen_ch=config['qubit_ch'])
    # config['probe_length'] = soccfg.us2cycles(1.0, gen_ch=0)
    # config['ro_gain'] = 3000
    print(config)
    
    AR = False

    
    if AR:
        config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
        config['ar_delay'] =3
        
    # cfg['ro_gain'] = 2000
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    if AR:
        # qspec_ef=Active_Reset_EF_Spec.PulseProbeSpectroscopyProgram(soccfg, config, prePulse_e=True)
        ro_index = 1
    else:
        qspec_fh=fh_spec.PulseProbeSpectroscopyProgram(soccfg, config, prePulse_e=True)
        ro_index = 0
        
    
    
    # t2p=T2Ramsey.RamseyProgram(soccfg, config)
    x_pts, avgi, avgq= qspec_fh.acquire(soc, load_pulses=True,progress=True)
    phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg =True)
    amp = np.abs((avgi[0][ro_index]+1j*avgq[0][ro_index]))    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    # xs=x_pts
    ys=amp
    if AR:
        ys = avgi[0][ro_index]
    
    expt_pts = x_pts 
   
    fig, axes = plt.subplots(2,1)
    plt.suptitle('fh spectroscopy')
    #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
    #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
    if AR:
        axes[0].plot(expt_pts, avgi[0][ro_index],'o-', label='I')
    else:
        axes[0].plot(expt_pts, ys,'o-', label='amp')
    axes[1].plot(expt_pts, phase,'o-', label='phase')
    # plt.axvline(qubit_cfg["f_ge"]);
    
    
    fmax = expt_pts[np.argmax( np.abs(avgi[0][0]+1j*avgq[0][0]))]
    # plt.axvline(fmax);
    print(fmax)
    
    
    def func(x, *p):
        x0, sigma, bg, amp = p
        return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
    
    
    if ys.mean() > 0.5 * (ys.max() + ys.min()):
        x0 = [expt_pts[ys.argmin()], 3, ys.mean(), -(ys.max()-ys.min())]
    else:   
        x0 = [expt_pts[ys.argmax()], 3, ys.mean(), (ys.max()-ys.min())]
    pres, pcov = sciopt.curve_fit(func, expt_pts, ys, x0)
    axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz\n'.format(pres[0]) + f'amp = {pres[3]}')
    print(pres)
    axes[0].legend()
    
    
    x0p = [expt_pts[phase.argmax()], 3, phase.mean(), phase.max()-amp.min()]
    pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0p)
    axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
    #axes[1].set_xlim(3080,3105)
    print(pres)
    axes[1].legend()
    # qubit_cfg['f_ef'] = pres[0]
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_qubit_fh_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([expt_pts,amp, phase])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_fh_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    

    
    
#%% 2d ef spec
class PulseProbeSpectroscopyProgram(qk.RAveragerProgram):
    def __init__(self, soccfg, cfg, prePulse_e=True):
    
        self.cfg = cfg
        
        self.prePulse_e = prePulse_e # If true prepulse qubit to e state using f_ge, pi_gain

        super().__init__(soccfg, self.cfg)

    def initialize(self):
        cfg=self.cfg
        
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=1) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=2) #Qubit
        
        for ch in [0]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])

        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_freq=self.sreg(cfg["qubit_ch"], "freq")   # get frequency register for qubit_ch    
        self.r_freq2 = 4 # Register holding the swept frequency

        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=0, gain=cfg["ro_gain"],
                                 length=cfg["ro_length"])
        self.f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"]) # conver f_ge to dac register value

        self.f_start =self.freq2reg(cfg["start"], gen_ch=cfg["qubit_ch"])  # get start/step frequencies
        self.f_step =self.freq2reg(cfg["step"], gen_ch=cfg["qubit_ch"])

        self.safe_regwi(self.q_rp, self.r_freq2, self.f_start) # send start frequency to r_freq2

        
        self.add_gauss(ch=cfg["qubit_ch"], name="qubit_gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi_gain"], 
                                     waveform="qubit_gauss4w")
        
        self.probePulse_kw = dict(ch=cfg["qubit_ch"], style="arb", freq=self.f_start, 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["qubit_gain"])
        if True:
            self.add_gauss(ch=cfg["qubit_ch"], name="probe_gauss4w", 
                           sigma=cfg["sigma_selective"], 
                           length=cfg["sigma_selective"]*4)
            self.probePulse_kw.update(dict(waveform="probe_gauss4w", style="arb"))
        else:
            self.probePulse_kw.update(dict(style="const",length=cfg["sigma_selective"]*4))

        
        self.set_pulse_registers(**self.piPulse_eg_kw)
        self.set_pulse_registers(**self.probePulse_kw)
        
            
    
    def body(self):
        
        if self.prePulse_e:
            self.setup_and_pulse(**self.piPulse_eg_kw)
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        
        self.set_pulse_registers(**self.probePulse_kw)
        self.mathi(self.q_rp, self.r_freq, self.r_freq2, "+", 0)
        self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        
        if self.prePulse_e:
            self.setup_and_pulse(**self.piPulse_eg_kw)
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[0],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))

    def update(self):
        self.mathi(self.q_rp, self.r_freq2, self.r_freq2, '+', self.f_step) # update frequency list index

   

span = 200
center = 4390#4130.9-200
npts = 400
qubit_cfg['sigma_selective'] = int(qubit_cfg['sigma_ef'])
expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":1,
          # "probe_length":soccfg.us2cycles(1, gen_ch=0), 
          "qubit_gain":int(qubit_cfg['pi_ef'])
         }
# cfg['relax_delay'] = 20

config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} 
config['relax_delay'] = 20
N = 1
ef_2d = np.zeros([N,npts])
for i in range(N):    
    qspec_ef2d=PulseProbeSpectroscopyProgram(soccfg, config, prePulse_e=True)
    expt_pts, avgi, avgq = qspec_ef2d.acquire(soc,load_pulses=True,progress=True, debug=True)
    

    
    # print(config)
    fig, axes = plt.subplots(2,1,)
    plt.suptitle('ef spectroscopy')
    #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
    #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')

    
    amp = np.abs(avgi[0][0]+1j*avgq[0][0])
    phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=False)  
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    ys = proj
    axes[0].plot(expt_pts, ys,'o-', label='proj')
    axes[1].plot(expt_pts, phase,'o-', label='phase')
    ef_2d[i] =  ys
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_qubit_ef_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    if N>10:
        plt.close()
    

    
X,Y = np.meshgrid(np.arange(N),np.linspace(center-span/2,center+span/2,npts))
X = X * 0.01
Z = np.transpose(ef_2d)
plt.figure()
plt.pcolormesh(X,Y,Z)
plt.xlabel('time (h)')
plt.colorbar()
date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_qubit_ef_2d_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

QA = np.concatenate([X,Y, Z])
fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_ef_2d_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn1, QA)

#%% Time Rabi
if 1: #time rabi
    class LengthRabiProgram(qk.AveragerProgram):
        def initialize(self):
            cfg=self.cfg
    
            # self.declare_gen(ch=cfg["ro_ch"], nqz=1) #Readout
            # self.declare_gen(ch=cfg["qubit_ch"], nqz=2) #Qubit
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
            for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
                self.declare_readout(ch=ch, length=cfg["ro_length"],
                                     freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
            
            f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
            f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
    
            # add qubit and readout pulses to respective channels
    
            # if False:
            #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=0, gain=cfg["qubit_gain"], 
            #                             length=cfg["pulse_length"]*4)
            # else:
            #     self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["pulse_length"], length=cfg["pulse_length"]*4)
            #     self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["qubit_gain"], 
            #                             waveform="qubit")
                
            if cfg['pulse_type'] == 'gaussian':
                 self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["pulse_length"], length=cfg["pulse_length"]*4)
                 self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["qubit_gain"], 
                                          waveform="qubit")
            elif cfg['pulse_type'] == 'square':
               self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["qubit_gain"], 
                                     length=cfg['pulse_length']*4)
    
            self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                     length=cfg["ro_length"])
    
            self.synci(200)
            
        def body(self):
            cfg=self.cfg
            self.pulse(ch=cfg["qubit_ch"])  #play probe pulse
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
    
            #trigger measurement, play measurement pulse, wait for qubit to relax
            self.measure(pulse_ch=cfg["ro_ch"], 
                 adcs=[0],
                 wait=True,
                 syncdelay=self.us2cycles(cfg["relax_delay"]))
    
    start = soccfg.us2cycles(0.0023, gen_ch=hw_cfg['qubit_ch'])
    end = soccfg.us2cycles(2, gen_ch=hw_cfg['qubit_ch'])
    ntps =51
    
    
    expt_cfg={
           "qubit_gain":qubit_cfg['pi_gain'],
            "start":start, "step":max([1,(end-start)//(ntps-1)]),
            "expts":ntps, "reps": 2000, "rounds":1
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]

    # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
    config['qubit_gain'] =30000
    
    # config['relax_delay'] = 100
    
    # config['f_ge'] =4510
    print(config)
        
    results_amp=[]
    results_angle=[]
    results_proj=[]
    for length in tqdm(expt_pts):
        config["pulse_length"]=length
    
        rabi=LengthRabiProgram(soccfg, config)
        avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
        angle = np.angle((avgi[0][0]+1j*avgq[0][0]), deg=True)
        amp = np.abs((avgi[0][0]+1j*avgq[0][0]))
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    
        results_amp.append(amp)
        results_angle.append(angle)
        results_proj.append(proj)
        
    results = results_proj
    plt.figure()
    plt.subplot(111, title="Length Rabi Oscillations", xlabel="Pulse length (ns)",)# ylabel="Phase (deg)")
    plt.plot(soccfg.cycles2us(np.array(expt_pts), gen_ch=2)*1000,results,'o-')
    #plt.ylim([150,180])
    def fit_rabi(x, *p):
        ofs, period, amplitude = p
        est = ofs + amplitude * np.cos(2*np.pi*x /period)
        return est

    ys = np.array(results)
    xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=2)*1000
    params = [ ys.mean(),xs[-1]/1, (ys.max()-ys.min())/2]
    pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
    plt.plot(xs, fit_rabi(xs, *pres), label='sigma={:.10g} ns '.format(pres[1]/2))
    print(pres)
    plt.legend()

    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_time_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([expt_pts,results_amp, results_angle])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)

# %% Power Rabi

if 1:# power rabi # uses sigma


    from single_qubit import Power_Rabi     
    start=0
    end=30000
    npts=100
    

    expt_cfg={
            "start":start, "step":(end-start)//npts, "expts":npts, "reps": 3, 
            "rounds":1000
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['qubit_ch'] = config['qubit2_ch']
    config['sigma'] = soccfg.us2cycles(.1, gen_ch=config['qubit_ch'])
    # config['ro_gain'] = 1000
    config['relax_delay'] = 300
    # config['f_res'] = 8030.6\
    # config['f_ge'] =5244.8
    print(config)
    rabi=Power_Rabi.AmplitudeRabiProgram(soccfg, config)
    x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True)
    
    
    phase = np.angle((avgi[0][0]+1j*avgq[0][0]), deg =True)
    amp = np.abs((avgi[0][0]+1j*avgq[0][0]))
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    
    
    fig, axes = plt.subplots(2,1,figsize=(7,7))
    axes[0].plot(x_pts, amp,'o-')
    axes[1].plot(x_pts, phase,'o-')
    
    xs=x_pts
    ys=amp
    # ys = proj
    # ys = avgi[0][0]
    # ys = phase
    plt.figure()

        # plt.plot(xs, -fit_amprabi(result.params, xs, 0.0))#, label=txt)
    plt.plot(xs, ys, "-o",markersize=4)
    plt.xlabel('amplitude')
    plt.title('Power Rabi qubit freq = %f'%(config['f_ge']))
    plt.show()
    # print(result.params['period'].value//2)
    
    
    # def fit_rabi(x, *p):
    #     ofs, period, amplitude = p
    #     est = ofs + amplitude * np.cos(2*np.pi*x /period)
    #     return est

        
    # params = [ amp.mean(),xs[-1]/0.3, (amp.max()-amp.min())/2]
    # pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
    # plt.plot(xs, fit_rabi(xs, *pres), label='pi_amp={:.10g} , contrast ={:.10g} '.format(pres[1]/2, pres[2]*2), )
    # print(pres)
    # plt.legend()
    
    def rabi_fit(params, x, data):
        '''
    
        parameters:
           ofs
           amp
           period
        '''
    
        cosine = np.cos(2 * np.pi * x / params['period'].value)
       
        est = params['ofs'].value + params['amp'].value * cosine
        return data - est
    #

    if ys[np.argmin(np.abs(xs))] < np.average(ys):
        amp0 = -(np.max(ys) - np.min(ys)) / 2
    else:
        amp0 = (np.max(ys) - np.min(ys)) / 2
    fftys = np.abs(np.fft.fft(ys - np.average(ys)))
    fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
    period0 = 1 / np.abs(fftfs[np.argmax(fftys)]) 
    # period0 = 20000
    params = lmfit.Parameters()
    params.add('ofs', value=np.average(ys))
    params.add('amp', value=amp0)
    

    params.add('period', value=period0, min=0, vary=True)


#    if meas.echotype == ECHO_NONE:
#
#        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
#
#    elif meas.echotype == ECHO_HAHN:
#        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
    result = lmfit.minimize(rabi_fit, params, args=(xs, ys))
#    lmfit.report_fit(params)
#    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
    lmfit.report_fit(result.params)
    # fit_amps.append(result.params['amp'].value)
    plt.plot(xs, -rabi_fit(result.params, xs, 0), label='Fit, pi_amp=%.01f, contrast=%.04f'%(result.params['period'].value/2, result.params['amp'].value*2))
    plt.legend()
    # fig.axes[0].set_ylabel('Intensity [AU]')
    # fig.axes[0].set_xlabel('Time [us]')
    # fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
    
    # bla
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_power_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([expt_pts,amp, phase])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_power_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    
    # qubit_cfg['pi_gain'] = int(result.params['period'].value/2)
    # qubit_cfg['pi2_gain'] = int(result.params['period'].value/4)


# %% Power Rabi (active reset)

if 1:# power rabi


    from single_qubit import Active_Reset_Power_Rabi     
    start=100
    end=30000
    npts=100
    
    # q_freqs = np.linspace(3440,3600,1)
    # q_freqs = np.linspace(213.9,1,1)

    for i in range(1):
        expt_cfg={
                "start":start, "step":(end-start)//npts, "expts":npts, "reps": 2, 
                "rounds":1000
               }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        # config['qubit_ch'] = config['qubit2_ch']
        # config['sigma'] = soccfg.us2cycles(0.01, gen_ch=config['qubit_ch'])
        # config['pi_gain'] = 600
        config['relax_delay'] = 300
        config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
        config['ar_delay'] =3
        # config['f_res'] = 8030.6
        # config['f_ge'] =q_freq
        print(config)
        rabi=Active_Reset_Power_Rabi.AmplitudeRabiProgram(soccfg, config)
        x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True)
        
        
    
        
        phase = np.angle((avgi[0][1]+1j*avgq[0][1]), deg =True)
        amp = np.abs((avgi[0][1]+1j*avgq[0][1]))
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][1]+1j*avgq[0][1] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        fig, axes = plt.subplots(2,1,figsize=(7,7))
        axes[0].plot(x_pts, amp,'o-')
        axes[1].plot(x_pts, phase,'o-')
        
        xs=x_pts
        # ys=amp
        # ys = proj
        ys = avgi[0][1]
        # ys = phase
        plt.figure()

            # plt.plot(xs, -fit_amprabi(result.params, xs, 0.0))#, label=txt)
        plt.plot(xs, ys, "-o",markersize=4)
        plt.xlabel('amplitude')
        plt.title('Power Rabi qubit freq = %f'%(config['f_ge']))
        plt.show()
        # print(result.params['period'].value//2)
        
        
        # def fit_rabi(x, *p):
        #     ofs, period, amplitude = p
        #     est = ofs + amplitude * np.cos(2*np.pi*x /period)
        #     return est
    
            
        # params = [ amp.mean(),xs[-1]/0.3, (amp.max()-amp.min())/2]
        # pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
        # plt.plot(xs, fit_rabi(xs, *pres), label='pi_amp={:.10g} , contrast ={:.10g} '.format(pres[1]/2, pres[2]*2), )
        # print(pres)
        # plt.legend()
        
        def rabi_fit(params, x, data):
            '''
        
            parameters:
               ofs
               amp
               period
            '''
        
            cosine = np.cos(2 * np.pi * x / params['period'].value)
           
            est = params['ofs'].value + params['amp'].value * cosine
            return data - est
        #
    
        if ys[1] < np.average(ys):
            amp0 = -(np.max(ys) - np.min(ys)) / 2
        else:
            amp0 = (np.max(ys) - np.min(ys)) / 2
        fftys = np.abs(np.fft.fft(ys - np.average(ys)))
        fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
        period0 = 1 / np.abs(fftfs[np.argmax(fftys)])    
        params = lmfit.Parameters()
        params.add('ofs', value=np.average(ys))
        params.add('amp', value=amp0)
    
        params.add('period', value=period0, min=0)
    
    
    #    if meas.echotype == ECHO_NONE:
    #
    #        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
    #
    #    elif meas.echotype == ECHO_HAHN:
    #        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
        result = lmfit.minimize(rabi_fit, params, args=(xs[1:], ys[1:]))
    #    lmfit.report_fit(params)
    #    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
        lmfit.report_fit(result.params)
        # fit_amps.append(result.params['amp'].value)
        plt.plot(xs, -rabi_fit(result.params, xs, 0), label='Fit, pi_amp=%.01f, contrast=%.04f'%(result.params['period'].value/2, result.params['amp'].value*2))
        plt.legend()
        # fig.axes[0].set_ylabel('Intensity [AU]')
        # fig.axes[0].set_xlabel('Time [us]')
        # fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        
        # bla
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_power_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_power_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)

        # qubit_cfg['pi_gain'] = int(result.params['period'].value/2)
        # qubit_cfg['pi2_gain'] = int(result.params['period'].value/4)

#%% Power ef Rabi
if 1:# power ef Rabi
    from single_qubit import ef_Rabi
    start=100
    end=5000
    npts=100
    
    expt_cfg={
            "start":start, "step":(end-start)//npts, "expts":npts, 
            "reps": 1,
            # "rounds":1000,
            # "reps": 1000
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    # config['sigma'] = soccfg.us2cycles(0.25, gen_ch=config['qubit_ch'])
    # config['ro_gain'] = config['ro_gain']
    config['relax_delay'] = 400
   #config['f_res']=8030.6
    config['sigma_ef'] = soccfg.us2cycles(0.05, gen_ch=config['qubit_ch'])
    # config['f_ef'] = 2577
    # config['f_probe'] = config['f_ef']
    
    print(config)
    fit_amps = []
    # prePulse_ge = 1
    for prePulse_ge in [True,False]:
    # for prePulse_ge in [False]:
        config['rounds'] = 2000
        if not prePulse_ge:
            config['rounds'] = 1 * config['rounds']
        rabi=ef_Rabi.AmplitudeRabiProgram(soccfg, config, prePulse_ge=prePulse_ge, probe='ef')
        # rabi=AmplitudeRabiProgram(soccfg, config, prePulse_ge=True, probe='ef')
        x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True)
            
            
        fig, axes = plt.subplots(2,1,figsize=(7,7))
            
        phase = np.angle((avgi[0][0]+1j*avgq[0][0]), deg = True)
        amp = np.abs((avgi[0][0]+1j*avgq[0][0]))
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
            
            
        axes[0].plot(x_pts, amp,'o-')
        axes[1].plot(x_pts, phase,'o-')
        
        
        xs=x_pts
        ys=proj
        # ys = avgi[0][0]
            
        plt.figure()
            # plt.plot(xs, -fit_amprabi(result.params, xs, 0.0))#, label=txt)
        plt.plot(xs, ys, "-o",markersize=4)
        plt.xlabel('I')
        plt.title('EF Power Rabi')
        plt.show()
        # print(result.params['period'].value//2)
        
        
        # def fit_rabi(x, *p):
        #     ofs, period, amplitude = p
        #     est = ofs + amplitude * np.cos(2*np.pi*x /period)
        #     return est
    
            
        # params = [ amp.mean(),xs[-1]/0.3, (amp.max()-amp.min())/2]
        # pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
        # plt.plot(xs, fit_rabi(xs, *pres), label='pi_amp={:.10g} , contrast ={:.10g} '.format(pres[1]/2, pres[2]*2), )
        # print(pres)
        # plt.legend()
        
        def rabi_fit(params, x, data):
            '''
        
            parameters:
               ofs
               amp
               period
            '''
        
            cosine = np.cos(2 * np.pi * x / params['period'].value)
           
            est = params['ofs'].value + params['amp'].value * cosine
            return data - est
        #
    
    
        amp0 = -(np.max(ys) - np.min(ys)) / 2
        fftys = np.abs(np.fft.fft(ys - np.average(ys)))
        fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
        period0 = 1 / np.abs(fftfs[np.argmax(fftys)])   
        # period0 = config['pi_ef'] * 2
        params = lmfit.Parameters()
        params.add('ofs', value=np.average(ys))
        params.add('amp', value=amp0)
        if prePulse_ge:
            params.add('period', value=period0, min=0)
            # params.add('period', value=20000, min=0)
        else:            
            params.add('period', value=result.params['period'].value,vary = False)
            # params.add('period', value=20000, min=0)
    
    #    if meas.echotype == ECHO_NONE:
    #
    #        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
    #
    #    elif meas.echotype == ECHO_HAHN:
    #        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
        result = lmfit.minimize(rabi_fit, params, args=(xs, ys))
    #    lmfit.report_fit(params)
    #    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
        lmfit.report_fit(result.params)
        fit_amps.append(result.params['amp'].value)
        plt.plot(xs, -rabi_fit(result.params, xs, 0), label='Fit, pi_amp=%.01f, contrast=%.04f'%(result.params['period'].value/2, result.params['amp'].value*2))
        plt.legend()
        # fig.axes[0].set_ylabel('Intensity [AU]')
        # fig.axes[0].set_xlabel('Time [us]')
        # fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_power_ef_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_power_ef_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)

#%% Power Rabi ef with Active Reset
if 1:# power ef Rabi
    from single_qubit import Active_Reset_ef_Rabi
    start=100
    end=10000
    npts=100
    
    expt_cfg={
            "start":start, "step":(end-start)//npts, "expts":npts, 
            "reps": 1,
            # "rounds":1000,
            # "reps": 1000
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    # config['sigma'] = soccfg.us2cycles(0.25, gen_ch=config['qubit_ch'])
    # config['ro_length'] = 3000
    # config['ro_adc_length'] = config['ro_length']*(20/30)
    config['relax_delay'] = 300
   #config['f_res']=8030.6
    config['sigma_ef'] = soccfg.us2cycles(0.05, gen_ch=config['qubit_ch'])
    config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
    config['ar_delay'] =3
    config['f_ef'] = 3850
    config['f_probe'] = config['f_ef']
    
    print(config)
    fit_amps = []
    # prePulse_ge = 1
    for prePulse_ge in [True]:
    # for prePulse_ge in [False]:
        config['rounds'] = 1000
        if not prePulse_ge:
            config['rounds'] = 3 * config['rounds']
        rabi=Active_Reset_ef_Rabi.AmplitudeRabiProgram(soccfg, config, prePulse_ge=prePulse_ge, probe='ef')
        # rabi=AmplitudeRabiProgram(soccfg, config, prePulse_ge=True, probe='ef')
        x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True)
            
            
        fig, axes = plt.subplots(2,1,figsize=(7,7))
            
        phase = np.angle((avgi[0][1]+1j*avgq[0][1]), deg = True)
        amp = np.abs((avgi[0][1]+1j*avgq[0][1]))
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][1]+1j*avgq[0][1] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
            
            
        axes[0].plot(x_pts, amp,'o-')
        axes[1].plot(x_pts, phase,'o-')
        
        
        xs=x_pts
        # ys=amp
        ys = avgi[0][1]
            
        plt.figure()
            # plt.plot(xs, -fit_amprabi(result.params, xs, 0.0))#, label=txt)
        plt.plot(xs, ys, "-o",markersize=4)
        plt.xlabel('I')
        plt.title('EF Power Rabi')
        plt.show()
        # print(result.params['period'].value//2)
        
        
        # def fit_rabi(x, *p):
        #     ofs, period, amplitude = p
        #     est = ofs + amplitude * np.cos(2*np.pi*x /period)
        #     return est
    
            
        # params = [ amp.mean(),xs[-1]/0.3, (amp.max()-amp.min())/2]
        # pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
        # plt.plot(xs, fit_rabi(xs, *pres), label='pi_amp={:.10g} , contrast ={:.10g} '.format(pres[1]/2, pres[2]*2), )
        # print(pres)
        # plt.legend()
        
        def rabi_fit(params, x, data):
            '''
        
            parameters:
               ofs
               amp
               period
            '''
        
            cosine = np.cos(2 * np.pi * x / params['period'].value)
           
            est = params['ofs'].value + params['amp'].value * cosine
            return data - est
        #
    
    
        amp0 = -(np.max(ys) - np.min(ys)) / 2
        fftys = np.abs(np.fft.fft(ys - np.average(ys)))
        fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
        period0 = 1 / np.abs(fftfs[np.argmax(fftys)])   
        # period0 = config['pi_ef'] * 2
        params = lmfit.Parameters()
        params.add('ofs', value=np.average(ys))
        params.add('amp', value=amp0)
        if prePulse_ge:
            params.add('period', value=period0, min=0)
            # params.add('period', value=20000, min=0)
        else:            
            params.add('period', value=result.params['period'].value,vary = False)
            # params.add('period', value=20000, min=0)
    
    #    if meas.echotype == ECHO_NONE:
    #
    #        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
    #
    #    elif meas.echotype == ECHO_HAHN:
    #        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
        result = lmfit.minimize(rabi_fit, params, args=(xs, ys))
    #    lmfit.report_fit(params)
    #    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
        lmfit.report_fit(result.params)
        fit_amps.append(result.params['amp'].value)
        plt.plot(xs, -rabi_fit(result.params, xs, 0), label='Fit, pi_amp=%.01f, contrast=%.04f'%(result.params['period'].value/2, result.params['amp'].value*2))
        plt.legend()
        # fig.axes[0].set_ylabel('Intensity [AU]')
        # fig.axes[0].set_xlabel('Time [us]')
        # fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_power_ef_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_power_ef_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)


#%% Power fh Rabi
if 1:# power fh Rabi
    from single_qubit import fh_Rabi
    start=100
    end=30000
    npts=100
    
    expt_cfg={
            "start":start, "step":(end-start)//npts, "expts":npts, 
            "reps": 1,
            # "rounds":1000,
            # "reps": 1000
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    # config['sigma'] = soccfg.us2cycles(0.25, gen_ch=config['qubit_ch'])
    # config['ro_gain'] = config['ro_gain']
    config['relax_delay'] = 100
   #config['f_res']=8030.6
    # config['sigma_ef'] = soccfg.us2cycles(0.8, gen_ch=config['qubit_ch'])
    # config['f_ef'] = 2577
    config['f_fh'] =1981
    config['sigma_fh'] = soccfg.us2cycles(0.1, gen_ch=config['qubit_ch'])
    
    print(config)
    fit_amps = []   
    # prePulse_ge = 1
    # for prePulse_ge in [True]:
    for prePulse_ge in [True]:
        config['rounds'] = 3000
        if not prePulse_ge:
            config['rounds'] = 5 * config['rounds']
        rabi=fh_Rabi.AmplitudeRabiProgram(soccfg, config, prePulse_ge=prePulse_ge, probe='ef')
        # rabi=AmplitudeRabiProgram(soccfg, config, prePulse_ge=True, probe='ef')
        x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True)
            
            
        fig, axes = plt.subplots(2,1,figsize=(7,7))
            
        phase = np.angle((avgi[0][0]+1j*avgq[0][0]), deg = True)
        amp = np.abs((avgi[0][0]+1j*avgq[0][0]))
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
            
            
        axes[0].plot(x_pts, amp,'o-')
        axes[1].plot(x_pts, phase,'o-')
        
        
        xs=x_pts
        ys=amp
            
        plt.figure()
            # plt.plot(xs, -fit_amprabi(result.params, xs, 0.0))#, label=txt)
        plt.plot(xs, ys, "-o",markersize=4)
        plt.xlabel('amplitude')
        plt.title('FH Power Rabi, fh freq = %s MHz'%(config['f_fh']))
        plt.show()
        # print(result.params['period'].value//2)
        
        
        # def fit_rabi(x, *p):
        #     ofs, period, amplitude = p
        #     est = ofs + amplitude * np.cos(2*np.pi*x /period)
        #     return est
    
            
        # params = [ amp.mean(),xs[-1]/0.3, (amp.max()-amp.min())/2]
        # pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
        # plt.plot(xs, fit_rabi(xs, *pres), label='pi_amp={:.10g} , contrast ={:.10g} '.format(pres[1]/2, pres[2]*2), )
        # print(pres)
        # plt.legend()
        
        def rabi_fit(params, x, data):
            '''
        
            parameters:
               ofs
               amp
               period
            '''
        
            cosine = np.cos(2 * np.pi * x / params['period'].value)
           
            est = params['ofs'].value + params['amp'].value * cosine
            return data - est
        #
    
    
        amp0 = (np.max(ys) - np.min(ys)) / 2
        fftys = np.abs(np.fft.fft(ys - np.average(ys)))
        fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
        # period0 = 1 / np.abs(fftfs[np.argmax(fftys)])   
        period0 = config['pi_ef'] * 2
        params = lmfit.Parameters()
        params.add('ofs', value=np.average(ys))
        params.add('amp', value=amp0)
        if prePulse_ge:
            params.add('period', value=period0, min=0)
            # params.add('period', value=20000, min=0)
        else:            
            params.add('period', value=result.params['period'].value,vary = False)
            # params.add('period', value=20000, min=0)
    
    #    if meas.echotype == ECHO_NONE:
    #
    #        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
    #
    #    elif meas.echotype == ECHO_HAHN:
    #        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
        result = lmfit.minimize(rabi_fit, params, args=(xs, ys))
    #    lmfit.report_fit(params)
    #    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
        lmfit.report_fit(result.params)
        fit_amps.append(result.params['amp'].value)
        plt.plot(xs, -rabi_fit(result.params, xs, 0), label='Fit, pi_amp=%.01f, contrast=%.04f'%(result.params['period'].value/2, result.params['amp'].value*2))
        plt.legend()
        # fig.axes[0].set_ylabel('Intensity [AU]')
        # fig.axes[0].set_xlabel('Time [us]')
        # fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_power_ef_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_power_ef_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)

#%% ef T2 Ramsey
if 1:# 
    class efRamseyProgram(qk.RAveragerProgram):
        def __init__(self, soccfg, cfg, ):
        
            self.cfg = cfg

            super().__init__(soccfg, self.cfg)
            
        def initialize(self):
            cfg=self.cfg
            
            self.q_rp=self.ch_page(cfg["qubit_ch"])     # get register page for qubit_ch
            self.r_wait = 3
            self.r_phase2 = 4
            self.r_phase=self.sreg(cfg["qubit_ch"], "phase")
            self.regwi(self.q_rp, self.r_wait, self.us2cycles(cfg["start"]))
            self.regwi(self.q_rp, self.r_phase2, 0)
    
            
            self.declare_gen(ch=cfg["ro_ch"], nqz=1) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=1) #Qubit
            for ch in [0]: #configure the readout lengths and downconversion frequencies
                self.declare_readout(ch=ch, length=cfg["ro_length"],
                                     freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
            
            f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
            self.f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
            
          
            self.f_ef = self.freq2reg(cfg["f_ef"], gen_ch=cfg["qubit_ch"])

            self.add_gauss(ch=cfg["qubit_ch"], name="eg_gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi_gain"], 
                                         waveform="eg_gauss4w")
            self.set_pulse_registers(**self.piPulse_eg_kw)
            self.piPulse_half_eg_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi2_gain"], 
                                         waveform="eg_gauss4w")
            self.set_pulse_registers(**self.piPulse_half_eg_kw)    
                  
            self.f_probe = self.f_ef
            self.add_gauss(ch=cfg["qubit_ch"], name="probe_gauss4w", sigma=cfg["sigma_ef"], length=cfg["sigma_ef"]*4)
            self.probePulse_kw = dict(ch=cfg["qubit_ch"], style="arb", freq=self.f_probe, 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi_ef"]//2,
                                         waveform='probe_gauss4w')
    
            self.set_pulse_registers(**self.probePulse_kw)
            
            
    
            # add qubit and readout pulses to respective channels
    #         self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
    #         self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
    #                                  waveform="qubit")
    
    #         self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
    #                                  length=cfg['sigma'])
            self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                     length=cfg["ro_length"])
    
            
            
            
            
            
    #         self.set_pulse_registers(ch=cfg["cool_ch"], style="const", freq=0, phase=0, gain=cfg["cool_gain"], 
    #                                  length=cfg["cool_length"])
            
            self.sync_all(self.us2cycles(500))
        
        def body(self):
            # self.trigger(pins=[0], width=6451)
            # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns

            self.setup_and_pulse(**self.piPulse_eg_kw)
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
    
            self.set_pulse_registers(**self.probePulse_kw)    
            self.regwi(self.q_rp, self.r_phase, 0)
            
            self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
            self.mathi(self.q_rp, self.r_phase, self.r_phase2,"+",0)
            
            self.sync_all()
            self.sync(self.q_rp,self.r_wait)
            
            self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
            self.sync_all(self.us2cycles(0.05))
            
            # self.setup_and_pulse(**self.piPulse_half_eg_kw)
            self.setup_and_pulse(**self.piPulse_eg_kw)
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            #trigger measurement, play measurement pulse, wait for qubit to relax
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))
            
        def update(self):
            self.mathi(self.q_rp, self.r_wait, self.r_wait, '+', self.us2cycles(self.cfg["step"])) # update the time between two π/2 pulses
            self.mathi(self.q_rp, self.r_phase2, self.r_phase2, '+', self.cfg["phase_step"]) # advance the phase of the LO for the second π/2 pulse


expt_cfg={"start": 0, "step": 0.2,
          "phase_step": soccfg.deg2reg(10*360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
         "expts":100,
          "reps": 1, 
          "rounds":400
       }


N =10
ys_save = np.zeros([N, expt_cfg['expts']])
start_time = datetime.now()
fit_params = []
QE=np.zeros(expt_cfg['expts'])
for i in range(N):
    print('#',i)

    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['f_ge'] = config['f_ge']
    
    print(config)
    
    t2p=efRamseyProgram(soccfg, config)
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True, debug=False)
    phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
    amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    # xs=x_pts
    ys=proj
    
    # ys_save[i] = ys
    QE=np.column_stack([QE,ys])
    expt_pts=[soccfg.us2cycles(expt_cfg["start"]) + ii*soccfg.us2cycles(expt_cfg["step"]) for ii in range(expt_cfg["expts"])]
    xs = [soccfg.cycles2us(ii) for ii in expt_pts]
    xs=np.array(xs)
    


    def t2_fit(params, x, data):
        '''
        Exponentially decaying sine fit function: a + b * exp(-c * x) * sin(d * x + e)
    
        parameters:
           ofs
           amp
           tau
           freq
           phi0
        '''
    
        sine = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
        exp = np.exp(-(x / params['tau'].value))
        est = params['ofs'].value + params['amp'].value * exp * sine
        return data - est
    #

    def double_sin_fit(params, x, data):
    #    Double exponentially decaying sine
    #    fit function: of + a1 * exp(-tau1 * x) * sin(f1 * x + phi1) + a2 * exp(-tau2 * x) * cos(f2 * x + phi2)
    
        exp1 = np.exp(-(x / params['tau'].value))
        exp2 = np.exp(-(x / params['tau2'].value))
        sin1 = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
        sin2 = np.sin(2 * np.pi * x * params['freq2'].value + params['phi2'].value)
        est = params['ofs'].value + params['amp'].value * exp1 * sin1 + params['amp2'].value * exp2 * sin2
        return data - est

    double_freq = True
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    ax0.set_title('T2')
    fig.axes[0].plot(xs, ys, 'ks', ms=3, linestyle='-', markerfacecolor='red')

    amp0 = (np.max(ys) - np.min(ys)) / 2
    fftys = np.abs(np.fft.fft(ys - np.average(ys)))
    fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
    f0 = np.abs(fftfs[np.argmax(fftys)])
    print('Delta f estimate: %.03f kHz' % (f0 * 1e6))

    params = lmfit.Parameters()
    params.add('ofs', value=np.average(ys))
    params.add('amp', value=amp0, min=0.001)
    params.add('tau', value=xs[-1], min=0.01, max=2e5)
    params.add('freq', value=f0, min=0)
#    if meas.echotype == ECHO_NONE:
#
#        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
#
#    elif meas.echotype == ECHO_HAHN:
#        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
    if ys[0] < np.average(ys):
        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)
    else:
        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Yingying changed phi0 to checking value of first point
    result = lmfit.minimize(t2_fit, params, args=(xs, ys))
#    lmfit.report_fit(params)
#    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
    lmfit.report_fit(result.params)

    if double_freq == False:
        fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value, result.params['freq'].value*1e3))
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()

    if double_freq == True:

        residues = t2_fit(result.params, xs, ys)
        amp0 = (np.max(residues) - np.min(residues)) / 2
        fftys = np.abs(np.fft.fft(residues - np.average(residues)))
        fftfs = np.fft.fftfreq(len(residues), xs[1]-xs[0])
        f0 = np.abs(fftfs[np.argmax(fftys)])
        # print 'Delta f estimate: %.03f kHz' % (f0 * 1e6)

        params2 = lmfit.Parameters()
        params2.add('ofs', value=amp0)
        params2.add('amp', value=amp0, min=0)
        params2.add('tau', value=xs[-1], min=0.001, max=200000)
        params2.add('freq', value=f0, min=0)
        params2.add('phi0', value=np.pi/2.0, min=-1.2*np.pi, max=1.2*np.pi)
        result = lmfit.minimize(t2_fit, params2, args=(xs, residues))
        lmfit.report_fit(result.params)
#        fig.axes[1].plot(xs/1e3, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value/1000, result.params['freq'].value*1e6))
        fig.axes[1].legend()

        params3 = lmfit.Parameters()
        params3.add('ofs', value=params['ofs'].value)
        params3.add('amp', value=params['amp'].value, min=0, max=params['amp'].value*2)
        params3.add('tau', value=params['tau'].value, min=0.001, max=200000)
        params3.add('freq', value=params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi0', value=params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
        # params3.add('amp2', value=result.params['amp'].value, min=0, max=params['amp'].value*2)
        params3.add('amp2', expr = 'amp')

        params3.add('tau2', value=result.params['tau'].value, min=0.001, max=200000)
        params3.add('freq2', value=result.params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi2', value=result.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)

        result = lmfit.minimize(double_sin_fit, params3, args=(xs,ys))
        lmfit.report_fit(result.params)
        text = 'Fit, tau1=%.03f us, df1=%.03f kHz, amp1=%.03f \nFit, tau2=%.03f us, df2=%.03f kHz, amp2=%.03f'%(
            result.params['tau'].value, result.params['freq'].value*1e3, result.params['amp'].value, 
            result.params['tau'].value, result.params['freq2'].value*1e3, result.params['amp2'].value)
        fig.axes[0].plot(xs, -double_sin_fit(result.params, xs, 0), label=text)
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, double_sin_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()
       # return params3
    fit_params.append(result.params)  
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_ef_T2.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    if N >3:
        plt.close()

end_time = datetime.now()
# end_time1 = datetime.now()
total_time = ((end_time - start_time).seconds + (end_time - start_time).microseconds*1e-6)/3600
print('Duration: {}'.format(end_time - start_time))   
# fre_list=np.array(fre_list)
# QD=QD[:,1:N+2]  
N_vec=np.arange(N)/N*total_time

if N>1:
    plt.figure()
    
    X,Y = np.meshgrid(x_pts, N_vec)
    Z = QE[:,1:N+1].T
    plt.pcolormesh(X,Y,Z, cmap = 'RdBu')
    plt.xlabel('delays')
    plt.ylabel('time (h)')
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_ef_2D.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([X,Y,Z])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_ef_T2.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    print(fn1)
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)


    #saves the value of parameters but not the stderr.
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_ef_T2_params.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    print(fn1)
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, fit_params)


#%% SSR
if 1: #single_shot_read
    from single_qubit import SSR
    
    sweep_list = np.linspace(10000, 15000,1)   
    # sweep_list = np.linspace(48.8, 52.4,1) 
    # sweep_list2 = np.linspace(48, 49.5,1) 
    sweep_list2 = np.linspace(50.5, 51.5,1)   

    SNR_list = []    
    Signal_list = []
    Noise_list = []
    F_list = []
    
    gamp_list = []
    
    

    # set_thres = False
    set_thres = True
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # import mclient
    # twpa_pump = mclient.instruments['twpa_pump']
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            expt_cfg={
            "reps":30000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
            
                   }
            
            # readout_cfg['ro_gain'] = 9000
            # readout_cfg['ro_gain'] = int(sweep_item)
            # readout_cfg['ro_length'] = 2000
            # readout_cfg['ro_adc_length'] = readout_cfg['ro_length']*(20/30)
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = sweep_item2
            # readout_cfg['f_res'] = 52
        
            
            # config['pi_gain'] =0
            config={**hw_cfg,**readout_cfg,**qubit_cfg,** cavity_cfg, **expt_cfg} #combine configs
            # config['f_ge'] = config['f_ef']
            config['relax_delay'] = 300
            # config['sigma_cav'] = 300
            # config['pi_gain_cav'] = 30000
            # config['f_01'] = 3036.72
            # config["ro_phase"] = soccfg.deg2reg(-45*180/np.pi, gen_ch=0)
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True,cavity_pulse = False)
            di0, dq0= ssp.acquire(soc, load_pulses=True,progress=True)

            

            if len(sweep_list2)>2 or len(sweep_list)>2:
                title = f'sweep 1 = {sweep_item}, sweep 2 = {sweep_item2}'
            else:
                title = None   
            
            fid, threshold, angle, g_rotate, e_rotate = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0)),
                                                title = title, set_thres = set_thres)
                                                # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
            
            if len(sweep_list)*len(sweep_list2)>2:                
                plt.close('all')

            if set_thres is False:
                g_average = np.average(di0[0]) + 1j * np.average(dq0[0])
                e_average = np.average(di0[1]) + 1j * np.average(dq0[1])
                print(f'g_average = {np.average(di0[0]) + 1j * np.average(dq0[0])}')
                print(f'e_average = {np.average(di0[1]) + 1j * np.average(dq0[1])}')
                
                
            else:
                g_average = g_rotate
                e_average = e_rotate    
                print(f'g_average = {g_rotate}')
                print(f'e_average = {e_rotate}')
                print(f'"ro_phase" : {soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)}')
            print('g amp :',np.abs(g_rotate))
            print('e amp :',np.abs(e_rotate))
            print('fidelity :', fid)
            print('angle :', angle)
            print('threshold:',threshold)
            F_list.append(fid)
            gamp_list.append(np.abs(g_rotate))

            if set_thres:
                readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
                readout_cfg["threshold"]=threshold
                config["threshold"]=threshold
            # if len(sweep_list) * len(sweep_list2) > 2:
            #     plt.close()
                

    F_list = np.asarray(F_list)
    gamp_list = np.asarray(gamp_list)
    SNR_list = np.asarray(SNR_list)
    if len(sweep_list2)==1 and len(sweep_list)>2:
        plt.figure()
        # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # plt.plot(sweep_list,Noise_list, label = 'Noise')
        # plt.plot(sweep_list,SNR_list, label = 'SNR')
        plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('twpa_pump power')
        plt.legend()
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_sweep_fidelity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)

        plt.figure()
        # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # plt.plot(sweep_list,Noise_list, label = 'Noise')
        # plt.plot(sweep_list,SNR_list, label = 'SNR')
        plt.plot(sweep_list,gamp_list, label = 'g blob amp')
        # plt.xlabel('twpa_pump power')
        plt.legend()
        plt.tight_layout()
 
    if len(sweep_list)==1 and len(sweep_list2)>2:
        plt.figure()
        # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # plt.plot(sweep_list,Noise_list, label = 'Noise')
        # plt.plot(sweep_list,SNR_list, label = 'SNR')
        plt.plot(sweep_list2,F_list, label = 'fidelity')
        # plt.xlabel('twpa_pump power')
        plt.legend()
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_sweep_fidelity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
            kwargs = dict()
        plt.savefig(fn, **kwargs)
           
        plt.figure()
        # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # plt.plot(sweep_list,Noise_list, label = 'Noise')
        # plt.plot(sweep_list,SNR_list, label = 'SNR')
        plt.plot(sweep_list2,gamp_list, label = 'g blob amp')
        # plt.xlabel('twpa_pump power')
        plt.legend()
        plt.tight_layout()    
 
    
    if len(sweep_list2)>2 and len(sweep_list)>2:
        plt.figure()
        # plt.subplot(211)
        # # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # # plt.plot(sweep_list,Noise_list, label = 'Noise')
        X,Y = np.meshgrid(sweep_list2,sweep_list)
        plt.figure()
        # plt.title('SNR')
        # plt.pcolormesh(X,Y,SNR_list.reshape(len(sweep_list),len(sweep_list2)))
        # plt.colorbar()
        # plt.subplot(212)
        plt.title('fidelity')
        plt.pcolormesh(X,Y,F_list.reshape(len(sweep_list),len(sweep_list2)),)
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        plt.xlabel('pump_freq')
        plt.ylabel('pump_power')
        plt.legend()
        plt.tight_layout()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_sweep_fidelity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.figure()

        X,Y = np.meshgrid(sweep_list2,sweep_list)

        plt.title('g amp')
        plt.pcolormesh(X,Y,gamp_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        plt.xlabel('pump_freq')
        plt.ylabel('pump_power')
        plt.legend()
        plt.tight_layout()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_sweep_g_amp.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)

#%% SSR with g only 

# for high thermal population, try to set threshold automatically with out finding qubit yet
if 1: #single_shot_read
    from single_qubit import SSR
    
    sweep_list = np.linspace(10000, 15000,1)   
    # sweep_list = np.linspace(48.8, 52.4,1) 
    # sweep_list2 = np.linspace(48, 49.5,1) 
    sweep_list2 = np.linspace(50.5, 51.5,1)   

    SNR_list = []    
    Signal_list = []
    Noise_list = []
    F_list = []
    
    gamp_list = []
    
    

    # set_thres = False
    set_thres = True
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # import mclient
    # twpa_pump = mclient.instruments['twpa_pump']
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            expt_cfg={
            "reps":30000, "expts":1, "start": 0, "step": qubit_cfg["pi_gain"],
            
                   }
            
            # readout_cfg['ro_gain'] = 9000
            # readout_cfg['ro_gain'] = int(sweep_item)
            # readout_cfg['ro_length'] = 2000
            # readout_cfg['ro_adc_length'] = readout_cfg['ro_length']*(20/30)
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = sweep_item2
            # readout_cfg['f_res'] = 52
        
            
            # config['pi_gain'] =0
            config={**hw_cfg,**readout_cfg,**qubit_cfg,** cavity_cfg, **expt_cfg} #combine configs
            # config['f_ge'] = config['f_ef']
            config['relax_delay'] = 300
            # config['sigma_cav'] = 300
            # config['pi_gain_cav'] = 30000
            # config['f_01'] = 3036.72
            # config["ro_phase"] = soccfg.deg2reg(-45*180/np.pi, gen_ch=0)
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True,cavity_pulse = False)
            di0, dq0= ssp.acquire(soc, load_pulses=True,progress=True)

            

            if len(sweep_list2)>2 or len(sweep_list)>2:
                title = f'sweep 1 = {sweep_item}, sweep 2 = {sweep_item2}'
            else:
                title = None   
            
            threshold, angle, g_rotate = hist_g(data=[di0[0], dq0[0]],  plot=True, ran=np.max(abs(di0)),
                                                title = title, set_thres = set_thres)
                                                # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
            
            if len(sweep_list)*len(sweep_list2)>2:                
                plt.close('all')

            if set_thres is False:
                g_average = np.average(di0[0]) + 1j * np.average(dq0[0])
                # e_average = np.average(di0[1]) + 1j * np.average(dq0[1])
                print(f'g_average = {np.average(di0[0]) + 1j * np.average(dq0[0])}')
                # print(f'e_average = {np.average(di0[1]) + 1j * np.average(dq0[1])}')
                
                
            else:
                g_average = g_rotate
                # e_average = e_rotate    
                print(f'g_average = {g_rotate}')
                # print(f'e_average = {e_rotate}')
                print(f'"ro_phase" : {soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)}')
            print('g amp :',np.abs(g_rotate))
            # print('e amp :',np.abs(e_rotate))
            # print('fidelity :', fid)
            print('angle :', angle)
            print('threshold:',threshold)
            F_list.append(fid)
            gamp_list.append(np.abs(g_rotate))

            if set_thres:
                readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
                readout_cfg["threshold"]=threshold
                config["threshold"]=threshold
            # if len(sweep_list) * len(sweep_list2) > 2:
            #     plt.close()
                


#%% SSR_reset_test
if 1: #single_shot_read
    from single_qubit import SSR_reset_test
    
    # sweep_list2 = np.linspace(6.85e9, 6.87e9,1)   
    sweep_list = np.linspace(10, 10,1) 
    sweep_list2 = np.linspace(10000, 32000,1)   

    F_list = []
    F_reset_list = []
    
    gamp_list = []
    
    # set_thres = False
    set_thres = False
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # twpa_pump = instruments['twpa_pump']
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            expt_cfg={
            "reps":10000, 'readouts_per_experiment':3
            
                   }
            
            
            # readout_cfg['ro_gain'] = int(sweep_item2)
            readout_cfg['ro_length'] = 3000
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = 49.8
            
            
            # config['ro_gain'] = int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            config['relax_delay'] = 400
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR_reset_test.SingleShotProgram(soccfg, config,prePulse_ge=True)
            di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True, debug=False, readouts_per_experiment=config['readouts_per_experiment'])

            
            ssp.analyze(di0,dq0)

            fid, fid_reset, threshold, angle, g_rotate, e_rotate, g_reset_rotate = hist_reset(data=[di0[0], dq0[0], di0[1], dq0[1], di0[2], dq0[2]],  plot=True, ran=np.max(abs(di0)),
                                                title = None)
                                                # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
            
            if len(sweep_list)*len(sweep_list2)>2:                
                plt.close('all')

            if set_thres is False:
                g_average = np.average(di0[0]) + 1j * np.average(dq0[0])
                e_average = np.average(di0[1]) + 1j * np.average(dq0[1])
                g_after_reset_average = np.average(di0[2]) + 1j * np.average(dq0[2])
                print(f'g_average = {np.average(di0[0]) + 1j * np.average(dq0[0])}')
                print(f'e_average = {np.average(di0[1]) + 1j * np.average(dq0[1])}')
                print(f'g_after_reset_average = {np.average(di0[2]) + 1j * np.average(dq0[2])}')
                
                
            else:
                g_average = g_rotate
                e_average = e_rotate    
                print(f'g_average = {g_rotate}')
                print(f'e_average = {e_rotate}')
                print(f'g_after_reset_average = {g_reset_rotate}')
                print(f'"ro_phase" : {soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)}')
            print('g amp :',np.abs(g_rotate))
            print('fidelity :', fid)
            print('Reset fidelity :', fid_reset)
            print('angle :', angle)
            print('threshold:',threshold)
            F_list.append(fid)
            F_reset_list.append(fid_reset)
            gamp_list.append(np.abs(g_rotate))

            if set_thres:
                readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
                readout_cfg["threshold"]=threshold
            # if len(sweep_list) * len(sweep_list2) > 2:
            #     plt.close()
                

    F_list = np.asarray(F_list)
    F_reset_list = np.asarray(F_reset_list)
    gamp_list = np.asarray(gamp_list)
    if len(sweep_list)==1 and len(sweep_list2)>2:
        plt.figure()
        # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # plt.plot(sweep_list,Noise_list, label = 'Noise')
        # plt.plot(sweep_list,SNR_list, label = 'SNR')
        plt.plot(sweep_list2,F_list, label = 'fidelity')
        plt.plot(sweep_list2,F_reset_list, label = 'Reset fidelity')
        plt.xlabel('Ro gain')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_sweep_fidelity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        

        plt.figure()
        # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # plt.plot(sweep_list,Noise_list, label = 'Noise')
        # plt.plot(sweep_list,SNR_list, label = 'SNR')
        plt.plot(sweep_list2,gamp_list, label = 'g blob amp')
        plt.xlabel('twpa_pump power')
        plt.legend()
        
    if len(sweep_list2)>2 and len(sweep_list)>2:
        plt.figure()
        # plt.subplot(211)
        # # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # # plt.plot(sweep_list,Noise_list, label = 'Noise')
        X,Y = np.meshgrid(sweep_list2,sweep_list)
        # plt.title('SNR')
        # plt.pcolormesh(X,Y,SNR_list.reshape(len(sweep_list),len(sweep_list2)))
        # plt.colorbar()
        # plt.subplot(212)
        plt.title('fidelity')
        plt.pcolormesh(X,Y,F_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        plt.xlabel('pump_freq')
        plt.ylabel('pump_power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_sweep_fidelity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.figure()

        X,Y = np.meshgrid(sweep_list2,sweep_list)

        plt.title('g amp')
        plt.pcolormesh(X,Y,gamp_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        plt.xlabel('pump_freq')
        plt.ylabel('pump_power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_sweep_g_amp.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)

#%% SSR and active reset test
if 1: #single_shot_read
    from single_qubit import SSR
            
    class ActiveResetProgram(qk.RAveragerProgram):        
        def initialize(self):
            cfg=self.cfg
            # print(cfg)
            
            self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
            self.r_gain=self.sreg(cfg["qubit_ch"], "gain")   # get frequency register for qubit_ch  
            self.r_gain2=4
            self.regwi(self.q_rp, self.r_gain2, cfg["start"])        
    
            self.r_thresh = 6
            self.regwi(0,self.r_thresh,cfg["reset_threshold"])
            
            self.declare_gen(ch=cfg["ro_ch"], nqz=1) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=2) #Qubit
            for ch in [0]: #configure the readout lengths and downconversion frequencies
                self.declare_readout(ch=ch, length=cfg["ro_length"],
                                      freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
            
            f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"],ro_ch=0) # conver f_res to dac register value
            f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
    
            # add qubit and readout pulses to respective channels
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
                                      waveform="qubit")
            self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                      length=cfg["ro_length"])        
            # self.number = 8
            # self.regwi(0,self.number,cfg["number"])
            # self.n_reset = 9
            # self.regwi(0,self.n_reset, cfg['n_reset'])
            self.sync_all(self.us2cycles(500))
            
            
    
    
        
        def body(self):
            self.mathi(self.q_rp,self.r_gain,self.r_gain2,"+",0)
            
            self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
            self.sync_all(self.us2cycles(0.05))
            
    
            
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  wait = True,
                  adc_trig_offset=self.cfg["adc_trig_offset"])
            
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            # self.wait_all(200)
            for ireset in range(self.cfg['readouts_per_experiment']-1):
                self.read(0,0,"lower",2)
                self.read(0,0,"upper",3)
        
                
                self.condj(0,2,'<',self.r_thresh,'after_reset%s'%(ireset))  # when the conditional statement is False, play the pulse below, otherwise skip it
                # self.sync_all(2000)
        
                self.regwi(self.q_rp, self.r_gain, self.cfg["pi_gain"])  #pi pulse qubit
                # self.mathi(0,self.n_reset, self.n_reset, "+", 1)
                self.pulse(ch=self.cfg["qubit_ch"])
                # self.sync_all(self.us2cycles(0.05))
                # self.pulse(ch=self.cfg["qubit_ch"])
                self.label('after_reset%s'%(ireset))
              
        
                
                self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
                # self.memwi(0,self.n_reset,123)
                #trigger measurement, play measurement pulse, wait for qubit to relax
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                      adcs=[0],
                      adc_trig_offset=self.cfg["adc_trig_offset"])
                
                self.wait_all(200) # pause until 200 clocks past the end of the readout window
                self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            
    
        def update(self):
            self.mathi(self.q_rp, self.r_gain2, self.r_gain2, '+', self.cfg["step"]) # update gain
    
    # sweep_list2 = np.linspace(6.85e9, 6.87e9,1)   
    sweep_list = np.linspace(5000,9000,1) 
    sweep_list2 = np.linspace(51.6, 52,1)   

    SNR_list = []    
    Signal_list = []
    Noise_list = []
    F_list = []
    gamp_list = []
    
    reset_rate_list = []
    
    set_thres = True
    # set_thres = True
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # twpa_pump = instruments['twpa_pump']
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            if len(sweep_list)*len(sweep_list2)>2:                
                plt.close('all')
            expt_cfg={
            "reps":30000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
            
                   }
            
            
            readout_cfg['ro_gain'] = int(sweep_item)
            # readout_cfg['ro_length'] = 3000
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            readout_cfg['f_res'] = sweep_item2
            
            
            # config['ro_gain'] = int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            config['relax_delay'] = 150
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True)
            di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True, debug=False)

            

            
            fid, threshold, angle, g_rotate, e_rotate = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0)),
                                                title = None)
                                                # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
            
            if len(sweep_list)*len(sweep_list2)>10:                
                plt.close()
                
            if set_thres is False:
                g_average = np.average(di0[0]) + 1j * np.average(dq0[0])
                e_average = np.average(di0[1]) + 1j * np.average(dq0[1])
                print(f'g_average = {np.average(di0[0]) + 1j * np.average(dq0[0])}')
                print(f'e_average = {np.average(di0[1]) + 1j * np.average(dq0[1])}')
                
                
            else:
                g_average = g_rotate
                e_average = e_rotate    
                print(f'g_average = {g_rotate}')
                print(f'e_average = {e_rotate}')
                print(f'"ro_phase" : {soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)}')
            print('g amp :',np.abs(g_rotate))
            print('fidelity :', fid)
            print('angle :', angle)
            print('threshold:',threshold)
            F_list.append(fid)
            gamp_list.append(np.abs(g_rotate))

            if set_thres:
                readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
                readout_cfg["threshold"]=threshold
                
                
            expt_cfg={
                    "start":qubit_cfg['pi_gain'],
                    # "start":0,
                    "step":0, "expts":3000, "reps": 1, 'n_reset' : 0, 
                    }
                            
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
            config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # config['ro_gain'] = 2500
            config['ar_delay'] =10
            config['readouts_per_experiment'] = 2
            # config["ro_phase"]=soccfg.deg2reg(ro_phase*180/np.pi, gen_ch=0)
            # config['pi_gain'] = 3000
            print(config)
            areset=ActiveResetProgram(soccfg, config)
            
            expt_pts,avgi,avgq = areset.acquire(soc, readouts_per_experiment=config['readouts_per_experiment'], 
                                                save_experiments=None, load_pulses=True, progress=True)
                    
           
            plt.figure(figsize = (5,10))
            plt.subplot(211,title="Active Reset", xlabel="I", ylabel="Q")
            plt.axvline(config["threshold"])
            plt.scatter(avgi[0][0],avgq[0][0], label="pre-reset")
            for ireset in range(config['readouts_per_experiment']-1):
                plt.scatter(avgi[0][ireset + 1],avgq[0][ireset + 1], label="post-reset %s"%(ireset + 1))
            # plt.scatter(avgi[0][2],avgq[0][2], label="post-reset2")
            plt.legend()
            
            plt.subplot(212)
            numbins = 50
            xlims = [np.min(avgi),np.max(avgi)]
            plt.axvline(config["threshold"])
            plt.hist(avgi[0][0], bins=numbins, range = xlims,  label='pre_reset', alpha=0.5)
            for ireset in range(config['readouts_per_experiment']-1):
                plt.hist(avgi[0][ireset + 1], bins=numbins, range = xlims, label="post-reset %s"%(ireset + 1), alpha=0.5)
               
                reset_error_prob = np.sum(avgi[0][ireset + 1] < config["threshold"] )/len(avgi[0][ireset + 1])
                print('reset_rate: %.3f'%(reset_error_prob))
                reset_rate_list.append(reset_error_prob)
            # plt.hist(avgi[0][2], bins=numbins, range = xlims, label='post_reset2', alpha=0.5)
            
            plt.xlabel('I(a.u.)')    
            
            
            plt.legend()
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_active_reset_histogram.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs) 

            
            if config['reps'] == 1:
                
                plt.figure()
                xp = avgi[0][0]
                
                plt.subplot(111,title="Active Reset", xlabel="I", ylabel="Q")
                plt.scatter(avgi[0][0][xp>config["threshold"]],avgq[0][0][xp>config["threshold"]],s =8, label="pre-reset")
                plt.scatter(avgi[0][1][xp>config["threshold"]],avgq[0][1][xp>config["threshold"]],s =8, label="post-reset")
                
                plt.scatter(avgi[0][0][xp<config["threshold"]],avgq[0][0][xp<config["threshold"]],s =8, label="pre-reset")
                plt.scatter(avgi[0][1][xp<config["threshold"]],avgq[0][1][xp<config["threshold"]],s =8, label="post-reset")
                plt.legend()
                # date = time.localtime()
                # fn = os.path.join(r'C:\_Data', 'images/%s_active_reset_scatter.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                # fdir = os.path.split(fn)[0]
                # if not os.path.isdir(fdir):
                #     os.makedirs(fdir)
                # kwargs = dict()
                # plt.savefig(fn, **kwargs)                
                
           
    F_list = np.asarray(F_list)
    reset_rate_list = np.array(reset_rate_list)
    gamp_list = np.asarray(gamp_list)
    if len(sweep_list2)==1 and len(sweep_list)>2:
        plt.figure()
        # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # plt.plot(sweep_list,Noise_list, label = 'Noise')
        # plt.plot(sweep_list,SNR_list, label = 'SNR')
        plt.plot(sweep_list,F_list, label = 'ro fidelity')
        plt.plot(sweep_list,reset_rate_list, label = 'reset_rate_list')
        # plt.xlabel('twpa_pump power')
        plt.legend()
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_ro fidelity_and_reset.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)      

        plt.figure()
        # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # plt.plot(sweep_list,Noise_list, label = 'Noise')
        # plt.plot(sweep_list,SNR_list, label = 'SNR')
        plt.plot(sweep_list,gamp_list, label = 'g blob amp')
        # plt.xlabel('twpa_pump power')
        plt.legend()
        
        # plt.figure()
        # # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # # plt.plot(sweep_list,Noise_list, label = 'Noise')
        # # plt.plot(sweep_list,SNR_list, label = 'SNR')
        # plt.plot(sweep_list,reset_rate_list, label = 'reset_rate_list')
        # # plt.xlabel('twpa_pump power')
        # plt.legend()
        
    if len(sweep_list2)>2 and len(sweep_list)>2:
        plt.figure()
        # plt.subplot(211)
        # # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # # plt.plot(sweep_list,Noise_list, label = 'Noise')
        X,Y = np.meshgrid(sweep_list2,sweep_list)
        # plt.title('SNR')
        # plt.pcolormesh(X,Y,SNR_list.reshape(len(sweep_list),len(sweep_list2)))
        # plt.colorbar()
        # plt.subplot(212)
        plt.title('fidelity')
        plt.pcolormesh(X,Y,F_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        plt.xlabel('pump_freq')
        plt.ylabel('pump_power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_sweep_fidelity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.figure()

        X,Y = np.meshgrid(sweep_list2,sweep_list)

        plt.title('g amp')
        plt.pcolormesh(X,Y,gamp_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        plt.xlabel('pump_freq')
        plt.ylabel('pump_power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_sweep_g_amp.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)



#%% SSR with active reset
if 1: #single_shot_read
    class SingleShotProgram(qk.RAveragerProgram):
        def __init__(self, soccfg, cfg,  prePulse_ge=False):
        
            self.cfg = cfg
            self.prePulse_ge = prePulse_ge
            super().__init__(soccfg, self.cfg)
        def initialize(self):
            cfg=self.cfg
            self.r_thresh = 6
            self.regwi(0,self.r_thresh,cfg["reset_threshold"])            
 
            self.declare_gen(ch=cfg["ro_ch"], nqz=1) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=1) #Qubit
            for ch in [0,1]: #configure the readout lengths and downconversion frequencies
                self.declare_readout(ch=ch, length=cfg["ro_length"],
                                     freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
            print(self.prePulse_ge)

            
            self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
            self.r_gain=self.sreg(cfg["qubit_ch"], "gain")   # get frequency register for qubit_ch    
            self.r_gain2=4
            self.regwi(self.q_rp, self.r_gain2, cfg["start"])   
            
            f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
            f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
            
            # add qubit and readout pulses to respective channels
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
                                     waveform="qubit")
            self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                     length=cfg["ro_length"])
    
            self.sync_all(self.us2cycles(500))
        
        def body(self):
            self.mathi(self.q_rp, self.r_gain, self.r_gain2, '+', 0)
            self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
    
            #trigger measurement, play measurement pulse, wait for qubit to relax
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 # wait=True,
                 # syncdelay=self.us2cycles(self.cfg["relax_delay"])
                 )
            
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg["ar_delay"]))
            # self.wait_all(200)
            self.read(0,0,"lower",2)
            self.read(0,0,"upper",3)

            
            self.condj(0,2,'<',self.r_thresh,'after_reset')  # when the conditional statement is False, play the pulse below, otherwise skip it
            # self.sync_all(2000)

            self.regwi(self.q_rp, self.r_gain, self.cfg["pi_gain"])  #pi pulse qubit
            # self.mathi(0,self.n_reset, self.n_reset, "+", 1)
            self.pulse(ch=self.cfg["qubit_ch"])
            # self.sync_all(self.us2cycles(0.05))
            # self.pulse(ch=self.cfg["qubit_ch"])
            self.label('after_reset')
          

            
            # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            # # self.memwi(0,self.n_reset,123)
            # #trigger measurement, play measurement pulse, wait for qubit to relax
            # self.measure(pulse_ch=self.cfg["ro_ch"], 
            #       adcs=[0],
            #       adc_trig_offset=self.cfg["adc_trig_offset"],
            #       wait=True, 
            #       # syncdelay=self.us2cycles(self.cfg["relax_delay"])
            #       syncdelay=self.us2cycles(10)
            #       )
        
        def update(self):
            self.mathi(self.q_rp, self.r_gain2, self.r_gain2, '+', self.cfg["step"]) # update frequency list index
            
        def acquire(self,soc, load_pulses=True, progress=False, debug=False):
            super().acquire(soc, load_pulses=load_pulses, progress=progress)
            return self.collect_shots()
            
        def collect_shots(self):
            shots_i0=self.di_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
            shots_q0=self.dq_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']

            # shots_i1=self.di_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
            # shots_q1=self.dq_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
            # # shots_i0=self.di_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
            # shots_q0=self.dq_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
            # print(np.shape(self.di_buf))
            # print(self.di_buf)
            # shots_i1=[0]
            # shots_q1=[0]
            return shots_i0,shots_q0
            
        def analyze(self, shots_i, shots_q):
            plt.subplot(111, xlabel='I', ylabel='Q', title='Single Shot Histogram')
            plt.plot(shots_i[0],shots_q[0],'.',label='g')
            plt.plot(shots_i[1],shots_q[1],'.',label='e')
            plt.legend()
            plt.gca().set_aspect('equal', 'datalim')
            

    
    # sweep_list2 = np.linspace(6.85e9, 6.87e9,1)   
    sweep_list = np.linspace(-10, 10,1) 
    sweep_list2 = np.linspace(6.8e9, 7.1e9,1)   

    SNR_list = []    
    Signal_list = []
    Noise_list = []
    F_list = []
    gamp_list = []
    
    # set_thres = False
    set_thres = True
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # twpa_pump = instruments['twpa_pump']
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            expt_cfg={
            "reps":3000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
            
                   }
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            config['ar_delay'] = 5 # us
            config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # config['f_res'] = 49.91
            
            # # config['ro_gain'] = int(sweep_item2)
            # config['ro_gain'] = 2500
            # config['ro_length'] = 3000
            # if set_thres:
                # config["ro_phase"] = 0
            print(config)
            ssp=SingleShotProgram(soccfg, config,prePulse_ge=True)
            di0, dq0= ssp.acquire(soc, load_pulses=True,progress=True)

            

            
            fid, threshold, angle, g_rotate, e_rotate = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0)),
                                                title = None)
                                                # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
            
            if len(sweep_list)*len(sweep_list2)>10:                
                plt.close()
                
            if set_thres is False:
                g_average = np.average(di0[0]) + 1j * np.average(dq0[0])
                e_average = np.average(di0[1]) + 1j * np.average(dq0[1])
                print(f'g_average = {np.average(di0[0]) + 1j * np.average(dq0[0])}')
                print(f'e_average = {np.average(di0[1]) + 1j * np.average(dq0[1])}')
                
            else:
                g_average = g_rotate
                e_average = e_rotate               
            print('g amp :',np.abs(g_rotate))
            print('fidelity :', fid)
            print('angle :', angle)
            print('threshold:',threshold)
            F_list.append(fid)
            gamp_list.append(np.abs(g_rotate))

            if set_thres:
                readout_cfg["ro_phase"]=readout_cfg["ro_phase"] + soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
                readout_cfg["threshold"]=threshold
            

    F_list = np.asarray(F_list)
    gamp_list = np.asarray(gamp_list)
    if len(sweep_list2)==1 and len(sweep_list)>2:
        plt.figure()
        # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # plt.plot(sweep_list,Noise_list, label = 'Noise')
        # plt.plot(sweep_list,SNR_list, label = 'SNR')
        plt.plot(sweep_list,F_list, label = 'fidelity')
        plt.xlabel('twpa_pump power')
        plt.legend()

        plt.figure()
        # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # plt.plot(sweep_list,Noise_list, label = 'Noise')
        # plt.plot(sweep_list,SNR_list, label = 'SNR')
        plt.plot(sweep_list,gamp_list, label = 'g blob amp')
        plt.xlabel('twpa_pump power')
        plt.legend()
        
    if len(sweep_list2)>2 and len(sweep_list)>2:
        plt.figure()
        # plt.subplot(211)
        # # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # # plt.plot(sweep_list,Noise_list, label = 'Noise')
        X,Y = np.meshgrid(sweep_list2,sweep_list)
        # plt.title('SNR')
        # plt.pcolormesh(X,Y,SNR_list.reshape(len(sweep_list),len(sweep_list2)))
        # plt.colorbar()
        # plt.subplot(212)
        plt.title('fidelity')
        plt.pcolormesh(X,Y,F_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        plt.xlabel('pump_freq')
        plt.ylabel('pump_power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_sweep_fidelity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.figure()

        X,Y = np.meshgrid(sweep_list2,sweep_list)

        plt.title('g amp')
        plt.pcolormesh(X,Y,gamp_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        plt.xlabel('pump_freq')
        plt.ylabel('pump_power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_sweep_g_amp.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)

        
#%% T1



from single_qubit import T1,T1_active_reset

N = 100
T1_list = []
for irun in range(N):
    
    expt_cfg={ "start":0.01, "step":2, "expts":100, "reps": 1,
        "relax_delay":10,"rounds": 2000
        }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    AR = True
    
    
    print(config)
    
    if AR:
        config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
        config['ar_delay'] =3
        
    # cfg['ro_gain'] = 2000
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    if AR:
        t1p=T1_active_reset.T1Program(soccfg, config)
        ro_index = 1
    else:
        t1p=T1.T1Program(soccfg, config)
        ro_index = 0
        
    
    
    # t2p=T2Ramsey.RamseyProgram(soccfg, config)
    x_pts, avgi, avgq= t1p.acquire(soc, load_pulses=True,progress=True)
    phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg =True)
    amp = np.abs((avgi[0][ro_index]+1j*avgq[0][ro_index]))    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    # xs=x_pts
    ys=proj
    if AR:
        ys = avgi[0][ro_index]
        
    def fit_T1(x, *p):
        ofs, tau, amplitude = p
        est = ofs + amplitude *np.exp(-x/tau)
        return est
    
    
    xs=x_pts
    # ys=amp

    # ys = phase
    
        
    params = [ys.mean(),xs[-1]/4, (ys.max()-ys.min())]
    pres, pcov = sciopt.curve_fit(fit_T1, xs, ys, params)
    # plt.plot(xs, fit_T1(xs, *pres), label='pi_amp={:.10g} MHz'.format(pres[1]/2))
    print(pres)
    plt.legend()   
    
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    # plt.subplot(211)
    # plt.plot(xs, -exp_decay(result.params, xs, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result.params['tau'].value, result.params['tau'].stderr))
    ax0.legend(loc=0)
    ax0.plot(xs, ys, "-o",markersize=6)
    ax0.plot(xs, fit_T1(xs, *pres), label='T1={:.10g} us'.format(pres[1]))
    ax0.set_xlabel('delay (us) ')
    ax0.set_ylabel('Amps')
    ax0.set_title('T1')
    ax0.legend()


    # params = [ phase.mean(), xs2[-1]/2, -(phase.max()-phase.min())]
    # pres, pcov = sciopt.curve_fit(fit_T1, xs2, ys2, params)
    # print(pres)
    # plt.legend() 
    
    # plt.subplot(212)
    # plt.plot(xs2, -exp_decay(result2.params, xs2, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result2.params['tau'].value, result2.params['tau'].stderr))
    # plt.legend(loc=0)
    # plt.plot(xs2, ys2, "-o",markersize=6)
    # plt.plot(xs, fit_T1(xs2, *pres),label='T1={:.10g} us'.format(pres[1]))
    # plt.xlabel('delay (us) ')
    # plt.ylabel('Phase')
    # plt.show()
    # plt.legend()
    ax1.plot(xs, ys -fit_T1(xs, *pres) , marker='s')
    
    T1_list.append(pres[1])
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T1.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T1.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    if irun > 1:
        plt.close()
if N > 2:
    plt.figure()
    plt.plot(T1_list,marker = 'o', label = 'T1')
    plt.legend()
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T1_repeat.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)


#%% FT1



from single_qubit import FT1
from single_qubit import FT1_active_reset

N = 1
T1_list = []
for irun in range(N):
    
    expt_cfg={ "start":0, "step":.15, "expts":100, "reps": 1,
        "relax_delay":40,"rounds": 10000
        }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    AR = True
    
    print(config)
    
    if AR:
        config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
        config['ar_delay'] =3
        
    # cfg['ro_gain'] = 2000
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    if AR:
        t1p=FT1_active_reset.FT1Program(soccfg, config)
        ro_index = 1
    else:
        t1p=FT1.FT1Program(soccfg, config)
        ro_index = 0
        
    
    
    # t2p=T2Ramsey.RamseyProgram(soccfg, config)
    x_pts, avgi, avgq= t1p.acquire(soc, load_pulses=True,progress=True)
    phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg =True)
    amp = np.abs((avgi[0][ro_index]+1j*avgq[0][ro_index]))    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    xs=x_pts
    # ys=avgi[0][ro_index]
    ys = amp
    if AR:
        ys = avgi[0][ro_index]
        
    def fit_T1(x, *p):
        ofs, tau, amplitude = p
        est = ofs + amplitude *np.exp(-x/tau)
        return est
    
    
    # xs=x_pts
    # ys=amp

    # ys = phase
    
        
    params = [ys.mean(),xs[-1]/4, (ys.max()-ys.min())]
    pres, pcov = sciopt.curve_fit(fit_T1, xs, ys, params)
    # plt.plot(xs, fit_T1(xs, *pres), label='pi_amp={:.10g} MHz'.format(pres[1]/2))
    print(pres)
    plt.legend()   
    
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    # plt.subplot(211)
    # plt.plot(xs, -exp_decay(result.params, xs, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result.params['tau'].value, result.params['tau'].stderr))
    ax0.legend(loc=0)
    ax0.plot(xs, ys, "-o",markersize=6)
    ax0.plot(xs, fit_T1(xs, *pres), label='FT1={:.10g} us'.format(pres[1]))
    ax0.set_xlabel('delay (us) ')
    ax0.set_ylabel('Amps')
    ax0.set_title('FT1')
    ax0.legend()


    # params = [ phase.mean(), xs2[-1]/2, -(phase.max()-phase.min())]
    # pres, pcov = sciopt.curve_fit(fit_T1, xs2, ys2, params)
    # print(pres)
    # plt.legend() 
    
    # plt.subplot(212)
    # plt.plot(xs2, -exp_decay(result2.params, xs2, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result2.params['tau'].value, result2.params['tau'].stderr))
    # plt.legend(loc=0)
    # plt.plot(xs2, ys2, "-o",markersize=6)
    # plt.plot(xs, fit_T1(xs2, *pres),label='T1={:.10g} us'.format(pres[1]))
    # plt.xlabel('delay (us) ')
    # plt.ylabel('Phase')
    # plt.show()
    # plt.legend()
    ax1.plot(xs, ys -fit_T1(xs, *pres) , marker='s')
    
    T1_list.append(pres[1])
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_FT1.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_FT1.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    if irun > 1:
        plt.close()
if N > 2:
    plt.figure()
    plt.plot(T1_list,marker = 'o', label = 'T1')
    plt.legend()


  
#%% storage T1



from single_qubit import storage_T1, storage_T1_active_reset
import math
N = 1
T1_list = []
for irun in range(N):
    
    expt_cfg={ "start":0, "step":1, "expts":100, "reps": 1,
        "relax_delay":300,"rounds": 1000, "N_chi": 0
        }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**cavity_cfg,**expt_cfg} #combine configs
    
    # config['pulse_type'] = "square"
    config['pi_gain_cav'] = 30000
    config['sigma_cav'] = 100  #soccfg.us2cycles(0.2, gen_ch=1)
    print(config)
    
    AR = True
    
    N_chi = expt_cfg["N_chi"]
    
    if AR:
        config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
        config['ar_delay'] =3
        
    
    if AR:
        t1p=storage_T1_active_reset.T1Program(soccfg, config)
        ro_index = 1
    else:
        t1p=storage_T1.T1Program(soccfg, config)
        ro_index = 0
        
    

    x_pts, avgi, avgq= t1p.acquire(soc, load_pulses=True,progress=True)
    
    phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg =True)
    amp = np.abs((avgi[0][ro_index]+1j*avgq[0][ro_index]))    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    xs=x_pts
    ys=amp
    if AR:
        ys = avgi[0][ro_index]
        

    def fit_sto_T1(x, *p):
        ofs, tau, amplitude, a0 = p
        alph_2 = a0*np.exp(-x/tau)
        
        est = ofs + amplitude *np.exp(-alph_2)*(alph_2)**N_chi/(math.factorial(N_chi))
        return est
    
    
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    # plt.subplot(211)
    # plt.plot(xs, -exp_decay(result.params, xs, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result.params['tau'].value, result.params['tau'].stderr))
    ax0.legend(loc=0)
    ax0.plot(xs, ys, "-o",markersize=6)
    
    if ys[-1] < ys.mean():  
        params = [ys[-1],xs[-1]/10, (ys.max()-ys.min()), 3]
    else:
        params = [ys[-1],xs[-1]/4, -(ys.max()-ys.min()), 3]   
    # lower_bounds = [-np.inf, 0, -np.inf, -np.inf]  # only tau >= 0.1
    # upper_bounds = [np.inf, np.inf, np.inf, np.inf]     # only tau <= 100

    pres, pcov = sciopt.curve_fit(fit_sto_T1, xs[:], ys[:], params)#, bounds=(lower_bounds, upper_bounds))
    # plt.plot(xs, fit_sto_T1(xs, *pres), label='T1={:.10g} us'.format(pres[1]))
    print(pres)
    plt.legend()   
    
    
    ax0.plot(xs, fit_sto_T1(xs, *pres), label='storage T1={:.10g} us'.format(pres[1]))
    # ax0.plot(xs, fit_T1(xs, *pres[0:3])+pres[-2], label='T1={:.10g} us'.format(pres[1]))
    ax0.set_xlabel('delay (us) ')
    ax0.set_ylabel('Amps')
    ax0.set_title('T1')
    ax0.legend()


    # params = [ phase.mean(), xs2[-1]/2, -(phase.max()-phase.min())]
    # pres, pcov = sciopt.curve_fit(fit_T1, xs2, ys2, params)
    # print(pres)
    # plt.legend() 
    
    # plt.subplot(212)
    # plt.plot(xs2, -exp_decay(result2.params, xs2, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result2.params['tau'].value, result2.params['tau'].stderr))
    # plt.legend(loc=0)
    # plt.plot(xs2, ys2, "-o",markersize=6)
    # plt.plot(xs, fit_T1(xs2, *pres),label='T1={:.10g} us'.format(pres[1]))
    # plt.xlabel('delay (us) ')
    # plt.ylabel('Phase')
    # plt.show()
    # plt.legend()
    # ax1.plot(xs, ys -fit_T1(xs, *pres) , marker='s')
    
    T1_list.append(pres[1])
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T1.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T1.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    if irun > 1:
        plt.close()
if N > 2:
    plt.figure()
    plt.plot(T1_list,marker = 'o', label = 'T1')
    plt.legend()

    
# %% T2
if 1:#T2
    from single_qubit import T2Ramsey,T2_active_reset
    
    expt_cfg={"start": 0, "step": 0.3,
              "phase_step": soccfg.deg2reg(8*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":100,
              "reps": 2, 
              "rounds":2000
           }

    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['relax_delay'] = 10
    # qubit_cfg['f_ge'] = config['f_ge'] +1.6
    
    AR = True
    
    print(config)
    
    if AR:
        config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
        config['ar_delay'] =3
        
    # cfg['ro_gain'] = 2000
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    if AR:
        t2p=T2_active_reset.RamseyProgram(soccfg, config)
        ro_index = 1
    else:
        t2p=T2Ramsey.RamseyProgram(soccfg, config)
        ro_index = 0
        
    
    
    # t2p=T2Ramsey.RamseyProgram(soccfg, config)
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
    phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg =True)
    amp = np.abs((avgi[0][ro_index]+1j*avgq[0][ro_index]))    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    # xs=x_pts
    ys=proj
    if AR:
        ys = avgi[0][ro_index]
        
    expt_pts=[soccfg.us2cycles(expt_cfg["start"]) + ii*soccfg.us2cycles(expt_cfg["step"]) for ii in range(expt_cfg["expts"])]
    xs = [soccfg.cycles2us(ii) for ii in expt_pts]
    xs=np.array(xs)
    
    def t2_fit(params, x, data):
        '''
        Exponentially decaying sine fit function: a + b * exp(-c * x) * sin(d * x + e)
    
        parameters:
           ofs
           amp
           tau
           freq
           phi0
        '''
    
        sine = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
        exp = np.exp(-(x / params['tau'].value))
        est = params['ofs'].value + params['amp'].value * exp * sine
        return data - est
    #

    def double_sin_fit(params, x, data):
    #    Double exponentially decaying sine
    #    fit function: of + a1 * exp(-tau1 * x) * sin(f1 * x + phi1) + a2 * exp(-tau2 * x) * cos(f2 * x + phi2)
    
        exp1 = np.exp(-(x / params['tau'].value))
        exp2 = np.exp(-(x / params['tau2'].value))
        sin1 = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
        sin2 = np.sin(2 * np.pi * x * params['freq2'].value + params['phi2'].value)
        est = params['ofs'].value + params['amp'].value * exp1 * sin1 + params['amp2'].value * exp2 * sin2
        return data - est

    double_freq = True
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    ax0.set_title('T2')
    fig.axes[0].plot(xs, ys, 'ks', ms=3, linestyle='-', markerfacecolor='red')

    amp0 = (np.max(ys) - np.min(ys)) / 2
    fftys = np.abs(np.fft.fft(ys - np.average(ys)))
    fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
    f0 = np.abs(fftfs[np.argmax(fftys)])
    print('Delta f estimate: %.03f kHz' % (f0 * 1e6))

    params = lmfit.Parameters()
    params.add('ofs', value=np.average(ys))
    params.add('amp', value=amp0, min=0.001)
    params.add('tau', value=xs[-1], min=0.01, max=2e5)
    params.add('freq', value=f0, min=0)
#    if meas.echotype == ECHO_NONE:
#
#        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
#
#    elif meas.echotype == ECHO_HAHN:
#        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
    if ys[0] < np.average(ys):
        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)
    else:
        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Yingying changed phi0 to checking value of first point
    result = lmfit.minimize(t2_fit, params, args=(xs, ys))
#    lmfit.report_fit(params)
#    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
    lmfit.report_fit(result.params)

    if double_freq == False:
        fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value, result.params['freq'].value*1e3))
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()

    if double_freq == True:

        residues = t2_fit(result.params, xs, ys)
        amp0 = (np.max(residues) - np.min(residues)) / 2
        fftys = np.abs(np.fft.fft(residues - np.average(residues)))
        fftfs = np.fft.fftfreq(len(residues), xs[1]-xs[0])
        f0 = np.abs(fftfs[np.argmax(fftys)])
        # print 'Delta f estimate: %.03f kHz' % (f0 * 1e6)

        params2 = lmfit.Parameters()
        params2.add('ofs', value=amp0)
        params2.add('amp', value=amp0, min=0)
        params2.add('tau', value=xs[-1], min=0.001, max=200000)
        params2.add('freq', value=f0, min=0)
        params2.add('phi0', value=np.pi/2.0, min=-1.2*np.pi, max=1.2*np.pi)
        result = lmfit.minimize(t2_fit, params2, args=(xs, residues))
        lmfit.report_fit(result.params)
#        fig.axes[1].plot(xs/1e3, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value/1000, result.params['freq'].value*1e6))
        fig.axes[1].legend()

        params3 = lmfit.Parameters()
        params3.add('ofs', value=params['ofs'].value)
        params3.add('amp', value=params['amp'].value, min=0, max=params['amp'].value*2)
        params3.add('tau', value=params['tau'].value, min=0.001, max=200000)
        params3.add('freq', value=params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi0', value=params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
        params3.add('amp2', value=result.params['amp'].value, min=0, max=params['amp'].value*2)
        # params3.add('tau2', value=result.params['tau'].value, min=0.001, max=200000)
        params3.add('tau2', expr = 'tau')
        params3.add('freq2', value=result.params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi2', value=result.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)

        result = lmfit.minimize(double_sin_fit, params3, args=(xs,ys))
        lmfit.report_fit(result.params)
        text = 'Fit, tau1=%.03f us, df1=%.03f kHz, amp1=%.03f \nFit, tau2=%.03f us, df2=%.03f kHz, amp2=%.03f'%(
            result.params['tau'].value, result.params['freq'].value*1e3, result.params['amp'].value, 
            result.params['tau2'].value, result.params['freq2'].value*1e3, result.params['amp2'].value)
        fig.axes[0].plot(xs, -double_sin_fit(result.params, xs, 0), label=text)
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, double_sin_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()
       # return params3
        print((result.params['freq'].value*1e3 + result.params['freq2'].value*1e3)/2)
        delta_f = abs(result.params['freq'].value*1e3 - result.params['freq2'].value*1e3)
        print(2/delta_f/4*1e3)
        
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T2.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)



# %% T2 with pi/4 pulse
if 1:#T2
    from single_qubit import test_ramsey_1_4_pulse
    
    expt_cfg={"start": 0, "step": 0.01,
              "phase_step": soccfg.deg2reg(6*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":100,
              "reps": 1, 
              "rounds":10000
           }

    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['relax_delay'] = 120
    # qubit_cfg['f_ge'] = config['f_ge'] +1.6
    

    
    print(config)
    

    t2p=test_ramsey_1_4_pulse.RamseyProgram(soccfg, config)
    ro_index = 0
        
    
    
    # t2p=T2Ramsey.RamseyProgram(soccfg, config)
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
    phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg =True)
    amp = np.abs((avgi[0][ro_index]+1j*avgq[0][ro_index]))    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    # xs=x_pts
    ys=proj

        
    expt_pts=[soccfg.us2cycles(expt_cfg["start"]) + ii*soccfg.us2cycles(expt_cfg["step"]) for ii in range(expt_cfg["expts"])]
    xs = [soccfg.cycles2us(ii) for ii in expt_pts]
    xs=np.array(xs)
    
    def t2_fit(params, x, data):
        '''
        Exponentially decaying sine fit function: a + b * exp(-c * x) * sin(d * x + e)
    
        parameters:
           ofs
           amp
           tau
           freq
           phi0
        '''
    
        sine = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
        exp = np.exp(-(x / params['tau'].value))
        est = params['ofs'].value + params['amp'].value * exp * sine
        return data - est
    #

    def double_sin_fit(params, x, data):
    #    Double exponentially decaying sine
    #    fit function: of + a1 * exp(-tau1 * x) * sin(f1 * x + phi1) + a2 * exp(-tau2 * x) * cos(f2 * x + phi2)
    
        exp1 = np.exp(-(x / params['tau'].value))
        exp2 = np.exp(-(x / params['tau2'].value))
        sin1 = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
        sin2 = np.sin(2 * np.pi * x * params['freq2'].value + params['phi2'].value)
        est = params['ofs'].value + params['amp'].value * exp1 * sin1 + params['amp2'].value * exp2 * sin2
        return data - est

    double_freq = False
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    ax0.set_title('T2')
    fig.axes[0].plot(xs, ys, 'ks', ms=3, linestyle='-', markerfacecolor='red')

    amp0 = (np.max(ys) - np.min(ys)) / 2
    fftys = np.abs(np.fft.fft(ys - np.average(ys)))
    fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
    f0 = np.abs(fftfs[np.argmax(fftys)])
    print('Delta f estimate: %.03f kHz' % (f0 * 1e6))

    params = lmfit.Parameters()
    params.add('ofs', value=np.average(ys))
    params.add('amp', value=amp0, min=0.001)
    params.add('tau', value=xs[-1], min=0.01, max=2e5)
    params.add('freq', value=f0, min=0)
#    if meas.echotype == ECHO_NONE:
#
#        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
#
#    elif meas.echotype == ECHO_HAHN:
#        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
    if ys[0] < np.average(ys):
        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)
    else:
        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Yingying changed phi0 to checking value of first point
    result = lmfit.minimize(t2_fit, params, args=(xs, ys))
#    lmfit.report_fit(params)
#    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
    lmfit.report_fit(result.params)

    if double_freq == False:
        fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value, result.params['freq'].value*1e3))
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()

    if double_freq == True:

        residues = t2_fit(result.params, xs, ys)
        amp0 = (np.max(residues) - np.min(residues)) / 2
        fftys = np.abs(np.fft.fft(residues - np.average(residues)))
        fftfs = np.fft.fftfreq(len(residues), xs[1]-xs[0])
        f0 = np.abs(fftfs[np.argmax(fftys)])
        # print 'Delta f estimate: %.03f kHz' % (f0 * 1e6)

        params2 = lmfit.Parameters()
        params2.add('ofs', value=amp0)
        params2.add('amp', value=amp0, min=0)
        params2.add('tau', value=xs[-1], min=0.001, max=200000)
        params2.add('freq', value=f0, min=0)
        params2.add('phi0', value=np.pi/2.0, min=-1.2*np.pi, max=1.2*np.pi)
        result = lmfit.minimize(t2_fit, params2, args=(xs, residues))
        lmfit.report_fit(result.params)
#        fig.axes[1].plot(xs/1e3, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value/1000, result.params['freq'].value*1e6))
        fig.axes[1].legend()

        params3 = lmfit.Parameters()
        params3.add('ofs', value=params['ofs'].value)
        params3.add('amp', value=params['amp'].value, min=0, max=params['amp'].value*2)
        params3.add('tau', value=params['tau'].value, min=0.001, max=200000)
        params3.add('freq', value=params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi0', value=params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
        params3.add('amp2', value=result.params['amp'].value, min=0, max=params['amp'].value*2)
        # params3.add('tau2', value=result.params['tau'].value, min=0.001, max=200000)
        params3.add('tau2', expr = 'tau')
        params3.add('freq2', value=result.params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi2', value=result.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)

        result = lmfit.minimize(double_sin_fit, params3, args=(xs,ys))
        lmfit.report_fit(result.params)
        text = 'Fit, tau1=%.03f us, df1=%.03f kHz, amp1=%.03f \nFit, tau2=%.03f us, df2=%.03f kHz, amp2=%.03f'%(
            result.params['tau'].value, result.params['freq'].value*1e3, result.params['amp'].value, 
            result.params['tau2'].value, result.params['freq2'].value*1e3, result.params['amp2'].value)
        fig.axes[0].plot(xs, -double_sin_fit(result.params, xs, 0), label=text)
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, double_sin_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()
       # return params3
        print((result.params['freq'].value*1e3 + result.params['freq2'].value*1e3)/2)
        delta_f = abs(result.params['freq'].value*1e3 - result.params['freq2'].value*1e3)
        print(2/delta_f/4*1e3)
        
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T2.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)


# %% repeat T1 T2 T2echo
from single_qubit import T1
from single_qubit import T2Ramsey
from single_qubit import T2Echo
    
expt_cfg_T1={ "start":0, "step":4, "expts":120, "reps": 1,
    "relax_delay":800,"rounds": 800
    }


expt_cfg_T2={"start": 0, "step": 1,
          "phase_step": soccfg.deg2reg(10*360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
         "expts":100,
          "reps": 1, 
          "rounds":800
       }

detun = 10/expt_cfg_T2['step']/expt_cfg_T2['expts'] * 1e3

save_proj = np.zeros(expt_cfg_T2['expts'])

start_time = datetime.now()
N = 5
T1_list = []

save_freq1 =  np.zeros(N)
save_freq1_err =  np.zeros(N) + 100
save_freq2 =  np.zeros(N)
save_freq2_err =  np.zeros(N) + 100
save_T2 =  np.zeros(N)
save_T2_err =  np.zeros(N) + 100

for irun in np.arange(N):
    

    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg_T1} #combine configs
    
    
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    print(config)
    t1p=T1.T1Program(soccfg, config)
    
    x_pts, avgi, avgq = t1p.acquire(soc, load_pulses=True, progress=True, debug=False)
    
    phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
    amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag

    def fit_T1(x, *p):
        ofs, tau, amplitude = p
        est = ofs + amplitude *np.exp(-x/tau)
        return est
    
    
    xs=x_pts
    ys=proj
    
        
    params = [ys.mean(),xs[-1]/4, (ys.max()-ys.min())]
    pres, pcov = sciopt.curve_fit(fit_T1, xs, ys, params)
    # plt.plot(xs, fit_T1(xs, *pres), label='pi_amp={:.10g} MHz'.format(pres[1]/2))
    print(pres)
    plt.legend()   
    
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    # plt.subplot(211)
    # plt.plot(xs, -exp_decay(result.params, xs, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result.params['tau'].value, result.params['tau'].stderr))
    ax0.legend(loc=0)
    ax0.plot(xs, ys, "-o",markersize=6)
    ax0.plot(xs, fit_T1(xs, *pres), label='T1={:.10g} us'.format(pres[1]))
    ax0.set_xlabel('delay (us) ')
    ax0.set_ylabel('Amps')
    ax0.set_title('T1')
    ax0.legend()


    # params = [ phase.mean(), xs2[-1]/2, -(phase.max()-phase.min())]
    # pres, pcov = sciopt.curve_fit(fit_T1, xs2, ys2, params)
    # print(pres)
    # plt.legend() 
    
    # plt.subplot(212)
    # plt.plot(xs2, -exp_decay(result2.params, xs2, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result2.params['tau'].value, result2.params['tau'].stderr))
    # plt.legend(loc=0)
    # plt.plot(xs2, ys2, "-o",markersize=6)
    # plt.plot(xs, fit_T1(xs2, *pres),label='T1={:.10g} us'.format(pres[1]))
    # plt.xlabel('delay (us) ')
    # plt.ylabel('Phase')
    # plt.show()
    # plt.legend()
    ax1.plot(xs, ys -fit_T1(xs, *pres) , marker='s')
    
    T1_list.append(pres[1])
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T1.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T1.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    if irun > 1:
        plt.close()
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg_T2} #combine configs
    # config['f_ge'] = 4814.39
    # qubit_cfg['f_ge'] = config['f_ge']
    
    print(config)

    
    t2p=T2Ramsey.RamseyProgram(soccfg, config)
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True, debug=False)
    phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
    amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    # xs=x_pts
    ys=proj
    expt_pts=[soccfg.us2cycles(expt_cfg_T2["start"]) + ii*soccfg.us2cycles(expt_cfg_T2["step"]) for ii in range(expt_cfg_T2["expts"])]
    xs = [soccfg.cycles2us(ii) for ii in expt_pts]
    xs=np.array(xs)
    
    save_proj = np.column_stack([save_proj,proj])

    def t2_fit(params, x, data):
        '''
        Exponentially decaying sine fit function: a + b * exp(-c * x) * sin(d * x + e)
    
        parameters:
           ofs
           amp
           tau
           freq
           phi0
        '''
    
        sine = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
        exp = np.exp(-(x / params['tau'].value))
        est = params['ofs'].value + params['amp'].value * exp * sine
        return data - est
    #

    def double_sin_fit(params, x, data):
    #    Double exponentially decaying sine
    #    fit function: of + a1 * exp(-tau1 * x) * sin(f1 * x + phi1) + a2 * exp(-tau2 * x) * cos(f2 * x + phi2)
    
        exp1 = np.exp(-(x / params['tau'].value))
        exp2 = np.exp(-(x / params['tau2'].value))
        sin1 = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
        sin2 = np.sin(2 * np.pi * x * params['freq2'].value + params['phi2'].value)
        est = params['ofs'].value + params['amp'].value * exp1 * sin1 + params['amp2'].value * exp2 * sin2
        return data - est

    double_freq = True
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    ax0.set_title('T2')
    fig.axes[0].plot(xs, ys, 'ks', ms=3, linestyle='-', markerfacecolor='red')

    amp0 = (np.max(ys) - np.min(ys)) / 2
    fftys = np.abs(np.fft.fft(ys - np.average(ys)))
    fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
    f0 = np.abs(fftfs[np.argmax(fftys)])
    print('Delta f estimate: %.03f kHz' % (f0 * 1e6))

    params = lmfit.Parameters()
    params.add('ofs', value=np.average(ys))
    params.add('amp', value=amp0, min=0.001)
    params.add('tau', value=xs[-1], min=0.01, max=2e5)
    params.add('freq', value=f0, min=0)
#    if meas.echotype == ECHO_NONE:
#
#        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
#
#    elif meas.echotype == ECHO_HAHN:
#        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
    if ys[0] < np.average(ys):
        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)
    else:
        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Yingying changed phi0 to checking value of first point
    result = lmfit.minimize(t2_fit, params, args=(xs, ys))
#    lmfit.report_fit(params)
#    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
    lmfit.report_fit(result.params)

    if double_freq == False:
        fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value, result.params['freq'].value*1e3))
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()

    if double_freq == True:

        residues = t2_fit(result.params, xs, ys)
        amp0 = (np.max(residues) - np.min(residues)) / 2
        fftys = np.abs(np.fft.fft(residues - np.average(residues)))
        fftfs = np.fft.fftfreq(len(residues), xs[1]-xs[0])
        f0 = np.abs(fftfs[np.argmax(fftys)])
        # print 'Delta f estimate: %.03f kHz' % (f0 * 1e6)

        params2 = lmfit.Parameters()
        params2.add('ofs', value=amp0)
        params2.add('amp', value=amp0, min=0)
        params2.add('tau', value=xs[-1], min=0.001, max=200000)
        params2.add('freq', value=f0, min=0)
        params2.add('phi0', value=np.pi/2.0, min=-1.2*np.pi, max=1.2*np.pi)
        result = lmfit.minimize(t2_fit, params2, args=(xs, residues))
        lmfit.report_fit(result.params)
#        fig.axes[1].plot(xs/1e3, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value/1000, result.params['freq'].value*1e6))
        fig.axes[1].legend()

        params3 = lmfit.Parameters()
        params3.add('ofs', value=params['ofs'].value)
        params3.add('amp', value=params['amp'].value, min=0, max=params['amp'].value*2)
        params3.add('tau', value=params['tau'].value, min=0.001, max=200000)
        params3.add('freq', value=params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi0', value=params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
        params3.add('amp2', value=result.params['amp'].value, min=0, max=params['amp'].value*2)
        # params3.add('tau2', value=result.params['tau'].value, min=0.001, max=200000)
        params3.add('tau2', expr = 'tau')
        params3.add('freq2', value=result.params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi2', value=result.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)

        result = lmfit.minimize(double_sin_fit, params3, args=(xs,ys))
        lmfit.report_fit(result.params)
        text = 'Fit, tau1=%.03f us, df1=%.03f kHz, amp1=%.03f \nFit, tau2=%.03f us, df2=%.03f kHz, amp2=%.03f'%(
            result.params['tau'].value, result.params['freq'].value*1e3, result.params['amp'].value, 
            result.params['tau2'].value, result.params['freq2'].value*1e3, result.params['amp2'].value)
        fig.axes[0].plot(xs, -double_sin_fit(result.params, xs, 0), label=text)
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, double_sin_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()
       # return params3
    print((result.params['freq'].value*1e3 + result.params['freq2'].value*1e3)/2)
    delta_f = abs(result.params['freq'].value*1e3 - result.params['freq2'].value*1e3)
    print(2/delta_f/4*1e3)
    
    save_freq1[irun] = result.params['freq'].value + config['f_ge'] - detun/1000
    save_freq1_err[irun] = result.params['freq'].stderr
    save_freq2[irun] = result.params['freq2'].value + config['f_ge'] - detun/1000
    save_freq2_err[irun] = result.params['freq2'].stderr
    save_T2[irun] = result.params['tau'].value 
    save_T2_err[irun] = result.params['tau'].stderr
    
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T2.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
end_time = datetime.now()
run_time = ((end_time-start_time).seconds + (end_time-start_time).microseconds*1e-6)/3600
# run_time = 23.5/60
runs = np.arange(irun+1)/(irun+1) * run_time
X,Y = np.meshgrid(runs,xs)
Z = save_proj[:,1:]
plt.figure()
plt.pcolormesh(X,Y,Z)
plt.xlabel('time (h)')
plt.ylabel('delay (us)')
plt.title('T2')


date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_T2_repeat.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

QB = np.concatenate([X,Y,Z])
fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2_repeat.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn1, QB)

pl.figure()
pl.errorbar(runs, save_freq1[0:N], yerr = save_freq1_err[0:N],fmt = 'o', label = 'fit_freq')
pl.errorbar(runs, save_freq2[0:N], yerr = save_freq2_err[0:N],fmt = 'o', label = 'fit_freq2')
pl.legend()
pl.title('fit T2 freq')
plt.xlabel('time (h)')
plt.ylabel('freq (MHz)')


fn = os.path.join(r'C:\_Data', 'images/%s_T2_fit_freq.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)    
    


pl.figure()
# plt.plot(runs,T1_list,marker = 'o', label = 'T1')
# pl.errorbar(runs, save_T2, yerr = save_T2_err,fmt = 'o', label = 'T2')

plt.plot(np.arange(0,irun+1,1),T1_list,marker = 'o', label = 'T1')
pl.errorbar(np.arange(0,irun+1,1), save_T2[0:irun+1], yerr = save_T2_err[0:irun+1],fmt = 'o', label = 'T2')
    
pl.legend()
pl.title(' T1, T2')
# plt.xlabel('time (h)')
plt.xlabel('times')
plt.ylabel('us')
# plt.ylim(0,250)


fn = os.path.join(r'C:\_Data', 'images/%s_T2_tau.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)    

# %% repeat T2 monitoring frequency
from single_qubit import T2Ramsey

expt_cfg_T2={"start": 0, "step": 0.05,
          "phase_step": soccfg.deg2reg(10*360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
         "expts":100,
          "reps": 1, 
          "rounds":800
       }

detun = 10/expt_cfg_T2['step']/expt_cfg_T2['expts'] * 1e3

save_proj = np.zeros(expt_cfg_T2['expts'])

start_time = datetime.now()
N = 150
T1_list = []
current_list = [0.074,0.081]


save_freq = np.zeros(2*N)
save_freq_err =  np.zeros(2*N) + 100
save_freq1 = np.zeros(2*N)
save_freq1_err =  np.zeros(2*N) + 100
save_freq2 =  np.zeros(2*N)
save_freq2_err =  np.zeros(2*N) + 100
save_T2 =  np.zeros(2*N)
save_T2_err =  np.zeros(2*N) + 100

for irun in np.arange(N):   
    for j in range(0,2):
        time.sleep(5)
        yoko.do_ramp_current(current_list[j])
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg_T2} #combine configs
        # config['f_ge'] = 4814.39
        # qubit_cfg['f_ge'] = config['f_ge']
        
        print(config)
    
        
        t2p=T2Ramsey.RamseyProgram(soccfg, config)
        x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True, debug=False)
        phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
        amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))    
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        # xs=x_pts
        ys=proj
        expt_pts=[soccfg.us2cycles(expt_cfg_T2["start"]) + ii*soccfg.us2cycles(expt_cfg_T2["step"]) for ii in range(expt_cfg_T2["expts"])]
        xs = [soccfg.cycles2us(ii) for ii in expt_pts]
        xs=np.array(xs)
        
        save_proj = np.column_stack([save_proj,proj])
    
        def t2_fit(params, x, data):
            '''
            Exponentially decaying sine fit function: a + b * exp(-c * x) * sin(d * x + e)
        
            parameters:
               ofs
               amp
               tau
               freq
               phi0
            '''
        
            sine = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
            exp = np.exp(-(x / params['tau'].value))
            est = params['ofs'].value + params['amp'].value * exp * sine
            return data - est
        #
    
        def double_sin_fit(params, x, data):
        #    Double exponentially decaying sine
        #    fit function: of + a1 * exp(-tau1 * x) * sin(f1 * x + phi1) + a2 * exp(-tau2 * x) * cos(f2 * x + phi2)
        
            exp1 = np.exp(-(x / params['tau'].value))
            exp2 = np.exp(-(x / params['tau2'].value))
            sin1 = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
            sin2 = np.sin(2 * np.pi * x * params['freq2'].value + params['phi2'].value)
            est = params['ofs'].value + params['amp'].value * exp1 * sin1 + params['amp2'].value * exp2 * sin2
            return data - est
    
        double_freq = False
        fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
        ax0.set_title('T2')
        fig.axes[0].plot(xs, ys, 'ks', ms=3, linestyle='-', markerfacecolor='red')
    
        amp0 = (np.max(ys) - np.min(ys)) / 2
        fftys = np.abs(np.fft.fft(ys - np.average(ys)))
        fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
        f0 = np.abs(fftfs[np.argmax(fftys)])
        print('Delta f estimate: %.03f kHz' % (f0 * 1e6))
    
        params = lmfit.Parameters()
        params.add('ofs', value=np.average(ys))
        params.add('amp', value=amp0, min=0.001)
        params.add('tau', value=xs[-1], min=0.01, max=2e5)
        params.add('freq', value=f0, min=0)
    #    if meas.echotype == ECHO_NONE:
    #
    #        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
    #
    #    elif meas.echotype == ECHO_HAHN:
    #        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
        if ys[0] < np.average(ys):
            params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)
        else:
            params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Yingying changed phi0 to checking value of first point
        result = lmfit.minimize(t2_fit, params, args=(xs, ys))
    #    lmfit.report_fit(params)
    #    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
        lmfit.report_fit(result.params)
    
        if double_freq == False:
            fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value, result.params['freq'].value*1e3))
            fig.axes[0].legend()
            fig.axes[0].set_ylabel('Intensity [AU]')
            fig.axes[0].set_xlabel('Time [us]')
            fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
            fig.canvas.draw()
            save_freq[2*irun+j] = result.params['freq'].value + config['f_ge'] - detun/1000
            save_freq_err[2*irun+j] = result.params['freq'].stderr
            save_T2[2*irun+j] = result.params['tau'].value 
            save_T2_err[2*irun+j] = result.params['tau'].stderr
    
        if double_freq == True:
    
            residues = t2_fit(result.params, xs, ys)
            amp0 = (np.max(residues) - np.min(residues)) / 2
            fftys = np.abs(np.fft.fft(residues - np.average(residues)))
            fftfs = np.fft.fftfreq(len(residues), xs[1]-xs[0])
            f0 = np.abs(fftfs[np.argmax(fftys)])
            # print 'Delta f estimate: %.03f kHz' % (f0 * 1e6)
    
            params2 = lmfit.Parameters()
            params2.add('ofs', value=amp0)
            params2.add('amp', value=amp0, min=0)
            params2.add('tau', value=xs[-1], min=0.001, max=200000)
            params2.add('freq', value=f0, min=0)
            params2.add('phi0', value=np.pi/2.0, min=-1.2*np.pi, max=1.2*np.pi)
            result = lmfit.minimize(t2_fit, params2, args=(xs, residues))
            lmfit.report_fit(result.params)
    #        fig.axes[1].plot(xs/1e3, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value/1000, result.params['freq'].value*1e6))
            fig.axes[1].legend()
    
            params3 = lmfit.Parameters()
            params3.add('ofs', value=params['ofs'].value)
            params3.add('amp', value=params['amp'].value, min=0, max=params['amp'].value*2)
            params3.add('tau', value=params['tau'].value, min=0.001, max=200000)
            params3.add('freq', value=params['freq'].value, min=0)#, max=2e-3)
            params3.add('phi0', value=params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
            params3.add('amp2', value=result.params['amp'].value, min=0, max=params['amp'].value*2)
            # params3.add('tau2', value=result.params['tau'].value, min=0.001, max=200000)
            params3.add('tau2', expr = 'tau')
            params3.add('freq2', value=result.params['freq'].value, min=0)#, max=2e-3)
            params3.add('phi2', value=result.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
    
            result = lmfit.minimize(double_sin_fit, params3, args=(xs,ys))
            lmfit.report_fit(result.params)
            text = 'Fit, tau1=%.03f us, df1=%.03f kHz, amp1=%.03f \nFit, tau2=%.03f us, df2=%.03f kHz, amp2=%.03f'%(
                result.params['tau'].value, result.params['freq'].value*1e3, result.params['amp'].value, 
                result.params['tau2'].value, result.params['freq2'].value*1e3, result.params['amp2'].value)
            fig.axes[0].plot(xs, -double_sin_fit(result.params, xs, 0), label=text)
            fig.axes[0].legend()
            fig.axes[0].set_ylabel('Intensity [AU]')
            fig.axes[0].set_xlabel('Time [us]')
            fig.axes[1].plot(xs, double_sin_fit(result.params, xs, ys), marker='s')
            fig.canvas.draw()
           # return params3
            print((result.params['freq'].value*1e3 + result.params['freq2'].value*1e3)/2)
            delta_f = abs(result.params['freq'].value*1e3 - result.params['freq2'].value*1e3)
            print(2/delta_f/4*1e3)
        
            save_freq1[2*irun+j] = result.params['freq'].value + config['f_ge'] - detun/1000
            save_freq1_err[2*irun+j] = result.params['freq'].stderr
            save_freq2[2*irun+j] = result.params['freq2'].value + config['f_ge'] - detun/1000
            save_freq2_err[2*irun+j] = result.params['freq2'].stderr
            save_T2[2*irun+j] = result.params['tau'].value 
            save_T2_err[2*irun+j] = result.params['tau'].stderr
        
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_T2.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([xs,amp, phase,proj])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
end_time = datetime.now()
run_time = ((end_time-start_time).seconds + (end_time-start_time).microseconds*1e-6)/3600
# run_time = 23.5/60
runs = np.arange(2*irun+2)/(irun+1) * run_time
# X,Y = np.meshgrid(runs,xs)
# Z = save_proj[:,1:]
# plt.figure()
# plt.pcolormesh(X,Y,Z)
# plt.xlabel('time (h)')
# plt.ylabel('delay (us)')
# plt.title('T2')


# date = time.localtime()
# fn = os.path.join(r'C:\_Data', 'images/%s_T2_repeat.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
# fdir = os.path.split(fn)[0]
# if not os.path.isdir(fdir):
#     os.makedirs(fdir)
# kwargs = dict()
# plt.savefig(fn, **kwargs)

# QB = np.concatenate([X,Y,Z])
# fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2_repeat.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
# fdir = os.path.split(fn1)[0]
# if not os.path.isdir(fdir):
#     os.makedirs(fdir)
# kwargs = dict()
# np.savetxt(fn1, QB)

if double_freq:
    pl.figure()
    pl.errorbar(runs[0:2*N], save_freq1[0:2*N], yerr = save_freq1_err[0:2*N],fmt = 'o', label = 'fit_freq')
    pl.errorbar(runs[0:2*N], save_freq2[0:2*N], yerr = save_freq2_err[0:2*N],fmt = 'o', label = 'fit_freq2')
    pl.legend()
    pl.title('fit T2 freq')
    plt.xlabel('time (h)')
    plt.ylabel('freq (MHz)')
    
else:
    pl.figure()
    pl.errorbar(runs[0:2*N:2], save_freq[0:N*2:2], yerr = save_freq_err[0:N*2:2],fmt = 'o', label = 'fit_freq')
    pl.errorbar(runs[1:2*N+1:2], save_freq[1:N*2+1:2], yerr = save_freq_err[1:N*2+1:2],fmt = 'o', label = 'fit_freq_2')
    pl.legend()
    pl.title('fit T2 freq')
    plt.xlabel('time (h)')
    plt.ylabel('freq (MHz)')


fn = os.path.join(r'C:\_Data', 'images/%s_T2_fit_freq.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)    
    


pl.figure()
# plt.plot(runs,T1_list,marker = 'o', label = 'T1')
# pl.errorbar(runs, save_T2, yerr = save_T2_err,fmt = 'o', label = 'T2')
pl.errorbar(np.arange(0,irun+1,1), save_T2[0:2*irun+2:2], yerr = save_T2_err[0:2*irun+2:2],fmt = 'o', label = 'T2')
pl.errorbar(np.arange(0,irun+1,1), save_T2[1:2*irun+2:2], yerr = save_T2_err[1:2*irun+2:2],fmt = 'o', label = 'T2')
    
pl.title('T2 for two currents')
# plt.xlabel('time (h)')
plt.xlabel('times')
plt.ylabel('us')
pl.legend()

# plt.ylim(0,250)


fn = os.path.join(r'C:\_Data', 'images/%s_T2_tau.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)    

# %% T2 echo  
if 1:
    from single_qubit import T2Echo,T2echo_active_reset
    n_echo = 3
    expt_cfg={"start": 0, "step": 0.4/(n_echo*2) ,"N_echo":n_echo,
              "phase_step": soccfg.deg2reg(6*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":100,
              "reps": 1, "rounds":3000
           }
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['f_ge'] = config['f_ge']
    config['relax_delay'] = 10
    print(config)
    
    AR = True
    
    if AR:
        config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
        config['ar_delay'] =3
        
    # cfg['ro_gain'] = 2000
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    if AR:
        t2p=T2echo_active_reset.RamseyProgramEcho(soccfg, config)
        ro_index = 1
    else:
        t2p=T2Echo.RamseyProgramEcho(soccfg, config)
        ro_index = 0
    
    # t2p=T2Ramsey.RamseyProgram(soccfg, config)
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
    phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg =True)
    amp = np.abs((avgi[0][ro_index]+1j*avgq[0][ro_index]))    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    # xs=x_pts
    ys=amp
    if AR:
        ys = avgi[0][ro_index]
    
    # t2p=T2Echo.RamseyProgramEcho(soccfg, config)
    # x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
    # phase = np.angle((avgi[0][0]+1j*avgq[0][0]), deg =True)
    # amp = np.abs((avgi[0][0]+1j*avgq[0][0]))  
    # vproj = (e_average - g_average)/np.abs(e_average - g_average)
    # proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    # proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    
    # ys=proj
    expt_pts=[soccfg.us2cycles(expt_cfg["start"]) + ii*soccfg.us2cycles(expt_cfg["step"]) for ii in range(expt_cfg["expts"])]
    xs = [soccfg.cycles2us(ii) for ii in expt_pts]
    xs=np.array(xs) * (2 * config['N_echo'])
    
    def t2_fit(x, *p):
        ofs, tau, amplitude, freq, phi0 = p
        sine = np.sin(2 * np.pi * x * freq + phi0)
        est = ofs + amplitude *np.exp(-x/tau)*sine
        return est
        
    amp0 = (np.max(ys) - np.min(ys)) / 2
    fftys = np.abs(np.fft.fft(ys - np.average(ys)))
    fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
    f0 = np.abs(fftfs[np.argmax(fftys)])
        
    params = [ys.mean(),xs[-1], amp0, f0, 0]
    pres, pcov = sciopt.curve_fit(t2_fit, xs, ys, params)
    # plt.plot(xs, fit_T1(xs, *pres), label='pi_amp={:.10g} MHz'.format(pres[1]/2))
    print(pres)
    plt.legend()
    
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    ax0.set_title('T2E, N_echo = %s'%(config['N_echo']))
    # plt.subplot(211)
    # plt.plot(xs, t2_fit(xs, *pres), label='T2={:.10g} us'.format(pres[1]))    
    # plt.legend(loc=0)
    ax0.plot(xs, ys, "-o",markersize=6)
    ax0.plot(xs, t2_fit(xs, *pres), label='T2E={:.3g}us'.format(pres[1]))    
    ax0.set_ylabel('amp')
    ax0.legend()

    
    
    # plt.subplot(212)
    ax1.plot(xs, ys - t2_fit(xs, *pres) , "-",markersize=4,label='residual')
    ax1.legend(loc=0)
    ax1.set_xlabel('Delay(us)')
    ax1.set_ylabel('amp')
    plt.show()
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T2.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)    


#%% storage displacement



from single_qubit import Active_Reset_Storage_Alpha
import math
N = 1
T1_list = []
for irun in range(N):
    
    expt_cfg={ "start":0, "step":400, "expts":100, "reps": 1,
        "relax_delay":100,"rounds": 1000, "N_chi": 1
        }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**cavity_cfg,**expt_cfg} #combine configs
    
    # config['pulse_type'] = "square"
    config['f_ge'] = 260.5
    config['f_01'] = 6028.6
    config['sigma_cav'] =soccfg.us2cycles(0.025, gen_ch=4)
    print(config)
    
    AR = True
    
    N_chi = expt_cfg["N_chi"]
    
    if AR:
        config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
        config['ar_delay'] =3
        
    
    if AR:
        disp=Active_Reset_Storage_Alpha.Displacement(soccfg, config)
        ro_index = 1
    else:
        # t1p=storage_T1.T1Program(soccfg, config)
        ro_index = 0
        
    # print(disp)

    x_pts, avgi, avgq= disp.acquire(soc, load_pulses=True,progress=True)
    
    phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg =True)
    amp = np.abs((avgi[0][ro_index]+1j*avgq[0][ro_index]))    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    xs=x_pts
    ys=amp
    if AR:
        ys = avgi[0][ro_index]
        

   
    
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    # plt.subplot(211)
    # plt.plot(xs, -exp_decay(result.params, xs, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result.params['tau'].value, result.params['tau'].stderr))
    ax0.legend(loc=0)
    ax0.plot(xs, ys, "-o",markersize=6)
    
    
    def coherent_poisson(xs, alpha, amplitude, offset, n: int = 0):
        """
        Coherent state probability projection on <n> under drive
    
        :param xs:
        :param k:
        :param n: fock state number (default: 0)
        :param amplitude:
        :param offset:
        :return:
        """
        return (amplitude * np.exp(-(xs/alpha) ** 2) * np.power(xs/alpha, 2 * n) / math.factorial(n) + offset)
        



    amplitude = max(ys) - min(ys)
    offset = min(ys)

    model = lmfit.Model(coherent_poisson)
    params = model.make_params()
    params.add(name="alpha", value=xs[-1]/2, min=0)
    params.add(name="amplitude", value=amplitude, min=0)
    params.add(name="offset", value=offset)
    params.add(name="n", value=N_chi, vary=False)

    result = model.fit(ys, params, xs=xs)


    ax0.plot(xs, result.best_fit, label=f'alpha = {result.params["alpha"].value:.2f}')
    ax1.plot(xs, ys - result.best_fit, "-o")

    ax0.legend()

 
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_storage_displacement.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_storage_displacement.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    if irun > 1:
        plt.close()
if N > 2:
    plt.figure()
    plt.plot(T1_list,marker = 'o', label = 'T1')
    plt.legend()


# %% Ramsey Revival
if 1:#T2
    from single_qubit import Active_Reset_RamseyRevival
    
    expt_cfg={"start": 0, "step":0.1,
              "phase_step": soccfg.deg2reg(0*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":100,
              "reps": 1, 
              "rounds":4000
           }

    config={**hw_cfg,**readout_cfg,**qubit_cfg, **cavity_cfg, **expt_cfg} #combine configs
    config['relax_delay'] = 100
    config['f_ge'] = config['f_ge'] #+0.102
    config['sigma_cav'] = 200
    config['pi_gain_cav'] = 10000
    
    AR = True
    
    print(config)
    
    if AR:
        config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
        config['ar_delay'] =3
        
    # cfg['ro_gain'] = 2000
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    if AR:
        t2p=Active_Reset_RamseyRevival.RamseyRevivalProgram(soccfg, config)
        ro_index = 1
    else:
        # t2p=T2Ramsey.RamseyProgram(soccfg, config)
        ro_index = 0
        
    
    
    # t2p=T2Ramsey.RamseyProgram(soccfg, config)
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
    phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg =True)
    amp = np.abs((avgi[0][ro_index]+1j*avgq[0][ro_index]))    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    # xs=x_pts
    ys=proj
    if AR:
        ys = avgi[0][ro_index]
        
    expt_pts=[soccfg.us2cycles(expt_cfg["start"]) + ii*soccfg.us2cycles(expt_cfg["step"]) for ii in range(expt_cfg["expts"])]
    xs = [soccfg.cycles2us(ii) for ii in expt_pts]
    xs=np.array(xs)
    
    def t2_fit(params, x, data):
        '''
        Exponentially decaying sine fit function: a + b * exp(-c * x) * sin(d * x + e)
    
        parameters:
           ofs
           amp
           tau
           freq
           phi0
        '''
    
        sine = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
        exp = np.exp(-(x / params['tau'].value))
        est = params['ofs'].value + params['amp'].value * exp * sine
        return data - est
    #

    def double_sin_fit(params, x, data):
    #    Double exponentially decaying sine
    #    fit function: of + a1 * exp(-tau1 * x) * sin(f1 * x + phi1) + a2 * exp(-tau2 * x) * cos(f2 * x + phi2)
    
        exp1 = np.exp(-(x / params['tau'].value))
        exp2 = np.exp(-(x / params['tau2'].value))
        sin1 = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
        sin2 = np.sin(2 * np.pi * x * params['freq2'].value + params['phi2'].value)
        est = params['ofs'].value + params['amp'].value * exp1 * sin1 + params['amp2'].value * exp2 * sin2
        return data - est

    double_freq = False
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    ax0.set_title('Ramsey Revival')
    fig.axes[0].plot(xs, ys, 'ks', ms=3, linestyle='-', markerfacecolor='red')

    amp0 = (np.max(ys) - np.min(ys)) / 2
    fftys = np.abs(np.fft.fft(ys - np.average(ys)))
    fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
    f0 = np.abs(fftfs[np.argmax(fftys)])
    print('Delta f estimate: %.03f kHz' % (f0 * 1e6))

    params = lmfit.Parameters()
    params.add('ofs', value=np.average(ys))
    params.add('amp', value=amp0, min=0.001)
    params.add('tau', value=xs[-1], min=0.01, max=2e5)
    params.add('freq', value=f0, min=0)
#    if meas.echotype == ECHO_NONE:
#
#        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
#
#    elif meas.echotype == ECHO_HAHN:
#        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
    if ys[0] < np.average(ys):
        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)
    else:
        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Yingying changed phi0 to checking value of first point
    result = lmfit.minimize(t2_fit, params, args=(xs, ys))
#    lmfit.report_fit(params)
#    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
    lmfit.report_fit(result.params)

    if double_freq == False:
        fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value, result.params['freq'].value*1e3))
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()

    if double_freq == True:

        residues = t2_fit(result.params, xs, ys)
        amp0 = (np.max(residues) - np.min(residues)) / 2
        fftys = np.abs(np.fft.fft(residues - np.average(residues)))
        fftfs = np.fft.fftfreq(len(residues), xs[1]-xs[0])
        f0 = np.abs(fftfs[np.argmax(fftys)])
        # print 'Delta f estimate: %.03f kHz' % (f0 * 1e6)

        params2 = lmfit.Parameters()
        params2.add('ofs', value=amp0)
        params2.add('amp', value=amp0, min=0)
        params2.add('tau', value=xs[-1], min=0.001, max=200000)
        params2.add('freq', value=f0, min=0)
        params2.add('phi0', value=np.pi/2.0, min=-1.2*np.pi, max=1.2*np.pi)
        result = lmfit.minimize(t2_fit, params2, args=(xs, residues))
        lmfit.report_fit(result.params)
#        fig.axes[1].plot(xs/1e3, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value/1000, result.params['freq'].value*1e6))
        fig.axes[1].legend()

        params3 = lmfit.Parameters()
        params3.add('ofs', value=params['ofs'].value)
        params3.add('amp', value=params['amp'].value, min=0, max=params['amp'].value*2)
        params3.add('tau', value=params['tau'].value, min=0.001, max=200000)
        params3.add('freq', value=params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi0', value=params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
        params3.add('amp2', value=result.params['amp'].value, min=0, max=params['amp'].value*2)
        # params3.add('tau2', value=result.params['tau'].value, min=0.001, max=200000)
        params3.add('tau2', expr = 'tau')
        params3.add('freq2', value=result.params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi2', value=result.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)

        result = lmfit.minimize(double_sin_fit, params3, args=(xs,ys))
        lmfit.report_fit(result.params)
        text = 'Fit, tau1=%.03f us, df1=%.03f kHz, amp1=%.03f \nFit, tau2=%.03f us, df2=%.03f kHz, amp2=%.03f'%(
            result.params['tau'].value, result.params['freq'].value*1e3, result.params['amp'].value, 
            result.params['tau2'].value, result.params['freq2'].value*1e3, result.params['amp2'].value)
        fig.axes[0].plot(xs, -double_sin_fit(result.params, xs, 0), label=text)
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, double_sin_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()
       # return params3
        print((result.params['freq'].value*1e3 + result.params['freq2'].value*1e3)/2)
        delta_f = abs(result.params['freq'].value*1e3 - result.params['freq2'].value*1e3)
        print(2/delta_f/4*1e3)
        
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_RamseyRevival.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_RamseyRevival.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)



# %% wigner inner sweep
if 1:#T2
    from single_qubit import Active_Reset_Wigner
    
    # expt_cfg={"start": 0, "step": 0.013,
    #           "phase_step": soccfg.deg2reg(0*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
    #          "expts":100,
    #           "reps": 1, 
    #           "rounds":2000
    #        }
    
    expt_cfg = {
        "delay" : 2.35,
        "g_start": 100,  # [DAC units]
        "g_stop": 10100,  # [DAC units]
        "g_expts": 31,
    
        "phi_start": 0,  # --degrees
        "phi_stop":  360,  # --degrees
        "phi_expts": 9,
        
        "reps": 1, 
        "rounds":2000
        }

    config={**hw_cfg,**readout_cfg,**qubit_cfg, **cavity_cfg, **expt_cfg} #combine configs
    config['relax_delay'] = 100
    config['sigma_cav'] = 100
    
    cav_gains = np.linspace(10000,0, 11)
    
    for cav_gain in cav_gains:
        
        
        config['pi_gain_cav'] = int(cav_gain)
        
        AR = True
        
        print(config)
        
        if AR:
            config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
            config['ar_delay'] =3
            
        # cfg['ro_gain'] = 2000
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
        if AR:
            t2p=Active_Reset_Wigner.Wigner(soccfg, config)
            ro_index = 1
        else:
            # t2p=T2Ramsey.RamseyProgram(soccfg, config)
            ro_index = 0
            
        
        # print(t2p)
        
    
        x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
        phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg =True)
        amp = np.abs((avgi[0][ro_index]+1j*avgq[0][ro_index]))    
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        # xs=x_pts
        ys=proj
        if AR:
            ys = avgi[0][ro_index]
            
       
        fig, axes = plt.subplots(subplot_kw=dict(projection='polar'))
    
        r, theta = np.meshgrid(radians(t2p.get_expt_pts()[1]), t2p.get_expt_pts()[0])
    
        pcm = axes.pcolormesh(r,theta, ys.T, shading="Auto", cmap="RdBu")
        # axes.set_xlabel("Phase(deg)")
        # axes.set_ylabel("Gain")
        # axes.set_title("I data")
        plt.colorbar(pcm, ax=axes)
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_wigner.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)    
        
        DataALL=np.column_stack([r,theta,ys.T])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_wigner.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, DataALL)    
        
# %% wigner outter sweep
if 1:#T2
    from single_qubit import Active_Reset_Wigner_single_point
    
    # expt_cfg={"start": 0, "step": 0.013,
    #           "phase_step": soccfg.deg2reg(0*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
    #          "expts":100,
    #           "reps": 1, 
    #           "rounds":2000
    #        }
    
    expt_cfg = {
        "delay" : 2.35,                
        "reps": 10000, 
        "rounds":1
        }

    config={**hw_cfg,**readout_cfg,**qubit_cfg, **cavity_cfg, **expt_cfg} #combine configs
    config['relax_delay'] = 100
    config['sigma_cav'] = 100
    
    cav_gains = np.linspace(0,20000, 5)
    wigner_gains = np.linspace(0,30000,21)
    wigner_phases = np.linspace(0,360,31)
    config['sigma_cav'] =soccfg.us2cycles(0.025, gen_ch=4)

    
    results_I = np.zeros([len(wigner_gains), len(wigner_phases)])
    
    for cav_gain in cav_gains:                        
        config['pi_gain_cav'] = int(cav_gain)
        
        AR = True
        
        
        if AR:
            config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
            config['ar_delay'] =3
        print(config)

        for igain, wigner_gain in enumerate(wigner_gains):                        
            for iphase, wigner_phase in enumerate(wigner_phases):                        

                config['wigner_gain'] = int(wigner_gain)
                config['wigner_phase'] = soccfg.deg2reg(wigner_phase,gen_ch=config['cavity_ch'])
                # cfg['ro_gain'] = 2000
                # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
                if AR:
                    t2p=Active_Reset_Wigner_single_point.Wigner(soccfg, config)
                    ro_index = 1
                else:
                    ro_index = 0
                    
                
                # print(t2p)
                
            
                avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=False)
                phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg =True)
                amp = np.abs((avgi[0][ro_index]+1j*avgq[0][ro_index]))    
                vproj = (e_average - g_average)/np.abs(e_average - g_average)
                proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
                proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
                # xs=x_pts
                ys=proj
                results_I[igain][iphase] = proj
                if AR:
                    results_I[igain][iphase] = avgi[0][ro_index]
            
       
        fig, axes = plt.subplots(subplot_kw=dict(projection='polar'))
    
        r, theta = np.meshgrid(radians(wigner_phases), wigner_gains)
    
        pcm = axes.pcolormesh(r,theta, results_I, shading="Auto", cmap="RdBu")
        # axes.set_xlabel("Phase(deg)")
        # axes.set_ylabel("Gain")
        # axes.set_title("I data")
        plt.colorbar(pcm, ax=axes)
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_wigner.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)    
        
        DataALL=np.column_stack([r,theta,ys])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_wigner.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, DataALL)    

#%%Parity without active reset

from single_qubit import T2Ramsey


class ParityMonitor_no_reset_Program(qk.RAveragerProgram):        
    def initialize(self):
        cfg=self.cfg
        
        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_gain=self.sreg(cfg["qubit_ch"], "gain")   # get frequency register for qubit_ch  
        
        self.r_gain2=4
        self.regwi(self.q_rp, self.r_gain2, cfg["start"])        
        if cfg['active_reset']:
            self.r_thresh = 6
            self.regwi(0,self.r_thresh,config["reset_threshold"])
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=1) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=2) #Qubit
        for ch in [0]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        self.f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # add qubit and readout pulses to respective channels
        self.add_gauss(ch=cfg["qubit_ch"], name="gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        self.piPulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi_gain"], 
                                     waveform="gauss4w")
        self.set_pulse_registers(**self.piPulse_kw)


        self.add_gauss(ch=cfg["qubit_ch"], name="gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        self.Xpi2Pulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi2_gain"], 
                                     waveform="gauss4w")
        self.set_pulse_registers(**self.Xpi2Pulse_kw)

        self.add_gauss(ch=cfg["qubit_ch"], name="gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        self.Ypi2Pulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                     phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi2_gain"], 
                                     waveform="gauss4w")
        self.set_pulse_registers(**self.Ypi2Pulse_kw)        
        
        
        
        self.mYpi2Pulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                     phase=self.deg2reg(-90, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi2_gain"], 
                                     waveform="gauss4w")
        self.set_pulse_registers(**self.mYpi2Pulse_kw)    
        
        
        
        
        # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
        #                          waveform="qubit")
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])        
        
        self.sync_all(self.us2cycles(500))
    
    def body(self):

        self.setup_and_pulse(**self.Xpi2Pulse_kw)
        self.sync_all(self.cfg['parity_delay'])
        self.setup_and_pulse(**self.Ypi2Pulse_kw)
        
    
        
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        if self.cfg['active_reset']:
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                  )
            
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            # self.wait_all(200)
            self.read(0,0,"lower",2)
            self.read(0,0,"upper",3)
    
            
            self.condj(0,2,'<',self.r_thresh,'after_reset1')  # when the conditional statement is False, play the pulse below, otherwise skip it

            self.setup_and_pulse(**self.piPulse_kw)
            # self.sync_all(self.us2cycles(0.05))
            # self.pulse(ch=self.cfg["qubit_ch"])
            self.label('after_reset1')  
        else:
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg['ar_delay'])
                  )
            
            
            
              
        # self.setup_and_pulse(**self.Xpi2Pulse_kw)
        # self.sync_all(self.cfg['parity_delay'])
        # self.setup_and_pulse(**self.mYpi2Pulse_kw)
        
    
        
        # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        # if self.cfg['active_reset']:
        #     self.measure(pulse_ch=self.cfg["ro_ch"], 
        #           adcs=[0],
        #           adc_trig_offset=self.cfg["adc_trig_offset"],
        #           )
            
        #     self.wait_all(200) # pause until 200 clocks past the end of the readout window
        #     self.sync_all(self.us2cycles(self.cfg['ar_delay']))
        #     # self.wait_all(200)
        #     self.read(0,0,"lower",2)
        #     self.read(0,0,"upper",3)
    
            
        #     self.condj(0,2,'<',self.r_thresh,'after_reset2')  # when the conditional statement is False, play the pulse below, otherwise skip it

        #     self.setup_and_pulse(**self.piPulse_kw)
        #     # self.sync_all(self.us2cycles(0.05))
        #     # self.pulse(ch=self.cfg["qubit_ch"])
        #     self.label('after_reset2')  
        # else:
        #     self.measure(pulse_ch=self.cfg["ro_ch"], 
        #           adcs=[0],
        #           adc_trig_offset=self.cfg["adc_trig_offset"],
        #           wait=True,
        #           syncdelay=self.us2cycles(self.cfg['ar_delay'])
        #           )
    def update(self):
        self.mathi(self.q_rp, self.r_gain2, self.r_gain2, '+', self.cfg["step"]) # update frequency list index
            
    def acquire(self,soc, load_pulses=True, progress=False, debug=False,readouts_per_experiment = 1):
        super().acquire(soc, load_pulses=load_pulses, progress=progress, debug=debug, readouts_per_experiment = readouts_per_experiment)
        return self.collect_shots()
        
    def collect_shots(self):
        # shots_i0=self.di_buf[0].reshape((self.cfg['readouts_per_experiment'],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q0=self.dq_buf[0].reshape((self.cfg['readouts_per_experiment'],self.cfg["reps"]))/self.cfg['ro_length']
        shots_i0=self.di_buf[0].reshape((self.cfg["reps"], self.cfg['readouts_per_experiment']))/self.cfg['ro_length']
        shots_q0=self.dq_buf[0].reshape((self.cfg["reps"], self.cfg['readouts_per_experiment']))/self.cfg['ro_length']
        # shots_i1=self.di_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q1=self.dq_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_i0=self.di_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q0=self.dq_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        print(np.shape(self.di_buf))
        # print(self.di_buf)
        # shots_i1=[0]
        # shots_q1=[0]
        return shots_i0.T,shots_q0.T
    
N = 10
parity_navg = 200000
T2_nsample = 100
save_proj = np.zeros(T2_nsample)
save_freq1 =  np.zeros(N)
save_freq1_err =  np.zeros(N) + 100
save_freq2 =  np.zeros(N)
save_freq2_err =  np.zeros(N) + 100

save_tau =  np.zeros(N)
save_tau_err =  np.zeros(N) 
save_tau_psd = np.zeros(N)

start_time = datetime.now()

for irun in np.arange(N):
    time.sleep(30)
    print('irun = ', irun)
    plt.close('all')
    expt_cfg={"start": 0, "step": 0.2,
              "phase_step": soccfg.deg2reg(6*360/T2_nsample,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":T2_nsample,
              "reps": 1, 
              "rounds":200
           }
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    if irun == 0:
        # config['f_ge'] = 4819.8
        qubit_cfg['f_ge'] = config['f_ge']
    detun = 6/expt_cfg['step']/expt_cfg['expts'] * 1e3 #in kHz
    
    print(config)
    
    t2p=T2Ramsey.RamseyProgram(soccfg, config)
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True, debug=False)
    phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
    amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    # xs=x_pts
    ys=proj
    expt_pts=[soccfg.us2cycles(expt_cfg["start"]) + ii*soccfg.us2cycles(expt_cfg["step"]) for ii in range(expt_cfg["expts"])]
    xs = [soccfg.cycles2us(ii) for ii in expt_pts]
    xs=np.array(xs)
    t2_xs = xs
    save_proj = np.column_stack([save_proj,proj])
   
    def t2_fit(params, x, data):
        '''
        Exponentially decaying sine fit function: a + b * exp(-c * x) * sin(d * x + e)
    
        parameters:
           ofs
           amp
           tau
           freq
           phi0
        '''
    
        sine = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
        exp = np.exp(-(x / params['tau'].value))
        est = params['ofs'].value + params['amp'].value * exp * sine
        return data - est
    #

    def double_sin_fit(params, x, data):
    #    Double exponentially decaying sine
    #    fit function: of + a1 * exp(-tau1 * x) * sin(f1 * x + phi1) + a2 * exp(-tau2 * x) * cos(f2 * x + phi2)
    
        exp1 = np.exp(-(x / params['tau'].value))
        exp2 = np.exp(-(x / params['tau2'].value))
        sin1 = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
        sin2 = np.sin(2 * np.pi * x * params['freq2'].value + params['phi2'].value)
        est = params['ofs'].value + params['amp'].value * exp1 * sin1 + params['amp2'].value * exp2 * sin2
        return data - est

    double_freq = True
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    ax0.set_title('T2')
    fig.axes[0].plot(xs, ys, 'ks', ms=3, linestyle='-', markerfacecolor='red')

    amp0 = (np.max(ys) - np.min(ys)) / 2
    fftys = np.abs(np.fft.fft(ys - np.average(ys)))
    fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
    f0 = np.abs(fftfs[np.argmax(fftys)])
    print('Delta f estimate: %.03f kHz' % (f0 * 1e6))

    params = lmfit.Parameters()
    params.add('ofs', value=np.average(ys))
    params.add('amp', value=amp0, min=0.001)
    params.add('tau', value=xs[-1], min=0.01, max=2e5)
    params.add('freq', value=f0, min=0)
#    if meas.echotype == ECHO_NONE:
#
#        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
#
#    elif meas.echotype == ECHO_HAHN:
#        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
    if ys[0] < np.average(ys):
        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)
    else:
        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Yingying changed phi0 to checking value of first point
    result = lmfit.minimize(t2_fit, params, args=(xs, ys))
#    lmfit.report_fit(params)
#    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
    lmfit.report_fit(result.params)

    if double_freq == False:
        fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value, result.params['freq'].value*1e3))
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()

    if double_freq == True:

        residues = t2_fit(result.params, xs, ys)
        amp0 = (np.max(residues) - np.min(residues)) / 2
        fftys = np.abs(np.fft.fft(residues - np.average(residues)))
        fftfs = np.fft.fftfreq(len(residues), xs[1]-xs[0])
        f0 = np.abs(fftfs[np.argmax(fftys)])
        # print 'Delta f estimate: %.03f kHz' % (f0 * 1e6)

        params2 = lmfit.Parameters()
        params2.add('ofs', value=amp0)
        params2.add('amp', value=amp0, min=0)
        params2.add('tau', value=xs[-1], min=0.001, max=200000)
        params2.add('freq', value=f0, min=0)
        params2.add('phi0', value=np.pi/2.0, min=-1.2*np.pi, max=1.2*np.pi)
        result = lmfit.minimize(t2_fit, params2, args=(xs, residues))
        lmfit.report_fit(result.params)
#        fig.axes[1].plot(xs/1e3, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value/1000, result.params['freq'].value*1e6))
        fig.axes[1].legend()

        params3 = lmfit.Parameters()
        params3.add('ofs', value=params['ofs'].value)
        params3.add('amp', value=params['amp'].value, min=0, max=params['amp'].value*2)
        params3.add('tau', value=params['tau'].value, min=0.001, max=200000)
        params3.add('freq', value=params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi0', value=params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
        # params3.add('amp2', value=result.params['amp'].value, min=0, max=params['amp'].value*2)
        # params3.add('tau2', value=result.params['tau'].value, min=0.001, max=200000)
        params3.add('amp2', expr = 'amp')
        params3.add('tau2', expr = 'tau')
        params3.add('freq2', value=result.params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi2', value=result.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)

        result = lmfit.minimize(double_sin_fit, params3, args=(xs,ys))
        lmfit.report_fit(result.params)
        text = 'Fit, tau1=%.03f us, df1=%.03f kHz, amp1=%.03f \nFit, tau2=%.03f us, df2=%.03f kHz, amp2=%.03f'%(
            result.params['tau'].value, result.params['freq'].value*1e3, result.params['amp'].value, 
            result.params['tau2'].value, result.params['freq2'].value*1e3, result.params['amp2'].value)
        fig.axes[0].plot(xs, -double_sin_fit(result.params, xs, 0), label=text)
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, double_sin_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()
       # return params3
    fit_avg_f = (result.params['freq'].value*1e3 + result.params['freq2'].value*1e3)/2
    print(fit_avg_f)
    delta_f = abs(result.params['freq'].value*1e3 - result.params['freq2'].value*1e3)
    parity_delay = 2/delta_f/4*1e3  # in us
    print(parity_delay)
    save_freq1[irun] = result.params['freq'].value + config['f_ge']
    save_freq1_err[irun] = result.params['freq'].stderr
    save_freq2[irun] = result.params['freq2'].value + config['f_ge']
    save_freq2_err[irun] = result.params['freq2'].stderr
    if fit_avg_f - detun < 200:
        qubit_cfg['f_ge'] = config['f_ge'] - (fit_avg_f - detun)/1000
    # qubit_cfg['f_ge'] = config['f_ge'] - ()

    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T2_%s.png'%(time.strftime('%Y%m%d/%H%M%S', date),irun))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2_%s.txt'%(time.strftime('%Y%m%d/%H%M%S', date),irun))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    
    
    if delta_f > 50 and delta_f < 170:
    # if delta_f > 50:
        expt_cfg={
                "start":0, "step":0, "expts":1, "reps": parity_navg,'parity_delay': soccfg.us2cycles(parity_delay),
                'active_reset': False,'readouts_per_experiment':1
               }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        config['ar_delay'] = 5
        if config['active_reset']:
            config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
             # us
        # config["threshold"] = 1
        print(config)        
        parity=ParityMonitor_no_reset_Program(soccfg, config)
        avgi,avgq = parity.acquire(soc, load_pulses=True, progress=True,readouts_per_experiment=config['readouts_per_experiment'])
        
        # phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
        # amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
        # vproj = (e_average - g_average)/np.abs(e_average - g_average)
        # proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        # proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        phase = np.angle(np.exp(1j*1)*(avgi[0]+1j*avgq[0]), deg =True)
        amp = np.abs(np.exp(1j*1)*(avgi[0]+1j*avgq[0]))
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0]+1j*avgq[0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
        
        
        plot_average = 10
        plot_point = 4000
        if config['active_reset']:
            pulse_time = ((config['sigma']*4*3 + 200 + config['ro_length']*1.4 )*2.3 *1e-3 + parity_delay+ config['ar_delay']) *config['readouts_per_experiment']*1e-3
        else:
            pulse_time = ((config['sigma']*4*2 + config['ro_length']*1.4 )*2.3 *1e-3 + 0.05 + parity_delay+ config['ar_delay']) *config['readouts_per_experiment']*1e-3
        
        # pulse_time = (parity_run_time + parity_delay*2)*1e-3
        xs = np.arange(len(proj)) * pulse_time
        ys = proj
        
       
        plt.figure(figsize = (13,3))
        plt.subplot(111,title="parity", xlabel="time (ms)", ylabel="")

        plt.plot(xs[:plot_point],ys[:plot_point],'o',markersize = 0.8)
        # plt.plot(moving_average(xs[:plot_point],plot_average),moving_average(ys[:plot_point],plot_average))
        # plt.plot(xs,np.array(ys > np.abs(g_average - e_average)/2,dtype = int) *np.abs(g_average - e_average) ,'o-',markersize = 3)
        plt.plot(xs[:plot_point],np.abs(np.diff(proj))[:plot_point],'o',markersize = 0.8, label = 'diff')
        plt.plot(moving_average(xs[:plot_point],plot_average),moving_average(np.abs(np.diff(proj))[:plot_point],plot_average))
        
        # plt.plot(range(expt_pts),avgi[0][1], 'o-', label="post-reset")
        plt.axhline(y=0,color = 'b', label ='g')
        plt.axhline(y=np.abs(g_average - e_average),color = 'r',label = 'e')
        plt.legend()
    
    
    
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_parity_no_reset_%s.png'%(time.strftime('%Y%m%d/%H%M%S', date),irun))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([xs,proj])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_parity_no_reset_%s.txt'%(time.strftime('%Y%m%d/%H%M%S', date),irun))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        
        fig = pl.figure()
        n_lags = 1000
        x_lags = xs[0:n_lags]
        labels = ['g, odd','g, even','average']
        thre_oe = [np.abs(g_average - e_average)/2, np.abs(g_average - e_average)/2,0]
        for iraw, raw_proj in enumerate([np.abs(np.diff(proj))]):
            # raw_proj_d = raw_proj > thre_oe[iraw]
            
            ys = autocorr(raw_proj,np.arange(n_lags))
            pl.plot(x_lags[1:],ys[1:] ,'o', label = labels[iraw])
            
            params = lmfit.Parameters()
            params.add('ofs', value=np.min(ys))
            params.add('amplitude', value=np.max(ys))
            params.add('tau', value=x_lags[-1]/2.0, min=0.0)
            result = lmfit.minimize(exp_decay, params, args=(x_lags[7:], ys[7:]))
    #        lmfit.report_fit(params)
    #        result2 = lmfit.minimize(exp_decay, result.params, args=(xs,ys))
            lmfit.report_fit(result.params)
            if  result.params['tau'].stderr is not None:
                text = 'Fit, tau = %.03f ms +/- %.03f ms\n parity lifetime = %.03f ms'%(result.params['tau'].value, result.params['tau'].stderr,2*result.params['tau'].value,)
            else:
                text = 'Fit, tau = %.03f ms\n parity lifetime = %.03f ms'%(result.params['tau'].value,2*result.params['tau'].value,)

            fig.axes[0].plot(x_lags[1:], -exp_decay(result.params, x_lags, 0)[1:], label=text)
            fig.axes[0].legend(loc=0)
            fig.axes[0].set_ylabel('Intensity [AU]')
            fig.axes[0].set_xlabel('Time [ms]')
            # fig.axes[1].plot(x_lags, exp_decay(result.params, x_lags, ys), marker='s')

        save_tau[irun] = result.params['tau'].value
        save_tau_err[irun] = result.params['tau'].stderr
        fn = os.path.join(r'C:\_Data', 'images/%s_parity_tau_fit_%s.png'%(time.strftime('%Y%m%d/%H%M%S', date),irun))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)  
        

        
        
        t = xs*1e-3
        x = np.abs(np.diff(proj))
        
        # t = xs*1e-3
        # x = np.ravel(data7)
        # plt.figure()
        # plt.scatter(xs[0:2000], x[0:2000])
        # plt.plot(t[0:2000]*1e3, x[0:2000],color = 'r' )
        
        
        
        omega = np.fft.fft(x)
        freq = np.fft.fftfreq(x.size, 1)
        
        
        freq, pdensity = signal.periodogram(x)   
            
        xs1=freq*1/(t[1] - t[0])
        ys=pdensity
        
        amp0 = (np.max(ys) - np.min(ys))#/0.9991
        fftys = np.abs(np.fft.fft(ys - np.average(ys)))
        fftfs = np.fft.fftfreq(len(ys), xs1[1]-xs1[0])
        f0 = np.abs(fftfs[np.argmax(fftys)])
        
        def hybrid_psw(params, x, data):
            
            S2L = params['ofs'] +params['amplitude']*params['kappa']/((x**2*np.pi**2+params['kappa']**2))
            est = S2L
            return data - est
        
        params = lmfit.Parameters()
        params.add('ofs',value=0,min=-1e-11)
        params.add('amplitude', value=1e3)
        params.add('kappa', value=100)
        result = lmfit.minimize(hybrid_psw, params, args=(xs1[1:len(xs1)//2], ys[1:len(xs1)//2]))
        lmfit.report_fit(result.params)
        
        F1=result.params['kappa'].value
        T1=1/F1*1e3
        T=round(T1,3)
        
        print('T=',T)
        save_tau_psd[irun] = T
        
        plt.figure()
        plt.legend(loc=0)
        
        # plt.plot(xs1, ys, "-o", linestyle='None',markersize=3)
        plt.plot(xs1[1:], ys[1:], "o",markersize=0.5)
        plt.plot(xs1[1:len(xs1)//2], -hybrid_psw(result.params, xs1[1:len(xs1)//2], 0),label=f'T={str(T)}ms')
        plt.xlabel('Frequency (Hz)', fontsize=14)
        plt.ylabel('Sqp(1/Hz)', fontsize=14)
        # plt.ylim([1e-10,1e-1])
        plt.xscale('log')
        plt.yscale('log')
        plt.legend()
        plt.show()
        
        fn = os.path.join(r'C:\_Data', 'images/%s_fits.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        

# run_time = 42/60
if N > 1:
    # runs = np.arange(N)/(N) * run_time
    runs = np.arange(N)
    X,Y = np.meshgrid(runs,t2_xs)
    Z = save_proj[:,1:]
    plt.figure()
    plt.pcolormesh(X,Y,Z)
    plt.xlabel('Runs')
    plt.ylabel('delay (us)')
    plt.title('T2')
    
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T2_repeat.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)    
    
    
    QB = np.concatenate([X,Y,Z])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2_repeat.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QB)

    pl.figure()
    pl.errorbar(runs, save_freq1[0:N], yerr = save_freq1_err[0:N],fmt = 'o', label = 'fit_freq')
    pl.errorbar(runs, save_freq2[0:N], yerr = save_freq2_err[0:N],fmt = 'o', label = 'fit_freq2')
    pl.legend()
    pl.title('fit T2 freq')
    plt.xlabel('Runs')
    plt.ylabel('freq (MHz)')
    

    fn = os.path.join(r'C:\_Data', 'images/%s_T2_repeat_fit_freq.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)    
        
    

    pl.figure()
    pl.errorbar(runs, save_tau*2, yerr = save_tau_err*2,fmt = 'o', label = 'parity lifetime from autocorr')
    pl.scatter(runs,save_tau_psd, color = 'r',label = 'from psd')

    pl.legend()
    pl.title('parity lifetime')
    plt.xlabel('Runs')
    plt.ylabel('Parity lifetime (ms)')
    plt.ylim(1,20)

    fn = os.path.join(r'C:\_Data', 'images/%s_parity_tau.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)    


# yoko.do_ramp_current(0)





#%%Parity with active reset, with more ro

from single_qubit import T2Ramsey

from single_qubit import Parity_with_reset_multi_ro
    
N = 10
parity_navg = 500000
T2_nsample = 100
save_proj = np.zeros(T2_nsample)
save_freq1 =  np.zeros(N)
save_freq1_err =  np.zeros(N) + 100
save_freq2 =  np.zeros(N)
save_freq2_err =  np.zeros(N) + 100

save_tau =  np.zeros(N)
save_tau_err =  np.zeros(N) 
save_tau_psd = np.zeros(N)


start_time = datetime.now()

for irun in np.arange(N):
    print('irun = ', irun)
    plt.close('all')
    expt_cfg={"start": 0, "step": 0.2,
              "phase_step": soccfg.deg2reg(8*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":T2_nsample,
              "reps": 1, 
              "rounds":200
           }
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    if irun == 0:
        # config['f_ge'] = 4823.3
        qubit_cfg['f_ge'] = config['f_ge'] + 0.1
    detun = 8/expt_cfg['step']/expt_cfg['expts'] * 1e3 #in kHz
    
    
    print(config)
    
    t2p=T2Ramsey.RamseyProgram(soccfg, config)
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True, debug=False)
    phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
    amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    # xs=x_pts
    ys=proj
    expt_pts=[soccfg.us2cycles(expt_cfg["start"]) + ii*soccfg.us2cycles(expt_cfg["step"]) for ii in range(expt_cfg["expts"])]
    xs = [soccfg.cycles2us(ii) for ii in expt_pts]
    xs=np.array(xs)
    t2_xs = xs
    save_proj = np.column_stack([save_proj,proj])
   
    def t2_fit(params, x, data):
        '''
        Exponentially decaying sine fit function: a + b * exp(-c * x) * sin(d * x + e)
    
        parameters:
           ofs
           amp
           tau
           freq
           phi0
        '''
    
        sine = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
        exp = np.exp(-(x / params['tau'].value))
        est = params['ofs'].value + params['amp'].value * exp * sine
        return data - est
    #

    def double_sin_fit(params, x, data):
    #    Double exponentially decaying sine
    #    fit function: of + a1 * exp(-tau1 * x) * sin(f1 * x + phi1) + a2 * exp(-tau2 * x) * cos(f2 * x + phi2)
    
        exp1 = np.exp(-(x / params['tau'].value))
        exp2 = np.exp(-(x / params['tau2'].value))
        sin1 = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
        sin2 = np.sin(2 * np.pi * x * params['freq2'].value + params['phi2'].value)
        est = params['ofs'].value + params['amp'].value * exp1 * sin1 + params['amp2'].value * exp2 * sin2
        return data - est

    double_freq = True
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    ax0.set_title('T2')
    fig.axes[0].plot(xs, ys, 'ks', ms=3, linestyle='-', markerfacecolor='red')

    amp0 = (np.max(ys) - np.min(ys)) / 2
    fftys = np.abs(np.fft.fft(ys - np.average(ys)))
    fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
    f0 = np.abs(fftfs[np.argmax(fftys)])
    print('Delta f estimate: %.03f kHz' % (f0 * 1e6))

    params = lmfit.Parameters()
    params.add('ofs', value=np.average(ys))
    params.add('amp', value=amp0, min=0.001)
    params.add('tau', value=xs[-1], min=0.01, max=2e5)
    params.add('freq', value=f0, min=0)
#    if meas.echotype == ECHO_NONE:
#
#        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
#
#    elif meas.echotype == ECHO_HAHN:
#        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
    if ys[0] < np.average(ys):
        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)
    else:
        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Yingying changed phi0 to checking value of first point
    result = lmfit.minimize(t2_fit, params, args=(xs, ys))
#    lmfit.report_fit(params)
#    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
    lmfit.report_fit(result.params)

    if double_freq == False:
        fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value, result.params['freq'].value*1e3))
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()

    if double_freq == True:

        residues = t2_fit(result.params, xs, ys)
        amp0 = (np.max(residues) - np.min(residues)) / 2
        fftys = np.abs(np.fft.fft(residues - np.average(residues)))
        fftfs = np.fft.fftfreq(len(residues), xs[1]-xs[0])
        f0 = np.abs(fftfs[np.argmax(fftys)])
        # print 'Delta f estimate: %.03f kHz' % (f0 * 1e6)

        params2 = lmfit.Parameters()
        params2.add('ofs', value=amp0)
        params2.add('amp', value=amp0, min=0)
        params2.add('tau', value=xs[-1], min=0.001, max=200000)
        params2.add('freq', value=f0, min=0)
        params2.add('phi0', value=np.pi/2.0, min=-1.2*np.pi, max=1.2*np.pi)
        result = lmfit.minimize(t2_fit, params2, args=(xs, residues))
        lmfit.report_fit(result.params)
#        fig.axes[1].plot(xs/1e3, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value/1000, result.params['freq'].value*1e6))
        fig.axes[1].legend()

        params3 = lmfit.Parameters()
        params3.add('ofs', value=params['ofs'].value)
        params3.add('amp', value=params['amp'].value, min=0, max=params['amp'].value*2)
        params3.add('tau', value=params['tau'].value, min=0.001, max=200000)
        params3.add('freq', value=params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi0', value=params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
        # params3.add('amp2', value=result.params['amp'].value, min=0, max=params['amp'].value*2)
        # params3.add('tau2', value=result.params['tau'].value, min=0.001, max=200000)
        params3.add('amp2', expr = 'amp')
        params3.add('tau2', expr = 'tau')
        params3.add('freq2', value=result.params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi2', value=result.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)

        result = lmfit.minimize(double_sin_fit, params3, args=(xs,ys))
        lmfit.report_fit(result.params)
        text = 'Fit, tau1=%.03f us, df1=%.03f kHz, amp1=%.03f \nFit, tau2=%.03f us, df2=%.03f kHz, amp2=%.03f'%(
            result.params['tau'].value, result.params['freq'].value*1e3, result.params['amp'].value, 
            result.params['tau2'].value, result.params['freq2'].value*1e3, result.params['amp2'].value)
        fig.axes[0].plot(xs, -double_sin_fit(result.params, xs, 0), label=text)
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, double_sin_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()
       # return params3
    fit_avg_f = (result.params['freq'].value*1e3 + result.params['freq2'].value*1e3)/2
    print(fit_avg_f)
    delta_f = abs(result.params['freq'].value*1e3 - result.params['freq2'].value*1e3)
    parity_delay = 2/delta_f/4*1e3  # in us
    print(parity_delay)
    save_freq1[irun] = - result.params['freq'].value + config['f_ge'] + detun/1000
    save_freq1_err[irun] = result.params['freq'].stderr
    save_freq2[irun] = - result.params['freq2'].value + config['f_ge'] + detun/1000
    save_freq2_err[irun] = result.params['freq2'].stderr
    if fit_avg_f - detun < 200:
        qubit_cfg['f_ge'] = config['f_ge'] - (fit_avg_f - detun)/1000
    # qubit_cfg['f_ge'] = config['f_ge'] - ()

    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T2_%s.png'%(time.strftime('%Y%m%d/%H%M%S', date),irun))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2_%s.txt'%(time.strftime('%Y%m%d/%H%M%S', date),irun))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    
    
    if delta_f > 50 and delta_f < 170:
    # if delta_f > 50:
        expt_cfg={
                "start":0, "step":0, "expts":1, "reps": parity_navg,'parity_delay': soccfg.us2cycles(parity_delay),
                'active_reset': True,'readouts_per_experiment':2
               }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        config['ar_delay'] = 5
        if config['active_reset']:
            config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
             # us
        # config["threshold"] = 1
        print(config)        
        areset=Parity_with_reset_multi_ro.ParityMonitorProgram(soccfg, config)
        avgi,avgq = areset.acquire(soc, load_pulses=True, progress=True,readouts_per_experiment=config['readouts_per_experiment'])
        
        # phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
        # amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
        # vproj = (e_average - g_average)/np.abs(e_average - g_average)
        # proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        # proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        phase = np.angle(np.exp(1j*1)*(avgi[0]+1j*avgq[0]), deg =True)
        amp = np.abs(np.exp(1j*1)*(avgi[0]+1j*avgq[0]))
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0]+1j*avgq[0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
        
        
        plot_average = 10
        plot_point = 2000
        if config['active_reset']:
            pulse_time = ((config['sigma']*4*3 + 200 + config['ro_length']*1.4 )*2.3 *1e-3 + parity_delay+ config['ar_delay']) *config['readouts_per_experiment']*1e-3
        else:
            pulse_time = ((config['sigma']*4*3 + config['ro_length']*1.4 )*2.3 *1e-3 + parity_delay+ config['ar_delay']) *config['readouts_per_experiment']*1e-3
        
        # pulse_time = (parity_run_time + parity_delay*2)*1e-3
        xs = np.arange(len(proj)) * pulse_time
        ys = proj
        
        if config['readouts_per_experiment'] == 2:
            plt.figure(figsize = (13,7))
            plt.subplot(311,title="parity", xlabel="time (ms)", ylabel="")
        else:
            plt.figure(figsize = (13,3))
            plt.subplot(111,title="parity", xlabel="time (ms)", ylabel="")
            proj_m = proj * 0
        plt.plot(xs[:plot_point],ys[:plot_point],'o',markersize = 0.8)
        plt.plot(moving_average(xs[:plot_point],plot_average),moving_average(ys[:plot_point],plot_average))
        # plt.plot(xs,np.array(ys > np.abs(g_average - e_average)/2,dtype = int) *np.abs(g_average - e_average) ,'o-',markersize = 3)
        # plt.plot(range(expt_pts),avgi[0][1], 'o-', label="post-reset")
        plt.axhline(y=0,color = 'b', label ='g, odd')
        plt.axhline(y=np.abs(g_average - e_average),color = 'r',label = 'e, even')
        plt.legend()
        
        if config['readouts_per_experiment'] == 2:
        
            proj_v = avgi[1]+1j*avgq[1] - g_average
            proj_m = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
            # xs = np.arange(len(proj)) * 14e-3
            ys = proj_m
            # plt.figure()
            plt.subplot(312,title="parity", xlabel="time (ms)", ylabel="")
            plt.plot(xs[:plot_point],ys[:plot_point],'o',markersize = 0.8)
            plt.plot(moving_average(xs[:plot_point],plot_average),moving_average(ys[:plot_point],plot_average))
            # plt.plot(xs,np.array(ys > np.abs(g_average - e_average)/2,dtype = int) *np.abs(g_average - e_average) ,'o-',markersize = 3)
            # plt.plot(range(expt_pts),avgi[0][1], 'o-', label="post-reset")
            plt.axhline(y=0,color = 'b', label ='g, even')
            plt.axhline(y=np.abs(g_average - e_average),color = 'r',label = 'e, odd')
            plt.legend()
        
            ys = proj - proj_m
            plt.subplot(313,title="parity", xlabel="time (ms)", ylabel="")
            plt.plot(xs[:plot_point],ys[:plot_point],'o',markersize = 0.8)
            plt.plot(moving_average(xs[:plot_point],plot_average),moving_average(ys[:plot_point],plot_average))
            # plt.plot(xs,(np.array((ys > 0),dtype = int)-0.5)*2 *np.abs(g_average - e_average) ,'o-',markersize =3)
            # plt.plot(range(expt_pts),avgi[0][1], 'o-', label="post-reset")
            plt.axhline(y=-np.abs(g_average - e_average),color = 'b', label =' odd')
            plt.axhline(y=np.abs(g_average - e_average),color = 'r',label = ' even')
            plt.legend()
    
    
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_parity_multi_ro_%s.png'%(time.strftime('%Y%m%d/%H%M%S', date),irun))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([xs,proj, proj_m,proj-proj_m])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_parity_multi_ro_%s.txt'%(time.strftime('%Y%m%d/%H%M%S', date),irun))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        
        fig = pl.figure()
        n_lags = 350
        x_lags = xs[0:n_lags]
        labels = ['g, odd','g, even','average']
        thre_oe = [np.abs(g_average - e_average)/2, np.abs(g_average - e_average)/2,0]
        for iraw, raw_proj in enumerate([proj, proj_m,proj-proj_m]):
            # raw_proj_d = raw_proj > thre_oe[iraw]
            
            ys = autocorr(raw_proj,np.arange(n_lags))
            pl.plot(x_lags,ys ,'o', label = labels[iraw])
            
            params = lmfit.Parameters()
            params.add('ofs', value=np.min(ys))
            params.add('amplitude', value=np.max(ys))
            params.add('tau', value=x_lags[-1]/2.0, min=0.0)
            result = lmfit.minimize(exp_decay, params, args=(x_lags[2:], ys[2:]))
    #        lmfit.report_fit(params)
    #        result2 = lmfit.minimize(exp_decay, result.params, args=(xs,ys))
            lmfit.report_fit(result.params)
            if  result.params['tau'].stderr is not None:
                text = 'Fit, tau = %.03f ms +/- %.03f ms '%(result.params['tau'].value, result.params['tau'].stderr)
                if iraw ==2:
                    text = 'Fit, tau = %.03f ms +/- %.03f ms\n parity lifetime = %.03f ms'%(result.params['tau'].value, result.params['tau'].stderr,2*result.params['tau'].value,)
            else:
                text = 'Fit, tau = %.03f ms '%(result.params['tau'].value)
                if iraw ==2:
                    text = 'Fit, tau = %.03f ms\n parity lifetime = %.03f ms'%(result.params['tau'].value,2*result.params['tau'].value,)

            fig.axes[0].plot(x_lags, -exp_decay(result.params, x_lags, 0), label=text)
            fig.axes[0].legend(loc=0)
            fig.axes[0].set_ylabel('Intensity [AU]')
            fig.axes[0].set_xlabel('Time [ms]')
            # fig.axes[1].plot(x_lags, exp_decay(result.params, x_lags, ys), marker='s')

        save_tau[irun] = result.params['tau'].value
        save_tau_err[irun] = result.params['tau'].stderr
        fn = os.path.join(r'C:\_Data', 'images/%s_parity_tau_fit_%s.png'%(time.strftime('%Y%m%d/%H%M%S', date),irun))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)        

        t = xs*1e-3
        x = np.ravel(proj-proj_m)
        
        # t = xs*1e-3
        # x = np.ravel(data7)
        plt.figure()
        # plt.scatter(xs[0:2000], x[0:2000])
        # plt.plot(t[0:2000]*1e3, x[0:2000],color = 'r' )
        
        
        
        omega = np.fft.fft(x)
        freq = np.fft.fftfreq(x.size, 1)
        
        
        freq, pdensity = signal.periodogram(x)   
            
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
        params.add('amplitude', value=1e5)
        params.add('kappa', value=120)
        result = lmfit.minimize(hybrid_psw, params, args=(xs1[1:len(xs1)//2], ys[1:len(xs1)//2]))
        lmfit.report_fit(result.params)
        
        F1=result.params['kappa'].value
        T1=1/F1*1e3
        T=round(T1,3)
        
        print('T=',T)
        save_tau_psd[irun] =T1
        
        plt.figure()
        plt.legend(loc=0)
        
        # plt.plot(xs1, ys, "-o", linestyle='None',markersize=3)
        plt.plot(xs1[1:], ys[1:], "-o",markersize=4)
        plt.plot(xs1[1:len(xs1)//2], -hybrid_psw(result.params, xs1[1:len(xs1)//2], 0),label=f'T={str(T)}ms')
        plt.xlabel('Frequency (Hz)', fontsize=14)
        plt.ylabel('Sqp(1/Hz)', fontsize=14)
        # plt.ylim([1e-10,1e-1])
        plt.xscale('log')
        plt.yscale('log')
        plt.legend()
        plt.show()
        
        fn = os.path.join(r'C:\_Data', 'images/%s_fits.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        

    
end_time = datetime.now()
run_time = ((end_time-start_time).seconds + (end_time-start_time).microseconds*1e-6)/3600
# run_time = 42/60
if N > 1:
    runs = np.arange(N)/(N) * run_time
    X,Y = np.meshgrid(runs,t2_xs)
    Z = save_proj[:,1:]
    plt.figure()
    plt.pcolormesh(X,Y,Z)
    plt.xlabel('time (h)')
    plt.ylabel('delay (us)')
    plt.title('T2')
    
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T2_repeat.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)    
    
    
    QB = np.concatenate([X,Y,Z])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2_repeat.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QB)

    pl.figure()
    pl.errorbar(runs, save_freq1[0:N], yerr = save_freq1_err[0:N],fmt = 'o', label = 'fit_freq')
    pl.errorbar(runs, save_freq2[0:N], yerr = save_freq2_err[0:N],fmt = 'o', label = 'fit_freq2')
    pl.legend()
    pl.title('fit T2 freq')
    plt.xlabel('time (h)')
    plt.ylabel('freq (MHz)')
    

    fn = os.path.join(r'C:\_Data', 'images/%s_T2_repeat_fit_freq.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)    
        
    

    pl.figure()
    pl.errorbar(runs, save_tau*2, yerr = save_tau_err*2,fmt = 'o', label = 'parity lifetime from auto corr')
    pl.scatter(runs,save_tau_psd, color = 'r',label = 'from psd')

    pl.legend()
    # pl.ylim(1,15)
    pl.title(' parity lifetime')
    plt.xlabel('time (h)')
    plt.ylabel('ms')
    

    fn = os.path.join(r'C:\_Data', 'images/%s_parity_tau.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)    

#%% Converting parity w/out active reset --> w/ AR
import numpy as np
import matplotlib.pyplot as plt    

# rawdatatotal1 = np.loadtxt(r'C:\_Data\datas\20240311\101437_parity_no_reset_8.txt')
# print(len(rawdatatotal1))

#%% Above pt 2
rawdatatotal1 = np.loadtxt(r'C:\_Data\datas\20240311\smootheddataT100.txt')
time = rawdatatotal1[0:int(len(rawdatatotal1)/2)-1]
rawdata = rawdatatotal1[int(len(rawdatatotal1)/2):int(len(rawdatatotal1))-1]


# time = rawdatatotal1[0:int(len(rawdatatotal1)/2)-1]
# rawdata = rawdatatotal1[int(len(rawdatatotal1)/2):int(len(rawdatatotal1))-1]

plt.figure(figsize = (16,5))

plotlength = 5000
e = np.linspace(6,6,plotlength)
g = np.linspace(0,0,plotlength)


# plt.plot(time[0:plotlength], rawdata[0:plotlength], label = 'raw data')
# plt.plot(time[0:plotlength], g, '-r', label = 'g')
# plt.plot(time[0:plotlength], e,'-g', label = 'e')
# plt.legend()
# plt.xlabel('time(ms)')
# plt.ylabel('RO')
# plt.grid()
# plt.title('Raw Data')
# plt.show()


#creating the two types of correlated data, one squared and one absolute valued

correlations = []
correlations1 = []
def autocorr1(x1,x2):
  return (abs((x2-x1)))**2
def autocorr2(x1, x2):
  return abs(x2-x1)

for i in range(len(time)-1):
  corr = autocorr1(rawdata[i], rawdata[i+1])
  corr1 = autocorr2(rawdata[i], rawdata[i+1])
  correlations.append(corr)
  correlations1.append(corr1)


# e2 = np.linspace(36,36,plotlength)


#plotting just the squared data:

# plt.figure(figsize = (16,5))
# plt.plot(time[0:plotlength], correlations[0:plotlength], label = 'correlation')
# #plt.plot(time[0:plotlength], correlations1[0:plotlength], label = 'correlation')
# plt.plot(time[0:plotlength], g, '-r', label = 'g')
# plt.plot(time[0:plotlength], e2,'-g', label = 'e')
# plt.legend()
# plt.title('Correlations subtracted and squared')
# plt.xlabel('time(ms)')
# plt.ylabel('RO correlation')
# plt.grid()
# plt.show()

# plt.figure(figsize = (16,5))
# #plt.plot(time[0:plotlength], correlations[0:plotlength], label = 'correlation')
# plt.plot(time[0:plotlength], correlations1[0:plotlength], label = 'correlation')
# plt.plot(time[0:plotlength], g, '-r', label = 'g')
# plt.plot(time[0:plotlength], e,'-g', label = 'e')
# plt.legend()
# plt.title('Correlations subtracted and absolute value taken')
# plt.xlabel('time(ms)')
# plt.ylabel('RO correlation')
# plt.grid()
# plt.show()

#smoothing correlated, squared data:


# window_size = 15
# i = 0
# moving_averages = []

# # Loop through the correlated data
# while i < len(correlations) - window_size + 1:

#     # Store elements from i to i+window_size
#     # in list to get the current window
#     window = correlations[i : i + window_size]

#     # Calculate the average of current window
#     window_average = round(sum(window)/window_size, 4)

#     # Store the average of current
#     # window in moving average list
#     moving_averages.append(window_average)

#     # Shift window to right by one position
#     i += 1

# plt.figure(figsize = (16,5))
# #plt.plot(time[0:plotlength], correlations[0:plotlength], label = 'correlation')
# plt.plot(time[0:plotlength], moving_averages[0:plotlength], label = 'smoothed correlation')
# plt.plot(time[0:plotlength], g, '-r', label = 'g')
# plt.plot(time[0:plotlength], e2,'-g', label = 'e')
# plt.legend()
# plt.title('Smoothed squared data')
# plt.xlabel('time(ms)')
# plt.ylabel('RO correlation')
# plt.grid()
# plt.show()

#smoothing correlated, absolute value data:


# i = 0
# moving_averages1 = []

# # Loop through the abs value data

# while i < len(correlations1) - window_size + 1:

#     # Store elements from i to i+window_size
#     # in list to get the current window
#     window = correlations1[i : i + window_size]

#     # Calculate the average of current window
#     window_average = round(sum(window) / window_size, 4)

#     # Store the average of current
#     # window in moving average list
#     moving_averages1.append(window_average)

#     # Shift window to right by one position
#     i += 1

# plt.figure(figsize = (16,5))
# #plt.plot(time[0:plotlength], correlations[0:plotlength], label = 'correlation')
# plt.plot(time[0:plotlength], moving_averages1[0:plotlength], label = 'smoothed correlation')
# plt.plot(time[0:plotlength], g, '-r', label = 'g')
# plt.plot(time[0:plotlength], e,'-g', label = 'e')
# plt.title('smoothed absolute value data')
# plt.legend()
# plt.xlabel('time(ms)')
# plt.ylabel('RO correlation')
# plt.grid()
# plt.show()

#putting abs value stuff together

# plt.figure(figsize = (16,5))
# plt.plot(time[0:plotlength], correlations1[0:plotlength], label = 'correlation')
# plt.plot(time[0:plotlength], moving_averages1[0:plotlength], label = 'smoothed correlation')
# plt.plot(time[0:plotlength], g, '-r', label = 'g')
# # plt.plot(time[0:plotlength], e2,'-g', label = 'e')
# plt.legend()
# plt.xlabel('time(ms)')
# plt.ylabel('RO correlation')
# plt.grid()
# plt.show()

#%% Autocorr for parity no AR
# rawdata = np.loadtxt('45smoothdata.txt')
# xs = rawdata[0:999999]
# datas = rawdata[1000000:1999999]

rawdatatotal1 = np.loadtxt(r'C:\_Data\datas\20240311\smoothdataT100.txt')
time = rawdatatotal1[0:int(len(rawdatatotal1)/2)-1]
rawdata = rawdatatotal1[int(len(rawdatatotal1)/2):int(len(rawdatatotal1))-1]


xs = time
datas = rawdata

fig = pl.figure()
n_lags = 350
x_lags = xs[0:n_lags]
labels = ['g, odd','g, even','average']
thre_oe = [np.abs(g_average - e_average)/2, np.abs(g_average - e_average)/2,0]
# for iraw, raw_proj in enumerate([proj, proj_m,proj-proj_m]):
        # raw_proj_d = raw_proj > thre_oe[iraw]
        
ys = autocorr(datas,np.arange(n_lags))
pl.plot(x_lags,ys ,'o') #label = labels[iraw])
        
params = lmfit.Parameters()
params.add('ofs', value=np.min(ys))
params.add('amplitude', value=np.max(ys))
params.add('tau', value=x_lags[-1]/2.0, min=0.0)
result = lmfit.minimize(exp_decay, params, args=(x_lags[2:], ys[2:]))
#        lmfit.report_fit(params)
#        result2 = lmfit.minimize(exp_decay, result.params, args=(xs,ys))
lmfit.report_fit(result.params)
if  result.params['tau'].stderr is not None:
            text = 'Fit, tau = %.03f ms +/- %.03f ms '%(result.params['tau'].value, result.params['tau'].stderr)
# if iraw ==2:
#                 text = 'Fit, tau = %.03f ms +/- %.03f ms\n parity lifetime = %.03f ms'%(result.params['tau'].value, result.params['tau'].stderr,2*result.params['tau'].value,)
# else:
#             text = 'Fit, tau = %.03f ms '%(result.params['tau'].value)
# if iraw ==2:
#                 text = 'Fit, tau = %.03f ms\n parity lifetime = %.03f ms'%(result.params['tau'].value,2*result.params['tau'].value,)

pl.plot(x_lags, -exp_decay(result.params, x_lags, 0), label=text)
pl.ylim(-.01,.12)
# plt.title(f'Autocorrelation for {window_size} avgs')
pl.legend(loc=0)

# pl.set_ylabel('Intensity [AU]')
# pl.set_xlabel('Time [ms]')
#fig.axes[1].plot(x_lags, exp_decay(result.params, x_lags, ys), marker='s')

#%% Keeping Track of parity lifetimes
plt.figure()
lifetimehalves = [2.502, 2.471, 2.393, 2.913, 2.933, 2.919, 2.706, 2.707, 3.678, 2.631 ]
lifetimes = [a*2 for a in lifetimehalves]
uncs = [.097,.089,.086,.1,.116,.118,.099, .118, .187, .108]
times = np.linspace(10.07,15.11, 10)
plt.errorbar(times, lifetimes, yerr = uncs, fmt = 'o')
plt.xlabel('Time of measurement(approx)')
plt.ylabel('Parity Lifetime')
plt.show()



#%% PSD for parity no AR
t = np.array(time)
x = np.array(moving_averages)
 
 # t = xs*1e-3
 # x = np.ravel(data7)
plt.figure()
 # plt.scatter(xs[0:2000], x[0:2000])
 # plt.plot(t[0:2000]*1e3, x[0:2000],color = 'r' )
 
 
 
omega = np.fft.fft(x)
freq = np.fft.fftfreq(x.size, 1)
 
 
freq, pdensity = signal.periodogram(x)   
     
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
params.add('amplitude', value=1e5)
params.add('kappa', value=120)
result = lmfit.minimize(hybrid_psw, params, args=(xs1[1:len(xs1)//2], ys[1:len(xs1)//2]))
lmfit.report_fit(result.params)

F1=result.params['kappa'].value
T1=1/F1*1e3
T=round(T1,3)

print('T=',T)
save_tau_psd[irun] =T1

plt.figure()
plt.legend(loc=0)

# plt.plot(xs1, ys, "-o", linestyle='None',markersize=3)
plt.plot(xs1[1:], ys[1:], "-o",markersize=4)
plt.plot(xs1[1:len(xs1)//2], -hybrid_psw(result.params, xs1[1:len(xs1)//2], 0),label=f'T={str(T)}ms')
plt.xlabel('Frequency (Hz)', fontsize=14)
plt.ylabel('Sqp(1/Hz)', fontsize=14)
# plt.ylim([1e-10,1e-1])
plt.xscale('log')
plt.yscale('log')
plt.legend()
plt.show()



#%% storage
class PulseProbeSpectroscopyProgram(qk.RAveragerProgram):
    def initialize(self):
        cfg=self.cfg
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=1) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=1) #Qubit
        self.declare_gen(ch=cfg["storage_ch"], nqz=1) # storage
        for ch in [0]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])

        self.q_rp=self.ch_page(self.cfg["storage_ch"])     # get register page for qubit_ch
        self.r_freq=self.sreg(cfg["storage_ch"], "freq")   # get frequency register for qubit_ch    
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"], ro_ch=0)

        self.f_start =self.freq2reg(cfg["start"], gen_ch=cfg["storage_ch"])  # get start/step frequencies
        self.f_step =self.freq2reg(cfg["step"], gen_ch=cfg["storage_ch"])

        # add qubit and readout pulses to respective channels
        if False: #square pulse
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=self.f_start, phase=0, gain=cfg["qubit_gain"], 
                                     length=cfg["probe_length"])
        else: # gaussian pulse
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma_selective"], length=(cfg["sigma_selective"]*4))
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi_gain"], 
                                     waveform="qubit")
            self.set_pulse_registers(ch=cfg["storage_ch"], style="const", freq=self.f_start, 
                                     phase=self.deg2reg(0, gen_ch=cfg["storage_ch"]),
                                     gain=cfg["storage_gain"], length=cfg["storage_length"])
            
            
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
            #                          waveform="qubit")
            
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        
        self.sync_all(self.us2cycles(1))
    
    def body(self):
        self.pulse(ch=self.cfg["storage_ch"])
        self.sync_all(0.1)
        self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
        self.sync_all(self.us2cycles(0.1)) # align channels and wait 50ns

        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[0],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))

    def update(self):
        self.mathi(self.q_rp, self.r_freq, self.r_freq, '+', self.f_step) # update frequency list index
        
span = 10
# center =6258.544
center = 4367
npts = 100
qubit_cfg['sigma_selective'] = qubit_cfg['sigma']

expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1,"rounds":2000,
          # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
         }

cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg, }#**storage_cfg} #combine configs


cfg['relax_delay'] = 100
cfg['ro_gain'] = 3000
print(cfg)
# cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),

stspec=PulseProbeSpectroscopyProgram(soccfg, cfg)
expt_pts, avgi, avgq = stspec.acquire(soc,load_pulses=True,progress=True, debug=False)


# print(config)
fig, axes = plt.subplots(2,1,)#figsize=(13,13))
plt.suptitle('storage spectroscopy')
#plt.plot(expt_pts, avgi[0][0],'o-', label='I')
#plt.plot(expt_pts, avgq[0][0],'o-', label='Q')

amp = np.abs(avgi[0][0]+1j*avgq[0][0])
phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)

axes[0].plot(expt_pts, amp,'o-', label='amp')
axes[1].plot(expt_pts, phase,'o-', label='phase')
# plt.axvline(qubit_cfg["f_ge"]);

fmax = expt_pts[np.argmax( np.abs(avgi[0][0]+1j*avgq[0][0]))]
# plt.axvline(fmax);
# print(fmax)


def func(x, *p):
    x0, sigma, bg, amp = p
    return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))

x0 = [expt_pts[amp.argmin()], 0.1, amp.mean(), -amp.max()+amp.min()]
pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
print(pres)
axes[0].legend()


x0 = [expt_pts[phase.argmin()], 0.1, phase.mean(), -phase.max()+amp.min()]
pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
#axes[1].set_xlim(3080,3105)
print(pres)
axes[1].legend()

date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_storage_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

QA = np.concatenate([expt_pts,amp, phase])
fn1 = os.path.join(r'C:\_Data', 'datas/%s_storage_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn1, QA)

#%% storage chi
class PulseProbeSpectroscopyProgram(qk.RAveragerProgram):
    def initialize(self):
        cfg=self.cfg
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=1) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=1) #Qubit
        self.declare_gen(ch=cfg["storage_ch"], nqz=1) # storage
        for ch in [0]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])

        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_freq=self.sreg(cfg["qubit_ch"], "freq")   # get frequency register for qubit_ch    
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_sto=self.freq2reg(cfg["f_sto"], gen_ch=cfg["storage_ch"], ro_ch=0)

        self.f_start =self.freq2reg(cfg["start"], gen_ch=cfg["qubit_ch"])  # get start/step frequencies
        self.f_step =self.freq2reg(cfg["step"], gen_ch=cfg["qubit_ch"])

        # add qubit and readout pulses to respective channels
        if False: #square pulse
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=self.f_start, phase=0, gain=cfg["qubit_gain"], 
                                     length=cfg["probe_length"])
        else: # gaussian pulse
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma_selective"], length=(cfg["sigma_selective"]*4))
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=self.f_start, 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi_gain"], 
                                     waveform="qubit")
            
            
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
            #                          waveform="qubit")
            
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        
        self.set_pulse_registers(ch=cfg["storage_ch"], style="const", freq=f_sto, phase=0, gain=cfg["storage_gain"], 
                                 length=cfg["storage_length"])
        
        self.sync_all(self.us2cycles(1))
    
    def body(self):
        self.pulse(ch=self.cfg['storage_ch'])
        self.sync_all(self.us2cycles(0.1))
        self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
        self.sync_all(self.us2cycles(0.1)) # align channels and wait 50ns

        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[0],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))

    def update(self):
        self.mathi(self.q_rp, self.r_freq, self.r_freq, '+', self.f_step) # update frequency list index


span = 10
# center =6258.544
center =5630
npts = 100
qubit_cfg['sigma_selective'] = qubit_cfg['sigma']*20
# qubit_cfg['sigma_selective'] = 75

expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1,"rounds":5000,
          # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
         }

cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,}# **storage_cfg} #combine configs

cfg['ro_gain'] = 3000
cfg['pi_gain'] = int(cfg['pi_gain']/20)
cfg['storage_length'] = 80
cfg['storage_gain'] = 1000
print(cfg)
# cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),

stochi=PulseProbeSpectroscopyProgram(soccfg, cfg)
expt_pts, avgi, avgq = stochi.acquire(soc,load_pulses=True,progress=True, debug=False)


# print(config)
fig, axes = plt.subplots(2,1,)#figsize=(13,13))
plt.suptitle('qubit spectroscopy')
#plt.plot(expt_pts, avgi[0][0],'o-', label='I')
#plt.plot(expt_pts, avgq[0][0],'o-', label='Q')

amp = np.abs(avgi[0][0]+1j*avgq[0][0])
phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)

axes[0].plot(expt_pts, amp,'o-', label='amp')
axes[1].plot(expt_pts, phase,'o-', label='phase')
# plt.axvline(qubit_cfg["f_ge"]);

fmax = expt_pts[np.argmax( np.abs(avgi[0][0]+1j*avgq[0][0]))]
# plt.axvline(fmax);
# print(fmax)


def func(x, *p):
    x0, sigma, bg, amp = p
    return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))

x0 = [expt_pts[amp.argmin()], 0.1, amp.mean(), -amp.max()+amp.min()]
pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
print(pres)
axes[0].legend()


x0 = [expt_pts[phase.argmin()], 0.1, phase.mean(), -phase.max()+amp.min()]
pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
#axes[1].set_xlim(3080,3105)
print(pres)
axes[1].legend()

date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

QA = np.concatenate([expt_pts,amp, phase])
fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn1, QA)

# %% active reset test (USE THIS ONE)

class ActiveResetProgram(qk.RAveragerProgram):        
    def initialize(self):
        cfg=self.cfg
        # print(cfg)
        
        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_gain=self.sreg(cfg["qubit_ch"], "gain")   # get frequency register for qubit_ch  
        self.r_gain2=4
        self.regwi(self.q_rp, self.r_gain2, cfg["start"])        

        self.r_thresh = 6
        self.regwi(0,self.r_thresh,cfg["reset_threshold"])
        # self.regwi(0,self.r_thresh,cfg["threshold"])
        

        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        
        
        for ch in [0]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_adc_length"],
                                  freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"],ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # add qubit and readout pulses to respective channels
        self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
                                  waveform="qubit")
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                  length=cfg["ro_length"])        
        # self.number = 8
        # self.regwi(0,self.number,cfg["number"])
        # self.n_reset = 9
        # self.regwi(0,self.n_reset, cfg['n_reset'])
        self.sync_all(self.us2cycles(500))
        
        


    
    def body(self):
        self.mathi(self.q_rp,self.r_gain,self.r_gain2,"+",0)
        
        self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
        self.sync_all(self.us2cycles(0.05))
        

        
        self.measure(pulse_ch=self.cfg["ro_ch"], 
              adcs=[0],
              wait = True,
              adc_trig_offset=self.cfg["adc_trig_offset"])
        
        self.wait_all(200) # pause until 200 clocks past the end of the readout window
        self.sync_all(self.us2cycles(self.cfg['ar_delay']))
        # self.wait_all(200)
        for ireset in range(self.cfg['readouts_per_experiment']-1):
            self.read(0,0,"lower",2)
            self.read(0,0,"upper",3)
    
            self.regwi(self.q_rp, self.r_gain, self.cfg["pi_gain"])  #pi pulse qubit
            self.condj(0,2,'<',self.r_thresh,'after_reset%s'%(ireset))  # when the conditional statement is False, play the pulse below, otherwise skip it
            # self.sync_all(2000)
    
            # self.regwi(self.q_rp, self.r_gain, self.cfg["pi_gain"])  #pi pulse qubit
            # self.mathi(0,self.n_reset, self.n_reset, "+", 1)
            self.pulse(ch=self.cfg["qubit_ch"])


            self.label('after_reset%s'%(ireset))
          
            # self.sync_all(self.us2cycles(0.05))
            # self.pulse(ch=self.cfg["qubit_ch"])    
            
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            # self.memwi(0,self.n_reset,123)
            #trigger measurement, play measurement pulse, wait for qubit to relax
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  adc_trig_offset=self.cfg["adc_trig_offset"])
            
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['relax_delay']))
        

    def update(self):
        self.mathi(self.q_rp, self.r_gain2, self.r_gain2, '+', self.cfg["step"]) # update gain


expt_cfg={
        # "start":qubit_cfg['pi_gain'],
        "start":0,
        "step":0, "expts":3000, "reps": 1, 'n_reset' : 0, 
        }


# expt_cfg={
#         "start":12451, "step":0, "expts":1000, "reps": 1, 'n_reset' : 0, 
#         }
ro_phase_list = np.linspace(0, 2*np.pi, 1)

for ro_phase in ro_phase_list:
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config["threshold"] = -100
    # config["threshold"] = 2.44
    config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
    # config['ro_gain'] = 2500
    config['ar_delay'] =3
    config['readouts_per_experiment'] = 2
    # config["ro_phase"]=soccfg.deg2reg(ro_phase*180/np.pi, gen_ch=0)
    # config['pi_gain'] = 4000
    config['relax_delay'] = 400
    print(config)
    areset=ActiveResetProgram(soccfg, config)
    
    expt_pts,avgi,avgq = areset.acquire(soc, readouts_per_experiment=config['readouts_per_experiment'], 
                                        save_experiments=None, load_pulses=True, progress=True)

    if config['step'] != 0:    
        plt.figure()
        plt.subplot(111,title="Active Reset ro_phase = %s"%(config['ro_phase']), xlabel="Pulse Amplitude", ylabel="Qubit Population")
        plt.plot(expt_pts,avgi[0][0],'o-', label="pre-reset I")
        plt.plot(expt_pts,avgq[0][0],'o-', label="pre-reset Q")
        for ireset in range(config['readouts_per_experiment']-1):
            plt.plot(expt_pts,avgi[0][ireset + 1], 'o-', label="post-reset %s I"%(ireset + 1))
            plt.plot(expt_pts,avgq[0][ireset + 1], 'o-', label="post-reset %s Q"%(ireset + 1))
        plt.legend()
        
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_active_reset.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)

plt.figure(figsize = (5,10))
plt.subplot(211,title="Active Reset", xlabel="I", ylabel="Q")
plt.axvline(config["threshold"])
plt.scatter(avgi[0][0],avgq[0][0], label="pre-reset")
for ireset in range(config['readouts_per_experiment']-1):
    plt.scatter(avgi[0][ireset + 1],avgq[0][ireset + 1], label="post-reset %s"%(ireset + 1))
# plt.scatter(avgi[0][2],avgq[0][2], label="post-reset2")
plt.legend()

plt.subplot(212)
numbins = 50
xlims = [np.min(avgi),np.max(avgi)]
plt.axvline(config["threshold"])
plt.hist(avgi[0][0], bins=numbins, range = xlims,  label='pre_reset', alpha=0.5)
for ireset in range(config['readouts_per_experiment']-1):
    reset_error_prob = np.sum(avgi[0][ireset + 1] < config["threshold"] )/len(avgi[0][ireset + 1])
    print('reset_rate: %.3f'%(reset_error_prob))
    plt.hist(avgi[0][ireset + 1], bins=numbins, range = xlims, label="post-reset %s   reset_rate: %s"%(ireset + 1, reset_error_prob), alpha=0.5)
   

# plt.hist(avgi[0][2], bins=numbins, range = xlims, label='post_reset2', alpha=0.5)

plt.xlabel('I(a.u.)')    


plt.legend()

date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_active_reset_hist.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

# QA = np.concatenate([avgi[0][0],avgq[0][0], avgi[0][1],avgq[0][1]])
# fn1 = os.path.join(r'C:\_Data', 'datas/%s_active_reset.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
# fdir = os.path.split(fn1)[0]
# if not os.path.isdir(fdir):
#     os.makedirs(fdir)
# kwargs = dict()
# np.savetxt(fn1, QA)

if config['reps'] == 1:
    
    plt.figure()
    xp = avgi[0][0]
    plt.subplot(111,title="Active Reset", xlabel="I", ylabel="Q")
    
    plt.scatter(avgi[0][0][xp<config["threshold"]],avgq[0][0][xp<config["threshold"]],s =8, label="pre-reset")
    plt.scatter(avgi[0][1][xp<config["threshold"]],avgq[0][1][xp<config["threshold"]],s =8, label="post-reset")
    
    
    plt.scatter(avgi[0][0][xp>config["threshold"]],avgq[0][0][xp>config["threshold"]],s =8, label="pre-reset")
    plt.scatter(avgi[0][1][xp>config["threshold"]],avgq[0][1][xp>config["threshold"]],s =8, label="post-reset")
    

    plt.legend()
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_active_reset_scatter.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    
    
#%% PLAY A PULSE
if 1: 
    class PulseProgram(qk.AveragerProgram):
        def initialize(self):
            cfg=self.cfg

            
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
            for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
                self.declare_readout(ch=ch, length=cfg["ro_length"],
                                     freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
            # self.declare_gen(ch=cfg["DC_ch"], nqz=1) #DC

            
            # f_DC=self.freq2reg(cfg["f_DC"], gen_ch=cfg["DC_ch"], ) 

        
            # self.set_pulse_registers(ch=cfg["DC_ch"], style="const", freq=f_DC, phase=0, gain=cfg["DC_gain"], 
            #                             length=cfg["DC_length"])
            
            self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                     length=cfg["ro_length"])
    
            self.sync_all(self.us2cycles(1))
    
        
        def body(self):
            # self.pulse(ch=self.cfg["DC_ch"])  #play probe pulse
            # self.sync_all(10000)
            # self.sync(se  lf.q_rp,self.r_wait)
            # self.sync_all(self.us2cycles(0.01))
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=self.cfg['output_ch'],
                #  pins = [0,1,2,3],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))
    

    
    
    
    expt_cfg={"expts":1, "start":0, "step":0, "reps": 1000000,"rounds": 1
        }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['ro_gain'] =30000
    # config['DC_length'] = 1000
    # config['f_DC'] = 0
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    ro_len_list = np.linspace(1,10,10)
    runtime_list = []
    for ro_len in ro_len_list:
        config["relax_delay"] = 2
        config['ro_gain'] = 0
        config['ro_length'] =soccfg.us2cycles(ro_len, gen_ch=config["ro_ch"])
        print(config)
        pulse=PulseProgram(soccfg, config)
        
        
        start = datetime.now()
        pulse.acquire(soc, load_pulses=True,progress=True)
        end = datetime.now()
        run_time = (end - start).seconds + (end - start).microseconds/1000000
        runtime_list.append(run_time)

plt.figure()
plt.plot(ro_len_list, runtime_list,'o')
plt.xlabel('ro_length')
plt.ylabel('True time')
run_time = runtime_list[-1]/1e6
plt.legend() 


def linear_fit(params, x, data):

    est = params['m']* x + params['n']
    return data - est


params = lmfit.Parameters()
params.add('m', value=1)
params.add('n', value=2)

xs = np.array(ro_len_list)
ys = np.array(runtime_list)  
result = lmfit.minimize(linear_fit, params, args=(xs, ys))
lmfit.report_fit(result.params)

plt.plot(xs, -linear_fit(result.params, xs, 0),label=
                  'fit, y={:.10g}*x + {:.10g}'.format(
                  result.params['m'].value,result.params['n'].value,))
fig.canvas.draw()
plt.legend()

   

# %% T2 test with 2 channels
if 1:#T2
    class RamseyProgram(qk.RAveragerProgram):
        def initialize(self):
            cfg=self.cfg
            
            self.q_rp=self.ch_page(cfg["qubit_ch"])     # get register page for qubit_ch
            self.r_wait = 3
            self.r_phase2 = 4
            self.r_phase=self.sreg(cfg["qubit_ch"], "phase")
            self.regwi(self.q_rp, self.r_wait, self.us2cycles(cfg["start"]))
            self.regwi(self.q_rp, self.r_phase2, 0)
            
            self.declare_gen(ch=cfg["ro_ch"], nqz=1) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=1) #Qubit
            for ch in [0,1]: #configure the readout lengths and downconversion frequencies
                self.declare_readout(ch=ch, length=cfg["ro_length"],
                                     freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
            
            f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
            f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
    
            # add qubit and readout pulses to respective channels
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
                                     waveform="qubit")
            # self.add_gauss(ch=cfg["qubit2_ch"], name="qubit2", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.set_pulse_registers(ch=cfg["qubit2_ch"], style="arb", freq=f_ge, phase=0, gain=pi_gain2//2, 
                                     # waveform="qubit2")
            
            self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                     length=cfg["ro_length"])        
            
            self.sync_all(self.us2cycles(0.2))
        
        def body(self):
            self.regwi(self.q_rp, self.r_phase, 0)
            
            self.pulse(ch=self.cfg["qubit2_ch"])  #play probe pulse
            self.mathi(self.q_rp, self.r_phase, self.r_phase2,"+",0)
            
            self.sync_all()
            self.sync(self.q_rp,self.r_wait)
            
            self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
            self.sync_all(self.us2cycles(0.05))
    
            #trigger measurement, play measurement pulse, wait for qubit to relax
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))
            
        def update(self):
            self.mathi(self.q_rp, self.r_wait, self.r_wait, '+', self.us2cycles(self.cfg["step"])) # update the time between two π/2 pulses
            self.mathi(self.q_rp, self.r_phase2, self.r_phase2, '+', self.cfg["phase_step"]) # advance the phase of the LO for the second π/2 pulse
    
    expt_cfg={"start": 0, "step": 0.1,
              "phase_step": soccfg.deg2reg(6*360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":100,
              "reps": 1, 
              "rounds":2000
           }
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['f_ge'] = config['f_ge']
    
    print(config)
    
    t2p=RamseyProgram(soccfg, config)
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True, debug=False)
    phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
    amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    # xs=x_pts
    ys=proj
    expt_pts=[soccfg.us2cycles(expt_cfg["start"]) + ii*soccfg.us2cycles(expt_cfg["step"]) for ii in range(expt_cfg["expts"])]
    xs = [soccfg.cycles2us(ii) for ii in expt_pts]
    xs=np.array(xs)
    


    def t2_fit(params, x, data):
        '''
        Exponentially decaying sine fit function: a + b * exp(-c * x) * sin(d * x + e)
    
        parameters:
           ofs
           amp
           tau
           freq
           phi0
        '''
    
        sine = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
        exp = np.exp(-(x / params['tau'].value))
        est = params['ofs'].value + params['amp'].value * exp * sine
        return data - est
    #

    def double_sin_fit(params, x, data):
    #    Double exponentially decaying sine
    #    fit function: of + a1 * exp(-tau1 * x) * sin(f1 * x + phi1) + a2 * exp(-tau2 * x) * cos(f2 * x + phi2)
    
        exp1 = np.exp(-(x / params['tau'].value))
        exp2 = np.exp(-(x / params['tau2'].value))
        sin1 = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
        sin2 = np.sin(2 * np.pi * x * params['freq2'].value + params['phi2'].value)
        est = params['ofs'].value + params['amp'].value * exp1 * sin1 + params['amp2'].value * exp2 * sin2
        return data - est

    double_freq = False
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    ax0.set_title('T2')
    fig.axes[0].plot(xs, ys, 'ks', ms=3, linestyle='-', markerfacecolor='red')

    amp0 = (np.max(ys) - np.min(ys)) / 2
    fftys = np.abs(np.fft.fft(ys - np.average(ys)))
    fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
    f0 = np.abs(fftfs[np.argmax(fftys)])
    print('Delta f estimate: %.03f kHz' % (f0 * 1e6))

    params = lmfit.Parameters()
    params.add('ofs', value=np.average(ys))
    params.add('amp', value=amp0, min=0.001)
    params.add('tau', value=xs[-1], min=0.01, max=2e5)
    params.add('freq', value=f0, min=0)
#    if meas.echotype == ECHO_NONE:
#
#        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
#
#    elif meas.echotype == ECHO_HAHN:
#        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
    if ys[0] < np.average(ys):
        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)
    else:
        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Yingying changed phi0 to checking value of first point
    result = lmfit.minimize(t2_fit, params, args=(xs, ys))
#    lmfit.report_fit(params)
#    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
    lmfit.report_fit(result.params)

    if double_freq == False:
        fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value, result.params['freq'].value*1e3))
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()

    if double_freq == True:

        residues = t2_fit(result.params, xs, ys)
        amp0 = (np.max(residues) - np.min(residues)) / 2
        fftys = np.abs(np.fft.fft(residues - np.average(residues)))
        fftfs = np.fft.fftfreq(len(residues), xs[1]-xs[0])
        f0 = np.abs(fftfs[np.argmax(fftys)])
        # print 'Delta f estimate: %.03f kHz' % (f0 * 1e6)

        params2 = lmfit.Parameters()
        params2.add('ofs', value=amp0)
        params2.add('amp', value=amp0, min=0)
        params2.add('tau', value=xs[-1], min=0.001, max=200000)
        params2.add('freq', value=f0, min=0)
        params2.add('phi0', value=np.pi/2.0, min=-1.2*np.pi, max=1.2*np.pi)
        result = lmfit.minimize(t2_fit, params2, args=(xs, residues))
        lmfit.report_fit(result.params)
#        fig.axes[1].plot(xs/1e3, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value/1000, result.params['freq'].value*1e6))
        fig.axes[1].legend()

        params3 = lmfit.Parameters()
        params3.add('ofs', value=params['ofs'].value)
        params3.add('amp', value=params['amp'].value, min=0, max=params['amp'].value*2)
        params3.add('tau', value=params['tau'].value, min=0.001, max=200000)
        params3.add('freq', value=params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi0', value=params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
        params3.add('amp2', value=result.params['amp'].value, min=0, max=params['amp'].value*2)
        params3.add('tau2', value=result.params['tau'].value, min=0.001, max=200000)
        params3.add('freq2', value=result.params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi2', value=result.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)

        result = lmfit.minimize(double_sin_fit, params3, args=(xs,ys))
        lmfit.report_fit(result.params)
        text = 'Fit, tau1=%.03f us, df1=%.03f kHz, amp1=%.03f \nFit, tau2=%.03f us, df2=%.03f kHz, amp2=%.03f'%(
            result.params['tau'].value, result.params['freq'].value*1e3, result.params['amp'].value, 
            result.params['tau'].value, result.params['freq2'].value*1e3, result.params['amp2'].value)
        fig.axes[0].plot(xs, -double_sin_fit(result.params, xs, 0), label=text)
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, double_sin_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()
       # return params3
       
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T2.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)


#%%Parity run time calibration


class ParityMonitorProgram(qk.RAveragerProgram):        
    def initialize(self):
        cfg=self.cfg
        
        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_gain=self.sreg(cfg["qubit_ch"], "gain")   # get frequency register for qubit_ch  
        
        self.r_gain2=4
        self.regwi(self.q_rp, self.r_gain2, cfg["start"])        
        if cfg['active_reset']:
            self.r_thresh = 6
            self.regwi(0,self.r_thresh,config["reset_threshold"])
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=1) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=1) #Qubit
        for ch in [0]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        self.f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # add qubit and readout pulses to respective channels
        self.add_gauss(ch=cfg["qubit_ch"], name="gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        self.piPulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi_gain"], 
                                     waveform="gauss4w")
        self.set_pulse_registers(**self.piPulse_kw)


        self.add_gauss(ch=cfg["qubit_ch"], name="gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        self.Xpi2Pulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi2_gain"], 
                                     waveform="gauss4w")
        self.set_pulse_registers(**self.Xpi2Pulse_kw)

        self.add_gauss(ch=cfg["qubit_ch"], name="gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        self.Ypi2Pulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                     phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi2_gain"], 
                                     waveform="gauss4w")
        self.set_pulse_registers(**self.Ypi2Pulse_kw)        
        
        
        
        self.mYpi2Pulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                     phase=self.deg2reg(-90, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi2_gain"], 
                                     waveform="gauss4w")
        self.set_pulse_registers(**self.mYpi2Pulse_kw)    
        
        
        
        
        # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
        #                          waveform="qubit")
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])        
        
        self.sync_all(self.us2cycles(500))
    
    def body(self):

        
        self.setup_and_pulse(**self.Xpi2Pulse_kw)
        self.sync_all(self.cfg['parity_delay'])
        self.setup_and_pulse(**self.Ypi2Pulse_kw)
        
    
        
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        if self.cfg['active_reset']:
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                  )
            
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            # self.wait_all(200)
            self.read(0,0,"lower",2)
            self.read(0,0,"upper",3)
    
            
            self.condj(0,2,'<',self.r_thresh,'after_reset1')  # when the conditional statement is False, play the pulse below, otherwise skip it

            self.setup_and_pulse(**self.piPulse_kw)
            # self.sync_all(self.us2cycles(0.05))
            # self.pulse(ch=self.cfg["qubit_ch"])
            self.label('after_reset1')  
        else:
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg['ar_delay'])
                  )
            
            
            
              
        self.setup_and_pulse(**self.Xpi2Pulse_kw)
        self.sync_all(self.cfg['parity_delay'])
        self.setup_and_pulse(**self.mYpi2Pulse_kw)
        
    
        
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        if self.cfg['active_reset']:
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                  )
            
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            # self.wait_all(200)
            self.read(0,0,"lower",2)
            self.read(0,0,"upper",3)
    
            
            self.condj(0,2,'<',self.r_thresh,'after_reset2')  # when the conditional statement is False, play the pulse below, otherwise skip it

            self.setup_and_pulse(**self.piPulse_kw)
            # self.sync_all(self.us2cycles(0.05))
            # self.pulse(ch=self.cfg["qubit_ch"])
            self.label('after_reset2')  
        else:
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(3)
                  )
    def update(self):
        self.mathi(self.q_rp, self.r_gain2, self.r_gain2, '+', self.cfg["step"]) # update frequency list index
            
    def acquire(self,soc, load_pulses=True, progress=False, debug=False,readouts_per_experiment = 1):
        super().acquire(soc, load_pulses=load_pulses, progress=progress, debug=debug, readouts_per_experiment = readouts_per_experiment)
        # return self.collect_shots()
        
    def collect_shots(self):
        # shots_i0=self.di_buf[0].reshape((self.cfg['readouts_per_experiment'],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q0=self.dq_buf[0].reshape((self.cfg['readouts_per_experiment'],self.cfg["reps"]))/self.cfg['ro_length']
        shots_i0=self.di_buf[0].reshape((self.cfg["reps"], self.cfg['readouts_per_experiment']))/self.cfg['ro_length']
        shots_q0=self.dq_buf[0].reshape((self.cfg["reps"], self.cfg['readouts_per_experiment']))/self.cfg['ro_length']
        # shots_i1=self.di_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q1=self.dq_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_i0=self.di_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q0=self.dq_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        print(np.shape(self.di_buf))
        # print(self.di_buf)
        # shots_i1=[0]
        # shots_q1=[0]
        return shots_i0.T,shots_q0.T
    

runtime_list = []
reps_list = np.logspace(2,6,7) 
# reps_list = [10000]
for reps in reps_list:
    reps = int(reps)
    start = datetime.now()
    expt_cfg={
            "start":0, "step":0, "expts":1, "reps": reps,'parity_delay': soccfg.us2cycles(1),
            'active_reset': True,'readouts_per_experiment':2
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    if config['active_reset']:
        config["reset_threshold"] = 100#int(config["threshold"]*config["ro_length"])
        config['ar_delay'] = 1  # us
    # config["threshold"] = 1
    print(config)        
    areset=ParityMonitorProgram(soccfg, config)
    areset.acquire(soc, load_pulses=True, progress=True,readouts_per_experiment=config['readouts_per_experiment'])

    
    end = datetime.now()
    run_time = (end - start).seconds + (end - start).microseconds/1000000
    runtime_list.append(run_time)
    
plt.figure()
plt.plot(reps_list, runtime_list,'o')
plt.plot(reps_list, (runtime_list[-1]/reps_list[-1])*np.array(reps_list),label =runtime_list[-1]/reps_list[-1] * 1e6 )
parity_run_time = runtime_list[-1]/reps_list[-1] * 1e6 -2
plt.legend()



#%% ef Spec seperate channel for ef
 
if 1: # ef ssb
    class PulseProbeSpectroscopyProgram(qk.RAveragerProgram):
        def __init__(self, soccfg, cfg, prePulse_e=True):
        
            self.cfg = cfg
            
            self.prePulse_e = prePulse_e # If true prepulse qubit to e state using f_ge, pi_gain
    
            super().__init__(soccfg, self.cfg)
    
        def initialize(self):
            cfg=self.cfg
            
            
            self.declare_gen(ch=cfg["ro_ch"], nqz=1) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=2) #Qubit
            self.declare_gen(ch=cfg["qubit2_ch"], nqz=1) #Qubit
            
            self.declare_readout(ch=0, length=cfg["ro_length"],
                                     freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
    
            self.q_rp=self.ch_page(self.cfg["qubit2_ch"])     # get register page for qubit_ch
            self.r_freq=self.sreg(cfg["qubit2_ch"], "freq")   # get frequency register for qubit_ch    
            self.r_freq2 = 4 # Register holding the swept frequency
    
            f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
            
            self.f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"]) # conver f_ge to dac register value
    
            self.f_start =self.freq2reg(cfg["start"], gen_ch=cfg["qubit_ch"])  # get start/step frequencies
            self.f_step =self.freq2reg(cfg["step"], gen_ch=cfg["qubit_ch"])
    
            self.safe_regwi(self.q_rp, self.r_freq2, self.f_start) # send start frequency to r_freq2
    
            # self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=0, gain=cfg["ro_gain"],
            #                         length=cfg["ro_length"])
            
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi_gain"], 
                                         waveform="qubit_gauss4w")
            
            self.probePulse_kw = dict(ch=cfg["qubit2_ch"], style="arb", freq=self.f_start, 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["qubit_gain"])
            if True:
                self.add_gauss(ch=cfg["qubit2_ch"], name="probe_gauss4w", 
                               sigma=cfg["sigma_selective"], 
                               length=cfg["sigma_selective"]*4)
                self.probePulse_kw.update(dict(waveform="probe_gauss4w", style="arb"))
            else:
                self.probePulse_kw.update(dict(style="const", length=cfg['probe_length']))
    
            
            self.set_pulse_registers(**self.piPulse_eg_kw)
            self.set_pulse_registers(**self.probePulse_kw)
            
            
            
            
            # add qubit and readout pulses to respective channels
    #         if True: #square pulse
    #             self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=self.f_start, phase=0, gain=cfg["qubit_gain"], 
    #                                      length=cfg["probe_length"])
    #         else: # gaussian pulse
    #             self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
    #             self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=self.f_start, 
    #                                      phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
    #                                      gain=cfg["qubit_gain"], 
    #                                      waveform="qubit")
                
                
            self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                     length=cfg["ro_length"])
            
            self.sync_all(self.us2cycles(1))
        
        def body(self):
            
            if self.prePulse_e:
                self.setup_and_pulse(**self.piPulse_eg_kw)
                self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            self.set_pulse_registers(**self.probePulse_kw)
            self.mathi(self.q_rp, self.r_freq, self.r_freq2, "+", 0)
            self.pulse(ch=self.cfg["qubit2_ch"])  #play probe pulse
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            if self.prePulse_e:
                self.setup_and_pulse(**self.piPulse_eg_kw)
                self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
                
            #trigger measurement, play measurement pulse, wait for qubit to relax
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))
    
        def update(self):
            self.mathi(self.q_rp, self.r_freq2, self.r_freq2, '+', self.f_step) # update frequency list index
    
    
    span = 2000
    center =1000#4130.9-200
    npts = 1000
    


    
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1,"rounds":1500,
              # "probe_length":soccfg.us2cycles(1, gen_ch=0), 
               "qubit_gain":int(qubit_cfg['pi_gain']*2)
               # "qubit_gain":30000
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['sigma_selective'] = int(qubit_cfg['sigma'] *10)
    # config['probe_length'] = soccfg.us2cycles(1.0, gen_ch=0)
    # config['ro_gain'] = 3000
    print(config)
    qspec_ef=PulseProbeSpectroscopyProgram(soccfg, config, prePulse_e=True)
    expt_pts, avgi, avgq = qspec_ef.acquire(soc,load_pulses=True,progress=True, debug=False)
    
    
    # print(config)
    fig, axes = plt.subplots(2,1)
    plt.suptitle('ef spectroscopy')
    #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
    #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
    
    amp = np.abs(avgi[0][0]+1j*avgq[0][0])
    phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    ys = proj
    axes[0].plot(expt_pts, ys,'o-', label='proj')
    axes[1].plot(expt_pts, phase,'o-', label='phase')
    # plt.axvline(qubit_cfg["f_ge"]);
    
    
    fmax = expt_pts[np.argmax( np.abs(avgi[0][0]+1j*avgq[0][0]))]
    # plt.axvline(fmax);
    print(fmax)
    
    
    def func(x, *p):
        x0, sigma, bg, amp = p
        return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
    
    
    if ys.mean() > 0.5 * (ys.max() + ys.min()):
        x0 = [expt_pts[ys.argmin()], 3, ys.mean(), -(ys.max()-ys.min())]
    else:   
        x0 = [expt_pts[ys.argmax()], 3, ys.mean(), (ys.max()-ys.min())]
    pres, pcov = sciopt.curve_fit(func, expt_pts, ys, x0)
    axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz\n'.format(pres[0]) + f'amp = {pres[3]}')
    print(pres)
    axes[0].legend()
    
    
    x0p = [expt_pts[phase.argmax()], 3, phase.mean(), phase.max()-amp.min()]
    pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0p)
    axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
    #axes[1].set_xlim(3080,3105)
    print(pres)
    axes[1].legend()
    
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([expt_pts,amp, phase])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    
    
#%% Power ef Rabi, seperate channel for ef
if 1:# power ef Rabi
    class AmplitudeRabiProgram(qk.RAveragerProgram):
        def __init__(self, soccfg, cfg, probe='ge', prePulse_ge=False):
        
            self.cfg = cfg
            
            self.probe = probe #  If true pi pulse f_ge and do power rabi at f_ef
            self.prePulse_ge = prePulse_ge
            super().__init__(soccfg, self.cfg)
            
        def initialize(self):
            cfg=self.cfg
            
            self.q_rp=self.ch_page(self.cfg["qubit2_ch"])     # get register page for qubit_ch
            self.r_gain=self.sreg(cfg["qubit2_ch"], "gain")   # get gain register for qubit_ch    
            self.r_gain2 = 4   
            self.safe_regwi(self.q_rp, self.r_gain2, cfg['start']) 
    
            
            self.declare_gen(ch=cfg["ro_ch"], nqz=1) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=2) #Qubit
            self.declare_gen(ch=cfg["qubit2_ch"], nqz=1) #Qubit
            for ch in [0]: #configure the readout lengths and downconversion frequencies
                self.declare_readout(ch=ch, length=cfg["ro_length"],
                                     freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
            
            f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
            self.f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
            
            if self.probe == 'ef':
                self.f_ef = self.freq2reg(cfg["f_ef"], gen_ch=cfg["qubit2_ch"])
                
            if self.probe=='ef' or self.prePulse_ge:
                # define eg pi pulse
                self.add_gauss(ch=cfg["qubit_ch"], name="eg_gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
                self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                             phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                             gain=cfg["pi_gain"], 
                                             waveform="eg_gauss4w")
                self.set_pulse_registers(**self.piPulse_eg_kw)
    
                  
            self.f_probe = self.f_ef if self.probe=='ef' else self.f_ge
            self.add_gauss(ch=cfg["qubit2_ch"], name="probe_gauss4w", sigma=cfg["sigma_ef"], length=cfg["sigma_ef"]*4)
            self.probePulse_kw = dict(ch=cfg["qubit2_ch"], style="arb", freq=self.f_probe, 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit2_ch"]),
                                         gain=cfg["start"],
                                         waveform='probe_gauss4w')
    
            self.set_pulse_registers(**self.probePulse_kw)
            
            
    
            # add qubit and readout pulses to respective channels
    #         self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
    #         self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
    #                                  waveform="qubit")
    
    #         self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
    #                                  length=cfg['sigma'])
            self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                     length=cfg["ro_length"])
    
            
            
            
            
            
    #         self.set_pulse_registers(ch=cfg["cool_ch"], style="const", freq=0, phase=0, gain=cfg["cool_gain"], 
    #                                  length=cfg["cool_length"])
            
            self.sync_all(self.us2cycles(500))
        
        def body(self):
            # self.trigger(pins=[0], width=6451)
            # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
    
            if self.prePulse_ge:
                self.setup_and_pulse(**self.piPulse_eg_kw)
                self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
    
                
            self.set_pulse_registers(**self.probePulse_kw)
            self.mathi(self.q_rp, self.r_gain, self.r_gain2, '+', 0)
            self.pulse(ch=self.cfg["qubit2_ch"])  #play probe pulse
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns

            self.setup_and_pulse(**self.piPulse_eg_kw)
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        
            #trigger measurement, play measurement pulse, wait for qubit to relax
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                #  pins = [0,1,2,3],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))
        
        def update(self):
            self.mathi(self.q_rp, self.r_gain2, self.r_gain2, '+', self.cfg["step"]) # update gain of the Gaussian pi pulse
    
    start=1
    end=30000
    npts=50
    
    expt_cfg={
            "start":start, "step":(end-start)//npts, "expts":npts, 
            "reps": 1,
            # "rounds":1000,
            # "reps": 1000
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    # config['sigma'] = soccfg.us2cycles(0.25, gen_ch=config['qubit_ch'])
    # config['ro_gain'] = config['ro_gain']
    config['relax_delay'] = 60
   #config['f_res']=8030.6
    config['sigma_ef'] =  int(qubit_cfg['sigma']*4)
    # config['f_ef'] = 4465.5
    # config['f_probe'] = config['f_ef']
    
    print(config)
    fit_amps = []
    # prePulse_ge = 1
    # for prePulse_ge in [True]:
    for prePulse_ge in [True,False]:
        config['rounds'] = 2000
        if not prePulse_ge:
            config['rounds'] = 10 * config['rounds']
        rabi=AmplitudeRabiProgram(soccfg, config, prePulse_ge=prePulse_ge, probe='ef')
        # rabi=AmplitudeRabiProgram(soccfg, config, prePulse_ge=True, probe='ef')
        x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True, debug=False)
            
            
        fig, axes = plt.subplots(2,1,figsize=(7,7))
            
        phase = np.angle((avgi[0][0]+1j*avgq[0][0]), deg =True)
        amp = np.abs((avgi[0][0]+1j*avgq[0][0]))
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
            
            
        axes[0].plot(x_pts, amp,'o-')
        axes[1].plot(x_pts, phase,'o-')
        
        
        xs=x_pts
        ys=proj
            
        plt.figure()
            # plt.plot(xs, -fit_amprabi(result.params, xs, 0.0))#, label=txt)
        plt.plot(xs, ys, "-o",markersize=4)
        plt.xlabel('amplitude')
        plt.title('EF Power Rabi')
        plt.show()
        # print(result.params['period'].value//2)
        
        
        # def fit_rabi(x, *p):
        #     ofs, period, amplitude = p
        #     est = ofs + amplitude * np.cos(2*np.pi*x /period)
        #     return est
    
            
        # params = [ amp.mean(),xs[-1]/0.3, (amp.max()-amp.min())/2]
        # pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
        # plt.plot(xs, fit_rabi(xs, *pres), label='pi_amp={:.10g} , contrast ={:.10g} '.format(pres[1]/2, pres[2]*2), )
        # print(pres)
        # plt.legend()
        
        def rabi_fit(params, x, data):
            '''
        
            parameters:
               ofs
               amp
               period
            '''
        
            cosine = np.cos(2 * np.pi * x / params['period'].value)
           
            est = params['ofs'].value + params['amp'].value * cosine
            return data - est
        #
    
    
        amp0 = -(np.max(ys) - np.min(ys)) / 2
        fftys = np.abs(np.fft.fft(ys - np.average(ys)))
        fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
        period0 = 1 / np.abs(fftfs[np.argmax(fftys)])    
        params = lmfit.Parameters()
        params.add('ofs', value=np.average(ys))
        params.add('amp', value=amp0)
        if prePulse_ge:
            params.add('period', value=period0, min=0)
        else:            
            params.add('period', value=result.params['period'].value,vary = False)
    
    #    if meas.echotype == ECHO_NONE:
    #
    #        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
    #
    #    elif meas.echotype == ECHO_HAHN:
    #        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
        result = lmfit.minimize(rabi_fit, params, args=(xs, ys))
    #    lmfit.report_fit(params)
    #    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
        lmfit.report_fit(result.params)
        fit_amps.append(result.params['amp'].value)
        plt.plot(xs, -rabi_fit(result.params, xs, 0), label='Fit, pi_amp=%.01f, contrast=%.04f'%(result.params['period'].value/2, result.params['amp'].value*2))
        plt.legend()
        # fig.axes[0].set_ylabel('Intensity [AU]')
        # fig.axes[0].set_xlabel('Time [us]')
        # fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_power_ef_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_power_ef_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        
#%%Parity Lifetime Comparison Plots

#I can't code so if anyone sees a way to improve what's written below please correct it

from scipy.fft import fft
from numpy import real
import numpy as np
taus = np.array([20, 40, 100, 200, 600])
switchprob = 10/taus
#print(switchprob)


import random


def oneiftrue(p):
    if random.random() >= p:
        return 0
    return 1

npts = 1000000

taunumber0 = 0 #pick which time constant
# ro0 = [random.randint(0,1), random.randint(0,1)]
ro0=[0]
for i in range(npts-1):
    state = ro0[i] #what state is qubit in initially
    change = oneiftrue(switchprob[taunumber0]) #parity flip? 1=yes, 0=no
    if change == 1: #if there's a parity flip...
        if state == ro0[i-1]: #if the state was constant, now it should alternate
            if state == 0:
                statenew = 1
            else:
                statenew = 0
        else:                 #if the state was alternating, now it should stay constant
            statenew = state
    else:                     #if there's no parity flip...
        if state != ro0[i-1]: #if the state was alternating it should keep alternating
            if state == 1:
                statenew = 0
            else:
                statenew = 1
        else:                 #if the state was constant it should stay constant
            statenew = state
    ro0.append(statenew)

taunumber1 = 1
# ro1 = [random.randint(0,1), random.randint(0,1)]
ro1=[0]
for i in range(npts-1):
    state = ro1[i]
    change = oneiftrue(switchprob[taunumber1])
    if change == 1:
        if state == ro1[i-1]:
            if state == 0:
                statenew = 1
            else:
                statenew = 0
        else:
            statenew = state
    else: 
        if state != ro1[i-1]:
            if state == 1:
                statenew = 0
            else:
                statenew = 1
        else:
            statenew = state
    ro1.append(statenew)

taunumber2 = 2 #pick which time constant
# ro2 = [random.randint(0,1), random.randint(0,1)]
ro2 = [0]
for i in range(npts-1):
    state = ro2[i]
    change = oneiftrue(switchprob[taunumber2])
    if change == 1:
        if state == ro2[i-1]:
            if state == 0:
                statenew = 1
            else:
                statenew = 0
        else:
            statenew = state
    else:
        if state != ro2[i-1]:
            if state == 1:
                statenew = 0
            else:
                statenew = 1
        else:
            statenew = state
    ro2.append(statenew)
    
taunumber3 = 3 #pick which time constant
# ro3 = [random.randint(0,1), random.randint(0,1)]
ro3 = [0]
for i in range(npts-1):
    state = ro3[i]
    change = oneiftrue(switchprob[taunumber3])
    if change == 1:
        if state == ro3[i-1]:
            if state == 0:
                statenew = 1
            else:
                statenew = 0
        else:
            statenew = state
    else:
        if state != ro3[i-1]:
            if state == 1:
                statenew = 0
            else:
                statenew = 1
        else:
            statenew = state
    ro3.append(statenew)
    
taunumber4 = 4 #pick which time constant
# ro4 = [random.randint(0,1), random.randint(0,1)]
ro4 = [0]
for i in range(npts-1):
    state = ro4[i]
    change = oneiftrue(switchprob[taunumber4])
    if change == 1:
        if state == ro4[i-1]:
            if state == 0:
                statenew = 1
            else:
                statenew = 0
        else:
            statenew = state
    else:
        if state != ro4[i-1]:
            if state == 1:
                statenew = 0
            else:
                statenew = 1
        else:
            statenew = state
    ro4.append(statenew)


# for i in range(npts-1):
#     state = ro4[i]
#     change = oneiftrue(switchprob[taunumber4])
#     if state == 0:
#         statenew = change
#     else:
#         statenew = 1-change
#     ro4.append(statenew)

# print(ro0[0:200])

#establish fourier transform params:
nn = 100 #number of points   
tau = .00001 #sampling time, here 10us 
#times = np.linspace(0,(nn-1)*tau, nn)


f0 = ro0[0:nn]
f1 = ro1[0:nn]
f2 = ro2[0:nn]
f3 = ro3[0:nn]
f4 = ro4[0:nn]



# do fourier transform
dnu = 1/(nn*tau) #frequency spacing in Hz
nu = np.linspace(0, (nn-1)*dnu, nn) #array of frequencies (Hz) with nn pts
ftwid0 = fft(f0)
ftwid1 = fft(f1)
ftwid2 = fft(f2)
ftwid3 = fft(f3)
ftwid4 = fft(f4)


# def autocorr2(x,lags):
#     '''manualy compute, non partial'''

#     mean=np.mean(x)
#     var=np.var(x)
#     xp=x-mean
#     corr=[1. if l==0 else np.sum(xp[l:]*xp[:-l])/len(x)/var for l in lags]

#     return np.array(corr)

# lagsah = np.linspace(1, 36, 35)
# autocorrro0 = autocorr2(ro0, lagsah )

times = np.arange(0,100000, 10)
print(times[0:10])
# yf3 = fft(ro3)
# xf3 = fftfreq(1000000, 20)
# plt.plot(xf3, 2/1000000 * np.abs(yf3))
# plt.show()
# print(times[0:4])


import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
 
# read the csv data

 
# plot the auto correlation





# plt.figure(figsize = (15, 10))

# plt.subplot(2,3,1)
# plt.plot(times[0:nn], ro0[0:nn])
# plt.xlabel('time(us)')
# plt.ylabel('state')
# plt.title(f'RTS for tau = {taus[taunumber0]}')
# plt.grid()
# plt.show()

# plt.subplot(2,3,2)
# plt.plot(times[0:nn], ro1[0:nn])
# plt.xlabel('time(us)')
# plt.ylabel('state')
# plt.title(f'RTS for tau = {taus[taunumber1]}')
# plt.grid()

# plt.subplot(2,3,3)
# plt.plot(times[0:200], ro2[0:200])
# plt.xlabel('time(us)')
# plt.ylabel('state')
# plt.title(f'RTS for tau = {taus[taunumber2]}')
# plt.grid()

# plt.subplot(2,3,4)
# plt.plot(times[0:300], ro3[0:300])
# plt.xlabel('time(us)')
# plt.ylabel('state')
# plt.title(f'RTS for tau = {taus[taunumber3]}')
# plt.grid()

# plt.subplot(2,3,5)
# plt.plot(times[0:400], ro4[0:400])
# plt.xlabel('time(us)')
# plt.ylabel('state')
# plt.title(f'RTS for tau = {taus[taunumber4]}')
# plt.grid()

# plt.subplot(2,3,6)
# plt.plot(nu, real(ftwid0), 'r', label = f'tau = {taus[0]}us')
# plt.plot(nu, real(ftwid1), 'g', label = f'tau = {taus[1]}us')
# plt.plot(nu, real(ftwid2), 'b', label = f'tau = {taus[2]}us')
# plt.plot(nu, real(ftwid3), 'm', label = f'tau = {taus[3]}us')
# plt.plot(nu, real(ftwid4), 'y', label = f'tau = {taus[4]}us')
plot_acf(np.array(ro3))

# plt.legend()
# plt.xlabel('Frequency(Hz)')
# plt.ylabel('Amplitude')


# plt.show()

# #%% testing plt
#      #why doesn't this show any figure????? 
# times = np.arange(0,10000000, 10)
# plt.plot(times[0:100], ro0[0:100])
# plt.xlabel('time(us)')
# plt.ylabel('state')
# plt.title(f'RTS for tau = {taus[taunumber0]}')
# plt.grid()
# plt.show()
  