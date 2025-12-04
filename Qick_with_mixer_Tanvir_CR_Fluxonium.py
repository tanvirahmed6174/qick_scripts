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
import time
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.pyplot as pl
from tqdm import tqdm
import lmfit

import os

os.chdir(r'C:\qick_scripts')

# import mclient
# from attrdict import AttrDict
from single_qubit import QICK_pulse_grapher
from single_qubit import PulseSequences

Pyro4.config.SERIALIZER = "pickle"
Pyro4.config.PICKLE_PROTOCOL_VERSION=4

ns_host = "192.168.20.101"  # change board use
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

hw_cfg={"ro_ch":0,  #now is 4
        "ro_ch_nqz":1,
        "qubit_ch": 6, #4 for fluxonium charge line, 0 for transmon charge line, 2 for transmon stark shift drive 
        "qubit_ch_nqz": 1,
        "output_ch":[0],
        'qubit2_ch' : 2,
        'qubit2_ch_nqz' : 1,
        "FWM_ch":5,
        "FWM_nqz":1
         # 'DC_ch': 6,
       }

readout_cfg={
    # "ro_length":soccfg.us2cycles(4,gen_ch=0), # [Clock ticks]
    "ro_length":2000, # [Clock ticks]
    
    'ro_adc_length':soccfg.us2cycles(4,ro_ch=0),
    # "f_res": 49.9, # [MHz]
    "f_res": 50.9, # [MHz] was
    # "f_res": -156, # [MHz]

    "ro_phase": 4077539355,
    "adc_trig_offset": 175, # [Clock ticks]
    "ro_gain":4000, # 1 - 32000
    # "cavity_length": soccfg.us2cycles(0, gen_ch=hw_cfg["ro_ch"])
    "pump_length":15000, #[Clock ticks]
    "pump_gain": 21000,
    "threshold": -1.8526307973489367,
    "ar_delay":3
    }

# pi_gain=int(30551)#integer
# pi_gain= int(20471)#integer
# pi_gain= int(24475)#integer
# pi_gain= int(25716)#integer
# pi_gain= int(16000)#integer
# pi_gain= int(26075)#integer
# pi_gain= int(11827)#integer, charge line, was 10db atten
# pi_gain= int(2964)#integer, FTF F2 charge line, 
pi_gain = int(2235)
# pi_gain= int(22927)#integer, flux line


# pi_gain= 18581#integer

qubit_cfg={
    'pulse_type':'drag', #gaussian or square
    # "sigma":soccfg.us2cycles(0.01, gen_ch=hw_cfg['qubit_ch']), #For previous config
    # "sigma":soccfg.us2cycles(0.05, gen_ch=hw_cfg['qubit_ch']), #For ge drive
    # "sigma":6, #For ge drive
    "sigma":4, #For ge drive, charge line
    # "sigma":30, #For ge drive, flux line


    # "sigma":1024, #For ge drive
    "sigma_selective": soccfg.us2cycles(0.500, gen_ch=hw_cfg['qubit_ch']),
    "pi_gain":pi_gain,
    "pi2_gain":pi_gain//2, 
    # "pi2_gain":9800, 
    # "f_ge": 170.53,
    "f_ge" :662.4,
    # "f_ge" : 790.4,
    # "sigma_ef":soccfg.us2cycles(0.1, gen_ch=hw_cfg['qubit2_ch']),
    "sigma_ef":20,
    # "f_ef":9557,
    "f_ef":1062.5,
    # "f_ef":1062.5,


    "relax_delay": 1000,
    "pi_ef":int(6933),   #int
    "reset_threshold":int(readout_cfg["threshold"]*readout_cfg["ro_length"]),
    "FWM_freq":3039.5,
    "FWM_sigma":soccfg.us2cycles(0.8, gen_ch=hw_cfg['FWM_ch']),
    "FWM_gain":15000,
    "delta":2800,
    "alpha":-1.86, # charge line
    # "alpha":4.25, # charge line

    # "alpha":21, # flux line

    'f_pump':-164.6,
    'pump_length': 6000,
    'idle_time': 4,# us
    'pump_gain': 20500
}

g_average = (-1.9571193017523574+15.537373764576131j)
e_average = (-1.7233325243637057+15.553079978173812j)
def Gaussfit(params, x, y):
    est = params['Amp'] * np.exp(-(x-params['freq'])**2/(2 * params['kappa']**2)) + params['off']
    
    return y - est

def gaussian_sum(params, x, data):
    g1 = params['amp1'] * np.exp(-.5 * ((x - params['mean1']) / params['std1']) ** 2)
    g2 = params['amp2'] * np.exp(-.5 * ((x - params['mean2']) / params['std2']) ** 2)
    return data - (g1 + g2)


# def hist(data=None, plot=True, ran=1.0, title = None,set_thres = False):
    
#     ig = data[0]
#     qg = data[1]
#     ie = data[2]
#     qe = data[3]

#     numbins = 100
    
#     xg, yg = np.median(ig), np.median(qg)
#     xe, ye = np.median(ie), np.median(qe)

#     if plot==True:
#         fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(16, 5))
#         fig.tight_layout()

#         axs[0].scatter(ig, qg, label='g', color='b', marker='*',alpha = 0.1)
#         axs[0].scatter(ie, qe, label='e', color='r', marker='*',alpha = 0.1)
#         axs[0].scatter(xg, yg, color='k', marker='o')
#         axs[0].scatter(xe, ye, color='k', marker='o')
#         axs[0].set_xlabel('I (a.u.)')
#         axs[0].set_ylabel('Q (a.u.)')
#         axs[0].legend(loc='upper right')
#         axs[0].set_title('Unrotated')
#         axs[0].axis('equal')
#     """Compute the rotation angle"""
#     theta = -np.arctan2((ye-yg),(xe-xg))
#     """Rotate the IQ data"""
#     ig_new = ig*np.cos(theta) - qg*np.sin(theta)
#     qg_new = ig*np.sin(theta) + qg*np.cos(theta) 
#     ie_new = ie*np.cos(theta) - qe*np.sin(theta)
#     qe_new = ie*np.sin(theta) + qe*np.cos(theta)
    
#     """New means of each blob"""
#     xg, yg = np.median(ig_new), np.median(qg_new)
#     xe, ye = np.median(ie_new), np.median(qe_new)
    
#     if set_thres:
#         print(f'g_average = {xg + 1j * yg}')
#         print(f'e_average = {xe + 1j * ye}')       
    
#     #print(xg, xe)
    
#     xlims = [xg-ran, xe+ran]
#     ylims = [yg-ran, yg+ran]

#     if plot==True:
#         axs[1].scatter(ig_new, qg_new, label='g', color='b', marker='*')
#         axs[1].scatter(ie_new, qe_new, label='e', color='r', marker='*')
#         axs[1].scatter(xg, yg, color='k', marker='o')
#         axs[1].scatter(xe, ye, color='k', marker='o')    
#         axs[1].set_xlabel('I (a.u.)')
#         axs[1].legend(loc='lower right')
#         axs[1].set_title('Rotated')
#         axs[1].axis('equal')

#         """X and Y ranges for histogram"""
        
#         ng, binsg, pg = axs[2].hist(ig_new, bins=numbins, range = xlims, color='b', label='g', alpha=0.5)
#         ne, binse, pe = axs[2].hist(ie_new, bins=numbins, range = xlims, color='r', label='e', alpha=0.5)
#         axs[2].set_xlabel('I(a.u.)')       
        
#     else:        
#         ng, binsg = np.histogram(ig_new, bins=numbins, range = xlims)
#         ne, binse = np.histogram(ie_new, bins=numbins, range = xlims)

#     """Compute the fidelity using overlap of the histograms"""
#     contrast = np.abs((( np.cumsum(ng) + np.sum(ne) - np.cumsum(ne)) / (ng.sum() + ne.sum())))
#     # print(ng, ne, np.cumsum(ng),contrast)
#     tind=contrast.argmax()
#     threshold=binsg[tind]
#     fid = contrast[tind]
#     axs[2].set_title(f"Fidelity = {fid*100:.2f}%")
#     if title is not None:
#         plt.suptitle(title)
#     date = time.localtime()
#     fn = os.path.join(r'C:\_Data', 'images/%s_hist.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
#     fdir = os.path.split(fn)[0]
#     if not os.path.isdir(fdir):
#         os.makedirs(fdir)
#     kwargs = dict()
#     plt.savefig(fn, **kwargs)


#     g_project = ig_new
#     e_project = ie_new
          
          
#     # g_hist, g_bins, patches = ax[IQ].hist(g_project, bins=100, alpha=.4, color='b',orientation = orientation[IQ])
#     # e_hist, e_bins, patches = ax[IQ].hist(e_project, bins=100, alpha=.4, color='r',orientation = orientation[IQ])
#     g_bins = binsg
#     e_bins = binse
#     g_hist = ng
#     e_hist = ne
#     lim = np.max([abs(g_bins),abs(e_bins)])
#     xs = [g_bins[:-1], e_bins[:-1]]
#     g_center = g_bins[np.argmax(g_hist)]
#     e_center = e_bins[np.argmax(e_hist)]
#     colors = ['b', 'r']
#     means = []
#     stds = []
#     amps = []
#     lines = []
#     save_ge = []
#     for i, ys in enumerate([g_hist, e_hist]):
#         params = lmfit.Parameters()
#         params.add('amp1', value=ys[np.argmin(np.abs(xs[i] - g_center))], min=0, max = 1e-8+ys[np.argmin(np.abs(xs[i] - g_center))] * 1.2)
#         params.add('mean1', value=g_center, max = g_center + np.std(xs[i])/2,min =g_center - np.std(xs[i])/2)# vary=False)
#         params.add('std1', value=np.std(xs[i])/2, max =lim, min=1e-7)
#         params.add('amp2', value=ys[np.argmin(np.abs(xs[i] - e_center))], min=0,max =1e-8+ ys[np.argmin(np.abs(xs[i] - e_center))] * 1.2)
#         params.add('mean2', value=e_center, max = e_center + np.std(xs[i])/2,min =e_center - np.std(xs[i])/2)# vary=False)
#         params.add('std2', value=np.std(xs[i])/2, max =lim, min=1e-7)
#         result = lmfit.minimize(gaussian_sum, params, args=(xs[i], ys),method = 'nelder')
#         amps += [result.params['amp1'], result.params['amp2']]
#         means += [result.params['mean1'], result.params['mean2']]
#         stds += [result.params['std1'], result.params['std2']]
#         lmfit.report_fit(result.params)
#         print('residue = %s'%(np.sum(abs(gaussian_sum(result.params, xs[i], ys)))))

#         axs[2].plot(xs[i], -gaussian_sum(result.params, xs[i], 0), color=colors[i], linestyle='dashed',)
            
#         lines += [-gaussian_sum(result.params, xs[i], 0)]
        
#     index_g = np.argmax(amps[0:2])
#     index_e = np.argmax(amps[2:]) + 2
    
#     # index_g = np.argmin(np.abs(means[0:2] - g_center))
#     # index_e = np.argmin(np.abs(means[2:] - e_center)) + 2
#     threshold = (means[index_g]+means[index_e])/2
#     save_ge.append([means[index_g].value,stds[index_g].value,means[index_e].value,stds[index_e].value])
#     print(threshold)
#     plt.axvline(threshold)
#     threshold_indices = [np.where(g_bins == g_bins[np.abs(g_bins-threshold).argmin()])[0][0], np.where(e_bins == e_bins[np.abs(e_bins-threshold).argmin()])[0][0]]
    
#     if means[index_g] < means[index_e]:
#         ge_error_prob = np.sum(g_hist[threshold_indices[0]:])/np.sum(g_hist)
#     #    ge_errors += [ge_error_prob]
#         eg_error_prob = np.sum(e_hist[:threshold_indices[1]])/np.sum(e_hist)
        
#     else:
#         ge_error_prob = np.sum(g_hist[:threshold_indices[0]])/np.sum(g_hist)
#     #    ge_errors += [ge_error_prob]
#         eg_error_prob = np.sum(e_hist[threshold_indices[1]:])/np.sum(e_hist)        
#     #    eg_errors += [eg_error_prob]
    
#     fidelity = 1 - (ge_error_prob + eg_error_prob)/2
#     # F_list.append(fidelity)
#     if fidelity < 0.5:
#         fidelity = 1 - fidelity
#     #    fidelities += [fidelity]
#     print('Fidelity = ', fidelity)
#     print('|g>-|e> error = ', ge_error_prob)
#     print('|e>-|g> error = ', eg_error_prob)
    
#     SNR = np.abs(means[index_e] - means[index_g]) / (stds[index_e] + stds[index_g])*2
#     print('SNR = ', SNR)





#     return fid, threshold, theta, xg + 1j * yg, xe + 1j * ye

def hist(data=None, plot=True, ran=1.0, title = None,set_thres = False, for_active_reset = False):
    
    ig = data[0]
    qg = data[1]
    ie = data[2]
    qe = data[3]

    numbins = 100
    
    xg, yg = np.median(ig), np.median(qg)
    xe, ye = np.median(ie), np.median(qe)

    if plot==True:
        fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(16, 5))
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
    
    xlims = [xg-ran, xe+ran]
    ylims = [yg-ran, yg+ran]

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
    threshold_1=binsg[tind]
    fid = contrast[tind]
    axs[2].set_title(f"Fidelity = {fid*100:.2f}%")



    g_project = ig_new
    e_project = ie_new
    
      
    #P(g|g), P(e|e) calculation
    
    P_gg = np.cumsum(ng)[tind] / np.sum(ng)
    P_ee = (np.sum(ne)-np.cumsum(ne)[tind]) / np.sum(ne)
    
    
          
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
        params.add('amp1', value=ys[np.argmin(np.abs(xs[i] - g_center))], min=0, max = 1e-8+ys[np.argmin(np.abs(xs[i] - g_center))] * 1.2)
        params.add('mean1', value=g_center, max = g_center + np.std(xs[i])/2,min =g_center - np.std(xs[i])/2)# vary=False)
        params.add('std1', value=np.std(xs[i])/2, max =lim, min=1e-7)
        params.add('amp2', value=ys[np.argmin(np.abs(xs[i] - e_center))], min=0,max =1e-8+ ys[np.argmin(np.abs(xs[i] - e_center))] * 1.2)
        params.add('mean2', value=e_center, max = e_center + np.std(xs[i])/2,min =e_center - np.std(xs[i])/2)# vary=False)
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
    # print(threshold)
    if for_active_reset:
        plt.axvline(threshold)
    else:
        plt.axvline(threshold_1)
    # threshold_indices = [np.where(g_bins == g_bins[np.abs(g_bins-threshold).argmin()])[0][0], np.where(e_bins == e_bins[np.abs(e_bins-threshold).argmin()])[0][0]]
    threshold_indices = [np.abs(g_bins-threshold).argmin(), np.abs(e_bins-threshold).argmin()]

    
    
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
    # print('Fidelity = ', fidelity)
    # print('|g>-|e> error = ', ge_error_prob)
    # print('|e>-|g> error = ', eg_error_prob)
    P_gg_1 = 1 - ge_error_prob
    P_ee_1 = 1 - eg_error_prob
    
    SNR = np.abs(means[index_e] - means[index_g]) / (stds[index_e] + stds[index_g])*2
    print('SNR = ', SNR)
    
    if title is not None:
        plt.suptitle(title)
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_hist.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    if for_active_reset:
        return fidelity, threshold, theta, xg + 1j * yg, xe + 1j * ye, P_gg_1, P_ee_1
    else:
        return fid, threshold_1, theta, xg + 1j * yg, xe + 1j * ye, P_gg, P_ee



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
    theta_list = np.linspace(0,np.pi, 401)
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

def hist_g_chi(data=None, plot=True, ran=1.0, title = None,set_thres = False):
    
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
    theta_list = np.linspace(0,np.pi, 401)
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
        

    # date = time.localtime()
    # fn = os.path.join(r'C:\_Data', 'images/%s_hist.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    # fdir = os.path.split(fn)[0]
    # if not os.path.isdir(fdir):
    #     os.makedirs(fdir)
    # kwargs = dict()
    # plt.savefig(fn, **kwargs)

    if result.params['amp1'].value > result.params['amp2'].value:
        return threshold, theta, xg + 1j * yg, result.params['mean1'].value + 1j * yg, result.params['mean2'].value + 1j * yg
    else:
        return threshold, theta, xg + 1j * yg, result.params['mean2'].value + 1j * yg, result.params['mean1'].value + 1j * yg


def hist_g_TLS(data=None, plot=True, ran=1.0, title = None,set_thres = False):
    
    ig = data[0]
    qg = data[1]


    numbins = 100
    
    xg, yg = np.median(ig), np.median(qg)
   
        
    """Compute the rotation angle"""
    theta_list = np.linspace(0,np.pi, 401)
    spread = np.zeros(len(theta_list))
    for itheta, theta in enumerate(theta_list):
        ig_new = ig*np.cos(theta) - qg*np.sin(theta)
        qg_new = ig*np.sin(theta) + qg*np.cos(theta) 

        spread[itheta] = np.std(ig_new)

    theta = theta_list[np.argmax(spread)]
    
    
    
    
    # if set_thres is False:
    #     theta = 0
    re_set_theta = True
    while re_set_theta:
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
        
        if result.params['amp1'].value > result.params['amp2'].value:
            re_set_theta = False
        else:
            theta = np.pi + theta
            

        

    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_hist.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)


    # return threshold, theta, xg + 1j * yg, result.params['mean1'].value, result.params['mean2'].value
    # if result.params['amp1'].value > result.params['amp2'].value:
    return threshold, theta, xg + 1j * yg, result.params['mean1'].value, result.params['mean2'].value
    # else:
    #     return threshold, theta, xg + 1j * yg, result.params['mean2'].value, result.params['mean1'].value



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
#%% Saving parameters function added 09/12/2024

import os
from datetime import datetime

def save_parameters(config, custom_text=""):
    """
    Save all parameters from the config dictionary to a text file.
    
    Parameters:
    - config: Dictionary containing all the parameters to save.
    - custom_text: Optional text to include in the filename.
    """
    # Create a unique log file name based on the current date and time
    current_time_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file_name = f'parameters_{current_time_str}{custom_text}.txt'
    log_file_path = os.path.join(r'C:\_Data\Channels and parameters', log_file_name)

    # Prepare the log entry
    log_entries = []
    for key, value in config.items():
        if callable(value):  # Check if the value is callable (like a function)
            log_entries.append(f"{key}: {str(value)}\n")  # Save the callable as a string
        else:
            log_entries.append(f"{key}: {value}\n")

    # Write the log entries to the file
    with open(log_file_path, 'w') as log_file:
        log_file.writelines(log_entries)
    
    print(f"Parameters saved to {log_file_path}")
    
    
    


import os
from datetime import datetime

def save_parameters(config, custom_text=""):
    """
    Save all parameters from the config dictionary to a text file.
    
    Parameters:
    - config: Dictionary containing all the parameters to save.
    - custom_text: Optional text to include in the filename.
    """
    # Define the directory path
    folder_path = r'C:\_Data\Channels and parameters'
    
    # Create the folder if it does not exist
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    
    # Create a unique log file name based on the current date and time
    current_time_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file_name = f'parameters_{current_time_str}{custom_text}.txt'
    log_file_path = os.path.join(folder_path, log_file_name)

    # Prepare the log entry
    log_entries = []
    for key, value in config.items():
        if callable(value):  # Check if the value is callable (like a function)
            log_entries.append(f"{key}: {str(value)}\n")  # Save the callable as a string
        else:
            log_entries.append(f"{key}: {value}\n")

    # Write the log entries to the file
    with open(log_file_path, 'w') as log_file:
        log_file.writelines(log_entries)
    
    print(f"Parameters saved to {log_file_path}")



    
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
# adc1, adc2 = prog.acquire(soc, load_pulses=True, progress=True)

# Plot results.
plt.figure()
plt.subplot(111, title=f"Averages = {config['soft_avgs']}", xlabel="Clock ticks", ylabel="Transmission (adc levels)")
plt.plot(adc1[0], label="I value; ADC 0")
plt.plot(adc1[1], label="Q value; ADC 0")
#plt.plot(adc2[0], label="I value; ADC 1")
#plt.plot(adc2[1], label="Q value; ADC 1")
plt.legend()
plt.axvline(readout_cfg["adc_trig_offset"])


#%% Cavity spectroscopy
 
if 1: # cavity Spec.                 
    from single_qubit import cavity_spec
    expt_cfg={"reps":2000,
              # "center":-75.1, # Mhz 
              "center":51, # Mhz 

              "span":20 #Mhz
            #   "center":5000, "span":10000
            , "expts":100
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    S21_transmisson = 0
    S21_hanger = 1
    
    config['relax_delay'] = 5  #us
    config['ro_length'] = 2000
    
    start = datetime.now()
    fig, axes = plt.subplots(2,1)
    qubit_pulse_list = [False]
    # for ro_gain in [9000,13000,14000,15000]:
    # for ro_gain in [3000,5000,8000,12000,15000,18000,20000]:#,31000]:#,20000,30000]:
    for ro_gain in [2000,4000, 6000, 8000]:

        config['ro_gain'] = int(ro_gain)
        
        S21_complex = np.zeros([2,expt_cfg["expts"]],dtype = 'complex')
        
        
        
        for iqubit, qubit_pulse in enumerate(qubit_pulse_list):
            if qubit_pulse:
                config['relax_delay'] = 1500
                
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
            
            def S21_hanger(params, x, y):
                est = (1* np.exp(1j * params['phi1']) + params['kappa_c']/params['kappa_i'] *np.exp(1j *(params['phi2']))* 1/(1 + 
                            1j * 2 * (x - params['omega_0'])/params['kappa_i']) ) 
                est = 1/est * params['bg']
                return np.abs(est) - y
            
            # def S21_hanger(params, x, y):
            #     est1 = (1* np.exp(1j * params['phi1']) + params['kappa_c']/params['kappa_i'] *np.exp(1j *(params['phi2']))* 1/(1 + 
            #                 1j * 2 * (x - params['omega_0'])/params['kappa_i']) ) 
            #     est2 = (1* np.exp(1j * params['phi1']) + params['kappa_c']/params['kappa_i'] *np.exp(1j *(params['phi2']))* 1/(1 + 
            #                 1j * 2 * (x - params['omega_1'])/params['kappa_i']) ) 
            #     est1 = 1/est1 * params['bg1']
            #     est2 = 1/est2 * params['bg2']
            #     est = est1 + est2

            #     return np.abs(est) - y
            
            
            params = lmfit.Parameters()
            
            if ys.mean() < 0.5*(ys.max() + ys.min()):
                omega_0 = xs[np.argmax(ys)]
            else:
                omega_0 = xs[np.argmin(ys)]
            
            if S21_transmisson:
                params.add('kappa_prod', value= (np.max(np.abs(amps))*0.2)**2.001, min = 0)#,vary = False)
                params.add('omega_c', value=omega_0*1.02,min = omega_0*0.998, max = omega_0 * 1.02)#,vary = False)
                params.add('kappa_a', value=0.2, min = 0)#, max = 4e6)#,vary = False)
                params.add('roff',value = amps[0])#,vary = False)
                params.add('ioff',value = amps[0])#, vary = False)
                            
                result = lmfit.minimize(S21, params, args=(xs, ys))
                lmfit.report_fit(result.params)
                print(('total Q: ',result.params['omega_c'].value/result.params['kappa_a'].value))
            
                plt.figure()
                fitdata = np.sqrt(result.params['kappa_prod'].value)/(-1j*(freqs-result.params['omega_c'].value)-(result.params['kappa_a'].value)/2.0 )
                fitdata = fitdata + result.params['roff'].value + 1j*result.params['ioff'].value
                plt.plot(xs, np.abs(fitdata), '--',label = 'freq = %s MHz\n kappa = %s MHz'%(result.params['omega_c'].value,result.params['kappa_a'].value))
                plt.plot(xs, ys,  "-o",markersize=4,label ='ro gain = %s'%(config['ro_gain'] ))
                plt.xlabel('frequency (MHz)')
                plt.title('resonator spec.')
                plt.legend()
                plt.show()
            
            
            
                phases = np.unwrap(phases)
                a,b = np.polyfit(fpts, phases,1)
                
                axes[1].plot(fpts, phases - (a*fpts+b),'o-', label=config['ro_gain'])
                axes[1].set_xlabel("freq (MHz)")
                axes[1].legend()
                max_freq=fpts[np.argmax(amps)]
                print(max_freq)
            # plt.show()
            # max_freq=fpts[np.argmin(amps)]
            # print('min', max_freq)
                S21_complex[iqubit] = amps * np.exp(1j * phases/180 * np.pi)
            
            # def S21_hanger(params, x, y):
            #     est = (1* np.exp(1j * params['phi1']) + params['kappa_c']/params['kappa_i'] *np.exp(1j *(params['phi2']))* 1/(1 + 
            #                 1j * 2 * (x - params['omega_0'])/params['kappa_i']) ) 
            #     est = 1/est * params['bg']
            #     return np.abs(est) - y    
            
            if S21_hanger:
                kappa = (freqs[-1] - freqs[0])/10
                params.add('omega_0', value=omega_0,min = omega_0*0.998, max = omega_0 * 1.02)#,vary = False)
                # params.add('omega_1', value=omega_0,min = omega_0*0.998, max = omega_0 * 1.02)#,vary = False)
                params.add('kappa_i', value=kappa, min = 0)#, max = 4e6)#,vary = False)
                params.add('kappa_c', value=kappa*2, min = 0)#, max = 4e6)#,vary = False)
                params.add('bg', value= np.min(np.abs(ys)), min = 0)#,vary = False)
                # params.add('bg1', value= np.min(np.abs(ys)), min = 0)#,vary = False)
                # params.add('bg2', value= np.min(np.abs(ys)), min = 0)#,vary = False)
                params.add('phi1',value = -np.angle(ys[0] + ys[-1]), max = 1.5*np.pi, min = -1.5*np.pi, vary = False)
                params.add('phi2',value = 0, max = 1.5*np.pi, min = -1.5*np.pi)#, vary = False)

                            
                result = lmfit.minimize(S21_hanger, params, args=(xs, ys))
                lmfit.report_fit(result.params)
                print ('coupling Q: ',result.params['omega_0'].value/result.params['kappa_c'].value)
            
                plt.figure()
                fitdata = (1* np.exp(1j *result.params['phi1'].value) +result.params['kappa_c'].value/result.params['kappa_i'].value *np.exp(1j *(result.params['phi2'].value))* 1/(1 + 
                            1j * 2 * (freqs - result.params['omega_0'].value)/result.params['kappa_i'].value)) 
                fitdata = 1/fitdata * result.params['bg'].value
                # fitdata2 = (1* np.exp(1j *result.params['phi1'].value) +result.params['kappa_c'].value/result.params['kappa_i'].value *np.exp(1j *(result.params['phi2'].value))* 1/(1 + 
                #             1j * 2 * (freqs - result.params['omega_0'].value)/result.params['kappa_i'].value)) 
                # fitdata2 = 1/fitdata2 * result.params['bg1'].value
                # fitdata1 = (1* np.exp(1j *result.params['phi1'].value) +result.params['kappa_c'].value/result.params['kappa_i'].value *np.exp(1j *(result.params['phi2'].value))* 1/(1 + 
                #             1j * 2 * (freqs - result.params['omega_1'].value)/result.params['kappa_i'].value)) 
                # fitdata1 = 1/fitdata1 * result.params['bg2'].value
                # fitdata = fitdata1+fitdata2

                plt.plot(xs, np.abs(fitdata), '--',label = 'freq = %s MHz\n kappa = %s MHz'%(result.params['omega_0'].value,result.params['kappa_c'].value+result.params['kappa_i'].value))
                plt.plot(xs, ys,  "-o",markersize=4,label ='ro gain = %s'%(config['ro_gain'] ))
                plt.xlabel('frequency (MHz)')
                plt.title('resonator spec.')
                plt.legend()
                plt.show()
            
            
            
                phases = np.unwrap(phases)
                a,b = np.polyfit(fpts, phases,1)
                
                axes[1].plot(fpts, phases - (a*fpts+b),'o-', label=config['ro_gain'])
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
        
        
        
        
save_parameters(config, "_Cavity_Spectroscopy")


#%% Cavity spec vs ro gain


import numpy as np
import matplotlib.pyplot as plt
import lmfit
from tqdm import tqdm
from datetime import datetime
import os, time

# --- Experiment configuration ---
ro_gain_list = np.arange(1000, 30500, 3000)   # 500 → 30000
expt_cfg = {"reps":2000, "center":50.8, "span":5, "expts":100}
config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}

config['relax_delay'] = 5
config['ro_length'] = 2000
S21_hanger = 1

fpts = expt_cfg["center"] + expt_cfg["span"] * np.linspace(-0.5, 0.5, expt_cfg["expts"])
amps_vs_gain = np.zeros((len(ro_gain_list), len(fpts)))

# For storing fitted results
fit_freqs = []   # f0 per gain
fit_kappas = []  # (kappa_i + kappa_c) per gain

start = datetime.now()
for gi, ro_gain in enumerate(ro_gain_list):
    config['ro_gain'] = int(ro_gain)
    amps = []
    print(f"\n▶ Measuring at ro_gain = {ro_gain}")

    for f in tqdm(fpts, desc=f"Gain {ro_gain}"):
        config["frequency"] = f
        rspec = cavity_spec.SingleToneSpectroscopyProgram(soccfg, config, prePulse_ge=False)
        avgi, avgq = rspec.acquire(soc, load_pulses=True)
        amp = np.abs(avgi[0][0] + 1j * avgq[0][0])
        amps.append(amp)

    amps = np.array(amps)
    amps_vs_gain[gi, :] = amps

    # ----------- Fit S21_hanger ------------
    xs, ys = fpts, amps
    omega_0 = xs[np.argmin(ys)] if ys.mean() > 0.5*(ys.max()+ys.min()) else xs[np.argmax(ys)]

    def S21_hanger(params, x, y):
        est = (1*np.exp(1j*params['phi1'])
              + params['kappa_c']/params['kappa_i']*np.exp(1j*params['phi2'])
              * 1/(1+1j*2*(x-params['omega_0'])/params['kappa_i']))
        est = 1/est * params['bg']
        return np.abs(est) - y

    params = lmfit.Parameters()
    kappa_guess = (xs[-1]-xs[0])/10
    params.add('omega_0', value=omega_0, min=omega_0*0.995, max=omega_0*1.005)
    params.add('kappa_i', value=kappa_guess, min=0)
    params.add('kappa_c', value=kappa_guess, min=0)
    params.add('bg', value=np.max(ys), min=0)
    params.add('phi1', value=0, vary=False)
    params.add('phi2', value=0)

    result = lmfit.minimize(S21_hanger, params, args=(xs, ys))
    fit_freqs.append(result.params['omega_0'].value)
    fit_kappas.append(result.params['kappa_i'].value + result.params['kappa_c'].value)

    # Plot individual fit
    plt.figure(figsize=(6,4))
    fitdata = (1*np.exp(1j*result.params['phi1'].value)
              + result.params['kappa_c'].value/result.params['kappa_i'].value*np.exp(1j*result.params['phi2'].value)
              * 1/(1+1j*2*(xs-result.params['omega_0'].value)/result.params['kappa_i'].value))
    fitdata = 1/fitdata * result.params['bg'].value
    plt.plot(xs, ys, 'o', label=f'ro_gain={ro_gain}')
    plt.plot(xs, np.abs(fitdata), '--', label='fit')
    plt.xlabel('Frequency (MHz)')
    plt.ylabel('|S21| amplitude')
    plt.title(f'Fit at ro_gain={ro_gain}')
    plt.legend()
    plt.tight_layout()
    plt.show()

end = datetime.now()
print(f"✅ Runtime: {end - start}")

# ---------- 2D map of raw data ----------
plt.figure(figsize=(8,6))
extent = [fpts[0], fpts[-1], ro_gain_list[0], ro_gain_list[-1]]
plt.imshow(amps_vs_gain, aspect='auto', origin='lower', extent=extent, cmap='viridis')
plt.colorbar(label='|S21| amplitude')
plt.xlabel('Frequency (MHz)')
plt.ylabel('Readout gain')
plt.title('Cavity transmission vs. readout gain')
plt.tight_layout()
plt.show()

date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_Cavity transmission vs. readout gain.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)
# ---------- Fitted parameter trends ----------
fit_freqs = np.array(fit_freqs)
fit_kappas = np.array(fit_kappas)

fig, ax1 = plt.subplots(figsize=(8,5))
ax1.plot(ro_gain_list, fit_freqs, 'o-', color='C0', label='Resonance frequency (MHz)')
ax1.set_xlabel('Readout gain')
ax1.set_ylabel('Resonance frequency (MHz)', color='C0')
ax2 = ax1.twinx()
ax2.plot(ro_gain_list, fit_kappas, 's--', color='C1', label='Total linewidth (κ)')
ax2.set_ylabel('κ (MHz)', color='C1')
plt.title('Fitted cavity parameters vs readout gain')
plt.tight_layout()
plt.show()


date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_Fitted cavity parameters vs readout gain.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

# ---------- Save data ----------
date = time.localtime()
save_dir = r'C:\_Data'
os.makedirs(save_dir, exist_ok=True)
np.savez(os.path.join(save_dir, 'cavity_gain_sweep_fits.npz'),
         ro_gain_list=ro_gain_list,
         fpts=fpts,
         amps_vs_gain=amps_vs_gain,
         fit_freqs=fit_freqs,
         fit_kappas=fit_kappas)




#%% cavity Spectroscopy for chi
if 1:
    from single_qubit import SSR
    
    sweep_list = np.linspace(10000, 15000,1)   
    # sweep_list = np.linspace(48.8, 52.4,1) 
    # sweep_list2 = np.linspace(48, 49.5,1) 
    # sweep_list2 = np.linspace(46, 48.5,101)  
    sweep_list2 = np.linspace(45, 55,51)   


    SNR_list = []    
    Signal_list = []
    Noise_list = []
    F_list = []
    
    # gamp_list = []
    
    g_avgs_amp = []
    e_avgs_amp = []
    g_avgs_phase = []
    e_avgs_phase = []

    # set_thres = False
    set_thres = True
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # import mclient
    # twpa_pump = mclient.instruments['twpa_pump']
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            expt_cfg={
            "reps":2000, "expts":1, "start": 0, "step": qubit_cfg["pi_gain"],
                   }
            
            readout_cfg['ro_gain'] = 2000
            # readout_cfg['ro_gain'] = int(sweep_item)
            # readout_cfg['ro_length'] = 2000
            # readout_cfg['ro_length'] = 1000

            # readout_cfg['ro_adc_length'] = readout_cfg['ro_length']*(20/30)
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = sweep_item2
            # readout_cfg['f_res'] = 47.4
            # readout_cfg['f_res'] = 51.1
            
            # config['pi_gain'] =0
            config={**hw_cfg,**readout_cfg,**qubit_cfg, **expt_cfg} #combine configs
            # config['f_ge'] = config['f_ef']
            config['relax_delay'] = 1500
            config['f_res'] = sweep_item2
            # config['sigma_cav'] = 300
            # config['pi_gain_cav'] = 30000
            # config['f_01'] = 3036.72
            # config["ro_phase"] = soccfg.deg2reg(-45*180/np.pi, gen_ch=0)
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True)
            di0, dq0= ssp.acquire(soc, load_pulses=True,progress=True)

            

            if len(sweep_list2)>2 or len(sweep_list)>2:
                title = f'sweep 1 = {sweep_item}, sweep 2 = {sweep_item2}'
            else:
                title = None   
            
            threshold, angle, g_rotate, g_avg, e_avg = hist_g_chi(data=[di0[0], dq0[0]],  plot=True, ran=np.max(abs(di0)),
                                                title = title, set_thres = set_thres)
                                                # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
            
            g_avgs_amp.append(np.abs(g_avg))
            e_avgs_amp.append(np.abs(e_avg))
            g_avgs_phase.append(np.angle(g_avg))
            e_avgs_phase.append(np.angle(e_avg))
            
            if len(sweep_list)*len(sweep_list2)>2:                
                plt.close('all')
            

            # if set_thres is False:
            #     g_average = np.average(di0[0]) + 1j * np.average(dq0[0])
            #     # e_average = np.average(di0[1]) + 1j * np.average(dq0[1])
            #     print(f'g_average = {np.average(di0[0]) + 1j * np.average(dq0[0])}')
            #     # print(f'e_average = {np.average(di0[1]) + 1j * np.average(dq0[1])}')
                
                
            # else:
            #     g_average = g_rotate
            #     # e_average = e_rotate    
            #     print(f'g_average = {g_rotate}')
            #     # print(f'e_average = {e_rotate}')
            #     print(f'"ro_phase" : {soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)}')
            # print('g amp :',np.abs(g_rotate))
            # # print('e amp :',np.abs(e_rotate))
            # # print('fidelity :', fid)
            # print('angle :', angle)
            # print('threshold:',threshold)
            # F_list.append(fid)
            # gamp_list.append(np.abs(g_rotate))

            # if set_thres:
            #     readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
            #     readout_cfg["threshold"]=threshold
            #     qubit_cfg["reset_threshold"]=int(readout_cfg["threshold"]*readout_cfg["ro_length"])
       
    plt.figure()
    # plt.plot(sweep_list,Signal_list, label = 'Signal')
    # plt.plot(sweep_list,Noise_list, label = 'Noise')
    # plt.plot(sweep_list,SNR_list, label = 'SNR')
    plt.plot(sweep_list2,g_avgs_amp, label = 'g blob amp')
    plt.plot(sweep_list2,e_avgs_amp, label = 'e blob amp')
    # plt.xlabel('twpa_pump power')
    plt.legend()
    plt.tight_layout()    
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_g_e_spec_amp.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
        kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    plt.figure()
    # plt.plot(sweep_list,Signal_list, label = 'Signal')
    # plt.plot(sweep_list,Noise_list, label = 'Noise')
    # plt.plot(sweep_list,SNR_list, label = 'SNR')
    plt.plot(sweep_list2,g_avgs_phase, label = 'g blob phase')
    plt.plot(sweep_list2,e_avgs_phase, label = 'e blob phase')
    # plt.xlabel('twpa_pump power')
    plt.legend()
    plt.tight_layout()    
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_g_e_spec_phase.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
        kwargs = dict()
    plt.savefig(fn, **kwargs)

#%% cavity Spectroscopy V2
if 1: # cavity Spec.                 
    from single_qubit import Cavity_spec_V2
    expt_cfg={"reps":2000,
              "center":50, # Mhz 
              "span":15 #Mhz
            #   "center":5000, "span":10000
            , "expts":100
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    S21_transmisson = 0
    S21_hanger = 1
    
    config['relax_delay'] = 5  #us
    config['ro_length'] = 2000
    
    start = datetime.now()
    fig, axes = plt.subplots(2,1)
    qubit_pulse_list = [False]
    # for ro_gain in [9000,13000,14000,15000]:
    for ro_gain in [5000,8000,10000]:#,31000]:#,20000,30000]:
    # for ro_gain in [8000,10000,12000,15000]:

        config['ro_gain'] = int(ro_gain)
        
        S21_complex = np.zeros([2,expt_cfg["expts"]],dtype = 'complex')
        
        
        
        for iqubit, qubit_pulse in enumerate(qubit_pulse_list):
            if qubit_pulse:
                config['relax_delay'] = 1000
                
            fpts=expt_cfg["center"] + expt_cfg["span"]*np.linspace(-0.5, 0.5, expt_cfg["expts"])
            
            amps=[]
            phases = []
            avgi_list = []
            avgq_list = []
            for f in tqdm(fpts):
                config["frequency"]=f
            
                rspec=Cavity_spec_V2.SingleToneSpectroscopyProgram(soccfg, config,final_delay=0.5)#,prePulse_ge=qubit_pulse)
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
            axes[0].plot(fpts, amps,'o-', label=config['ro_gain'])
            axes[0].legend()
            
            
            xs=fpts
            freqs=fpts
            ys=amps
            def S21(params, x, y):
                est = np.sqrt(params['kappa_prod'])/(-1j*(x-params['omega_c'])-(params['kappa_a'])/2.0 )
            
                est = est + params['roff'] + 1j*params['ioff']
                
                return np.abs(est) - y
            
            def S21_hanger(params, x, y):
                est = (1* np.exp(1j * params['phi1']) + params['kappa_c']/params['kappa_i'] *np.exp(1j *(params['phi2']))* 1/(1 + 
                            1j * 2 * (x - params['omega_0'])/params['kappa_i']) ) 
                est = 1/est * params['bg']
                return np.abs(est) - y
            
            # def S21_hanger(params, x, y):
            #     est1 = (1* np.exp(1j * params['phi1']) + params['kappa_c']/params['kappa_i'] *np.exp(1j *(params['phi2']))* 1/(1 + 
            #                 1j * 2 * (x - params['omega_0'])/params['kappa_i']) ) 
            #     est2 = (1* np.exp(1j * params['phi1']) + params['kappa_c']/params['kappa_i'] *np.exp(1j *(params['phi2']))* 1/(1 + 
            #                 1j * 2 * (x - params['omega_1'])/params['kappa_i']) ) 
            #     est1 = 1/est1 * params['bg1']
            #     est2 = 1/est2 * params['bg2']
            #     est = est1 + est2

            #     return np.abs(est) - y
            
            
            params = lmfit.Parameters()
            
            if ys.mean() < 0.5*(ys.max() + ys.min()):
                omega_0 = xs[np.argmax(ys)]
            else:
                omega_0 = xs[np.argmin(ys)]
            
            if S21_transmisson:
                params.add('kappa_prod', value= (np.max(np.abs(amps))*0.2)**2.001, min = 0)#,vary = False)
                params.add('omega_c', value=omega_0*1.02,min = omega_0*0.998, max = omega_0 * 1.02)#,vary = False)
                params.add('kappa_a', value=0.2, min = 0)#, max = 4e6)#,vary = False)
                params.add('roff',value = amps[0])#,vary = False)
                params.add('ioff',value = amps[0])#, vary = False)
                            
                result = lmfit.minimize(S21, params, args=(xs, ys))
                lmfit.report_fit(result.params)
                print(('total Q: ',result.params['omega_c'].value/result.params['kappa_a'].value))
            
                plt.figure()
                fitdata = np.sqrt(result.params['kappa_prod'].value)/(-1j*(freqs-result.params['omega_c'].value)-(result.params['kappa_a'].value)/2.0 )
                fitdata = fitdata + result.params['roff'].value + 1j*result.params['ioff'].value
                plt.plot(xs, np.abs(fitdata), '--',label = 'freq = %s MHz\n kappa = %s MHz'%(result.params['omega_c'].value,result.params['kappa_a'].value))
                plt.plot(xs, ys,  "-o",markersize=4,label ='ro gain = %s'%(config['ro_gain'] ))
                plt.xlabel('frequency (MHz)')
                plt.title('resonator spec.')
                plt.legend()
                plt.show()
            
            
            
                phases = np.unwrap(phases)
                a,b = np.polyfit(fpts, phases,1)
                
                axes[1].plot(fpts, phases - (a*fpts+b),'o-', label=config['ro_gain'])
                axes[1].set_xlabel("freq (MHz)")
                axes[1].legend()
                max_freq=fpts[np.argmax(amps)]
                print(max_freq)
            # plt.show()
            # max_freq=fpts[np.argmin(amps)]
            # print('min', max_freq)
                S21_complex[iqubit] = amps * np.exp(1j * phases/180 * np.pi)
            
            # def S21_hanger(params, x, y):
            #     est = (1* np.exp(1j * params['phi1']) + params['kappa_c']/params['kappa_i'] *np.exp(1j *(params['phi2']))* 1/(1 + 
            #                 1j * 2 * (x - params['omega_0'])/params['kappa_i']) ) 
            #     est = 1/est * params['bg']
            #     return np.abs(est) - y    
            
            if S21_hanger:
                kappa = (freqs[-1] - freqs[0])/10
                params.add('omega_0', value=omega_0,min = omega_0*0.998, max = omega_0 * 1.02)#,vary = False)
                # params.add('omega_1', value=omega_0,min = omega_0*0.998, max = omega_0 * 1.02)#,vary = False)
                params.add('kappa_i', value=kappa, min = 0)#, max = 4e6)#,vary = False)
                params.add('kappa_c', value=kappa*2, min = 0)#, max = 4e6)#,vary = False)
                params.add('bg', value= np.min(np.abs(ys)), min = 0)#,vary = False)
                # params.add('bg1', value= np.min(np.abs(ys)), min = 0)#,vary = False)
                # params.add('bg2', value= np.min(np.abs(ys)), min = 0)#,vary = False)
                params.add('phi1',value = -np.angle(ys[0] + ys[-1]), max = 1.5*np.pi, min = -1.5*np.pi, vary = False)
                params.add('phi2',value = 0, max = 1.5*np.pi, min = -1.5*np.pi)#, vary = False)

                            
                result = lmfit.minimize(S21_hanger, params, args=(xs, ys))
                lmfit.report_fit(result.params)
                print ('coupling Q: ',result.params['omega_0'].value/result.params['kappa_c'].value)
            
                plt.figure()
                fitdata = (1* np.exp(1j *result.params['phi1'].value) +result.params['kappa_c'].value/result.params['kappa_i'].value *np.exp(1j *(result.params['phi2'].value))* 1/(1 + 
                            1j * 2 * (freqs - result.params['omega_0'].value)/result.params['kappa_i'].value)) 
                fitdata = 1/fitdata * result.params['bg'].value
                # fitdata2 = (1* np.exp(1j *result.params['phi1'].value) +result.params['kappa_c'].value/result.params['kappa_i'].value *np.exp(1j *(result.params['phi2'].value))* 1/(1 + 
                #             1j * 2 * (freqs - result.params['omega_0'].value)/result.params['kappa_i'].value)) 
                # fitdata2 = 1/fitdata2 * result.params['bg1'].value
                # fitdata1 = (1* np.exp(1j *result.params['phi1'].value) +result.params['kappa_c'].value/result.params['kappa_i'].value *np.exp(1j *(result.params['phi2'].value))* 1/(1 + 
                #             1j * 2 * (freqs - result.params['omega_1'].value)/result.params['kappa_i'].value)) 
                # fitdata1 = 1/fitdata1 * result.params['bg2'].value
                # fitdata = fitdata1+fitdata2

                plt.plot(xs, np.abs(fitdata), '--',label = 'freq = %s MHz\n kappa = %s MHz'%(result.params['omega_0'].value,result.params['kappa_c'].value))
                plt.plot(xs, ys,  "-o",markersize=4,label ='ro gain = %s'%(config['ro_gain'] ))
                plt.xlabel('frequency (MHz)')
                plt.title('resonator spec.')
                plt.legend()
                plt.show()
            
            
            
                phases = np.unwrap(phases)
                a,b = np.polyfit(fpts, phases,1)
                
                axes[1].plot(fpts, phases - (a*fpts+b),'o-', label=config['ro_gain'])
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

#%% cavity Spectroscopy with active reset
if 1: # cavity Spec.                 
    from single_qubit import cavity_spec_test_changing_ADC
    span = 10
    expts = 100
    center = 50
    step = span/expts
    expt_cfg={"start":center-span/2, "step":span/expts, "expts":expts, "reps":2000,"rounds":10,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    config['relax_delay'] = 5  #us
    config['ro_length'] = 2000
    
    start = datetime.now()
    fig, axes = plt.subplots(2,1)
    qubit_pulse_list = [False]
    # for ro_gain in [9000,13000,14000,15000]:
    for ro_gain in [6000]:#,31000]:#,20000,30000]:
    # for ro_gain in [8000,10000,12000,15000]:

        config['ro_gain'] = int(ro_gain)
        
        S21_complex = np.zeros([2,expt_cfg["expts"]],dtype = 'complex')
        
        
        
        for iqubit, qubit_pulse in enumerate(qubit_pulse_list):
            if qubit_pulse:
                config['relax_delay'] = 150
                
            # fpts=expt_cfg["center"] + expt_cfg["span"]*np.linspace(-0.5, 0.5, expt_cfg["expts"])
            
            amps=[]
            phases = []
            avgi_list = []
            avgq_list = []
            config["frequency"]=f
        
            rspec=cavity_spec_test_changing_ADC.SingleToneSpectroscopyProgram(soccfg, config,prePulse_ge=qubit_pulse)
            expt_pts,avgi,avgq=rspec.acquire(soc, load_pulses=True)
            amp=np.abs(avgi[0][1]+1j*avgq[0][1])
            amps.append(amp)
            avgi_list.append(avgi[0][1])
            avgq_list.append(avgq[0][1])
            
            phase = np.angle(avgi[0][1]+1j*avgq[0][1])
            phases.append(phase)
            amps=np.array(amps)
            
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
                            
            result = lmfit.minimize(S21, params, args=(xs, ys))
            lmfit.report_fit(result.params)
            print(('total Q: ',result.params['omega_c'].value/result.params['kappa_a'].value))
            
            plt.figure()
            fitdata = np.sqrt(result.params['kappa_prod'].value)/(-1j*(freqs-result.params['omega_c'].value)-(result.params['kappa_a'].value)/2.0 )
            fitdata = fitdata + result.params['roff'].value + 1j*result.params['ioff'].value
            plt.plot(xs, np.abs(fitdata), '--',label = 'freq = %s MHz\n kappa = %s MHz'%(result.params['omega_c'].value,result.params['kappa_a'].value))
            plt.plot(xs, ys,  "-o",markersize=4,label ='ro gain = %s'%(config['ro_gain'] ))
            plt.xlabel('frequency (MHz)')
            plt.title('resonator spec.')
            plt.legend()
            plt.show()
            
            
            
            phases = np.unwrap(phases)
            a,b = np.polyfit(fpts, phases,1)
            
            axes[1].plot(fpts, phases - (a*fpts+b),'o-', label=config['ro_gain'])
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
        
        
        
        
save_parameters(config, "_Cavity_Spectroscopy")

# %% sweep flux for cavity
if 1:  # c
    class SingleToneSpectroscopyProgram(qk.AveragerProgram):
        def __init__(self, soccfg, cfg, prePulse_ge=False):

            self.cfg = cfg

            self.prePulse_ge = prePulse_ge
            super().__init__(soccfg, self.cfg)

        def initialize(self):
            cfg = self.cfg
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg["ro_ch_nqz"])  # Readout
            for ch in [0]:  # configure the readout lengths and downconversion frequencies
                self.declare_readout(ch=ch, length=cfg["ro_length"],
                                     freq=cfg["frequency"], gen_ch=cfg["ro_ch"])

            # convert frequency to dac frequency (ensuring it is an available adc frequency)
            freq = self.freq2reg(
                cfg["frequency"], gen_ch=cfg["ro_ch"], ro_ch=0)
            self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=freq, phase=0, gain=cfg["ro_gain"],
                                     length=cfg["ro_length"])
            self.f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
            if self.prePulse_ge:
                # define eg pi pulse
                self.add_gauss(ch=cfg["qubit_ch"], name="eg_gauss4w",
                               sigma=cfg["sigma"], length=cfg["sigma"]*4)
                self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb',
                                          phase=self.deg2reg(
                                              0, gen_ch=cfg["qubit_ch"]),
                                          gain=cfg["pi_gain"],
                                          waveform="eg_gauss4w")
                self.set_pulse_registers(**self.piPulse_eg_kw)
            self.sync_all(200)  # give processor some time to configure pulses

        def body(self):
            if self.prePulse_ge:
                self.pulse(ch=self.cfg["qubit_ch"])  # play probe pulse
                # align channels and wait 5ns
                self.sync_all(self.us2cycles(0.005))
            self.measure(pulse_ch=self.cfg["ro_ch"],
                         adcs=[0],
                         adc_trig_offset=self.cfg["adc_trig_offset"],
                         wait=True,
                         syncdelay=self.us2cycles(self.cfg["relax_delay"]))

    expt_cfg = {"reps": 2000,
                "rounds": 1,
                # "center":7185, # Mhz
                # "center": -194.2,  # Mhz
                "center": 51.4,  # Mhz


                "span": 0  # Mhz
                #   "center":5000, "span":10000
                , "expts": 1,
                }
    config = {**hw_cfg, **readout_cfg, **
              qubit_cfg, **expt_cfg}  # combine configs

    config['relax_delay'] = 5
    config['ro_gain'] = 6000

    fig, axes = plt.subplots(2, 1)
    # for ro_gain in np.linspace(3000,8000,1):
    # for ro_gain in [3000]:
    # voltage_list = np.linspace(-3,3, 601)
    # current_list = np.linspace(-4,4, 401)
    current_list = np.linspace(-2,3, 201)

    # current_list = expt_cfg["center_flux"] + expt_cfg["span_flux"] * \
    #     np.linspace(-2, 2, expt_cfg["expts_flux"])

    QD = np.zeros(config['expts'])
    N_VEC = np.arange(len(current_list))
    # N_VEC = np.arange(len(voltage_list))

    f_r = []
    import mclient
    yoko = mclient.instruments['yoko']
    PHX = []
    PHX_amp = []
    for N in N_VEC:
        plt.close()
        print('N:', N)
        # config['ro_gain'] = int(ro_gain)
        # yoko.set_voltage(current_list[N])
        yoko.do_ramp_current(current_list[N])
        # yoko.do_ramp_voltage(voltage_list[N])
        
        for qubit_pulse in [False]:
            fpts = expt_cfg["center"] + expt_cfg["span"] * \
                np.linspace(-0.5, 0.5, expt_cfg["expts"])

            amps = []
            phases = []
            avgi_list = []
            avgq_list = []
            for f in tqdm(fpts):
                config["frequency"] = f

                rspec = SingleToneSpectroscopyProgram(
                    soccfg, config, prePulse_ge=qubit_pulse)
                avgi, avgq = rspec.acquire(soc, load_pulses=True)
                amp = np.abs(avgi[0][0]+1j*avgq[0][0])
                amps.append(amp)
                avgi_list.append(avgi[0][0])
                avgq_list.append(avgq[0][0])

                phase = np.angle(avgi[0][0]+1j*avgq[0][0])
                phases.append(phase)

            phases = np.unwrap(phases)
            a, b = np.polyfit(fpts, phases, 1)

            # PHX.append(phases - (a*fpts+b))
            PHX.append(np.average(phases))
            PHX_amp.append(np.average(amps))

    # yoko.do_ramp_voltage(0)
    yoko.do_ramp_current(0)
    plt.figure(figsize=(13, 10))
    plt.subplot(211)
    plt.plot(current_list, PHX, '-o')
    # plt.plot(voltage_list, PHX, '-o')
    # plt.xlabel('time (hour)')
    plt.xlabel('current')
    # plt.xlabel('voltage')
    plt.ylabel("phase")
    plt.subplot(212)
    plt.plot(current_list, PHX_amp, '-o')
    # plt.plot(voltage_list, PHX_amp, '-o')
    # plt.xlabel('time (hour)')
    plt.xlabel('current')
    # plt.xlabel('voltage')
    plt.ylabel("amp")
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_cavity_ssb.png' %
                      (time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
#%% 2D cavity Spectroscopy
if 1: # cavity Spec.
    from single_qubit import cavity_spec       
    
    
    expt_cfg={"reps":5000,
              # "center":7185, # Mhz 
              "center":51, # Mhz 

              "span":6 #Mhz
            #   "center":5000, "span":10000
            , "expts":300
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    config['relax_delay'] = 3
    config['ro_length'] = 2000
    
    
    fig, axes = plt.subplots(2,1)
    # for ro_gain in np.linspace(3000,8000,1):
    # for ro_gain in [3000]:
    # voltage_list = np.linspace(-1,2.2, 41)
    voltage_list = np.linspace(0.7, -0.25, 570)
    QD=np.zeros(config['expts'])
    N_VEC = np.arange(len(voltage_list))
    f_r=[]
    import mclient
    yoko = mclient.instruments['yoko']
    for N in N_VEC:
        # plt.close()
        print('N:',N)
        time.sleep(1)
        # config['ro_gain'] = int(ro_gain)
        # yoko.set_voltage(voltage_list[N])
        yoko.do_ramp_voltage(voltage_list[N])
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
            
            phases = np.unwrap(phases)
            a,b = np.polyfit(fpts, phases,1)
            xs=fpts
            freqs=fpts
            # ys=phases - (a*fpts+b)
            ys=amps
            def S21(params, x, y):
                est = np.sqrt(params['kappa_prod'])/(-1j*(x-params['omega_c'])-(params['kappa_a'])/2.0 )
            
                est = est + params['roff'] + 1j*params['ioff']
                
                return np.abs(est) - y
            
            
            params = lmfit.Parameters()
            
            params.add('kappa_prod', value= (np.max(np.abs(amps))*0.2)**2.001, min = 0)#,vary = False)
            params.add('omega_c', value=fpts[np.argmax(np.abs(amps))]*1.000002,min = fpts[np.argmax(np.abs(amps))]*0.9998, max = fpts[np.argmax(np.abs(amps))] * 1.0002)#,vary = False)
            params.add('kappa_a', value=0.2, min = 0)#, max = 4e6)#,vary = False)
            params.add('roff',value = amps[0])#,vary = False)
            params.add('ioff',value = amps[0])#, vary = False)
                            
                            
            result = lmfit.minimize(S21, params, args=(xs, ys))
            lmfit.report_fit(result.params)
            print(('total Q: ',result.params['omega_c'].value/result.params['kappa_a'].value))
            f_r.append(result.params['omega_c'].value)
            
            
            
            plt.figure()
            fitdata = np.sqrt(result.params['kappa_prod'].value)/(-1j*(freqs-result.params['omega_c'].value)-(result.params['kappa_a'].value)/2.0 )
            fitdata = fitdata + result.params['roff'].value + 1j*result.params['ioff'].value
            plt.plot(xs, np.abs(fitdata), '--',label = 'freq = %s MHz\n kappa = %s MHz'%(result.params['omega_c'].value,result.params['kappa_a'].value))
            plt.plot(xs, ys,  "-o",markersize=4)
            plt.xlabel('frequency (MHz)')
            plt.title('resonator spec.')
            plt.show()
            plt.legend()
            
            
            # phases = np.unwrap(phases)
            # a,b = np.polyfit(fpts, phases,1)
            
            axes[1].plot(fpts, phases - (a*fpts+b),'o-', label=config['ro_gain'])
            axes[1].set_xlabel("freq (MHz)")
            axes[1].legend()
            max_freq=fpts[np.argmax(amps)]
            print(max_freq)
            
            QD=np.column_stack([QD,ys])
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
            # plt.close('all')
    # yoko.set_voltage(0)
    # fre_list=np.array(fre_list)
    QD=QD[:,1:N+2]  
    X1=voltage_list[:N+1]
    
    fr=np.array(f_r)
    fr_min=X1[np.argmin(fr)]
    fr_max=X1[np.argmax(fr)]
    A_66=1/(fr_max-fr_min)/2
    B_66=-fr_max*A_66
    phi=X1*A_66+B_66
    print("A66",round(A_66,4))
  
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
    
    DataALL=np.column_stack([X,Y,Z])
    fit_a=False
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_2d_sweep_cavity_ssb.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, DataALL)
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

    # yoko.do_ramp_current(0)


#%% SSR set threshold and rotating angle automatically

# for high thermal population, try to set threshold automatically with out finding qubit yet
if 1: #single_shot_read
    from single_qubit import SSR
    
    sweep_list = np.linspace(10000, 15000,1)   
    # sweep_list = np.linspace(48.8, 52.4,1) 
    # sweep_list2 = np.linspace(48, 49.5,1) 
    sweep_list2 = np.linspace(50.9, 51.5,1)   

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
            "reps":10000, "expts":1, "start": 0, "step": qubit_cfg["pi_gain"],
                   }
            
            readout_cfg['ro_gain'] = 4000
            # readout_cfg['ro_gain'] = 3000

            # readout_cfg['ro_gain'] = int(sweep_item)
            readout_cfg['ro_length'] = 2000
            # readout_cfg['ro_length'] = 1000

            # readout_cfg['ro_adc_length'] = readout_cfg['ro_length']*(20/30)
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = sweep_item2
            # readout_cfg['f_res'] = 47.4
            # readout_cfg['f_res'] = -166.4
            # readout_cfg['f_res'] = 51.01
            readout_cfg['f_res'] = 50.9

            # readout_cfg['f_res'] = 50.7


        
            
            # config['pi_gain'] =0
            config={**hw_cfg,**readout_cfg,**qubit_cfg, **expt_cfg} #combine configs
            # config['f_ge'] = config['f_ef']
            config['relax_delay'] = 1000
            # config['sigma_cav'] = 300
            # config['pi_gain_cav'] = 30000
            # config['f_01'] = 3036.72
            # config["ro_phase"] = soccfg.deg2reg(-45*180/np.pi, gen_ch=0)
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=False)
            di0, dq0= ssp.acquire(soc, load_pulses=True,progress=True)

            

            if len(sweep_list2)>2 or len(sweep_list)>2:
                title = f'sweep 1 = {sweep_item}, sweep 2 = {sweep_item2}'
            else:
                title = None   
            
            # threshold, angle, g_rotate, mean1, mean2 = hist_g_TLS(data=[di0[0], dq0[0]],  plot=True, ran=np.max(abs(di0)),
            #                                     title = title, set_thres = set_thres)
                                                # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
            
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
            # F_list.append(fid)
            gamp_list.append(np.abs(g_rotate))

            if set_thres:
                readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
                readout_cfg["threshold"]=threshold
                qubit_cfg["reset_threshold"]=int(readout_cfg["threshold"]*readout_cfg["ro_length"])

                # config["threshold"]=threshold
            # if len(sweep_list) * len(sweep_list2) > 2:
            #     plt.close()


#%% Optimize active reset fidelity- Tanvir

from single_qubit import SSR
from single_qubit import active_reset_sweep as ar

sweep_list = np.linspace(5090, 10000,1)   # ro gain sweep
sweep_list2 = np.linspace(50.95, 51.5,1)   #ro_center sweep

SNR_list = []    
Signal_list = []
Noise_list = []
F_list = []

gamp_list = []

X_data = [] # Stores ro_gain (sweep_item)
Y_data = [] # Stores f_res (sweep_item2)
Z_data = [] # Stores reset_rate

set_thres = True

for sweep_item in sweep_list: 
    for sweep_item2 in sweep_list2: 
        expt_cfg={
        "reps":10000, "expts":1, "start": 0, "step": qubit_cfg["pi_gain"],
               }
        
        readout_cfg['ro_gain'] = int(sweep_item)

        readout_cfg['ro_length'] = 2000

        readout_cfg['f_res'] = sweep_item2

        config={**hw_cfg,**readout_cfg,**qubit_cfg, **expt_cfg} #combine configs

        config['relax_delay'] = 500
        if set_thres:
            config["ro_phase"] = 0
        print(config)
        ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=False)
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
        # F_list.append(fid)
        gamp_list.append(np.abs(g_rotate))

        if set_thres:
            readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
            readout_cfg["threshold"]=threshold
            qubit_cfg["reset_threshold"]=int(readout_cfg["threshold"]*readout_cfg["ro_length"])
        
        
        expt_cfg = {
            "start": int(qubit_cfg['pi_gain']),
            "step": 0, 
            "expts": 5000,  # Number of shots
            "reps": 1, 
            "ar_delay": 3,  # Active Reset delay
            "relax_delay": 10,
            "readouts_per_experiment": 2 # 1 probe + 1 verify
        }
        
        full_config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}    
        reset_rate = ar.run_active_reset_check(soc, soccfg, full_config, plot=True)
        print(f"Final Active Reset Rate: {reset_rate * 100:.3f}%")
        
                # Store the data
        X_data.append(sweep_item)
        Y_data.append(sweep_item2)
        Z_data.append(reset_rate)
        
        
        

#plotting
import numpy as np
import matplotlib.pyplot as plt
import os # Need to import os for path manipulation
import time # Need to import time for date/time stamping

# Define necessary variables for saving (assuming a default path for this standalone block)
# In a full script, this path should be passed from the main execution
save_path = None 
current_time = time.localtime()
date_str = time.strftime('%Y%m%d', current_time)
time_str = time.strftime('%H%M%S', current_time)

# Default path logic (re-implemented here for saving)
if save_path is None:
    # Use the Windows-style path from your previous code
    default_base_path = r'C:\_Data' 
    save_path = os.path.join(default_base_path, f'images/{date_str}')

# Create the directory if it doesn't exist
if not os.path.isdir(save_path):
    os.makedirs(save_path)


# Assuming X_data, Y_data, Z_data are populated after the experiment loop
X = np.array(X_data)
Y = np.array(Y_data)
Z = np.array(Z_data)

N1 = len(sweep_list)
N2 = len(sweep_list2)

if len(X) == N1 * N2:
    # Reshape the 1D arrays into 2D matrices
    X_mesh = X.reshape(N1, N2)
    Y_mesh = Y.reshape(N1, N2)
    Z_mesh = Z.reshape(N1, N2) * 100 # Multiply by 100 to display reset rate as percentage

    # --- Create the Heatmap Plot ---
    plt.figure(figsize=(10, 8))

    # Simpler imshow approach (colors are centered on the data points)
    # Use Z_mesh.T for correct axis alignment (RO Gain on X, F_res on Y)
    img = plt.imshow(Z_mesh.T, 
               aspect='auto', 
               origin='lower',
               extent=[sweep_list.min(), sweep_list.max(), sweep_list2.min(), sweep_list2.max()],
               cmap='magma') 

    cbar = plt.colorbar(img, label='Active Reset Rate (%)')
    
    # This disables scientific notation on the colorbar ticks.
    cbar.formatter.powerlimits = (0, 0) 
    cbar.update_ticks()

    plt.xlabel(f'Readout Gain (ro_gain) - {N1} points')
    plt.ylabel(f'Readout Center Frequency (f_res) - {N2} points')
    plt.title('Active Reset Rate (%) vs. Readout Parameters')
    
    # Save the figure with the time stamp
    filename = f'{time_str}_active_reset_heatmap.png'
    plt.savefig(os.path.join(save_path, filename), bbox_inches='tight', dpi=300)
    print(f"Heatmap saved to: {os.path.join(save_path, filename)}")
    
    plt.show() # Display the figure after saving
else:
    print("Error: Data size does not match sweep list sizes. Falling back to scatter plot.")
    plt.figure()
    plt.scatter(X, Y, c=Z*100, cmap='viridis') # Plot percentage
    plt.colorbar(label='Active Reset Rate (%)')
    plt.xlabel('RO Gain (sweep_item)')
    plt.ylabel('RO Center Freq (sweep_item2)')
    plt.title('Reset Rate vs RO Parameters (Scatter)')
    
    # Save the scatter plot if needed
    scatter_filename = f'{time_str}_active_reset_scatter.png'
    plt.savefig(os.path.join(save_path, scatter_filename), bbox_inches='tight', dpi=300)
    print(f"Scatter plot saved to: {os.path.join(save_path, scatter_filename)}")
    
    plt.show()


#%%  Checking the active reset rate quick

import numpy as np
# Import the file you just created
from single_qubit import active_reset_sweep as ar

# Define your configurations (assuming these exist in your environment)
# hw_cfg = { ... }
# readout_cfg = { ... }
# qubit_cfg = { ... }

# Define the specific experiment settings
expt_cfg = {
    "start": int(qubit_cfg['pi_gain']),
    "step": 0, 
    "expts": 10000,  # Number of shots
    "reps": 1, 
    "ar_delay": 3,  # Active Reset delay
    "relax_delay": 10,
    "readouts_per_experiment": 2 # 1 probe + 1 verify
}


# readout_cfg['ro_gain'] = int(5090)

# readout_cfg['ro_length'] = 2000

# readout_cfg['f_res'] = 50.95

# Combine configurations
full_config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}

# ---------------------------------------------------------
# CALL THE FUNCTION
# ---------------------------------------------------------
# This will run the experiment, plot results, and return the number
reset_rate = ar.run_active_reset_check(soc, soccfg, full_config, plot=True)

print(f"Final Active Reset Rate: {reset_rate * 100:.3f}%")




#%% QND check
from single_qubit import QND_check
expt_cfg={"reps":20000, "rounds":1,
              }
config = {**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg}
# config['pi_gain'] = 30000
config['relax_delay'] = 800
config['f_pump'] = -164.8
config['pump_length'] = 4000
config['idle_time'] = 4# us
config['pump_gain'] = 26500
config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
config["ar_delay"] = 3

active_reset = False
pumping = True

print(config)
QND=QND_check.QNDProgram(soccfg, config, active_reset = active_reset, pumping = pumping)
avgi, avgq = QND.acquire(soc, load_pulses=True,progress=True,threshold=[config['threshold']],angle=[0])

print('Reset to |e>')
print('First readout',avgi[0][0])
print('Second readout',avgi[0][1])
print()
print('Reset to |g>')
print('Third readout',avgi[0][2])
print('Fourth readout',avgi[0][3])



#%% Qubit spectro
if 1: #Qubit spectro
    from single_qubit import Qubit_spec
    
    span =80
    center= 3350# 5240
    # center = 525
    npts = 200
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps":5000, "rounds":5,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             # "center":55.3,
                }

    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    cfg['qubit_gain'] = int(qubit_cfg['pi_gain']/5)
    # cfg['qubit_gain'] = int(15000)#int(qubit_cfg['pi_gain']/5)
    # cfg['qubit_gain'] = 9000
    # cfg['sigma_selective'] = cfg['sigma']*5
    cfg['sigma_selective'] = cfg['sigma']*5
    cfg['relax_delay'] = 3
    # cfg['ro_gain'] = 2000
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
    phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
    
    axes[0].plot(expt_pts, amp,'o-', label='amp')
    axes[1].plot(expt_pts, phase,'o-', label='phase')
    # plt.axvline(qubit_cfg["f_ge"]);
    
    fmax = expt_pts[np.argmax(np.abs(avgi[0][0]+1j*avgq[0][0]))]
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
    
    
save_parameters(cfg, "_Qubit_Spectro")    


#%% Qubit spectro with active reset
if 1: #Qubit spectro
    from single_qubit import Qubit_spec_with_active_reset
    
    span = 100
    # center = 528.4
    center = 662
    npts = 200       
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps":2000,"rounds":4,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }

    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//50)
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain'])
    cfg['qubit_gain'] =  int(qubit_cfg['pi_gain']/10)
    # cfg['sigma_selective'] = cfg['sigma']*5
    cfg['sigma_selective'] = cfg['sigma']*10
    cfg['relax_delay'] = 5 #us
    # cfg['ro_gain'] = 2000
    print(cfg)
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),

    qspec_ge=Qubit_spec_with_active_reset.PulseProbeSpectroscopyProgram(soccfg, cfg)
    expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
    
    # print(config)
    fig, axes = plt.subplots(2,1,)#figsize=(13,13))
    plt.suptitle('qubit spectroscopy with reset')
    #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
    #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
    
    amp = np.abs(avgi[0][1]+1j*avgq[0][1])
    
    amp = avgi[0][1]
    phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][1]+1j*avgq[0][1]), deg=True)
    
    axes[0].plot(expt_pts, amp,'o-', label='amp')
    axes[1].plot(expt_pts, phase,'o-', label='phase')
    # plt.axvline(qubit_cfg["f_ge"]);
    
    # fmax = expt_pts[np.argmax(np.abs(avgi[0][1]+1j*avgq[0][1]))]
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
    
    
save_parameters(cfg, "_Qubit_Spectro_with_active_reset")  


#%% FWM spectro
if 1: #Qubit spectro
    from single_qubit import FWM_Spec
    
    span = 200
    center= 3100
    # center = 160
    npts = 1000
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps":2000,"rounds":10,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//50)
    cfg['FWM_gain'] = int(qubit_cfg['FWM_gain']*2)
    # cfg['qubit_gain'] = 9000
    # cfg['sigma_selective'] = cfg['sigma']*5
    cfg['FWM_sigma'] = cfg['FWM_sigma']
    cfg['relax_delay'] = 10 #us
    # cfg['ro_gain'] = 2000
    print(cfg)
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),

    qspec_ge=FWM_Spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
    expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
    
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
    
    fmax = expt_pts[np.argmax(np.abs(avgi[0][0]+1j*avgq[0][0]))]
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
    
    
save_parameters(cfg, "_Qubit_Spectro")    

#%% RO photon estimation_Qubitspec
from single_qubit import Qubit_spec_with_ro_drive
# from single_qubit import SSR
def func(x, *p):
    x0, sigma, bg, amp = p
    return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))


qubit_freqs = []
cav_sweep_list = np.linspace(0,3000,7)
readout_cfg['ro_gain'] = 25000
# ro_sweep_list = np.linspace(47.246,48.081,10)
# slopes = []
# for ro_sweep in ro_sweep_list:
    # readout_cfg['f_res'] = ro_sweep
    # qubit_freqs = []
for cav_sweep in cav_sweep_list:
       
    span = 40
    # center =6258.544
    center = 407
    npts = 400
       
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,"rounds":5,
              "cavity_length": soccfg.us2cycles(6, gen_ch=hw_cfg["ro_ch"]),
              "sweep_ro":int(cav_sweep)
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//50)
    # cfg['qubit_gain'] = 9000
    cfg['sigma_selective'] = cfg['sigma']*50
    cfg['relax_delay'] = 20 #us
    # cfg['ro_gain'] = 2000
    print(cfg)
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    
    qspec_ge_photon=Qubit_spec_with_ro_drive.ROphoton(soccfg, cfg)
    expt_pts, avgi, avgq = qspec_ge_photon.acquire(soc,load_pulses=True,progress=True)
    
    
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

plt.ylabel('nbar')
chi = 0.81765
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
        expt_pts, avgi, avgq = qspec_ge_photon.acquire(soc,load_pulses=True,progress=True)

        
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
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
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

#%% WINDFREAK vs 2d Qubit spectro
if 1:#2d SSB
    from datetime import datetime
    from single_qubit import cavity_spec            
    
    
    from single_qubit import Qubit_spec
   
    start_time = datetime.now()

    npts = 1
    
    QD=np.zeros(npts)
    QE=np.zeros(npts)
    fre_list=[]
    N_VEC=np.arange(10)
        
    fig, axes = plt.subplots(2,1)

    # current_list = np.linspace(-0.5,-0.4,11)
    cav_spec = False
    # # voltage_list = [-30000]
    # # QD=np.zeros(config['expts'])
    # N_VEC = np.arange(len(current_list))


    import mclient
    # yoko = mclient.instruments['yoko']
    WindFreak=mclient.instruments["WindFreak"]
    # WindFreak.set_rf_on(1)

    freqs=np.linspace(0.1e9,0.175e9,101)
    N_VEC = np.arange(len(freqs))

    # WindFreak = instruments.create('WindFreak', 'WFT1153', channel_index = 1, serial='1243', COM_adrs='COM8')


        

    for N in N_VEC:
        
        expt_cfg={"reps":3000,
                  "center":50, # Mhz 
                  
                  "span":6#Mhz
                #   "center":5000, "span":10000
                , "expts":100
                 }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        
        config['relax_delay'] = 5
   


        fig, axes = plt.subplots(2,1)
        # for ro_gain in np.linspace(3000,8000,1):
        # for ro_gain in [3000]:
        # voltage_list = np.linspace(-30000, 0, 11)
        # voltage_list = [-30000]
        # QD=np.zeros(config['expts'])
   
        print('N:',N)
        # yoko.set_voltage(voltage_list[N])
        WindFreak.set_frequency(freqs[N])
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
                readout_cfg['f_res'] = fpts[np.argmax(amps)]
                

        

        center = 0
        
        span = 1

        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 5000,
                  # "probe_length":soccfg.us2cycles(2, gen_ch=2), 
                  "rounds": 1
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg, **expt_cfg} #combine configs
        
        # cfg['f_res'] =fpts[np.argmin(amps)]
        cfg['sigma_selective'] = cfg['sigma']
        # cfg['qubit_gain'] = int(cfg["pi_gain"])
        cfg['qubit_gain'] = 1

        cfg['relax_delay'] = 3

        # cfg['relax_delay'] = 100
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    
        qspec_gey2d=Qubit_spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_gey2d.acquire(soc,load_pulses=True,progress=True)
        

        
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
        # print(fmax)
        
        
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
        # fre_list.append(fmax)
        
        
        # xs = expt_pts
        # for iy, ys in enumerate([amp, phase]):
        #     params = lmfit.Parameters()
        
        
        #     if np.max(ys) + np.min(ys) < 2 * np.average(ys):
        # #    if 0:
        #         params.add('Amp', value= -(np.max(ys)-np.min(ys)))
        #         params.add('freq', value=xs[np.argmin(ys)])
        #     else:
                
        #         params.add('Amp', value= (np.max(ys)-np.min(ys)))
        #         params.add('freq', value=xs[np.argmax(ys)])
        
        #     params.add('kappa', value=0.5, min = 0)#, max = 4e6)#,vary = False)
        #     params.add('off', value = np.average(ys))
        
                    
        # #    datas = realdata[0,:]+ 1j*imagdata[0,:]    
        #     result = lmfit.minimize(Gaussfit, params, args=(xs,ys))
        #     # lmfit.report_fit(result.params)
        #     if result.params['freq'].stderr is not None:
        #         print(('fit freq: %s +/- %s  '%(result.params['freq'].value,result.params['freq'].stderr)))        
        #         fig.axes[iy].plot(xs, -Gaussfit(result.params, xs, 0), label='fit freq: %.3f +/- %.3f MHz '%(result.params['freq'].value,result.params['freq'].stderr))
        #         fig.axes[iy].legend()
        #     else:               
        #          print(('fit freq: %s  '%(result.params['freq'].value)))               
        #          fig.axes[iy].plot(xs, -Gaussfit(result.params, xs, 0), label='fit freq: %.3f MHz '%(result.params['freq'].value))
        #          fig.axes[iy].legend()   
                        
        # #    
        # #    fig.axes[0].plot(-xs/1e6, ys)
        #     fig.axes[iy].set_xlabel('frequency (MHz)')
        #     # fig.axes[0].set_ylabel('Intensity (AU)')
        #     # fig.canvas.draw()               
                
        # date = time.localtime()
        # fn = os.path.join(r'C:\_Data', 'images/%s_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        # fdir = os.path.split(fn)[0]
        # if not os.path.isdir(fdir):
        #     os.makedirs(fdir)
        # kwargs = dict()
        # plt.savefig(fn, **kwargs)
        
        # fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_ssb.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        # fdir = os.path.split(fn1)[0]
        # if not os.path.isdir(fdir):
        #     os.makedirs(fdir)
        # kwargs = dict()
        # np.savetxt(fn1, QA)
        
        plt.close('all')
        
        time.sleep(0.01)
    end_time = datetime.now()
    end_time1 = datetime.now()
    total_time = ((end_time1 - start_time).seconds + (end_time1 - start_time).microseconds*1e-6)/3600
    print('Duration: {}'.format(end_time1 - start_time))   
    fre_list=np.array(fre_list)
    Z=QD[:,1:]  
    Z2=QE[:,1:]  
    X1=freqs
    

    
    # X1 = np.linspace(-1,1,201)
    
    plt.figure(figsize=(9,8))
    plt.subplot(211)
    plt.plot(X1,Z[0],'o',markersize=4)
    # plt.xlabel('Freqeuncy')
    plt.ylabel('phase')

    plt.subplot(212)
    plt.plot(X1,Z2[0],'o',markersize=4)
    plt.xlabel('Freqeuncy')
    # plt.xlabel('time (hour)')
    # plt.xlabel('current')    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb_FIT.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
             
    plt.figure()
    plt.plot(X1,Z2[0],'o',markersize=4)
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
    Y=Y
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
save_parameters(cfg, "_Yoko_vs_2D_Qubit_Spectro")    

    
#%% Yoko vs 2d Qubit spectro
if 1:#2d SSB
    from datetime import datetime
    from single_qubit import cavity_spec            
    
    
    from single_qubit import Qubit_spec
   
    start_time = datetime.now()

    npts = 300
    
    QD=np.zeros(npts)
    QE=np.zeros(npts)
    fre_list=[]
    N_VEC=np.arange(10)
        
    fig, axes = plt.subplots(2,1)

    # current_list = np.linspace(-2.0828,-2.077,1)
    current_list = np.linspace(0.8,.95,21)
    # voltage_list = np.linspace(5.45,3.45,21)

    cav_spec = False
    # voltage_list = [-30000]
    # QD=np.zeros(config['expts'])
    N_VEC = np.arange(len(current_list))
    # N_VEC = np.arange(len(voltage_list))

    # import mclient
    # yoko = mclient.instruments['yoko']

    for N in N_VEC:
        
        expt_cfg={"reps":3000,
                  "center":51., # Mhz 
                  
                  "span":10#Mhzy
                #   "center":5000, "span":10000
                , "expts":100
                 }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        
        config['relax_delay'] = 3
   


        fig, axes = plt.subplots(2,1)
        # for ro_gain in np.linspace(3000,8000,1):
        # for ro_gain in [3000]:
        # voltage_list = np.linspace(-30000, 0, 11)
        # voltage_list = [-30000]
        # QD=np.zeros(config['expts'])

        print('N:',N)
        # yoko.do_ramp_voltage(voltage_list[N])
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
                

        

        
        center =3500
        
        span = 300

        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,
                  # "probe_length":soccfg.us2cycles(2, gen_ch=2), 
                  "rounds": 4
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg, **expt_cfg} #combine configs
        
        # cfg['f_res'] =fpts[np.argmin(amps)]
        cfg['sigma_selective'] = cfg['sigma']
        # cfg['sigma_selective'] = cfg['sigma_ef']
        cfg['qubit_gain'] = int(cfg["pi_gain"]/5)
        # cfg['qubit_gain'] = int(cfg["pi_ef"])

        cfg['relax_delay'] = 5

        # cfg['relax_delay'] = 100
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    
        qspec_gey2d=Qubit_spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_gey2d.acquire(soc,load_pulses=True,progress=True)
        

        
        amp=np.abs(avgi[0][0]+1j*avgq[0][0])
        phases = np.angle(avgi[0][0]+1j*avgq[0][0])
        QA= np.column_stack([expt_pts,amp,phases])
        
        QD=np.column_stack([QD,phases])
        QE=np.column_stack([QE,amp])

        fig, axes = plt.subplots(2,1)
        plt.suptitle(f'qubit spectroscopy, {current_list[N]}')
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
    # X1=voltage_list[0:len(fre_list)]
    

    
    # X1 = np.linspace(-1,1,201)
    
    plt.figure()
    plt.plot(X1,fre_list,'o',markersize=4)
    plt.ylabel('Freqeuncy')
    # plt.xlabel('time (hour)')
    plt.xlabel('current')    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb_FIT.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
             


    X=X1
    Y=expt_pts
    # Y=Y+2875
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
    
    yoko.do_ramp_current(0)
save_parameters(cfg, "_Yoko_vs_2D_Qubit_Spectro")    


#%% Yoko vs 2d Qubit spectro active reset
if 1:#2d SSB
    from datetime import datetime
    from single_qubit import cavity_spec            
    
    
    from single_qubit import Qubit_spec_with_active_reset
   
    start_time = datetime.now()

    npts = 200
    
    QD=np.zeros(npts)
    QE=np.zeros(npts)
    fre_list=[]
    N_VEC=np.arange(10)
        
    fig, axes = plt.subplots(2,1)

    # voltage_list = np.linspace(5.45,4.45,21)
    current_list = np.linspace(0.7,1,41)

    cav_spec = False
    # voltage_list = [-30000]
    # QD=np.zeros(config['expts'])
    N_VEC = np.arange(len(current_list))
    # N_VEC = np.arange(len(voltage_list)) 


    import mclient
    yoko = mclient.instruments['yoko']

    for N in N_VEC:
        
        expt_cfg={"reps":3000,
                  "center":50.95, # Mhz 
                  
                  "span":6#Mhz
                #   "center":5000, "span":10000
                , "expts":100
                 }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        
        config['relax_delay'] = 5
   


        fig, axes = plt.subplots(2,1)
        # for ro_gain in np.linspace(3000,8000,1):
        # for ro_gain in [3000]:
        # voltage_list = np.linspace(-30000, 0, 11)
        # voltage_list = [-30000]
        # QD=np.zeros(config['expts'])

        print('N:',N)
        # yoko.set_voltage(voltage_list[N])
        yoko.do_ramp_current(current_list[N])
        # yoko.do_ramp_voltage(voltage_list[N])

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
                readout_cfg['f_res'] = fpts[np.argmax(amps)]
                

        
        
        center =680
        
        span = 100

        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,
                  # "probe_length":soccfg.us2cycles(2, gen_ch=2), 
                  "rounds": 5
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//50)
        cfg['qubit_gain'] = int(qubit_cfg['pi_gain']/20)
        # cfg['qubit_gain'] = 9000
        # cfg['sigma_selective'] = cfg['sigma']*5
        cfg['sigma_selective'] = cfg['sigma']*20
        cfg['relax_delay'] = 5 #us
        # cfg['ro_gain'] = 2000
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    
        qspec_ge=Qubit_spec_with_active_reset.PulseProbeSpectroscopyProgram(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
        
        # print(config)
        fig, axes = plt.subplots(2,1,)#figsize=(13,13))
        plt.suptitle('qubit spectroscopy')
        #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
        #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
        
        amp = np.abs(avgi[0][1]+1j*avgq[0][1])
        phases = np.angle(np.exp(1j*np.pi/2)*(avgi[0][1]+1j*avgq[0][1]), deg=True)
        
        axes[0].plot(expt_pts, amp,'o-', label='amp')
        axes[1].plot(expt_pts, phases,'o-', label='phase')
        QA= np.column_stack([expt_pts,amp,phases])

        
        QD=np.column_stack([QD,phases])
        QE=np.column_stack([QE,amp])
        
        # plt.axvline(qubit_cfg["f_ge"]);
        
        fmax = expt_pts[np.argmax(np.abs(avgi[0][1]+1j*avgq[0][1]))]
        # plt.axvline(fmax);
        # print(fmax)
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
        for iy, ys in enumerate([amp, phases]):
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
save_parameters(cfg, "_Yoko_vs_2D_Qubit_Spectro")  





#%% ef Spec
 
if 1: # ef ssb
    from single_qubit import ef_spec

    span = 50
    # center = 9556#4130.9-200
    center = 1050#4130.9-200
    npts = 50
    
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,"rounds":4,
              # "probe_length":soccfg.us2cycles(1, gen_ch=0), 
              "qubit_gain":int(qubit_cfg['pi_ef']/10)
               # "qubit_gain":30000
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['relax_delay'] = 5
    config['sigma_selective'] = qubit_cfg['sigma_ef']*4
    # config['probe_length'] = soccfg.us2cycles(1.0, gen_ch=0)
    # config['ro_gain'] = 3000
    print(config)
    qspec_ef=ef_spec.PulseProbeSpectroscopyProgram(soccfg, config, prePulse_e=True)
    
    # pulse_obj = PulseSequences.PulseSequences(qspec_ef)
    # pulse_obj.plotPulsesGain("EF Spectroscopy pulse sequences")
    
    expt_pts, avgi, avgq = qspec_ef.acquire(soc,load_pulses=True,progress=True)
    

    # print(config)
    fig, axes = plt.subplots(2,1)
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
    qubit_cfg['f_ef'] = pres[0]
    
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
 
#%% Yoko vs 2d ef Qubit spectro
if 1:#2d SSB
    from datetime import datetime
    from single_qubit import cavity_spec            
    
    
    from single_qubit import Qubit_spec
    from single_qubit import ef_spec

   
    start_time = datetime.now()

    npts1 = 1000
    npts2 = 1000
    
    QD1=np.zeros(npts1)
    QE1=np.zeros(npts1)
    QD=np.zeros(npts2)
    QE=np.zeros(npts2)
    # QD1=np.zeros(npts2)
    # QE1=np.zeros(npts2)
    
    fre_list=[]
    fre_list1 = []
    N_VEC=np.arange(10)
        
    fig, axes = plt.subplots(2,1)

    current_list = np.linspace(.6,1.1,40)
    # voltage_list = np.linspace(5.45,3.45,21)

    cav_spec = False
    # voltage_list = [-30000]
    # QD=np.zeros(config['expts'])
    N_VEC = np.arange(len(current_list))
    # N_VEC = np.arange(len(voltage_list))

    # import mclient
    # yoko = mclient.instruments['yoko']

    for N in N_VEC:
        
        expt_cfg={"reps":3000,
                  "center":50, # Mhz 
                  
                  "span":6#Mhzy
                #   "center":5000, "span":10000
                , "expts":100
                 }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        
        config['relax_delay'] = 3
   


        fig, axes = plt.subplots(2,1)
        # for ro_gain in np.linspace(3000,8000,1):
        # for ro_gain in [3000]:
        # voltage_list = np.linspace(-30000, 0, 11)
        # voltage_list = [-30000]
        # QD=np.zeros(config['expts'])

        print('N:',N)
        # yoko.do_ramp_voltage(voltage_list[N])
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
                

        center =680
        
        span = 100
        
        npts = npts1

        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,
                  # "probe_length":soccfg.us2cycles(2, gen_ch=2), 
                  "rounds": 4
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg, **expt_cfg} #combine configs
        
        # cfg['f_res'] =fpts[np.argmin(amps)]
        cfg['sigma_selective'] = cfg['sigma']*20
        # cfg['sigma_selective'] = cfg['sigma_ef']
        cfg['qubit_gain'] = int(cfg["pi_gain"]/20)
        # cfg['qubit_gain'] = int(cfg["pi_ef"])

        cfg['relax_delay'] = 3

        # cfg['relax_delay'] = 100
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    
        qspec_gey2d=Qubit_spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_gey2d.acquire(soc,load_pulses=True,progress=True)
        
        expt_pts1 = expt_pts
        
        amp=np.abs(avgi[0][0]+1j*avgq[0][0])
        phases = np.angle(avgi[0][0]+1j*avgq[0][0])
        QA1= np.column_stack([expt_pts,amp,phases])
        
        QD1=np.column_stack([QD1,phases])
        QE1=np.column_stack([QE1,amp])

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
        fre_list1.append(fmax)
        
        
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



        qubit_cfg['f_ge'] = result.params['freq'].value
        
        center = 3000
        
        span = 3000
        
        npts = npts2

        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,"rounds":2,
                  # "probe_length":soccfg.us2cycles(1, gen_ch=0), 
                  "qubit_gain":int(qubit_cfg['pi_ef'])
                   # "qubit_gain":30000
                 }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        config['relax_delay'] = 5
        config['sigma_selective'] = qubit_cfg['sigma_ef']
        # config['probe_length'] = soccfg.us2cycles(1.0, gen_ch=0)
        # config['ro_gain'] = 3000
        print(config)
        qspec_ef=ef_spec.PulseProbeSpectroscopyProgram(soccfg, config, prePulse_e=True)
        
        # pulse_obj = PulseSequences.PulseSequences(qspec_ef)
        # pulse_obj.plotPulsesGain("EF Spectroscopy pulse sequences")
        
        expt_pts, avgi, avgq = qspec_ef.acquire(soc,load_pulses=True,progress=True)
        expt_pts2 = expt_pts

        
        
        # print(config)
        fig, axes = plt.subplots(2,1)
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
        QA= np.column_stack([expt_pts,amp,phase])
        
        QD=np.column_stack([QD,phase])
        QE=np.column_stack([QE,amp])
        # plt.axvline(qubit_cfg["f_ge"]);
        
        
        fmax = expt_pts[np.argmax( np.abs(avgi[0][0]+1j*avgq[0][0]))]
        # plt.axvline(fmax);
        print(fmax)
        fre_list.append(fmax)

        
        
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
        qubit_cfg['f_ef'] = pres[0]
        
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
        
        time.sleep(5)
    end_time = datetime.now()
    end_time1 = datetime.now()
    total_time = ((end_time1 - start_time).seconds + (end_time1 - start_time).microseconds*1e-6)/3600
    print('Duration: {}'.format(end_time1 - start_time))   
    fre_list=np.array(fre_list)
    Z=QD[:,1:N+2]  
    Z2=QE[:,1:N+2]  
    X1=current_list[0:len(fre_list)]
    # X1=voltage_list[0:len(fre_list)]
    

    
    # X1 = np.linspace(-1,1,201)
    
    plt.figure()
    plt.plot(X1,fre_list,'o',markersize=4)
    plt.ylabel('Freqeuncy')
    # plt.xlabel('time (hour)')
    plt.xlabel('current')    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb_FIT_ef.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
             


    X=X1
    Y=expt_pts2
    # Y=Y+2875
    X,Y = np.meshgrid(X,Y)
  

    
    avrag1=np.mean(Z,axis=0)
    avrag2=np.mean(Z2,axis=0)

    Xw,Yw = np.meshgrid(avrag1,expt_pts2)
    Z=Z-Xw
    Xw,Yw = np.meshgrid(avrag2,expt_pts2)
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
    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb_ef.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)    
    
    DataALL=np.column_stack([X,Y,Z,Z2])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s2Dssb_ef.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, DataALL)
    
    
    fre_list1=np.array(fre_list1)
    Z=QD1[:,1:N+2]  
    Z2=QE1[:,1:N+2]  
    X1=current_list[0:len(fre_list1)]
    # X1=voltage_list[0:len(fre_list)]
    


    # X1 = np.linspace(-1,1,201)
    
    plt.figure()
    plt.plot(X1,fre_list1,'o',markersize=4)
    plt.ylabel('Freqeuncy')
    # plt.xlabel('time (hour)')
    plt.xlabel('current')    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb_FIT_ef.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
             


    X=X1
    Y=expt_pts1
    # Y=Y+2875
    X,Y = np.meshgrid(X,Y)
  

    
    avrag1=np.mean(Z,axis=0)
    avrag2=np.mean(Z2,axis=0)

    Xw,Yw = np.meshgrid(avrag1,expt_pts1)
    Z=Z-Xw
    Xw,Yw = np.meshgrid(avrag2,expt_pts1)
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
    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb_ge.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)    
    
    DataALL=np.column_stack([X,Y,Z,Z2])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s2Dssb_ge.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, DataALL)
    
# yoko.do_ramp_current(0)
save_parameters(cfg, "_Yoko_vs_2D_Qubit_Spectro_ef")    
 
    
    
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
    expt_pts, avgi, avgq = qspec_ef2d.acquire(soc,load_pulses=True,progress=True)
    

    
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
    
            self.declare_gen(ch=cfg["ro_ch"], nqz=1) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=1) #Qubit
            for ch in [0]: #configure the readout lengths and downconversion frequencies
                self.declare_readout(ch=ch, length=cfg["ro_length"],
                                     freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
            
            f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
            f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
    
            # add qubit and readout pulses to respective channels
    
            if False:
               self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=0, gain=cfg["qubit_gain"], 
                                        length=cfg["pulse_length"])
            else:
                self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["pulse_length"], length=cfg["pulse_length"]*4)
                self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["qubit_gain"], 
                                        waveform="qubit")
    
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
    end = soccfg.us2cycles(0.2, gen_ch=hw_cfg['qubit_ch'])
    ntps = 51
    
    
    expt_cfg={
           "qubit_gain":qubit_cfg['pi_gain'],
            "start":start, "step":max([1,(end-start)//ntps]),
            "expts":ntps, "reps": 2000, "rounds":1
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]

    # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
    config['qubit_gain'] = config['pi_gain']
    
    config['relax_delay'] = 600
    
    # config['f_ge'] =4510
    print(config)
        
    results_amp=[]
    results_angle=[]
    for length in tqdm(expt_pts):
        config["pulse_length"]=length
    
        rabi=LengthRabiProgram(soccfg, config)
        avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
        angle = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
        amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
    
        results_amp.append(amp)
        results_angle.append(angle)
        
    results = results_amp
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

if 1:# power rabi
    from single_qubit import Power_Rabi
    start=500
    end=5000
    npts=100
    
    expt_cfg={
            "start":start, "step":(end-start)//npts, "expts":npts, "reps": 1, 
            "rounds":1500
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['qubit_ch'] = config['qubit2_ch']
    # config['sigma'] = soccfg.us2cycles(2, gen_ch=config['qubit_ch'])
    # config['ro_gain'] = config['ro_gain']
    config['relax_delay'] = 800
    # config['f_res'] = 8030.6
    # config['f_ge'] =4810
    print(config)
    rabi=Power_Rabi.AmplitudeRabiProgram(soccfg, config)
    x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True)
    
    phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
    amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    fig, axes = plt.subplots(2,1,figsize=(7,7))
    axes[0].plot(x_pts, amp,'o-')
    axes[1].plot(x_pts, phase,'o-')
    
    xs=x_pts
    ys= avgi[0][0]
    # ys = phase
    # ys = proj
    # ys = avgi[0][0]
    # ys = amp
    plt.figure()
        # plt.plot(xs, -fit_amprabi(result.params, xs, 0.0))#, label=txt)
    plt.plot(xs, ys, "-o",markersize=4)
    plt.xlabel('amplitude')
    plt.title('Power Rabi')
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

save_parameters(config, "_Power_Rabi")    

# %% Power Rabi with pumping

if 1:# power rabi
    from single_qubit import Power_Rabi_with_pumping
    start=-32000
    end=32000
    npts=100
    
    expt_cfg={
            "start":start, "step":(end-start)//npts, "expts":npts, "reps": 1, 
            "rounds":1000
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['qubit_ch'] = config['qubit2_ch']
    # config['sigma'] = soccfg.us2cycles(2, gen_ch=config['qubit_ch'])
    # config['ro_gain'] = config['ro_gain']
    config['relax_delay'] = 800
    config['f_pump'] = -164.8
    config['pump_length'] = 4000
    config['idle_time'] = 4# us
    config['pump_gain'] = 26500
    # config['f_res'] = 8030.6
    # config['f_ge'] =4810
    print(config)
    rabi=Power_Rabi_with_pumping.AmplitudeRabiProgram(soccfg, config)
    x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True)
    
    phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
    amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    fig, axes = plt.subplots(2,1,figsize=(7,7))
    axes[0].plot(x_pts, amp,'o-')
    axes[1].plot(x_pts, phase,'o-')
    
    xs=x_pts
    ys= avgi[0][0]
    # ys = phase
    # ys = proj
    # ys = avgi[0][0]
    # ys = amp
    plt.figure()
        # plt.plot(xs, -fit_amprabi(result.params, xs, 0.0))#, label=txt)
    plt.plot(xs, ys, "-o",markersize=4)
    plt.xlabel('amplitude')
    plt.title('Power Rabi')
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

save_parameters(config, "_Power_Rabi")    



# %% Power Rabi (active reset)

if 1:# power rabi

    from single_qubit import Active_Reset_Power_Rabi     
    start= -10000
    end=10000
    npts=100
    
    expt_cfg={
            "start":start, "step":(end-start)//npts, "expts":npts, "reps": 1, 
            "rounds":1000
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['qubit_ch'] = config['qubit2_ch']
    # config['sigma'] = 12
    # config['ro_gain'] = config['ro_gain']
    config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
    config['ar_delay'] = 3
    # config['f_res'] = 8030.6
    config['relax_delay'] = 8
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
    ys = proj
    # ys = avgi[0][1]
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
    
    QA = np.concatenate([x_pts,amp, phase])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_power_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    
save_parameters(config, "_Power_Rabi_with_reset")   

#%%  Drag coeff optimization both sequence


import numpy as np
import matplotlib.pyplot as plt
import os
import time
from single_qubit import drag_coeff_optimization_with_active_reset
from scipy.odr import ODR, Model, Data, RealData
from sympy import symbols, Eq, solve



# Define alpha range
alpha_values = np.linspace(-7.5, 2.5, 51)  # 21 points from -2 to 2

# X is X_pi; Y is Y_pi; I is identity; 
# P is X_pi/2; p is Y_pi/2; N is X_-pi/2; n is Y_-pi/2
# Define sequences
sequence_1 = ['PY']  # X_pi/2 + Y_pi
sequence_2 = ['pX']  # Y_pi/2 + X_pi

# Experiment configuration (fixed parameters)
expt_cfg_base = {
    "reps": 1,
    "relax_delay": 10,
    "rounds": 1000
}

cfg_base = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg_base}  # Combine configs

all_amps_seq1 = []  # Store amplitude results for sequence 1
all_amps_seq2 = []  # Store amplitude results for sequence 2
all_phases_seq1 = []
all_phases_seq2 = []

phase_difference = []

for alpha in alpha_values:
    cfg = cfg_base.copy()
    cfg["alpha"] = alpha  # Set alpha value

    # Run for sequence 1: X_pi/2 + Y_pi
    cfg["gate_type"] = sequence_1
    print(f"Running experiment for sequence 1 (X_pi/2 + Y_pi), alpha = {alpha}")
    sqf = drag_coeff_optimization_with_active_reset.DragCoeffOptimization(soccfg, cfg)
    avgi_1, avgq_1 = sqf.acquire(soc, load_pulses=True, progress=True)
    amp_1 = np.abs(np.exp(1j * 1) * (avgi_1[0][1] + 1j * avgq_1[0][1]))
    phase_1 = np.angle(np.exp(1j*1)*(avgi_1[0][1] + 1j * avgq_1[0][1]), deg =True)
    # vproj = (e_average - g_average)/np.abs(e_average - g_average)
    # proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    # proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    all_amps_seq1.append(amp_1)
    all_phases_seq1.append(phase_1)


    # Run for sequence 2: Y_pi/2 + X_pi
    cfg["gate_type"] = sequence_2
    print(f"Running experiment for sequence 2 (Y_pi/2 + X_pi), alpha = {alpha}")
    sqf = drag_coeff_optimization_with_active_reset.DragCoeffOptimization(soccfg, cfg)
    avgi_2, avgq_2 = sqf.acquire(soc, load_pulses=True, progress=True)
    amp_2 = np.abs(np.exp(1j * 1) * (avgi_2[0][1] + 1j * avgq_2[0][1]))
    phase_2 = np.angle(np.exp(1j*1)*(avgi_2[0][1]+1j*avgq_2[0][1]), deg =True)
    all_amps_seq2.append(amp_2)
    all_phases_seq2.append(phase_2)
    
    phase_difference.append(np.abs(phase_1)-np.abs(phase_2))






# Plot Alpha vs. Phase Difference
plt.figure(figsize=(8, 6))
plt.plot(alpha_values, phase_difference, 'o-', label='Phase Difference', color='purple')

plt.xlabel(r'$\alpha$ (DRAG Coefficient)')
plt.ylabel('Phase Difference (degrees)')
plt.title('DRAG Coefficient vs. Phase Difference')
plt.legend()
plt.grid()
plt.show()


def linear_model(B, x):
    return B[0] * x + B[1]
# Convert all amplitudes to numpy arrays for easy plotting
all_amps_seq1 = np.array(all_amps_seq1)
all_amps_seq2 = np.array(all_amps_seq2)
alpha_values = alpha_values[:len(all_amps_seq1)]
model = Model(linear_model)
data = RealData(alpha_values, all_amps_seq1)
odr = ODR(data, model, beta0=[1.0, 0])  
odr.set_job(fit_type=0)  
# odr.ifixb = [1, 0]  
output = odr.run()
slope1, intercept1 = output.beta
slope_err1, intercept_err1 = output.sd_beta

x1_fit = np.linspace(min(alpha_values),max(alpha_values),101)
y1_fit = x1_fit*slope1 + intercept1

print("$X_{\pi/2} + Y_{\pi}$ amp")
print(f"Slope: {slope1} ± {slope_err1}")
print(f"Intercept: {intercept1} ± {intercept_err1}")
print()

data = RealData(alpha_values, all_amps_seq2)
odr = ODR(data, model, beta0=[1.0, 0])  
odr.set_job(fit_type=0)  
# odr.ifixb = [1, 0]  
output = odr.run()
slope2, intercept2 = output.beta
slope_err2, intercept_err2 = output.sd_beta

x2_fit = np.linspace(min(alpha_values),max(alpha_values),101)
y2_fit = x2_fit*slope2 + intercept2

print("$Y_{\pi/2} + X_{\pi}$ amp")
print(f"Slope: {slope2} ± {slope_err2}")
print(f"Intercept: {intercept2} ± {intercept_err2}")
print()

# all_phases_seq3 = []
# all_phases_seq4 = []

# # Plot all amplitude results
# for i in range(len(all_phases_seq1)):
#     all_phases_seq3.append(all_phases_seq1[i][0])
#     all_phases_seq4.append(all_phases_seq2[i][0])

    

plt.figure(figsize=(8, 6))
plt.scatter(alpha_values, all_amps_seq1, s=20, label=r"$X_{\pi/2} + Y_{\pi}$", color='blue')
plt.scatter(alpha_values, all_amps_seq2, s=20, label=r"$Y_{\pi/2} + X_{\pi}$", color='red')
plt.plot(x1_fit, y1_fit, marker='o', label=r"$X_{\pi/2} + Y_{\pi}$ fit", color='blue')
plt.plot(x2_fit, y2_fit, marker='o', label=r"$Y_{\pi/2} + X_{\pi}$ fit", color='red')
x = symbols('x')
equation = Eq(x*slope1 + intercept1, x*slope2 + intercept2)
solutions = solve(equation, x)
print("Solutions:", solutions)


plt.xlabel("Alpha (DRAG coefficient)")
plt.ylabel("Measured Amplitude")
plt.title("DRAG Coefficient Optimization, %s" %(solutions[0]))
plt.legend()
plt.grid()
plt.show()
    


date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_Drag_coefficient_amp.png' % (time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

QA = np.concatenate([alpha_values, all_amps_seq1, all_amps_seq2, all_phases_seq1, all_phases_seq2])
fn1 = os.path.join(r'C:\_Data', 'datas/%s_Drag_coefficient_amp.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn1, QA)

print(f"Figure saved at {fn}")


all_phases_seq1 = np.array(all_phases_seq1)
all_phases_seq2 = np.array(all_phases_seq2)
# all_phases_seq3 = np.array(all_phases_seq3)
# all_phases_seq4 = np.array(all_phases_seq4)

model = Model(linear_model)
data = RealData(alpha_values, all_phases_seq1)
odr = ODR(data, model, beta0=[1.0, -30])  
odr.set_job(fit_type=0)  
# odr.ifixb = [1, 0]  
output = odr.run()
slope3, intercept3 = output.beta
slope_err3, intercept_err3 = output.sd_beta

x3_fit = np.linspace(min(alpha_values),max(alpha_values),101)
y3_fit = x3_fit*slope3 + intercept3

print("$X_{\pi/2} + Y_{\pi}$ phase")
print(f"Slope: {slope3} ± {slope_err3}")
print(f"Intercept: {intercept3} ± {intercept_err3}")
print()

data = RealData(alpha_values, all_phases_seq2)
odr = ODR(data, model, beta0=[1.0, 0])  
odr.set_job(fit_type=0)  
# odr.ifixb = [1, 0]  
output = odr.run()
slope4, intercept4 = output.beta
slope_err4, intercept_err4 = output.sd_beta

x4_fit = np.linspace(min(alpha_values),max(alpha_values),101)
y4_fit = x4_fit*slope4 + intercept4

print("$Y_{\pi/2} + X_{\pi}$ phase")
print(f"Slope: {slope4} ± {slope_err4}")
print(f"Intercept: {intercept4} ± {intercept_err4}")
print()

plt.figure(figsize=(8, 6))
plt.scatter(alpha_values, all_phases_seq1, s=20, label=r"$X_{\pi/2} + Y_{\pi}$", color='blue')
plt.scatter(alpha_values, all_phases_seq2, s=20, label=r"$Y_{\pi/2} + X_{\pi}$", color='red')
plt.plot(x3_fit, y3_fit, label=r"$X_{\pi/2} + Y_{\pi}$ fit", color='blue')
plt.plot(x4_fit, y4_fit, label=r"$Y_{\pi/2} + X_{\pi}$ fit", color='red')
x = symbols('x')
equation = Eq(x*slope3 + intercept3, x*slope4 + intercept4)
solutions = solve(equation, x)
print("Solutions:", solutions)


plt.xlabel("Alpha (DRAG coefficient)")
plt.ylabel("Phase")
plt.title("DRAG Coefficient Optimization, coeff = %.2f"%solutions[0])
plt.legend()
# plt.grid()
plt.show()
    

# Save the figure
date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_Drag_coefficient_phase.png' % (time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

#%% Drag optimizaton (--Low freq Transmon)

import numpy as np
import matplotlib.pyplot as plt
import os
import time
from single_qubit import drag_coeff_optimization
from scipy.odr import ODR, Model, Data, RealData
from sympy import symbols, Eq, solve



# Define alpha range
# alpha_values = np.linspace(-2, 2, 21)  # 21 points from -2 to 2
alpha_values = np.linspace(-2, 2, 11)  # 21 points from -2 to 2


# X is X_pi; Y is Y_pi; I is identity; 
# P is X_pi/2; p is Y_pi/2; N is X_-pi/2; n is Y_-pi/2
# Define sequences
sequence_1 = ['PY']  # X_pi/2 + Y_pi
sequence_2 = ['pX']  # Y_pi/2 + X_pi

# Experiment configuration (fixed parameters)
expt_cfg_base = {
    "reps": 1,
    "relax_delay": 400,
    "rounds": 1000, 
    "delta" : 45
}

cfg_base = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg_base}  # Combine configs

all_amps_seq1 = []  # Store amplitude results for sequence 1
all_amps_seq2 = []  # Store amplitude results for sequence 2
all_phases_seq1 = []
all_phases_seq2 = []

phase_difference =[]

for alpha in alpha_values:
    cfg = cfg_base.copy()
    cfg["alpha"] = alpha  # Set alpha value
    cfg["apply_stark_shift"] = False

    # Run for sequence 1: X_pi/2 + Y_pi
    cfg["gate_type"] = sequence_1
    print(f"Running experiment for sequence 1 (X_pi/2 + Y_pi), alpha = {alpha}")
    sqf = drag_coeff_optimization.DragCoeffOptimization(soccfg, cfg)
    avgi_1, avgq_1 = sqf.acquire(soc, load_pulses=True, progress=True)
    amp_1 = np.abs(np.exp(1j * 1) * (avgi_1[0][0] + 1j * avgq_1[0][0]))
    phase_1 = np.angle(np.exp(1j*1)*(avgi_1[0][0] + 1j * avgq_1[0][0]), deg =True)
    # vproj = (e_average - g_average)/np.abs(e_average - g_average)
    # proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    # proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    all_amps_seq1.append(amp_1)
    all_phases_seq1.append(phase_1)


    # Run for sequence 2: Y_pi/2 + X_pi
    cfg["gate_type"] = sequence_2
    print(f"Running experiment for sequence 2 (Y_pi/2 + X_pi), alpha = {alpha}")
    sqf = drag_coeff_optimization.DragCoeffOptimization(soccfg, cfg)
    avgi_2, avgq_2 = sqf.acquire(soc, load_pulses=True, progress=True)
    amp_2 = np.abs(np.exp(1j * 1) * (avgi_2[0][0] + 1j * avgq_2[0][0]))
    phase_2 = np.angle(np.exp(1j*1)*(avgi_2[0][0]+1j*avgq_2[0][0]), deg =True)
    all_amps_seq2.append(amp_2)
    all_phases_seq2.append(phase_2)
    
    phase_difference.append(np.abs(phase_1)-np.abs(phase_2))

# Plot Alpha vs. Phase Difference
plt.figure(figsize=(8, 6))
plt.plot(alpha_values, phase_difference, 'o-', label='Phase Difference', color='purple')

plt.xlabel(r'$\alpha$ (DRAG Coefficient)')
plt.ylabel('Phase Difference (degrees)')
plt.title('DRAG Coefficient vs. Phase Difference')
plt.legend()
plt.grid()
plt.show()

def linear_model(B, x):
    return B[0] * x + B[1]
# Convert all amplitudes to numpy arrays for easy plotting
all_amps_seq1 = np.array(all_amps_seq1)
all_amps_seq2 = np.array(all_amps_seq2)
alpha_values = alpha_values[:len(all_amps_seq1)]
model = Model(linear_model)
data = RealData(alpha_values, all_amps_seq1)
odr = ODR(data, model, beta0=[1.0, 0])  
odr.set_job(fit_type=0)  
# odr.ifixb = [1, 0]  
output = odr.run()
slope1, intercept1 = output.beta
slope_err1, intercept_err1 = output.sd_beta

x1_fit = np.linspace(min(alpha_values),max(alpha_values),101)
y1_fit = x1_fit*slope1 + intercept1

print("$X_{\pi/2} + Y_{\pi}$ amp")
print(f"Slope: {slope1} ± {slope_err1}")
print(f"Intercept: {intercept1} ± {intercept_err1}")
print()

data = RealData(alpha_values, all_amps_seq2)
odr = ODR(data, model, beta0=[1.0, 0])  
odr.set_job(fit_type=0)  
# odr.ifixb = [1, 0]  
output = odr.run()
slope2, intercept2 = output.beta
slope_err2, intercept_err2 = output.sd_beta

x2_fit = np.linspace(min(alpha_values),max(alpha_values),101)
y2_fit = x2_fit*slope2 + intercept2

print("$Y_{\pi/2} + X_{\pi}$ amp")
print(f"Slope: {slope2} ± {slope_err2}")
print(f"Intercept: {intercept2} ± {intercept_err2}")
print()

# all_phases_seq3 = []
# all_phases_seq4 = []

# # Plot all amplitude results
# for i in range(len(all_phases_seq1)):
#     all_phases_seq3.append(all_phases_seq1[i][0])
#     all_phases_seq4.append(all_phases_seq2[i][0])

    

plt.figure(figsize=(8, 6))
plt.scatter(alpha_values, all_amps_seq1, s=20, label=r"$X_{\pi/2} + Y_{\pi}$", color='blue')
plt.scatter(alpha_values, all_amps_seq2, s=20, label=r"$Y_{\pi/2} + X_{\pi}$", color='red')
plt.plot(x1_fit, y1_fit, marker='o', label=r"$X_{\pi/2} + Y_{\pi}$ fit", color='blue')
plt.plot(x2_fit, y2_fit, marker='o', label=r"$Y_{\pi/2} + X_{\pi}$ fit", color='red')
x = symbols('x')
equation = Eq(x*slope1 + intercept1, x*slope2 + intercept2)
solutions = solve(equation, x)
print("Solutions:", solutions)


plt.xlabel("Alpha (DRAG coefficient)")
plt.ylabel("Measured Amplitude")
plt.title("DRAG Coefficient Optimization, %s" %(solutions[0]))
plt.legend()
plt.grid()
plt.show()
    


date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_Drag_coefficient_amp.png' % (time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

QA = np.concatenate([alpha_values, all_amps_seq1, all_amps_seq2, all_phases_seq1, all_phases_seq2])
fn1 = os.path.join(r'C:\_Data', 'datas/%s_Drag_coefficient_amp.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn1, QA)

print(f"Figure saved at {fn}")


all_phases_seq1 = np.array(all_phases_seq1)
all_phases_seq2 = np.array(all_phases_seq2)
# all_phases_seq3 = np.array(all_phases_seq3)
# all_phases_seq4 = np.array(all_phases_seq4)

model = Model(linear_model)
data = RealData(alpha_values, all_phases_seq1)
odr = ODR(data, model, beta0=[1.0, -30])  
odr.set_job(fit_type=0)  
# odr.ifixb = [1, 0]  
output = odr.run()
slope3, intercept3 = output.beta
slope_err3, intercept_err3 = output.sd_beta

x3_fit = np.linspace(min(alpha_values),max(alpha_values),101)
y3_fit = x3_fit*slope3 + intercept3

print("$X_{\pi/2} + Y_{\pi}$ phase")
print(f"Slope: {slope3} ± {slope_err3}")
print(f"Intercept: {intercept3} ± {intercept_err3}")
print()

data = RealData(alpha_values, all_phases_seq2)
odr = ODR(data, model, beta0=[1.0, 0])  
odr.set_job(fit_type=0)  
# odr.ifixb = [1, 0]  
output = odr.run()
slope4, intercept4 = output.beta
slope_err4, intercept_err4 = output.sd_beta

x4_fit = np.linspace(min(alpha_values),max(alpha_values),101)
y4_fit = x4_fit*slope4 + intercept4

print("$Y_{\pi/2} + X_{\pi}$ phase")
print(f"Slope: {slope4} ± {slope_err4}")
print(f"Intercept: {intercept4} ± {intercept_err4}")
print()

plt.figure(figsize=(8, 6))
plt.scatter(alpha_values, all_phases_seq1, s=20, label=r"$X_{\pi/2} + Y_{\pi}$", color='blue')
plt.scatter(alpha_values, all_phases_seq2, s=20, label=r"$Y_{\pi/2} + X_{\pi}$", color='red')
plt.plot(x3_fit, y3_fit, label=r"$X_{\pi/2} + Y_{\pi}$ fit", color='blue')
plt.plot(x4_fit, y4_fit, label=r"$Y_{\pi/2} + X_{\pi}$ fit", color='red')
x = symbols('x')
equation = Eq(x*slope3 + intercept3, x*slope4 + intercept4)
solutions = solve(equation, x)
print("Solutions:", solutions)


plt.xlabel("Alpha (DRAG coefficient)")
plt.ylabel("Phase")
plt.title("DRAG Coefficient Optimization, coeff = %.2f"%solutions[0])
plt.legend()
# plt.grid()
plt.show()
    

# Save the figure
date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_Drag_coefficient_phase.png' % (time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

# qubit_cfg['alpha'] = solutions[0]
 
#%% Power ef Rabi
if 1:# power ef Rabi
    from single_qubit import ef_Rabi
    start=100
    end=20000
    npts=100
    
    expt_cfg={
            "start":start, "step":(end-start)//npts, "expts":npts, 
            "reps": 1,
            # "rounds":1000,
            # "reps": 1000
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    # config['sigma_ef'] = soccfg.us2cycles(0.02, gen_ch=config['qubit_ch'])
    # config['ro_gain'] = config['ro_gain']
    config['relax_delay'] = 1200
   #config['f_res'] = 8030.6
    config['sigma_ef'] =  int(qubit_cfg['sigma_ef']*2)
    # config['f_ef'] = 4464
    # config['f_probe'] = config['f_ef']
    
    print(config)
    fit_amps = []
    # prePulse_ge = 1
    # for prePulse_ge in [True]:
    for prePulse_ge in [True, False]:
        config['rounds'] = 1000
        if not prePulse_ge:
            config['rounds'] = 3 * config['rounds']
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
        # ys=avgi[0][0]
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

#%% Power Rabi ef with Active Reset
if 1:# power ef Rabi
   from single_qubit import Active_Reset_ef_Rabi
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
   # config['ro_length'] = 3000
   # config['ro_adc_length'] = config['ro_length']*(20/30)
   config['relax_delay'] = 1000
  #config['f_res']=8030.6
   config['sigma_ef'] = soccfg.us2cycles(0.02, gen_ch=config['qubit_ch'])
   config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
   config['ar_delay'] = 3
   # config['f_ef'] = 3850
   # config['f_probe'] = config['f_ef']
   print(config)
   fit_amps = []
   # prePulse_ge = 1
   for prePulse_ge in [True,False]:
   # for prePulse_ge in [False]:
       config['reps'] = 1000
       if not prePulse_ge:
           config['reps'] = 5 * config['reps']
       rabi=Active_Reset_ef_Rabi.AmplitudeRabiProgram(soccfg, config, prePulse_ge=prePulse_ge, probe='ef')
       # rabi=AmplitudeRabiProgram(soccfg, config, prePulse_ge=True, probe='ef')
       x_pts, avgi, avgq = rabi.acquire(soc, load_pulses=True,progress=True)
       fig, axes = plt.subplots(2,1,figsize=(7,7))
       phase = np.angle((avgi[0][1]+1j*avgq[0][1]), deg = True)
       amp = np.abs((avgi[0][1]+1j*avgq[0][1]))
       vproj = (e_average - g_average)/np.abs(e_average - g_average)
       proj_v = avgi[0][1]+1j*avgq[0][1] - g_average
       proj = np.real(proj_v) * np.real(vproj) + np.imag(proj_v) * vproj.imag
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
       #    ofs, period, amplitude = p
       #    est = ofs + amplitude * np.cos(2*np.pi*x /period)
       #    return est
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
   #   if meas.echotype == ECHO_NONE:
   #
   #       params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
   #
   #   elif meas.echotype == ECHO_HAHN:
   #       params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
       result = lmfit.minimize(rabi_fit, params, args=(xs, ys))
   #   lmfit.report_fit(params)
   #   result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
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

#%% Power Rabi ef with pumping
if 1:# power ef Rabi
   from single_qubit import pumping_ef_rabi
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
   # config['ro_length'] = 3000
   # config['ro_adc_length'] = config['ro_length']*(20/30)
   config['relax_delay'] = 800
  #config['f_res']=8030.6
   # config['sigma_ef'] = soccfg.us2cycles(0.02, gen_ch=config['qubit_ch'])
   # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
   config['ar_delay'] = 3
   # config['relax_delay'] = 800
   config['f_pump'] = -164.8
   config['pump_length'] = 4000
   config['idle_time'] = 4# us
   config['pump_gain'] = 26500
   
   # config['f_ef'] = 3850
   # config['f_probe'] = config['f_ef']
   print(config)
   fit_amps = []
   # prePulse_ge = 1
   for prePulse_ge in [False,True]:
   # for prePulse_ge in [False]:
       config['rounds'] = 500
       if not prePulse_ge:
           config['rounds'] = 1 * config['rounds']
       rabi=pumping_ef_rabi.AmplitudeRabiProgram(soccfg, config, prePulse_ge=prePulse_ge, probe='ef')
       # rabi=AmplitudeRabiProgram(soccfg, config, prePulse_ge=True, probe='ef')
       x_pts, avgi, avgq = rabi.acquire(soc, load_pulses=True,progress=True)
       fig, axes = plt.subplots(2,1,figsize=(7,7))
       phase = np.angle((avgi[0][0]+1j*avgq[0][0]), deg = True)
       amp = np.abs((avgi[0][0]+1j*avgq[0][0]))
       vproj = (e_average - g_average)/np.abs(e_average - g_average)
       proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
       proj = np.real(proj_v) * np.real(vproj) + np.imag(proj_v) * vproj.imag
       axes[0].plot(x_pts, amp,'o-')
       axes[1].plot(x_pts, phase,'o-')
       xs=x_pts
       # ys=amp
       ys = avgi[0][0]
       plt.figure()
           # plt.plot(xs, -fit_amprabi(result.params, xs, 0.0))#, label=txt)
       plt.plot(xs, ys, "-o",markersize=4)
       plt.xlabel('I')
       plt.title('EF Power Rabi')
       plt.show()
       # print(result.params['period'].value//2)
       # def fit_rabi(x, *p):
       #    ofs, period, amplitude = p
       #    est = ofs + amplitude * np.cos(2*np.pi*x /period)
       #    return est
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
   #   if meas.echotype == ECHO_NONE:
   #
   #       params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
   #
   #   elif meas.echotype == ECHO_HAHN:
   #       params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
       result = lmfit.minimize(rabi_fit, params, args=(xs, ys))
   #   lmfit.report_fit(params)
   #   result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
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
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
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

#%% Pumping amp sweep using single shot readout
from single_qubit import cooling_amp_sweep

expt_cfg = {'reps':1,'rounds':1500,'start':1000,'step':200,'expts':(32000-1000)//200,'relax_delay':500}
config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
span = 4
res_span = np.linspace(readout_cfg['f_res']-span/2,readout_cfg['f_res']+span/2,11)
# res_span = np.linspace(-164.6,readout_cfg['f_res']+span/2,1)
idle_range = np.linspace(4,10,1)
pump_length_range = np.linspace(4000,8000,3)

# idle_range = np.linspace(1,10,4)
# pump_length_range = np.linspace(2000,6000,5)
# res_span = np.linspace(-75,readout_cfg['f_res']+span/2,1)
ii = 0

for pump_length in pump_length_range:
    for idle_time in idle_range:
        QD = np.zeros(config['expts'])
        for pump_freq in res_span:
            ii = ii + 1
            print('Number: ',ii)
            # expt_cfg = {'reps':1,'rounds':1000,'start':0,'step':1000,'expts':(32000-0)//1000,'relax_delay':600}
            # config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            config['f_pump'] = pump_freq
            config['pump_length'] = pump_length
            config['idle_time'] = idle_time# us
            
            print(config)
            pumping = cooling_amp_sweep.CoolingsweepProgram(soccfg, config)
            x_pts, avgi, avgq = pumping.acquire(soc, load_pulses=True, progress=True,threshold=config['threshold'])
            QD = np.column_stack([QD,avgi[0][1]-avgi[0][0]])
            # phase = np.angle(np.exp(1j*1)*(avgi[0]+1j*avgq[0]), deg =True)
            # amp = np.abs(np.exp(1j*1)*(avgi[0]+1j*avgq[0]))
            # vproj = (e_average - g_average)/np.abs(e_average - g_average)
            # proj_v = avgi[0]+1j*avgq[0] - g_average
            # proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
            
            plt.figure()
            plt.title('Cooling table sweep, Idle time %.2f us, pump length %.2f us, pump freq %.1f MHz'%(idle_time,pump_length*2.3/1000,pump_freq))
            plt.plot(x_pts,avgi[0][1]-avgi[0][0])
            plt.xlabel('power amplitude')
            plt.ylabel('Population contrast')
            plt.show()
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_pump_sweep.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            # plt.figure()
            # plt.title('Cooling table sweep')
            # plt.plot(x_pts,amp[1]-amp[0])
            # plt.xlabel('power amplitude')
            # plt.ylabel('Amp contrast')
            # plt.show()
            
        plt.figure(figsize=(13,5))
        plt.title('Idle time %.2f us, pump length %.2f us'%(idle_time,pump_length*2.3/1000))
        X = res_span
        Y = x_pts
        Z = QD[:,1:]
        
        plt.pcolormesh(X,Y,Z)
        plt.colorbar()
        plt.ylabel('Pump Power')
        plt.xlabel('Pump frequency')
        # plt.xlabel('current')
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_2d_pump_sweep.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        X,Y = np.meshgrid(X,Y)
        DataALL=np.column_stack([X,Y,Z])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_2d_pump_sweep.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, DataALL)
        
        plt.close('all')

#%% SSR
if 1: #single_shot_read
    from single_qubit import SSR
    
    # sweep_list2 = np.linspace(6.85e9, 6.87e9,1)   
    sweep_list = np.linspace(44.5, 45,1) 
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
            "reps":10000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
            # "reps":30000, "expts":2, "start": 0, "step": 0,
                   }
            
            readout_cfg['ro_gain'] = 4000
            # readout_cfg['ro_gain'] = 15000
            # readout_cfg['ro_length'] = 2000
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = 49.2
            readout_cfg['f_res'] = sweep_item
            
            # config['ro_gain'] = int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            # config['pi_gain'] = 30000
            config['relax_delay'] = 1200
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True)
            di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)

            
            fid, threshold, angle, g_rotate, e_rotate, P_gg, P_ee = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0)),
                                                title = None)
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
            print('fidelity :', fid)
            print('angle :', angle)
            print('threshold:',threshold)
            F_list.append(fid)
            gamp_list.append(np.abs(g_rotate))

            if set_thres:
                readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
                readout_cfg["threshold"]=threshold
                # readout_cfg["threshold"]=0.72
            # if len(sweep_list) * len(sweep_list2) > 2:
            #     plt.close()
                

    F_list = np.asarray(F_list)
    gamp_list = np.asarray(gamp_list)
    if len(sweep_list2)==1 and len(sweep_list)>2:
        plt.figure()
        # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # plt.plot(sweep_list,Noise_list, label = 'Noise')
        # plt.plot(sweep_list,SNR_list, label = 'SNR')
        plt.plot(sweep_list,F_list, label = 'fidelity')
        plt.xlabel('resonator_freq')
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


#%% SSR with pumping
if 1: #single_shot_read
    from single_qubit import SSR_with_pumping
    
    # sweep_list2 = np.linspace(6.85e9, 6.87e9,1)   
    sweep_list = np.linspace(10, 10,1) 
    sweep_list2 = np.linspace(6.8e9, 7.1e9,1)   

    SNR_list = []    
    Signal_list = []
    Noise_list = []
    F_list = []

    gamp_list = []
    
    # set_thres = False
    set_thres = False
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # twpa_pump = instruments['twpa_pump']
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            expt_cfg={
            "reps":20000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
            # "reps":30000, "expts":2, "start": 0, "step": 0,
                   }
            
            # readout_cfg['ro_gain'] = 3500
            # readout_cfg['ro_gain'] = 8000
            # readout_cfg['ro_length'] = 2000
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = 49.2
            # readout_cfg['f_res'] = 47.4
            
            # config['ro_gain'] = int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            # config['pi_gain'] = 30000
            config['relax_delay'] = 800
            config['f_pump'] = -164.8
            config['pump_length'] = 4000
            config['idle_time'] = 4# us
            config['pump_gain'] = 26500
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR_with_pumping.SingleShotProgram(soccfg, config,prePulse_ge=True)
            di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)

            
            fid, threshold, angle, g_rotate, e_rotate, P_gg, P_ee = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0)),
                                                title = None, for_active_reset=False)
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
            print('fidelity :', fid)
            print('angle :', angle)
            print('threshold:',threshold)
            F_list.append(fid)
            gamp_list.append(np.abs(g_rotate))

            if set_thres:
                readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
                readout_cfg["threshold"]=threshold
                # readout_cfg["threshold"]=0.72
            # if len(sweep_list) * len(sweep_list2) > 2:
            #     plt.close()
                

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

#%% SSR_reset_test
if 1: #single_shot_read
    from single_qubit import SSR_reset_test
    
    # sweep_list2 = np.linspace(6.85e9, 6.87e9,1)   
    sweep_list = np.linspace(10, 10,1) 
    sweep_list2 = np.linspace(10000, 19000,10)   

    F_list = []
    F_reset_list = []
    
    gamp_list = []
    
    # set_thres = False
    set_thres = True
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # twpa_pump = instruments['twpa_pump']
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            expt_cfg={
            "reps":3000, 'readouts_per_experiment':3
            
                   }
            
            
            
            readout_cfg['ro_gain'] = int(sweep_item2)
            readout_cfg['ro_length'] = 3000
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            readout_cfg['f_res'] = 50.5
            
            
            # config['ro_gain'] = int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            config['relax_delay'] = 800
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR_reset_test.SingleShotProgram(soccfg, config,prePulse_ge=True)
            di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True, readouts_per_experiment=config['readouts_per_experiment'])

            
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
    sweep_list = np.linspace(14000,20000,1) 
    sweep_list2 = np.linspace(49.3, 49.95,1)   

    SNR_list = []    
    Signal_list = []
    Noise_list = []
    F_list = []
    gamp_list = []
    
    reset_rate_list = []
    
    # set_thres = False
    set_thres = True
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # twpa_pump = instruments['twpa_pump']
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            if len(sweep_list)*len(sweep_list2)>2:                
                plt.close('all')
            expt_cfg={
            "reps":3000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
            
                   }
            
            
            readout_cfg['ro_gain'] = int(sweep_item)
            readout_cfg['ro_length'] = 1000
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            readout_cfg['f_res'] = sweep_item2
            
            
            # config['ro_gain'] = int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            config['relax_delay'] = 800
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True)
            di0, dq0, di1, dq1 = ssp.acquire(soc, load_pulses=True,progress=True)

            

            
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
            
        def acquire(self,soc, load_pulses=True, progress=False):
            super().acquire(soc, load_pulses=load_pulses, progress=progress)
            return self.collect_shots()
            
        def collect_shots(self):
            shots_i0=self.di_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
            shots_q0=self.dq_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
            # shots_i1=self.di_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
            # shots_q1=self.dq_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
            # shots_i0=self.di_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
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
            "reps":30000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
            
                   }
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            config['ar_delay'] = 3 # us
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
            di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)

            

            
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


# %% active reset test

class ActiveResetProgram(qk.RAveragerProgram):        
    def initialize(self):
        cfg=self.cfg
        # print(cfg)
        
        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_gain=self.sreg(cfg["qubit_ch"], "gain")   # get frequency register for qubit_ch  
        self.r_gain2 = 4
        self.regwi(self.q_rp, self.r_gain2, cfg["start"])        

        self.r_thresh = 6
        self.regwi(0,self.r_thresh,cfg["reset_threshold"])
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg["ro_ch_nqz"]) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg["qubit_ch_nqz"]) #Qubit
        for ch in [0]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                  freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"],ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # add qubit and readout pulses to respective channels
        # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
        #                           waveform="qubit")
        self.add_DRAG(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                      alpha=cfg['alpha'],delta=cfg['delta'])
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
    
            self.regwi(self.q_rp, self.r_gain, int(self.cfg["pi_gain"]))  #pi pulse qubit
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
            self.sync_all(self.us2cycles(self.cfg['relax_delay']))
        

    def update(self):
        self.mathi(self.q_rp, self.r_gain2, self.r_gain2, '+', self.cfg["step"]) # update gain


expt_cfg={
        "start":int(qubit_cfg['pi_gain']),
        # "start":0,
        "step":0, "expts":25000, "reps": 1, 
        }


# expt_cfg={
#         "start":12451, "step":0, "expts":1000, "reps": 1, 'n_reset' : 0, 
#         }
ro_phase_list = np.linspace(0, 2*np.pi, 1)

for ro_phase in ro_phase_list:
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config["threshold"] = -100

    config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
    # config['ro_gain'] = 10000
    config['ar_delay'] = 3
    config['readouts_per_experiment'] = 2
    # config["ro_phase"]=soccfg.deg2reg(ro_phase*180/np.pi, gen_ch=0)
    # config['pi_gain'] = 3000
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
plt.scatter(avgi[0][0],avgq[0][0], s = 2, label="pre-reset")
for ireset in range(config['readouts_per_experiment']-1):
    plt.scatter(avgi[0][ireset + 1],avgq[0][ireset + 1], s = 2,label="post-reset %s"%(ireset + 1))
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
# plt.hist(avgi[0][2], bins=numbins, range = xlims, label='post_reset2', alpha=0.5)

plt.xlabel('I(a.u.)')    


plt.legend()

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
    plt.scatter(avgi[0][0][xp>config["threshold"]],avgq[0][0][xp>config["threshold"]],s =8, label="pre-reset")
    plt.scatter(avgi[0][1][xp>config["threshold"]],avgq[0][1][xp>config["threshold"]],s =8, label="post-reset")
    
    plt.scatter(avgi[0][0][xp<config["threshold"]],avgq[0][0][xp<config["threshold"]],s =8, label="pre-reset")
    plt.scatter(avgi[0][1][xp<config["threshold"]],avgq[0][1][xp<config["threshold"]],s =8, label="post-reset")
    plt.legend()
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_active_reset_scatter.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)

#%% SSR set threshold and active reset sweep

# for high thermal population, try to set threshold automatically with out finding qubit yet

if 1: #single_shot_read
    from single_qubit import SSR
    
    class ActiveResetProgram(qk.RAveragerProgram):        
        def initialize(self):
            cfg=self.cfg
            # print(cfg)
            
            self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
            self.r_gain=self.sreg(cfg["qubit_ch"], "gain")   # get frequency register for qubit_ch  
            self.r_gain2 = 4
            self.regwi(self.q_rp, self.r_gain2, cfg["start"])        

            self.r_thresh = 6
            self.regwi(0,self.r_thresh,cfg["reset_threshold"])
            
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg["ro_ch_nqz"]) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg["qubit_ch_nqz"]) #Qubit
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
                self.sync_all(self.us2cycles(self.cfg['relax_delay']))
            

        def update(self):
            self.mathi(self.q_rp, self.r_gain2, self.r_gain2, '+', self.cfg["step"]) # update gain

    
    sweep_list = np.linspace(6000, 16000,11)   
    # sweep_list = np.linspace(48.8, 52.4,1) 
    # sweep_list2 = np.linspace(48, 49.5,1) 
    sweep_list2 = np.linspace(-164.5, -163.5,11)   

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
    reset_error_probs = []
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            expt_cfg={
            "reps":20000, "expts":1, "start": 0, "step": qubit_cfg["pi_gain"],
                   }
            
            readout_cfg['ro_gain'] = int(sweep_item)
            # readout_cfg['ro_gain'] = 3000

            # readout_cfg['ro_gain'] = int(sweep_item)
            readout_cfg['ro_length'] = 2000
            # readout_cfg['ro_length'] = 1000

            # readout_cfg['ro_adc_length'] = readout_cfg['ro_length']*(20/30)
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = sweep_item2
            # readout_cfg['f_res'] = 47.4
            readout_cfg['f_res'] = sweep_item2
            # readout_cfg['f_res'] = 50.7


        
            
            # config['pi_gain'] =0
            config={**hw_cfg,**readout_cfg,**qubit_cfg, **expt_cfg} #combine configs
            # config['f_ge'] = config['f_ef']
            config['relax_delay'] = 800
            # config['sigma_cav'] = 300
            # config['pi_gain_cav'] = 30000
            # config['f_01'] = 3036.72
            # config["ro_phase"] = soccfg.deg2reg(-45*180/np.pi, gen_ch=0)
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True)
            di0, dq0= ssp.acquire(soc, load_pulses=True,progress=True)

            

            if len(sweep_list2)>2 or len(sweep_list)>2:
                title = f'sweep 1 = {sweep_item}, sweep 2 = {sweep_item2}'
            else:
                title = None   
            
            # threshold, angle, g_rotate, mean1, mean2 = hist_g_TLS(data=[di0[0], dq0[0]],  plot=True, ran=np.max(abs(di0)),
            #                                     title = title, set_thres = set_thres)
                                                # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
            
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
            # F_list.append(fid)
            gamp_list.append(np.abs(g_rotate))

            if set_thres:
                readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
                readout_cfg["threshold"]=threshold
                qubit_cfg["reset_threshold"]=int(readout_cfg["threshold"]*readout_cfg["ro_length"])

                # config["threshold"]=threshold
            # if len(sweep_list) * len(sweep_list2) > 2:
            #     plt.close()
            
            expt_cfg={
                    "start":qubit_cfg['pi_gain'],
                    # "start":0,
                    "step":0, "expts":25000, "reps": 1, 
                    }


            # expt_cfg={
            #         "start":12451, "step":0, "expts":1000, "reps": 1, 'n_reset' : 0, 
            #         }
            ro_phase_list = np.linspace(0, 2*np.pi, 1)

            for ro_phase in ro_phase_list:
                
                config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
                # config["threshold"] = -100

                config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
                # config['ro_gain'] = 10000
                config['ar_delay'] = 3
                config['readouts_per_experiment'] = 2
                # config["ro_phase"]=soccfg.deg2reg(ro_phase*180/np.pi, gen_ch=0)
                # config['pi_gain'] = 3000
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
                    
            plt.close()

            plt.figure(figsize = (5,10))
            plt.subplot(211,title="Active Reset, ro freq %.1f, ro amp %.1f"%(sweep_item2,sweep_item), xlabel="I", ylabel="Q")
            plt.axvline(config["threshold"])
            plt.scatter(avgi[0][0],avgq[0][0], s = 2, label="pre-reset")
            for ireset in range(config['readouts_per_experiment']-1):
                plt.scatter(avgi[0][ireset + 1],avgq[0][ireset + 1], s = 2,label="post-reset %s"%(ireset + 1))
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
            # plt.hist(avgi[0][2], bins=numbins, range = xlims, label='post_reset2', alpha=0.5)
            reset_error_probs.append(reset_error_prob)

            plt.xlabel('I(a.u.)')    


            plt.legend()
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_active_reset.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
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
                plt.scatter(avgi[0][0][xp>config["threshold"]],avgq[0][0][xp>config["threshold"]],s =8, label="pre-reset")
                plt.scatter(avgi[0][1][xp>config["threshold"]],avgq[0][1][xp>config["threshold"]],s =8, label="post-reset")
                
                plt.scatter(avgi[0][0][xp<config["threshold"]],avgq[0][0][xp<config["threshold"]],s =8, label="pre-reset")
                plt.scatter(avgi[0][1][xp<config["threshold"]],avgq[0][1][xp<config["threshold"]],s =8, label="post-reset")
                plt.legend()
                date = time.localtime()
                fn = os.path.join(r'C:\_Data', 'images/%s_active_reset_scatter.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                fdir = os.path.split(fn)[0]
                if not os.path.isdir(fdir):
                    os.makedirs(fdir)
                kwargs = dict()
                plt.savefig(fn, **kwargs)
                
    reset_error_probs = np.asarray(reset_error_probs)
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
        plt.pcolormesh(X,Y,reset_error_probs.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        plt.ylabel('ro gain')
        plt.xlabel('ro frequency (MHz)')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_sweep_fidelity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        


#%% T1

from single_qubit import T1

N = 1
T1_list = []
for irun in range(N):
    
    expt_cfg={ "start":0, "step":10, "expts":100, "reps": 1,
        "relax_delay":1200,"rounds": 500
        }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    print(config)
    t1p=T1.T1Program(soccfg, config)
    
    x_pts, avgi, avgq = t1p.acquire(soc, load_pulses=True, progress=True)
    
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
    # ys=avgi[0][0]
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
if N > 2:
    plt.figure()
    plt.plot(T1_list,marker = 'o', label = 'T1')
    plt.legend()

    
#%% T1 with active reset

from single_qubit import Active_Reset_T1

N = 1
T1_list = []
for irun in range(N):
    for delay in [10]:
        # time.sleep(5)
        expt_cfg={ "start":0, "step":2, "expts":200, "reps": 1, #When you have active reset , you don't need ~5*T1 relax delay
            "relax_delay":delay,"rounds": 500
            }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
        print(config)
        t1p=Active_Reset_T1.T1Program(soccfg, config)
        
        x_pts, avgi, avgq = t1p.acquire(soc, load_pulses=True, progress=True)
        
        phase = np.angle(np.exp(1j*1)*(avgi[0][1]+1j*avgq[0][1]), deg =True)
        amp = np.abs(np.exp(1j*1)*(avgi[0][1]+1j*avgq[0][1]))
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][1]+1j*avgq[0][1] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    
        def fit_T1(x, *p):
            ofs, tau, amplitude = p
            est = ofs + amplitude *np.exp(-x/tau)
            return est
        
        xs=x_pts
        # ys=phase
        ys = phase # measuring on the IQ plane directly
        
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
    fn = os.path.join(r'C:\_Data', 'images/%s_T1s.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)

# %% T1 with pumping

from single_qubit import T1_with_pumping
  
N = 1
T1_list = []
for irun in range(N):
    
    expt_cfg={ "start":0, "step":4, "expts":100, "reps": 1,
        "relax_delay":500,"rounds": 2000
        }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    print(config)
    t1p=T1_with_pumping.T1Program(soccfg, config)
    
    x_pts, avgi, avgq = t1p.acquire(soc, load_pulses=True, progress=True)
    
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
    ys=phase
    
        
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

#%% On resonant TLS

from single_qubit import On_resonant_TLS

N = 1
# T1_list = []
T1_list1 = []
T1_list2 = []

for irun in range(N):
    # time.sleep(5)
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])

    for polarize in [True,False]:
        expt_cfg={ "start":0, "step":1, "expts":600, "reps": 1, #When you have active reset , you don't need ~5*T1 relax delay
            "relax_delay":50,"rounds": 2000, "n_seq": 12, "delay_time": 15, "polarize": polarize
            }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        
        # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
        print(config)
        t1p=On_resonant_TLS.On_resonant_TLS(soccfg, config)
        
        x_pts, avgi, avgq = t1p.acquire(soc, load_pulses=True, progress=True)
        
        phase = np.angle(np.exp(1j*1)*(avgi[0][1]+1j*avgq[0][1]), deg =True)
        amp = np.abs(np.exp(1j*1)*(avgi[0][1]+1j*avgq[0][1]))
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][1]+1j*avgq[0][1] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    
        # def fit_T1(x, *p):
        #     ofs, tau, amplitude = p
        #     est = ofs + amplitude *np.exp(-x/tau)
        #     return est
        
        def fit_T1_double_exp(x, *p):
            ofs, tau1, amplitude1, tau2, amplitude2 = p
            est = ofs + amplitude1 * np.exp(-x/tau1) + amplitude2 *np.exp(-x/tau2) 
            return est
        
        xs=x_pts
        # ys=phase
        ys = avgi[0][config["n_seq"]+1] # measuring on the IQ plane directly
        
            
        params = [ys.mean(),xs[-1]/20, 1/2*(ys.max()-ys.min()),xs[-1]/3, 1/2*(ys.max()-ys.min())]
        pres, pcov = sciopt.curve_fit(fit_T1_double_exp, xs, ys, params)
        # plt.plot(xs, fit_T1(xs, *pres), label='pi_amp={:.10g} MHz'.format(pres[1]/2))
        print(pres)
        # plt.legend()   
        
        # fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
        # plt.subplot(211)
        # plt.plot(xs, -exp_decay(result.params, xs, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result.params['tau'].value, result.params['tau'].stderr))
        ax0.legend(loc=0)
        ax0.plot(xs, ys, "-o",markersize=6)
        ax0.plot(xs, fit_T1_double_exp(xs, *pres), label='First {:.3g} us, second {:.3g} us \n amp1 {:.3g}, amp2 {:.3g}'.format(pres[1],pres[3],pres[2],pres[4]))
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
        ax1.plot(xs, ys -fit_T1_double_exp(xs, *pres) , marker='s')
        
        T1_list.append(pres[1])
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_T1.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([xs,amp, phase,proj,ys])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_T1.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        if irun > 1:
            plt.close()
# if N > 2:
#     plt.figure()
#     plt.plot(T1_list,marker = 'o', label = 'T1')
#     plt.legend()
    
#     date = time.localtime()
#     fn = os.path.join(r'C:\_Data', 'images/%s_T1s.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
#     fdir = os.path.split(fn)[0]
#     if not os.path.isdir(fdir):
#         os.makedirs(fdir)
#     kwargs = dict()
#     plt.savefig(fn, **kwargs)

  
#%% TLS experiment
from single_qubit import TLS_experiment  

# g_avg = -9.24
# contrast = 5.2
# act_reset_rate = 1

expt_cfg={ "reps": 5000, "rounds": 1, "n_seq":30, "mini_delay": 30, "micro_delay":50, "qubit_delay":100}

cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
print(cfg)
# cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),

TLS = TLS_experiment.TLS_polarization(soccfg, cfg)
avgi, avgq = TLS.acquire(soc,load_pulses=True,progress=True)

readout_i = []
readout_q = []
for i in range(len(avgi[0])//2):
    readout_i.append(avgi[0][2*int(i)+1])
    readout_q.append(avgq[0][2*int(i)+1])
readout_i = np.array(readout_i)
readout_q = np.array(readout_q)
phase = np.angle(np.exp(1j*1)*(readout_i+1j*readout_q), deg =True)
amp = np.abs(np.exp(1j*1)*(readout_i+1j*readout_q))
vproj = (e_average - g_average)/np.abs(e_average - g_average)
proj_v = readout_i+1j*readout_q - g_average
proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag

ys = readout_i
ys = ((ys - g_avg)/contrast*(2*act_reset_rate-1))*2-1

def exp_decay_slope(params, x, data): #Get residual function of a-k*t*e^(-x/t) fitting
    fit = params['bg'] - params['slope']*params['tau']*np.exp(-x/params['tau'])
    return data - fit

def kp_model(params, x, data, P_e, P_g, slopes_unc): #Non-Markovian model of dP/dt
    fit_kp_down = -P_e*params['GSum'] - params['GDeltaUp'] - (params['GDeltaDown'] - params['GDeltaUp'])*np.exp(-x/params['Tau'])
    fit_kp_up = -P_g*params['GSum'] - params['GDeltaDown'] - (params['GDeltaUp'] - params['GDeltaDown'])*np.exp(-x/params['Tau'])
    est = np.concatenate((fit_kp_down, fit_kp_up))
    # est = np.array([fit_kp_down, fit_kp_up])
    return (data - est)/slopes_unc

x_delays = np.array([0,cfg['mini_delay'],cfg['micro_delay'],cfg['qubit_delay']])
kp_slopes1 = []
kp_slopes2 = []
kp_uncertainty1 = []
kp_uncertainty2 = []
p_e = []
p_g = []
xs = np.linspace(0,cfg["n_seq"],cfg["n_seq"])
fig, ax = pl.subplots(2, 1)
fig.axes[0].plot(xs, (ys[3:4*cfg["n_seq"]:4]), 'bs', ms=3, linestyle='-', markerfacecolor='blue', label='delay=%.03f us'%(cfg['qubit_delay']))
fig.axes[0].plot(xs, (ys[4*cfg["n_seq"]+3::4]), 'rs', ms=3, linestyle='-', markerfacecolor='red', label='delay=%.03f us'%(cfg['qubit_delay']))
fig.axes[0].plot(xs, (ys[1:4*cfg["n_seq"]:4]), 'ms', ms=3, linestyle='-', markerfacecolor='magenta', label='delay=%.03f us'%(cfg['mini_delay']))
fig.axes[0].plot(xs, (ys[2:4*cfg["n_seq"]:4]), 'ys', ms=3, linestyle='-', markerfacecolor='yellow', label='delay=%.03f us'%(cfg['micro_delay']))
fig.axes[0].plot(xs, (ys[4*cfg["n_seq"]+1::4]), 'gs', ms=3, linestyle='-', markerfacecolor='magenta', label='delay=%.03f us'%(cfg['mini_delay']))
fig.axes[0].plot(xs, (ys[4*cfg["n_seq"]+2::4]), 'cs', ms=3, linestyle='-', markerfacecolor='yellow', label='delay=%.03f us'%(cfg['micro_delay']))
fig.axes[0].plot(xs, (ys[:4*cfg["n_seq"]-1:4]), 'k--')#, label='Block 2 initial state calibration')
fig.axes[0].plot(xs, (ys[4*cfg["n_seq"]::4]), 'k--', label='initial state calibrations')    
# fig.axes[0].set_ylim(-1, 1)

# fig.axes[0].legend(loc=0)
fig.axes[0].set_ylabel('Qubit Polarization')
fig.axes[0].set_title('Qubit freq = %.01f MHz'%(cfg['f_ge']))  
for i in range(1,int(cfg["n_seq"])):
    p_e.append(ys[4*i])
p_e = np.array(p_e)
p_e_avg = np.mean(p_e)
for i in range(int(cfg["n_seq"])):
    ys[4*i] = p_e_avg


for i in range(int(cfg["n_seq"])):
    params = lmfit.Parameters()
    params.add('bg', value=ys[-1])
    params.add('slope', value=(ys[0]-ys[1])/(x_delays[1]-x_delays[0]))
    params.add('tau', value=x_delays[-1]/2, min=x_delays[1]/2) 
    result = lmfit.minimize(exp_decay_slope, params, args=(x_delays, ys[4*i:4*(i+1)]))
    kp_slopes1.append(result.params['slope'].value)
    if result.params['slope'].stderr is not None: 
        if result.params['slope'].stderr > 0.1e-3: #added this base uncertainty on August 27th 2024
            kp_uncertainty1.append(result.params['slope'].stderr)
        else:
            kp_uncertainty1.append(0.1e-3)
    else:
        kp_uncertainty1.append(20e-3)
#     p_e.append(ys[4*i])
# p_e = np.array(p_e)
# p_e_avg = np.mean(p_e)
        

for i in range(1,int(cfg["n_seq"])):
    p_g.append(ys[4*cfg["n_seq"]+4*i])
p_g = np.array(p_g)
p_g_avg = np.mean(p_g)
for i in range(int(cfg["n_seq"])):
    ys[4*cfg["n_seq"]+4*i] = p_g_avg
for i in range(int(cfg["n_seq"])):
    params = lmfit.Parameters()
    params.add('bg', value=ys[-1])
    params.add('slope', value=(ys[0]-ys[1])/(x_delays[1]-x_delays[0]))
    params.add('tau', value=x_delays[-1]/2, min=x_delays[1]/2) 
    result = lmfit.minimize(exp_decay_slope, params, args=(x_delays, ys[4*cfg["n_seq"]+4*i:4*cfg["n_seq"]+4*(i+1)]))
    kp_slopes2.append(result.params['slope'].value)
    if result.params['slope'].stderr is not None: 
        if result.params['slope'].stderr > 0.1e-3: #added this base uncertainty on August 27th 2024
            kp_uncertainty2.append(result.params['slope'].stderr)
        else:
            kp_uncertainty2.append(0.1e-3)
    else:
        kp_uncertainty2.append(20e-3)  
#     p_g.append(ys[4*cfg["n_seq"]+4*i])
# p_g = np.array(p_g)
# p_g_avg = np.mean(p_g)

slopes = np.concatenate((kp_slopes1,kp_slopes2))
slopes_unc = np.concatenate((kp_uncertainty1,kp_uncertainty2))

params = lmfit.Parameters()
params.add('GSum', value=np.max([kp_slopes1[0], kp_slopes2[0]]))
params.add('GDeltaUp', value=kp_slopes2[-1])
params.add('GDeltaDown', value=kp_slopes1[-1])
params.add('Tau', value=xs[-1]/4, max=xs[-1], min=0)
try:
    result = lmfit.minimize(kp_model, params, args=(xs, slopes, p_e_avg, p_g_avg,slopes_unc))
    # lmfit.report_fit(result.params)
    fit_res = -kp_model(result.params, xs, 0, p_e_avg, p_g_avg,1)
    fig.axes[1].errorbar(xs,slopes[:cfg["n_seq"]]*1e3,yerr=slopes_unc[:cfg["n_seq"]]*1e3,color='blue', linestyle='-')
    fig.axes[1].errorbar(xs,slopes[cfg["n_seq"]:]*1e3,yerr=slopes_unc[cfg["n_seq"]:]*1e3,color='red', linestyle='-')
    fig.axes[1].set_ylabel('kp')

    fig.axes[1].plot(xs, fit_res[:cfg["n_seq"]]*1e3, 'b--', label = 'Fit, tau = %.01f us +/- %.01f us '%(result.params['Tau'].value*250, result.params['Tau'].stderr*250)) # 2 represents phase pair-wise subtraction, and another 2 for 2 cycles for 1, 40, 150, 330us delays
    fig.axes[1].plot(xs, fit_res[cfg["n_seq"]:]*1e3, 'r--', label = 'Fit, tau = %.01f us +/- %.01f us '%(result.params['Tau'].value*250, result.params['Tau'].stderr*250))
    
    fig.axes[1].set_xlabel('GSum = %.03f (P/ms), GDeltaUp = %.03f (P/ms), GDeltaDown = %.03f (P/ms)'%(result.params['GSum'].value*1e3, result.params['GDeltaUp'].value*1e3, result.params['GDeltaDown'].value*1e3))
except:
    print('Fit failed, moving on..')

fig.legend()

date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_TLS_exp.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

QA = np.concatenate([xs,amp, phase, readout_i])
QB = np.array([g_avg, contrast, act_reset_rate])
fn1 = os.path.join(r'C:\_Data', 'datas/%s_TLS_exp.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn1, QA)
fn2 = os.path.join(r'C:\_Data', 'datas/%s_TLS_exp_parameters.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn2)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn2, QB)


#%% cycle delay
from single_qubit import cycle_delay  

# g_avg = -9.24
# contrast = 5.2
# act_reset_rate = 1

delay_time = np.array([0.01,35,15,20,
                       5,30,10,25,
                       10,25,5,30,
                       15,20,0.01,35,
                       20,15,35,0.01,
                       25,10,30,5,
                       30,5,25,10,
                       35,0.01,20,15])

expt_cfg={ "reps": 200000, "rounds": 1, "n_seq":6, "delays":delay_time}

cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
print(cfg)
# cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),

cycle_delay_exp = cycle_delay.cycle_delay(soccfg, cfg)
avgi, avgq = cycle_delay_exp.acquire(soc,load_pulses=True,progress=True)

readout_i = []
readout_q = []
for i in range(8):
    for j in range(int(cfg['n_seq'])):
        readout_i.append(avgi[0][6*2*int(cfg["n_seq"])*i+j*6+1])
        readout_q.append(avgq[0][6*2*int(cfg["n_seq"])*i+j*6+1])
        readout_i.append(avgi[0][6*2*int(cfg["n_seq"])*i+j*6+4])
        readout_q.append(avgq[0][6*2*int(cfg["n_seq"])*i+j*6+4])
for i in range(8):
    for j in range(int(cfg['n_seq'])):
        readout_i.append(avgi[0][6*2*int(cfg["n_seq"])*i+6*int(cfg["n_seq"])+6*j+1])
        readout_q.append(avgq[0][6*2*int(cfg["n_seq"])*i+6*int(cfg["n_seq"])+6*j+1])
        readout_i.append(avgi[0][6*2*int(cfg["n_seq"])*i+6*int(cfg["n_seq"])+6*j+4])
        readout_q.append(avgq[0][6*2*int(cfg["n_seq"])*i+6*int(cfg["n_seq"])+6*j+4])       
        
readout_i = np.array(readout_i)
readout_q = np.array(readout_q)
phase = np.angle(np.exp(1j*1)*(readout_i+1j*readout_q), deg =True)
amp = np.abs(np.exp(1j*1)*(readout_i+1j*readout_q))
vproj = (e_average - g_average)/np.abs(e_average - g_average)
proj_v = readout_i+1j*readout_q - g_average
proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag

ys = readout_i
ys = ((ys - g_avg)/contrast*(2*act_reset_rate-1))*2-1

def exp_decay_slope(params, x, data): #Get residual function of a-k*t*e^(-x/t) fitting
    fit = params['bg'] - params['slope']*params['tau']*np.exp(-x/params['tau'])
    return data - fit

def kp_model(params, x, data, P_e, P_g, slopes_unc): #Non-Markovian model of dP/dt
    fit_kp_down = -P_e*params['GSum'] - params['GDeltaUp'] - (params['GDeltaDown'] - params['GDeltaUp'])*np.exp(-x/params['Tau'])
    fit_kp_up = -P_g*params['GSum'] - params['GDeltaDown'] - (params['GDeltaUp'] - params['GDeltaDown'])*np.exp(-x/params['Tau'])
    est = np.concatenate((fit_kp_down, fit_kp_up))
    # est = np.array([fit_kp_down, fit_kp_up])
    return (data - est)/slopes_unc

x_delays_first = np.array([0.01,5,10,15,20,25,30,35])
x_delays_third = np.array([15,10,5,0.01,35,30,25,20])

ys_up_first = ys[:len(ys)//2:2]
ys_up_third = ys[1:len(ys)//2:2]
ys_down_first = ys[len(ys)//2:len(ys):2]
ys_down_third = ys[len(ys)//2+1:len(ys):2]

kp_slopes1 = []
kp_slopes2 = []
kp_uncertainty1 = []
kp_uncertainty2 = []
p_e = []
p_g = []

for i in range(1,int(cfg["n_seq"])):
    p_e.append(ys_up_first[8*i])
    p_e.append(ys_up_third[8*i+3])

p_e = np.array(p_e)
p_e_avg = np.mean(p_e)
for i in range(int(cfg["n_seq"])):
    ys_up_first[8*i] = p_e_avg
    ys_up_third[8*i+3] = p_e_avg

for i in range(int(cfg["n_seq"])):
    xs = np.linspace(0,35,8)
    plt.figure()
    plt.plot(xs,ys_up_first[i::cfg['n_seq']])
    plt.show()

for i in range(int(cfg["n_seq"])):
    params = lmfit.Parameters()
    params.add('bg', value=ys_up_first[8*(i+1)-1])
    params.add('slope', value=(ys_up_first[8*i]-ys_up_first[8*i+1])/(x_delays_first[0]-x_delays_first[1]))
    params.add('tau', value=x_delays_first[-1]/2, min=x_delays_first[1]/2) 
    result = lmfit.minimize(exp_decay_slope, params, args=(x_delays_first, ys_up_first[i::cfg['n_seq']]))
    kp_slopes1.append(result.params['slope'].value)
    if result.params['slope'].stderr is not None: 
        if result.params['slope'].stderr > 0.1e-3: #added this base uncertainty on August 27th 2024
            kp_uncertainty1.append(result.params['slope'].stderr)
        else:
            kp_uncertainty1.append(0.1e-3)
    else:
        kp_uncertainty1.append(20e-3)
        
    params = lmfit.Parameters()
    params.add('bg', value=ys_up_third[8*i+3])
    params.add('slope', value=(ys_up_third[8*i+4]-ys_up_third[8*i+3])/(x_delays_third[4]-x_delays_third[3]))
    params.add('tau', value=x_delays_third[4]/2, min=x_delays_third[3]/2) 
    result = lmfit.minimize(exp_decay_slope, params, args=(x_delays_third, ys_up_third[i::cfg['n_seq']]))
    kp_slopes1.append(result.params['slope'].value)
    if result.params['slope'].stderr is not None: 
        if result.params['slope'].stderr > 0.1e-3: #added this base uncertainty on August 27th 2024
            kp_uncertainty1.append(result.params['slope'].stderr)
        else:
            kp_uncertainty1.append(0.1e-3)
    else:
        kp_uncertainty1.append(20e-3)
#     p_e.append(ys[4*i])
# p_e = np.array(p_e)
# p_e_avg = np.mean(p_e)
        
for i in range(1,int(cfg["n_seq"])):
    p_g.append(ys_down_first[8*i])
    p_g.append(ys_down_third[8*i+3])

p_g = np.array(p_g)
p_g_avg = np.mean(p_g)
for i in range(int(cfg["n_seq"])):
    ys_down_first[8*i] = p_g_avg
    ys_down_third[8*i+3] = p_g_avg

for i in range(int(cfg["n_seq"])):
    params = lmfit.Parameters()
    params.add('bg', value=ys_down_first[8*(i+1)-1])
    params.add('slope', value=(ys_down_first[8*i]-ys_down_first[8*i+1])/(x_delays_first[0]-x_delays_first[1]))
    params.add('tau', value=x_delays_first[-1]/2, min=x_delays_first[1]/2) 
    result = lmfit.minimize(exp_decay_slope, params, args=(x_delays_first, ys_down_first[i::cfg['n_seq']]))
    kp_slopes2.append(result.params['slope'].value)
    if result.params['slope'].stderr is not None: 
        if result.params['slope'].stderr > 0.1e-3: #added this base uncertainty on August 27th 2024
            kp_uncertainty2.append(result.params['slope'].stderr)
        else:
            kp_uncertainty2.append(0.1e-3)
    else:
        kp_uncertainty2.append(20e-3)
        
    params = lmfit.Parameters()
    params.add('bg', value=ys_down_third[8*i+3])
    params.add('slope', value=(ys_down_third[8*i+4]-ys_down_third[8*i+3])/(x_delays_third[4]-x_delays_third[3]))
    params.add('tau', value=x_delays_third[4]/2, min=x_delays_third[3]/2) 
    result = lmfit.minimize(exp_decay_slope, params, args=(x_delays_third, ys_down_third[i::cfg['n_seq']]))
    kp_slopes2.append(result.params['slope'].value)
    if result.params['slope'].stderr is not None: 
        if result.params['slope'].stderr > 0.1e-3: #added this base uncertainty on August 27th 2024
            kp_uncertainty2.append(result.params['slope'].stderr)
        else:
            kp_uncertainty2.append(0.1e-3)
    else:
        kp_uncertainty2.append(20e-3)
#     p_g.append(ys[4*cfg["n_seq"]+4*i])
# p_g = np.array(p_g)
# p_g_avg = np.mean(p_g)
xs = np.linspace(0,11,12)
slopes = np.concatenate((kp_slopes1,kp_slopes2))
slopes_unc = np.concatenate((kp_uncertainty1,kp_uncertainty2))

params = lmfit.Parameters()
params.add('GSum', value=np.max([kp_slopes1[0], kp_slopes2[0]]))
params.add('GDeltaUp', value=kp_slopes2[-1])
params.add('GDeltaDown', value=kp_slopes1[-1])
params.add('Tau', value=xs[-1]/4, max=xs[-1], min=0)
try:
    result = lmfit.minimize(kp_model, params, args=(xs, slopes, p_e_avg, p_g_avg,slopes_unc))
    # lmfit.report_fit(result.params)
    fit_res = -kp_model(result.params, xs, 0, p_e_avg, p_g_avg,1)
    plt.figure()
    plt.errorbar(xs,slopes[:2*cfg["n_seq"]]*1e3,yerr=slopes_unc[:2*cfg["n_seq"]]*1e3,color='blue', linestyle='-')
    plt.errorbar(xs,slopes[2*cfg["n_seq"]:]*1e3,yerr=slopes_unc[2*cfg["n_seq"]:]*1e3,color='red', linestyle='-')
    plt.ylabel('kp')

    plt.plot(xs, fit_res[:2*cfg["n_seq"]]*1e3, 'b--', label = 'Fit, tau = %.01f us +/- %.01f us '%(result.params['Tau'].value*250, result.params['Tau'].stderr*250)) # 2 represents phase pair-wise subtraction, and another 2 for 2 cycles for 1, 40, 150, 330us delays
    plt.plot(xs, fit_res[2*cfg["n_seq"]:]*1e3, 'r--', label = 'Fit, tau = %.01f us +/- %.01f us '%(result.params['Tau'].value*250, result.params['Tau'].stderr*250))
    
    plt.xlabel('GSum = %.03f (P/ms), GDeltaUp = %.03f (P/ms), GDeltaDown = %.03f (P/ms)'%(result.params['GSum'].value*1e3, result.params['GDeltaUp'].value*1e3, result.params['GDeltaDown'].value*1e3))
except:
    print('Fit failed, moving on..')

plt.legend()
plt.show()

date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_TLS_exp.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

QA = np.concatenate([xs,amp, phase, readout_i])
QB = np.array([g_avg, contrast, act_reset_rate])
fn1 = os.path.join(r'C:\_Data', 'datas/%s_TLS_exp.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn1, QA)
fn2 = os.path.join(r'C:\_Data', 'datas/%s_TLS_exp_parameters.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn2)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn2, QB)
#%% Yoko vs TLS experiment
if 1:#2d SSB
    from datetime import datetime
    from single_qubit import cavity_spec            
    
    
    from single_qubit import Qubit_spec_with_active_reset
   
    start_time = datetime.now()

    npts = 1500
    
    QD=np.zeros(npts)
    QE=np.zeros(npts)
    fre_list=[]
    N_VEC=np.arange(10)
        
    fig, axes = plt.subplots(2,1)

    # voltage_list = np.linspace(5.45,4.45,21)
    current_list = np.linspace(1.8240,1.0240,41)

    cav_spec = False
    # voltage_list = [-30000]
    # QD=np.zeros(config['expts'])
    N_VEC = np.arange(len(current_list))
    # N_VEC = np.arange(len(voltage_list)) 


    import mclient
    yoko = mclient.instruments['yoko']

    for N in N_VEC:
        
        expt_cfg={"reps":3000,
                  "center":50, # Mhz 
                  
                  "span":6#Mhz
                #   "center":5000, "span":10000
                , "expts":100
                 }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        
        config['relax_delay'] = 5
   


        fig, axes = plt.subplots(2,1)
        # for ro_gain in np.linspace(3000,8000,1):
        # for ro_gain in [3000]:
        # voltage_list = np.linspace(-30000, 0, 11)
        # voltage_list = [-30000]
        # QD=np.zeros(config['expts'])

        print('N:',N)
        # yoko.set_voltage(voltage_list[N])
        yoko.do_ramp_current(current_list[N])
        # yoko.do_ramp_voltage(voltage_list[N])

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
                readout_cfg['f_res'] = fpts[np.argmax(amps)]
                

        
        
        center = 800
        
        span = 1400

        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 5000,
                  # "probe_length":soccfg.us2cycles(2, gen_ch=2), 
                  "rounds": 6
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//50)
        cfg['qubit_gain'] = int(qubit_cfg['pi_gain'])
        # cfg['qubit_gain'] = 9000
        # cfg['sigma_selective'] = cfg['sigma']*5
        cfg['sigma_selective'] = cfg['sigma']
        cfg['relax_delay'] = 5 #us
        # cfg['ro_gain'] = 2000
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    
        qspec_ge=Qubit_spec_with_active_reset.PulseProbeSpectroscopyProgram(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
        
        # print(config)
        fig, axes = plt.subplots(2,1,)#figsize=(13,13))
        plt.suptitle('qubit spectroscopy')
        #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
        #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
        
        amp = np.abs(avgi[0][1]+1j*avgq[0][1])
        phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][1]+1j*avgq[0][1]), deg=True)
        
        axes[0].plot(expt_pts, amp,'o-', label='amp')
        axes[1].plot(expt_pts, phase,'o-', label='phase')
        # plt.axvline(qubit_cfg["f_ge"]);
        
        fmax = expt_pts[np.argmax(np.abs(avgi[0][1]+1j*avgq[0][1]))]
        # plt.axvline(fmax);
        # print(fmax)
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
save_parameters(cfg, "_Yoko_vs_2D_Qubit_Spectro")  

#%% FT1



from single_qubit import FT1

N = 1
T1_list = []
for irun in range(N):
    
    expt_cfg={ "start":0, "step":.5, "expts":100, "reps": 1,
        "relax_delay":400,"rounds": 5000
        }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    print(config)
    t1p=FT1.FT1Program(soccfg, config)
    
    x_pts, avgi, avgq = t1p.acquire(soc, load_pulses=True, progress=True)
    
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
    # ys=avgi[0][0]
    ys=phase

    
        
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
    plt.plot(T1_list,marker = 'o', label = 'FT1')
    plt.legend()

#%% FT1 with pumping

from single_qubit import FT1_with_FWM_tone

def fit_T1(x, *p):
    ofs, tau, amplitude = p
    est = ofs + amplitude *np.exp(-x/tau)
    return est
 
qubit_T1= []
T1amps = []
T1phases = []
T1projs = []

# times = np.linspace(0,600,121)
part1 = np.arange(0,5,0.05)
part2 = np.arange(5,100,5)
part3 = np.arange(100,400,10)
times = np.concatenate((part1,part2,part3))

expt_cfg={"reps": 1000, "rounds":10,
    "relax_delay":120,
    }
cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
for delay_time in times:
    # expt_cfg={ "start":time, "reps": 1, 'expts':121,
    #     "relax_delay":600,"rounds": 500,
    #     "cav_length": soccfg.us2cycles(time+3, gen_ch=hw_cfg["ro_ch"]),
    #     "sweep_ro":cav_sweep
    #     }
    # cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    cfg["FWM_sigma"] = delay_time/4
    
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    # print(config)
    t1p=FT1_with_FWM_tone.FT1Program(soccfg, cfg)
    
    avgi, avgq = t1p.acquire(soc, load_pulses=True)
    
    phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
    amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    
    T1amps.append(amp) 
    T1phases.append(phase)
    T1projs.append(proj)

    
    # t1p=T1.T1Program(soccfg, config)
    
    # x_pts, avgi, avgq = t1p.acquire(soc, load_pulses=True, progress=True)
    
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
ax0.plot(xs, fit_T1(xs, *pres), label='FT1={:.5g} us'.format(pres[1]))
ax0.set_xlabel('delay (us) ')
ax0.set_ylabel('Amps')
ax0.set_title('FT1 with FWM')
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
fn = os.path.join(r'C:\_Data', 'images/%s_FT1.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

QA = np.concatenate([xs,ys])
fn1 = os.path.join(r'C:\_Data', 'datas/%s_FT1.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn1, QA)
if len(cav_sweep_list) > 2:
    plt.close()

# %% T2
if 1:#T2
    from single_qubit import T2Ramsey
    
    expt_cfg={"start": 0, "step": 0.5,
              "phase_step": soccfg.deg2reg(8*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":100,
              "reps": 1, 
              "rounds":2000
           }
    detuning = (8)/(expt_cfg['step']*100)
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['f_ge'] = 4824.8
    qubit_cfg['f_ge'] = config['f_ge']
    config['relax_delay'] = 1200
    
    print(config)
    
    t2p=T2Ramsey.RamseyProgram(soccfg, config)
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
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


# %% T2 with active reset
if 1:#T2
    from single_qubit import T2_with_active_reset
    
    N = 1
    delta_f_list = []
    start_time = datetime.now()

    
    for i in range(N):
    
        expt_cfg={"start": 0, "step": 1.5,
              "phase_step": soccfg.deg2reg(8*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":100,
              "reps": 1, 
              "rounds":1000
           }
        detuning = (8)/(expt_cfg['step']*100)
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        # config['f_ge'] = 4824.8
        qubit_cfg['f_ge'] = config['f_ge']
        config['relax_delay'] = 10
        
        print(config)
        
        t2p=T2_with_active_reset.RamseyProgram(soccfg, config)
        x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
        phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][1]+1j*avgq[0][1]), deg =True)
        amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][1]+1j*avgq[0][1]))    
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][1]+1j*avgq[0][1] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        # xs=x_pts
        # ys=proj
        ys=avgi[0][1]
    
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
            
            delta_f_list.append(result.params['freq'].value*1e3)
    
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
            
            delta_f_list.append((result.params['freq'].value*1e3 + result.params['freq2'].value*1e3)/2)

            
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
        
        if N > 10:
            time.sleep(300)
        
    if N > 1:
        end_time = datetime.now()
        end_time1 = datetime.now()
        total_time = ((end_time1 - start_time).seconds + (end_time1 - start_time).microseconds*1e-6)/3600
        print('Duration: {}'.format(end_time1 - start_time))  
        
        plt.figure()
        plt.plot(np.linspace(1,N,N)*total_time/N,np.array(delta_f_list))
        plt.xlabel('Time (h)')
        plt.ylabel('Delta_f (kHz)')
        plt.show()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_T2_frequency.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        

# # %% repeat T1 T2 T2echo
# from single_qubit import T1
# from single_qubit import T2Ramsey
# from single_qubit import T2Echo
    
# expt_cfg_T1={ "start":0, "step":3, "expts":150, "reps": 1,
#     "relax_delay":1000,"rounds": 10000
#     }


# expt_cfg_T2={"start": 0, "step": 0.5,
#           "phase_step": soccfg.deg2reg(10*360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
#          "expts":100,
#           "reps": 1, 
#           "rounds":10000
#        }

# detun = 10/expt_cfg_T2['step']/expt_cfg_T2['expts'] * 1e3

# save_proj = np.zeros(expt_cfg_T2['expts'])

# start_time = datetime.now()
# N = 50
# T1_list = []

# save_freq1 =  np.zeros(N)
# save_freq1_err =  np.zeros(N) + 100
# save_freq2 =  np.zeros(N)
# save_freq2_err =  np.zeros(N) + 100
# save_T2 =  np.zeros(N)
# save_T2_err =  np.zeros(N) + 100

# for irun in np.arange(N):
    

#     config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg_T1} #combine configs
    
    
#     # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
#     print(config)
#     t1p=T1.T1Program(soccfg, config)
    
#     x_pts, avgi, avgq = t1p.acquire(soc, load_pulses=True, progress=True)
    
#     phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
#     amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
#     vproj = (e_average - g_average)/np.abs(e_average - g_average)
#     proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
#     proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag

#     def fit_T1(x, *p):
#         ofs, tau, amplitude = p
#         est = ofs + amplitude *np.exp(-x/tau)
#         return est
    
    
#     xs=x_pts
#     ys=phase
    
        
#     params = [ys.mean(),xs[-1]/4, (ys.max()-ys.min())]
#     pres, pcov = sciopt.curve_fit(fit_T1, xs, ys, params)
#     # plt.plot(xs, fit_T1(xs, *pres), label='pi_amp={:.10g} MHz'.format(pres[1]/2))
#     print(pres)
#     plt.legend()   
    
#     fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
#     # plt.subplot(211)
#     # plt.plot(xs, -exp_decay(result.params, xs, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result.params['tau'].value, result.params['tau'].stderr))
#     ax0.legend(loc=0)
#     ax0.plot(xs, ys, "-o",markersize=6)
#     ax0.plot(xs, fit_T1(xs, *pres), label='T1={:.10g} us'.format(pres[1]))
#     ax0.set_xlabel('delay (us) ')
#     ax0.set_ylabel('Amps')
#     ax0.set_title('T1')
#     ax0.legend()


#     # params = [ phase.mean(), xs2[-1]/2, -(phase.max()-phase.min())]
#     # pres, pcov = sciopt.curve_fit(fit_T1, xs2, ys2, params)
#     # print(pres)
#     # plt.legend() 
    
#     # plt.subplot(212)
#     # plt.plot(xs2, -exp_decay(result2.params, xs2, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result2.params['tau'].value, result2.params['tau'].stderr))
#     # plt.legend(loc=0)
#     # plt.plot(xs2, ys2, "-o",markersize=6)
#     # plt.plot(xs, fit_T1(xs2, *pres),label='T1={:.10g} us'.format(pres[1]))
#     # plt.xlabel('delay (us) ')
#     # plt.ylabel('Phase')
#     # plt.show()
#     # plt.legend()
#     ax1.plot(xs, ys -fit_T1(xs, *pres) , marker='s')
    
#     T1_list.append(pres[1])
    
#     date = time.localtime()
#     fn = os.path.join(r'C:\_Data', 'images/%s_T1.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
#     fdir = os.path.split(fn)[0]
#     if not os.path.isdir(fdir):
#         os.makedirs(fdir)
#     kwargs = dict()
#     plt.savefig(fn, **kwargs)
    
#     QA = np.concatenate([xs,amp, phase,proj])
#     fn1 = os.path.join(r'C:\_Data', 'datas/%s_T1.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
#     fdir = os.path.split(fn1)[0]
#     if not os.path.isdir(fdir):
#         os.makedirs(fdir)
#     kwargs = dict()
#     np.savetxt(fn1, QA)
#     if irun > 1:
#         plt.close()
    
#     config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg_T2} #combine configs
#     # config['f_ge'] = 4814.39
#     # qubit_cfg['f_ge'] = config['f_ge']
    
#     print(config)

    
#     t2p=T2Ramsey.RamseyProgram(soccfg, config)
#     x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
#     phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
#     amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))    
#     vproj = (e_average - g_average)/np.abs(e_average - g_average)
#     proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
#     proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
#     # xs=x_pts
#     ys=phase
#     expt_pts=[soccfg.us2cycles(expt_cfg_T2["start"]) + ii*soccfg.us2cycles(expt_cfg_T2["step"]) for ii in range(expt_cfg_T2["expts"])]
#     xs = [soccfg.cycles2us(ii) for ii in expt_pts]
#     xs=np.array(xs)
    
#     save_proj = np.column_stack([save_proj,proj])

#     def t2_fit(params, x, data):
#         '''
#         Exponentially decaying sine fit function: a + b * exp(-c * x) * sin(d * x + e)
    
#         parameters:
#            ofs
#            amp
#            tau
#            freq
#            phi0
#         '''
    
#         sine = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
#         exp = np.exp(-(x / params['tau'].value))
#         est = params['ofs'].value + params['amp'].value * exp * sine
#         return data - est
#     #

#     def double_sin_fit(params, x, data):
#     #    Double exponentially decaying sine
#     #    fit function: of + a1 * exp(-tau1 * x) * sin(f1 * x + phi1) + a2 * exp(-tau2 * x) * cos(f2 * x + phi2)
    
#         exp1 = np.exp(-(x / params['tau'].value))
#         exp2 = np.exp(-(x / params['tau2'].value))
#         sin1 = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
#         sin2 = np.sin(2 * np.pi * x * params['freq2'].value + params['phi2'].value)
#         est = params['ofs'].value + params['amp'].value * exp1 * sin1 + params['amp2'].value * exp2 * sin2
#         return data - est

#     double_freq = True
#     fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
#     ax0.set_title('T2')
#     fig.axes[0].plot(xs, ys, 'ks', ms=3, linestyle='-', markerfacecolor='red')

#     amp0 = (np.max(ys) - np.min(ys)) / 2
#     fftys = np.abs(np.fft.fft(ys - np.average(ys)))
#     fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
#     f0 = np.abs(fftfs[np.argmax(fftys)])
#     print('Delta f estimate: %.03f kHz' % (f0 * 1e6))

#     params = lmfit.Parameters()
#     params.add('ofs', value=np.average(ys))
#     params.add('amp', value=amp0, min=0.001)
#     params.add('tau', value=xs[-1], min=0.01, max=2e5)
#     params.add('freq', value=f0, min=0)
# #    if meas.echotype == ECHO_NONE:
# #
# #        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
# #
# #    elif meas.echotype == ECHO_HAHN:
# #        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
#     if ys[0] < np.average(ys):
#         params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)
#     else:
#         params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Yingying changed phi0 to checking value of first point
#     result = lmfit.minimize(t2_fit, params, args=(xs, ys))
# #    lmfit.report_fit(params)
# #    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
#     lmfit.report_fit(result.params)

#     if double_freq == False:
#         fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value, result.params['freq'].value*1e3))
#         fig.axes[0].legend()
#         fig.axes[0].set_ylabel('Intensity [AU]')
#         fig.axes[0].set_xlabel('Time [us]')
#         fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
#         fig.canvas.draw()

#     if double_freq == True:

#         residues = t2_fit(result.params, xs, ys)
#         amp0 = (np.max(residues) - np.min(residues)) / 2
#         fftys = np.abs(np.fft.fft(residues - np.average(residues)))
#         fftfs = np.fft.fftfreq(len(residues), xs[1]-xs[0])
#         f0 = np.abs(fftfs[np.argmax(fftys)])
#         # print 'Delta f estimate: %.03f kHz' % (f0 * 1e6)

#         params2 = lmfit.Parameters()
#         params2.add('ofs', value=amp0)
#         params2.add('amp', value=amp0, min=0)
#         params2.add('tau', value=xs[-1], min=0.001, max=200000)
#         params2.add('freq', value=f0, min=0)
#         params2.add('phi0', value=np.pi/2.0, min=-1.2*np.pi, max=1.2*np.pi)
#         result = lmfit.minimize(t2_fit, params2, args=(xs, residues))
#         lmfit.report_fit(result.params)
# #        fig.axes[1].plot(xs/1e3, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value/1000, result.params['freq'].value*1e6))
#         fig.axes[1].legend()

#         params3 = lmfit.Parameters()
#         params3.add('ofs', value=params['ofs'].value)
#         params3.add('amp', value=params['amp'].value, min=0, max=params['amp'].value*2)
#         params3.add('tau', value=params['tau'].value, min=0.001, max=200000)
#         params3.add('freq', value=params['freq'].value, min=0)#, max=2e-3)
#         params3.add('phi0', value=params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
#         params3.add('amp2', value=result.params['amp'].value, min=0, max=params['amp'].value*2)
#         # params3.add('tau2', value=result.params['tau'].value, min=0.001, max=200000)
#         params3.add('tau2', expr = 'tau')
#         params3.add('freq2', value=result.params['freq'].value, min=0)#, max=2e-3)
#         params3.add('phi2', value=result.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)

#         result = lmfit.minimize(double_sin_fit, params3, args=(xs,ys))
#         lmfit.report_fit(result.params)
#         text = 'Fit, tau1=%.03f us, df1=%.03f kHz, amp1=%.03f \nFit, tau2=%.03f us, df2=%.03f kHz, amp2=%.03f'%(
#             result.params['tau'].value, result.params['freq'].value*1e3, result.params['amp'].value, 
#             result.params['tau2'].value, result.params['freq2'].value*1e3, result.params['amp2'].value)
#         fig.axes[0].plot(xs, -double_sin_fit(result.params, xs, 0), label=text)
#         fig.axes[0].legend()
#         fig.axes[0].set_ylabel('Intensity [AU]')
#         fig.axes[0].set_xlabel('Time [us]')
#         fig.axes[1].plot(xs, double_sin_fit(result.params, xs, ys), marker='s')
#         fig.canvas.draw()
#        # return params3
#     print((result.params['freq'].value*1e3 + result.params['freq2'].value*1e3)/2)
#     delta_f = abs(result.params['freq'].value*1e3 - result.params['freq2'].value*1e3)
#     print(2/delta_f/4*1e3)
    
#     save_freq1[irun] = result.params['freq'].value + config['f_ge'] - detun/1000
#     save_freq1_err[irun] = result.params['freq'].stderr
#     save_freq2[irun] = result.params['freq2'].value + config['f_ge'] - detun/1000
#     save_freq2_err[irun] = result.params['freq2'].stderr
#     save_T2[irun] = result.params['tau'].value 
#     save_T2_err[irun] = result.params['tau'].stderr
    
    
#     date = time.localtime()
#     fn = os.path.join(r'C:\_Data', 'images/%s_T2.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
#     fdir = os.path.split(fn)[0]
#     if not os.path.isdir(fdir):
#         os.makedirs(fdir)
#     kwargs = dict()
#     plt.savefig(fn, **kwargs)
    
#     QA = np.concatenate([xs,amp, phase,proj])
#     fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
#     fdir = os.path.split(fn1)[0]
#     if not os.path.isdir(fdir):
#         os.makedirs(fdir)
#     kwargs = dict()
#     np.savetxt(fn1, QA)



# %% repeat T1 T2 T2echo
from single_qubit import T1
from single_qubit import T2Ramsey
from single_qubit import T2Echo
    
expt_cfg_T1={ "start":0, "step":6, "expts":100, "reps": 1,
    "relax_delay":1000,"rounds": 2000
    }


expt_cfg_T2={"start": 0, "step": 1,
          "phase_step": soccfg.deg2reg(8*360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
         "expts":100,
          "reps": 1, 
          "rounds":2000
       }

detun = 10/expt_cfg_T2['step']/expt_cfg_T2['expts'] * 1e3

save_proj = np.zeros(expt_cfg_T2['expts'])

start_time = datetime.now()
N = 30
T1_list = []
n_echo = 1
T2e_list = []

save_freq1 =  np.zeros(N)
save_freq1_err =  np.zeros(N) + 100
save_freq2 =  np.zeros(N)
save_freq2_err =  np.zeros(N) + 100
save_T2 =  np.zeros(N)
save_T2_err =  np.zeros(N) + 100

for irun in np.arange(N):
    # time.sleep(30)

    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg_T1} #combine configs
    
    
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    print(config)
    t1p=T1.T1Program(soccfg, config)
    
    x_pts, avgi, avgq = t1p.acquire(soc, load_pulses=True, progress=True)
    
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
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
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
    
    
    
    expt_cfg={"start": 0, "step": 1.2/(n_echo+1) ,"N_echo":n_echo,
              "phase_step": soccfg.deg2reg(6*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":100,
              "reps": 1, "rounds":2000
           }
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['f_ge'] = config['f_ge']
    
    print(config)
    
    t2p=T2Echo.RamseyProgramEcho(soccfg, config)
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
    phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
    amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))  
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    
    ys=proj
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
    
    T2e_list.append(pres[1])

    
    
    # plt.subplot(212)
    ax1.plot(xs, ys - t2_fit(xs, *pres) , "-",markersize=4,label='residual')
    ax1.legend(loc=0)
    ax1.set_xlabel('Delay(us)')
    ax1.set_ylabel('amp')
    plt.show()
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T2E.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2E.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)    
    
    
    
end_time = datetime.now()
run_time = ((end_time-start_time).seconds + (end_time-start_time).microseconds*1e-6)/3600
# run_time = 23.5/60
runs = np.arange(irun+1)/(irun+1) * run_time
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

# pl.figure()
# pl.errorbar(runs, save_freq1[0:N], yerr = save_freq1_err[0:N],fmt = 'o', label = 'fit_freq')
# pl.errorbar(runs, save_freq2[0:N], yerr = save_freq2_err[0:N],fmt = 'o', label = 'fit_freq2')
# pl.legend()
# pl.title('fit T2 freq')
# plt.xlabel('time (h)')
# plt.ylabel('freq (MHz)')


# fn = os.path.join(r'C:\_Data', 'images/%s_T2_fit_freq.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
# fdir = os.path.split(fn)[0]
# if not os.path.isdir(fdir):
#     os.makedirs(fdir)
# kwargs = dict()
# plt.savefig(fn, **kwargs)    
    


pl.figure()
# plt.plot(runs,T1_list,marker = 'o', label = 'T1')
# pl.errorbar(runs, save_T2, yerr = save_T2_err,fmt = 'o', label = 'T2')

plt.plot(np.arange(0,len(T2e_list),1),T1_list[0:len(T2e_list)],marker = 'o', label = 'T1')
# pl.errorbar(np.arange(0,len(T2e_list),1), save_T2[0:len(T2e_list)], yerr = save_T2_err[0:len(T2e_list)],fmt = 'o', label = 'T2')
plt.plot(np.arange(0,len(T2e_list),1),T2e_list,marker = 'o', label = 'T2e')


pl.legend()
pl.title('T1, T2, T2e')
# plt.xlabel('time (h)')
plt.xlabel('times')
plt.ylabel('us')
plt.ylim(0,200)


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
current_list = [0.8,0.082]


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
        x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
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
if 1:#T2
    from single_qubit import T2Echo
    n_echo = 1
    expt_cfg={"start": 0, "step": 1.0/(n_echo) ,"N_echo":n_echo, #setp is changed, denominator had a +1
              "phase_step": soccfg.deg2reg(6*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":100,
              "reps": 1, "rounds":2000,
              "relax_delay":1200
           }
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['f_ge'] = config['f_ge']
    
    print(config)
    
    t2p=T2Echo.RamseyProgramEcho(soccfg, config)
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
    phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
    amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))  
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    
    ys=proj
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

# %% T2 echo with active reset
if 1:#T2
    from single_qubit import T2E_with_active_reset
    n_echo = 1
    expt_cfg={"start": 0, "step": 1.2/(n_echo+1) ,"N_echo":n_echo,
              "phase_step": soccfg.deg2reg(6*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":100,
              "reps": 1, "rounds":2000
           }
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['f_ge'] = config['f_ge']
    config['relax_delay'] = 10
    
    print(config)
    
    t2p=T2E_with_active_reset.RamseyProgramEcho(soccfg, config)
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
    phase = np.angle(np.exp(1j*1)*(avgi[0][1]+1j*avgq[0][1]), deg =True)
    amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][1]+1j*avgq[0][1]))  
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][1]+1j*avgq[0][1] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    
    # ys=amp
    ys=avgi[0][1]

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
    
    
    
#%%



    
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
    
            
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz']) #Qubit
            self.declare_gen(ch=cfg["qubit2_ch"], nqz=cfg['qubit2_ch_nqz']) #Qubit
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
            
            self.sync_all(self.us2cycles(50))
        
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
    config['relax_delay'] = 800
   #config['f_res']=8030.6
    # config['sigma_ef'] =  int(qubit_cfg['sigma']*4)
    # config['f_ef'] = 4465.5
    # config['f_probe'] = config['f_ef']
    
    print(config)
    fit_amps = []
    # prePulse_ge = 1
    # for prePulse_ge in [True]:
    for prePulse_ge in [True,False]:
        config['rounds'] = 10000
        if not prePulse_ge:
            config['rounds'] = 2 * config['rounds']
        rabi=AmplitudeRabiProgram(soccfg, config, prePulse_ge=prePulse_ge, probe='ef')
        # rabi=AmplitudeRabiProgram(soccfg, config, prePulse_ge=True, probe='ef')
        x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True)
            
            
        fig, axes = plt.subplots(2,1,figsize=(7,7))
            
        phase = np.angle((avgi[0][0]+1j*avgq[0][0]), deg =True)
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


#%% Single qubit gate fidelity
if 1: #Qubit spectro
    # from single_qubit import SSR
    from single_qubit import single_qubit_gate_fidelity
    
    # expt_cfg={
    # "reps":20000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
    
    #        }
    
    
    # readout_cfg['ro_gain'] = 4000
    # readout_cfg['ro_length'] = 2000
    # # 
   
    # # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
    # # twpa_pump.do_set_power(sweep_item)
    # # twpa_pump.do_set_frequency(sweep_item2)
    # readout_cfg['f_res'] = 48.1

    
    # # config['ro_gain'] = int(sweep_item2)
    # config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['relax_delay'] = 250
    # if set_thres:
    #     config["ro_phase"] = 0
    # print(config)
    # ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True)
    # di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)
    

    
    # fid, threshold, angle, g_rotate, e_rotate = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0)),
    #                                     title = None)
    #                                     # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
    
    # if len(sweep_list)*len(sweep_list2)>2:                
    #     plt.close('all')

    # if set_thres is False:
    #     g_average = np.average(di0[0]) + 1j * np.average(dq0[0])
    #     e_average = np.average(di0[1]) + 1j * np.average(dq0[1])
    #     print(f'g_average = {np.average(di0[0]) + 1j * np.average(dq0[0])}')
    #     print(f'e_average = {np.average(di0[1]) + 1j * np.average(dq0[1])}')
        
    # else:
    #     g_average = g_rotate
    #     e_average = e_rotate    
    #     print(f'g_average = {g_rotate}')
    #     print(f'e_average = {e_rotate}')
    #     print(f'"ro_phase" : {soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)}')
    # print('g amp :',np.abs(g_rotate))
    # print('fidelity :', fid)
    # print('angle :', angle)
    # print('threshold:',threshold)

    # if set_thres:
    #     readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
    #     readout_cfg["threshold"]=threshold
    # # if len(sweep_list) * len(sweep_list2) > 2:
    # #     plt.close()
        


    
    # g_average = (-1.9571193017523574+15.537373764576131j)
    # e_average = (-1.7233325243637057+15.553079978173812j)
    
    # X is X_pi; Y is Y_pi; I is identity; P is X_pi/2; p is Y_pi/2; N is X_-pi/2; n is Y_-pi/2
    all_xy_gates_old = [
        'II',  # 1
        'XX',  # 2
        'YY',  # 3
        'XY',  # 4
        'YX',  # 5
        'PI',  # 6
        'pI',  # 7
        'Pp',  # 8
        'pP',  # 9
        'PX',  # 10
        'XP',  # 11
        'pY',  # 12
        'Yp',  # 13
        'PY',  # 14
        'pX',  # 15
        'Xp',  # 16
        'YP',  # 17
        'PN',  # 18
        'pn',  # 19 0
        'NP',  # 20 0
        'np'   # 21 0
    ]
    
    all_xy_gates_2_new = [
        'II',  # 1
        'XX',  # 2
        'YY',  # 3
        'XY',  # 4
        'YX',  # 5
        'PI',  # 6
        'pI',  # 7
        'Pp',  # 8
        'pP',  # 9
        'PX',  # 10
        'XP',  # 11
        'pY',  # 12
        'Yp',  # 13
        'PY',  # 14
        'pX',  # 15
        'Xp',  # 16
        'YP',  # 17
        'PN',  # 18
        'pn',  # 19 0
        'NP',  # 20 0
        'np',   # 21 0
        'nn',
        'pp',
        'PP'
    ]
    
    all_xy_gates_3 = [
        'II', 'II',
        'XX', 'XX',
        'YY', 'YY',
        'XY', 'XY',
        'YX', 'YX',
        'PI', 'PI',
        'pI', 'pI',
        'Pp', 'Pp',
        'pP', 'pP',
        'PY', 'PY',
        'pX', 'pX',
        'Xp', 'Xp',
        'YP', 'YP',
        'PX', 'PX',
        'XP', 'XP',
        'Yp', 'Yp',
        'pY', 'pY',
        'XI', 'XI',
        'YI', 'YI',
        'PP', 'PP',
        'pp', 'pp'
    ]
    
    # all_xy_gates_4_testX = [
    #     'X',
    #     'XX',
    #     'XXX',
    #     'XXXX',
    #     'XXXXX',
    #     'XXXXXX',
    #     'XXXXXXX',
    #     'XXXXXXXX',
    #     'XXXXXXXXX',
    #     'XXXXXXXXXX',
    #     'XXXXXXXXXXX',
    # ]
    
    all_xy_gates_5_testY = [
        'Y',
        'YY',
        'YYY',
        'YYYY',
        'YYYYY',
        'YYYYYY',
        'YYYYYYY',
        'YYYYYYYY',
        'YYYYYYYYY',
        'YYYYYYYYYY',
        'YYYYYYYYYYY',
    ]
    
    gate = all_xy_gates_3
    
    expt_cfg={ "gate_type":gate, "reps": 1,
        "relax_delay":1200,"rounds": 2000
        }
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    print(cfg)
    sqf = single_qubit_gate_fidelity.SinglequbitgatefidelityProgram(soccfg, cfg)
    avgi, avgq = sqf.acquire(soc, load_pulses=True,progress=True)

    phase = np.angle(np.exp(1j*1)*(avgi[0]+1j*avgq[0]), deg =True)
    amp = np.abs(np.exp(1j*1)*(avgi[0]+1j*avgq[0]))
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0]+1j*avgq[0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag

    plt.figure()
    plt.plot(np.linspace(1,len(gate),len(gate)),proj)
    
    plt.show()
    # for i in range(len(gate)):
        
    all_xy_avgi = avgi[0]
    all_xy_avgq = avgq[0]


    avgi[0] = all_xy_avgi
    avgq[0] = all_xy_avgq
    plt.figure()
    # plt.plot(np.linspace(1,len(gate),len(gate)),avgi[0],label='Experiment')
    # g_avg = -1.23
    # e_avg = 2.65
    g_avg = e_average
    e_avg = g_average
    half_avg = (g_avg+e_avg)/2
    # theory = np.array([g_avg,g_avg,g_avg,g_avg,g_avg,half_avg,half_avg,half_avg,half_avg,half_avg,half_avg,half_avg
    #           ,half_avg,half_avg,half_avg,half_avg,half_avg,g_avg,g_avg,g_avg,g_avg,e_avg,e_avg,e_avg]) # For all_xy_gates_2_new 
    theory = []
    for i in range(10):
        theory.append(g_avg)
    for i in range(24):
        theory.append(half_avg)
    for i in range(8):
        theory.append(e_avg)
    theory = np.array(theory)

    plt.plot(np.linspace(1,len(gate),len(gate)),(avgi[0]-g_avg)/(e_avg-g_avg),label='Experiment')
    plt.plot(np.linspace(1,len(gate),len(gate)),(theory-g_avg)/(e_avg-g_avg),label='Theoratical')
    plt.xlabel('Sequence number')
    plt.ylabel('Qubit population')
    plt.legend()
    plt.show()
        
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_Single_qubit_gate_fid_fluxonium.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.array(gate)
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_gate_fid_gate_fluxonium.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA, fmt="%s")
    
    QA = np.concatenate([amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_gate_fid_fluxonium.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    
#%% Single qubit gate fidelity with active reset
if 1: #Qubit spectro
    # from single_qubit import SSR
    from single_qubit import single_qubit_gate_fidelity_with_active_reset
    from single_qubit import SSR

    # set_thres = False
    set_thres = True
    expt_cfg={
    "reps":15000, "expts":1, "start": 0, "step": qubit_cfg["pi_gain"],
    
           }
    
    # readout_cfg['ro_gain'] = 20000
    # readout_cfg['ro_gain'] = int(sweep_item)
    # readout_cfg['ro_length'] = 1720
    # readout_cfg['ro_adc_length'] = readout_cfg['ro_length']*(20/30)
    # 
   
    # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
    # twpa_pump.do_set_power(sweep_item)
    # twpa_pump.do_set_frequency(sweep_item2)
    # readout_cfg['f_res'] = sweep_item2
    # readout_cfg['f_res'] = 52

    
    # config['pi_gain'] =0
    config={**hw_cfg,**readout_cfg,**qubit_cfg, **expt_cfg} #combine configs
    # config['f_ge'] = config['f_ef']
    config['relax_delay'] = 100
    # config['sigma_cav'] = 300
    # config['pi_gain_cav'] = 30000
    # config['f_01'] = 3036.72
    # config["ro_phase"] = soccfg.deg2reg(-45*180/np.pi, gen_ch=0)
    if set_thres:
        config["ro_phase"] = 0
    print(config)
    ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True)
    di0, dq0= ssp.acquire(soc, load_pulses=True,progress=True)

    

    if len(sweep_list2)>2 or len(sweep_list)>2:
        title = f'sweep 1 = {sweep_item}, sweep 2 = {sweep_item2}'
    else:
        title = None   
    
    threshold, angle, g_rotate, mean1, mean2 = hist_g_TLS(data=[di0[0], dq0[0]],  plot=True, ran=np.max(abs(di0)),
                                        title = title, set_thres = set_thres)
                                        # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
    
    # Q = g_rotate.imag
    # phase1 = np.angle(np.exp(1j*np.pi/2)*(mean1+1j*Q), deg=True)
    # phase2 = np.angle(np.exp(1j*np.pi/2)*(mean2+1j*Q), deg=True)
    # if phase1 < phase2: # If 
    #     angle = angle + np.pi
    #     threshold = -threshold
    #     contrast_TLS = - mean1 + mean2
    #     g_TLS = - mean2
        
    # else:
    #     # contrast_TLS = mean2 - mean1
    #     # g_TLS = mean1 #02/10/2025 10:40pm
    #     # angle = angle + np.pi
    #     # threshold = -threshold
    #     angle = angle + np.pi
    #     threshold = -threshold
    #     contrast_TLS = - mean1 + mean2
    #     g_TLS = - mean1
        
    # if phase1 < phase2: # If 
    #     angle = angle + np.pi
    #     threshold = -threshold
    #     contrast_TLS = - mean1 + mean2
    #     g_TLS = - mean2
        
    # else:
    #     # contrast_TLS = mean2 - mean1
    #     # g_TLS = mean1 #02/10/2025 10:40pm
    #     # angle = angle + np.pi
    #     # threshold = -threshold
    #     angle = angle + np.pi
    #     threshold = -threshold
    #     contrast_TLS = - mean1 + mean2
    #     g_TLS = - mean1
    
    contrast_TLS = - mean1 + mean2
    g_TLS = mean1
        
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
    # F_list.append(fid)
    # gamp_list.append(np.abs(g_rotate))

    if set_thres:
        readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
        readout_cfg["threshold"]=threshold
        qubit_cfg["reset_threshold"]=int(readout_cfg["threshold"]*readout_cfg["ro_length"])
    
    # X is X_pi; Y is Y_pi; I is identity; P is X_pi/2; p is Y_pi/2; N is X_-pi/2; n is Y_-pi/2
    all_xy_gates_old = [
        'II',  # 1
        'XX',  # 2
        'YY',  # 3
        'XY',  # 4
        'YX',  # 5
        'PI',  # 6
        'pI',  # 7
        'Pp',  # 8
        'pP',  # 9
        'PX',  # 10
        'XP',  # 11
        'pY',  # 12
        'Yp',  # 13
        'PY',  # 14
        'pX',  # 15
        'Xp',  # 16
        'YP',  # 17
        'PN',  # 18
        'pn',  # 19 0
        'NP',  # 20 0
        'np'   # 21 0
    ]
    
    all_xy_gates_2_new = [
        'II',  # 1
        'XX',  # 2
        'YY',  # 3
        'XY',  # 4
        'YX',  # 5
        'PI',  # 6
        'pI',  # 7
        'Pp',  # 8
        'pP',  # 9
        'PX',  # 10
        'XP',  # 11
        'pY',  # 12
        'Yp',  # 13
        'PY',  # 14
        'pX',  # 15
        'Xp',  # 16
        'YP',  # 17
        'PN',  # 18
        'pn',  # 19 0
        'NP',  # 20 0
        'np',   # 21 0
        'nn',
        'pp',
        'PP'
    ]
    
    all_xy_gates_3 = [
        'II', 'II',
        'XX', 'XX',
        'YY', 'YY',
        'XY', 'XY',
        'YX', 'YX',
        'PI', 'PI',
        'pI', 'pI',
        'Pp', 'Pp',
        'pP', 'pP',
        'PY', 'PY',
        'pX', 'pX',
        'Xp', 'Xp',
        'YP', 'YP',
        'PX', 'PX',
        'XP', 'XP',
        'Yp', 'Yp',
        'pY', 'pY',
        'XI', 'XI',
        'YI', 'YI',
        'PP', 'PP',
        'pp', 'pp'
    ]
    
    # all_xy_gates_4_testX = [
    #     'X',
    #     'XX',
    #     'XXX',
    #     'XXXX',
    #     'XXXXX',
    #     'XXXXXX',
    #     'XXXXXXX',
    #     'XXXXXXXX',
    #     'XXXXXXXXX',
    #     'XXXXXXXXXX',
    #     'XXXXXXXXXXX',
    # ]
    
    all_xy_gates_5_testY = [
        'Y',
        'YY',
        'YYY',
        'YYYY',
        'YYYYY',
        'YYYYYY',
        'YYYYYYY',
        'YYYYYYYY',
        'YYYYYYYYY',
        'YYYYYYYYYY',
        'YYYYYYYYYYY',
    ]
    
    all_xy_gates_6_testp = [
        'p','p',
        'pp','pp',
        'ppp','ppp',
        'pppp','pppp',
        'ppppp','ppppp',
        'pppppp','pppppp',
        'ppppppp','ppppppp',
        'pppppppp','pppppppp',
        'ppppppppp','ppppppppp',
        'pppppppppp','pppppppppp',
        'ppppppppppp','ppppppppppp'
    ]
    
    gate = all_xy_gates_3
    # gate = all_xy_gates_5_testY
    # gate = all_xy_gates_6_testp

    
    expt_cfg={ "gate_type":gate, "reps": 1,
        "relax_delay":200,"rounds": 1000
        }
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    print(cfg)
    sqf = single_qubit_gate_fidelity_with_active_reset.SinglequbitgatefidelityProgram(soccfg, cfg)
    avgi, avgq = sqf.acquire(soc, load_pulses=True,progress=True)

    phase = np.angle(np.exp(1j*1)*(avgi[0]+1j*avgq[0]), deg =True)
    amp = np.abs(np.exp(1j*1)*(avgi[0]+1j*avgq[0]))
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0]+1j*avgq[0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag

    # plt.figure()
    # plt.plot(np.linspace(1,len(gate),len(gate)),proj)
    
    # plt.show()
    # for i in range(len(gate)):
        
    # all_xy_avgi = avgi[0][1]
    # all_xy_avgq = avgq[0][1]


    # avgi[0] = all_xy_avgi
    # avgq[0] = all_xy_avgq
    plt.figure()
    # plt.plot(np.linspace(1,len(gate),len(gate)),avgi[0],label='Experiment')
    # g_avg = -1.23
    # e_avg = 2.65
    g_avg = g_TLS
    e_avg = g_TLS+contrast_TLS
    half_avg = (g_avg+e_avg)/2
    # theory = np.array([g_avg,g_avg,g_avg,g_avg,g_avg,half_avg,half_avg,half_avg,half_avg,half_avg,half_avg,half_avg
    #           ,half_avg,half_avg,half_avg,half_avg,half_avg,g_avg,g_avg,g_avg,g_avg,e_avg,e_avg,e_avg]) # For all_xy_gates_2_new 
    theory = []
    for i in range(10):
        theory.append(g_avg)
    for i in range(24):
        theory.append(half_avg)
    for i in range(8):
        theory.append(e_avg)
    theory = np.array(theory)

    plt.plot(np.linspace(1,len(gate),len(gate)),(avgi[0][1::2]-g_avg)/(e_avg-g_avg),marker='o',markersize=3,label='Experiment')
    plt.plot(np.linspace(1,len(gate),len(gate)),(theory-g_avg)/(e_avg-g_avg),label='Theoratical')
    plt.xlabel('Sequence number')
    plt.ylabel('Qubit population')
    plt.legend()
    plt.show()
        
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_Single_qubit_gate_fid_fluxonium.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.array(gate)
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_gate_fid_gate_fluxonium.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA, fmt="%s")
    
    QA = np.concatenate([amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_gate_fid_fluxonium.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)


#%% Single qubit gate fidelity with active reset and ZZ cancellation
if 1: #Qubit spectro
    # from single_qubit import SSR
    from single_qubit import single_qubit_gate_fidelity_with_active_reset
    from single_qubit import SSR

    # set_thres = False
    set_thres = True
    expt_cfg={
    "reps":15000, "expts":1, "start": 0, "step": qubit_cfg["pi_gain"],
           }
    
    # readout_cfg['ro_gain'] = 8000
    # readout_cfg['ro_gain'] = int(sweep_item)
    # readout_cfg['ro_length'] = 1720
    # readout_cfg['ro_adc_length'] = readout_cfg['ro_length']*(20/30)
    # 
   
    # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
    # twpa_pump.do_set_power(sweep_item)
    # twpa_pump.do_set_frequency(sweep_item2)
    # readout_cfg['f_res'] = sweep_item2
    # readout_cfg['f_res'] = 52

    
    # config['pi_gain'] =0
    config={**hw_cfg,**readout_cfg,**qubit_cfg, **expt_cfg} #combine configs
    # config['f_ge'] = config['f_ef']
    config['relax_delay'] = 100
    # config['sigma_cav'] = 300
    # config['pi_gain_cav'] = 30000
    # config['f_01'] = 3036.72
    # config["ro_phase"] = soccfg.deg2reg(-45*180/np.pi, gen_ch=0)
    if set_thres:
        config["ro_phase"] = 0
    print(config)
    ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True)
    di0, dq0= ssp.acquire(soc, load_pulses=True,progress=True)

    

    if len(sweep_list2)>2 or len(sweep_list)>2:
        title = f'sweep 1 = {sweep_item}, sweep 2 = {sweep_item2}'
    else:
        title = None   
    
    threshold, angle, g_rotate, mean1, mean2 = hist_g_TLS(data=[di0[0], dq0[0]],  plot=True, ran=np.max(abs(di0)),
                                        title = title, set_thres = set_thres)
                                        # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
    
    Q = g_rotate.imag
    phase1 = np.angle(np.exp(1j*np.pi/2)*(mean1+1j*Q), deg=True)
    phase2 = np.angle(np.exp(1j*np.pi/2)*(mean2+1j*Q), deg=True)
    # if phase1 < phase2: # If 
    #     angle = angle + np.pi
    #     threshold = -threshold
    #     contrast_TLS = - mean1 + mean2
    #     g_TLS = - mean2
        
    # else:
    #     # contrast_TLS = mean2 - mean1
    #     # g_TLS = mean1 #02/10/2025 10:40pm
    #     # angle = angle + np.pi
    #     # threshold = -threshold
    #     angle = angle + np.pi
    #     threshold = -threshold
    #     contrast_TLS = - mean1 + mean2
    #     g_TLS = - mean1
        
    if phase1 < phase2: # If 
        angle = angle + np.pi
        threshold = -threshold
        contrast_TLS = - mean1 + mean2
        g_TLS = - mean1
        
    else:
        # contrast_TLS = mean2 - mean1
        # g_TLS = mean1 #02/10/2025 10:40pm
        # angle = angle + np.pi
        # threshold = -threshold
        angle = angle + np.pi
        threshold = -threshold
        contrast_TLS = - mean1 + mean2
        g_TLS = - mean2
        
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
    # F_list.append(fid)
    gamp_list.append(np.abs(g_rotate))

    if set_thres:
        readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
        readout_cfg["threshold"]=threshold
        qubit_cfg["reset_threshold"]=int(readout_cfg["threshold"]*readout_cfg["ro_length"])
    
    # X is X_pi; Y is Y_pi; I is identity; P is X_pi/2; p is Y_pi/2; N is X_-pi/2; n is Y_-pi/2
    all_xy_gates_old = [
        'II',  # 1
        'XX',  # 2
        'YY',  # 3
        'XY',  # 4
        'YX',  # 5
        'PI',  # 6
        'pI',  # 7
        'Pp',  # 8
        'pP',  # 9
        'PX',  # 10
        'XP',  # 11
        'pY',  # 12
        'Yp',  # 13
        'PY',  # 14
        'pX',  # 15
        'Xp',  # 16
        'YP',  # 17
        'PN',  # 18
        'pn',  # 19 0
        'NP',  # 20 0
        'np'   # 21 0
    ]
    
    all_xy_gates_2_new = [
        'II',  # 1
        'XX',  # 2
        'YY',  # 3
        'XY',  # 4
        'YX',  # 5
        'PI',  # 6
        'pI',  # 7
        'Pp',  # 8
        'pP',  # 9
        'PX',  # 10
        'XP',  # 11
        'pY',  # 12
        'Yp',  # 13
        'PY',  # 14
        'pX',  # 15
        'Xp',  # 16
        'YP',  # 17
        'PN',  # 18
        'pn',  # 19 0
        'NP',  # 20 0
        'np',   # 21 0
        'nn',
        'pp',
        'PP'
    ]
    
    all_xy_gates_3 = [
        'II', 'II',
        'XX', 'XX',
        'YY', 'YY',
        'XY', 'XY',
        'YX', 'YX',
        'PI', 'PI',
        'pI', 'pI',
        'Pp', 'Pp',
        'pP', 'pP',
        'PY', 'PY',
        'pX', 'pX',
        'Xp', 'Xp',
        'YP', 'YP',
        'PX', 'PX',
        'XP', 'XP',
        'Yp', 'Yp',
        'pY', 'pY',
        'XI', 'XI',
        'YI', 'YI',
        'PP', 'PP',
        'pp', 'pp'
    ]
    
    # all_xy_gates_4_testX = [
    #     'X',
    #     'XX',
    #     'XXX',
    #     'XXXX',
    #     'XXXXX',
    #     'XXXXXX',
    #     'XXXXXXX',
    #     'XXXXXXXX',
    #     'XXXXXXXXX',
    #     'XXXXXXXXXX',
    #     'XXXXXXXXXXX',
    # ]
    
    all_xy_gates_5_testY = [
        'Y',
        'YY',
        'YYY',
        'YYYY',
        'YYYYY',
        'YYYYYY',
        'YYYYYYY',
        'YYYYYYYY',
        'YYYYYYYYY',
        'YYYYYYYYYY',
        'YYYYYYYYYYY',
    ]
    
    gate = all_xy_gates_3
    # gate = all_xy_gates_5_testY

    
    expt_cfg={ "gate_type":gate, "reps": 1,
        "relax_delay":20,"rounds": 10000
        }
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    print(cfg)
    sqf = single_qubit_gate_fidelity_with_active_reset.SinglequbitgatefidelityProgram(soccfg, cfg)
    avgi, avgq = sqf.acquire(soc, load_pulses=True,progress=True)

    phase = np.angle(np.exp(1j*1)*(avgi[0]+1j*avgq[0]), deg =True)
    amp = np.abs(np.exp(1j*1)*(avgi[0]+1j*avgq[0]))
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0]+1j*avgq[0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag

    # plt.figure()
    # plt.plot(np.linspace(1,len(gate),len(gate)),proj)
    
    # plt.show()
    # for i in range(len(gate)):
        
    all_xy_avgi = avgi[0][1::2]
    all_xy_avgq = avgq[0][1::2]


    # avgi[0] = all_xy_avgi
    # avgq[0] = all_xy_avgq
    plt.figure()
    # plt.plot(np.linspace(1,len(gate),len(gate)),avgi[0],label='Experiment')
    # g_avg = -1.23
    # e_avg = 2.65
    g_avg = g_TLS
    e_avg = g_TLS+contrast_TLS
    half_avg = (g_avg+e_avg)/2
    # theory = np.array([g_avg,g_avg,g_avg,g_avg,g_avg,half_avg,half_avg,half_avg,half_avg,half_avg,half_avg,half_avg
    #           ,half_avg,half_avg,half_avg,half_avg,half_avg,g_avg,g_avg,g_avg,g_avg,e_avg,e_avg,e_avg]) # For all_xy_gates_2_new 
    theory = []
    for i in range(10):
        theory.append(g_avg)
    for i in range(24):
        theory.append(half_avg)
    for i in range(8):
        theory.append(e_avg)
    theory = np.array(theory)

    plt.plot(np.linspace(1,len(gate),len(gate)),(avgi[0][1::2]-g_avg)/(e_avg-g_avg),marker='o',markersize=3,label='Experiment')
    plt.plot(np.linspace(1,len(gate),len(gate)),(theory-g_avg)/(e_avg-g_avg),label='Theoratical')
    plt.xlabel('Sequence number')
    plt.ylabel('Qubit population')
    plt.legend()
    plt.show()
        
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_Single_qubit_gate_fid_fluxonium.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.array(gate)
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_gate_fid_gate_fluxonium.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA, fmt="%s")
    
    QA = np.concatenate([amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_gate_fid_fluxonium.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)


#%% Single qubit Randomized benchmarking without joint readout
if 1: 
    from single_qubit import single_qubit_RB_wo_joint_readout
    from single_qubit import Power_Rabi
    from single_qubit import Active_Reset_Power_Rabi

    
    c1_table = np.array([
        0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
        1, 1, 0, 3, 2, 6, 7, 4, 5, 11, 10, 9, 8, 13, 12, 18, 19, 22, 23, 14, 15, 21, 20, 16, 17,
        2, 2, 3, 0, 1, 7, 6, 5, 4, 10, 11, 8, 9, 20, 21, 15, 14, 23, 22, 19, 18, 12, 13, 17, 16,
        3, 3, 2, 1, 0, 5, 4, 7, 6, 9, 8, 11, 10, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 23, 22,
        4, 4, 7, 5, 6, 11, 8, 9, 10, 2, 3, 1, 0, 22, 17, 21, 12, 14, 18, 13, 20, 23, 16, 15, 19,
        5, 5, 6, 4, 7, 10, 9, 8, 11, 1, 0, 2, 3, 23, 16, 12, 21, 19, 15, 20, 13, 22, 17, 18, 14,
        6, 6, 5, 7, 4, 8, 11, 10, 9, 3, 2, 0, 1, 16, 23, 20, 13, 18, 14, 12, 21, 17, 22, 19, 15,
        7, 7, 4, 6, 5, 9, 10, 11, 8, 0, 1, 3, 2, 17, 22, 13, 20, 15, 19, 21, 12, 16, 23, 14, 18,
        8, 8, 9, 11, 10, 1, 3, 2, 0, 7, 4, 5, 6, 19, 14, 22, 16, 20, 12, 23, 17, 15, 18, 13, 21,
        9, 9, 8, 10, 11, 2, 0, 1, 3, 6, 5, 4, 7, 14, 19, 23, 17, 13, 21, 22, 16, 18, 15, 20, 12,
        10, 10, 11, 9, 8, 3, 1, 0, 2, 4, 7, 6, 5, 18, 15, 17, 23, 12, 20, 16, 22, 14, 19, 21, 13,
        11, 11, 10, 8, 9, 0, 2, 3, 1, 5, 6, 7, 4, 15, 18, 16, 22, 21, 13, 17, 23, 19, 14, 12, 20,
        12, 12, 13, 21, 20, 18, 19, 14, 15, 22, 17, 23, 16, 1, 0, 4, 5, 8, 10, 6, 7, 2, 3, 11, 9,
        13, 13, 12, 20, 21, 14, 15, 18, 19, 16, 23, 17, 22, 0, 1, 6, 7, 11, 9, 4, 5, 3, 2, 8, 10,
        14, 14, 19, 15, 18, 22, 16, 23, 17, 20, 21, 12, 13, 8, 9, 2, 0, 6, 4, 1, 3, 10, 11, 7, 5,
        15, 15, 18, 14, 19, 17, 23, 16, 22, 12, 13, 20, 21, 10, 11, 0, 2, 5, 7, 3, 1, 8, 9, 4, 6,
        16, 16, 23, 22, 17, 12, 21, 20, 13, 19, 14, 15, 18, 5, 6, 8, 11, 3, 0, 10, 9, 7, 4, 1, 2,
        17, 17, 22, 23, 16, 21, 12, 13, 20, 14, 19, 18, 15, 4, 7, 9, 10, 0, 3, 11, 8, 6, 5, 2, 1,
        18, 18, 15, 19, 14, 16, 22, 17, 23, 21, 20, 13, 12, 11, 10, 3, 1, 4, 6, 0, 2, 9, 8, 5, 7,
        19, 19, 14, 18, 15, 23, 17, 22, 16, 13, 12, 21, 20, 9, 8, 1, 3, 7, 5, 2, 0, 11, 10, 6, 4,
        20, 20, 21, 13, 12, 19, 18, 15, 14, 17, 22, 16, 23, 3, 2, 7, 6, 10, 8, 5, 4, 0, 1, 9, 11,
        21, 21, 20, 12, 13, 15, 14, 19, 18, 23, 16, 22, 17, 2, 3, 5, 4, 9, 11, 7, 6, 1, 0, 10, 8,
        22, 22, 17, 16, 23, 13, 20, 21, 12, 15, 18, 19, 14, 7, 4, 11, 8, 2, 1, 9, 10, 5, 6, 0, 3,
        23, 23, 16, 17, 22, 20, 13, 12, 21, 18, 15, 14, 19, 6, 5, 10, 9, 1, 2, 8, 11, 4, 7, 3, 0
    ]).reshape(24, 25)[:, 1:]
    
    # inv_gate_map = np.array([0,1,2,3,7,6,5,4,11,10,9,8,13,12,15,14,17,16,19,18,21,20,23,22])
    inv_gate_map = np.array([0,1,2,3,7,6,5,4,11,10,9,8,13,12,15,14,17,16,19,18,21,20,23,22])

    n_seq_per_readout = 8
    readout_num = 9
    rep_num = 50
    stark_shift_tone = False
    use_active_reset = True
    g_avg_list = []
    e_avg_list = []
    ys_list = []
    
    def gate_fidelity(params,seq_num,data):
        result = params['fidelity']**(seq_num)
        return data-result
    def updated_gate_fidelity(params,seq_num,data):
        result = params['A']*params['fidelity']**(seq_num)+0.5
        return data-result
    
    for repeat_num in range(rep_num):
        print('Random sequence number %d'%(repeat_num))

        expt_cfg={
                "start":0, "step":qubit_cfg['pi_gain'], "expts":2, "reps": 1, 
                "rounds":2000
               }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        # config['qubit_ch'] = config['qubit2_ch']
        # config['sigma'] = soccfg.us2cycles(0.02, gen_ch=config['qubit_ch'])
        # config['ro_gain'] = config['ro_gain']
        config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
        config['ar_delay'] = 3
        # config['f_res'] = 8030.6
        config['relax_delay'] = 50
        print(config)
        rabi=Active_Reset_Power_Rabi.AmplitudeRabiProgram(soccfg, config)
        x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True)
        g_avg = avgi[0][1][0]
        e_avg = avgi[0][1][1]
        g_avg_list.append(g_avg)
        e_avg_list.append(e_avg)
        
        seq = []
        inv_seq = []
        for i in range(int(readout_num*n_seq_per_readout)):
            seq.append(np.random.randint(24))
            # seq.append(3)

        gate_temp = 0
        for j in range(len(seq)):
            gate_temp = c1_table[gate_temp][seq[j]]
            inv_gates = int(np.where(c1_table[gate_temp,:] == 0)[0][0])
            # inv_seq.append(int(inv_gate_map[gate_temp]))
            inv_seq.append(int(inv_gates))
            
        for i in range(len(seq)):
            # for j in range(len(seq[i])):
            if seq[i] == 0:
                seq[i] = 'I'
            if seq[i] == 1:
                seq[i] = 'X'
            if seq[i] == 2:
                seq[i] = 'Y'
            if seq[i] == 3:
                seq[i] = 'YX'
            if seq[i] == 4:
                seq[i] = 'Pp'
            if seq[i] == 5:
                seq[i] = 'Pn'
            if seq[i] == 6:
                seq[i] = 'Np'
            if seq[i] == 7:
                seq[i] = 'Nn'
            if seq[i] == 8:
                seq[i] = 'pP'
            if seq[i] == 9:
                seq[i] = 'pN'
            if seq[i] == 10:
                seq[i] = 'nP'
            if seq[i] == 11:
                seq[i] = 'nN'
            if seq[i] == 12:
                seq[i] = 'P'
            if seq[i] == 13:
                seq[i] = 'N'
            if seq[i] == 14:
                seq[i] = 'p'
            if seq[i] == 15:
                seq[i] = 'n'
            if seq[i] == 16:
                seq[i] = 'NpP'
            if seq[i] == 17:
                seq[i] = 'NnP'
            if seq[i] == 18:
                seq[i] = 'Xp'
            if seq[i] == 19:
                seq[i] = 'Xn'
            if seq[i] == 20:
                seq[i] = 'YP'
            if seq[i] == 21:
                seq[i] = 'YN'
            if seq[i] == 22:
                seq[i] = 'PpP'
            if seq[i] == 23:
                seq[i] = 'NpN'
    
        for i in range(len(inv_seq)):
            # for j in range(len(inv_seq[i])):
            if inv_seq[i] == 0:
                inv_seq[i] = 'I'
            if inv_seq[i] == 1:
                inv_seq[i] = 'X'
            if inv_seq[i] == 2:
                inv_seq[i] = 'Y'
            if inv_seq[i] == 3:
                inv_seq[i] = 'YX'
            if inv_seq[i] == 4:
                inv_seq[i] = 'Pp'
            if inv_seq[i] == 5:
                inv_seq[i] = 'Pn'
            if inv_seq[i] == 6:
                inv_seq[i] = 'Np'
            if inv_seq[i] == 7:
                inv_seq[i] = 'Nn'
            if inv_seq[i] == 8:
                inv_seq[i] = 'pP'
            if inv_seq[i] == 9:
                inv_seq[i] = 'pN'
            if inv_seq[i] == 10:
                inv_seq[i] = 'nP'
            if inv_seq[i] == 11:
                inv_seq[i] = 'nN'
            if inv_seq[i] == 12:
                inv_seq[i] = 'P'
            if inv_seq[i] == 13:
                inv_seq[i] = 'N'
            if inv_seq[i] == 14:
                inv_seq[i] = 'p'
            if inv_seq[i] == 15:
                inv_seq[i] = 'n'
            if inv_seq[i] == 16:
                inv_seq[i] = 'NpP'
            if inv_seq[i] == 17:
                inv_seq[i] = 'NnP'
            if inv_seq[i] == 18:
                inv_seq[i] = 'Xp'
            if inv_seq[i] == 19:
                inv_seq[i] = 'Xn'
            if inv_seq[i] == 20:
                inv_seq[i] = 'YP'
            if inv_seq[i] == 21:
                inv_seq[i] = 'YN'
            if inv_seq[i] == 22:
                inv_seq[i] = 'PpP'
            if inv_seq[i] == 23:
                inv_seq[i] = 'NpN'
                    
        gate = np.array(seq)
        inv_seq = np.array(inv_seq)
        
        expt_cfg={ "gate_type":gate, "reps": 1, "n_seq_per_readout": n_seq_per_readout,
                  "readout_num":readout_num, "stark_shift_tone":stark_shift_tone, "use_active_reset":use_active_reset,
                  "inv_gate":inv_seq, "relax_delay":800, "rounds": 2000
                  }
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
        print(cfg)
        sqf = single_qubit_RB_wo_joint_readout.SinglequbitgatefidelityProgram(soccfg, cfg)
        avgi, avgq = sqf.acquire(soc, load_pulses=True,progress=True)
        
        if use_active_reset:
    
            phase = np.angle(np.exp(1j*1)*(avgi[0][1::2]+1j*avgq[0][1::2]), deg =True)
            amp = np.abs(np.exp(1j*1)*(avgi[0][1::2]+1j*avgq[0][1::2]))
            vproj = (e_average - g_average)/np.abs(e_average - g_average)
            proj_v = avgi[0][1::2]+1j*avgq[0][1::2] - g_average
            proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
            plt.figure()
            xs = np.linspace(n_seq_per_readout-1,len(gate)-1,readout_num)
            ys = 1-(avgi[0][1::2]-g_avg)/(e_avg-g_avg)
            plt.plot(xs,avgi[0][1::2])
            
            plt.show()
            
        else:
            phase = np.angle(np.exp(1j*1)*(avgi[0]+1j*avgq[0]), deg =True)
            amp = np.abs(np.exp(1j*1)*(avgi[0]+1j*avgq[0]))
            vproj = (e_average - g_average)/np.abs(e_average - g_average)
            proj_v = avgi[0]+1j*avgq[0] - g_average
            proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
            # plt.figure()
            xs = np.linspace(n_seq_per_readout-1,len(gate)-1,readout_num)
            ys = 1-(avgi[0]-g_avg)/(e_avg-g_avg)
        # for i in range(len(gate)):

        params = lmfit.Parameters()
        params.add('fidelity', value=0.95)
        params.add('A', value=0.45)

        result = lmfit.minimize(updated_gate_fidelity, params, args=(xs, ys))

        lmfit.report_fit(result.params)
            
        plt.figure()
        plt.plot(xs,ys,label="Experiment")
        plt.plot(xs,-updated_gate_fidelity(result.params,xs,0),label='Fit, gate fidelity=%.2f'%((1+result.params['fidelity'].value)/2*100))
        plt.xlabel('Cliford gate number')
        plt.ylabel('Probability in |0>')
        plt.legend()
        plt.show()
        
        ys_list.append(ys)
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_Single_qubit_RB_one_seq.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.array(gate)
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_RB_one_seq.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA, fmt="%s")
        
        QA = np.concatenate([xs,ys])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_RB_one_seq.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA, fmt="%s")

    print()
    print('Final result')
    # xs = np.linspace(7,79,9)
    ys_avg = []
    for i in range(len(ys_list[0])):
        ys_temp = 0
        for j in range(len(ys_list)):
            ys_temp = ys_temp + ys_list[j][i]/len(ys_list)
        ys_avg.append(ys_temp)
    ys_avg = np.array(ys_avg)
    params = lmfit.Parameters()
    params.add('fidelity', value=0.95)
    params.add('A', value=0.45)
    result = lmfit.minimize(updated_gate_fidelity, params, args=(xs, ys_avg))

    lmfit.report_fit(result.params)
    plt.figure('RB sequence result')
    plt.plot(xs,ys_avg,label="Experiment")
    plt.plot(xs,-updated_gate_fidelity(result.params,xs,0),label='Fit, gate fidelity=%.2f'%((1+result.params['fidelity'].value)/2*100))
    plt.xlabel('Cliford gate number')
    plt.ylabel('Probability in |0>')
    plt.legend()
    plt.show()
    
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_Single_qubit_RB_final.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,ys_avg])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_RB_final.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA, fmt="%s")

#%% Test for upper limit
if 1: 
    from single_qubit import test_test
    start_time = datetime.now()

    expt_cfg={"start": 1000, "step": 1, "expts": 10,"reps": 1, "relax_delay":1, "rounds": 500
        }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    print(config)
    t1p=test_test.TestProgram(soccfg, config)
    
    x_pts, avgi, avgq = t1p.acquire(soc, load_pulses=True, progress=True)
    
    end_time = datetime.now()
    end_time1 = datetime.now()
    total_time = ((end_time1 - start_time).seconds + (end_time1 - start_time).microseconds*1e-6)/3600
    print('Duration: {}'.format(end_time1 - start_time))  


#%% Single qubit Randomized benchmarking without joint readout test Ravg
if 1: 
    from single_qubit import single_qubit_RB_wo_joint_readout_test_raverage
    from single_qubit import Power_Rabi
    from single_qubit import Active_Reset_Power_Rabi

    
    c1_table = np.array([
        0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
        1, 1, 0, 3, 2, 6, 7, 4, 5, 11, 10, 9, 8, 13, 12, 18, 19, 22, 23, 14, 15, 21, 20, 16, 17,
        2, 2, 3, 0, 1, 7, 6, 5, 4, 10, 11, 8, 9, 20, 21, 15, 14, 23, 22, 19, 18, 12, 13, 17, 16,
        3, 3, 2, 1, 0, 5, 4, 7, 6, 9, 8, 11, 10, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 23, 22,
        4, 4, 7, 5, 6, 11, 8, 9, 10, 2, 3, 1, 0, 22, 17, 21, 12, 14, 18, 13, 20, 23, 16, 15, 19,
        5, 5, 6, 4, 7, 10, 9, 8, 11, 1, 0, 2, 3, 23, 16, 12, 21, 19, 15, 20, 13, 22, 17, 18, 14,
        6, 6, 5, 7, 4, 8, 11, 10, 9, 3, 2, 0, 1, 16, 23, 20, 13, 18, 14, 12, 21, 17, 22, 19, 15,
        7, 7, 4, 6, 5, 9, 10, 11, 8, 0, 1, 3, 2, 17, 22, 13, 20, 15, 19, 21, 12, 16, 23, 14, 18,
        8, 8, 9, 11, 10, 1, 3, 2, 0, 7, 4, 5, 6, 19, 14, 22, 16, 20, 12, 23, 17, 15, 18, 13, 21,
        9, 9, 8, 10, 11, 2, 0, 1, 3, 6, 5, 4, 7, 14, 19, 23, 17, 13, 21, 22, 16, 18, 15, 20, 12,
        10, 10, 11, 9, 8, 3, 1, 0, 2, 4, 7, 6, 5, 18, 15, 17, 23, 12, 20, 16, 22, 14, 19, 21, 13,
        11, 11, 10, 8, 9, 0, 2, 3, 1, 5, 6, 7, 4, 15, 18, 16, 22, 21, 13, 17, 23, 19, 14, 12, 20,
        12, 12, 13, 21, 20, 18, 19, 14, 15, 22, 17, 23, 16, 1, 0, 4, 5, 8, 10, 6, 7, 2, 3, 11, 9,
        13, 13, 12, 20, 21, 14, 15, 18, 19, 16, 23, 17, 22, 0, 1, 6, 7, 11, 9, 4, 5, 3, 2, 8, 10,
        14, 14, 19, 15, 18, 22, 16, 23, 17, 20, 21, 12, 13, 8, 9, 2, 0, 6, 4, 1, 3, 10, 11, 7, 5,
        15, 15, 18, 14, 19, 17, 23, 16, 22, 12, 13, 20, 21, 10, 11, 0, 2, 5, 7, 3, 1, 8, 9, 4, 6,
        16, 16, 23, 22, 17, 12, 21, 20, 13, 19, 14, 15, 18, 5, 6, 8, 11, 3, 0, 10, 9, 7, 4, 1, 2,
        17, 17, 22, 23, 16, 21, 12, 13, 20, 14, 19, 18, 15, 4, 7, 9, 10, 0, 3, 11, 8, 6, 5, 2, 1,
        18, 18, 15, 19, 14, 16, 22, 17, 23, 21, 20, 13, 12, 11, 10, 3, 1, 4, 6, 0, 2, 9, 8, 5, 7,
        19, 19, 14, 18, 15, 23, 17, 22, 16, 13, 12, 21, 20, 9, 8, 1, 3, 7, 5, 2, 0, 11, 10, 6, 4,
        20, 20, 21, 13, 12, 19, 18, 15, 14, 17, 22, 16, 23, 3, 2, 7, 6, 10, 8, 5, 4, 0, 1, 9, 11,
        21, 21, 20, 12, 13, 15, 14, 19, 18, 23, 16, 22, 17, 2, 3, 5, 4, 9, 11, 7, 6, 1, 0, 10, 8,
        22, 22, 17, 16, 23, 13, 20, 21, 12, 15, 18, 19, 14, 7, 4, 11, 8, 2, 1, 9, 10, 5, 6, 0, 3,
        23, 23, 16, 17, 22, 20, 13, 12, 21, 18, 15, 14, 19, 6, 5, 10, 9, 1, 2, 8, 11, 4, 7, 3, 0
    ]).reshape(24, 25)[:, 1:]
    
    # inv_gate_map = np.array([0,1,2,3,7,6,5,4,11,10,9,8,13,12,15,14,17,16,19,18,21,20,23,22])
    inv_gate_map = np.array([0,1,2,3,7,6,5,4,11,10,9,8,13,12,15,14,17,16,19,18,21,20,23,22])

    n_seq_per_readout = 100
    readout_num = 100
    rep_num = 50
    stark_shift_tone = False
    use_active_reset = True
    g_avg_list = []
    e_avg_list = []
    ys_list = []
    
    def gate_fidelity(params,seq_num,data):
        result = params['fidelity']**(seq_num)
        return data-result
    def updated_gate_fidelity(params,seq_num,data):
        result = params['A']*params['fidelity']**(seq_num)+0.5
        return data-result
    
    for repeat_num in range(rep_num):
        print('Random sequence number %d'%(repeat_num))

        expt_cfg={
                "start":0, "step":qubit_cfg['pi_gain'], "expts":2, "reps": 1, 
                "rounds":1000
               }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        # config['qubit_ch'] = config['qubit2_ch']
        # config['sigma'] = soccfg.us2cycles(0.02, gen_ch=config['qubit_ch'])
        # config['ro_gain'] = config['ro_gain']
        config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
        config['ar_delay'] = 3
        # config['f_res'] = 8030.6
        config['relax_delay'] = 50
        print(config)
        rabi=Active_Reset_Power_Rabi.AmplitudeRabiProgram(soccfg, config)
        x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True)
        g_avg = avgi[0][1][0]
        e_avg = avgi[0][1][1]
        g_avg_list.append(g_avg)
        e_avg_list.append(e_avg)
        
        seq = []
        inv_seq = []
        for i in range(int(readout_num*n_seq_per_readout)):
            seq.append(np.random.randint(24))
            # seq.append(3)

        gate_temp = 0
        for j in range(len(seq)):
            gate_temp = c1_table[gate_temp][seq[j]]
            inv_gates = int(np.where(c1_table[gate_temp,:] == 0)[0][0])
            # inv_seq.append(int(inv_gate_map[gate_temp]))
            inv_seq.append(int(inv_gates))
            
        for i in range(len(seq)):
            # for j in range(len(seq[i])):
            if seq[i] == 0:
                seq[i] = 'I'
            if seq[i] == 1:
                seq[i] = 'X'
            if seq[i] == 2:
                seq[i] = 'Y'
            if seq[i] == 3:
                seq[i] = 'YX'
            if seq[i] == 4:
                seq[i] = 'Pp'
            if seq[i] == 5:
                seq[i] = 'Pn'
            if seq[i] == 6:
                seq[i] = 'Np'
            if seq[i] == 7:
                seq[i] = 'Nn'
            if seq[i] == 8:
                seq[i] = 'pP'
            if seq[i] == 9:
                seq[i] = 'pN'
            if seq[i] == 10:
                seq[i] = 'nP'
            if seq[i] == 11:
                seq[i] = 'nN'
            if seq[i] == 12:
                seq[i] = 'P'
            if seq[i] == 13:
                seq[i] = 'N'
            if seq[i] == 14:
                seq[i] = 'p'
            if seq[i] == 15:
                seq[i] = 'n'
            if seq[i] == 16:
                seq[i] = 'NpP'
            if seq[i] == 17:
                seq[i] = 'NnP'
            if seq[i] == 18:
                seq[i] = 'Xp'
            if seq[i] == 19:
                seq[i] = 'Xn'
            if seq[i] == 20:
                seq[i] = 'YP'
            if seq[i] == 21:
                seq[i] = 'YN'
            if seq[i] == 22:
                seq[i] = 'PpP'
            if seq[i] == 23:
                seq[i] = 'NpN'
    
        for i in range(len(inv_seq)):
            # for j in range(len(inv_seq[i])):
            if inv_seq[i] == 0:
                inv_seq[i] = 'I'
            if inv_seq[i] == 1:
                inv_seq[i] = 'X'
            if inv_seq[i] == 2:
                inv_seq[i] = 'Y'
            if inv_seq[i] == 3:
                inv_seq[i] = 'YX'
            if inv_seq[i] == 4:
                inv_seq[i] = 'Pp'
            if inv_seq[i] == 5:
                inv_seq[i] = 'Pn'
            if inv_seq[i] == 6:
                inv_seq[i] = 'Np'
            if inv_seq[i] == 7:
                inv_seq[i] = 'Nn'
            if inv_seq[i] == 8:
                inv_seq[i] = 'pP'
            if inv_seq[i] == 9:
                inv_seq[i] = 'pN'
            if inv_seq[i] == 10:
                inv_seq[i] = 'nP'
            if inv_seq[i] == 11:
                inv_seq[i] = 'nN'
            if inv_seq[i] == 12:
                inv_seq[i] = 'P'
            if inv_seq[i] == 13:
                inv_seq[i] = 'N'
            if inv_seq[i] == 14:
                inv_seq[i] = 'p'
            if inv_seq[i] == 15:
                inv_seq[i] = 'n'
            if inv_seq[i] == 16:
                inv_seq[i] = 'NpP'
            if inv_seq[i] == 17:
                inv_seq[i] = 'NnP'
            if inv_seq[i] == 18:
                inv_seq[i] = 'Xp'
            if inv_seq[i] == 19:
                inv_seq[i] = 'Xn'
            if inv_seq[i] == 20:
                inv_seq[i] = 'YP'
            if inv_seq[i] == 21:
                inv_seq[i] = 'YN'
            if inv_seq[i] == 22:
                inv_seq[i] = 'PpP'
            if inv_seq[i] == 23:
                inv_seq[i] = 'NpN'
                    
        gate = np.array(seq)
        inv_seq = np.array(inv_seq)
        
        start_time = datetime.now()

        expt_cfg={ "start":0, "step":1, "expts":readout_num, "gate_type":gate, "reps": 1, "n_seq_per_readout": n_seq_per_readout,
                  "readout_num":readout_num, "stark_shift_tone":stark_shift_tone, "use_active_reset":use_active_reset,
                  "inv_gate":inv_seq, "relax_delay":1, "rounds": 5000
                  }
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
        print(cfg)
        sqf = single_qubit_RB_wo_joint_readout_test_raverage.SinglequbitgatefidelityProgram(soccfg, cfg)
        x_pts, avgi, avgq = sqf.acquire(soc, load_pulses=True,progress=True)
        
        end_time = datetime.now()
        end_time1 = datetime.now()
        total_time = ((end_time1 - start_time).seconds + (end_time1 - start_time).microseconds*1e-6)/3600
        print('Duration: {}'.format(end_time1 - start_time))  
    
        phase = np.angle(np.exp(1j*1)*(avgi[0][1]+1j*avgq[0][1]), deg =True)
        amp = np.abs(np.exp(1j*1)*(avgi[0][1]+1j*avgq[0][1]))
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][1]+1j*avgq[0][1] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    
        plt.figure()
        xs = np.linspace(n_seq_per_readout-1,len(gate)-1,readout_num)
        ys = 1-(avgi[0][1]-g_avg)/(e_avg-g_avg)
        plt.plot(xs,avgi[0][1])
        
        plt.show()
        # for i in range(len(gate)):

        params = lmfit.Parameters()
        params.add('fidelity', value=0.95)
        params.add('A', value=0.45)

        result = lmfit.minimize(updated_gate_fidelity, params, args=(xs, ys))

        lmfit.report_fit(result.params)
            
        plt.figure()
        plt.plot(xs,ys,label="Experiment")
        plt.plot(xs,-updated_gate_fidelity(result.params,xs,0),label='Fit, gate fidelity=%.2f'%((1+result.params['fidelity'].value)/2*100))
        plt.xlabel('Cliford gate number')
        plt.ylabel('Probability in |0>')
        plt.legend()
        plt.show()
        
        ys_list.append(ys)
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_Single_qubit_RB_one_seq.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.array(gate)
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_RB_one_seq.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA, fmt="%s")
        
        QA = np.concatenate([xs,ys])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_RB_one_seq.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA, fmt="%s")

    print()
    print('Final result')
    # xs = np.linspace(7,79,9)
    ys_avg = []
    for i in range(len(ys_list[0])):
        ys_temp = 0
        for j in range(len(ys_list)):
            ys_temp = ys_temp + ys_list[j][i]/len(ys_list)
        ys_avg.append(ys_temp)
    ys_avg = np.array(ys_avg)
    params = lmfit.Parameters()
    params.add('fidelity', value=0.95)
    params.add('A', value=0.45)
    result = lmfit.minimize(updated_gate_fidelity, params, args=(xs, ys_avg))

    lmfit.report_fit(result.params)
    plt.figure('RB sequence result')
    plt.plot(xs,ys_avg,label="Experiment")
    plt.plot(xs,-updated_gate_fidelity(result.params,xs,0),label='Fit, gate fidelity=%.2f'%((1+result.params['fidelity'].value)/2*100))
    plt.xlabel('Cliford gate number')
    plt.ylabel('Probability in |0>')
    plt.legend()
    plt.show()
    
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_Single_qubit_RB_final.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,ys_avg])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_RB_final.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA, fmt="%s")