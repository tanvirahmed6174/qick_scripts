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
        "qubit_ch": 3, #4 for fluxonium charge line, 0 for transmon charge line, 2 for transmon stark shift drive 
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
    "ro_length":1000, # [Clock ticks]
    
    'ro_adc_length':soccfg.us2cycles(4,ro_ch=0),
    # "f_res": 49.9, # [MHz]
    "f_res": 246.56, # [MHz] was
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
# pi_gain = int(710)

pi_gain= int(2286)#integer, flux line


# pi_gain= 18581#integer

qubit_cfg={
    'pulse_type':'drag', #gaussian or square
    # "sigma":soccfg.us2cycles(0.01, gen_ch=hw_cfg['qubit_ch']), #For previous config
    # "sigma":soccfg.us2cycles(0.05, gen_ch=hw_cfg['qubit_ch']), #For ge drive
    # "sigma":6, #For ge drive
    "sigma":20, #For ge drive, charge line
    # "sigma":30, #For ge drive, flux line


    # "sigma":1024, #For ge drive
    "sigma_selective": soccfg.us2cycles(0.200, gen_ch=hw_cfg['qubit_ch']),
    "pi_gain":pi_gain,
    "pi2_gain":pi_gain//2, 
    # "pi2_gain":9800, 
    # "f_ge": 170.53,
    "f_ge" :1105.6,
    # "f_ge" : 790.4,
    # "sigma_ef":soccfg.us2cycles(0.1, gen_ch=hw_cfg['qubit2_ch']),
    "sigma_ef":20,
    # "f_ef":9557,
    "f_ef":1062.5,
    # "f_ef":1062.5,


    "relax_delay": 400,
    "pi_ef":int(6933),   #int
    "reset_threshold":int(readout_cfg["threshold"]*readout_cfg["ro_length"]),
    "FWM_freq":3039.5,
    "FWM_sigma":soccfg.us2cycles(0.8, gen_ch=hw_cfg['FWM_ch']),
    "FWM_gain":15000,
    "delta":45,
    "alpha":0.109, # charge line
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

        for ch in [0]: #configure the readout lengths and downconversion frequencies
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
        "frequency": 246.9, # [MHz]
        "adc_trig_offset": 0, # [Clock ticks]
        "soft_avgs": 1000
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


#%% TOF gemini


import qick as qk
import matplotlib.pyplot as plt
import numpy as np

# --- Assumed to be defined in your notebook ---
# soc: The QICK socket object
# soccfg: The QICK socket configuration
# hw_cfg, readout_cfg, qubit_cfg: Your hardware configuration dictionaries
# --- (End of assumed definitions) ---


class LoopbackProgram(qk.AveragerProgram):
    def initialize(self):
        cfg=self.cfg    
        # self.declare_gen(ch=cfg["jpa_ch"], nqz=1) #JPA
        self.declare_gen(ch=cfg["ro_ch"], nqz=1) #Readout
        # self.declare_gen(ch=cfg["qubit_ch"], nqz=1) #Qubit
        # self.declare_gen(ch=cfg["storage_ch"], nqz=1) #Storage

        # --- FIX ---
        # You correctly identified that this should only be [0]
        # if you only plan to measure on ADC 0.
        for ch in [0]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["readout_length"],
                                 freq=cfg["frequency"], gen_ch=cfg["ro_ch"])

        freq=self.freq2reg(cfg["frequency"], gen_ch=cfg["ro_ch"], ro_ch=0)  # convert frequency to dac frequency
        
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=freq, phase=0, gain=cfg["pulse_gain"],
                                 length=cfg["pulse_length"])
        
        self.synci(200)  # give processor some time to configure pulses
    
    def body(self):
        cfg=self.cfg    
        self.measure(pulse_ch=cfg["ro_ch"], 
                     adcs=[0],  # This now matches the [0] in initialize
                     adc_trig_offset=cfg["adc_trig_offset"],
                     t=0,
                     wait=True,
                     syncdelay=self.us2cycles(cfg["relax_delay"]))        

# This experiment config is designed to find the TOF.
# We set adc_trig_offset = 0 to see when the pulse *actually* arrives.
expt_config={
        "reps":1, # --Fixed
        "pulse_length": 100, # [Clock ticks] - Make it long to see it clearly
        "readout_length": 1000, # [Clock ticks] - Make it longer than the pulse
        "pulse_gain": 30000, # [DAC units]
        "frequency": 246.9, # [MHz]
        "adc_trig_offset": 0, # [Clock ticks] - MUST be 0 for TOF measurement!
        "soft_avgs": 1000,
        "relax_delay": 1.0 # [us]
        }



config={**hw_cfg, **readout_cfg, **qubit_cfg, **expt_config}

print("Configuration complete. Assembling program...")
prog = LoopbackProgram(soccfg, config)
print("Acquiring data...")
adc1 = prog.acquire_decimated(soc, load_pulses=True, progress=True)
print("Data acquired.")

# Plot results.
plt.figure(figsize=(10, 6))
plt.subplot(111, title=f"Time-of-Flight (TOF) Measurement (Averages = {config['soft_avgs']})", 
            xlabel="Clock ticks", ylabel="Transmission (ADC levels)")

# Plot the I and Q components from ADC 0
plt.plot(adc1[0], label="I value; ADC 0")
plt.plot(adc1[1], label="Q value; ADC 0")

# The line below shows the *configured* trigger offset (which we set to 0)
plt.axvline(config["adc_trig_offset"], color='gray', linestyle='--', label=f'Configured offset = {config["adc_trig_offset"]}')

plt.legend()
plt.grid(True)


plt.show()


#%% Cavity spectroscopy
 
if 1: # cavity Spec.                 
    from single_qubit import cavity_spec
    expt_cfg={"reps":2000,
              # "center":-75.1, # Mhz 
              "center":246, # Mhz 

              "span":10 #Mhz
            #   "center":5000, "span":10000
            , "expts":100
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    S21_transmisson = 0
    S21_hanger = 1
    
    config['relax_delay'] = 5  #us
    config['ro_length'] = 1000
    
    start = datetime.now()
    fig, axes = plt.subplots(2,1)
    qubit_pulse_list = [False]
    # for ro_gain in [9000,13000,14000,15000]:
    # for ro_gain in [3000,5000,8000,12000,15000,18000,20000]:#,31000]:#,20000,30000]:
    for ro_gain in [3000,4000, 5000]:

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
    for ro_gain in [13000]:#,31000]:#,20000,30000]:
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
                "center": 172.34,  # Mhz


                "span": 0  # Mhz
                #   "center":5000, "span":10000
                , "expts": 1,
                }
    config = {**hw_cfg, **readout_cfg, **
              qubit_cfg, **expt_cfg}  # combine configs

    config['relax_delay'] = 5
    config['ro_gain'] = 2000

    fig, axes = plt.subplots(2, 1)
    # for ro_gain in np.linspace(3000,8000,1):
    # for ro_gain in [3000]:
    # voltage_list = np.linspace(-3,3, 601)
    # current_list = np.linspace(-4,4, 401)
    current_list = np.linspace(-1,2, 201)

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
            
            readout_cfg['ro_gain'] = 15000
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
            readout_cfg['f_res'] = 172.34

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
    
    span =20
    center= 1105# 5240
    # center = 525
    npts = 80
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps":2000, "rounds":5,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             # "center":55.3,
                }

    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    cfg['qubit_gain'] = int(qubit_cfg['pi_gain']/20)
    # cfg['qubit_gain'] = int(15000)#int(qubit_cfg['pi_gain']/5)
    # cfg['qubit_gain'] = 2700
    # cfg['sigma_selective'] = cfg['sigma']*5
    cfg['sigma_selective'] = cfg['sigma']*20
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
    center = 660
    npts = 100       
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps":2000,"rounds":2,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }

    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//50)
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain'])
    cfg['qubit_gain'] =  int(qubit_cfg['pi_gain']/5)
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
cav_sweep_list = np.linspace(0,2000,5)
readout_cfg['ro_gain'] = 4000
# ro_sweep_list = np.linspace(47.246,48.081,10)
# slopes = []
# for ro_sweep in ro_sweep_list:
    # readout_cfg['f_res'] = ro_sweep
    # qubit_freqs = []
for cav_sweep in cav_sweep_list:
       
    span = 60
    # center =6258.544
    center = 1105
    npts = 100
       
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,"rounds":5,
              "cavity_length": soccfg.us2cycles(6, gen_ch=hw_cfg["ro_ch"]),
              "sweep_ro":int(cav_sweep)
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    
    expt_cfg={
        "start": center-span/2, 
        "step": span/npts, 
        "expts": npts, 
        "reps": 2000,
        "rounds": 5,
        "cavity_length": soccfg.us2cycles(6, gen_ch=hw_cfg["ro_ch"]),
        "sweep_ro": int(cav_sweep),
        "cancel_ro_photon": False,
        "kappa": 1.15# <--- ADD THIS LINE (Set to False since you aren't using it)
    }
    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//20)
    # cfg['qubit_gain'] = 9000
    cfg['sigma_selective'] = cfg['sigma']*20
    cfg['relax_delay'] = 10 #us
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
chi = 0.97
m,n = np.polyfit(cav_sweep_list[:]**2, abs(qubit_freqs[:]-qubit_freqs[0])/chi, deg = 1)
    
# plt.plot(cav_sweep_list[:]**2,m * cav_sweep_list[:]**2 + n, '-', label = 'slope = %.3f * 1e-7'%(m*1e7))
# plt.plot(cav_sweep_list[:]**2,abs(qubit_freqs[:]-qubit_freqs[0])/chi)


# Fit line (Solid line '-')
plt.plot(cav_sweep_list[:]**2, m * cav_sweep_list[:]**2 + n, '-', label='slope = %.3f * 1e-7'%(m*1e7))

# Data points (Scatter 'o')
plt.plot(cav_sweep_list[:]**2, abs(qubit_freqs[:]-qubit_freqs[0])/chi, 'o', color='blue', label='Data')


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
    current_list = np.linspace(0.8,.83,11)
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
                  "center":51.01, # Mhz 
                  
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
                

        

        
        center =3400
        
        span = 300

        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,
                  # "probe_length":soccfg.us2cycles(2, gen_ch=2), 
                  "rounds": 3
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

    npts = 100
    
    QD=np.zeros(npts)
    QE=np.zeros(npts)
    fre_list=[]
    N_VEC=np.arange(10)
        
    fig, axes = plt.subplots(2,1)

    # voltage_list = np.linspace(5.45,4.45,21)
    current_list = np.linspace(0.09,0.10,11)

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
                

        
        
        center = 180
        
        span = 40

        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,
                  # "probe_length":soccfg.us2cycles(2, gen_ch=2), 
                  "rounds": 2
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//50)
        cfg['qubit_gain'] = int(qubit_cfg['pi_gain']/12)
        # cfg['qubit_gain'] = 9000
        # cfg['sigma_selective'] = cfg['sigma']*5
        cfg['sigma_selective'] = cfg['sigma']*12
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

    current_list = np.linspace(-2.0828,-1.8,1)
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
                

        center =3930
        
        span = 100
        
        npts = npts1

        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1500,
                  # "probe_length":soccfg.us2cycles(2, gen_ch=2), 
                  "rounds": 4
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg, **expt_cfg} #combine configs
        
        # cfg['f_res'] =fpts[np.argmin(amps)]
        cfg['sigma_selective'] = cfg['sigma']*3
        # cfg['sigma_selective'] = cfg['sigma_ef']
        cfg['qubit_gain'] = int(cfg["pi_gain"]/3)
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
    end = soccfg.us2cycles(10, gen_ch=hw_cfg['qubit_ch'])
    ntps = 101
    
    
    expt_cfg={
           "qubit_gain":qubit_cfg['pi_gain'],
            "start":start, "step":max([1,(end-start)//ntps]),
            "expts":ntps, "reps": 2000, "rounds":1
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]

    # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
    config['qubit_gain'] = config['pi_gain']
    
    config['relax_delay'] = 1200
    
    # config['f_ge'] =4510
    print(config)
        
    results_amp=[]
    results_angle=[]
    results_avgi = []
    for length in tqdm(expt_pts):
        config["pulse_length"]=length
    
        rabi=LengthRabiProgram(soccfg, config)
        avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
        angle = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
        amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
    
        results_amp.append(amp)
        results_angle.append(angle)
        results_avgi.append(avgi[0][0])
        
    results = results_avgi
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

#%% Time Rabi Falt top pulse
import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as sciopt
from tqdm import tqdm
import qick as qk
import os
import sys

# === IMPORT YOUR SAVER ===
utils_path = r"C:\qick_scripts\Tanvir_qick_v1_codes\single_qubit_transmon"
if utils_path not in sys.path:
    sys.path.append(utils_path)
try:
    from utils import save_experiment_data
except ImportError:
    print("Warning: Could not import save_experiment_data. Saving will fail.")

# ======================================================
# 1. FLAT TOP RABI PROGRAM
# ======================================================
class FlatTopRabiProgram(qk.AveragerProgram):
    def initialize(self):
        cfg = self.cfg
        
        # --- Channel Setup ---
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz'])
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        
        for ch in [0]:
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res = self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0)
        f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # --- Pulse Setup (Flat Top) ---
        # 1. Define the "Edge" (Gaussian)
        # We use a fixed sigma for the rise/fall time. 
        # A 5-10 ns sigma is standard to smooth out a square pulse.
        sigma_edge_cycles = self.us2cycles(cfg["edge_sigma"], gen_ch=cfg["qubit_ch"])
        
        # Add the Gaussian waveform for the edge
        self.add_gauss(ch=cfg["qubit_ch"], name="flat_edge", 
                       sigma=sigma_edge_cycles, length=sigma_edge_cycles*4)
        
        # 2. Register Definitions
        # We start with a placeholder length, updated in body()
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="flat_top", 
                                 freq=f_ge, 
                                 phase=0, 
                                 gain=cfg["calib_gain"], 
                                 length=10, 
                                 waveform="flat_edge")
                                 
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, 
                                 phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        
        self.synci(200)

    def body(self):
        cfg = self.cfg
        
        # --- Calculate Flat Duration ---
        # Total Duration = cfg["pulse_length"]
        # Flat Top Logic: Total = flat_length + edge_length (where edge_length is waveform length)
        # Therefore: flat_length = Total - waveform_length
        
        sigma_edge_cycles = self.us2cycles(cfg["edge_sigma"], gen_ch=cfg["qubit_ch"])
        edge_len_cycles = sigma_edge_cycles * 4
        total_len_cycles = self.us2cycles(cfg["pulse_length"], gen_ch=cfg["qubit_ch"])
        
        flat_len_cycles = total_len_cycles - edge_len_cycles
        
        # Safety: Ensure flat length is valid (must be > 3 cycles)
        if flat_len_cycles < 3:
            flat_len_cycles = 3
            
        # Update Pulse
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="flat_top", 
                                 freq=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"]),
                                 phase=0, 
                                 gain=cfg["calib_gain"], 
                                 length=flat_len_cycles,
                                 waveform="flat_edge")
                                 
        self.pulse(ch=cfg["qubit_ch"])
        self.sync_all(self.us2cycles(0.05))
        
        self.measure(pulse_ch=cfg["ro_ch"], adcs=[0], adc_trig_offset=cfg["adc_trig_offset"],
                     wait=True, syncdelay=self.us2cycles(cfg["relax_delay"]))

# ======================================================
# 2. EXECUTION CONFIG
# ======================================================

# --- PARAMETERS TO MATCH SPIN LOCKING ---
TARGET_GAIN = 2000          # <--- SET THIS to your Lock Gain (e.g. 2400)
EDGE_SIGMA_US = 0.01        # 10ns smoothing edge (keeps it "square-like" but clean)

# Sweep Parameters
start_time = 0.05  # Start slightly above 4*sigma to ensure positive flat length
end_time = 2.0     # Run long enough to see a few Rabi cycles
n_points = 100
time_sweep = np.linspace(start_time, end_time, n_points)

expt_cfg = {
    "reps": 1000,
    "relax_delay": 1500,
    "calib_gain": TARGET_GAIN,
    "edge_sigma": EDGE_SIGMA_US,
    "f_ge": qubit_cfg["f_ge"] 
}
# Merge Configs
config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}

print(f"Running Flat-Top Rabi Calibration at Gain {TARGET_GAIN}...")

# --- DATA ACQUISITION ---
i_data = []
q_data = []

for t in tqdm(time_sweep):
    config["pulse_length"] = float(t)
    prog = FlatTopRabiProgram(soccfg, config)
    avgi, avgq = prog.acquire(soc, load_pulses=True, progress=False)
    
    i_data.append(avgi[0][0])
    q_data.append(avgq[0][0])

# ======================================================
# 3. ANALYSIS & FITTING
# ======================================================
xs = np.array(time_sweep)
i_vals = np.array(i_data)
q_vals = np.array(q_data)

# Calculate Amplitude (Magnitude)
amps = np.abs(i_vals + 1j*q_vals)

# Define Damped Sine Fit
def fit_rabi(x, offset, amp, freq, phase, tau):
    return offset + amp * np.cos(2 * np.pi * freq * x + phase) * np.exp(-x/tau)

# Guess Parameters using FFT
sig_ac = amps - np.mean(amps)
fft_sig = np.fft.rfft(sig_ac)
fft_freqs = np.fft.rfftfreq(len(xs), d=(xs[1]-xs[0]))
# Ignore DC
guess_freq = fft_freqs[1 + np.argmax(np.abs(fft_sig[1:]))]

p0 = [np.mean(amps), (np.max(amps)-np.min(amps))/2, guess_freq, 0, xs[-1]]

try:
    popt, _ = sciopt.curve_fit(fit_rabi, xs, amps, p0=p0, maxfev=5000)
    
    # EXTRACT RESULTS
    meas_freq_mhz = popt[2]
    omega_rad = 2 * np.pi * meas_freq_mhz
    pi_length = 0.5 / meas_freq_mhz
    
    # Calculate Slope (MHz per Gain) for this specific pulse type
    slope_mhz_per_gain = meas_freq_mhz / TARGET_GAIN
    
    fit_curve = fit_rabi(xs, *popt)
    residuals = amps - fit_curve
    
    label_str = f"Fit:\n$f_{{Rabi}}={meas_freq_mhz:.3f}$ MHz\n$\Omega={omega_rad:.3f}$ rad/$\mu$s\n$t_{{\pi}}={pi_length:.3f}$ $\mu s$"
    
    print("\n" + "="*40)
    print(f"CALIBRATION RESULTS (Gain {TARGET_GAIN})")
    print("="*40)
    print(f"Rabi Frequency (f):  {meas_freq_mhz:.4f} MHz")
    print(f"Angular Freq (Omega): {omega_rad:.4f} rad/us")
    print(f"Slope:               {slope_mhz_per_gain*1000:.5f} kHz/Gain")
    print("="*40)
    
except Exception as e:
    print(f"Fit failed: {e}")
    popt = p0
    fit_curve = fit_rabi(xs, *p0)
    residuals = amps - fit_curve
    label_str = "Fit Failed"
    meas_freq_mhz = 0

# --- PLOTTING ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, height_ratios=[3, 1])

# Main Plot
ax1.set_title(f"Flat Top Rabi Calibration | Gain={TARGET_GAIN}")
ax1.plot(xs, amps, 'o', label="Data", alpha=0.6, color='tab:blue')
ax1.plot(xs, fit_curve, 'r-', linewidth=2, label=label_str)
ax1.set_ylabel("Amplitude (a.u.)")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Residuals Plot
ax2.plot(xs, residuals, 's-', color='tab:gray', markersize=4, alpha=0.7)
ax2.axhline(0, color='k', linestyle='--', linewidth=1)
ax2.set_ylabel("Residuals")
ax2.set_xlabel("Pulse Length ($\mu s$)")
ax2.grid(True, alpha=0.3)

plt.tight_layout()

# ======================================================
# 4. SAVE (Using Master Saver)
# ======================================================
packet_data = {
    "times_us": xs,
    "Raw_I": i_vals,
    "Raw_Q": q_vals,
    "Amplitude": amps,
    "Fit_Curve": fit_curve,
    "Residuals": residuals
}

# Add fit metadata
config['fit_freq_mhz'] = meas_freq_mhz
config['fit_pi_time_us'] = 0.5/meas_freq_mhz if meas_freq_mhz > 0 else 0

save_experiment_data(
    data_dict=packet_data,
    config_dict=config,
    fig_handle=fig,
    prefix=f"Rabi_Calibration_Gain{TARGET_GAIN}",
    base_dir=r'C:\_Data'
)

plt.show()

#%% Rabi Rate sweep with flat pulse

import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as sciopt
from tqdm import tqdm
import qick as qk
import os
import sys

# === IMPORT YOUR SAVER ===
utils_path = r"C:\qick_scripts\Tanvir_qick_v1_codes\single_qubit_transmon"
if utils_path not in sys.path:
    sys.path.append(utils_path)
try:
    from utils import save_experiment_data
except ImportError:
    print("Warning: Could not import save_experiment_data. Saving will fail.")

# ======================================================
# 1. FLAT TOP RABI PROGRAM
# ======================================================
class FlatTopRabiProgram(qk.AveragerProgram):
    def initialize(self):
        cfg = self.cfg
        
        # --- Channel Setup ---
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz'])
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        
        for ch in [0]:
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res = self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0)
        f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # --- Pulse Setup (Flat Top) ---
        # 1. Define the "Edge" (Gaussian)
        sigma_edge_cycles = self.us2cycles(cfg["edge_sigma"], gen_ch=cfg["qubit_ch"])
        
        self.add_gauss(ch=cfg["qubit_ch"], name="flat_edge", 
                       sigma=sigma_edge_cycles, length=sigma_edge_cycles*4)
        
        # 2. Register Definitions
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="flat_top", 
                                 freq=f_ge, 
                                 phase=0, 
                                 gain=cfg["calib_gain"], 
                                 length=10, 
                                 waveform="flat_edge")
                                 
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, 
                                 phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        
        self.synci(200)

    def body(self):
        cfg = self.cfg
        
        # --- Calculate Flat Duration ---
        sigma_edge_cycles = self.us2cycles(cfg["edge_sigma"], gen_ch=cfg["qubit_ch"])
        edge_len_cycles = sigma_edge_cycles * 4
        total_len_cycles = self.us2cycles(cfg["pulse_length"], gen_ch=cfg["qubit_ch"])
        
        flat_len_cycles = total_len_cycles - edge_len_cycles
        
        # Safety
        if flat_len_cycles < 3:
            flat_len_cycles = 3
            
        # Update Pulse
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="flat_top", 
                                 freq=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"]),
                                 phase=0, 
                                 gain=cfg["calib_gain"], 
                                 length=flat_len_cycles,
                                 waveform="flat_edge")
                                 
        self.pulse(ch=cfg["qubit_ch"])
        self.sync_all(self.us2cycles(0.05))
        
        self.measure(pulse_ch=cfg["ro_ch"], adcs=[0], adc_trig_offset=cfg["adc_trig_offset"],
                     wait=True, syncdelay=self.us2cycles(cfg["relax_delay"]))

# ======================================================
# 2. EXECUTION CONFIG
# ======================================================

# --- SWEEP SETTINGS ---
GAIN_SWEEP = np.linspace(1000, 30000, 10, dtype=int)
EDGE_SIGMA_US = 0.01        # 10ns smoothing edge

# Time Sweep for Rabi (Must be long enough to see oscillation at low gain)
start_time = 0.05
end_time = 3.0     # Extended to 3us to capture slow oscillations at Gain 1000
n_points = 100
time_sweep = np.linspace(start_time, end_time, n_points)

expt_cfg = {
    "reps": 500,
    "relax_delay": 1500,
    "edge_sigma": EDGE_SIGMA_US,
    "f_ge": qubit_cfg["f_ge"] 
}
# Merge Configs
config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}

print(f"Starting Rabi Linearity Sweep: {GAIN_SWEEP[0]} to {GAIN_SWEEP[-1]} DAC Units")

# Containers for results
measured_freqs = []
measured_errors = []

# --- OUTER LOOP: GAIN SWEEP ---
for gain_val in tqdm(GAIN_SWEEP, desc="Gain Sweep"):
    config["calib_gain"] = int(gain_val)
    
    # --- INNER LOOP: TIME SWEEP ---
    i_data = []
    q_data = []
    
    # We acquire data for this specific gain
    # Using 'leave=False' to keep the console clean
    for t in time_sweep:
        config["pulse_length"] = float(t)
        prog = FlatTopRabiProgram(soccfg, config)
        # Assuming acquire returns (avgi, avgq) or similar tuple
        result = prog.acquire(soc, load_pulses=True, progress=False)
        # Adapt extraction to your QICK version
        if isinstance(result, tuple) and len(result) >= 2:
             avgi, avgq = result[0], result[1]
             # If double nested list [[val]]
             if isinstance(avgi, list): avgi = avgi[0][0]
             if isinstance(avgq, list): avgq = avgq[0][0]
        else:
             # Fallback
             avgi, avgq = 0,0
             
        i_data.append(avgi)
        q_data.append(avgq)
        
    # --- FIT THIS GAIN ---
    amps = np.abs(np.array(i_data) + 1j*np.array(q_data))
    
    # Define Damped Sine Fit
    def fit_rabi(x, offset, amp, freq, phase, tau):
        return offset + amp * np.cos(2 * np.pi * freq * x + phase) * np.exp(-x/tau)

    # Guess Parameters
    sig_ac = amps - np.mean(amps)
    fft_sig = np.fft.rfft(sig_ac)
    fft_freqs = np.fft.rfftfreq(len(time_sweep), d=(time_sweep[1]-time_sweep[0]))
    guess_freq = fft_freqs[1 + np.argmax(np.abs(fft_sig[1:]))]
    
    p0 = [np.mean(amps), (np.max(amps)-np.min(amps))/2, guess_freq, 0, time_sweep[-1]]
    
    try:
        # Bounds: Freq > 0
        popt, pcov = sciopt.curve_fit(fit_rabi, time_sweep, amps, p0=p0, maxfev=2000)
        perr = np.sqrt(np.diag(pcov))
        
        freq_val = popt[2]
        freq_err = perr[2]
        
        measured_freqs.append(freq_val)
        measured_errors.append(freq_err)
    except:
        measured_freqs.append(0)
        measured_errors.append(0)

# ======================================================
# 3. LINEARITY ANALYSIS & PLOTTING
# ======================================================
gains_arr = np.array(GAIN_SWEEP)
freqs_arr = np.array(measured_freqs)
errs_arr = np.array(measured_errors)

# Filter out failed fits
mask = freqs_arr > 0
g_valid = gains_arr[mask]
f_valid = freqs_arr[mask]
e_valid = errs_arr[mask]

# Linear Fit (y = mx + c)
def lin_func(x, m, c):
    return m * x + c

try:
    popt_lin, pcov_lin = sciopt.curve_fit(lin_func, g_valid, f_valid)
    slope = popt_lin[0]
    intercept = popt_lin[1]
    
    fit_line = lin_func(g_valid, slope, intercept)
    
    label_fit = f"Linear Fit:\nSlope = {slope*1000:.5f} kHz/Gain"
except:
    slope = 0
    fit_line = np.zeros_like(g_valid)
    label_fit = "Fit Failed"

# --- PLOT ---
fig = plt.figure(figsize=(10, 6))
plt.title(f"Rabi Linearity Check (Flat Top Pulse)")
plt.errorbar(g_valid, f_valid, yerr=e_valid, fmt='o', label="Measured Data")
plt.plot(g_valid, fit_line, 'r--', label=label_fit)

plt.xlabel("DAC Gain")
plt.ylabel("Rabi Frequency (MHz)")
plt.legend()
plt.grid(True, alpha=0.3)

# ======================================================
# 4. SAVE
# ======================================================
summary_data = {
    "Gain_Sweep": gains_arr,
    "Freq_MHz": freqs_arr,
    "Freq_Err": errs_arr,
    "Slope_MHz_per_Gain": slope
}

save_experiment_data(
    data_dict=summary_data,
    config_dict=config,
    fig_handle=fig,
    prefix="Rabi_Linearity_Check",
    base_dir=r'C:\_Data'
)

plt.show()


#%%  Rabi Rate sweep with flat pulse v2

import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as sciopt
from tqdm import tqdm
import qick as qk
import os
import sys
import time
import json
import h5py

# === HELPER FUNCTIONS ===
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32,
                              np.float64)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

def save_experiment_data(data_dict, config_dict, fig, exp_name, base_path):
    date = time.localtime()
    timestamp = time.strftime('%Y%m%d_%H%M%S', date)
    day_folder = time.strftime('%Y%m%d', date)
    
    data_path = os.path.join(base_path, 'data', day_folder)
    img_path = os.path.join(base_path, 'images', day_folder)
    os.makedirs(data_path, exist_ok=True)
    os.makedirs(img_path, exist_ok=True)
    
    filename_base = f"{timestamp}_{exp_name}"
    
    if fig is not None:
        fig_fn = os.path.join(img_path, filename_base + ".png")
        fig.savefig(fig_fn)

    h5_fn = os.path.join(data_path, filename_base + ".h5")
    with h5py.File(h5_fn, "w") as f:
        for key, value in data_dict.items():
            f.create_dataset(key, data=value)

    json_fn = os.path.join(data_path, filename_base + ".json")
    with open(json_fn, 'w') as f:
        json.dump(config_dict, f, cls=NumpyEncoder, indent=4)
    
    return filename_base

# ======================================================
# 1. FLAT TOP RABI PROGRAM
# ======================================================
class FlatTopRabiProgram(qk.AveragerProgram):
    def initialize(self):
        cfg = self.cfg
        
        # --- Channel Setup ---
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz'])
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        
        for ch in [0]:
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res = self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0)
        f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # --- Pulse Setup (Flat Top) ---
        sigma_edge_cycles = self.us2cycles(cfg["edge_sigma"], gen_ch=cfg["qubit_ch"])
        
        self.add_gauss(ch=cfg["qubit_ch"], name="flat_edge", 
                       sigma=sigma_edge_cycles, length=sigma_edge_cycles*4)
        
        # Placeholder length=10, updated in body
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="flat_top", 
                                 freq=f_ge, 
                                 phase=0, 
                                 gain=cfg["calib_gain"], 
                                 length=10, 
                                 waveform="flat_edge")
                                 
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, 
                                 phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        
        self.synci(200)

    def body(self):
        cfg = self.cfg
        
        # --- Calculate Flat Duration ---
        sigma_edge_cycles = self.us2cycles(cfg["edge_sigma"], gen_ch=cfg["qubit_ch"])
        edge_len_cycles = sigma_edge_cycles * 4
        total_len_cycles = self.us2cycles(cfg["pulse_length"], gen_ch=cfg["qubit_ch"])
        
        flat_len_cycles = total_len_cycles - edge_len_cycles
        
        if flat_len_cycles < 3:
            flat_len_cycles = 3
            
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="flat_top", 
                                 freq=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"]),
                                 phase=0, 
                                 gain=cfg["calib_gain"], 
                                 length=flat_len_cycles,
                                 waveform="flat_edge")
                                 
        self.pulse(ch=cfg["qubit_ch"])
        self.sync_all(self.us2cycles(0.05))
        
        self.measure(pulse_ch=cfg["ro_ch"], adcs=[0], adc_trig_offset=cfg["adc_trig_offset"],
                     wait=True, syncdelay=self.us2cycles(cfg["relax_delay"]))

# ======================================================
# 2. EXECUTION CONFIG
# ======================================================

# --- SWEEP SETTINGS ---
# Example: 10 points from 5000 to 30000 gain
GAIN_SWEEP = np.linspace(50, 800, 5, dtype=int) 
EDGE_SIGMA_US = 0.043 

start_time = 0.05
end_time = 2    
n_points = 100
time_sweep = np.linspace(start_time, end_time, n_points)

expt_cfg = {
    "reps": 100,
    "relax_delay": 1200,
    "edge_sigma": EDGE_SIGMA_US,
    "f_ge": qubit_cfg["f_ge"] 
}
config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}

print(f"Starting Rabi Linearity Sweep: {GAIN_SWEEP[0]} to {GAIN_SWEEP[-1]} DAC Units")

# Containers for Summary
measured_freqs = []
measured_errors = []
valid_gains = []

# Fit Function for individual Rabis
def fit_rabi(x, offset, amp, freq, phase, tau):
    return offset + amp * np.cos(2 * np.pi * freq * x + phase) * np.exp(-x/tau)

# ======================================================
# 3. MAIN LOOP (Per Gain)
# ======================================================
for gain_val in tqdm(GAIN_SWEEP, desc="Gain Sweep"):
    config["calib_gain"] = int(gain_val)
    
    # --- Acquire Time Sweep ---
    i_data = []
    q_data = []
    
    for t in time_sweep:
        config["pulse_length"] = float(t)
        prog = FlatTopRabiProgram(soccfg, config)
        res = prog.acquire(soc, load_pulses=True, progress=False)
        avgi = res[0][0][0]
        avgq = res[1][0][0]
        i_data.append(avgi)
        q_data.append(avgq)
        
    amps = np.abs(np.array(i_data) + 1j*np.array(q_data))
    
    # --- Fit Individual Run ---
    sig_ac = amps - np.mean(amps)
    fft_sig = np.abs(np.fft.rfft(sig_ac))
    fft_freqs = np.fft.rfftfreq(len(time_sweep), d=(time_sweep[1]-time_sweep[0]))
    guess_freq = fft_freqs[1 + np.argmax(fft_sig[1:])]
    
    p0 = [np.mean(amps), (np.max(amps)-np.min(amps))/2, guess_freq, 0, time_sweep[-1]*2]
    
    try:
        popt, pcov = sciopt.curve_fit(fit_rabi, time_sweep, amps, p0=p0, maxfev=2000)
        perr = np.sqrt(np.diag(pcov))
        
        freq_val = popt[2]
        freq_err = perr[2]
        
        fit_curve = fit_rabi(time_sweep, *popt)
        fit_success = True
    except:
        freq_val = 0
        freq_err = 0
        fit_curve = np.zeros_like(time_sweep)
        fit_success = False

    # Store for Summary
    measured_freqs.append(freq_val)
    measured_errors.append(freq_err)
    valid_gains.append(gain_val)

    # --- Plot Individual Run ---
    fig_single = plt.figure(figsize=(8, 5))
    plt.title(f"Time Rabi | Gain: {gain_val} | f = {freq_val:.3f} MHz")
    plt.plot(time_sweep, amps, 'o', label="Data")
    if fit_success:
        plt.plot(time_sweep, fit_curve, 'r-', label="Fit")
    plt.xlabel("Pulse Length (us)")
    plt.ylabel("Amp (a.u.)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # --- Save Individual Run ---
    single_data = {
        "Time": time_sweep,
        "Amp": amps,
        "I_raw": i_data,
        "Q_raw": q_data,
        "Fit_Curve": fit_curve
    }
    # Update config with specific result
    config['fit_freq'] = freq_val
    
    save_experiment_data(single_data, config, fig_single, f"Rabi_Gain_{gain_val}", r'C:\_Data')
    
    # Close Plot to save memory
    plt.close(fig_single)

# ======================================================
# 4. SUMMARY ANALYSIS & PLOTTING
# ======================================================
gains_arr = np.array(valid_gains)
freqs_arr = np.array(measured_freqs)
errs_arr = np.array(measured_errors)

# Filter out failed fits
mask = freqs_arr > 0.1 # Filter DC results
g_valid = gains_arr[mask]
f_valid = freqs_arr[mask]
e_valid = errs_arr[mask]

# Linear Fit (y = mx + c)
def lin_func(x, m, c):
    return m * x + c

try:
    popt_lin, pcov_lin = sciopt.curve_fit(lin_func, g_valid, f_valid)
    slope = popt_lin[0]
    intercept = popt_lin[1]
    fit_line = lin_func(g_valid, slope, intercept)
    label_fit = f"Slope = {slope*1000:.5f} kHz/DAC"
    
    print("\n" + "="*40)
    print(f"LINEARITY RESULT: {slope*1000:.4f} kHz per DAC Unit")
    print("="*40)
except:
    slope = 0
    fit_line = np.zeros_like(g_valid)
    label_fit = "Fit Failed"

# --- Plot Summary ---
fig_sum = plt.figure(figsize=(10, 6))
plt.title(f"Rabi Linearity Summary")
plt.errorbar(g_valid, f_valid, yerr=e_valid, fmt='o', label="Measured Data")


#[Image of linearity plot with error bars]

plt.plot(g_valid, fit_line, 'r--', label=label_fit)
plt.xlabel("DAC Gain")
plt.ylabel("Rabi Frequency (MHz)")
plt.legend()
plt.grid(True, alpha=0.3)

# --- Save Summary ---
summary_data = {
    "Gain_Sweep": gains_arr,
    "Freq_MHz": freqs_arr,
    "Freq_Err": errs_arr,
    "Slope_MHz_per_Gain": slope,
    "Intercept_MHz": intercept
}

save_experiment_data(summary_data, config, fig_sum, "Rabi_Linearity_Summary", r'C:\_Data')

# Keep Summary Plot Open
plt.show()


#%% Time Rabi with single shot readout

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
            
            # --- FIX: Use Flat Top Pulse for Long Durations ---
            # 1. Define a fixed, small sigma for the edges (e.g. 50ns). 
            #    This keeps waveform memory usage low and constant.
            sigma_edge = self.us2cycles(0.05, gen_ch=cfg["qubit_ch"]) 
            
            # 2. Add the Gaussian edge to memory ONCE
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=sigma_edge, length=sigma_edge*4)
            
            # 3. Calculate the "flat" duration.
            #    Total Pulse Time = Edge Duration (approx 4*sigma) + Flat Duration
            #    So: Flat Duration = Sweep Length - Edge Duration
            edge_len = sigma_edge * 4
            flat_len = int(cfg["pulse_length"] - edge_len)
            
            # Safety: Ensure flat_len is at least 3 ticks (hardware minimum)
            if flat_len < 3:
                flat_len = 3

            self.set_pulse_registers(ch=cfg["qubit_ch"], style="flat_top", freq=f_ge, phase=0, gain=cfg["qubit_gain"], 
                                     length=flat_len, waveform="qubit")
            # --------------------------------------------------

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
    
    # --- Wrapper Code (Preserved from your request) ---
    start = soccfg.us2cycles(0.02, gen_ch=hw_cfg['qubit_ch']) # Changed start to ~0.02us to fit min edge
    end = soccfg.us2cycles(50, gen_ch=hw_cfg['qubit_ch'])     # Up to 50us
    ntps = 201
    
    
    expt_cfg={
            "qubit_gain":qubit_cfg['pi_gain'],
            "start":start, "step":max([1,(end-start)//ntps]),
            "expts":ntps, "reps": 2000, "rounds":1
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]

    # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])    
    config['qubit_gain'] = config['pi_gain']
    
    config['relax_delay'] = 1200
    
    # config['f_ge'] =4510
    print(config)
        
    results_amp=[]
    results_angle=[]
    results_avgi = []
    for length in tqdm(expt_pts):
        config["pulse_length"]=length
    
        rabi=LengthRabiProgram(soccfg, config)
        avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
        angle = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
        amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
    
        results_amp.append(amp)
        results_angle.append(angle)
        results_avgi.append(avgi[0][0])
        
    results = results_angle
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
    
    # --- IMPROVED FITTING SECTION ---
    results = np.array(results_avgi)
    xs = soccfg.cycles2us(np.array(expt_pts), gen_ch=2)*1000 # Time in ns
    ys = results

    plt.figure()
    plt.subplot(111, title="Length Rabi (Decaying)", xlabel="Pulse length (ns)")
    plt.plot(xs, ys, 'o-', alpha=0.6, label="Data")

    # 1. Define Damped Sine Model
    def fit_decaying_rabi(x, ofs, amp, period, phase, tau):
        return ofs + amp * np.cos(2*np.pi*x/period + phase) * np.exp(-x/tau)

    # 2. Smarter Guessing
    offset_guess = np.mean(ys)
    amp_guess = (np.max(ys) - np.min(ys)) / 2
    
    # FFT to guess frequency
    # This prevents the "flat line" fit by finding the dominant peak
    ft = np.fft.rfft(ys - np.mean(ys))
    freqs = np.fft.rfftfreq(len(ys), d=(xs[1]-xs[0]))
    dominant_freq = freqs[np.argmax(np.abs(ft))]
    period_guess = 1.0 / dominant_freq if dominant_freq > 0 else xs[-1]/2
    
    tau_guess = xs[-1] / 2 # Guess decay is half the window
    phase_guess = 0

    p0 = [offset_guess, amp_guess, period_guess, phase_guess, tau_guess]

    try:
        # Bounds help stability: Period > 0, Tau > 0
        bounds = ([-np.inf, -np.inf, 0, -np.pi, 0], [np.inf, np.inf, np.inf, np.pi, np.inf])
        
        pres, pcov = sciopt.curve_fit(fit_decaying_rabi, xs, ys, p0=p0, bounds=bounds, maxfev=5000)
        
        # Generate smooth curve for plotting
        x_fit = np.linspace(xs[0], xs[-1], 1000)
        y_fit = fit_decaying_rabi(x_fit, *pres)
        
        period = pres[2]
        pi_pulse = period / 2
        T2_rabi = pres[4]
        
        plt.plot(x_fit, y_fit, 'r-', linewidth=2, label=f'Fit: Pi={pi_pulse:.1f}ns, T2_rabi={T2_rabi:.1f}ns')
        print(f"Fit Params: Offset={pres[0]:.2f}, Amp={pres[1]:.2f}, Period={period:.2f}, Phase={pres[3]:.2f}, Tau={T2_rabi:.2f}")
        
    except Exception as e:
        print(f"Fit failed: {e}")
        # Fallback to guess plot
        plt.plot(xs, fit_decaying_rabi(xs, *p0), 'g--', label="Guess (Fit Failed)")

    plt.legend()
    plt.show()
    
    
    
    
    
    
    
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
    start=0
    end=20000
    npts=100
    
    expt_cfg={
            "start":start, "step":(end-start)//npts, "expts":npts, "reps": 1, 
            "rounds":500
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['qubit_ch'] = config['qubit2_ch']
    # config['sigma'] = soccfg.us2cycles(2, gen_ch=config['qubit_ch'])
    # config['ro_gain'] = config['ro_gain']
    config['relax_delay'] = 1200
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
    ys= phase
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


#%% Power Rabi (new code)

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import scipy.optimize as sciopt
import os
import time
import h5py
import json
from single_qubit import Power_Rabi

# ======================================================
# 0. HELPER CLASSES & FUNCTIONS
# ======================================================

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32,
                              np.float64)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

def save_experiment_data(data_dict, config_dict, fig, exp_name, base_path):
    date = time.localtime()
    timestamp = time.strftime('%Y%m%d_%H%M%S', date)
    day_folder = time.strftime('%Y%m%d', date)
    
    data_path = os.path.join(base_path, 'data', day_folder)
    img_path = os.path.join(base_path, 'images', day_folder)
    os.makedirs(data_path, exist_ok=True)
    os.makedirs(img_path, exist_ok=True)
    
    filename_base = f"{timestamp}_{exp_name}"
    
    if fig is not None:
        fig_fn = os.path.join(img_path, filename_base + ".png")
        fig.savefig(fig_fn)
        print(f"Saved Image: {fig_fn}")

    h5_fn = os.path.join(data_path, filename_base + ".h5")
    with h5py.File(h5_fn, "w") as f:
        for key, value in data_dict.items():
            f.create_dataset(key, data=value)
    print(f"Saved H5 Data: {h5_fn}")

    json_fn = os.path.join(data_path, filename_base + ".json")
    with open(json_fn, 'w') as f:
        json.dump(config_dict, f, cls=NumpyEncoder, indent=4)
    print(f"Saved JSON Config: {json_fn}")

# --- Fit Functions ---
def cos_fit_func(x, offset, amp, period, phase):
    return offset + amp * np.cos(2 * np.pi * x / period + phase)

# ======================================================
# 1. EXPERIMENT & ACQUISITION
# ======================================================

start = 0
end = 20000
npts = 100

expt_cfg = {
    "start": start, 
    "step": (end - start) // npts, 
    "expts": npts, 
    "reps": 1, 
    "rounds": 500
}

config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}
config['relax_delay'] = 1200

print(f"Running Power Rabi...")

rabi = Power_Rabi.AmplitudeRabiProgram(soccfg, config)
x_pts, avgi, avgq = rabi.acquire(soc, load_pulses=True, progress=True)

# Data Processing
I_data = avgi[0][0]
Q_data = avgq[0][0]
mag_data = np.abs(I_data + 1j * Q_data)
# Unwrap phase is usually better for fitting if there are jumps, 
# but for Rabi oscillations 'angle' is typically fine.
phase_data = np.angle(I_data + 1j * Q_data, deg=True) 
xs = x_pts

# ======================================================
# 2. FITTING (MAGNITUDE & PHASE)
# ======================================================

# --- A. Magnitude Fit (Cosine) ---
ys_mag = mag_data 
ys_centered = ys_mag - np.mean(ys_mag)
fft_ys = np.abs(np.fft.fft(ys_centered))
fft_freqs = np.fft.fftfreq(len(ys_mag), d=(xs[1] - xs[0]))
peak_idx = np.argmax(fft_ys[1:]) + 1 
guess_period = 1 / np.abs(fft_freqs[peak_idx])
guess_amp = (np.max(ys_mag) - np.min(ys_mag)) / 2
guess_ofs = np.mean(ys_mag)

p0_mag = [guess_ofs, guess_amp, guess_period, 0]

try:
    popt_mag, _ = sciopt.curve_fit(cos_fit_func, xs, ys_mag, p0=p0_mag)
    
    # Calculate derived metrics
    mag_pi_gain = popt_mag[2] / 2
    fit_contrast = np.abs(popt_mag[1]) * 2
    
    # Calculate Residuals
    mag_fit_curve = cos_fit_func(xs, *popt_mag)
    mag_residuals = ys_mag - mag_fit_curve
    
    # Save to Config
    config['fit_mag_pi_gain'] = pi_gain
    config['fit_mag_contrast'] = fit_contrast
    config['fit_mag_period'] = popt_mag[2]
    config['fit_mag_amp'] = popt_mag[1]
    config['fit_mag_offset'] = popt_mag[0]
    config['fit_mag_successful'] = True
    print(f"Mag Fit: Pi Gain = {pi_gain:.1f}")

except Exception as e:
    print(f"Mag Fit Failed: {e}")
    popt_mag = p0_mag
    mag_fit_curve = np.zeros_like(xs)
    mag_residuals = np.zeros_like(xs)
    config['fit_mag_successful'] = False


# --- B. Phase Fit (Cosine) ---
# We use the period found in the Magnitude fit as a strong initial guess
try:
    if config['fit_mag_successful']:
        initial_period = popt_mag[2]
    else:
        initial_period = guess_period

    p0_phase = [np.mean(phase_data), (np.max(phase_data)-np.min(phase_data))/2, initial_period, 0]
    
    popt_phase, _ = sciopt.curve_fit(cos_fit_func, xs, phase_data, p0=p0_phase)
    
    # Derived Metrics
    phase_pi_gain = popt_phase[2] / 2
    phase_fit_curve = cos_fit_func(xs, *popt_phase)
    phase_residuals = phase_data - phase_fit_curve
    
    config['fit_phase_pi_gain'] = phase_pi_gain
    config['fit_phase_amp'] = popt_phase[1]
    config['fit_phase_period'] = popt_phase[2]
    config['fit_phase_offset'] = popt_phase[0]
    config['fit_phase_successful'] = True
    print(f"Phase Fit: Amp = {popt_phase[1]:.2f}, Pi Gain = {phase_pi_gain:.1f}")
    
except Exception as e:
    print(f"Phase Fit Failed: {e}")
    popt_phase = [0,0,1,0]
    phase_fit_curve = np.zeros_like(xs)
    phase_residuals = np.zeros_like(xs)
    config['fit_phase_successful'] = False
    phase_pi_gain = 0.0


# ======================================================
# 3. PLOTTING (4 PANELS)
# ======================================================
fig = plt.figure(figsize=(10, 12)) # Taller figure for 4 plots
gs = gridspec.GridSpec(4, 1, height_ratios=[2, 1, 2, 1]) 
# Structure: Mag Data, Mag Resid, Phase Data, Phase Resid

# --- Panel 1: Magnitude Data ---
ax1 = plt.subplot(gs[0])
title_str = f"Power Rabi | Pi Gain(Mag): {mag_pi_gain:.1f} | Pi Gain(Phase): {phase_pi_gain:.1f}"
ax1.set_title(title_str)

ax1.plot(xs, mag_data, 'o', color='tab:blue', alpha=0.6, label="Data")
if config.get('fit_mag_successful'):
    x_fine = np.linspace(xs[0], xs[-1], 1000)
    ax1.plot(x_fine, cos_fit_func(x_fine, *popt_mag), 'k-', lw=2, 
             label=f"Fit (Contrast: {config['fit_mag_contrast']:.3f})")
ax1.set_ylabel("Magnitude (a.u.)")
ax1.legend()
ax1.grid(True, alpha=0.3)
plt.setp(ax1.get_xticklabels(), visible=False) # Hide x-ticks

# --- Panel 2: Magnitude Residuals ---
ax2 = plt.subplot(gs[1], sharex=ax1)
ax2.plot(xs, mag_residuals, '.-', color='tab:grey', alpha=0.8)
ax2.axhline(0, color='k', linestyle='--', linewidth=1)
ax2.set_ylabel("Mag Residues")
ax2.grid(True, alpha=0.3)
plt.setp(ax2.get_xticklabels(), visible=False) # Hide x-ticks

# --- Panel 3: Phase Data ---
ax3 = plt.subplot(gs[2], sharex=ax1)
ax3.plot(xs, phase_data, 'o', color='tab:orange', alpha=0.5, label="Phase Data")
if config.get('fit_phase_successful'):
    ax3.plot(x_fine, cos_fit_func(x_fine, *popt_phase), 'r--', lw=2,
             label=f"Cos Fit (Amp: {popt_phase[1]:.1f}$^\circ$)")
ax3.set_ylabel("Phase (deg)")
ax3.legend()
ax3.grid(True, alpha=0.3)
plt.setp(ax3.get_xticklabels(), visible=False) # Hide x-ticks

# --- Panel 4: Phase Residuals ---
ax4 = plt.subplot(gs[3], sharex=ax1)
ax4.plot(xs, phase_residuals, '.-', color='tab:grey', alpha=0.8)
ax4.axhline(0, color='k', linestyle='--', linewidth=1)
ax4.set_ylabel("Phase Residues")
ax4.set_xlabel("Gain (DAC units)")
ax4.grid(True, alpha=0.3)

plt.tight_layout()

# ======================================================
# 4. SAVING
# ======================================================
print("\n=== Saving Experiment Data ===")

data_arrays = {
    "Gains": xs,
    "Mag": mag_data,
    "Phase": phase_data,
    "Mag_Residues": mag_residuals,
    "Phase_Residues": phase_residuals,
    "I_raw": I_data,
    "Q_raw": Q_data,
    "Fit_Mag_Curve": mag_fit_curve,
    "Fit_Phase_Curve": phase_fit_curve
}

save_experiment_data(data_arrays, config, fig, "Power_Rabi", r'C:\_Data')

plt.show()
plt.close(fig)
print("Done.")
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
    start= 0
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
    config['relax_delay'] = 800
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
alpha_values = np.linspace(-20, 20, 21)  # 21 points from -2 to 2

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
alpha_values = np.linspace(-.8, 1, 15)  # 21 points from -2 to 2


# X is X_pi; Y is Y_pi; I is identity; 
# P is X_pi/2; p is Y_pi/2; N is X_-pi/2; n is Y_-pi/2
# Define sequences
sequence_1 = ['PY']  # X_pi/2 + Y_pi
sequence_2 = ['pX']  # Y_pi/2 + X_pi

# Experiment configuration (fixed parameters)
expt_cfg_base = {
    "reps": 1,
    "relax_delay": 1200,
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
    sweep_list = np.linspace(246.8, 45,1) 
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
            
            # readout_cfg['ro_gain'] = 2000
            # readout_cfg['ro_gain'] = 15000
            # readout_cfg['ro_length'] = 2000
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = 49.2
            # readout_cfg['f_res'] = sweep_item
            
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
    
    expt_cfg={ "start":0, "step":5, "expts":100, "reps": 1,
        "relax_delay":1200,"rounds": 1000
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
    # ax0.set_ylabel('avgi [0][0]')
    ax0.set_ylabel('phase')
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



#%% T1 (new code)


import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import scipy.optimize as sciopt
import os
import time
import h5py
import json
from single_qubit import T1

# ======================================================
# 0. HELPER CLASSES & FUNCTIONS
# ======================================================

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32,
                              np.float64)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

def save_experiment_data(data_dict, config_dict, fig, exp_name, base_path):
    date = time.localtime()
    timestamp = time.strftime('%Y%m%d_%H%M%S', date)
    day_folder = time.strftime('%Y%m%d', date)
    
    data_path = os.path.join(base_path, 'data', day_folder)
    img_path = os.path.join(base_path, 'images', day_folder)
    os.makedirs(data_path, exist_ok=True)
    os.makedirs(img_path, exist_ok=True)
    
    filename_base = f"{timestamp}_{exp_name}"
    
    if fig is not None:
        fig_fn = os.path.join(img_path, filename_base + ".png")
        fig.savefig(fig_fn)
        # print(f"Saved Image: {fig_fn}")

    h5_fn = os.path.join(data_path, filename_base + ".h5")
    with h5py.File(h5_fn, "w") as f:
        for key, value in data_dict.items():
            f.create_dataset(key, data=value)
    # print(f"Saved H5 Data: {h5_fn}")

    json_fn = os.path.join(data_path, filename_base + ".json")
    with open(json_fn, 'w') as f:
        json.dump(config_dict, f, cls=NumpyEncoder, indent=4)
    # print(f"Saved JSON Config: {json_fn}")
    
    return filename_base

# --- Fit Function ---
def t1_decay_func(x, offset, amp, tau):
    return offset + amp * np.exp(-x / tau)

# ======================================================
# 1. EXPERIMENT LOOP
# ======================================================

N = 1  # Number of repetitions for T1 statistics
T1_list = []

print(f"Starting T1 Sequence. Total Runs: {N}")

for irun in range(N):
    expt_cfg = {
        "start": 0, 
        "step": 5, 
        "expts": 100, 
        "reps": 1,
        "relax_delay": 1200,
        "rounds": 1000
    }
    
    config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1) # Uncomment if needed
    
    # Run Experiment
    t1p = T1.T1Program(soccfg, config)
    x_pts, avgi, avgq = t1p.acquire(soc, load_pulses=True, progress=False) # Progress bar off for loops
    
    # Process Data
    I_data = avgi[0][0]
    Q_data = avgq[0][0]
    
    # We use Phase for Fluxonium T1 usually, or Magnitude. 
    # Adapting your logic: using Phase
    phase_data = np.angle(np.exp(1j*1)*(I_data+1j*Q_data), deg=True)
    mag_data = np.abs(I_data + 1j*Q_data)
    
    # Define what we fit (ys)
    xs = x_pts
    ys = mag_data
    
    # ======================================================
    # 2. FITTING
    # ======================================================
    # Guess parameters: Offset, Amp, Tau
    # Tau guess: Length of sweep / 4 is usually a safe bet
    p0 = [ys[-1], ys[0]-ys[-1], xs[-1]/4] 
    
    try:
        popt, pcov = sciopt.curve_fit(t1_decay_func, xs, ys, p0=p0)
        
        # Calculate derived metrics
        t1_val = popt[2]
        t1_err = np.sqrt(np.diag(pcov))[2]
        
        fit_curve = t1_decay_func(xs, *popt)
        residuals = ys - fit_curve
        
        # Update Config
        config['fit_tau'] = t1_val
        config['fit_tau_err'] = t1_err
        config['fit_amp'] = popt[1]
        config['fit_offset'] = popt[0]
        config['fit_successful'] = True
        
        T1_list.append(t1_val)
        print(f"Run {irun+1}/{N} | T1 = {t1_val:.2f} us")

    except Exception as e:
        print(f"Run {irun+1}/{N} | Fit Failed: {e}")
        popt = p0
        fit_curve = np.zeros_like(xs)
        residuals = np.zeros_like(xs)
        config['fit_successful'] = False
        t1_val = 0
        T1_list.append(0)

    # ======================================================
    # 3. PLOTTING
    # ======================================================
    fig = plt.figure(figsize=(10, 8))
    gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1]) 
    
    # Panel 1: Data + Fit
    ax0 = plt.subplot(gs[0])
    ax0.set_title(f"T1 Measurement | Run {irun+1}")
    ax0.plot(xs, ys, "o", color='tab:blue', alpha=0.6, label="Data")
    
    if config.get('fit_successful'):
        x_fine = np.linspace(xs[0], xs[-1], 1000)
        ax0.plot(x_fine, t1_decay_func(x_fine, *popt), 'k-', lw=2, 
                 label=f"Fit: T1 = {t1_val:.2f} $\mu$s")
        
    ax0.set_ylabel("Phase (deg)")
    ax0.legend()
    ax0.grid(True, alpha=0.3)
    plt.setp(ax0.get_xticklabels(), visible=False)

    # Panel 2: Residuals
    ax1 = plt.subplot(gs[1], sharex=ax0)
    ax1.plot(xs, residuals, '.-', color='tab:grey', alpha=0.8)
    ax1.axhline(0, color='k', linestyle='--', linewidth=1)
    ax1.set_ylabel("Residues")
    ax1.set_xlabel("Delay ($\mu$s)")
    ax1.grid(True, alpha=0.3)

    plt.tight_layout()

    # ======================================================
    # 4. SAVING
    # ======================================================
    data_arrays = {
        "Delay": xs,
        "Phase": phase_data,
        "Mag": mag_data,
        "I_raw": I_data,
        "Q_raw": Q_data,
        "Fit_Curve": fit_curve,
        "Residuals": residuals
    }
    
    save_experiment_data(data_arrays, config, fig, "T1_Decay", r'C:\_Data')
    
    # Clean up memory if running huge loops
    if N > 1:
        plt.close(fig)
    else:
        plt.show()

# ======================================================
# 5. SUMMARY PLOT (If N > 1)
# ======================================================
if N > 1:
    T1_array = np.array(T1_list)
    # Filter out 0s from failed fits
    T1_clean = T1_array[T1_array > 0]
    
    mean_T1 = np.mean(T1_clean)
    std_T1 = np.std(T1_clean)
    
    fig_sum, ax_sum = plt.subplots(figsize=(10,6))
    ax_sum.plot(T1_clean, 'o-', markerfacecolor='white', lw=1.5)
    ax_sum.axhline(mean_T1, color='r', linestyle='--', label=f"Mean: {mean_T1:.2f} $\mu$s")
    ax_sum.fill_between(range(len(T1_clean)), mean_T1 - std_T1, mean_T1 + std_T1, color='r', alpha=0.1, label=f"Std: {std_T1:.2f} $\mu$s")
    
    ax_sum.set_title(f"T1 Stability Check ({len(T1_clean)} runs)")
    ax_sum.set_xlabel("Run Number")
    ax_sum.set_ylabel("T1 Time ($\mu$s)")
    ax_sum.legend()
    ax_sum.grid(True, alpha=0.3)
    
    # Save Summary
    summary_data = {"T1_Values": T1_clean}
    summary_config = {"Mean_T1": mean_T1, "Std_T1": std_T1}
    save_experiment_data(summary_data, summary_config, fig_sum, "T1_Stability_Summary", r'C:\_Data')
    plt.show()

    
#%% T1 with active reset

from single_qubit import Active_Reset_T1

N = 1
T1_list = []
for irun in range(N):
    for delay in [10]:
        # time.sleep(5)
        expt_cfg={ "start":0, "step":10, "expts":100, "reps": 1, #When you have active reset , you don't need ~5*T1 relax delay
            "relax_delay":delay,"rounds": 500
            }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        config['ar_delay'] = 300
        
        # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
        print(config)
        t1p=Active_Reset_T1.T1Program(soccfg, config)
        
        x_pts, avgi, avgq = t1p.acquire(soc, load_pulses=True, progress=True, threshold =config["threshold"])
        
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
        ys = avgi[0][1] # measuring on the IQ plane directly
        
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

#%% Spin Locking 

import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as sciopt
import time
import os
from tqdm import tqdm
import qick as qk

# ======================================================
# 1. THE QICK PROGRAM CLASS
# ======================================================

class SpinLockingProgram(qk.AveragerProgram): 
    def initialize(self):
        cfg = self.cfg
        
        # --- Declare Channels ---
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) 
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz']) 
        
        # --- Readout Config ---
        for ch in [0]: 
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res = self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0)
        f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # --- Pulse Definitions ---
        self.pi2_gain = int(cfg["pi_gain"] / 2)
        self.pi_gain = int(cfg["pi_gain"])
        
        if cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            
            
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                          delta=cfg["delta"], alpha=cfg["alpha"])
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_pi", sigma=cfg["sigma"], length=cfg["sigma"]*4,  # <--- NEW
                          delta=cfg["delta"], alpha=cfg["alpha"])
            
            
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        
        self.synci(200) 

    def body(self):
        cfg = self.cfg
        f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
        
        # Calculate Total Lock Duration in Cycles
        total_lock_cycles = self.us2cycles(cfg["lock_length"])
        
        # Define hardware limit (save a few cycles for safety)
        MAX_LEN = 65500 

        # ---------------------------------------------------
        # 1. PREP PULSE: (pi/2) along Y (Phase 90)
        # ---------------------------------------------------
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                 phase=self.deg2reg(90), gain=self.pi2_gain, waveform="qubit_pi2")
        self.pulse(ch=cfg["qubit_ch"])
        
        # ---------------------------------------------------
        # 2. SPIN LOCK PULSE (Chunked for long durations)
        # ---------------------------------------------------
        # Drive along X (Phase 0) to be parallel to state
        
        if total_lock_cycles > 0:
            # Calculate chunks
            num_chunks = total_lock_cycles // MAX_LEN
            remainder = total_lock_cycles % MAX_LEN

            # --- Set up registers for the main chunks ---
            self.set_pulse_registers(ch=cfg["qubit_ch"], 
                                     style="const",         
                                     freq=f_ge, 
                                     phase=self.deg2reg(0), # Phase 0 = X-axis
                                     gain=cfg["lock_gain"],
                                     length=MAX_LEN)

            # Play full chunks back-to-back
            for _ in range(num_chunks):
                self.pulse(ch=cfg["qubit_ch"])
            
            # --- Play the remaining part ---
            if remainder > 3:
                # FIX: You must explicitly provide freq, phase, and gain again here
                # because QICK requires them whenever 'style' is defined.
                self.set_pulse_registers(ch=cfg["qubit_ch"], 
                                         style="const",
                                         freq=f_ge,             # <--- Added
                                         phase=self.deg2reg(0), # <--- Added
                                         gain=cfg["lock_gain"], # <--- Added
                                         length=remainder)
                self.pulse(ch=cfg["qubit_ch"])
        
        # ---------------------------------------------------
        # 3. READOUT MAP: (pi/2) along -Y (Phase 270), along Y (phase 90)
        # ---------------------------------------------------
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                 phase=self.deg2reg(90), gain=self.pi2_gain, waveform="qubit_pi2")
        self.pulse(ch=cfg["qubit_ch"])
        
        self.sync_all(self.us2cycles(0.01)) 
        
        # ---------------------------------------------------
        # 4. INVERSION PULSE: (pi) along X (Phase 0)
        # ---------------------------------------------------
        # This flips |e> (from the map) back to |g>
        if cfg.get("pre_measure_pi_pulse", False):
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                     phase=self.deg2reg(0), gain=self.pi_gain, waveform="qubit_pi")
            self.pulse(ch=cfg["qubit_ch"])
        
        self.sync_all(self.us2cycles(0.05)) 
                
        
        # ---------------------------------------------------
        # 5. MEASURE
        # ---------------------------------------------------
        self.measure(pulse_ch=cfg["ro_ch"], 
                     adcs=[0],
                     adc_trig_offset=cfg["adc_trig_offset"],
                     wait=True,
                     syncdelay=self.us2cycles(cfg["relax_delay"]))



# ======================================================
# 2. THE EXECUTION SCRIPT
# ======================================================

calibrated_lock_gain = 0  # Example: 0 for T2* check, or 1000 for locking

# Correction: Ensure tau_list logic matches your requirements
# sweeping 0 to 80 us
tau_list = np.linspace(0, 50, 50) 

expt_cfg={ 
    "reps": 500,                 
    "relax_delay": 1200,         
    "lock_gain": calibrated_lock_gain,
    "pre_measure_pi_pulse": False, # Set True if you want to flip measurement
}

# Merge with your existing hardware configs
config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}

config["f_ge"]  =1105.7

print(config)

print(f"Starting Spin Locking Experiment...")
print(f"Lock Gain: {config['lock_gain']} (DAC units)")
print(f"Sweep Range: 0 to {tau_list[-1]} us")

# --- The Sweep Loop ---
i_data = []
q_data = []

for tau in tqdm(tau_list):
    # Ensure float for pickle compatibility
    config["lock_length"] = float(tau)
    
    prog = SpinLockingProgram(soccfg, config)
    avgi, avgq = prog.acquire(soc, load_pulses=True, progress=False)
    
    # Save data
    i_data.append(avgi[0][0])
    q_data.append(avgq[0][0])

# ======================================================
# 3. ANALYSIS & PLOTTING (Three Separate Plots)
# ======================================================

# === ANALYSIS CONFIGURATION ===
# Choose: 'T2_RAMSEY' (Damped Oscillation) OR 'T1_DECAY' (Simple Exponential)
FIT_TYPE = 'T2_RAMSEY' 

xs = np.array(tau_list)
i_vals = np.array(i_data)
q_vals = np.array(q_data)

# Calculate Metrics
complex_sig = i_vals + 1j*q_vals
amp_vals = np.abs(complex_sig)
phase_vals = np.angle(complex_sig, deg=True)
phase_vals_unwrapped = np.rad2deg(np.unwrap(np.deg2rad(phase_vals)))

# --- DEFINE FIT FUNCTIONS ---
def fit_ramsey(x, ofs, amp, tau, freq, phi):
    """Damped Sinusoid for T2* / Low Gain fitting"""
    return ofs + amp * np.exp(-x/tau) * np.cos(2*np.pi*freq*x + phi)

def fit_decay(x, ofs, tau, amp):
    """Simple Exponential for Amplitude/T1rho decay"""
    return ofs + amp * np.exp(-x/tau)

def fit_linear(x, slope, intercept):
    """Linear fit for Phase evolution (Detuning)"""
    return slope * x + intercept

# --- HELPER: GUESS PARAMETERS ---
def get_guess(x, y, model):
    if model == 'T2_RAMSEY':
        # Smart Frequency Guess using FFT
        sig_ac = y - np.mean(y)
        fft_sig = np.fft.rfft(sig_ac)
        fft_freqs = np.fft.rfftfreq(len(x), d=(x[1]-x[0]))
        guess_freq = fft_freqs[1 + np.argmax(np.abs(fft_sig[1:]))] # Ignore DC
        return [np.mean(y), (np.max(y)-np.min(y))/2, x[-1]/2, guess_freq, 0]
    elif model == 'T1_DECAY':
        return [np.min(y), x[-1]/2, np.max(y)-np.min(y)]
    elif model == 'LINEAR':
        slope_guess = (y[-1] - y[0]) / (x[-1] - x[0])
        return [slope_guess, y[0]]
    return []

# --- PERFORM FITS ---
def perform_fit(x, y, metric_name):
    # Select Fit Model based on FIT_TYPE and Metric
    if metric_name == 'Phase':
        # Phase is usually linear (detuning) in Ramsey, or drifting linear in T1
        # Fitting a sinusoid to a straight line (unwrapped phase) is unstable.
        model = 'LINEAR'
    else:
        model = FIT_TYPE

    # Get Guess
    p0 = get_guess(x, y, model)
    
    try:
        if model == 'T2_RAMSEY':
            popt, _ = sciopt.curve_fit(fit_ramsey, x, y, p0=p0, maxfev=5000)
            fit_curve = fit_ramsey(x, *popt)
            label = f"Fit: $T_2^*={popt[2]:.2f}\mu s, \Delta f={popt[3]:.3f}$MHz"
        elif model == 'T1_DECAY':
            popt, _ = sciopt.curve_fit(fit_decay, x, y, p0=p0, maxfev=5000)
            fit_curve = fit_decay(x, *popt)
            label = f"Fit: $T_{{1\\rho}}={popt[1]:.2f}\mu s$"
        elif model == 'LINEAR':
            popt, _ = sciopt.curve_fit(fit_linear, x, y, p0=p0, maxfev=5000)
            fit_curve = fit_linear(x, *popt)
            # Convert slope (deg/us) to Frequency (MHz)
            freq_from_phase = np.abs(popt[0]) / 360.0
            label = f"Fit: Slope={popt[0]:.2f}$^o/\mu s$ ($\Delta f \\approx {freq_from_phase:.3f}$ MHz)"
            
        residuals = y - fit_curve
        return fit_curve, residuals, label, popt
    except:
        return np.zeros_like(x), np.zeros_like(x), "Fit Failed", np.zeros(5)

# --- EXECUTE FITS ---
fit_i, res_i, lab_i, popt_i = perform_fit(xs, i_vals, "Raw I")
fit_amp, res_amp, lab_amp, popt_amp = perform_fit(xs, amp_vals, "Amplitude")
fit_ph, res_ph, lab_ph, popt_ph = perform_fit(xs, phase_vals_unwrapped, "Phase")

# --- PLOTTING FUNCTION ---
def create_plot(x, y, fit, res, title, ylabel, fit_label, color):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), height_ratios=[3, 1], sharex=True)
    
    # Data + Fit
    ax1.set_title(title)
    ax1.plot(x, y, 'o', color=color, alpha=0.6, label='Data')
    ax1.plot(x, fit, 'k-', linewidth=2, label=fit_label)
    ax1.set_ylabel(ylabel)
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # Residuals
    ax2.plot(x, res, 's-', color='gray', markersize=4, alpha=0.7)
    ax2.axhline(0, color='k', linestyle='--', linewidth=1)
    ax2.set_ylabel("Residuals")
    ax2.set_xlabel("Lock Duration ($\mu s$)")
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

# Create 3 Separate Figures
fit_desc = "Ramsey" if FIT_TYPE == 'T2_RAMSEY' else "Decay"

fig_i = create_plot(xs, i_vals, fit_i, res_i, 
                    f"Spin Locking ({fit_desc} | Raw I) | Gain={config['lock_gain']}", "Raw I (a.u.)", lab_i, 'tab:blue')

fig_amp = create_plot(xs, amp_vals, fit_amp, res_amp, 
                      f"Spin Locking ({fit_desc} | Amplitude) | Gain={config['lock_gain']}", "Amplitude $\sqrt{I^2+Q^2}$", lab_amp, 'tab:orange')

fig_ph = create_plot(xs, phase_vals_unwrapped, fit_ph, res_ph, 
                     f"Spin Locking (Phase) | Gain={config['lock_gain']}", "Phase (deg)", lab_ph, 'tab:green')

# ======================================================
# 4. SAVE (Using Master Saver)
# ======================================================
packet_data = {
    "times_us": xs,
    "Raw_I": i_vals, "Raw_Q": q_vals, "Amplitude": amp_vals, "Phase": phase_vals_unwrapped,
    "Fit_I": fit_i, "Fit_Amp": fit_amp, "Fit_Phase": fit_ph
}

# Add Analysis Metadata
config['FIT_TYPE'] = FIT_TYPE
if FIT_TYPE == 'T2_RAMSEY':
    config['fit_t2_star'] = popt_i[2] if len(popt_i) > 2 else 0
else:
    config['fit_t1rho'] = popt_i[1] if len(popt_i) > 1 else 0

# Save Plots
save_experiment_data(packet_data, config, fig_i, f"T1rho_RawI_Gain{config['lock_gain']}", r'C:\_Data')
save_experiment_data(packet_data, config, fig_amp, f"T1rho_Amp_Gain{config['lock_gain']}", r'C:\_Data')
save_experiment_data(packet_data, config, fig_ph, f"T1rho_Phase_Gain{config['lock_gain']}", r'C:\_Data')

plt.show()


    
#%% Spin locking gain sweep v2

import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as sciopt
import time
import os
from tqdm import tqdm
import qick as qk

# === IMPORT YOUR SAVER ===
import sys
# Update this path to where your utils.py actually lives
utils_path = r"C:\qick_scripts\Tanvir_qick_v1_codes\single_qubit_transmon"
if utils_path not in sys.path:
    sys.path.append(utils_path)
try:
    from utils import save_experiment_data
except ImportError:
    print("Warning: Could not import save_experiment_data. Saving will fail.")

# ======================================================
# 1. THE QICK PROGRAM (With Conditional Pi Pulse)
# ======================================================
class SpinLockingProgram(qk.AveragerProgram): 
    def initialize(self):
        cfg = self.cfg
        
        # --- Declare Channels ---
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) 
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz']) 
        
        # --- Readout Config ---
        for ch in [0]: 
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res = self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0)
        f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # --- Pulse Definitions ---
        # Explicitly cast to int to ensure compatibility
        self.pi2_gain = int(cfg["pi_gain"] / 2)
        self.pi_gain = int(cfg["pi_gain"])
        
        if cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                          delta=cfg["delta"], alpha=cfg["alpha"])
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_pi", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                          delta=cfg["delta"], alpha=cfg["alpha"])
            
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        
        self.synci(200) 

    def body(self):
        cfg = self.cfg
        f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
        total_lock_cycles = self.us2cycles(cfg["lock_length"])
        MAX_LEN = 65500 

        # 1. PREP PULSE (Y/2)
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                 phase=self.deg2reg(90), gain=self.pi2_gain, waveform="qubit_pi2")
        self.pulse(ch=cfg["qubit_ch"])
        
        # 2. LOCK PULSE (X)
        if total_lock_cycles > 0:
            num_chunks = total_lock_cycles // MAX_LEN
            remainder = total_lock_cycles % MAX_LEN
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, 
                                     phase=self.deg2reg(0), gain=cfg["lock_gain"], length=MAX_LEN)
            for _ in range(num_chunks):
                self.pulse(ch=cfg["qubit_ch"])
            if remainder > 3:
                self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, 
                                         phase=self.deg2reg(0), gain=cfg["lock_gain"], length=remainder)
                self.pulse(ch=cfg["qubit_ch"])
        
        # 3. MAP PULSE (Y/2)
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                 phase=self.deg2reg(90), gain=self.pi2_gain, waveform="qubit_pi2")
        self.pulse(ch=cfg["qubit_ch"])
        self.sync_all(self.us2cycles(0.01)) 

        # 4. CONDITIONAL PI PULSE
        if cfg.get("pre_measure_pi_pulse", False):
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                     phase=self.deg2reg(0), gain=self.pi_gain, waveform="qubit_pi")
            self.pulse(ch=cfg["qubit_ch"])

        self.sync_all(self.us2cycles(0.05)) 
        
        # 5. MEASURE
        self.measure(pulse_ch=cfg["ro_ch"], adcs=[0], adc_trig_offset=cfg["adc_trig_offset"],
                     wait=True, syncdelay=self.us2cycles(cfg["relax_delay"]))


# ======================================================
# 2. SWEEP EXECUTION & PLOTTING
# ======================================================

# --- Settings ---
# Gain Sweep: 10 to 1000
gain_sweep_list = np.linspace(1000, 30000, 50, dtype=int)
# Time Sweep: 0 to 50 us (High Res for low gain)
tau_list = np.linspace(0, 1000, 100) 

expt_cfg={ 
    "reps": 1000,                  
    "relax_delay": 1200,          
}
# Merge Configs (Assuming hw_cfg, readout_cfg, qubit_cfg exist in your workspace)
config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}

# --- Fit Function ---
def fit_decay(x, ofs, tau, amp):
    return ofs + amp * np.exp(-x/tau)

# --- Master Containers for Final HDF5 Save ---
master_I_std = []   # Standard (No Pi)
master_Q_std = []
master_I_inv = []   # Inverted (With Pi)
master_Q_inv = []
fit_results_T1rho = []

print(f"Starting Comparison Sweep: {len(gain_sweep_list)} Gains")

# --- THE OUTER LOOP (GAIN) ---
for gain in tqdm(gain_sweep_list, desc="Gain Sweep"):
    # FIX: Cast numpy type to python int to bypass pickle error
    config['lock_gain'] = int(gain)
    
    # Storage for this specific gain
    data_std_I, data_std_Q = [], []
    data_inv_I, data_inv_Q = [], []
    
    # --- THE INNER LOOP (Standard vs Inverted) ---
    for use_pi in [False, True]:
        config['pre_measure_pi_pulse'] = bool(use_pi) # Ensure python bool
        
        # --- THE TIME LOOP ---
        # (Use leave=False to clear bar)
        desc = f"G={gain} | Pi={use_pi}"
        for tau in tau_list:
            # FIX: Cast numpy float to python float
            config["lock_length"] = float(tau)
            
            prog = SpinLockingProgram(soccfg, config)
            # Acquiring...
            # Note: Ensure this matches your QICK version's return format
            # Standard QICK:
            avgi, avgq = prog.acquire(soc, load_pulses=True, progress=False)
            
            # Extract single point
            ival = avgi[0][0]
            qval = avgq[0][0]
            
            if use_pi:
                data_inv_I.append(ival)
                data_inv_Q.append(qval)
            else:
                data_std_I.append(ival)
                data_std_Q.append(qval)

    # --- PROCESS DATA FOR THIS GAIN ---
    xs = np.array(tau_list)
    
    # 1. Standard Data (No Pi)
    std_I = np.array(data_std_I)
    std_Q = np.array(data_std_Q)
    # Calculate Phase (+1 rad shift as requested)
    std_C = std_I + 1j*std_Q
    std_Ph = np.angle(std_C * np.exp(1j*1), deg=True)
    
    # 2. Inverted Data (With Pi)
    inv_I = np.array(data_inv_I)
    inv_Q = np.array(data_inv_Q)
    inv_C = inv_I + 1j*inv_Q
    inv_Ph = np.angle(inv_C * np.exp(1j*1), deg=True)

    # --- FITTING (Fit AVGI) ---
    # Guess: [Mean, HalfTime, Range]
    p0_std = [std_I.mean(), xs[-1]/2, std_I.max()-std_I.min()]
    try:
        popt_std, _ = sciopt.curve_fit(fit_decay, xs, std_I, p0_std, maxfev=2000)
        t1rho_std = popt_std[1]
    except:
        popt_std = p0_std
        t1rho_std = 0
        
    p0_inv = [inv_I.mean(), xs[-1]/2, inv_I.max()-inv_I.min()]
    try:
        popt_inv, _ = sciopt.curve_fit(fit_decay, xs, inv_I, p0_inv, maxfev=2000)
        t1rho_inv = popt_inv[1]
    except:
        popt_inv = p0_inv
        t1rho_inv = 0
        
    # Store for Summary
    master_I_std.append(std_I)
    master_Q_std.append(std_Q)
    master_I_inv.append(inv_I)
    master_Q_inv.append(inv_Q)
    fit_results_T1rho.append(t1rho_std)

    # --- PLOTTING (The Comparison Plot) ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # Subplot 1: AVGI (Amplitude)
    ax1.set_title(f"Spin Lock Comparison | Gain={gain}")
    
    # Plot Standard
    ax1.plot(xs, std_I, 'o', color='tab:blue', alpha=0.5, label="No Pi (Std)")
    ax1.plot(xs, fit_decay(xs, *popt_std), '-', color='tab:blue', label=f"Fit: {t1rho_std:.1f} us")
    
    # Plot Inverted
    ax1.plot(xs, inv_I, 's', color='tab:red', alpha=0.5, label="With Pi (Inv)")
    ax1.plot(xs, fit_decay(xs, *popt_inv), '-', color='tab:red', label=f"Fit: {t1rho_inv:.1f} us")
    
    ax1.set_ylabel("Raw I (a.u.)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Subplot 2: PHASE (+57.3 deg shift)
    # Note: We fit Phase too? Usually phase is linear or noisy. Just plotting here.
    ax2.plot(xs, std_Ph, 'o-', color='tab:blue', alpha=0.6, label="Phase (No Pi)")
    ax2.plot(xs, inv_Ph, 's-', color='tab:red', alpha=0.6, label="Phase (With Pi)")
    
    ax2.set_ylabel("Phase (+57.3$^\circ$)")
    ax2.set_xlabel("Lock Duration (us)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save Individual Plot
    # We construct a temporary dict just to pass to the saver for this specific gain
    step_data = {
        "times_us": xs,
        "Std_I": std_I, "Std_Phase": std_Ph,
        "Inv_I": inv_I, "Inv_Phase": inv_Ph
    }
    # Save Image + H5 for this step
    save_experiment_data(step_data, config, fig, f"T1rho_Comp_Gain{gain}", r'C:\_Data')
    plt.close(fig) # Close to save memory

# ======================================================
# 3. FINAL SUMMARY SAVE
# ======================================================
print("\n=== Saving Master Dataset ===")

# Convert lists of arrays to matrices
summary_data = {
    "Gains": gain_sweep_list,
    "Times_us": xs,
    "T1rho_Std_us": np.array(fit_results_T1rho),
    
    # The Big 2D Matrices (Gain x Time)
    "Matrix_I_Std": np.array(master_I_std),
    "Matrix_Q_Std": np.array(master_Q_std),
    "Matrix_I_Inv": np.array(master_I_inv),
    "Matrix_Q_Inv": np.array(master_Q_inv),
}

# Save the master file
save_experiment_data(summary_data, config, None, "Summary_T1rho_Comparison_Full", r'C:\_Data')
print("Done.")



#%% spin locking gain sweep v3

import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as sciopt
import time
import os
import sys
from tqdm import tqdm
import qick as qk

# === IMPORT YOUR SAVER ===
# Update this path to where your utils.py actually lives
utils_path = r"C:\qick_scripts\Tanvir_qick_v1_codes\single_qubit_transmon"
if utils_path not in sys.path:
    sys.path.append(utils_path)
try:
    from utils import save_experiment_data
except ImportError:
    print("Warning: Could not import save_experiment_data. Saving will fail.")

# ======================================================
# 1. CONFIGURATION & CALIBRATION
# ======================================================

# --- RABI CALIBRATION FROM YOUR IMAGE ---
# Slope = 2.80820 kHz per DAC unit
# Omega (MHz) = (Gain * Slope) / 1000
# Gain = (Omega_MHz * 1000) / Slope
RABI_SLOPE = 2.80820 

# --- EXPERIMENT TYPE ---
# Set this to True to run the Robust Rotary Echo sequence (SL-5 style)
# Set to False for Standard Spin Locking (SL-3 style)
USE_ROTARY_ECHO = False 

# ======================================================
# 2. THE QICK PROGRAM
# ======================================================
class SpinLockingProgram(qk.AveragerProgram): 
    def initialize(self):
        cfg = self.cfg
        
        # --- Declare Channels ---
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) 
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz']) 
        
        # --- Readout ---
        for ch in [0]: 
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res = self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0)
        f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # --- Pulse Params ---
        self.pi2_gain = int(cfg["pi_gain"] / 2)
        self.pi_gain = int(cfg["pi_gain"])
        self.lock_gain = int(cfg["lock_gain"]) 
        
        # Standard Gaussian/DRAG definitions
        if cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                          delta=cfg["delta"], alpha=cfg["alpha"])
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_pi", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                          delta=cfg["delta"], alpha=cfg["alpha"])
            
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        self.synci(200) 

    def body(self):
        cfg = self.cfg
        f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
        total_lock_cycles = self.us2cycles(cfg["lock_length"])
        MAX_LEN = 65500 # QICK max pulse length limit

        # ----------------------------------------
        # A. PREP (Y/2) -> State to X
        # ----------------------------------------
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                 phase=self.deg2reg(90), gain=self.pi2_gain, waveform="qubit_pi2")
        self.pulse(ch=cfg["qubit_ch"])
        
        # ----------------------------------------
        # B. SPIN LOCKING BLOCK
        # ----------------------------------------
        if total_lock_cycles > 0:
            if cfg.get("use_rotary_echo", False):
                # === ROTARY ECHO SEQUENCE ===
                # Lock(t/2) - Pi - Lock(t/2)
                # This cancels first-order inhomogeneity in the Rabi drive amplitude.
                
                half_cycles = total_lock_cycles // 2
                
                # 1. First Half Lock
                self.play_long_pulse(f_ge, half_cycles, self.lock_gain, phase_deg=0)
                
                # 2. Rotary Pi Pulse (Along Lock Axis X)
                self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                         phase=self.deg2reg(0), gain=self.pi_gain, waveform="qubit_pi")
                self.pulse(ch=cfg["qubit_ch"])
                
                # 3. Second Half Lock
                self.play_long_pulse(f_ge, half_cycles, self.lock_gain, phase_deg=0)
                
            else:
                # === STANDARD SEQUENCE ===
                # Just one continuous Lock pulse
                self.play_long_pulse(f_ge, total_lock_cycles, self.lock_gain, phase_deg=0)
        
        # ----------------------------------------
        # C. MAP (Y/2) -> X to Z
        # ----------------------------------------
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                 phase=self.deg2reg(90), gain=self.pi2_gain, waveform="qubit_pi2")
        self.pulse(ch=cfg["qubit_ch"])
        self.sync_all(self.us2cycles(0.01)) 

        # ----------------------------------------
        # D. CONDITIONAL PI (For Contrast/Subtraction)
        # ----------------------------------------
        if cfg.get("pre_measure_pi_pulse", False):
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                     phase=self.deg2reg(0), gain=self.pi_gain, waveform="qubit_pi")
            self.pulse(ch=cfg["qubit_ch"])

        self.sync_all(self.us2cycles(0.05)) 
        self.measure(pulse_ch=cfg["ro_ch"], adcs=[0], adc_trig_offset=cfg["adc_trig_offset"],
                     wait=True, syncdelay=self.us2cycles(cfg["relax_delay"]))

    # Helper to handle pulses longer than 65k cycles
    def play_long_pulse(self, freq_reg, total_cycles, gain, phase_deg):
        MAX_LEN = 65500
        num_chunks = total_cycles // MAX_LEN
        remainder = total_cycles % MAX_LEN
        
        self.set_pulse_registers(ch=self.cfg["qubit_ch"], style="const", freq=freq_reg, 
                                 phase=self.deg2reg(phase_deg), gain=gain, length=MAX_LEN)
        for _ in range(num_chunks):
            self.pulse(ch=self.cfg["qubit_ch"])
        
        if remainder > 3:
            self.set_pulse_registers(ch=self.cfg["qubit_ch"], style="const", freq=freq_reg, 
                                     phase=self.deg2reg(phase_deg), gain=gain, length=remainder)
            self.pulse(ch=self.cfg["qubit_ch"])


# ======================================================
# 3. SWEEP EXECUTION
# ======================================================

# --- Settings ---
# Sweep Rabi Freqs (MHz) - Modify this list as needed
rabi_freqs_mhz = np.linspace(1.0, 5.0, 5) 
# Sweep Time (us)
tau_list = np.linspace(0, 500, 100) 

expt_cfg={ 
    "reps": 500,                  
    "relax_delay": 1200,          
    "use_rotary_echo": USE_ROTARY_ECHO # <--- TOGGLE HERE
}
# Merge Configs (Assuming hw_cfg, readout_cfg, qubit_cfg exist in your workspace)
config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}

# Containers for Matrix Saving
# Structure: Rows = Rabi Freqs, Cols = Time Points
master_results = {
    "Rabi_Freqs_MHz": rabi_freqs_mhz,
    "Times_us": tau_list,
    "Gains_DAC": [],
    "T1rho_Fit_us": [],
    "Sz_Noise_Density": [],
    
    # Raw Data Matrices
    "Matrix_I_Std": [],  # No Pi Pulse
    "Matrix_Q_Std": [],
    "Matrix_I_Inv": [],  # With Pi Pulse
    "Matrix_Q_Inv": [],
    "Matrix_Contrast": [] # (Std - Inv)/2
}

def fit_decay(x, ofs, tau, amp):
    return ofs + amp * np.exp(-x/tau)

print(f"Starting T1rho Sweep | Mode: {'Rotary Echo' if USE_ROTARY_ECHO else 'Standard'}")
print(f"Total Frequencies: {len(rabi_freqs_mhz)}")

for f_rabi in tqdm(rabi_freqs_mhz, desc="Rabi Sweep"):
    # 1. Calculate Gain
    dac_gain = int((f_rabi * 1000) / RABI_SLOPE)
    if dac_gain > 30000: dac_gain = 30000 # Safety clip
    config['lock_gain'] = dac_gain
    master_results["Gains_DAC"].append(dac_gain)
    
    # Temp lists for this frequency
    row_I_std, row_Q_std = [], []
    row_I_inv, row_Q_inv = [], []
    
    # 2. Time Sweep
    for tau in tau_list:
        config["lock_length"] = float(tau)
        
        # A. Standard (No Pi)
        config['pre_measure_pi_pulse'] = False
        prog = SpinLockingProgram(soccfg, config)
        avgi, avgq = prog.acquire(soc, load_pulses=True, progress=False)
        row_I_std.append(avgi[0][0])
        row_Q_std.append(avgq[0][0])
        
        # B. Inverted (With Pi)
        config['pre_measure_pi_pulse'] = True
        prog = SpinLockingProgram(soccfg, config)
        avgi, avgq = prog.acquire(soc, load_pulses=True, progress=False)
        row_I_inv.append(avgi[0][0])
        row_Q_inv.append(avgq[0][0])

    # 3. Process Data for this Row
    row_I_std = np.array(row_I_std)
    row_I_inv = np.array(row_I_inv)
    
    # Calculate Contrast (removes offset drift)
    # Signal = (NoPi - Pi) / 2
    row_contrast = (row_I_std - row_I_inv) / 2.0
    
    # 4. Fit Decay
    p0 = [row_contrast.min(), tau_list[-1]/2, row_contrast.max()-row_contrast.min()]
    try:
        popt, _ = sciopt.curve_fit(fit_decay, tau_list, row_contrast, p0, maxfev=2000)
        t1rho = popt[1]
    except:
        t1rho = 0.0 # Fit failed
    
    # 5. Append to Master
    master_results["Matrix_I_Std"].append(row_I_std)
    master_results["Matrix_Q_Std"].append(row_Q_std)
    master_results["Matrix_I_Inv"].append(row_I_inv)
    master_results["Matrix_Q_Inv"].append(row_Q_inv)
    master_results["Matrix_Contrast"].append(row_contrast)
    master_results["T1rho_Fit_us"].append(t1rho)

# ======================================================
# 4. ANALYSIS & PLOTTING
# ======================================================

# --- Convert lists to numpy arrays for saving ---
for key in master_results:
    master_results[key] = np.array(master_results[key])

# --- Calculate Spectral Density Sz(omega) ---
# Gamma_1rho = 1/T1rho
# Gamma_1rho = 1/(2*T1) + Sz(Omega)
# Sz(Omega) = 1/T1rho - 1/(2*T1)
# NOTE: We assume 1/(2*T1) is negligible or constant. If you know T1, subtract it here.
# Otherwise, we plot the raw rate Gamma_1rho which is the upper bound of Sz.

T1_guess_us = 50.0 # Adjust this if you know your T1
gamma_1_term = 1.0 / (2 * T1_guess_us) 

rates = []
for t_val in master_results["T1rho_Fit_us"]:
    if t_val > 0.1:
        rate = (1.0/t_val) - gamma_1_term
        rates.append(max(rate, 1e-6)) # Avoid negative noise
    else:
        rates.append(1e-6)
master_results["Sz_Noise_Density"] = np.array(rates)

# --- PLOT 1: T1rho vs Rabi Freq ---
fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
label_str = "Rotary Echo" if USE_ROTARY_ECHO else "Standard SpinLock"

ax1.plot(master_results["Rabi_Freqs_MHz"], master_results["T1rho_Fit_us"], 'o-', color='b', label=label_str)
ax1.set_xlabel("Rabi Frequency $\Omega/2\pi$ (MHz)")
ax1.set_ylabel("$T_{1\\rho}$ ($\mu s$)")
ax1.set_title(f"Coherence Time vs Drive Strength\n({label_str})")
ax1.grid(True, alpha=0.3)
ax1.legend()

# --- PLOT 2: Noise Spectral Density Sz ---
ax2.loglog(master_results["Rabi_Freqs_MHz"], master_results["Sz_Noise_Density"], 'o-', color='r', label="$S_z(\omega)$")
# Add 1/f guide
f_ref = master_results["Rabi_Freqs_MHz"]
sz_ref = master_results["Sz_Noise_Density"][0] * (f_ref[0]/f_ref)**1 # 1/f^1 slope
ax2.loglog(f_ref, sz_ref, '--', color='gray', alpha=0.5, label="$1/f$ Trend")

ax2.set_xlabel("Frequency $\omega/2\pi$ (MHz)")
ax2.set_ylabel("$S_z(\omega)$ [1/$\mu s$]")
ax2.set_title("Noise Spectral Density")
ax2.legend()
ax2.grid(True, which="both", alpha=0.3)

plt.tight_layout()

# Save Data
fname_suffix = "Rotary" if USE_ROTARY_ECHO else "Standard"
save_experiment_data(master_results, config, fig1, f"T1rho_Summary_{fname_suffix}", r'C:\_Data')
print("Experiment and Analysis Complete.")


#%% v4

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import scipy.optimize as sciopt
import time
import os
import sys
from tqdm import tqdm
import qick as qk

# === IMPORT YOUR SAVER ===
# Update this path to where your utils.py actually lives
utils_path = r"C:\qick_scripts\Tanvir_qick_v1_codes\single_qubit_transmon"
if utils_path not in sys.path:
    sys.path.append(utils_path)
try:
    from utils import save_experiment_data
except ImportError:
    print("Warning: Could not import save_experiment_data. Saving will fail.")

# ======================================================
# 1. CONFIGURATION & CALIBRATION
# ======================================================

# --- RABI CALIBRATION FROM YOUR IMAGE ---
# Slope = 2.80820 kHz per DAC unit
# Omega (MHz) = (Gain * Slope) / 1000
# Gain = (Omega_MHz * 1000) / Slope
RABI_SLOPE = 2.80820 

# --- EXPERIMENT TYPE ---
# Set this to True to run the Robust Rotary Echo sequence (SL-5 style)
# Set to False for Standard Spin Locking (SL-3 style)
USE_ROTARY_ECHO = True

# ======================================================
# 2. THE QICK PROGRAM
# ======================================================
class SpinLockingProgram(qk.AveragerProgram): 
    def initialize(self):
        cfg = self.cfg
        
        # --- Declare Channels ---
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) 
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz']) 
        
        # --- Readout ---
        for ch in [0]: 
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res = self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0)
        f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # --- Pulse Params ---
        self.pi2_gain = int(cfg["pi_gain"] / 2)
        self.pi_gain = int(cfg["pi_gain"])
        self.lock_gain = int(cfg["lock_gain"]) 
        
        # Standard Gaussian/DRAG definitions
        if cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                          delta=cfg["delta"], alpha=cfg["alpha"])
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_pi", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                          delta=cfg["delta"], alpha=cfg["alpha"])
            
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        self.synci(200) 

    def body(self):
        cfg = self.cfg
        f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
        total_lock_cycles = self.us2cycles(cfg["lock_length"])
        MAX_LEN = 65500 # QICK max pulse length limit

        # ----------------------------------------
        # A. PREP (Y/2) -> State to X
        # ----------------------------------------
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                 phase=self.deg2reg(90), gain=self.pi2_gain, waveform="qubit_pi2")
        self.pulse(ch=cfg["qubit_ch"])
        
        # ----------------------------------------
        # B. SPIN LOCKING BLOCK
        # ----------------------------------------
        if total_lock_cycles > 0:
            if cfg.get("use_rotary_echo", False):
                # === ROTARY ECHO SEQUENCE ===
                # Lock(t/2) - Pi - Lock(t/2)
                # This cancels first-order inhomogeneity in the Rabi drive amplitude.
                
                half_cycles = total_lock_cycles // 2
                
                # 1. First Half Lock
                self.play_long_pulse(f_ge, half_cycles, self.lock_gain, phase_deg=0)
                
                # 2. Rotary Pi Pulse (Along Lock Axis X)
                self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                         phase=self.deg2reg(0), gain=self.pi_gain, waveform="qubit_pi")
                self.pulse(ch=cfg["qubit_ch"])
                
                # 3. Second Half Lock
                self.play_long_pulse(f_ge, half_cycles, self.lock_gain, phase_deg=0)
                
            else:
                # === STANDARD SEQUENCE ===
                # Just one continuous Lock pulse
                self.play_long_pulse(f_ge, total_lock_cycles, self.lock_gain, phase_deg=0)
        
        # ----------------------------------------
        # C. MAP (Y/2) -> X to Z
        # ----------------------------------------
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                 phase=self.deg2reg(90), gain=self.pi2_gain, waveform="qubit_pi2")
        self.pulse(ch=cfg["qubit_ch"])
        self.sync_all(self.us2cycles(0.01)) 

        # ----------------------------------------
        # D. CONDITIONAL PI (For Contrast/Subtraction)
        # ----------------------------------------
        if cfg.get("pre_measure_pi_pulse", False):
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                     phase=self.deg2reg(0), gain=self.pi_gain, waveform="qubit_pi")
            self.pulse(ch=cfg["qubit_ch"])

        self.sync_all(self.us2cycles(0.05)) 
        self.measure(pulse_ch=cfg["ro_ch"], adcs=[0], adc_trig_offset=cfg["adc_trig_offset"],
                     wait=True, syncdelay=self.us2cycles(cfg["relax_delay"]))

    # Helper to handle pulses longer than 65k cycles
    def play_long_pulse(self, freq_reg, total_cycles, gain, phase_deg):
        MAX_LEN = 65500
        num_chunks = total_cycles // MAX_LEN
        remainder = total_cycles % MAX_LEN
        
        self.set_pulse_registers(ch=self.cfg["qubit_ch"], style="const", freq=freq_reg, 
                                 phase=self.deg2reg(phase_deg), gain=gain, length=MAX_LEN)
        for _ in range(num_chunks):
            self.pulse(ch=self.cfg["qubit_ch"])
        
        if remainder > 3:
            self.set_pulse_registers(ch=self.cfg["qubit_ch"], style="const", freq=freq_reg, 
                                     phase=self.deg2reg(phase_deg), gain=gain, length=remainder)
            self.pulse(ch=self.cfg["qubit_ch"])


# ======================================================
# 3. SWEEP EXECUTION & ESTIMATED RUNTIME
# ======================================================

# --- Settings ---
# Sweep Rabi Freqs (MHz) - Modify this list as needed
rabi_freqs_mhz = np.linspace(0.5, 15, 100) 
# Sweep Time (us)
tau_list = np.linspace(0, 800, 100) 

expt_cfg={ 
    "reps": 1000,                  
    "relax_delay": 1200,          
    "use_rotary_echo": USE_ROTARY_ECHO 
}
# Merge Configs
config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}

# --- TIME ESTIMATION ---
n_rabi = len(rabi_freqs_mhz)
n_tau = len(tau_list)
n_variations = 2 # Standard + Inverted
total_acquire_calls = n_rabi * n_tau * n_variations

avg_pulse_len = np.mean(tau_list)
hw_time_per_shot_us = expt_cfg["relax_delay"] + avg_pulse_len + 10 
hw_time_total_sec = (total_acquire_calls * expt_cfg["reps"] * hw_time_per_shot_us) * 1e-6
overhead_per_call_sec = 0.15 
overhead_total_sec = total_acquire_calls * overhead_per_call_sec
estimated_total_sec = hw_time_total_sec + overhead_total_sec
time_per_rabi_step_sec = estimated_total_sec / n_rabi

print(f"\n=== ESTIMATED RUNTIME ===")
print(f"Total Scans: {n_rabi} Rabi Freqs x {n_tau} Time Points x {n_variations} Variations")
print(f"Time per Rabi Step: ~{time_per_rabi_step_sec/60:.2f} mins")
print(f"Total Experiment Time: ~{estimated_total_sec/60:.2f} mins")
print(f"=========================\n")

# Containers for Matrix Saving
master_results = {
    "Rabi_Freqs_MHz": rabi_freqs_mhz,
    "Times_us": tau_list,
    "Gains_DAC": [],
    "T1rho_Fit_us": [],
    "Sz_Noise_Density": [],
    # Raw Data Matrices
    "Matrix_I_Std": [],  "Matrix_Q_Std": [],
    "Matrix_I_Inv": [],  "Matrix_Q_Inv": [],
    "Matrix_Contrast": []
}

def fit_decay(x, ofs, tau, amp):
    return ofs + amp * np.exp(-x/tau)

print(f"Starting T1rho Sweep | Mode: {'Rotary Echo' if USE_ROTARY_ECHO else 'Standard'}")

# ======================================================
# 4. MAIN LOOP WITH PER-STEP SAVING & PLOTTING
# ======================================================
for f_rabi in tqdm(rabi_freqs_mhz, desc="Rabi Sweep"):
    # 1. Calculate Gain
    dac_gain = int((f_rabi * 1000) / RABI_SLOPE)
    if dac_gain > 30000: dac_gain = 30000 
    config['lock_gain'] = dac_gain
    master_results["Gains_DAC"].append(dac_gain)
    
    # Temp lists for this frequency
    row_I_std, row_Q_std = [], []
    row_I_inv, row_Q_inv = [], []
    
    # 2. Time Sweep
    for tau in tau_list:
        config["lock_length"] = float(tau)
        
        # A. Standard (No Pi)
        config['pre_measure_pi_pulse'] = False
        prog = SpinLockingProgram(soccfg, config)
        avgi, avgq = prog.acquire(soc, load_pulses=True, progress=False)
        row_I_std.append(avgi[0][0])
        row_Q_std.append(avgq[0][0])
        
        # B. Inverted (With Pi)
        config['pre_measure_pi_pulse'] = True
        prog = SpinLockingProgram(soccfg, config)
        avgi, avgq = prog.acquire(soc, load_pulses=True, progress=False)
        row_I_inv.append(avgi[0][0])
        row_Q_inv.append(avgq[0][0])

    # 3. Process Data for this Step
    row_I_std = np.array(row_I_std)
    row_Q_std = np.array(row_Q_std)
    row_I_inv = np.array(row_I_inv)
    row_Q_inv = np.array(row_Q_inv)
    
    # --- FITTING AMPLITUDE ---
    # Fit Standard
    p0_amp_std = [row_I_std.mean(), tau_list[-1]/2, row_I_std.max()-row_I_std.min()]
    try: popt_amp_std, _ = sciopt.curve_fit(fit_decay, tau_list, row_I_std, p0_amp_std, maxfev=2000)
    except: popt_amp_std = p0_amp_std
    
    # Fit Inverted
    p0_amp_inv = [row_I_inv.mean(), tau_list[-1]/2, row_I_inv.max()-row_I_inv.min()]
    try: popt_amp_inv, _ = sciopt.curve_fit(fit_decay, tau_list, row_I_inv, p0_amp_inv, maxfev=2000)
    except: popt_amp_inv = p0_amp_inv
    
    # Calculate Residuals (Amp)
    res_amp_std = row_I_std - fit_decay(tau_list, *popt_amp_std)
    res_amp_inv = row_I_inv - fit_decay(tau_list, *popt_amp_inv)
    
    # Contrast Calculation (for summary)
    row_contrast = (row_I_std - row_I_inv) / 2.0
    p0_cont = [row_contrast.min(), tau_list[-1]/2, row_contrast.max()-row_contrast.min()]
    try: popt_cont, _ = sciopt.curve_fit(fit_decay, tau_list, row_contrast, p0_cont, maxfev=2000)
    except: popt_cont = p0_cont
    t1rho_summary = popt_cont[1]

    # --- FITTING PHASE ---
    raw_phase_std = np.angle(row_I_std + 1j*row_Q_std, deg=True)
    raw_phase_inv = np.angle(row_I_inv + 1j*row_Q_inv, deg=True)
    
    phase_unwrap_std = np.degrees(np.unwrap(np.deg2rad(raw_phase_std)))
    phase_unwrap_inv = np.degrees(np.unwrap(np.deg2rad(raw_phase_inv)))

    # Fit Phase Standard
    p0_ph_std = [phase_unwrap_std.mean(), tau_list[-1]/2, phase_unwrap_std.max()-phase_unwrap_std.min()]
    try: popt_ph_std, _ = sciopt.curve_fit(fit_decay, tau_list, phase_unwrap_std, p0_ph_std, maxfev=2000)
    except: popt_ph_std = p0_ph_std

    # Fit Phase Inverted
    p0_ph_inv = [phase_unwrap_inv.mean(), tau_list[-1]/2, phase_unwrap_inv.max()-phase_unwrap_inv.min()]
    try: popt_ph_inv, _ = sciopt.curve_fit(fit_decay, tau_list, phase_unwrap_inv, p0_ph_inv, maxfev=2000)
    except: popt_ph_inv = p0_ph_inv
    
    # Calculate Residuals (Phase)
    res_ph_std = phase_unwrap_std - fit_decay(tau_list, *popt_ph_std)
    res_ph_inv = phase_unwrap_inv - fit_decay(tau_list, *popt_ph_inv)

    # 5. Append to Master Lists
    master_results["Matrix_I_Std"].append(row_I_std)
    master_results["Matrix_Q_Std"].append(row_Q_std)
    master_results["Matrix_I_Inv"].append(row_I_inv)
    master_results["Matrix_Q_Inv"].append(row_Q_inv)
    master_results["Matrix_Contrast"].append(row_contrast)
    master_results["T1rho_Fit_us"].append(t1rho_summary)
    
    # 6. --- PLOTTING 3-PANEL FIGURES ---
    
    # === FIGURE 1: AMPLITUDE ===
    fig_amp = plt.figure(figsize=(10, 10))
    gs_amp = gridspec.GridSpec(3, 1, height_ratios=[1, 2, 1])
    
    ax_amp_top = plt.subplot(gs_amp[0]) # Residuals Inv
    ax_amp_mid = plt.subplot(gs_amp[1], sharex=ax_amp_top) # Main
    ax_amp_bot = plt.subplot(gs_amp[2], sharex=ax_amp_top) # Residuals Std
    
    # Top: Residue Inv (Red)
    ax_amp_top.plot(tau_list, res_amp_inv, '.', color='tab:red', alpha=0.6)
    ax_amp_top.axhline(0, color='k', linestyle='--', alpha=0.5)
    ax_amp_top.set_ylabel("Residue (Inv)")
    ax_amp_top.grid(True, alpha=0.3)
    plt.setp(ax_amp_top.get_xticklabels(), visible=False)
    
    # Middle: Main Plot
    ax_amp_mid.set_title(f"Amplitude | {f_rabi:.2f} MHz (G={dac_gain})")
    ax_amp_mid.plot(tau_list, row_I_std, 'o', color='tab:blue', alpha=0.4, label="Std Data")
    ax_amp_mid.plot(tau_list, fit_decay(tau_list, *popt_amp_std), '-', color='tab:blue', label=f"Fit Std ({popt_amp_std[1]:.1f}us)")
    ax_amp_mid.plot(tau_list, row_I_inv, 's', color='tab:red', alpha=0.4, label="Inv Data")
    ax_amp_mid.plot(tau_list, fit_decay(tau_list, *popt_amp_inv), '-', color='tab:red', label=f"Fit Inv ({popt_amp_inv[1]:.1f}us)")
    ax_amp_mid.set_ylabel("Amplitude (a.u.)")
    ax_amp_mid.legend()
    ax_amp_mid.grid(True, alpha=0.3)
    plt.setp(ax_amp_mid.get_xticklabels(), visible=False)
    
    # Bottom: Residue Std (Blue)
    ax_amp_bot.plot(tau_list, res_amp_std, '.', color='tab:blue', alpha=0.6)
    ax_amp_bot.axhline(0, color='k', linestyle='--', alpha=0.5)
    ax_amp_bot.set_ylabel("Residue (Std)")
    ax_amp_bot.set_xlabel("Lock Duration ($\mu$s)")
    ax_amp_bot.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_experiment_data({}, config, fig_amp, f"Step_Amp_{f_rabi:.1f}MHz", r'C:\_Data')
    plt.close(fig_amp)

    # === FIGURE 2: PHASE ===
    fig_ph = plt.figure(figsize=(10, 10))
    gs_ph = gridspec.GridSpec(3, 1, height_ratios=[1, 2, 1])
    
    ax_ph_top = plt.subplot(gs_ph[0]) # Residuals Inv
    ax_ph_mid = plt.subplot(gs_ph[1], sharex=ax_ph_top) # Main
    ax_ph_bot = plt.subplot(gs_ph[2], sharex=ax_ph_top) # Residuals Std
    
    # Top: Residue Inv (Red)
    ax_ph_top.plot(tau_list, res_ph_inv, '.', color='tab:red', alpha=0.6)
    ax_ph_top.axhline(0, color='k', linestyle='--', alpha=0.5)
    ax_ph_top.set_ylabel("Residue (Inv)")
    ax_ph_top.grid(True, alpha=0.3)
    plt.setp(ax_ph_top.get_xticklabels(), visible=False)
    
    # Middle: Main Plot
    ax_ph_mid.set_title(f"Phase | {f_rabi:.2f} MHz (G={dac_gain})")
    ax_ph_mid.plot(tau_list, phase_unwrap_std, 'o', color='tab:blue', alpha=0.4, label="Std Data")
    ax_ph_mid.plot(tau_list, fit_decay(tau_list, *popt_ph_std), '-', color='tab:blue', label=f"Fit Std")
    ax_ph_mid.plot(tau_list, phase_unwrap_inv, 's', color='tab:red', alpha=0.4, label="Inv Data")
    ax_ph_mid.plot(tau_list, fit_decay(tau_list, *popt_ph_inv), '-', color='tab:red', label=f"Fit Inv")
    ax_ph_mid.set_ylabel("Phase (deg)")
    ax_ph_mid.legend()
    ax_ph_mid.grid(True, alpha=0.3)
    plt.setp(ax_ph_mid.get_xticklabels(), visible=False)
    
    # Bottom: Residue Std (Blue)
    ax_ph_bot.plot(tau_list, res_ph_std, '.', color='tab:blue', alpha=0.6)
    ax_ph_bot.axhline(0, color='k', linestyle='--', alpha=0.5)
    ax_ph_bot.set_ylabel("Residue (Std)")
    ax_ph_bot.set_xlabel("Lock Duration ($\mu$s)")
    ax_ph_bot.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save Step Data
    step_data = {
        "tau_list": tau_list,
        "I_std": row_I_std, "I_inv": row_I_inv,
        "Ph_std": phase_unwrap_std, "Ph_inv": phase_unwrap_inv,
        "Res_Amp_Std": res_amp_std, "Res_Amp_Inv": res_amp_inv,
        "Res_Ph_Std": res_ph_std, "Res_Ph_Inv": res_ph_inv,
    }
    save_experiment_data(step_data, config, fig_ph, f"Step_Phase_{f_rabi:.1f}MHz", r'C:\_Data')
    plt.close(fig_ph)

# ======================================================
# 5. FINAL ANALYSIS & PLOTTING
# ======================================================

# --- Convert lists to numpy arrays for saving ---
for key in master_results:
    master_results[key] = np.array(master_results[key])

# --- Calculate Spectral Density Sz(omega) ---
T1_guess_us = 240.0 
gamma_1_term = 1.0 / (2 * T1_guess_us) 

rates = []
for t_val in master_results["T1rho_Fit_us"]:
    if t_val > 0.1:
        rate = (1.0/t_val) - gamma_1_term
        rates.append(max(rate, 1e-6)) 
    else:
        rates.append(1e-6)
master_results["Sz_Noise_Density"] = np.array(rates)

# --- PLOT 1: T1rho vs Rabi Freq ---
fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
label_str = "Rotary Echo" if USE_ROTARY_ECHO else "Standard SpinLock"

ax1.plot(master_results["Rabi_Freqs_MHz"], master_results["T1rho_Fit_us"], 'o-', color='b', label=label_str)
ax1.set_xlabel("Rabi Frequency $\Omega/2\pi$ (MHz)")
ax1.set_ylabel("$T_{1\\rho}$ ($\mu s$)")
ax1.set_title(f"Coherence Time vs Drive Strength\n({label_str})")
ax1.grid(True, alpha=0.3)
ax1.legend()

# --- PLOT 2: Noise Spectral Density Sz ---
ax2.loglog(master_results["Rabi_Freqs_MHz"], master_results["Sz_Noise_Density"], 'o-', color='r', label="$S_z(\omega)$")
# Add 1/f guide
f_ref = master_results["Rabi_Freqs_MHz"]
sz_ref = master_results["Sz_Noise_Density"][0] * (f_ref[0]/f_ref)**1 
ax2.loglog(f_ref, sz_ref, '--', color='gray', alpha=0.5, label="$1/f$ Trend")

ax2.set_xlabel("Frequency $\omega/2\pi$ (MHz)")
ax2.set_ylabel("$S_z(\omega)$ [1/$\mu s$]")
ax2.set_title("Noise Spectral Density")
ax2.legend()
ax2.grid(True, which="both", alpha=0.3)

plt.tight_layout()

# Save Master Data
fname_suffix = "Rotary" if USE_ROTARY_ECHO else "Standard"
save_experiment_data(master_results, config, fig1, f"Summary_T1rho_{fname_suffix}", r'C:\_Data')
print("Experiment and Analysis Complete.")

#%% v4 get data from pc and re analyze

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import scipy.optimize as sciopt
import h5py
import os
import glob
import re
from tqdm import tqdm

# ======================================================
# CONFIGURATION
# ======================================================

# PATH TO YOUR SAVED DATA FILES
DATA_FOLDER = r"C:\_Data\datas\20251201" 

# Subfolder to save new analysis
OUTPUT_FOLDER = os.path.join(DATA_FOLDER, "ReAnalysis_Summary")
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

# T1 Guess for Sz Calculation
T1_GUESS_US = 170.0 

# ======================================================
# FITTING FUNCTIONS
# ======================================================

def fit_decay(x, ofs, tau, amp):
    # Standard exponential decay
    return ofs + amp * np.exp(-x/tau)

def perform_robust_fit(x_data, y_data, p0_guess=None):
    """
    Fits decay excluding the first point (index 0) 
    to avoid transient errors.
    """
    # Slice to exclude first point
    x_fit = x_data[1:]
    y_fit = y_data[1:]
    
    if p0_guess is None:
        p0_guess = [y_fit.mean(), x_fit[-1]/2, y_fit.max()-y_fit.min()]
        
    try:
        popt, pcov = sciopt.curve_fit(fit_decay, x_fit, y_fit, p0=p0_guess, maxfev=5000)
    except:
        popt = p0_guess # Fallback if fit fails
        
    return popt

# Helper to safely get data from HDF5
def get_h5_data(f_handle, key_name):
    if key_name in f_handle:
        return np.array(f_handle[key_name])
    if 'data' in f_handle and key_name in f_handle['data']:
        return np.array(f_handle['data'][key_name])
    return None

# ======================================================
# MAIN ANALYSIS LOOP
# ======================================================

# Look for the SUMMARY file specifically
file_pattern = os.path.join(DATA_FOLDER, "*Summary_T1rho_*.h5")
file_list = glob.glob(file_pattern)

if not file_list:
    print(f"No Summary file found in {DATA_FOLDER}. Please check path.")
    # Fallback to listing all files just to show what's there
    print("Files present:", os.listdir(DATA_FOLDER)[:5])
    exit()

# Take the most recent summary file if multiple exist
summary_filepath = max(file_list, key=os.path.getctime)
print(f"Processing Summary File: {os.path.basename(summary_filepath)}")

# Containers for Final Summary Plot
recalc_rabi = []
recalc_t1rho = []
recalc_phase_tau = []

with h5py.File(summary_filepath, 'r') as f:
    # 1. Load Axes
    rabi_freqs = get_h5_data(f, 'Rabi_Freqs_MHz')
    times_us = get_h5_data(f, 'Times_us')
    
    # 2. Load Matrices (Shape: [Num_Freqs, Num_Times])
    mat_i_std = get_h5_data(f, 'Matrix_I_Std')
    mat_i_inv = get_h5_data(f, 'Matrix_I_Inv')
    mat_q_std = get_h5_data(f, 'Matrix_Q_Std')
    mat_q_inv = get_h5_data(f, 'Matrix_Q_Inv')

    if rabi_freqs is None or mat_i_std is None:
        print("Error: Could not find required datasets (Rabi_Freqs_MHz or Matrices) in summary file.")
        exit()

    print(f"Loaded Data: {len(rabi_freqs)} Frequencies x {len(times_us)} Time Points")

    # 3. Iterate over each frequency row
    for i, f_rabi in enumerate(tqdm(rabi_freqs, desc="Refitting Rows")):
        
        # Extract Rows
        i_std_row = mat_i_std[i]
        i_inv_row = mat_i_inv[i]
        q_std_row = mat_q_std[i]
        q_inv_row = mat_q_inv[i]

        # --- A. PHASE ANALYSIS ---
        # Calculate Phase (Unwrapped)
        raw_phase_std = np.angle(i_std_row + 1j*q_std_row, deg=True)
        raw_phase_inv = np.angle(i_inv_row + 1j*q_inv_row, deg=True)
        
        ph_std = np.degrees(np.unwrap(np.deg2rad(raw_phase_std)))
        ph_inv = np.degrees(np.unwrap(np.deg2rad(raw_phase_inv)))

        # Robust Fit (Skip index 0)
        popt_ph_std = perform_robust_fit(times_us, ph_std)
        popt_ph_inv = perform_robust_fit(times_us, ph_inv)
        
        avg_phase_tau = (popt_ph_std[1] + popt_ph_inv[1]) / 2.0
        
        # Residuals
        res_ph_std = ph_std - fit_decay(times_us, *popt_ph_std)
        res_ph_inv = ph_inv - fit_decay(times_us, *popt_ph_inv)

        # --- B. AMPLITUDE / T1rho ANALYSIS ---
        contrast = (i_std_row - i_inv_row) / 2.0
        popt_cont = perform_robust_fit(times_us, contrast)
        t1rho_val = popt_cont[1]

        # --- C. PLOT STEP (Phase Only as requested, or both?) ---
        # You asked specifically for re-fitting phase plots.
        
        fig_ph = plt.figure(figsize=(10, 10))
        gs = gridspec.GridSpec(3, 1, height_ratios=[1, 2, 1])
        
        # Top: Residue Inv
        ax1 = plt.subplot(gs[0])
        ax1.plot(times_us[1:], res_ph_inv[1:], '.', color='r', alpha=0.5)
        ax1.plot(times_us[0], res_ph_inv[0], 'x', color='k', label="Excluded")
        ax1.axhline(0, c='k', ls='--')
        ax1.set_ylabel("Residue (Inv)")
        ax1.legend(loc='upper right', fontsize='x-small')
        plt.setp(ax1.get_xticklabels(), visible=False)
        
        # Middle: Main Plot
        ax2 = plt.subplot(gs[1], sharex=ax1)
        ax2.set_title(f"Phase | {f_rabi:.2f} MHz | Fit $\\tau_{{phase}}$: {avg_phase_tau:.1f} $\\mu$s")
        
        ax2.plot(times_us, ph_std, 'o', color='b', alpha=0.3, label="Std Data")
        ax2.plot(times_us, fit_decay(times_us, *popt_ph_std), 'b-', lw=2, 
                 label=f"Fit Std ($\\tau$={popt_ph_std[1]:.1f}us)")
        
        ax2.plot(times_us, ph_inv, 's', color='r', alpha=0.3, label="Inv Data")
        ax2.plot(times_us, fit_decay(times_us, *popt_ph_inv), 'r-', lw=2, 
                 label=f"Fit Inv ($\\tau$={popt_ph_inv[1]:.1f}us)")
        
        ax2.set_ylabel("Phase (deg)")
        ax2.legend()
        plt.setp(ax2.get_xticklabels(), visible=False)
        
        # Bottom: Residue Std
        ax3 = plt.subplot(gs[2], sharex=ax1)
        ax3.plot(times_us[1:], res_ph_std[1:], '.', color='b', alpha=0.5)
        ax3.plot(times_us[0], res_ph_std[0], 'x', color='k')
        ax3.axhline(0, c='k', ls='--')
        ax3.set_ylabel("Residue (Std)")
        ax3.set_xlabel("Lock Duration ($\mu$s)")
        
        plt.tight_layout()
        
        # Save per-step plot
        save_name = f"Refit_Phase_{f_rabi:.1f}MHz.png"
        plt.savefig(os.path.join(OUTPUT_FOLDER, save_name), dpi=150)
        plt.close(fig_ph)

        # Append to summary
        recalc_rabi.append(f_rabi)
        recalc_t1rho.append(t1rho_val)
        recalc_phase_tau.append(avg_phase_tau)

# ======================================================
# SUMMARY GENERATION
# ======================================================

s_rabi = np.array(recalc_rabi)
s_t1rho = np.array(recalc_t1rho)
s_phase = np.array(recalc_phase_tau)

# Sort (just in case)
sort_idxs = np.argsort(s_rabi)
s_rabi = s_rabi[sort_idxs]
s_t1rho = s_t1rho[sort_idxs]
s_phase = s_phase[sort_idxs]

# Calculate Sz
gamma_1_term = 1.0 / (2 * T1_GUESS_US)
s_rates = []
for t_val in s_t1rho:
    if t_val > 0.1:
        rate = (1.0/t_val) - gamma_1_term
        s_rates.append(max(rate, 1e-6))
    else:
        s_rates.append(1e-6)
s_sz = np.array(s_rates)

# --- Summary Plot ---
fig_sum, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))

# 1. T1rho
ax1.plot(s_rabi, s_t1rho, 'o-', color='b')
ax1.set_xlabel("Rabi Freq (MHz)")
ax1.set_ylabel("$T_{1\\rho}$ ($\mu s$)")
ax1.set_title("Coherence Time ($T_{1\\rho}$)")
ax1.grid(True, alpha=0.3)

# 2. Sz (LogLog)
ax2.loglog(s_rabi, s_sz, 'o-', color='r', label="Measured")
if len(s_rabi) > 0:
    # 1/f trend
    ref_idx = 0
    f_ref = s_rabi
    # A/f trend passing through first point
    sz_ref = s_sz[ref_idx] * (f_ref[ref_idx]/f_ref)**1 
    ax2.loglog(f_ref, sz_ref, '--', color='gray', alpha=0.5, label="$1/f$ Trend")

ax2.set_xlabel("Freq (MHz)")
ax2.set_ylabel("$S_z(\omega)$ [1/$\mu s$]")
ax2.set_title(f"Noise Spectral Density (Assumed $T_1$={T1_GUESS_US}$\\mu s$)")
ax2.legend()
ax2.grid(True, which="both", alpha=0.3)

# 3. Phase Decay
ax3.plot(s_rabi, s_phase, 's-', color='g')
ax3.set_xlabel("Rabi Freq (MHz)")
ax3.set_ylabel("Phase Decay $\\tau$ ($\mu s$)")
ax3.set_title("Phase Coherence Time")
ax3.grid(True, alpha=0.3)

plt.tight_layout()
sum_path = os.path.join(OUTPUT_FOLDER, "Summary_Refit.png")
plt.savefig(sum_path, dpi=200)

print(f"Analysis Complete. Results saved in: {OUTPUT_FOLDER}")

#%%

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import scipy.optimize as sciopt
import h5py
import os
import glob
import re
from tqdm import tqdm

# ======================================================
# CONFIGURATION
# ======================================================

# PATH TO YOUR SAVED DATA FILES
DATA_FOLDER = r"C:\_Data\datas\20251201" 

# Subfolder to save new analysis
OUTPUT_FOLDER = os.path.join(DATA_FOLDER, "ReAnalysis_Weighted")
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

# T1 Guess for Sz Calculation
T1_GUESS_US = 170.0 

# POINTS TO SKIP (Keep 0 to include start)
POINTS_TO_SKIP = 0

# WEIGHTING SETTINGS
# How many initial points to prioritize?
PRIORITY_POINTS = 15
# How much more weight to give them? (1/sigma^2)
# sigma=0.1 means 100x more weight than sigma=1.0
PRIORITY_SIGMA = 0.1 

# ======================================================
# FITTING FUNCTIONS
# ======================================================

def fit_decay(x, ofs, tau, amp):
    # Standard exponential decay
    return ofs + amp * np.exp(-x/tau)

def perform_fit(x_data, y_data, p0_guess=None):
    """
    Fits decay with WEIGHTING to prioritize the first few points.
    """
    # Slice if needed
    x_fit = x_data[POINTS_TO_SKIP:]
    y_fit = y_data[POINTS_TO_SKIP:]
    
    if len(x_fit) < 4:
        x_fit = x_data
        y_fit = y_data
    
    if p0_guess is None:
        # Simple guess
        p0_guess = [y_fit.mean(), x_fit[-1]/2, y_fit.max()-y_fit.min()]
        
    # --- CREATE WEIGHTS ---
    # We create a sigma array. Lower sigma = Higher Priority.
    sigma = np.ones(len(x_fit))
    
    # Apply high priority to the first N points
    n_prioritize = min(PRIORITY_POINTS, len(x_fit))
    sigma[:n_prioritize] = PRIORITY_SIGMA
    
    try:
        # Pass sigma to curve_fit
        popt, pcov = sciopt.curve_fit(
            fit_decay, x_fit, y_fit, 
            p0=p0_guess, 
            sigma=sigma, 
            absolute_sigma=False, 
            maxfev=5000
        )
    except:
        popt = p0_guess 
        
    return popt

def get_h5_data(f_handle, key_name):
    if key_name in f_handle:
        return np.array(f_handle[key_name])
    if 'data' in f_handle and key_name in f_handle['data']:
        return np.array(f_handle['data'][key_name])
    return None

# ======================================================
# MAIN ANALYSIS LOOP
# ======================================================

file_pattern = os.path.join(DATA_FOLDER, "*Summary_T1rho_*.h5")
file_list = glob.glob(file_pattern)

if not file_list:
    print(f"No Summary file found in {DATA_FOLDER}.")
    exit()

summary_filepath = max(file_list, key=os.path.getctime)
print(f"Processing Summary File: {os.path.basename(summary_filepath)}")

recalc_rabi = []
recalc_t1rho = []
recalc_phase_tau = []

with h5py.File(summary_filepath, 'r') as f:
    rabi_freqs = get_h5_data(f, 'Rabi_Freqs_MHz')
    times_us = get_h5_data(f, 'Times_us')
    
    mat_i_std = get_h5_data(f, 'Matrix_I_Std')
    mat_i_inv = get_h5_data(f, 'Matrix_I_Inv')
    mat_q_std = get_h5_data(f, 'Matrix_Q_Std')
    mat_q_inv = get_h5_data(f, 'Matrix_Q_Inv')

    if rabi_freqs is None or mat_i_std is None:
        print("Error: Missing datasets in summary file.")
        exit()

    print(f"Loaded Data: {len(rabi_freqs)} Frequencies x {len(times_us)} Time Points")

    for i, f_rabi in enumerate(tqdm(rabi_freqs, desc="Weighted Fitting")):
        
        # --- 1. PREPARE DATA ---
        i_std_row = mat_i_std[i]
        i_inv_row = mat_i_inv[i]
        q_std_row = mat_q_std[i]
        q_inv_row = mat_q_inv[i]

        # Phase
        raw_phase_std = np.angle(i_std_row + 1j*q_std_row, deg=True)
        raw_phase_inv = np.angle(i_inv_row + 1j*q_inv_row, deg=True)
        ph_std = np.degrees(np.unwrap(np.deg2rad(raw_phase_std)))
        ph_inv = np.degrees(np.unwrap(np.deg2rad(raw_phase_inv)))

        # Contrast
        contrast = (i_std_row - i_inv_row) / 2.0

        # --- 2. FIT WITH WEIGHTS ---
        popt_cont = perform_fit(times_us, contrast)
        t1rho_val = popt_cont[1]
        
        fit_curve_cont = fit_decay(times_us, *popt_cont)
        res_cont = contrast - fit_curve_cont

        popt_ph_std = perform_fit(times_us, ph_std)
        popt_ph_inv = perform_fit(times_us, ph_inv)
        avg_phase_tau = (popt_ph_std[1] + popt_ph_inv[1]) / 2.0

        # --- 3. PLOT INDIVIDUAL STEP ---
        fig_step = plt.figure(figsize=(10, 8))
        gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1])
        
        # Main Decay Plot
        ax1 = plt.subplot(gs[0])
        ax1.set_title(f"Weighted T1rho | {f_rabi:.2f} MHz | $\\tau$ = {t1rho_val:.1f} $\\mu$s")
        ax1.plot(times_us, contrast, 'ko', alpha=0.3, label="Data")
        ax1.plot(times_us, fit_curve_cont, 'r-', lw=2, label="Weighted Fit")
        
        # Mark prioritized points
        ax1.plot(times_us[:PRIORITY_POINTS], contrast[:PRIORITY_POINTS], 'r.', label="High Priority")
        
        ax1.set_ylabel("Signal (a.u.)")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        plt.setp(ax1.get_xticklabels(), visible=False)
        
        # Residuals
        ax2 = plt.subplot(gs[1], sharex=ax1)
        ax2.plot(times_us, res_cont, 'b.', alpha=0.6)
        ax2.axhline(0, c='k', ls='--')
        ax2.set_ylabel("Residue")
        ax2.set_xlabel("Lock Duration ($\mu$s)")
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_name = f"Fit_T1rho_{f_rabi:.1f}MHz.png"
        plt.savefig(os.path.join(OUTPUT_FOLDER, save_name), dpi=100)
        plt.close(fig_step)

        recalc_rabi.append(f_rabi)
        recalc_t1rho.append(t1rho_val)
        recalc_phase_tau.append(avg_phase_tau)

# ======================================================
# FINAL SUMMARY PLOT
# ======================================================

s_rabi = np.array(recalc_rabi)
s_t1rho = np.array(recalc_t1rho)
s_phase = np.array(recalc_phase_tau)

# Sort
sort_idxs = np.argsort(s_rabi)
s_rabi = s_rabi[sort_idxs]
s_t1rho = s_t1rho[sort_idxs]
s_phase = s_phase[sort_idxs]

# Sz Calc
gamma_1_term = 1.0 / (2 * T1_GUESS_US)
s_rates = []
for t_val in s_t1rho:
    if t_val > 0.1:
        rate = (1.0/t_val) - gamma_1_term
        s_rates.append(max(rate, 1e-6))
    else:
        s_rates.append(1e-6)
s_sz = np.array(s_rates)

# Plot Summary
fig_sum, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))

# 1. T1rho
ax1.plot(s_rabi, s_t1rho, 'bo-', ms=4)
ax1.set_xlabel("Rabi Freq (MHz)")
ax1.set_ylabel("$T_{1\\rho}$ ($\mu s$)")
ax1.set_title("Coherence Time ($T_{1\\rho}$)")
ax1.grid(True, alpha=0.3)

# 2. Sz
ax2.loglog(s_rabi, s_sz, 'ro-', ms=4, label="Measured")
if len(s_rabi) > 0:
    ref_idx = 0
    f_ref = s_rabi
    sz_ref = s_sz[ref_idx] * (f_ref[ref_idx]/f_ref)**1 
    ax2.loglog(f_ref, sz_ref, '--', color='gray', alpha=0.5, label="$1/f$ Trend")
ax2.set_xlabel("Freq (MHz)")
ax2.set_ylabel("$S_z(\omega)$")
ax2.set_title(f"Noise Spectral Density ($T_1$={T1_GUESS_US}$\\mu s$)")
ax2.legend()
ax2.grid(True, which="both", alpha=0.3)

# 3. Phase Decay
ax3.plot(s_rabi, s_phase, 'gs-', ms=4)
ax3.set_xlabel("Rabi Freq (MHz)")
ax3.set_ylabel("$\\tau_{phase}$ ($\mu s$)")
ax3.set_title("Phase Decay Time")
ax3.grid(True, alpha=0.3)

plt.tight_layout()
sum_path = os.path.join(OUTPUT_FOLDER, "Summary_Refit_Weighted.png")
plt.savefig(sum_path, dpi=200)

print(f"Analysis Complete. Results saved in: {OUTPUT_FOLDER}")

#%% v5 population

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import scipy.optimize as sciopt
import time
import os
import sys
from tqdm import tqdm
import qick as qk

# === IMPORT YOUR SAVER ===
utils_path = r"C:\qick_scripts\Tanvir_qick_v1_codes\single_qubit_transmon"
if utils_path not in sys.path:
    sys.path.append(utils_path)
try:
    from utils import save_experiment_data
except ImportError:
    print("Warning: Could not import save_experiment_data. Saving will fail.")

# ======================================================
# 1. CONFIGURATION & CALIBRATION
# ======================================================

# --- RABI CALIBRATION ---
RABI_SLOPE = 2.80820  # kHz per DAC

# --- SSR / POPULATION CALIBRATION ---
# Enter the Rotated 'I' values from your Single Shot experiment here.
# If these are None, the plots will use Arbitrary Units (a.u.).
CALIB_I_G =(-41.44481699958878-28.25641361579158j)  # e.g., -40.5 (Ground State I-value)
CALIB_I_E =(-23.22564520569052-29.21185094688316j)  # e.g., -15.2 (Excited State I-value)

# --- EXPERIMENT TYPE ---
USE_ROTARY_ECHO = True 

# ======================================================
# 2. THE QICK PROGRAM
# ======================================================
class SpinLockingProgram(qk.AveragerProgram): 
    def initialize(self):
        cfg = self.cfg
        
        # --- Declare Channels ---
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) 
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz']) 
        
        # --- Readout ---
        for ch in [0]: 
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res = self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0)
        f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # --- Pulse Params ---
        self.pi2_gain = int(cfg["pi_gain"] / 2)
        self.pi_gain = int(cfg["pi_gain"])
        self.lock_gain = int(cfg["lock_gain"]) 
        
        if cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                          delta=cfg["delta"], alpha=cfg["alpha"])
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_pi", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                          delta=cfg["delta"], alpha=cfg["alpha"])
            
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        self.synci(200) 

    def body(self):
        cfg = self.cfg
        f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
        total_lock_cycles = self.us2cycles(cfg["lock_length"])
        MAX_LEN = 65500 

        # A. PREP (Y/2)
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                 phase=self.deg2reg(90), gain=self.pi2_gain, waveform="qubit_pi2")
        self.pulse(ch=cfg["qubit_ch"])
        
        # B. SPIN LOCKING
        if total_lock_cycles > 0:
            if cfg.get("use_rotary_echo", False):
                half_cycles = total_lock_cycles // 2
                self.play_long_pulse(f_ge, half_cycles, self.lock_gain, phase_deg=0)
                self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                         phase=self.deg2reg(0), gain=self.pi_gain, waveform="qubit_pi")
                self.pulse(ch=cfg["qubit_ch"])
                self.play_long_pulse(f_ge, half_cycles, self.lock_gain, phase_deg=0)
            else:
                self.play_long_pulse(f_ge, total_lock_cycles, self.lock_gain, phase_deg=0)
        
        # C. MAP (Y/2)
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                 phase=self.deg2reg(90), gain=self.pi2_gain, waveform="qubit_pi2")
        self.pulse(ch=cfg["qubit_ch"])
        self.sync_all(self.us2cycles(0.01)) 

        # D. CONDITIONAL PI
        if cfg.get("pre_measure_pi_pulse", False):
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                     phase=self.deg2reg(0), gain=self.pi_gain, waveform="qubit_pi")
            self.pulse(ch=cfg["qubit_ch"])

        self.sync_all(self.us2cycles(0.05)) 
        self.measure(pulse_ch=cfg["ro_ch"], adcs=[0], adc_trig_offset=cfg["adc_trig_offset"],
                     wait=True, syncdelay=self.us2cycles(cfg["relax_delay"]))

    def play_long_pulse(self, freq_reg, total_cycles, gain, phase_deg):
        MAX_LEN = 65500
        num_chunks = total_cycles // MAX_LEN
        remainder = total_cycles % MAX_LEN
        
        self.set_pulse_registers(ch=self.cfg["qubit_ch"], style="const", freq=freq_reg, 
                                 phase=self.deg2reg(phase_deg), gain=gain, length=MAX_LEN)
        for _ in range(num_chunks):
            self.pulse(ch=self.cfg["qubit_ch"])
        if remainder > 3:
            self.set_pulse_registers(ch=self.cfg["qubit_ch"], style="const", freq=freq_reg, 
                                     phase=self.deg2reg(phase_deg), gain=gain, length=remainder)
            self.pulse(ch=self.cfg["qubit_ch"])


# ======================================================
# 3. SWEEP EXECUTION
# ======================================================

# --- Settings ---
rabi_freqs_mhz = np.linspace(1.0, 10.0, 50) 
tau_list = np.linspace(0, 1000, 100) 

expt_cfg={ 
    "reps": 1000,                  
    "relax_delay": 1200,          
    "use_rotary_echo": USE_ROTARY_ECHO 
}
config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}

# --- Normalization Helper ---
def normalize_data(data_i):
    if (CALIB_I_G is not None) and (CALIB_I_E is not None):
        # Normalize: (Val - G) / (E - G)
        return (data_i - CALIB_I_G) / (CALIB_I_E - CALIB_I_G)
    else:
        return data_i

# --- Storage ---
master_results = {
    "Rabi_Freqs_MHz": rabi_freqs_mhz,
    "Times_us": tau_list,
    "Gains_DAC": [],
    "T1rho_Fit_us": [],
    "Phase_Fit_Tau_us": [], # Store phase decay times
    "Sz_Noise_Density": [],
    "Matrix_I_Std": [],  "Matrix_Q_Std": [],
    "Matrix_I_Inv": [],  "Matrix_Q_Inv": [],
    "Matrix_Contrast": []
}

def fit_decay(x, ofs, tau, amp):
    return ofs + amp * np.exp(-x/tau)

print(f"Starting T1rho Sweep | Mode: {'Rotary Echo' if USE_ROTARY_ECHO else 'Standard'}")

# ======================================================
# 4. MAIN LOOP
# ======================================================
for f_rabi in tqdm(rabi_freqs_mhz, desc="Rabi Sweep"):
    dac_gain = int((f_rabi * 1000) / RABI_SLOPE)
    if dac_gain > 30000: dac_gain = 30000 
    config['lock_gain'] = dac_gain
    master_results["Gains_DAC"].append(dac_gain)
    
    row_I_std, row_Q_std = [], []
    row_I_inv, row_Q_inv = [], []
    
    # Time Sweep
    for tau in tau_list:
        config["lock_length"] = float(tau)
        
        # A. Standard
        config['pre_measure_pi_pulse'] = False
        prog = SpinLockingProgram(soccfg, config)
        avgi, avgq = prog.acquire(soc, load_pulses=True, progress=False)
        row_I_std.append(avgi[0][0])
        row_Q_std.append(avgq[0][0])
        
        # B. Inverted
        config['pre_measure_pi_pulse'] = True
        prog = SpinLockingProgram(soccfg, config)
        avgi, avgq = prog.acquire(soc, load_pulses=True, progress=False)
        row_I_inv.append(avgi[0][0])
        row_Q_inv.append(avgq[0][0])

    # Convert to Arrays
    row_I_std = np.array(row_I_std)
    row_I_inv = np.array(row_I_inv)
    row_Q_std = np.array(row_Q_std)
    row_Q_inv = np.array(row_Q_inv)

    # --- NORMALIZE TO POPULATION IF CALIB EXISTS ---
    y_std = normalize_data(row_I_std)
    y_inv = normalize_data(row_I_inv)
    y_label = "Population $P_e$" if (CALIB_I_G is not None) else "Amplitude (a.u.)"

    # --- FIT AMPLITUDE ---
    p0_amp = [y_std.mean(), tau_list[-1]/2, y_std.max()-y_std.min()]
    try: popt_amp_std, _ = sciopt.curve_fit(fit_decay, tau_list, y_std, p0_amp, maxfev=2000)
    except: popt_amp_std = p0_amp
    
    try: popt_amp_inv, _ = sciopt.curve_fit(fit_decay, tau_list, y_inv, p0_amp, maxfev=2000)
    except: popt_amp_inv = p0_amp
    
    res_amp_std = y_std - fit_decay(tau_list, *popt_amp_std)
    res_amp_inv = y_inv - fit_decay(tau_list, *popt_amp_inv)
    
    # Contrast Fit (T1rho)
    row_contrast = (y_std - y_inv) / 2.0
    try: popt_cont, _ = sciopt.curve_fit(fit_decay, tau_list, row_contrast, p0_amp, maxfev=2000)
    except: popt_cont = p0_amp
    t1rho_val = popt_cont[1]

    # --- FIT PHASE ---
    raw_phase_std = np.angle(row_I_std + 1j*row_Q_std, deg=True)
    raw_phase_inv = np.angle(row_I_inv + 1j*row_Q_inv, deg=True)
    ph_unwrap_std = np.degrees(np.unwrap(np.deg2rad(raw_phase_std)))
    ph_unwrap_inv = np.degrees(np.unwrap(np.deg2rad(raw_phase_inv)))

    p0_ph = [ph_unwrap_std.mean(), tau_list[-1]/2, ph_unwrap_std.max()-ph_unwrap_std.min()]
    
    try: popt_ph_std, _ = sciopt.curve_fit(fit_decay, tau_list, ph_unwrap_std, p0_ph, maxfev=2000)
    except: popt_ph_std = p0_ph
    
    try: popt_ph_inv, _ = sciopt.curve_fit(fit_decay, tau_list, ph_unwrap_inv, p0_ph, maxfev=2000)
    except: popt_ph_inv = p0_ph
    
    # Store average phase decay time
    avg_phase_tau = (popt_ph_std[1] + popt_ph_inv[1]) / 2.0
    
    res_ph_std = ph_unwrap_std - fit_decay(tau_list, *popt_ph_std)
    res_ph_inv = ph_unwrap_inv - fit_decay(tau_list, *popt_ph_inv)

    # Store
    master_results["Matrix_I_Std"].append(row_I_std)
    master_results["Matrix_Q_Std"].append(row_Q_std)
    master_results["Matrix_I_Inv"].append(row_I_inv)
    master_results["Matrix_Q_Inv"].append(row_Q_inv)
    master_results["Matrix_Contrast"].append(row_contrast)
    master_results["T1rho_Fit_us"].append(t1rho_val)
    master_results["Phase_Fit_Tau_us"].append(avg_phase_tau)
    
    # --- PLOT STEP: AMPLITUDE ---
    fig_amp = plt.figure(figsize=(10, 10))
    gs = gridspec.GridSpec(3, 1, height_ratios=[1, 2, 1])
    ax1 = plt.subplot(gs[0])
    ax2 = plt.subplot(gs[1], sharex=ax1)
    ax3 = plt.subplot(gs[2], sharex=ax1)
    
    ax1.plot(tau_list, res_amp_inv, '.', color='r', alpha=0.5); ax1.axhline(0, c='k', ls='--')
    ax1.set_ylabel("Residue (Inv)")
    
    ax2.set_title(f"Amp | {f_rabi:.2f} MHz | Contrast T1rho={t1rho_val:.1f}us")
    ax2.plot(tau_list, y_std, 'o', color='b', alpha=0.4, label="Std")
    ax2.plot(tau_list, fit_decay(tau_list, *popt_amp_std), 'b-', label=f"Fit ({popt_amp_std[1]:.1f}us)")
    ax2.plot(tau_list, y_inv, 's', color='r', alpha=0.4, label="Inv")
    ax2.plot(tau_list, fit_decay(tau_list, *popt_amp_inv), 'r-', label=f"Fit ({popt_amp_inv[1]:.1f}us)")
    ax2.set_ylabel(y_label)
    ax2.legend()
    
    ax3.plot(tau_list, res_amp_std, '.', color='b', alpha=0.5); ax3.axhline(0, c='k', ls='--')
    ax3.set_ylabel("Residue (Std)")
    ax3.set_xlabel("Time (us)")
    plt.tight_layout()
    save_experiment_data({}, config, fig_amp, f"Step_Amp_{f_rabi:.1f}MHz", r'C:\_Data')
    plt.close(fig_amp)

    # --- PLOT STEP: PHASE ---
    fig_ph = plt.figure(figsize=(10, 10))
    gs = gridspec.GridSpec(3, 1, height_ratios=[1, 2, 1])
    px1 = plt.subplot(gs[0])
    px2 = plt.subplot(gs[1], sharex=px1)
    px3 = plt.subplot(gs[2], sharex=px1)
    
    px1.plot(tau_list, res_ph_inv, '.', color='r', alpha=0.5); px1.axhline(0, c='k', ls='--')
    px1.set_ylabel("Residue (Inv)")
    
    px2.set_title(f"Phase | {f_rabi:.2f} MHz")
    px2.plot(tau_list, ph_unwrap_std, 'o', color='b', alpha=0.4, label="Std")
    px2.plot(tau_list, fit_decay(tau_list, *popt_ph_std), 'b-', label=f"Fit ({popt_ph_std[1]:.1f}us)")
    px2.plot(tau_list, ph_unwrap_inv, 's', color='r', alpha=0.4, label="Inv")
    px2.plot(tau_list, fit_decay(tau_list, *popt_ph_inv), 'r-', label=f"Fit ({popt_ph_inv[1]:.1f}us)")
    px2.set_ylabel("Phase (deg)")
    px2.legend()
    
    px3.plot(tau_list, res_ph_std, '.', color='b', alpha=0.5); px3.axhline(0, c='k', ls='--')
    px3.set_ylabel("Residue (Std)")
    px3.set_xlabel("Time (us)")
    plt.tight_layout()
    save_experiment_data({}, config, fig_ph, f"Step_Phase_{f_rabi:.1f}MHz", r'C:\_Data')
    plt.close(fig_ph)

# ======================================================
# 5. FINAL SUMMARY PLOTS
# ======================================================
for key in master_results:
    if isinstance(master_results[key], list):
        master_results[key] = np.array(master_results[key])

# Calc Sz
T1_guess_us = 240 
rates = []
for t_val in master_results["T1rho_Fit_us"]:
    if t_val > 0.1:
        rate = (1.0/t_val) - (1.0/(2*T1_guess_us))
        rates.append(max(rate, 1e-6)) 
    else: rates.append(1e-6)
master_results["Sz_Noise_Density"] = np.array(rates)

# --- Summary Figure ---
# Added 3rd plot for Phase Decay
fig_sum, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
label_str = "Rotary Echo" if USE_ROTARY_ECHO else "Standard SpinLock"

# 1. T1rho
ax1.plot(master_results["Rabi_Freqs_MHz"], master_results["T1rho_Fit_us"], 'o-', color='b', label=label_str)
ax1.set_xlabel("Rabi Freq (MHz)")
ax1.set_ylabel("$T_{1\\rho}$ ($\mu s$)")
ax1.set_title("Coherence Time ($T_{1\\rho}$)")
ax1.grid(True, alpha=0.3)

# 2. Sz
ax2.loglog(master_results["Rabi_Freqs_MHz"], master_results["Sz_Noise_Density"], 'o-', color='r')
f_ref = master_results["Rabi_Freqs_MHz"]
sz_ref = master_results["Sz_Noise_Density"][0] * (f_ref[0]/f_ref)**1 
ax2.loglog(f_ref, sz_ref, '--', color='gray', alpha=0.5, label="$1/f$")
ax2.set_xlabel("Freq (MHz)")
ax2.set_ylabel("$S_z(\omega)$")
ax2.set_title("Noise Spectral Density")
ax2.grid(True, which="both", alpha=0.3)

# 3. Phase Decay
ax3.plot(master_results["Rabi_Freqs_MHz"], master_results["Phase_Fit_Tau_us"], 's-', color='g')
ax3.set_xlabel("Rabi Freq (MHz)")
ax3.set_ylabel("Phase Decay $\\tau$ ($\mu s$)")
ax3.set_title("Phase Decay Time")
ax3.grid(True, alpha=0.3)

plt.tight_layout()
save_experiment_data(master_results, config, fig_sum, f"Summary_T1rho_{'Rotary' if USE_ROTARY_ECHO else 'Std'}", r'C:\_Data')
print("Complete.")

#%% PLotting and fitting the phase 
import h5py
import numpy as np
import matplotlib.pyplot as plt
import scipy.optimize as sciopt
import os
import sys

# ======================================================
# 1. SETTINGS
# ======================================================
BASE_DIR = r'C:\_Data'
TARGET_DATE = "20251129"
# The file from your 6-hour sweep
TARGET_FILE = "180833_Summary_T1rho_Comparison_Full" 

# --- CALIBRATION (From Square Rabi Check) ---
# Slope = 0.70092 kHz/Gain -> 0.00070092 MHz/Gain
MHZ_PER_GAIN = 0.00070092 

# ======================================================
# 2. HELPER FUNCTIONS
# ======================================================
def load_h5_data(base_dir, date, filename):
    filepath = os.path.join(base_dir, 'datas', date, filename + ".h5")
    print(f"Loading: {filepath}")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
        
    data_dict = {}
    with h5py.File(filepath, 'r') as f:
        if 'data' in f:
            for key in f['data'].keys():
                data_dict[key] = f['data'][key][:]
        else:
            for key in f.keys():
                data_dict[key] = f[key][:]
    return data_dict

def fit_decay(x, ofs, tau, amp):
    # Model: A * exp(-t/tau) + C
    return ofs + amp * np.exp(-x/tau)

def process_phase(I_trace, Q_trace):
    """Extracts and unwraps phase from I/Q traces"""
    z = I_trace + 1j * Q_trace
    phase_raw = np.angle(z, deg=True)
    phase_unwrapped = np.rad2deg(np.unwrap(np.deg2rad(phase_raw)))
    return phase_unwrapped

# ======================================================
# 3. MAIN ANALYSIS
# ======================================================
if __name__ == "__main__":
    
    # --- Load Data ---
    data = load_h5_data(BASE_DIR, TARGET_DATE, TARGET_FILE)
    gains = data['Gains']
    times = data['Times_us']
    
    # Extract Raw Matrices
    mat_I_std = data['Matrix_I_Std']
    mat_Q_std = data['Matrix_Q_Std']
    mat_I_inv = data['Matrix_I_Inv']
    mat_Q_inv = data['Matrix_Q_Inv']
    
    print(f"\nProcessing Phase Decay for {len(gains)} Gains...")

    # --- Initialize Result Lists ---
    taus_std, errs_std = [], []
    taus_inv, errs_inv = [], []

    # --- Fitting Loop ---
    for i, gain in enumerate(gains):
        
        # 1. Process Phase Traces
        phase_std = process_phase(mat_I_std[i], mat_Q_std[i])
        phase_inv = process_phase(mat_I_inv[i], mat_Q_inv[i])
        
        # 2. Fit Standard
        p0_std = [phase_std[-1], times[-1]/2, phase_std[0] - phase_std[-1]]
        try:
            # Bounds: tau must be positive
            bounds = ([-np.inf, 0, -np.inf], [np.inf, np.inf, np.inf])
            popt, pcov = sciopt.curve_fit(fit_decay, times, phase_std, p0=p0_std, bounds=bounds, maxfev=5000)
            taus_std.append(popt[1])
            errs_std.append(np.sqrt(np.diag(pcov))[1])
        except:
            taus_std.append(0)
            errs_std.append(0)

        # 3. Fit Inverted
        p0_inv = [phase_inv[-1], times[-1]/2, phase_inv[0] - phase_inv[-1]]
        try:
            popt, pcov = sciopt.curve_fit(fit_decay, times, phase_inv, p0=p0_inv, bounds=bounds, maxfev=5000)
            taus_inv.append(popt[1])
            errs_inv.append(np.sqrt(np.diag(pcov))[1])
        except:
            taus_inv.append(0)
            errs_inv.append(0)

    # Convert to arrays for saving
    taus_std = np.array(taus_std)
    taus_inv = np.array(taus_inv)
    errs_std = np.array(errs_std)
    errs_inv = np.array(errs_inv)

    # ======================================================
    # 4. PLOTTING THE SUMMARY (Dual Axis)
    # ======================================================
    
    # Calculate Freq Axis for reference
    freq_axis_mhz = gains * MHZ_PER_GAIN
    
    fig, ax1 = plt.subplots(figsize=(10, 7))
    
    ax1.set_title(f"Phase Decay Time ($T_{{\phi}}$) vs Spin Lock Gain\nFile: {TARGET_FILE}")
    
    # Plot Standard
    ax1.errorbar(gains, taus_std, yerr=errs_std, fmt='o-', color='tab:blue', 
                label="Standard (No Pi)", capsize=3, alpha=0.8)
    
    # Plot Inverted
    ax1.errorbar(gains, taus_inv, yerr=errs_inv, fmt='s--', color='tab:red', 
                label="Inverted (With Pi)", capsize=3, alpha=0.8)
    
    ax1.set_xlabel("Lock Gain (DAC)")
    ax1.set_ylabel("Phase Decay Constant $\\tau$ ($\mu s$)")
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # --- FIX 1: Force X-Axis to Start at 0 ---
    ax1.set_xlim(left=0, right=max(gains)*1.05)

    # --- FIX 2: Use Secondary Axis for proper Frequency mapping ---
    # Functions to convert Gain <-> Freq
    def gain2freq(g):
        return g * MHZ_PER_GAIN
    def freq2gain(f):
        return f / MHZ_PER_GAIN

    secax = ax1.secondary_xaxis('top', functions=(gain2freq, freq2gain))
    secax.set_xlabel("Rabi Frequency $\Omega/2\pi$ (MHz)")
    
    plt.tight_layout()
    plt.show()

    # ======================================================
    # 5. SAVE
    # ======================================================
    
    # Try importing saver
    try:
        utils_path = r"C:\qick_scripts\Tanvir_qick_v1_codes\single_qubit_transmon"
        if utils_path not in sys.path: sys.path.append(utils_path)
        from utils import save_experiment_data
        
        # Create Dummy Config for saving context
        config = {
            "Note": "Phase Decay Re-Analysis",
            "Calibration_Slope_MHz_Gain": MHZ_PER_GAIN,
            "Source_File": TARGET_FILE
        }
        
        summary_data = {
            "Gains": gains,
            "Freqs_MHz": freq_axis_mhz,
            "Tphi_Std": taus_std,
            "Tphi_Inv": taus_inv,
            "Err_Std": errs_std,
            "Err_Inv": errs_inv
        }
        
        save_experiment_data(summary_data, config, fig, "Analysis_PhaseDecay_Summary", BASE_DIR)
        print("Analysis saved successfully.")
        
    except ImportError:
        # Fallback manual save if utils fail
        save_dir = os.path.join(BASE_DIR, 'images', TARGET_DATE)
        plt.savefig(os.path.join(save_dir, "Analysis_PhaseDecay_Summary.png"))
        print(f"Utils not found. Image saved manually to {save_dir}")
#%% Combined plot all gains vs T1rho

import numpy as np
import matplotlib.pyplot as plt
import scipy.optimize as sciopt

# ======================================================
# 1. RECONSTRUCTION STEP (Fixing missing variable)
# ======================================================

print("Reconstructing fits from raw data...")

# Fit Function
def fit_decay(x, ofs, tau, amp):
    return ofs + amp * np.exp(-x/tau)

# Time axis (assuming it is still in memory or recreated)
# If tau_list is 0 to 1000 with 200 points:
if 'tau_list' not in locals():
    # Fallback if variable lost
    tau_list = np.linspace(0, 1000, 200) 
xs = np.array(tau_list)

# Check if we have the lists or arrays
try:
    # Convert list of arrays to 2D numpy array if needed
    I_mat_inv = np.array(master_I_inv) 
    I_mat_std = np.array(master_I_std)
    
    # Re-calculate fits for Standard (just to be safe/consistent)
    fit_results_T1rho_std = []
    for trace in I_mat_std:
        p0 = [trace.mean(), xs[-1]/2, trace.max()-trace.min()]
        try:
            popt, _ = sciopt.curve_fit(fit_decay, xs, trace, p0, maxfev=2000)
            fit_results_T1rho_std.append(popt[1])
        except:
            fit_results_T1rho_std.append(0)

    # Re-calculate fits for Inverted (The missing one!)
    fit_results_T1rho_inv = []
    for trace in I_mat_inv:
        p0 = [trace.mean(), xs[-1]/2, trace.max()-trace.min()]
        try:
            popt, _ = sciopt.curve_fit(fit_decay, xs, trace, p0, maxfev=2000)
            fit_results_T1rho_inv.append(popt[1])
        except:
            fit_results_T1rho_inv.append(0)
            
    print(f"Reconstruction Complete. Fitted {len(fit_results_T1rho_inv)} traces.")

except NameError:
    print("Error: 'master_I_inv' not found in variables. Cannot reconstruct.")
    # Stop execution or handle error
    fit_results_T1rho_std = []
    fit_results_T1rho_inv = []

# ======================================================
# 2. PLOT SETUP
# ======================================================

# Calibration Constants
PI_SIGMA_US = 0.0345   # 34.5 ns
PI_GAIN_CALIB = 11000 

# Calculate Slope
f_peak_mhz = 1.0 / (2 * PI_SIGMA_US * np.sqrt(2 * np.pi))
mhz_per_gain = 0.0007#f_peak_mhz / PI_GAIN_CALIB

# Process Rates first to get lengths
t1_std = np.array(fit_results_T1rho_std)
t1_inv = np.array(fit_results_T1rho_inv)

# --- FIX: Handle Length Mismatch between Gain List and Data ---
if 'gain_sweep_list' in locals():
    # If the data length (31) doesn't match the config (30), regenerate axis
    if len(gain_sweep_list) != len(t1_std):
        print(f"Warning: Data has {len(t1_std)} points but Gain List has {len(gain_sweep_list)}.")
        print(f"Regenerating Gain Axis from {gain_sweep_list[0]} to {gain_sweep_list[-1]}...")
        gains = np.linspace(gain_sweep_list[0], gain_sweep_list[-1], len(t1_std), dtype=int)
    else:
        gains = np.array(gain_sweep_list)
else:
    # Fallback if variable missing
    gains = np.linspace(100, 10000, len(t1_std), dtype=int)

freq_axis_mhz = gains * mhz_per_gain

rates_std = np.zeros_like(t1_std)
mask_std = t1_std > 0
rates_std[mask_std] = 1000.0 / t1_std[mask_std]

rates_inv = np.zeros_like(t1_inv)
mask_inv = t1_inv > 0
rates_inv[mask_inv] = 1000.0 / t1_inv[mask_inv]

# ======================================================
# 3. PLOTTING
# ======================================================

# --- PLOT 1: T1rho (Time) vs Gain ---
fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

ax1.set_title("Spin Locking Coherence ($T_{1\\rho}$) vs Gain")
ax1.plot(gains, t1_std, 'o-', color='tab:blue', label="Standard (No Pi)")
ax1.set_ylabel("$T_{1\\rho}$ ($\mu s$)")
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2.plot(gains, t1_inv, 's-', color='tab:red', label="Inverted (With Pi)")
ax2.set_ylabel("$T_{1\\rho}$ ($\mu s$)")
ax2.set_xlabel("Lock Gain (DAC)")
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()

# --- PLOT 2: Noise Spectroscopy (Rate vs Freq) ---
fig2 = plt.figure(figsize=(10, 6))
plt.title("Noise Spectroscopy ($1/T_{1\\rho}$ vs $\Omega$)")
plt.plot(freq_axis_mhz, rates_std, 'o-', color='tab:blue', label="Standard")
plt.plot(freq_axis_mhz, rates_inv, 's--', color='tab:red', alpha=0.5, label="Inverted")
plt.xlabel("Noise Frequency $\Omega/2\pi$ (MHz)")
plt.ylabel("Relaxation Rate (kHz)")
plt.legend()
plt.grid(True, which='both', alpha=0.3)
plt.tight_layout()

# ======================================================
# 4. SAVE (Since we just reconstructed the missing data!)
# ======================================================
# Import saver if needed, or just save locally
try:
    summary_data = {
        "Gains": gains,
        "Freqs_MHz": freq_axis_mhz,
        "T1rho_Std_us": t1_std,
        "T1rho_Inv_us": t1_inv,
        "Rates_Std_kHz": rates_std,
        "Rates_Inv_kHz": rates_inv,
        # Save matrices so you don't lose them again
        "Matrix_I_Std": I_mat_std,
        "Matrix_I_Inv": I_mat_inv
    }
    
    # Try importing saver from user path if not present
    if 'save_experiment_data' not in locals():
        import sys
        utils_path = r"C:\qick_scripts\Tanvir_qick_v1_codes\single_qubit_transmon"
        if utils_path not in sys.path: sys.path.append(utils_path)
        from utils import save_experiment_data

    # Dummy config if original lost
    if 'config' not in locals(): config = {'note': 'Reconstructed Data'}

    save_experiment_data(summary_data, config, fig1, "Summary_T1rho_Reconstructed", r'C:\_Data')
    save_experiment_data(summary_data, config, fig2, "Summary_Spectroscopy_Reconstructed", r'C:\_Data')
    print("Reconstructed data saved successfully.")
except Exception as e:
    print(f"Could not save to file: {e}")

plt.show()


#%% getting the data from pc and replot

import h5py
import numpy as np
import matplotlib.pyplot as plt
import scipy.optimize as sciopt
import os

# ======================================================
# 1. FILE SETTINGS (EDIT HERE)
# ======================================================
BASE_DIR = r'C:\_Data'
TARGET_DATE = "20251129" 
TARGET_FILE = "035938_Summary_T1rho_Comparison_Full" # Do not include .h5

# Calibration Constants (For Frequency Axis)
PI_SIGMA_US = 0.0345   # 34.5 ns
PI_GAIN_CALIB = 11000  

# ======================================================
# 2. LOADING FUNCTION
# ======================================================
def load_h5_data(base_dir, date, filename):
    filepath = os.path.join(base_dir, 'datas', date, filename + ".h5")
    print(f"Loading: {filepath}")
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
        
    data_dict = {}
    with h5py.File(filepath, 'r') as f:
        # Load all datasets from the 'data' group
        if 'data' in f:
            for key in f['data'].keys():
                data_dict[key] = f['data'][key][:]
        else:
            # Fallback for older file structures
            for key in f.keys():
                data_dict[key] = f[key][:]
                
    return data_dict

# ======================================================
# 3. ANALYSIS LOGIC
# ======================================================
def fit_decay(x, ofs, tau, amp):
    return ofs + amp * np.exp(-x/tau)

def analyze_dataset(data):
    # Extract Axes
    gains = data['Gains']
    times = data['Times_us']
    
    # Extract Raw Matrices (Shape: [Num_Gains, Num_Times])
    mat_i_std = data['Matrix_I_Std']
    mat_i_inv = data['Matrix_I_Inv']
    
    print(f"Data Loaded: {len(gains)} Gain points, {len(times)} Time points.")
    print("Re-fitting data...")

    # Containers
    results = {
        "Std": {"T1rho": [], "Err": []},
        "Inv": {"T1rho": [], "Err": []}
    }

    # Fitting Loop
    for i, gain in enumerate(gains):
        # --- Fit Standard ---
        trace_std = mat_i_std[i]
        # Guess: [Offset, Tau, Amp]
        p0_std = [trace_std.mean(), times[-1]/2, trace_std.max()-trace_std.min()]
        try:
            popt, pcov = sciopt.curve_fit(fit_decay, times, trace_std, p0=p0_std, maxfev=2000)
            results["Std"]["T1rho"].append(popt[1])
            results["Std"]["Err"].append(np.sqrt(np.diag(pcov))[1])
        except:
            results["Std"]["T1rho"].append(0)
            results["Std"]["Err"].append(0)

        # --- Fit Inverted ---
        trace_inv = mat_i_inv[i]
        p0_inv = [trace_inv.mean(), times[-1]/2, trace_inv.max()-trace_inv.min()]
        try:
            popt, pcov = sciopt.curve_fit(fit_decay, times, trace_inv, p0=p0_inv, maxfev=2000)
            results["Inv"]["T1rho"].append(popt[1])
            results["Inv"]["Err"].append(np.sqrt(np.diag(pcov))[1])
        except:
            results["Inv"]["T1rho"].append(0)
            results["Inv"]["Err"].append(0)
            
    return gains, results

# ======================================================
# 4. EXECUTION & PLOTTING
# ======================================================
if __name__ == "__main__":
    # A. Load
    raw_data = load_h5_data(BASE_DIR, TARGET_DATE, TARGET_FILE)
    
    # B. Analyze
    gains, fits = analyze_dataset(raw_data)
    
    # C. Calculate Frequency Axis
    # f_peak = 1 / (2 * sigma * sqrt(2pi))
    f_peak_mhz = 1.0 / (2 * PI_SIGMA_US * np.sqrt(2 * np.pi))
    mhz_per_gain = 0.0007#f_peak_mhz / PI_GAIN_CALIB
    freq_axis_mhz = gains * mhz_per_gain
    
    print(f"Calibration Slope: {mhz_per_gain*1000:.4f} kHz/Gain")

    # D. Calculate Rates (kHz)
    # Rate = 1000 / T1(us)
    t1_std = np.array(fits["Std"]["T1rho"])
    t1_inv = np.array(fits["Inv"]["T1rho"])
    
    rates_std = np.zeros_like(t1_std)
    mask_std = t1_std > 0
    rates_std[mask_std] = 1000.0 / t1_std[mask_std]

    rates_inv = np.zeros_like(t1_inv)
    mask_inv = t1_inv > 0
    rates_inv[mask_inv] = 1000.0 / t1_inv[mask_inv]

    # --- PLOT 1: T1rho vs Gain ---
    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    
    ax1.set_title(f"Spin Locking Analysis | {TARGET_FILE}")
    ax1.errorbar(gains, t1_std, yerr=fits["Std"]["Err"], fmt='o-', color='tab:blue', label="Standard (No Pi)")
    ax1.set_ylabel("$T_{1\\rho}$ ($\mu s$)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    ax2.errorbar(gains, t1_inv, yerr=fits["Inv"]["Err"], fmt='s-', color='tab:red', label="Inverted (With Pi)")
    ax2.set_ylabel("$T_{1\\rho}$ ($\mu s$)")
    ax2.set_xlabel("Lock Gain (DAC)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    plt.tight_layout()
    
    # --- PLOT 2: Noise Spectroscopy ---
    fig2 = plt.figure(figsize=(10, 6))
    plt.title("Noise Spectroscopy ($1/T_{1\\rho}$ vs $\Omega$)")
    
    plt.plot(freq_axis_mhz, rates_std, 'o-', color='tab:blue', label="Standard")
    plt.plot(freq_axis_mhz, rates_inv, 's--', color='tab:red', alpha=0.5, label="Inverted")
    
    plt.xlabel("Noise Frequency $\Omega/2\pi$ (MHz)")
    plt.ylabel("Relaxation Rate (kHz)")
    plt.legend()
    plt.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    
    plt.show()
    
    

#%%

import h5py
import numpy as np
import matplotlib.pyplot as plt
import scipy.optimize as sciopt
import os
import sys
import json

# ======================================================
# 1. FILE SETTINGS & IMPORTS
# ======================================================
BASE_DIR = r'C:\_Data'
TARGET_DATE = "20251129" 
TARGET_FILE = "035938_Summary_T1rho_Comparison_Full" # Do not include .h5

# Calibration Constants (For Frequency Axis)
PI_SIGMA_US = 0.0345   # 34.5 ns
PI_GAIN_CALIB = 11000  

# --- Import Saver Utility ---
utils_path = r"C:\qick_scripts\Tanvir_qick_v1_codes\single_qubit_transmon"
if utils_path not in sys.path:
    sys.path.append(utils_path)
try:
    from utils import save_experiment_data
    print("Saver utility loaded successfully.")
except ImportError:
    print("Warning: Could not import 'save_experiment_data'. Plots will not be saved.")

# ======================================================
# 2. LOADING FUNCTION
# ======================================================
def load_data_and_config(base_dir, date, filename):
    # 1. Load Data (HDF5)
    h5_path = os.path.join(base_dir, 'datas', date, filename + ".h5")
    print(f"Loading Data: {h5_path}")
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"File not found: {h5_path}")
        
    data_dict = {}
    with h5py.File(h5_path, 'r') as f:
        if 'data' in f:
            for key in f['data'].keys():
                data_dict[key] = f['data'][key][:]
        else:
            for key in f.keys():
                data_dict[key] = f[key][:]

    # 2. Load Config (JSON) - To preserve metadata
    json_path = os.path.join(base_dir, 'metadata', date, filename + ".json")
    config = {}
    if os.path.exists(json_path):
        print(f"Loading Metadata: {json_path}")
        with open(json_path, 'r') as f:
            config = json.load(f)
    else:
        print("Warning: Metadata JSON not found. Creating empty config.")
        config = {"Note": "Re-analysis script"}
                
    return data_dict, config

# ======================================================
# 3. ANALYSIS LOGIC
# ======================================================
def fit_decay(x, ofs, tau, amp):
    return ofs + amp * np.exp(-x/tau)

def analyze_dataset(data):
    # Extract Axes
    gains = data['Gains']
    times = data['Times_us']
    
    # Extract Raw Matrices (Shape: [Num_Gains, Num_Times])
    mat_i_std = data['Matrix_I_Std']
    mat_i_inv = data['Matrix_I_Inv']
    
    print(f"Data Loaded: {len(gains)} Gain points, {len(times)} Time points.")
    print("Re-fitting data...")

    # Containers
    results = {
        "Std": {"T1rho": [], "Err": []},
        "Inv": {"T1rho": [], "Err": []}
    }

    # Fitting Loop
    for i, gain in enumerate(gains):
        # --- Fit Standard ---
        trace_std = mat_i_std[i]
        p0_std = [trace_std.mean(), times[-1]/2, trace_std.max()-trace_std.min()]
        try:
            popt, pcov = sciopt.curve_fit(fit_decay, times, trace_std, p0=p0_std, maxfev=2000)
            results["Std"]["T1rho"].append(popt[1])
            results["Std"]["Err"].append(np.sqrt(np.diag(pcov))[1])
        except:
            results["Std"]["T1rho"].append(0)
            results["Std"]["Err"].append(0)

        # --- Fit Inverted ---
        trace_inv = mat_i_inv[i]
        p0_inv = [trace_inv.mean(), times[-1]/2, trace_inv.max()-trace_inv.min()]
        try:
            popt, pcov = sciopt.curve_fit(fit_decay, times, trace_inv, p0=p0_inv, maxfev=2000)
            results["Inv"]["T1rho"].append(popt[1])
            results["Inv"]["Err"].append(np.sqrt(np.diag(pcov))[1])
        except:
            results["Inv"]["T1rho"].append(0)
            results["Inv"]["Err"].append(0)
            
    return gains, results

# ======================================================
# 4. EXECUTION & PLOTTING
# ======================================================
if __name__ == "__main__":
    # A. Load
    raw_data, config = load_data_and_config(BASE_DIR, TARGET_DATE, TARGET_FILE)
    
    # B. Analyze
    gains, fits = analyze_dataset(raw_data)
    
    # C. Calculate Frequency Axis
    f_peak_mhz = 1.0 / (2 * PI_SIGMA_US * np.sqrt(2 * np.pi))
    mhz_per_gain = 0.0007#f_peak_mhz / PI_GAIN_CALIB
    freq_axis_mhz = gains * mhz_per_gain
    
    print(f"Calibration Slope: {mhz_per_gain*1000:.4f} kHz/Gain")

    # D. Calculate Rates (kHz)
    t1_std = np.array(fits["Std"]["T1rho"])
    t1_inv = np.array(fits["Inv"]["T1rho"])
    
    rates_std = np.zeros_like(t1_std)
    mask_std = t1_std > 0
    rates_std[mask_std] = 1000.0 / t1_std[mask_std]

    rates_inv = np.zeros_like(t1_inv)
    mask_inv = t1_inv > 0
    rates_inv[mask_inv] = 1000.0 / t1_inv[mask_inv]

    # --- PLOT 1: T1rho vs Gain ---
    fig1, (ax1) = plt.subplots(1, 1, figsize=(10, 6), sharex=True)
    
    ax1.set_title(f"Spin Locking Analysis | {TARGET_FILE}")
    ax1.errorbar(gains * mhz_per_gain, t1_std, yerr=fits["Std"]["Err"], fmt='o-', color='tab:blue', label="Standard (No Pi)")
    ax1.set_ylabel("$T_{1\\rho}$ ($\mu s$)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    ax1.errorbar(gains* mhz_per_gain, t1_inv, yerr=fits["Inv"]["Err"], fmt='s-', color='tab:red', label="Inverted (With Pi)")
    ax1.set_ylabel("$T_{1\\rho}$ ($\mu s$)")
    ax1.set_xlabel("Noise Frequency $\Omega/2\pi$ (MHz)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    plt.tight_layout()
    
    # --- PLOT 2: Noise Spectroscopy ---
    fig2 = plt.figure(figsize=(10, 6))
    plt.title("Noise Spectroscopy ($1/T_{1\\rho}$ vs $\Omega$)")
    
    plt.plot(freq_axis_mhz, rates_std, 'o-', color='tab:blue', label="Standard")
    plt.plot(freq_axis_mhz, rates_inv, 's--', color='tab:red', alpha=0.5, label="Inverted")
    
    plt.xlabel("Noise Frequency $\Omega/2\pi$ (MHz)")
    plt.ylabel("Relaxation Rate (kHz)")
    plt.legend()
    plt.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    
    plt.show()

    # ======================================================
    # 5. SAVE RESULTS
    # ======================================================
    if 'save_experiment_data' in locals():
        # Prepare Analysis Packet
        analysis_packet = {
            "Gains": gains,
            "Freqs_MHz": freq_axis_mhz,
            "T1rho_Std": t1_std,
            "T1rho_Inv": t1_inv,
            "Rates_Std_kHz": rates_std,
            "Rates_Inv_kHz": rates_inv,
            "Fit_Err_Std": fits["Std"]["Err"],
            "Fit_Err_Inv": fits["Inv"]["Err"]
        }
        
        # Save T1rho Plot
        save_experiment_data(analysis_packet, config, fig1, "Analysis_T1rho_vs_Gain", BASE_DIR)
        
        # Save Spectroscopy Plot
        save_experiment_data(analysis_packet, config, fig2, "Analysis_Noise_Spectroscopy", BASE_DIR)
        
        print("Analysis plots and data saved to designated folders.")    
#%% Spin locking gain sweep

import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as sciopt
import time
import os
from tqdm.notebook import tqdm # Use notebook version if in Jupyter, else standard tqdm


from Tanvir_qick_v1_codes.single_qubit_transmon.utils import save_experiment_data

# ======================================================
# 1. EXPERIMENT CONFIGURATION & OPTIMIZATION
# ======================================================



# ======================================================
#1.1 Sweep Config
#======================================================


# --- Define the Sweep of Gains (The Spectroscopy Axis) ---
# Start near your calibrated pi_gain and go up.
# Ensure the highest gain doesn't cause leakage (Rabi freq << anharmonicity).
gain_sweep_list = np.linspace(0, 300, 2, dtype=int)

# --- OPTIMIZATION: Reduce Time Points ---
# 1000 points is too slow (20 mins/run).
# 75 points is sufficient for a good fit and will run ~13x faster.
# tau_list = np.linspace(0, 500, 100)


# # ======================================================
# # OVERNIGHT "SMART SWEEP" CONFIGURATION
# # ======================================================

# # --- 1. Define the Non-Uniform Gain Sweep Vector ---
# # Region 1: Coarse sweep over the low-gain plateau
# gains_low = np.linspace(300, 1800, 1, dtype=int, endpoint=False)

# # Region 2: HIGH DENSITY sweep over the resonance dip (The critical part)
# # Spacing is roughly 24 DAC units here.
# gains_dip = np.linspace(1800, 3000, 1, dtype=int, endpoint=False)

# # Region 3: Coarse sweep over the recovery tail
# # Ensure we don't go too high to cause leakage (stop at 3500)
# gains_high = np.linspace(4000, 6500, 40, dtype=int)

# # Combine them into one master sweep list
# gain_sweep_list = np.concatenate([gains_low, gains_dip, gains_high])
# # Remove potential duplicate points at the boundaries just in case
# gain_sweep_list = np.unique(gain_sweep_list)


# --- 2. Other Parameters ---
# Keep time points the same, they worked well.
tau_list = np.linspace(0, 50, 100)


# # --- Part 1: High Density for the first 50 us ---
# # 50 points from 0 to 50 (endpoint=False to avoid a duplicate 50.0)
# tau_fast = np.linspace(0, 50, 50, endpoint=False)

# # --- Part 2: Lower Density for the tail up to 500 us ---
# # 50 points from 50 to 500
# tau_slow = np.linspace(50, 500, 50)

# # --- Combine them into one master list ---
# tau_list = np.concatenate([tau_fast, tau_slow])

base_cfg = {
    # DOUBLE the reps for cleaner data and smaller error bars
    "reps": 50,                 
    # Keep relax delay long for your high-T1 qubit
    "relax_delay": 120,          
}

# Merge with hardware configs
config = {**hw_cfg, **readout_cfg, **qubit_cfg, **base_cfg}

# ======================================================
# TIME ESTIMATE CALCULATION
# ======================================================
# Rough cycle time: relax_delay + average_pulse_len + overhead overhead
avg_cycle_us = base_cfg["relax_delay"] + (tau_list[-1]/2) + 150 
total_shots = len(gain_sweep_list) * len(tau_list) * base_cfg["reps"]
total_time_minutes = (total_shots * avg_cycle_us * 1e-6) / 60.0
total_time_hours = total_time_minutes / 60.0

print(f"=== OVERNIGHT High-Resolution Spin Locking Sweep ===")
print(f"Gains: {len(gain_sweep_list)} points (Targeted density in the dip)")
print(f"Time pts/gain: {len(tau_list)}")
print(f"Reps: {base_cfg['reps']} (Doubled from previous run)")
print("-" * 40)
print(f"Estimated Total Time: ~{total_time_hours:.1f} hours")
print("Ensure the fridge is stable for this duration.")
print("=" * 40)
# ======================================================




base_cfg = {
    "reps": 500,                # Keep high reps for good SNR
    "relax_delay": 1200,         # Delay between reps (us)
    # "lock_gain" will be set in the loop
}

# Merge with hardware configs
config = {**hw_cfg, **readout_cfg, **qubit_cfg, **base_cfg}


# ======================================================
# 2. Define Analysis Functions
# ======================================================
def fit_decay(x, ofs, tau, amp):
    return ofs + amp * np.exp(-x/tau)

# Define containers for sweep results
sweep_gains = []
sweep_t1rho = []
sweep_t1rho_err = []

raw_matrix_I = []  # Will become a 2D array: [Gain_Index, Time_Index]
raw_matrix_Q = []

print(f"Starting Spin Locking Gain Sweep over {len(gain_sweep_list)} points.")
print(f"Time sweep pts per gain: {len(tau_list)}")
estimated_time = len(gain_sweep_list) * len(tau_list) * config["reps"] * (config["relax_delay"]*1e-6 + 250e-6) / 60.0
print(f"Rough Estimated Total Time: ~{estimated_time:.1f} mins")

# ======================================================
# 3. THE MAIN SWEEP LOOP
# ======================================================
# Outer loop iterates through different Locking Gains
for gain_idx, current_lock_gain in enumerate(tqdm(gain_sweep_list, desc="Gain Sweep")):
    
    # === FIX 1: Cast numpy int to standard python int ===
    config["lock_gain"] = int(current_lock_gain)
    
    print(f"\n=== Running Gain {gain_idx+1}/{len(gain_sweep_list)}: {config['lock_gain']} DAC units ===")
    
    print(config)
    # --- Inner Loop: Tau Sweep (Data Acquisition) ---
    i_data = []
    q_data = []
    
    # Use leave=False so the inner progress bar clears after each gain
    for tau in tqdm(tau_list, desc=f"Tau Sweep (G={config['lock_gain']})", leave=False):
        
        # === FIX 2: Cast numpy float to standard python float ===
        config["lock_length"] = float(tau)
        # print(config)
        
        # Now create the program with standard types in the config
        prog = SpinLockingProgram(soccfg, config)
        result = prog.acquire(soc, load_pulses=True, progress=False, threshold = config["threshold"])
        
        # Handle potential QICK return format differences
        if isinstance(result, tuple) and len(result) == 3:
             avgi, avgq = result[1], result[2]
        else:
             avgi, avgq = result[0], result[1]

        i_data.append(avgi[0][0])
        q_data.append(avgq[0][0])

    # --- Data Processing for this Gain ---
    xs = np.array(tau_list)
    i_vals = np.array(i_data)
    q_vals = np.array(q_data)
    
    raw_matrix_I.append(i_vals)
    raw_matrix_Q.append(q_vals)

    # Calculate required metrics for saving/plotting
    amp = np.abs(i_vals + 1j*q_vals)
    phase = np.angle(i_vals + 1j*q_vals, deg=True)
    
    # Rotate to real axis
    phase_rot_rad = np.angle(np.mean(i_vals + 1j*q_vals))
    ys = i_vals * np.cos(phase_rot_rad) + q_vals * np.sin(phase_rot_rad)
    proj = ys # Alias for saving block

    # --- Fitting for this Gain ---
    # Initial Guess: [Offset, Tau, Amplitude]
    p0 = [ys.mean(), xs[-1]/2, ys.max()-ys.min()]
    
    try:
        popt, pcov = sciopt.curve_fit(fit_decay, xs, ys, p0)
        perr = np.sqrt(np.diag(pcov))
        t1rho_val = popt[1]
        t1rho_e = perr[1]
        print(f" -> Fit Success: T1rho = {t1rho_val:.3f} ± {t1rho_e:.3f} us")
    except:
        print(" -> Fit failed.")
        popt = p0
        t1rho_val = 0.0 # Mark failed fits
        t1rho_e = 0.0

    # Append summary results
    sweep_gains.append(current_lock_gain)
    sweep_t1rho.append(t1rho_val)
    sweep_t1rho_err.append(t1rho_e)

    # ======================================================
    # SAVE INDIVIDUAL PLOT & DATA (Per Gain)
    # ======================================================
   

    # --- Plotting ---
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1], figsize=(8, 6))
    ax0.set_title(f"T1rho | Gain={current_lock_gain} | T1rho={t1rho_val:.1f}us")
    ax0.plot(xs, ys, 'o', label="Data", alpha=0.5)
    ax0.plot(xs, fit_decay(xs, *popt), 'r-', label="Fit")
    ax0.set_ylabel("Signal (a.u.)")
    ax0.legend()
    ax0.grid(True, alpha=0.3)
    
    ax1.plot(xs, ys - fit_decay(xs, *popt), 's-', markersize=4, color='tab:blue')
    ax1.set_ylabel("Residuals")
    ax1.set_xlabel("Lock Duration (us)")
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()

    # Save Plot

    # instead of one big confusing 'QA' array, we save them by name.
    packet_data = {
        "times_us": xs,
        "I_data": i_vals,
        "Q_data": q_vals,
        "Projected": proj,
        "Fit_Curve": fit_decay(xs, *popt),
        "Residuals": ys - fit_decay(xs, *popt),
        "T1rho_fit_val": t1rho_val,
        "T1rho_fit_err": t1rho_e
    }
    
    # 2. Call the Master Saver
    # Prefix includes gain so you can identify it easily
    save_experiment_data(
        data_dict=packet_data,
        config_dict=config,     # Your experiment config
        fig_handle=fig,         # The plot you just made
        prefix=f"T1rho_Gain{current_lock_gain}",
        base_dir=r'C:\_Data'
    )
    
    # Close plot to free memory
    plt.close(fig)
    
    
    
    


# ======================================================
# 4. FINAL SUMMARY PLOT (The Noise Spectroscopy Result)
# ======================================================
print("\n=== Sweep Complete ===")



# Convert lists to numpy arrays for saving
# Shape will be (Num_Gains, Num_TimePoints)
I_cube = np.array(raw_matrix_I)
Q_cube = np.array(raw_matrix_Q)

# 1. Prepare Summary Data
# Now this dictionary contains EVERYTHING: The fits AND the raw data
summary_data = {
    # The Axes
    "Gains": np.array(gain_sweep_list),      # Y-axis
    "Times_us": np.array(tau_list),          # X-axis
    
    # The Fit Results (Scalars)
    "T1rho_us": np.array(sweep_t1rho),
    "T1rho_err": np.array(sweep_t1rho_err),
    "Gamma_kHz": 1000.0 / np.array(sweep_t1rho), # Handle div by zero if needed
    
    # The RAW DATA (Matrices)
    "I_Matrix": I_cube,
    "Q_Matrix": Q_cube,
}

# 2. Save Summary using the Master Saver
save_experiment_data(
    data_dict=summary_data,
    config_dict=config, 
    fig_handle=plt.gcf(), 
    prefix="Summary_NoiseSpectroscopy_FullData",
    base_dir=r'C:\_Data'
)



# Filter out failed fits (where T1rho was set to 0)
valid_mask = np.array(sweep_t1rho) > 0
gains_final = np.array(sweep_gains)[valid_mask]
t1rho_final = np.array(sweep_t1rho)[valid_mask]
yerr_final = np.array(sweep_t1rho_err)[valid_mask]

# Calculate Relaxation Rates (Gamma = 1/T1rho)
# Convert T1rho from us to s, then take inverse. Result in Hz.
# Gamma (kHz) = 1000 / T1rho (us)
gamma_final = 1000.0 / t1rho_final
# Propagate error: d(1/x) = dx / x^2
gamma_err_final = 1000.0 * yerr_final / (t1rho_final**2)

plt.figure(figsize=(10, 6))
plt.title("Noise Spectroscopy Results: gamma1rho Rates")
plt.errorbar(gains_final, gamma_final, yerr=gamma_err_final, fmt='-o', capsize=4, color='b')
plt.xlabel("Lock Gain (DAC Units) $\propto \Omega$")
plt.ylabel("Relaxation Rate $\Gamma_{1\\rho}$ (kHz)")
plt.grid(True, which='both', alpha=0.3)

# Save Summary Plot


date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_gamma1_rho_summary.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

QA = np.concatenate([xs,amp, phase,proj])
fn1 = os.path.join(r'C:\_Data', 'datas/%s_gamma11_rho_summary.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn1, QA)


plt.show()




plt.figure(figsize=(10, 6))
plt.title("Noise Spectroscopy: Coherence Times ($T_{1\\rho}$)")

# Plotting T1rho (us) directly on the Y-axis
# Using a different color (red) to distinguish from the rate plot
plt.errorbar(gains_final, t1rho_final, yerr=yerr_final, fmt='-o', capsize=4, color='tab:red')

plt.xlabel("Lock Gain (DAC Units) $\propto \Omega$")
plt.ylabel("Coherence Time $T_{1\\rho}$ ($\mu$s)")
plt.grid(True, which='both', alpha=0.3)

# ... (After calculating gamma_final and plotting the summary) ...

# 1. Prepare Summary Data
summary_data = {
    "Gains": gains_final,
    "T1rho_us": t1rho_final,
    "T1rho_err": yerr_final,
    "Gamma_kHz": gamma_final,
    "Gamma_err": gamma_err_final
}

# 2. Save Summary
# Note: we pass 'config' here too, so we know what settings generated this summary
save_experiment_data(
    data_dict=summary_data,
    config_dict=config, 
    fig_handle=plt.gcf(), # Get Current Figure
    prefix="Summary_NoiseSpectroscopy",
    base_dir=r'C:\_Data'
)

plt.show()

#%% Checkign the script to get the data and replot
import h5py
import json
import matplotlib.pyplot as plt
import numpy as np
import os

# ======================================================
# 1. SETTINGS
# ======================================================
BASE_DIR = r'C:\_Data'
TARGET_DATE = "20251125"
# Copy the timestamp from your output:
TARGET_FILE = "225640_Summary_NoiseSpectroscopy_FullData" 

# ======================================================
# 2. LOADING
# ======================================================
def load_experiment(date, filename, base_dir):
    h5_path = os.path.join(base_dir, 'datas', date, filename + ".h5")
    json_path = os.path.join(base_dir, 'metadata', date, filename + ".json")
    
    with open(json_path, 'r') as f:
        config = json.load(f)
        
    data = {}
    with h5py.File(h5_path, 'r') as f:
        for key in f['data'].keys():
            data[key] = f['data'][key][:]
    return data, config

# ======================================================
# 3. PLOTTING
# ======================================================
if __name__ == "__main__":
    print(f"Loading: {TARGET_FILE}...")
    data, config = load_experiment(TARGET_DATE, TARGET_FILE, BASE_DIR)
    keys = data.keys()

    # --- PART A: Plot the Noise Spectrum (Rate vs Gain) ---
    if "Gamma_kHz" in keys:
        gains = data['Gains']
        rates = data['Gamma_kHz']
        errors = data['Gamma_err']
        
        plt.figure(figsize=(10, 5))
        plt.errorbar(gains, rates, yerr=errors, fmt='-o', color='b', capsize=4)
        plt.title("1. Noise Spectroscopy (The Result)")
        plt.xlabel("Gain (DAC)")
        plt.ylabel("Relaxation Rate (kHz)")
        plt.grid(True, alpha=0.3)
        plt.show()

    # --- PART B: Plot the Raw Data Colormap (The "Chevron") ---
    if "I_Matrix" in keys:
        I_mat = data['I_Matrix']
        Q_mat = data['I_Matrix'] # Using I for now, or use Magnitude
        gains = data['Gains']
        times = data['Times_us']
        
        # Calculate Magnitude
        Mag_mat = np.abs(I_mat + 1j*Q_mat)
        
        plt.figure(figsize=(10, 6))
        # Extent = [Xmin, Xmax, Ymin, Ymax]
        extent = [times[0], times[-1], gains[0], gains[-1]]
        
        plt.imshow(Mag_mat, aspect='auto', origin='lower', extent=extent, cmap='viridis')
        plt.title("2. Raw Data Matrix (Gain vs Time)")
        plt.xlabel("Lock Duration (us)")
        plt.ylabel("Gain (DAC)")
        plt.colorbar(label="Magnitude")
        plt.show()

        # --- PART C: The Slicer (Compare 2 specific Gains) ---
        # Let's pick two indices to compare: one low gain, one high gain
        idx_A = 0               # First Gain in list
        idx_B = len(gains) // 2 # Middle Gain in list
        
        gain_A = gains[idx_A]
        gain_B = gains[idx_B]
        
        trace_A = Mag_mat[idx_A, :]
        trace_B = Mag_mat[idx_B, :]
        
        plt.figure(figsize=(8, 5))
        plt.plot(times, trace_A, 'o-', label=f"Gain {gain_A}")
        plt.plot(times, trace_B, 's-', label=f"Gain {gain_B}")
        plt.title("3. Decay Comparison (Slices from Matrix)")
        plt.xlabel("Time (us)")
        plt.ylabel("Magnitude")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
#%% Calculate Sz noise spectrum

import h5py
import numpy as np
import matplotlib.pyplot as plt
import scipy.optimize as sciopt
import os

# ======================================================
# 1. SETTINGS
# ======================================================
BASE_DIR = r'C:\_Data'
TARGET_DATE = "20251129"
# Your 6-hour sweep file
TARGET_FILE = "180833_Summary_T1rho_Comparison_Full" 

# --- INPUT YOUR MEASURED T1 HERE ---
MEASURED_T1_US = 200.0 

# Calibration (from previous steps)
MHZ_PER_GAIN = 0.00070092 

# ======================================================
# 2. HELPER FUNCTIONS
# ======================================================
def load_h5_data(base_dir, date, filename):
    filepath = os.path.join(base_dir, 'datas', date, filename + ".h5")
    print(f"Loading: {filepath}")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
        
    data = {}
    with h5py.File(filepath, 'r') as f:
        # Load all keys (handles both root and 'data' group structures)
        if 'data' in f:
            for k in f['data'].keys():
                data[k] = f['data'][k][:]
        else:
            for k in f.keys():
                data[k] = f[key][:]
    return data

def fit_decay(x, ofs, tau, amp):
    return ofs + amp * np.exp(-x/tau)

def reconstruct_fits(times, matrix_data):
    """Re-fits T1rho from raw I/Q matrix if T1rho is missing"""
    print("Reconstructing fits from raw matrix...")
    taus = []
    for trace in matrix_data:
        p0 = [trace.mean(), times[-1]/2, trace.max()-trace.min()]
        try:
            popt, _ = sciopt.curve_fit(fit_decay, times, trace, p0=p0, maxfev=2000)
            taus.append(popt[1])
        except:
            taus.append(0)
    return np.array(taus)

if __name__ == "__main__":
    # Load
    data = load_h5_data(BASE_DIR, TARGET_DATE, TARGET_FILE)
    gains = data['Gains']
    
    # --- ROBUST DATA LOADING ---
    # Try to load T1rho directly. If missing, reconstruct from Raw Matrix.
    
    # 1. Standard Data
    if 'T1rho_Std_us' in data:
        t1rho_std = data['T1rho_Std_us']
    elif 'Matrix_I_Std' in data:
        t1rho_std = reconstruct_fits(data['Times_us'], data['Matrix_I_Std'])
    else:
        raise KeyError("Could not find Standard T1rho or Matrix_I_Std in file.")

    # 2. Inverted Data (The one that failed)
    if 'T1rho_Inv_us' in data:
        t1rho_inv = data['T1rho_Inv_us']
    elif 'Matrix_I_Inv' in data:
        t1rho_inv = reconstruct_fits(data['Times_us'], data['Matrix_I_Inv'])
    else:
        print("Warning: Inverted data missing. Plotting Standard only.")
        t1rho_inv = np.zeros_like(t1rho_std) # Dummy zero array

    # Calculate Frequency Axis
    omega_mhz = gains * MHZ_PER_GAIN
    
    # --- IMPLEMENTING EQUATION 5 ---
    # Formula: Sz = 2/T1rho - 1/T1
    
    # 1. Convert T1 baseline to Rate (kHz)
    gamma_1 = 1000.0 / MEASURED_T1_US # kHz
    
    # 2. Convert T1rho to Rate (kHz)
    # Mask zeros to avoid div by zero errors
    mask_std = t1rho_std > 0
    gamma_1rho_std = np.zeros_like(t1rho_std)
    gamma_1rho_std[mask_std] = 1000.0 / t1rho_std[mask_std]
    
    mask_inv = t1rho_inv > 0
    gamma_1rho_inv = np.zeros_like(t1rho_inv)
    gamma_1rho_inv[mask_inv] = 1000.0 / t1rho_inv[mask_inv]
    
    # 3. Calculate Sz (in Rate units of kHz)
    # Sz = 2 * Gamma_1rho - Gamma_1
    Sz_std = 2 * gamma_1rho_std - gamma_1
    Sz_inv = 2 * gamma_1rho_inv - gamma_1
    
    # --- PLOTTING ---
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.set_title(f"Noise Spectral Density $S_z(\Omega)$\n(Assumed $T_1 = {MEASURED_T1_US} \mu s$)")
    
    # Plot Standard
    ax.plot(omega_mhz[mask_std], Sz_std[mask_std], 'o-', color='tab:blue', label="Standard")
    
    # Plot Inverted (Only if valid)
    if np.any(mask_inv):
        ax.plot(omega_mhz[mask_inv], Sz_inv[mask_inv], 's--', color='tab:red', alpha=0.6, label="Inverted")
    
    # Add Zero Line (Physical Limit)
    ax.axhline(0, color='k', linestyle='--', linewidth=1, label="Limit ($2 T_1$)")
    
    ax.set_xlabel("Noise Frequency $\Omega/2\pi$ (MHz)")
    ax.set_ylabel("Noise Power Density $S_z$ (kHz)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    
    plt.tight_layout()
    plt.show()

#%% Time_Rabi_XYZ_together
import numpy as np
import matplotlib.pyplot as plt
import time
import os
from tqdm import tqdm
from single_qubit.Time_rabi_XYZ import TimeRabiProgram
# Sweep and run params
start = 3
end = 203
ntps = 1000

# Experimental configuration
expt_cfg = {
    "qubit_gain": qubit_cfg['pi_gain'],  # Ensure pi_gain is set in qubit_cfg
    "start": start, "step": max([1, (end - start) // ntps]),
    "expts": ntps, "reps": 5000, "rounds": 1, "basis": "Z",  # Z-basis measurement
}
config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}  # Combine configs

expt_pts = [expt_cfg["start"] + ii * expt_cfg["step"] for ii in range(expt_cfg["expts"])]
config['qubit_gain'] = int(config['pi_gain']/10)  # Ensure correct gain

config['relax_delay'] = 1200

# Print the config for inspection
print(config)

# Results lists
results_amp_X = []
results_amp_Y = []
results_amp_Z = []

# Loop over basis states (X, Y, Z)
for basis in ['X', 'Y', 'Z']:
    # Update the basis in the config for each iteration
    config["basis"] = basis

    # Results for each basis
    results_amp = []

    # Sweep loop for pulse length
    for length in tqdm(expt_pts):
        config["pulse_length"] = length  # Set pulse length per iteration

        # Initialize the program
        rabi = TimeRabiProgram(soccfg, config)
        avgi, avgq = rabi.acquire(soc, load_pulses=True, progress=False, threshold=readout_cfg["threshold"])  # Run once with progress=False

        # Compute amplitude
        ys = avgi[0][0]
        results_amp.append(ys)

    # Store results for each basis
    if basis == 'X':
        results_amp_X = results_amp
    elif basis == 'Y':
        results_amp_Y = results_amp
    elif basis == 'Z':
        results_amp_Z = results_amp

# Plot all three results (X, Y, Z) on the same figure
plt.figure(figsize=(10, 6))

# Plot the results for each basis
plt.plot(soccfg.cycles2us(np.array(expt_pts), gen_ch=2) * 1000, results_amp_X, 'o-', label='X-basis', color='r', markersize =2)
plt.plot(soccfg.cycles2us(np.array(expt_pts), gen_ch=2) * 1000, results_amp_Y, 's-', label='Y-basis', color='g',markersize =2)
plt.plot(soccfg.cycles2us(np.array(expt_pts), gen_ch=2) * 1000, results_amp_Z, '^-', label='Z-basis', color='b',markersize =2)

# plt.figure(figsize=(10, 6))
# plt.scatter(soccfg.cycles2us(np.array(expt_pts), gen_ch=2) * 1000, results_amp_X, label='X-basis', color='r', marker='o')
# plt.scatter(soccfg.cycles2us(np.array(expt_pts), gen_ch=2) * 1000, results_amp_Y, label='Y-basis', color='g', marker='s')
# plt.scatter(soccfg.cycles2us(np.array(expt_pts), gen_ch=2) * 1000, results_amp_Z, label='Z-basis', color='b', marker='^')

# Add labels and title
plt.title("Length Rabi Oscillations - Basis Comparison")
plt.xlabel("Pulse sigma (ns)")
plt.ylabel("Population (not renormalized)")
plt.grid(True)

# Show legend
plt.legend()

# Show the plot
plt.show()


# Save the plot
date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_time_rabi.png' % (time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

# Save the data (including expt_pts, results_amp, and results_angle)
QA = np.concatenate([expt_pts, results_amp_X, results_amp_Y, results_amp_Z])
fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt' % (time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn1, QA)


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
    
    expt_cfg={ "start":0, "step":2, "expts":100, "reps": 1,
        "relax_delay":1200,"rounds": 5000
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
    
    expt_cfg={"start": 0, "step": 1,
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

#%% T2 (new code)

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import scipy.optimize as sciopt
import os
import time
import h5py
import json
from single_qubit import T2Ramsey

# ======================================================
# 0. HELPER FUNCTIONS (Printing & Saving)
# ======================================================

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32,
                              np.float64)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

def print_config_structured(cfg):
    """Prints config in grouped categories for readability."""
    groups = {
        "Experiment Sweep": ["start", "step", "expts", "reps", "rounds", "phase_step"],
        "Qubit Params": ["f_ge", "sigma", "pi_gain", "qubit_ch", "f_ge_resolved"],
        "Readout Params": ["f_res", "ro_gain", "ro_length", "relax_delay", "ro_ch"],
        "Hardware/System": ["soc", "dac", "adc"]
    }
    
    print("-" * 60)
    print(" CONFIGURATION SUMMARY")
    print("-" * 60)
    
    # Create a copy to track printed keys
    keys_to_print = list(cfg.keys())
    
    for group_name, keywords in groups.items():
        print(f"\n--- {group_name} ---")
        for key in list(keys_to_print):
            # Check if key matches any keyword in the group
            if any(k in key for k in keywords):
                val = cfg[key]
                # Format floats nicely
                if isinstance(val, float):
                    print(f"{key:<25}: {val:.6g}")
                else:
                    print(f"{key:<25}: {val}")
                keys_to_print.remove(key)
    
    # Print leftovers
    if keys_to_print:
        print("\n--- Other ---")
        for key in keys_to_print:
            print(f"{key:<25}: {cfg[key]}")
    print("-" * 60 + "\n")

def estimate_time(cfg, soccfg):
    """Calculates estimated run time."""
    # 1. Get Readout Length in us (handle if it's a list or int)
    if isinstance(cfg['ro_length'], list):
        ro_len_cycles = cfg['ro_length'][0] # Assume ch 0 if list
    else:
        ro_len_cycles = cfg['ro_length']
    
    # Convert cycles to us (approximate using gen_ch 0 clock if unknown)
    ro_len_us = soccfg.cycles2us(ro_len_cycles, gen_ch=0)
    
    # 2. Relax Delay (us)
    relax_us = cfg['relax_delay']
    
    # 3. Total Time per Shot (us) + buffer
    # Sequence: Reset -> Pulse -> Readout -> Relax
    shot_period_us = ro_len_us + relax_us + 10 # 10us buffer for pulses/processing
    
    # 4. Total Shots
    total_shots = cfg['expts'] * cfg['reps'] * cfg['rounds']
    
    total_seconds = (shot_period_us * total_shots) * 1e-6
    
    mins = int(total_seconds // 60)
    secs = int(total_seconds % 60)
    
    print(f"ESTIMATED RUN TIME: {mins} min {secs} sec")
    print("-" * 60 + "\n")

def save_experiment_data(data_dict, config_dict, fig, exp_name, base_path):
    date = time.localtime()
    timestamp = time.strftime('%Y%m%d_%H%M%S', date)
    day_folder = time.strftime('%Y%m%d', date)
    
    data_path = os.path.join(base_path, 'data', day_folder)
    img_path = os.path.join(base_path, 'images', day_folder)
    os.makedirs(data_path, exist_ok=True)
    os.makedirs(img_path, exist_ok=True)
    
    filename_base = f"{timestamp}_{exp_name}"
    
    if fig is not None:
        fig_fn = os.path.join(img_path, filename_base + ".png")
        fig.savefig(fig_fn)

    h5_fn = os.path.join(data_path, filename_base + ".h5")
    with h5py.File(h5_fn, "w") as f:
        for key, value in data_dict.items():
            f.create_dataset(key, data=value)

    json_fn = os.path.join(data_path, filename_base + ".json")
    with open(json_fn, 'w') as f:
        json.dump(config_dict, f, cls=NumpyEncoder, indent=4)
    print(f"Saved: {filename_base}")

# ======================================================
# 1. EXPERIMENT SETUP
# ======================================================

# Define Experiment Config
expt_cfg = {
    "start": 0, 
    "step": 1,
    "phase_step": soccfg.deg2reg(8*360/100, gen_ch=config['qubit_ch']), 
    "expts": 100,
    "reps": 1, 
    "rounds": 1000
}

config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}
config['relax_delay'] = 1200

# --- NEW: Print Config & Time Estimate ---
print_config_structured(config)
estimate_time(config, soccfg)

# ======================================================
# 2. ACQUISITION
# ======================================================

print(f"Running T2 Ramsey... (Double Freq Fit: Enabled)")

t2p = T2Ramsey.RamseyProgram(soccfg, config)
x_pts, avgi, avgq = t2p.acquire(soc, load_pulses=True, progress=True)

# --- Data Processing ---
vproj = (e_average - g_average)/np.abs(e_average - g_average)
proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
proj = np.real(proj_v) * np.real(vproj) + np.imag(proj_v) * vproj.imag

# Recalculate time axis in microseconds
xs = np.array([soccfg.cycles2us(soccfg.us2cycles(expt_cfg["start"]) + ii*soccfg.us2cycles(expt_cfg["step"])) for ii in range(expt_cfg["expts"])])
ys = proj 

# ======================================================
# 3. FITTING LOGIC (ZZ DETECTION)
# ======================================================
def damped_sine(x, offset, amp, tau, freq, phi):
    return offset + amp * np.exp(-x/tau) * np.cos(2*np.pi*freq*x + phi)

def double_damped_sine(x, offset, tau, amp1, freq1, phi1, amp2, freq2, phi2):
    decay = np.exp(-x/tau)
    osc1 = amp1 * np.cos(2*np.pi*freq1*x + phi1)
    osc2 = amp2 * np.cos(2*np.pi*freq2*x + phi2)
    return offset + decay * (osc1 + osc2)

double_freq = True

# --- Step A: FFT for Frequency Guess ---
ys_centered = ys - np.mean(ys)
fft_ys = np.abs(np.fft.fft(ys_centered))
fft_fs = np.fft.fftfreq(len(ys), d=(xs[1]-xs[0]))
pos_mask = fft_fs > 0
f_guess_1 = fft_fs[pos_mask][np.argmax(fft_ys[pos_mask])]

# --- Step B: Single Frequency Fit ---
p0_single = [np.mean(ys), (np.max(ys)-np.min(ys))/2, xs[-1]/2, f_guess_1, 0]

try:
    popt1, _ = sciopt.curve_fit(damped_sine, xs, ys, p0=p0_single)
    fit_curve = damped_sine(xs, *popt1)
    residuals = ys - fit_curve
    
    config['fit_1_tau'] = popt1[2]
    config['fit_1_freq_MHz'] = popt1[3]
    config['fit_successful'] = True
    
except Exception as e:
    print(f"Single Fit Failed: {e}")
    popt1 = p0_single
    fit_curve = np.zeros_like(xs)
    residuals = ys
    config['fit_successful'] = False

# --- Step C: Double Frequency Fit ---
if double_freq and config['fit_successful']:
    # FFT on Residuals to find 2nd freq
    fft_res = np.abs(np.fft.fft(residuals))
    f_guess_2 = fft_fs[pos_mask][np.argmax(fft_res[pos_mask])]
    
    # [offset, tau, amp1, freq1, phi1, amp2, freq2, phi2]
    p0_double = [popt1[0], popt1[2], popt1[1]*0.7, popt1[3], popt1[4], 
                 popt1[1]*0.3, f_guess_2, 0]
    
    try:
        popt2, _ = sciopt.curve_fit(double_damped_sine, xs, ys, p0=p0_double)
        fit_curve = double_damped_sine(xs, *popt2)
        residuals = ys - fit_curve
        
        # --- EXTRACT FREQUENCIES ---
        f1_MHz = popt2[3]
        f2_MHz = popt2[6]
        
        # CALCULATION: We SUBTRACT to find the splitting (ZZ strength)
        ZZ_kHz = np.abs(f1_MHz - f2_MHz) * 1000
        
        config['fit_2_tau'] = popt2[1]
        config['fit_2_ZZ_kHz'] = ZZ_kHz
        config['fit_2_f1_MHz'] = f1_MHz
        config['fit_2_f2_MHz'] = f2_MHz
        config['fit_type'] = 'double'
        
        # --- CLEARER TITLE ---
        title_str = (f"T2 Ramsey | T2*={popt2[1]:.2f} $\mu$s\n"
                     f"Freq 1: {f1_MHz:.3f} MHz\n"
                     f"Freq 2: {f2_MHz:.3f} MHz\n"
                     f"ZZ (|f1-f2|): {ZZ_kHz:.1f} kHz")
        
        print(f"Double Fit Success! ZZ = {ZZ_kHz:.2f} kHz")
        
    except Exception as e:
        print(f"Double Fit Failed: {e}")
        config['fit_type'] = 'single'
        title_str = f"Fit Failed | Single T2*={popt1[2]:.2f} us"
else:
    title_str = f"Single Freq | T2*={popt1[2]:.2f} us | f={popt1[3]:.2f} MHz"
    config['fit_type'] = 'single'

# ======================================================
# 4. PLOTTING
# ======================================================
fig = plt.figure(figsize=(10, 8))
gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1])

# Panel 1: Data + Fit
ax0 = plt.subplot(gs[0])
# The title now contains the full breakdown
ax0.set_title(title_str, fontsize=11) 

ax0.plot(xs, ys, "ks", ms=4, label="Data")
ax0.plot(xs, fit_curve, 'r-', lw=2, label="Fit")

# Optional: Add legend showing populations if you want
# amp1 = popt2[2]
# amp2 = popt2[5]
# total_amp = amp1 + amp2
# ax0.text(0.05, 0.05, f"Pop1: {amp1/total_amp:.1%}, Pop2: {amp2/total_amp:.1%}", 
#          transform=ax0.transAxes, fontsize=10, bbox=dict(facecolor='white', alpha=0.5))

ax0.set_ylabel("Population (Proj)")
ax0.legend(loc='upper right')
ax0.grid(True, alpha=0.3)
plt.setp(ax0.get_xticklabels(), visible=False)

# Panel 2: Residuals
ax1 = plt.subplot(gs[1], sharex=ax0)
ax1.plot(xs, residuals, '.-', color='tab:grey', alpha=0.8)
ax1.axhline(0, color='k', linestyle='--', linewidth=1)
ax1.set_ylabel("Residues")
ax1.set_xlabel("Time ($\mu$s)")
ax1.grid(True, alpha=0.3)

plt.tight_layout()

data_arrays = {
    "Time": xs, "Proj": ys, "Fit_Curve": fit_curve, "Residuals": residuals,
    "I_raw": avgi[0][0], "Q_raw": avgq[0][0]
}
save_experiment_data(data_arrays, config, fig, "T2_Ramsey", r'C:\_Data')

plt.show()
plt.close(fig)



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


#%% T2 Echo (new code)

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import scipy.optimize as sciopt
import os
import time
import h5py
import json
from single_qubit import T2Echo

# ======================================================
# 0. HELPER FUNCTIONS (Printing & Saving)
# ======================================================

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32,
                              np.float64)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

def print_config_structured(cfg):
    groups = {
        "Experiment Sweep": ["start", "step", "expts", "reps", "rounds", "phase_step", "N_echo"],
        "Qubit Params": ["f_ge", "sigma", "pi_gain", "qubit_ch"],
        "Readout Params": ["f_res", "ro_gain", "ro_length", "relax_delay", "ro_ch"],
        "Hardware/System": ["soc", "dac", "adc"]
    }
    
    print("-" * 60)
    print(" CONFIGURATION SUMMARY")
    print("-" * 60)
    keys_to_print = list(cfg.keys())
    for group_name, keywords in groups.items():
        print(f"\n--- {group_name} ---")
        for key in list(keys_to_print):
            if any(k in key for k in keywords):
                val = cfg[key]
                if isinstance(val, float):
                    print(f"{key:<25}: {val:.6g}")
                else:
                    print(f"{key:<25}: {val}")
                keys_to_print.remove(key)
    print("-" * 60 + "\n")

def estimate_time(cfg, soccfg):
    if isinstance(cfg['ro_length'], list):
        ro_len_cycles = cfg['ro_length'][0]
    else:
        ro_len_cycles = cfg['ro_length']
    ro_len_us = soccfg.cycles2us(ro_len_cycles, gen_ch=0)
    relax_us = cfg['relax_delay']
    shot_period_us = ro_len_us + relax_us + 20 # 20us buffer
    total_shots = cfg['expts'] * cfg['reps'] * cfg['rounds']
    total_seconds = (shot_period_us * total_shots) * 1e-6
    mins = int(total_seconds // 60)
    secs = int(total_seconds % 60)
    print(f"ESTIMATED RUN TIME: {mins} min {secs} sec")
    print("-" * 60 + "\n")

def save_experiment_data(data_dict, config_dict, fig, exp_name, base_path):
    date = time.localtime()
    timestamp = time.strftime('%Y%m%d_%H%M%S', date)
    day_folder = time.strftime('%Y%m%d', date)
    
    data_path = os.path.join(base_path, 'datas', day_folder)
    img_path = os.path.join(base_path, 'images', day_folder)
    os.makedirs(data_path, exist_ok=True)
    os.makedirs(img_path, exist_ok=True)
    
    filename_base = f"{timestamp}_{exp_name}"
    
    if fig is not None:
        fig_fn = os.path.join(img_path, filename_base + ".png")
        fig.savefig(fig_fn)

    h5_fn = os.path.join(data_path, filename_base + ".h5")
    with h5py.File(h5_fn, "w") as f:
        for key, value in data_dict.items():
            f.create_dataset(key, data=value)

    json_fn = os.path.join(data_path, filename_base + ".json")
    with open(json_fn, 'w') as f:
        json.dump(config_dict, f, cls=NumpyEncoder, indent=4)
    print(f"Saved: {filename_base}")

# ======================================================
# 1. EXPERIMENT SETUP
# ======================================================

n_echo = 1 # 1 = Hahn Echo, >1 = CPMG

expt_cfg = {
    "start": 0, 
    "step": 1.0/n_echo, # Scaling step so total time logic matches
    "N_echo": n_echo,
    "phase_step": soccfg.deg2reg(6*360/100, gen_ch=config['qubit_ch']),
    "expts": 100,
    "reps": 1, 
    "rounds": 1000
}

config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}
config['relax_delay'] = 1200

# Print info
print_config_structured(config)
estimate_time(config, soccfg)

print(f"Running T2 Echo (N={n_echo})...")

# ======================================================
# 2. ACQUISITION
# ======================================================

t2p = T2Echo.RamseyProgramEcho(soccfg, config)
x_pts, avgi, avgq = t2p.acquire(soc, load_pulses=True, progress=True)

# Data Processing
vproj = (e_average - g_average)/np.abs(e_average - g_average)
proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
proj = np.real(proj_v) * np.real(vproj) + np.imag(proj_v) * vproj.imag

# Time Axis Calculation for Echo
# Note: x_pts from QICK usually returns the loop variable values (0, 1, 2...)
# We convert this to Total Time: T_total = 2 * N_echo * tau
expt_pts = [soccfg.us2cycles(expt_cfg["start"]) + ii*soccfg.us2cycles(expt_cfg["step"]) for ii in range(expt_cfg["expts"])]
xs_cycle = [soccfg.cycles2us(ii) for ii in expt_pts]
xs = np.array(xs_cycle) * (2 * config['N_echo'])

ys = proj

# ======================================================
# 3. FITTING LOGIC
# ======================================================

def echo_fit_func(x, offset, amp, tau, freq, phi):
    """ Damped Sine Fit """
    return offset + amp * np.exp(-x/tau) * np.cos(2*np.pi*freq*x + phi)

# Step A: FFT for Frequency Guess
ys_centered = ys - np.mean(ys)
fft_ys = np.abs(np.fft.fft(ys_centered))
fft_fs = np.fft.fftfreq(len(ys), d=(xs[1]-xs[0]))
pos_mask = fft_fs > 0
f_guess = fft_fs[pos_mask][np.argmax(fft_ys[pos_mask])]

# Step B: Fit
# [offset, amp, tau, freq, phi]
p0 = [np.mean(ys), (np.max(ys)-np.min(ys))/2, xs[-1]/2, f_guess, 0]

try:
    popt, pcov = sciopt.curve_fit(echo_fit_func, xs, ys, p0=p0)
    
    fit_curve = echo_fit_func(xs, *popt)
    residuals = ys - fit_curve
    
    config['fit_tau'] = popt[2]
    config['fit_freq_MHz'] = popt[3]
    config['fit_successful'] = True
    
    title_str = f"T2 Echo (N={n_echo}) | T2E={popt[2]:.2f} $\mu$s | f={popt[3]:.3f} MHz"
    print(f"Fit Success: T2E = {popt[2]:.2f} us")
    
except Exception as e:
    print(f"Fit Failed: {e}")
    popt = p0
    fit_curve = np.zeros_like(xs)
    residuals = ys
    config['fit_successful'] = False
    title_str = f"T2 Echo | Fit Failed"

# ======================================================
# 4. PLOTTING
# ======================================================


fig = plt.figure(figsize=(10, 8))
gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1])

# Panel 1: Data + Fit
ax0 = plt.subplot(gs[0])
ax0.set_title(title_str)
ax0.plot(xs, ys, "ks", ms=4, label="Data")
ax0.plot(xs, fit_curve, 'r-', lw=3, label="Fit")

ax0.set_ylabel("Population (Proj)")
ax0.legend()
ax0.grid(True, alpha=0.3)
plt.setp(ax0.get_xticklabels(), visible=False)

# Panel 2: Residuals
ax1 = plt.subplot(gs[1], sharex=ax0)
ax1.plot(xs, residuals, '.-', color='tab:grey', alpha=0.8)
ax1.axhline(0, color='k', linestyle='--', linewidth=1)
ax1.set_ylabel("Residues")
ax1.set_xlabel("Total Time ($\mu$s)")
ax1.grid(True, alpha=0.3)

plt.tight_layout()

# ======================================================
# 5. SAVING
# ======================================================
data_arrays = {
    "Total_Time": xs,
    "Proj": ys,
    "Fit_Curve": fit_curve,
    "Residuals": residuals,
    "I_raw": avgi[0][0],
    "Q_raw": avgq[0][0]
}

save_experiment_data(data_arrays, config, fig, "T2_Echo", r'C:\_Data')

plt.show()
plt.close(fig)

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
        "relax_delay":200,"rounds": 5000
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