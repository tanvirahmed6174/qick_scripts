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
        "qubit_ch": [6,4], #3 is for stark shift tone, 1-4GHz, charge line is 1, 0-1GHz # was[6,3] for testing oscilloscope; [6,4 for experiment]
        "qubit_ch_nqz": [1,2], #was [1,1] for testing oscilloscope, [1,2] for experiment
        "output_ch":[0,1],
        'qubit2_ch' : 2,
        'qubit2_ch_nqz' : 1,
        # "FWM_ch":6,
        # "FWM_nqz":1,
        'trans_stark_ch': 2, # 6 for drive line
        'trans_stark_ch_nqz' : 2,
        'fluxonium_stark_ch': 3, # 6 for drive line
        'fluxonium_stark_ch_nqz' : 2,
        'CR_drive_ch' : 1,
        'CR_drive_nqz':2
        
         # 'DC_ch': 6,
       }

# hw_cfg={"ro_ch":4,  
#         "ro_ch_nqz":1,
#         "qubit_ch": 0, # Drive line is 0
#         "qubit_ch_nqz": 1,
#         "output_ch":[0],
#         # 'qubit2_ch' : 2, # 6 for drive line
#         # 'qubit2_ch_nqz' : 2,
#         'trans_stark_ch': 2, # 6 for drive line
#         'trans_stark_ch_nqz' : 2,
#         'fluxonium_stark_ch': 3, # 6 for drive line
#         'fluxonium_stark_ch_nqz' : 2,
#          # 'DC_ch': 6,
#          "qubit_ch_CR": 1,
#          "qubit_ch_CR_nqz": 1
#        }

readout_cfg={
    # "ro_length":soccfg.us2cycles(4,gen_ch=0), # [Clock ticks]
    "ro_length":[2000,2000], # [Clock ticks]
    'ro_adc_length':soccfg.us2cycles(4,ro_ch=0),
    # "f_res": 49.9, # [MHz]
    "f_res": [-166.4,310.1], # [MHz]
    # "f_res2": 330.5,
    "ro_phase": [4164084323,10000],
    # "adc_trig_offset": 175, # [Clock ticks]
    "adc_trig_offset": 260, # [Clock ticks]

    "ro_gain":[6000,5000], # 1 - 32000
    # "cavity_length": soccfg.us2cycles(0, gen_ch=hw_cfg["ro_ch"])
    "pump_length":15000, #[Clock ticks]
    "pump_gain": 21000,
    "threshold":36.96849035403345,
    "ar_delay":3,
    "threshold_trans":1
    }

# pi_gain=24015#integer
# pi_gain= int(20958)#integer, fluxonium
# pi_gain= int(22927)#integer, fluxonium, half-flux, flux line
pi_gain= int(11984)#integer, fluxonium, half-flux, charge line
# pi_gain= int(6971)#integer, fluxonium, half-flux, charge line, 3dB atten


# pi_gain2 = int(23736) # transmon
# pi_gain2= 22357#integer
# pi_gain2= 20192 # with stark shift
pi_gain2= 22472 # without stark shift

qubit_cfg={
    'pulse_type':'drag', #gaussian or square
    # "sigma":soccfg.us2cycles(0.02, gen_ch=hw_cfg['qubit_ch']), #For previous config
    # "sigma":[soccfg.us2cycles(0.02, gen_ch=hw_cfg['qubit_ch'][0]),4], #For ge drive
    # "sigma":[soccfg.us2cycles(0.02, gen_ch=hw_cfg['qubit_ch'][0]),soccfg.us2cycles(0.15, gen_ch=hw_cfg['qubit_ch'][0])], #For ge drive
    # "sigma":[30,4], #For ge drive, flux line
    "sigma":[3,4], #For ge drive, charge line


    # "sigma2":4, #For ge drive
    # "sigma":1024, #For ge drive
    "sigma_selective": soccfg.us2cycles(0.200, gen_ch=hw_cfg['qubit_ch'][0]),
    "pi_gain":[pi_gain,pi_gain2],
    # "pi_gain2":pi_gain2,
    "pi2_gain":[pi_gain//2,pi_gain2//2],
    # "pi2_gain2":pi_gain2//2,
    # "pi2_gain":9800, 
    # "f_ge": 3506,
    # "f_ge" :165.36,
    # "f_ge" : [526.04,5240.82],
    # "f_ge" : [526.04,5239.65], # Stark shift, half-flux
    # "f_ge" : [165.4,3894.46], # Stark shift, half-flux

    "f_ge" : [170.56,3802.17], # Without Stark shift
    # "CR_freq" : 3802.67,
    "CR_freq" : 3802.67,
    # "CR_freq" : 3802.1,




    # "f_ge" : [168.67,3842.4],

    # "f_ge2" : 3938.38,
    # "sigma_ef":soccfg.us2cycles(0.02, gen_ch=hw_cfg['qubit2_ch']),
    "sigma_ef":[3,10],

    "f_ef":[3628.5,5037.6],
    # "f_ef":3711.9,

    "relax_delay": 1000,
    "pi_ef":[7500,15000],   #int
    "reset_threshold":int(readout_cfg["threshold"]*readout_cfg["ro_length"][0]),
    "FWM_freq":3039.5,
    # "FWM_sigma":soccfg.us2cycles(0.8, gen_ch=hw_cfg['FWM_ch']),
    "FWM_gain":15000,
    "delta":[3350,202],
    # "alpha":[-24,1.23],
    # "alpha":[21,0.56], #flux line
    "alpha":[-4.3,0.4], #charge line
    # "alpha":[4.25,0.56], #charge line, 3dB

    "pump_gain":26500,
    "f_pump":-164.8,
    "pump_length":4000,
    "idle_time":4, #us
    # "CR_power":32000,
    # "SD_power":8200,
    # "SD_phase":186,
    # "CR_pulse_length":soccfg.us2cycles(0.131)
    "CR_power":16000,
    # "SD_power":4950,
    "SD_power":4600,

    # "SD_phase":12,
    "SD_phase":228,

    "CR_pulse_length":soccfg.us2cycles(0.264)
    # "CR_pulse_length":soccfg.us2cycles(0.137)
    # "CR_pulse_length":soccfg.us2cycles(0.254)


}

stark_cfg={
    'drive_amp_trans':int(2600),#8000,
    'drive_amp_fluxonium':2600,#16000,
    'drive_freq':3850, #3700,
    'drive_phase_trans':0,
    'drive_phase_fluxonium':261,#330
    }

# stark_cfg={
#     'drive_amp_trans':32000,#8000,
#     'drive_amp_fluxonium':18000,#16000,
#     'drive_freq':3775, #3700,
#     'drive_phase_trans':0,
#     'drive_phase_fluxonium':30,#330
#     }

g_average = (35.38358927499999+0.898579825j)
e_average = (44.13851295-2.54615495j)
def Gaussfit(params, x, y):
    est = params['Amp'] * np.exp(-(x-params['freq'])**2/(2 * params['kappa']**2)) + params['off']
    
    return y - est

def gaussian_sum(params, x, data):
    g1 = params['amp1'] * np.exp(-.5 * ((x - params['mean1']) / params['std1']) ** 2)
    g2 = params['amp2'] * np.exp(-.5 * ((x - params['mean2']) / params['std2']) ** 2)
    return data - (g1 + g2)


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
    
    if set_thres is False:
        theta = 0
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
            theta = - theta

        

    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_hist.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)


    # return threshold, theta, xg + 1j * yg, result.params['mean1'].value, result.params['mean2'].value
    if result.params['amp1'].value > result.params['amp2'].value:
        return threshold, theta, xg + 1j * yg, result.params['mean1'].value, result.params['mean2'].value
    else:
        return threshold, theta, xg + 1j * yg, result.params['mean2'].value, result.params['mean1'].value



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


#%% cavity Spectroscopy 
if 1: # cavity Spec.                 
    from single_qubit import cavity_spec_two_qubits
    expt_cfg={"reps":3000,
              "center":-75.02, # Mhz 
              "span":10, #Mhz
            #   "center":5000, "span":10000
              "expts":100,
              "readout_qubit":0 #Fluxonium 0, transmon 1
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
    for ro_gain in [4000,8000,10000,15000]:#,31000]:#,20000,30000]:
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
            
                rspec=cavity_spec_two_qubits.SingleToneSpectroscopyProgram(soccfg, config,prePulse_ge=qubit_pulse)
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
        
        
        
        
save_parameters(config, "_Cavity_Spectroscopy")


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


#%% SSR set threshold and rotating angle automatically for fluxonium

# for high thermal population, try to set threshold automatically with out finding qubit yet
if 1: #single_shot_read
    from single_qubit import SSR_two_qubits
    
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
            "reps":30000, "expts":1, "start": 0, "step": qubit_cfg["pi_gain"][0],
            "readout_qubit":0
            
                   }
            
            readout_cfg['ro_gain'][0] = 6000
            # readout_cfg['ro_gain'] = int(sweep_item)
            readout_cfg['ro_length'][0] = 2000
            # readout_cfg['ro_adc_length'] = readout_cfg['ro_length']*(20/30)
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = sweep_item2
            readout_cfg['f_res'][0] = -166.4
        
            
            # config['pi_gain'] =0
            config={**hw_cfg,**readout_cfg,**qubit_cfg, **expt_cfg} #combine configs
            # config['f_ge'] = config['f_ef']
            config['relax_delay'] = 500
            # config['sigma_cav'] = 300
            # config['pi_gain_cav'] = 30000
            # config['f_01'] = 3036.72
            # config["ro_phase"] = soccfg.deg2reg(-45*180/np.pi, gen_ch=0)
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR_two_qubits.SingleShotProgram(soccfg, config,prePulse_ge=True)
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
                readout_cfg["ro_phase"][0]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
                readout_cfg["threshold"]=threshold
                qubit_cfg["reset_threshold"]=int(readout_cfg["threshold"]*readout_cfg["ro_length"][0])

                # config["threshold"]=threshold
            # if len(sweep_list) * len(sweep_list2) > 2:
            #     plt.close()



        
#%% SSR for transmon with/w.o. Stark shift tone
if 1: #single_shot_read
    from single_qubit import SSR_with_stark_shift
    
    # sweep_list2 = np.linspace(6.85e9, 6.87e9,1)   
    sweep_list = np.linspace(100, 2000, 1) #adc_offset
    sweep_list2 = np.linspace(1000,20000,1)   #ro_length

    SNR_list = []    
    Signal_list = []
    Noise_list = []
    F_list = []
    
    gamp_list = []
    p_gg_list = []
    p_ee_list = []
    
    # set_thres = False
    set_thres = True
    stark_shift_tone = False
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # twpa_pump = instruments['twpa_pump']
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            # time.sleep(3)
            expt_cfg={
            "reps":20000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"][1],
            "readout_qubit":1, 'drive_length':qubit_cfg['sigma'][1]*4+soccfg.us2cycles(0.4)
                   }
            
            
            readout_cfg['ro_gain'][1] = 4500#int(sweep_item2)
            # readout_cfg['ro_gain'] = int(sweep_item2)

            readout_cfg['ro_length'][1] = 2000#int(sweep_item2)
            # readout_cfg['ro_length'] =int(sweep_item)
            # readout_cfg['adc_trig_offset'] = int(sweep_item)
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = 48.5#sweep_item
            readout_cfg['f_res'][1] = 310.1#sweep_item

            # readout_cfg['f_res'] = sweep_item
            
            # config['ro_gain'] = int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
            config['relax_delay'] = 400
            if set_thres:
                config["ro_phase"][1] = 0
            print(config)
            ssp=SSR_with_stark_shift.SingleShotProgram(soccfg, config,prePulse_ge=False,stark_shift=stark_shift_tone)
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
                readout_cfg["ro_phase"][1]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
                readout_cfg["threshold_trans"]=threshold
            if len(sweep_list) * len(sweep_list2) > 2:
                plt.close()
            print('P(g|g) :', P_gg)
            print('P(e|e) :', P_ee)
            p_gg_list.append(P_gg)
            p_ee_list.append(P_ee)

    F_list = np.asarray(F_list)
    gamp_list = np.asarray(gamp_list)
    p_gg_list = np.asarray(p_gg_list)
    p_ee_list = np.asarray(p_ee_list)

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
        # X,Y = np.meshgrid(sweep_list,sweep_list2)

        # plt.title('SNR')
        # plt.pcolormesh(X,Y,SNR_list.reshape(len(sweep_list),len(sweep_list2)))
        # plt.colorbar()
        # plt.subplot(212)
        plt.title('fidelity')
        plt.pcolormesh(X,Y*2.3,F_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('ro_length (ns)')
        plt.xlabel('ro_power')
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

        plt.title('p_gg')
        plt.pcolormesh(X,Y*2.3,p_gg_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('ro_length (ns)')
        plt.xlabel('ro_power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_p_gg.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.figure()
        X,Y = np.meshgrid(sweep_list2,sweep_list)

        plt.title('p_ee')
        plt.pcolormesh(X,Y*2.3,p_ee_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('ro_length (ns)')
        plt.xlabel('ro_power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_p_ee.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        # plt.figure()

        # X,Y = np.meshgrid(sweep_list2,sweep_list)

        # plt.title('g amp')
        # plt.pcolormesh(X,Y,gamp_list.reshape(len(sweep_list),len(sweep_list2)))
        # plt.colorbar()
        # # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        # plt.legend()
        
        # date = time.localtime()
        # fn = os.path.join(r'C:\_Data', 'images/%s_sweep_g_amp.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        # fdir = os.path.split(fn)[0]
        # if not os.path.isdir(fdir):
        #     os.makedirs(fdir)
        # kwargs = dict()
        # plt.savefig(fn, **kwargs)


#%% SSR for transmon via CR pulse to prepare e
if 1: #single_shot_read
    from single_qubit import SSR_with_stark_shift_via_CR
    
    # sweep_list2 = np.linspace(6.85e9, 6.87e9,1)   
    sweep_list = np.linspace(1, 15, 8) #adc_offset
    sweep_list2 = np.linspace(1000,20000,1)   #ro_length

    SNR_list = []    
    Signal_list = []
    Noise_list = []
    F_list = []
    
    gamp_list = []
    p_gg_list = []
    p_ee_list = []
    
    avgi_list = []
    avgq_list = []
    
    # set_thres = False
    set_thres = True
    stark_shift_tone = False
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # twpa_pump = instruments['twpa_pump']
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            # time.sleep(3)
            expt_cfg={
            "reps":20000, "expts":1, "start": 0, "step": 0, #"step":qubit_cfg["CR_power"], "step1": qubit_cfg["CR_power"],
            #"step2": qubit_cfg["SD_power"],
            'drive_length':qubit_cfg['sigma'][1]*4+soccfg.us2cycles(0.4),
            "DRAG_ramp":True,
            "reset_d":'e',
            'left_e': False,
            "N": sweep_item
            
                   }
            
            
            readout_cfg['ro_gain'][1] = 4500#int(sweep_item2)
            # readout_cfg['ro_gain'] = int(sweep_item2)

            readout_cfg['ro_length'][1] = 2000#int(sweep_item2)
            # readout_cfg['ro_length'] =int(sweep_item)
            # readout_cfg['adc_trig_offset'] = int(sweep_item)
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = 48.5#sweep_item
            readout_cfg['f_res'][1] = 310.1#sweep_item

            # readout_cfg['f_res'] = sweep_item
            
            # config['ro_gain'] = int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
            config['relax_delay'] = 400
            if set_thres:
                config["ro_phase"][1] = 0
            print(config)
            ssp=SSR_with_stark_shift_via_CR.SingleShotProgram(soccfg, config,prePulse_ge=False,stark_shift=stark_shift_tone)
            di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)
            
            fid, threshold, angle, g_rotate, e_rotate, P_gg, P_ee = hist(data=[di0[:,0], dq0[:,0], di0[:,1], dq0[:,1]],  plot=True, ran=np.max(abs(di0)),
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
                readout_cfg["ro_phase"][1]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
                readout_cfg["threshold_trans"]=threshold
            if len(sweep_list) * len(sweep_list2) > 2:
                plt.close()
            print('P(g|g) :', P_gg)
            print('P(e|e) :', P_ee)
            p_gg_list.append(P_gg)
            p_ee_list.append(P_ee)
            
            
            print()
            print('N = ', config['N'])
            print('E state I average:', np.average(di0[:,1]))
            print('E state Q average:', np.average(dq0[:,1]))
            avgi_list.append(np.average(di0[:,1]))
            avgq_list.append(np.average(dq0[:,1]))

    plt.figure()
    plt.plot(sweep_list, avgi_list, label='E state I value')
    plt.legend()
    plt.show()

#%% two qubit confusion matrix
if 1: #single_shot_read
    from single_qubit import two_qubit_confusion_matrix

    expt_cfg={
    "reps":20000, "rounds":1, "relax_delay": 600,
    'drive_length':max(qubit_cfg['sigma'][0],qubit_cfg['sigma'][1])*4+soccfg.us2cycles(0.4),
    'left_e':False,
    "stark_shift_tone":False,
    "active_reset":True,
    "pump_d":'g',
    "pumping":False
    
           }

    # readout_cfg['f_res'] = sweep_item
    
    # config['ro_gain'] = int(sweep_item2)
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs

    print(config)
    ssp=two_qubit_confusion_matrix.SSRProgram(soccfg, config)
    i_f, q_f, i_t, q_t = ssp.acquire(soc, load_pulses=True,progress=True)
    
    M1_f = i_f[:,0]
    M2_f = i_f[:,1]
    M3_f = i_f[:,2]
    M4_f = i_f[:,3]
    M1_t = i_t[:,0]
    M2_t = i_t[:,1]
    M3_t = i_t[:,2]
    M4_t = i_t[:,3]
    
    # confusion_matrix = []
    component1 = (np.sum((M1_f<config['threshold'])&(M1_t<config['threshold_trans']))/config['reps'])
    component2 = (np.sum((M2_f<config['threshold'])&(M2_t<config['threshold_trans']))/config['reps'])
    component3 = (np.sum((M3_f<config['threshold'])&(M3_t<config['threshold_trans']))/config['reps'])
    component4 = (np.sum((M4_f<config['threshold'])&(M4_t<config['threshold_trans']))/config['reps'])
    
    component5 = (np.sum((M1_f<config['threshold'])&(M1_t>config['threshold_trans']))/config['reps'])
    component6 = (np.sum((M2_f<config['threshold'])&(M2_t>config['threshold_trans']))/config['reps'])
    component7 = (np.sum((M3_f<config['threshold'])&(M3_t>config['threshold_trans']))/config['reps'])
    component8 = (np.sum((M4_f<config['threshold'])&(M4_t>config['threshold_trans']))/config['reps'])

    component9 = (np.sum((M1_f>config['threshold'])&(M1_t<config['threshold_trans']))/config['reps'])
    component10 = (np.sum((M2_f>config['threshold'])&(M2_t<config['threshold_trans']))/config['reps'])
    component11 = (np.sum((M3_f>config['threshold'])&(M3_t<config['threshold_trans']))/config['reps'])
    component12 = (np.sum((M4_f>config['threshold'])&(M4_t<config['threshold_trans']))/config['reps'])
    
    component13 = (np.sum((M1_f>config['threshold'])&(M1_t>config['threshold_trans']))/config['reps'])
    component14 = (np.sum((M2_f>config['threshold'])&(M2_t>config['threshold_trans']))/config['reps'])
    component15 = (np.sum((M3_f>config['threshold'])&(M3_t>config['threshold_trans']))/config['reps'])
    component16 = (np.sum((M4_f>config['threshold'])&(M4_t>config['threshold_trans']))/config['reps'])

    confusion_matrix = np.array([[component1,component2,component3,component4],
                                [component5,component6,component7,component8],
                                [component9,component10,component11,component12],
                                [component13,component14,component15,component16]])


#%% Qubit spectro
if 1: #Qubit spectro
    from single_qubit import Qubit_spec_two_qubits
    
    span = 40
    center= 3842
    # center = 160
    npts = 200
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps":2000,"rounds":3,
              "readout_qubit":1 #0 fluxonium, 1 transmon
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//50)
    cfg['qubit_gain'] = int(qubit_cfg['pi_gain'][cfg["readout_qubit"]])
    # cfg['qubit_gain'] = 9000
    # cfg['sigma_selective'] = cfg['sigma']*5
    cfg['sigma_selective'] = cfg['sigma'][cfg["readout_qubit"]]
    cfg['relax_delay'] = 3 #us
    # cfg['ro_gain'] = 2000
    print(cfg)
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),

    qspec_ge=Qubit_spec_two_qubits.PulseProbeSpectroscopyProgram(soccfg, cfg)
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


#%% Time Rabi for CR effect with selective darkening for testing oscilloscope
if 1: #time rabi
    class LengthRabiProgram(qk.AveragerProgram):
         def initialize(self):
             cfg=self.cfg
             self.r_thresh = 6
            
             self.regwi(0,self.r_thresh,cfg["reset_threshold"])
             
             self.qf_rp=self.ch_page(self.cfg["qubit_ch"][0])     # get register page for qubit_ch  
             # self.qt_rp=self.ch_page(self.cfg["qubit_ch"][1])     # get register page for qubit_ch  

             # self.rt_length=self.sreg(cfg["qubit_ch"][0], "length")   # get gain register for qubit_ch    
             # self.rt_length2 = 4   
             # self.safe_regwi(self.qf_rp, self.rt_length2, cfg['start']) 
             
             self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
             # self.declare_gen(ch=cfg["ro_ch"][1], nqz=cfg['ro_ch_nqz'][1]) #Readout
             # self.declare_gen(ch=cfg["qubit_ch"][0], nqz=cfg['qubit_ch_nqz'][0])
             self.declare_gen(ch=4, nqz=2)
             self.declare_gen(ch=cfg["CR_drive_ch"], nqz=cfg["CR_drive_nqz"]) #Qubit

             
             
             for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
                 self.declare_readout(ch=ch, length=cfg["ro_length"][ch],
                                      freq=cfg["f_res"][ch], gen_ch=cfg["ro_ch"])
             
             f_res_f=self.freq2reg(cfg["f_res"][0], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
             f_res_t=self.freq2reg(cfg["f_res"][1], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
    
             f_ge_f=self.freq2reg(cfg["f_ge"][0], gen_ch=cfg["qubit_ch"][0])
             f_ge_t=self.freq2reg(cfg["f_ge"][1], gen_ch=cfg["qubit_ch"][1])
             # f_ge_t=self.freq2reg(170, gen_ch=cfg["qubit_ch"][1])

             sele_phase = self.deg2reg(cfg['sele_phase'],gen_ch=cfg['qubit_ch'][1])
             # print(f_ge_t)
    
             self.reset_d = cfg['reset_d']
    
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.pi2_pulse = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
            #                          waveform="qubit")
            # self.set_pulse_registers(**self.pi2_pulse)
             # add qubit and readout pulses to respective channels
             if cfg['pulse_type'] == 'gaussian':
                  # self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit1", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4)
                  # self.trans_probe = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_t, phase=0, gain=cfg["power"], 
                  #                          waveform="qubit1")
                  # self.set_pulse_registers(**self.trans_probe)
                  
                  self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4)
                  self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                           waveform="qubit2")
                  self.set_pulse_registers(**self.flux_pi)
                  
                  # self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4)
                  # self.selective_d = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                  #                          waveform="qubit3")
                  # self.set_pulse_registers(**self.selective_d)
             # elif cfg['pulse_type'] == 'square':
             #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
             #                          length=cfg['sigma']*4)
                
             #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
             #                          length=cfg['sigma']*4)
             elif cfg['pulse_type'] == 'drag':
                  # self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit1", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4,
                  #               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                  # self.trans_probe = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_t, phase=0, gain=cfg["power"], 
                  #                          waveform="qubit1")
                  # self.set_pulse_registers(**self.trans_probe)
                  
                  self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4,
                                delta=cfg['delta'][0],alpha=cfg['alpha'][0])
                  self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                           waveform="qubit2")
                  self.set_pulse_registers(**self.flux_pi)
                  
                  # self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit3", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4,
                  #               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                  # self.selective_d = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                  #                          waveform="qubit3")
                  # self.set_pulse_registers(**self.selective_d)
                  # print(self.selective_d)
                  
             # self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit", sigma=4, length=4*4)
             # self.trans_probe = dict(ch=cfg["qubit_ch"][0], freq=f_ge_t, style='flat_top', 
             #                          phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]),
             #                          gain=cfg["power"], 
             #                          length=cfg['pulse_length'],
             #                          waveform='qubit')
             # self.set_pulse_registers(**self.trans_probe) 
             
             self.add_gauss(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4)
             self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='flat_top', 
                                     phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
                                     gain=cfg["power"], 
                                     length=cfg['pulse_length'],
                                     waveform='qubit')
             self.set_pulse_registers(**self.trans_probe)  
             
             # self.add_gauss(ch=6, name="qubit3", sigma=4, length=4*4)
             # self.selective_d = dict(ch=6, style="arb", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
             #                         # length=cfg['pulse_length'],
             #                         waveform="qubit3")
             # self.set_pulse_registers(**self.selective_d)
             
             # self.add_gauss_flat(ch=6, name="qubit3", sigma=4, length=4*4, t_flat=100,even_length=True)
             # self.selective_d = dict(ch=6, style="arb", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
             #                         # length=cfg['pulse_length'],
             #                         waveform="qubit3")
             # self.set_pulse_registers(**self.selective_d)
             
             self.add_DRAG(ch=4, name="qubit3", sigma=4, length=4*4,even_length=True,
                           delta=cfg['delta'][1],alpha=cfg['alpha'][1])#, maxv=cfg["power_t"])
             self.selective_d = dict(ch=4, style="flat_top", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                                     length=cfg['pulse_length'],
                                     waveform="qubit3")
             self.set_pulse_registers(**self.selective_d)
                
             self.flux_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_f, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
                                      length=cfg["ro_length"][0])
             self.set_pulse_registers(**self.flux_readout)
             
             self.trans_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_t, phase=cfg["ro_phase"][1], gain=cfg["ro_gain"][1], 
                                      length=cfg["ro_length"][1])
             self.set_pulse_registers(**self.trans_readout)
         
         #         self.set_pulse_registers(ch=cfg["cool_ch"], style="const", freq=0, phase=0, gain=cfg["cool_gain"], 
         #                                  length=cfg["cool_length"])
             
             self.sync_all(self.us2cycles(500))
             
             # print('yes')

            
         def body(self):
            self.sync_all() # align channels and wait 50ns
            # self.set_pulse_registers(**self.flux_readout)
            # self.measure(pulse_ch=self.cfg["ro_ch"], 
            #       adcs=[0],
            #       wait = True,
            #       adc_trig_offset=self.cfg["adc_trig_offset"])
            
            # self.wait_all(200) # pause until 200 clocks past the end of the readout window
            # self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            
            # self.read(0,0,"lower",2)
            # self.read(0,0,"upper",3)
            # if self.reset_d == 'e':
            #     self.condj(0,2,'<',self.r_thresh,'after_reset')
            # elif self.reset_d == 'g':
            #     self.condj(0,2,'>',self.r_thresh,'after_reset')
            # self.set_pulse_registers(**self.flux_pi)
            # self.pulse(ch=self.cfg["qubit_ch"][0])
            # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            # self.label('after_reset')
            # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            for _ in range(1):
                self.set_pulse_registers(**self.trans_probe)
                # self.set_pulse_registers(**self.selective_d)
                # self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', 0)
                # self.pulse(ch=self.cfg["qubit_ch"][0])  #play probe pulse
                self.pulse(ch=self.cfg["CR_drive_ch"])  #play probe pulse
                self.set_pulse_registers(**self.selective_d)
                self.pulse(ch=4)  #play probe pulse
                # self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
         
             #trigger measurement, play measurement pulse, wait for qubit to relax
            self.set_pulse_registers(**self.trans_readout)
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[1],
                 #  pins = [0,1,2,3],
                  adc_trig_offset=self.cfg["adc_trig_offset"],
                  wait=True,
                  syncdelay=self.us2cycles(self.cfg["relax_delay"]))
         
         # def update(self):
         #     self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', self.cfg["step"]) # update gain of the Gaussian pi pulse

    
    start = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch'][0])
    # end = soccfg.us2cycles(0.3, gen_ch=hw_cfg['qubit_ch'][0])
    end = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch'][0])

    ntps = 129
    # ntps = 43

    state = ['g','e']
    # state = ['g']
    
    freq_range = 0
    freq_pts = 1
    phase_range = 180
    phase_pts = 37
    
    single_shot_readout = False
    
    # qubit_cfg['f_ge'][1] = 5240.82
    
    frequency_list = np.linspace(qubit_cfg['CR_freq']-freq_range,qubit_cfg['CR_freq']+freq_range,freq_pts)
    # phase_list = np.linspace(-phase_range,phase_range,phase_pts)
    phase_list = np.linspace(0,360,1)

    # power_list = np.linspace(19608,30000,1)
    power_list = np.linspace(12000,30000,1)

    # amps = []
    # phases = []
    # for i in range(2):
    if not single_shot_readout:

        for p in range(len(frequency_list)):
            for e in range(len(power_list)):
                # QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                # QE=np.zeros(ntps)
                for i in range(2):
                    QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                    QE=np.zeros(ntps)
    
                    for w in range(len(phase_list)):
    
                        expt_cfg={
                               "power":32000,
                                "start":start, "step":max([1,(end-start)//ntps]),
                                "expts":ntps, "reps": 50000, "rounds":1,
                                "reset_d":state[i],
                               }
                        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
                        expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
                    
                        # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
                        # config['qubit_gain'] = config['pi_gain']
                        
                        config['relax_delay'] = 5
                        config['CR_freq'] = float(frequency_list[p])
                        config['sele_phase'] = phase_list[w]
                        config['power_t'] = int(power_list[e])
                        # config['qubit_ch'][1] = 2
                        
                        # config['f_ge'] =4510
                        print(config)
                        
                            
                        results_amp=[]
                        results_angle=[]
                        results_avgi = []
                        for length in tqdm(expt_pts):
                            config["pulse_length"]=length
                        
                            rabi=LengthRabiProgram(soccfg, config)
                            avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
                            angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                            amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
                        
                            results_amp.append(amp)
                            results_avgi.append(avgi[1][0])
                            if angle<-100:
                                results_angle.append(angle+360)
                            else:
                                results_angle.append(angle)


#%% Time Rabi for CR effect without active reset
if 1: #time rabi
    class LengthRabiProgram(qk.AveragerProgram):
         def initialize(self):
             cfg=self.cfg
             self.r_thresh = 6
            
             self.regwi(0,self.r_thresh,cfg["reset_threshold"])
             
             self.qf_rp=self.ch_page(self.cfg["qubit_ch"][0])     # get register page for qubit_ch  
             # self.rt_length=self.sreg(cfg["qubit_ch"][0], "length")   # get gain register for qubit_ch    
             # self.rt_length2 = 4   
             # self.safe_regwi(self.qf_rp, self.rt_length2, cfg['start']) 
             
             self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
             # self.declare_gen(ch=cfg["ro_ch"][1], nqz=cfg['ro_ch_nqz'][1]) #Readout
             self.declare_gen(ch=cfg["qubit_ch"][0], nqz=cfg['qubit_ch_nqz'][0])
             self.declare_gen(ch=cfg["qubit_ch"][1], nqz=cfg['qubit_ch_nqz'][1])
             self.declare_gen(ch=cfg["CR_drive_ch"], nqz=cfg["CR_drive_nqz"]) #Qubit

             
             for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
                 self.declare_readout(ch=ch, length=cfg["ro_length"][ch],
                                      freq=cfg["f_res"][ch], gen_ch=cfg["ro_ch"])
             
             f_res_f=self.freq2reg(cfg["f_res"][0], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
             f_res_t=self.freq2reg(cfg["f_res"][1], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
    
             f_ge_f=self.freq2reg(cfg["f_ge"][0], gen_ch=cfg["qubit_ch"][0])
             # f_ge_t=self.freq2reg(cfg["f_ge"][1], gen_ch=cfg["qubit_ch"][1])
             f_ge_t=self.freq2reg(cfg["CR_freq"], gen_ch=cfg["qubit_ch"][1])

    
             self.reset_d = cfg['reset_d']
    
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.pi2_pulse = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
            #                          waveform="qubit")
            # self.set_pulse_registers(**self.pi2_pulse)
             # add qubit and readout pulses to respective channels
             if cfg['pulse_type'] == 'gaussian':
                  # self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit1", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4)
                  # self.trans_probe = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_t, phase=0, gain=cfg["power"], 
                  #                          waveform="qubit1")
                  # self.set_pulse_registers(**self.trans_probe)
                  
                  self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4)
                  self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                           waveform="qubit2")
                  self.set_pulse_registers(**self.flux_pi)
             # elif cfg['pulse_type'] == 'square':
             #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
             #                          length=cfg['sigma']*4)
                
             #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
             #                          length=cfg['sigma']*4)
             elif cfg['pulse_type'] == 'drag':
                  # self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit1", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4,
                  #               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                  # self.trans_probe = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_t, phase=0, gain=cfg["power"], 
                  #                          waveform="qubit1") #temp
                  # self.set_pulse_registers(**self.trans_probe)
                  
                  self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4,
                                delta=cfg['delta'][0],alpha=cfg['alpha'][0])
                  self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                           waveform="qubit2")
                  self.set_pulse_registers(**self.flux_pi)
                  
             # self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit", sigma=4, length=4*4)
             # self.trans_probe = dict(ch=cfg["qubit_ch"][0], freq=f_ge_t, style='flat_top', 
             #                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]),
             #                         gain=cfg["power"], 
             #                         length=cfg['pulse_length'],
             #                         waveform='qubit')
             # self.set_pulse_registers(**self.trans_probe)   
             
             self.add_gauss(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4)
             self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='flat_top', 
                                     phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
                                     gain=cfg["power"], 
                                     length=cfg['pulse_length'],
                                     waveform='qubit')
             self.set_pulse_registers(**self.trans_probe)  
             
             
             self.flux_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_f, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
                                      length=cfg["ro_length"][0])
             self.set_pulse_registers(**self.flux_readout)
             
             self.trans_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_t, phase=cfg["ro_phase"][1], gain=cfg["ro_gain"][1], 
                                      length=cfg["ro_length"][1])
             self.set_pulse_registers(**self.trans_readout)
         
             
         #         self.set_pulse_registers(ch=cfg["cool_ch"], style="const", freq=0, phase=0, gain=cfg["cool_gain"], 
         #                                  length=cfg["cool_length"])
             
             self.sync_all(self.us2cycles(500))

            
         def body(self):
            # self.sync_all() # align channels and wait 50ns
            # self.set_pulse_registers(**self.flux_readout)
            # self.measure(pulse_ch=self.cfg["ro_ch"], 
            #       adcs=[0],
            #       wait = True,
            #       adc_trig_offset=self.cfg["adc_trig_offset"])
            
            # self.wait_all(200) # pause until 200 clocks past the end of the readout window
            # self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            
            # self.read(0,0,"lower",2)
            # self.read(0,0,"upper",3)
            # if self.reset_d == 'e':
            #     self.condj(0,2,'<',self.r_thresh,'after_reset')
            # elif self.reset_d == 'g':
            #     self.condj(0,2,'>',self.r_thresh,'after_reset')
            # self.set_pulse_registers(**self.flux_pi)
            # self.pulse(ch=self.cfg["qubit_ch"][0])
            # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            # self.label('after_reset')
            # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            if self.reset_d == 'e':
                self.setup_and_pulse(**self.flux_pi)
                self.sync_all(self.us2cycles(0.05))
            elif self.reset_d == 'g':
                self.sync_all(self.us2cycles(0.05))

            for _ in range(1):
                self.set_pulse_registers(**self.trans_probe)
                # self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', 0)
                # self.pulse(ch=self.cfg["qubit_ch"][0])  #play probe pulse, temp
                self.pulse(ch=self.cfg["CR_drive_ch"])  #play probe pulse
                # self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
         
             #trigger measurement, play measurement pulse, wait for qubit to relax
            self.set_pulse_registers(**self.trans_readout)
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[1],
                 #  pins = [0,1,2,3],
                  adc_trig_offset=self.cfg["adc_trig_offset"],
                  wait=True,
                  syncdelay=self.us2cycles(self.cfg["relax_delay"]))
         
         # def update(self):
         #     self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', self.cfg["step"]) # update gain of the Gaussian pi pulse
    
    start = soccfg.us2cycles(0.01, gen_ch=hw_cfg['qubit_ch'][0])
    end = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch'][0])
    ntps = 100
    state = ['g','e']
    single_shot_readout = True
    
    
    for i in range(2):
        expt_cfg={
               "power":8000,
                "start":start, "step":max([1,(end-start)//ntps]),
                "expts":ntps, "reps": 1000, "rounds":1,
                "reset_d":state[i]
               }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
    
        # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
        # config['qubit_gain'] = config['pi_gain']
        
        config['relax_delay'] = 400
        
        # config['f_ge'] =4510
        print(config)
        
        if not single_shot_readout:
            results_amp=[]
            results_angle=[]
            results_avgi = []
            for length in tqdm(expt_pts):
                config["pulse_length"]=length
            
                rabi=LengthRabiProgram(soccfg, config)
                avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
                angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
            
                results_amp.append(amp)
                results_angle.append(angle)
                results_avgi.append(avgi[1][0])

            results = results_avgi
            plt.figure()
            plt.subplot(111, title="Length Rabi Oscillations", xlabel="Pulse length Sigma (ns)",)# ylabel="Phase (deg)")
            plt.plot(soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000,results,'o-')
            #plt.ylim([150,180])
            def fit_rabi(x, *p):
                ofs, period, amplitude = p
                est = ofs + amplitude * np.cos(2*np.pi*x /period)
                return est

            ys = np.array(results)
            xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
            params = [ ys.mean(),xs[-1]/2, (ys.max()-ys.min())/2]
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
            
        else:
            results_pop = []
            for length in tqdm(expt_pts):
                config["pulse_length"]=length
            
                rabi=LengthRabiProgram(soccfg, config)
                avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False, threshold=config['threshold_trans'],angle=0)
                # angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                # amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
            
                results_pop.append(avgi[1][0])
                        
            results = results_pop
            plt.figure()
            plt.subplot(111, title="Length Rabi Oscillations", xlabel="Pulse length Sigma (ns)",)# ylabel="Phase (deg)")
            plt.plot(soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000,results,'o-')
            #plt.ylim([150,180])
            def fit_rabi(x, *p):
                ofs, period, amplitude = p
                est = ofs + amplitude * np.cos(2*np.pi*x /period)
                return est
        
            ys = np.array(results)
            xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
            params = [ ys.mean(),xs[-1]/2, (ys.max()-ys.min())/2]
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
            
            QA = np.concatenate([expt_pts,results_pop])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)






#%% Time Rabi for CR effect
if 1: #time rabi
    class LengthRabiProgram(qk.AveragerProgram):
         def initialize(self):
             cfg=self.cfg
             self.r_thresh = 6
            
             self.regwi(0,self.r_thresh,cfg["reset_threshold"])
             
             self.qf_rp=self.ch_page(self.cfg["qubit_ch"][0])     # get register page for qubit_ch  
             # self.rt_length=self.sreg(cfg["qubit_ch"][0], "length")   # get gain register for qubit_ch    
             # self.rt_length2 = 4   
             # self.safe_regwi(self.qf_rp, self.rt_length2, cfg['start']) 
             
             self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
             # self.declare_gen(ch=cfg["ro_ch"][1], nqz=cfg['ro_ch_nqz'][1]) #Readout
             self.declare_gen(ch=cfg["qubit_ch"][0], nqz=cfg['qubit_ch_nqz'][0])
             self.declare_gen(ch=cfg["qubit_ch"][1], nqz=cfg['qubit_ch_nqz'][1])
             self.declare_gen(ch=cfg["CR_drive_ch"], nqz=cfg["CR_drive_nqz"]) #Qubit

             
             for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
                 self.declare_readout(ch=ch, length=cfg["ro_length"][ch],
                                      freq=cfg["f_res"][ch], gen_ch=cfg["ro_ch"])
             
             f_res_f=self.freq2reg(cfg["f_res"][0], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
             f_res_t=self.freq2reg(cfg["f_res"][1], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
    
             f_ge_f=self.freq2reg(cfg["f_ge"][0], gen_ch=cfg["qubit_ch"][0])
             # f_ge_t=self.freq2reg(cfg["f_ge"][1], gen_ch=cfg["qubit_ch"][1])
             f_ge_t=self.freq2reg(cfg["CR_freq"], gen_ch=cfg["qubit_ch"][1])

    
             self.reset_d = cfg['reset_d']
    
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.pi2_pulse = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
            #                          waveform="qubit")
            # self.set_pulse_registers(**self.pi2_pulse)
             # add qubit and readout pulses to respective channels
             if cfg['pulse_type'] == 'gaussian':
                  # self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit1", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4)
                  # self.trans_probe = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_t, phase=0, gain=cfg["power"], 
                  #                          waveform="qubit1")
                  # self.set_pulse_registers(**self.trans_probe)
                  
                  self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4)
                  self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                           waveform="qubit2")
                  self.set_pulse_registers(**self.flux_pi)
             # elif cfg['pulse_type'] == 'square':
             #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
             #                          length=cfg['sigma']*4)
                
             #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
             #                          length=cfg['sigma']*4)
             elif cfg['pulse_type'] == 'drag':
                  # self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit1", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4,
                  #               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                  # self.trans_probe = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_t, phase=0, gain=cfg["power"], 
                  #                          waveform="qubit1") #temp
                  # self.set_pulse_registers(**self.trans_probe)
                  
                  self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4,
                                delta=cfg['delta'][0],alpha=cfg['alpha'][0])
                  self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                           waveform="qubit2")
                  self.set_pulse_registers(**self.flux_pi)
                
                
             # self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit", sigma=4, length=4*4)
             # self.trans_probe = dict(ch=cfg["qubit_ch"][0], freq=f_ge_t, style='flat_top', 
             #                          phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]),
             #                          gain=cfg["power"], 
             #                          length=cfg['pulse_length'],
             #                          waveform='qubit')
             # self.set_pulse_registers(**self.trans_probe) 
             
             self.add_gauss(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4)
             self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='flat_top', 
                                     phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
                                     gain=cfg["power"], 
                                     length=cfg['pulse_length'],
                                     waveform='qubit')
             self.set_pulse_registers(**self.trans_probe)  
             
             self.flux_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_f, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
                                      length=cfg["ro_length"][0])
             self.set_pulse_registers(**self.flux_readout)
             
             self.trans_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_t, phase=cfg["ro_phase"][1], gain=cfg["ro_gain"][1], 
                                      length=cfg["ro_length"][1])
             self.set_pulse_registers(**self.trans_readout)
         
             
         #         self.set_pulse_registers(ch=cfg["cool_ch"], style="const", freq=0, phase=0, gain=cfg["cool_gain"], 
         #                                  length=cfg["cool_length"])
             
             self.sync_all(self.us2cycles(500))

            
         def body(self):
            self.sync_all() # align channels and wait 50ns
            self.set_pulse_registers(**self.flux_readout)
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  wait = True,
                  adc_trig_offset=self.cfg["adc_trig_offset"])
            
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            
            self.read(0,0,"lower",2)
            self.read(0,0,"upper",3)
            if self.reset_d == 'e':
                self.condj(0,2,'<',self.r_thresh,'after_reset')
            elif self.reset_d == 'g':
                self.condj(0,2,'>',self.r_thresh,'after_reset')
            self.set_pulse_registers(**self.flux_pi)
            self.pulse(ch=self.cfg["qubit_ch"][0])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            self.label('after_reset')
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            for _ in range(1):
                self.set_pulse_registers(**self.trans_probe)
                # self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', 0)
                self.pulse(ch=self.cfg["CR_drive_ch"])  #play probe pulse
                # self.pulse(ch=self.cfg["qubit_ch"][0])  #play probe pulse, temp
                # self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
         
             #trigger measurement, play measurement pulse, wait for qubit to relax
            self.set_pulse_registers(**self.trans_readout)
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[1],
                 #  pins = [0,1,2,3],
                  adc_trig_offset=self.cfg["adc_trig_offset"],
                  wait=True,
                  syncdelay=self.us2cycles(self.cfg["relax_delay"]))
         
         # def update(self):
         #     self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', self.cfg["step"]) # update gain of the Gaussian pi pulse
    
    start = soccfg.us2cycles(0.01, gen_ch=hw_cfg['qubit_ch'][0])
    end = soccfg.us2cycles(0.5, gen_ch=hw_cfg['qubit_ch'][0])
    ntps = 100
    single_shot_readout = True
    state = ['g','e']
    for i in range(2):
        expt_cfg={
               "power":32000,
                "start":start, "step":max([1,(end-start)//ntps]),
                "expts":ntps, "reps": 1000, "rounds":1,
                "reset_d":state[i]
               }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
    
        # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
        # config['qubit_gain'] = config['pi_gain']
        
        config['relax_delay'] = 300
        
        # config['f_ge'] =4510
        print(config)
        
        if not single_shot_readout:
        
            results_amp=[]
            results_angle=[]
            results_avgi = []
            for length in tqdm(expt_pts):
                config["pulse_length"]=length
            
                rabi=LengthRabiProgram(soccfg, config)
                avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
                angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
            
                results_amp.append(amp)
                results_angle.append(angle)
                results_avgi.append(avgi[1][0])
                        
            results = results_avgi
            plt.figure()
            plt.subplot(111, title="Length Rabi Oscillations", xlabel="Pulse length (ns)",)# ylabel="Phase (deg)")
            plt.plot(soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000,results,'o-')
            #plt.ylim([150,180])
            def fit_rabi(x, *p):
                ofs, period, amplitude = p
                est = ofs + amplitude * np.cos(2*np.pi*x /period)
                return est
        
            ys = np.array(results)
            xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
            params = [ ys.mean(),xs[-1]/2, (ys.max()-ys.min())/2]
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
            
        elif single_shot_readout:
            
            results_pop=[]
            # results_angle=[]
            # results_avgi = []
            for length in tqdm(expt_pts):
                config["pulse_length"]=length
            
                rabi=LengthRabiProgram(soccfg, config)
                avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False, threshold=[config['threshold'],config['threshold_trans']],angle=[0,0])
                # angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                # amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
            
                results_pop.append(avgi[1][0])
                # results_angle.append(angle)
                # results_avgi.append(avgi[1][0])
                        
            results = results_pop
            plt.figure()
            plt.subplot(111, title="Length Rabi Oscillations", xlabel="Pulse length (ns)",)# ylabel="Phase (deg)")
            plt.plot(soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000,results,'o-')
            #plt.ylim([150,180])
            def fit_rabi(x, *p):
                ofs, period, amplitude = p
                est = ofs + amplitude * np.cos(2*np.pi*x /period)
                return est
        
            ys = np.array(results)
            xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
            params = [ ys.mean(),xs[-1]/2, (ys.max()-ys.min())/2]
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
            
            QA = np.concatenate([expt_pts,results_pop])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)

#%% Time Rabi for CR effect determine frequency
if 1: #time rabi
    class LengthRabiProgram(qk.AveragerProgram):
         def initialize(self):
             cfg=self.cfg
             self.r_thresh = 6
            
             self.regwi(0,self.r_thresh,cfg["reset_threshold"])
             
             # self.qf_rp=self.ch_page(self.cfg["qubit_ch"][0])     # get register page for qubit_ch  
             # self.qt_rp=self.ch_page(self.cfg["qubit_ch"][1])     # get register page for qubit_ch  

             # self.rt_length=self.sreg(cfg["qubit_ch"][0], "length")   # get gain register for qubit_ch    
             # self.rt_length2 = 4   
             # self.safe_regwi(self.qf_rp, self.rt_length2, cfg['start']) 
             
             self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
             # self.declare_gen(ch=cfg["ro_ch"][1], nqz=cfg['ro_ch_nqz'][1]) #Readout
             self.declare_gen(ch=cfg["qubit_ch"][0], nqz=cfg['qubit_ch_nqz'][0])
             self.declare_gen(ch=cfg["qubit_ch"][1], nqz=cfg['qubit_ch_nqz'][1])
             if cfg["ZZ_cancelation"] == True:
                 self.declare_gen(ch=cfg["trans_stark_ch"], nqz=cfg["trans_stark_ch_nqz"]) #Qubit
                 self.declare_gen(ch=cfg["fluxonium_stark_ch"], nqz=cfg["fluxonium_stark_ch_nqz"]) #Qubit
             self.declare_gen(ch=cfg["CR_drive_ch"], nqz=cfg["CR_drive_nqz"]) #Qubit
             f_pump = self.freq2reg(cfg["f_pump"], gen_ch=cfg["ro_ch"], ro_ch=0)

             
             for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
                 self.declare_readout(ch=ch, length=cfg["ro_length"][ch],
                                      freq=cfg["f_res"][ch], gen_ch=cfg["ro_ch"])
             
             f_res_f=self.freq2reg(cfg["f_res"][0], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
             f_res_t=self.freq2reg(cfg["f_res"][1], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
    
             f_ge_f=self.freq2reg(cfg["f_ge"][0], gen_ch=cfg["qubit_ch"][0])
             # f_ge_t=self.freq2reg(cfg["f_ge"][1], gen_ch=cfg["qubit_ch"][1])
             f_ge_t=self.freq2reg(cfg["CR_freq"], gen_ch=cfg["qubit_ch"][1])

             if cfg["selective_darkening"] == True:
                 sele_phase = self.deg2reg(cfg['sele_phase'],gen_ch=cfg['qubit_ch'][1])
             if cfg["ZZ_cancelation"] == True:
                 self.f_drive=self.freq2reg(cfg["drive_freq"], gen_ch=cfg["trans_stark_ch"])
                 self.t_drive_phase=self.deg2reg(cfg['drive_phase_trans'],gen_ch=cfg['trans_stark_ch'])
                 self.f_drive_phase=self.deg2reg(cfg['drive_phase_fluxonium'],gen_ch=cfg['fluxonium_stark_ch'])
             # print(f_ge_t)
    
             self.reset_d = cfg['reset_d']
             
             if cfg['active_reset'] == True or cfg['pumping'] == True:
                 if cfg['pulse_type'] == 'gaussian':
                      self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4)
                      self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                               waveform="qubit2")
                      self.set_pulse_registers(**self.flux_pi)
                  

                 elif cfg['pulse_type'] == 'drag':
                      self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4,
                                    delta=cfg['delta'][0],alpha=cfg['alpha'][0])
                      self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                               waveform="qubit2")
                      self.set_pulse_registers(**self.flux_pi)    
                      
             if cfg['use_CR']:
                 if not cfg["DRAG_ramp"]:
                    self.add_gauss(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4, even_length=True)
                 else:
                    self.add_DRAG(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4, even_length=True,
                               delta=cfg['delta'][1],alpha=cfg['alpha'][1])

                 self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='flat_top', 
                                         phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
                                         gain=cfg["power"], 
                                         length=cfg['pulse_length'],
                                         waveform='qubit')
                 self.set_pulse_registers(**self.trans_probe)  
                 
             else:
                 if not cfg["DRAG_ramp"]:
                    self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit", sigma=4, length=4*4, even_length=True)
                 else:
                    self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit", sigma=4, length=4*4, even_length=True,
                               delta=cfg['delta'][1],alpha=cfg['alpha'][1])

                 self.trans_probe = dict(ch=cfg["qubit_ch"][1], freq=f_ge_t, style='flat_top', 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][1]),
                                         gain=cfg["power"], 
                                         length=cfg['pulse_length'],
                                         waveform='qubit')
                 self.set_pulse_registers(**self.trans_probe)  
                 
                 
             
             if cfg['selective_darkening'] == True:
                 if not cfg["DRAG_ramp"]:
                    self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4, even_length=True)
                 else:
                    self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4, even_length=True,
                               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                 
                 self.selective_d = dict(ch=cfg["qubit_ch"][1], style="flat_top", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                                         length=cfg['pulse_length'],
                                         waveform="qubit3")
                 self.set_pulse_registers(**self.selective_d)
        
             self.flux_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_f, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
                                      length=cfg["ro_length"][0])
             self.set_pulse_registers(**self.flux_readout)
             
             self.trans_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_t, phase=cfg["ro_phase"][1], gain=cfg["ro_gain"][1], 
                                      length=cfg["ro_length"][1])
             self.set_pulse_registers(**self.trans_readout)
             
             if cfg['ZZ_cancelation'] == True:
             
                 self.stark_transmon = dict(ch=cfg["trans_stark_ch"], style="const", freq=self.f_drive, phase=self.t_drive_phase, gain=cfg["drive_amp_trans"], 
                                          length=cfg["drive_length"])
                                         # length=self.r_wait2) #???
                 self.set_pulse_registers(**self.stark_transmon)
                
                 self.stark_fluxonium = dict(ch=cfg["fluxonium_stark_ch"], style="const", freq=self.f_drive, phase=self.f_drive_phase, gain=cfg["drive_amp_fluxonium"], 
                                          length=cfg["drive_length"])
                                         # length=self.r_wait2) #???
                 self.set_pulse_registers(**self.stark_fluxonium)
                 
             if cfg['pumping'] == True:
                 self.pump_tone = dict(ch=cfg["ro_ch"], style="const", freq=f_pump, phase=0, gain=cfg["pump_gain"], 
                                           length=cfg["pump_length"])
                 self.set_pulse_registers(**self.pump_tone) 
         
             
         #         self.set_pulse_registers(ch=cfg["cool_ch"], style="const", freq=0, phase=0, gain=cfg["cool_gain"], 
         #                                  length=cfg["cool_length"])
             
             self.sync_all(self.us2cycles(500))
             
             # print('yes')

            
         def body(self):
            self.sync_all() # align channels and wait 50ns
            
            if self.cfg['active_reset'] == True:
                self.set_pulse_registers(**self.flux_readout)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                      adcs=[0],
                      wait = True,
                      adc_trig_offset=self.cfg["adc_trig_offset"])
                
                self.wait_all(200) # pause until 200 clocks past the end of the readout window
                self.sync_all(self.us2cycles(self.cfg['ar_delay']))
                
                self.read(0,0,"lower",2)
                self.read(0,0,"upper",3)
                if self.cfg['left_e'] == True:
                    if self.reset_d == 'e':
                        self.condj(0,2,'<',self.r_thresh,'after_reset')
                    elif self.reset_d == 'g':
                        self.condj(0,2,'>',self.r_thresh,'after_reset')
                else:
                    if self.reset_d == 'e':
                        self.condj(0,2,'>',self.r_thresh,'after_reset')
                    elif self.reset_d == 'g':
                        self.condj(0,2,'<',self.r_thresh,'after_reset')
                self.set_pulse_registers(**self.flux_pi)
                self.pulse(ch=self.cfg["qubit_ch"][0])
                # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
                
                self.label('after_reset')
                # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
                
            if self.cfg['pumping'] == True:
                self.set_pulse_registers(**self.pump_tone)
                # self.mathi(self.ro_rp, self.pump_gain, self.pump_gain2,'+',0)
                self.pulse(ch=self.cfg["ro_ch"])  #play probe pulse
                self.sync_all(self.us2cycles(self.cfg['idle_time'])) # align channels and wait 1us
                
                if self.reset_d == 'e':
                    self.set_pulse_registers(**self.flux_pi)
                    self.pulse(ch=self.cfg["qubit_ch"][0])
            
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns

            for _ in range(1):
                if self.cfg['ZZ_cancelation'] == True:
                    self.pulse(ch=self.cfg["trans_stark_ch"])
                    self.pulse(ch=self.cfg["fluxonium_stark_ch"])
                self.set_pulse_registers(**self.trans_probe)
                # self.set_pulse_registers(**self.selective_d)
                # self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', 0)
                # self.pulse(ch=self.cfg["qubit_ch"][0],t=self.us2cycles(0.1))  #play probe pulse
                if self.cfg['use_CR']:
                    self.pulse(ch=self.cfg["CR_drive_ch"],t=self.us2cycles(0.1))  #play probe pulse
                else:
                    self.pulse(ch=self.cfg["qubit_ch"][1],t=self.us2cycles(0.1))  #play probe pulse

                if self.cfg['selective_darkening'] == True:
                    self.set_pulse_registers(**self.selective_d)
                    self.pulse(ch=self.cfg["qubit_ch"][1],t=self.us2cycles(0.1))  #play probe pulse
                # self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
         
             #trigger measurement, play measurement pulse, wait for qubit to relax
            
            if not self.cfg['check_fluxonium']:
                self.set_pulse_registers(**self.trans_readout)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                      adcs=[1],
                     #  pins = [0,1,2,3],
                      adc_trig_offset=self.cfg["adc_trig_offset"],
                      wait=True,
                      syncdelay=self.us2cycles(self.cfg["relax_delay"]))
            else:
                self.set_pulse_registers(**self.flux_readout)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                      adcs=[0],
                     #  pins = [0,1,2,3],
                      adc_trig_offset=self.cfg["adc_trig_offset"],
                      wait=True,
                      syncdelay=self.us2cycles(self.cfg["relax_delay"]))
         
         # def update(self):
         #     self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', self.cfg["step"]) # update gain of the Gaussian pi pulse

    
    start = soccfg.us2cycles(0.01, gen_ch=hw_cfg['qubit_ch'][0])
    # end = soccfg.us2cycles(0.3, gen_ch=hw_cfg['qubit_ch'][0])
    end = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch'][0])

    ntps = 50
    # ntps = 43

    # state = ['g','e']
    state = ['e','g']
    
    # qubit_cfg['f_ge'][1] = 3802.17
    freq_range = 5
    freq_pts = 21

    
    single_shot_readout = True # If true, output is in 0-1 scale at avgi, SSR for transmon with Stark shift tone needs to be run first
    ZZ_cancelation = False # Whether to apply stark shift tone or not
    selective_darkening = False # Whether to apply selective_darkening tone on transmon charge line or not
    DRAG_ramp = True # Whether you want DRAG pulse for ramp up and ramp down or gaussian.
    active_reset = True # whether you will reset fluxonium state with active reset or just a pi pulse
    pumping = False # cannot live with active reset
    left_e = False # In histogram plot, whether left blob is e state of not
    check_fluxonium = False # Whether final readout is on fluxonium or transmon. On fluxonium is to check whether gate affect fluxonium state.
    use_CR = False

    
    frequency_list = np.linspace(qubit_cfg['CR_freq']-freq_range,qubit_cfg['CR_freq']+freq_range,freq_pts) # SD and CR drive frequency, normally not to change.


    CR_power = 2000 # CR power
    
    avg_times = 500


    # amps = []
    # phases = []
    # for i in range(2):
    if not single_shot_readout:
        for i in range(2):
            QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
            QE=np.zeros(ntps)
            for p in range(len(frequency_list)):
                expt_cfg={
                       "power":CR_power,
                        "start":start, "step":max([1,(end-start)//ntps]),
                        "expts":ntps, "reps": avg_times, "rounds":1,
                        "reset_d":state[i],
                        "ZZ_cancelation": ZZ_cancelation,
                        "selective_darkening": selective_darkening,
                        "DRAG_ramp":DRAG_ramp,
                        "active_reset": active_reset,
                        "pumping": pumping,
                        "left_e": left_e,
                        "check_fluxonium": check_fluxonium,
                        "use_CR": use_CR
                       }
                config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
                expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
            
                # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
                # config['qubit_gain'] = config['pi_gain']
                
                config['relax_delay'] = 300
                config['CR_freq'] = float(frequency_list[p])


                # config['qubit_ch'][1] = 2
                
                # config['f_ge'] =4510
                print(config)
                    
                # results_amp=[]
                # results_angle=[]
                results_I=[]
                results_Q=[]
                results_avgi = []
                for length in tqdm(expt_pts):
                    config["pulse_length"]=length
                    config["drive_length"]=length+soccfg.us2cycles(0.5, gen_ch=config['qubit_ch'][0])
                
                    rabi=LengthRabiProgram(soccfg, config)
                    avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
                    
                    if not check_fluxonium:
                        angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                        amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
                        results_I.append(avgi[1][0])
                        results_Q.append(avgq[1][0])
                    else:
                        angle = np.angle(np.exp(1j*np.pi/2)*(avgi[0][1]+1j*avgq[0][1]), deg=True)
                        amp = np.abs(np.exp(1j*1)*(avgi[0][1]+1j*avgq[0][1]))
                        results_I.append(avgi[0][1])
                        results_Q.append(avgq[0][1])
    
                            
                # results = results_angle
                results = results_I
                # amps.append(results_amp)
                # phases.append(results_angle)
                QD=np.column_stack([QD,results_Q])
                QE=np.column_stack([QE,results_I])
                plt.figure()
                plt.subplot(111, title="Length Rabi, drive freq %.2f MHz, SD power %d, phase %.1f, state %s"%(frequency_list[p],int(power_list[e]),phase_list[w],state[i]), xlabel="Pulse length Sigma (ns)",)# ylabel="Phase (deg)")
                plt.plot(soccfg.cycles2us(np.array(expt_pts))*1000,results,'o-')
                #plt.ylim([150,180])
                def fit_rabi(x, *p):
                    ofs, period, amplitude = p
                    est = ofs + amplitude * np.cos(2*np.pi*x /period)
                    return est
            
                ys = np.array(results)
                
                xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
                params = [ ys.mean(),xs[-1], (ys.max()-ys.min())/2]
                pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
                plt.plot(xs, fit_rabi(xs, *pres), label='$\pi$ pulse: {:.2f} ns '.format(pres[1]/2))
                print(pres)
                plt.legend()
            
                date = time.localtime()
                fn = os.path.join(r'C:\_Data', 'images/%s_time_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                fdir = os.path.split(fn)[0]
                if not os.path.isdir(fdir):
                    os.makedirs(fdir)
                kwargs = dict()
                plt.savefig(fn, **kwargs)
                
                QA = np.concatenate([expt_pts,results_I, results_Q])
                fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
                fdir = os.path.split(fn1)[0]
                if not os.path.isdir(fdir):
                    os.makedirs(fdir)
                kwargs = dict()
                np.savetxt(fn1, QA)

                            
            if len(frequency_list)>1:
                Z = QD[:, 1:len(frequency_list)+1]
                Z2 = QE[:, 1:len(frequency_list)+1]
                X1 = frequency_list
                
                X = X1
                Y = np.array([expt_pts[i] * 2.3 for i in range(len(expt_pts))])
                X, Y = np.meshgrid(X, Y)
                # plt.rcParams.update({
                #     'font.size': 16,           # Larger font
                #     'axes.titlesize': 18,      # Title font size
                #     'axes.labelsize': 16,      # Axis label font size
                #     'xtick.labelsize': 14,     # Tick font size
                #     'ytick.labelsize': 14,
                #     'axes.linewidth': 2.0,     # Thicker border lines
                #     'lines.linewidth': 2.0
                # })
                
                
                with plt.rc_context({
                    'font.size': 16,
                    'axes.titlesize': 18,
                    'axes.labelsize': 16,
                    'xtick.labelsize': 14,
                    'ytick.labelsize': 14,
                    'axes.linewidth': 2.0,
                    'lines.linewidth': 2.0
                }):
                    plt.figure(figsize=(14, 12))  # Slightly larger for two subplots
                    plt.clf()
                    
                    # First subplot
                    plt.subplot(211)
                    plt.title('Fluxonium in %s' %
                              (state[i]))
                    Z_sq = Z
                    pc1 = plt.pcolormesh(X, Y, Z_sq, vmin=np.min(Z_sq), vmax=np.max(Z_sq), shading='auto')
                    plt.colorbar(pc1)
                    plt.ylabel('Drive pulse length (ns)')
                    
                    
                    ax1 = plt.gca()
                    for spine in ax1.spines.values():
                        spine.set_linewidth(2)
                    ax1.tick_params(width=2, length=6, direction='in')  # Thicker ticks
    
                    
                    # Second subplot
                    plt.subplot(212)
                    Z2_sq = Z2
                    pc2 = plt.pcolormesh(X, Y, Z2_sq, vmin=np.min(Z2_sq), vmax=np.max(Z2_sq), shading='auto')
                    plt.colorbar(pc2)
                    plt.ylabel('Drive pulse length (ns)')
                    plt.xlabel('Drive phase')
                    
                    ax2 = plt.gca()
                    for spine in ax2.spines.values():
                        spine.set_linewidth(2)
                    ax2.tick_params(width=2, length=6, direction='out')  # Thicker ticks
    
                    
                    plt.tight_layout()
                    plt.show()
                    
                    date = time.localtime()
                    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_time_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                    fdir = os.path.split(fn)[0]
                    if not os.path.isdir(fdir):
                        os.makedirs(fdir)
                    kwargs = dict()
                    plt.savefig(fn, **kwargs)
        
    elif single_shot_readout:
        for i in range(2):
            QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
            QE=np.zeros(ntps)
            for p in range(len(frequency_list)):
                expt_cfg={
                       "power":CR_power,
                        "start":start, "step":max([1,(end-start)//ntps]),
                        "expts":ntps, "reps": avg_times, "rounds":1,
                        "reset_d":state[i],
                        "ZZ_cancelation": ZZ_cancelation,
                        "selective_darkening": selective_darkening,
                        "DRAG_ramp":DRAG_ramp,
                        "active_reset": active_reset,
                        "pumping": pumping,
                        "left_e": left_e,
                        "check_fluxonium": check_fluxonium,
                        "use_CR": use_CR
                       }
                config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
                expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
            
                # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
                # config['qubit_gain'] = config['pi_gain']
                
                config['relax_delay'] = 300
                # config['f_ge'][1] = float(frequency_list[p])
                config['CR_freq'] = float(frequency_list[p])

                # config['qubit_ch'][1] = 2
                
                # config['f_ge'] =4510
                print(config)
                    
                # results_amp=[]
                # results_angle=[]
                results_pop = []
                for length in tqdm(expt_pts):
                    config["pulse_length"]=length
                    config["drive_length"]=length+soccfg.us2cycles(0.5, gen_ch=config['qubit_ch'][0])
                
                    rabi=LengthRabiProgram(soccfg, config)
                    avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False, threshold=[config['threshold'],config['threshold_trans']],angle=[0,0])
                    
                    if not check_fluxonium:
                        angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                        amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
                    
                        results_pop.append(avgi[1][0])
                    else:
                        angle = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
                        amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
                        
                        results_pop.append(avgi[0][1])

                            
                # results = results_angle
                results = results_pop
                # amps.append(results_amp)
                # phases.append(results_angle)
                # QD=results_pop
                QD=np.column_stack([QD,results_pop])

                plt.figure()
                plt.subplot(111, title="Length Rabi, drive freq %.2f MHz, state %s"%(frequency_list[p],state[i]), xlabel="Pulse length Sigma (ns)",)# ylabel="Phase (deg)")
                plt.plot(soccfg.cycles2us(np.array(expt_pts))*1000,results,'o-')
                #plt.ylim([150,180])
                def fit_rabi(x, *p):
                    ofs, period, amplitude = p
                    est = ofs + amplitude * np.cos(2*np.pi*x /period)
                    return est
            
                ys = np.array(results)
                xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
                params = [ ys.mean(),xs[-1], (ys.max()-ys.min())/2]
                pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
                plt.plot(xs, fit_rabi(xs, *pres), label='$\pi$ pulse: {:.2f} ns '.format(pres[1]/2))
                print(pres)
                plt.legend()
            
                date = time.localtime()
                fn = os.path.join(r'C:\_Data', 'images/%s_time_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                fdir = os.path.split(fn)[0]
                if not os.path.isdir(fdir):
                    os.makedirs(fdir)
                kwargs = dict()
                plt.savefig(fn, **kwargs)
                
                QA = np.concatenate([expt_pts,ys])
                fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
                fdir = os.path.split(fn1)[0]
                if not os.path.isdir(fdir):
                    os.makedirs(fdir)
                kwargs = dict()
                np.savetxt(fn1, QA)
                
                
        
            if len(frequency_list)>1:
                Z = QD[:, 1:len(frequency_list)+1]
                # Z2 = QE[:, 1:len(frequency_list)+1]
                X1 = frequency_list
                
                X = X1
                Y = np.array([expt_pts[i] * 2.3 for i in range(len(expt_pts))])
                X, Y = np.meshgrid(X, Y)
                # plt.rcParams.update({
                #     'font.size': 16,           # Larger font
                #     'axes.titlesize': 18,      # Title font size
                #     'axes.labelsize': 16,      # Axis label font size
                #     'xtick.labelsize': 14,     # Tick font size
                #     'ytick.labelsize': 14,
                #     'axes.linewidth': 2.0,     # Thicker border lines
                #     'lines.linewidth': 2.0
                # })
                
                
                with plt.rc_context({
                    'font.size': 16,
                    'axes.titlesize': 18,
                    'axes.labelsize': 16,
                    'xtick.labelsize': 14,
                    'ytick.labelsize': 14,
                    'axes.linewidth': 2.0,
                    'lines.linewidth': 2.0
                }):
                    plt.figure(figsize=(14, 12))  # Slightly larger for two subplots
                    plt.clf()
                    

                    plt.title('Fluxonium in %s' %
                              (state[i]))
                    Z_sq = Z
                    pc1 = plt.pcolormesh(X, Y, Z_sq, vmin=np.min(Z_sq), vmax=np.max(Z_sq), shading='auto')
                    plt.colorbar(pc1)
                    plt.ylabel('Drive pulse length (ns)')
                    plt.xlabel('Drive frequency (MHz)')
                    
                    ax1 = plt.gca()
                    for spine in ax1.spines.values():
                        spine.set_linewidth(2)
                    ax1.tick_params(width=2, length=6, direction='in')  # Thicker ticks
    
    
                    
                    plt.tight_layout()
                    plt.show()
                    
                    date = time.localtime()
                    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_time_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                    fdir = os.path.split(fn)[0]
                    if not os.path.isdir(fdir):
                        os.makedirs(fdir)
                    kwargs = dict()
                    plt.savefig(fn, **kwargs)



#%% Time Rabi for CR effect with selective darkening
if 1: #time rabi
    class LengthRabiProgram(qk.AveragerProgram):
         def initialize(self):
             cfg=self.cfg
             self.r_thresh = 6
            
             self.regwi(0,self.r_thresh,cfg["reset_threshold"])
             
             self.qf_rp=self.ch_page(self.cfg["qubit_ch"][0])     # get register page for qubit_ch  
             # self.qt_rp=self.ch_page(self.cfg["qubit_ch"][1])     # get register page for qubit_ch  

             # self.rt_length=self.sreg(cfg["qubit_ch"][0], "length")   # get gain register for qubit_ch    
             # self.rt_length2 = 4   
             # self.safe_regwi(self.qf_rp, self.rt_length2, cfg['start']) 
             
             self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
             # self.declare_gen(ch=cfg["ro_ch"][1], nqz=cfg['ro_ch_nqz'][1]) #Readout
             self.declare_gen(ch=cfg["qubit_ch"][0], nqz=cfg['qubit_ch_nqz'][0])
             self.declare_gen(ch=cfg["qubit_ch"][1], nqz=cfg['qubit_ch_nqz'][1])
             self.declare_gen(ch=cfg["CR_drive_ch"], nqz=cfg["CR_drive_nqz"]) #Qubit

             
             
             for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
                 self.declare_readout(ch=ch, length=cfg["ro_length"][ch],
                                      freq=cfg["f_res"][ch], gen_ch=cfg["ro_ch"])
             
             f_res_f=self.freq2reg(cfg["f_res"][0], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
             f_res_t=self.freq2reg(cfg["f_res"][1], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
    
             f_ge_f=self.freq2reg(cfg["f_ge"][0], gen_ch=cfg["qubit_ch"][0])
             # f_ge_t=self.freq2reg(cfg["f_ge"][1], gen_ch=cfg["qubit_ch"][1])
             f_ge_t=self.freq2reg(cfg["CR_freq"], gen_ch=cfg["qubit_ch"][1])

             sele_phase = self.deg2reg(cfg['sele_phase'],gen_ch=cfg['qubit_ch'][1])
             # print(f_ge_t)
    
             self.reset_d = cfg['reset_d']
    
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.pi2_pulse = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
            #                          waveform="qubit")
            # self.set_pulse_registers(**self.pi2_pulse)
             # add qubit and readout pulses to respective channels
             if cfg['pulse_type'] == 'gaussian':
                  # self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit1", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4)
                  # self.trans_probe = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_t, phase=0, gain=cfg["power"], 
                  #                          waveform="qubit1")
                  # self.set_pulse_registers(**self.trans_probe)
                  
                  self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4)
                  self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                           waveform="qubit2")
                  self.set_pulse_registers(**self.flux_pi)
                  
                  # self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4)
                  # self.selective_d = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                  #                          waveform="qubit3")
                  # self.set_pulse_registers(**self.selective_d)
             # elif cfg['pulse_type'] == 'square':
             #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
             #                          length=cfg['sigma']*4)
                
             #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
             #                          length=cfg['sigma']*4)
             elif cfg['pulse_type'] == 'drag':
                  # self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit1", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4,
                  #               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                  # self.trans_probe = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_t, phase=0, gain=cfg["power"], 
                  #                          waveform="qubit1")
                  # self.set_pulse_registers(**self.trans_probe)
                  
                  self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4,
                                delta=cfg['delta'][0],alpha=cfg['alpha'][0])
                  self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                           waveform="qubit2")
                  self.set_pulse_registers(**self.flux_pi)
                  
                  # self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit3", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4,
                  #               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                  # self.selective_d = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                  #                          waveform="qubit3")
                  # self.set_pulse_registers(**self.selective_d)
                  # print(self.selective_d)
                  
             # self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit", sigma=4, length=4*4)
             # self.trans_probe = dict(ch=cfg["qubit_ch"][0], freq=f_ge_t, style='flat_top', 
             #                          phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]),
             #                          gain=cfg["power"], 
             #                          length=cfg['pulse_length'],
             #                          waveform='qubit')
             # self.set_pulse_registers(**self.trans_probe) 
             
             self.add_gauss(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4)
             self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='flat_top', 
                                     phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
                                     gain=cfg["power"], 
                                     length=cfg['pulse_length'],
                                     waveform='qubit')
             self.set_pulse_registers(**self.trans_probe)  
             
             self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4)
             self.selective_d = dict(ch=cfg["qubit_ch"][1], style="flat_top", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                                     length=cfg['pulse_length'],
                                     waveform="qubit3")
             self.set_pulse_registers(**self.selective_d)
                
             self.flux_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_f, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
                                      length=cfg["ro_length"][0])
             self.set_pulse_registers(**self.flux_readout)
             
             self.trans_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_t, phase=cfg["ro_phase"][1], gain=cfg["ro_gain"][1], 
                                      length=cfg["ro_length"][1])
             self.set_pulse_registers(**self.trans_readout)
         
         #         self.set_pulse_registers(ch=cfg["cool_ch"], style="const", freq=0, phase=0, gain=cfg["cool_gain"], 
         #                                  length=cfg["cool_length"])
             
             self.sync_all(self.us2cycles(500))
             
             # print('yes')

            
         def body(self):
            self.sync_all() # align channels and wait 50ns
            self.set_pulse_registers(**self.flux_readout)
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  wait = True,
                  adc_trig_offset=self.cfg["adc_trig_offset"])
            
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            
            self.read(0,0,"lower",2)
            self.read(0,0,"upper",3)
            if self.reset_d == 'e':
                self.condj(0,2,'<',self.r_thresh,'after_reset')
            elif self.reset_d == 'g':
                self.condj(0,2,'>',self.r_thresh,'after_reset')
            self.set_pulse_registers(**self.flux_pi)
            self.pulse(ch=self.cfg["qubit_ch"][0])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            self.label('after_reset')
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            for _ in range(1):
                self.set_pulse_registers(**self.trans_probe)
                # self.set_pulse_registers(**self.selective_d)
                # self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', 0)
                # self.pulse(ch=self.cfg["qubit_ch"][0])  #play probe pulse
                self.pulse(ch=self.cfg["CR_drive_ch"])  #play probe pulse
                self.set_pulse_registers(**self.selective_d)
                self.pulse(ch=self.cfg["qubit_ch"][1])  #play probe pulse
                # self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
         
             #trigger measurement, play measurement pulse, wait for qubit to relax
            self.set_pulse_registers(**self.trans_readout)
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[1],
                 #  pins = [0,1,2,3],
                  adc_trig_offset=self.cfg["adc_trig_offset"],
                  wait=True,
                  syncdelay=self.us2cycles(self.cfg["relax_delay"]))
         
         # def update(self):
         #     self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', self.cfg["step"]) # update gain of the Gaussian pi pulse

    
    start = soccfg.us2cycles(0.01, gen_ch=hw_cfg['qubit_ch'][0])
    # end = soccfg.us2cycles(0.3, gen_ch=hw_cfg['qubit_ch'][0])
    end = soccfg.us2cycles(0.3, gen_ch=hw_cfg['qubit_ch'][0])

    ntps = 129
    # ntps = 43

    state = ['g','e']
    # state = ['g']
    
    freq_range = 0
    freq_pts = 1
    phase_range = 180
    phase_pts = 37
    
    single_shot_readout = False
    
    # qubit_cfg['f_ge'][1] = 5240.82
    
    frequency_list = np.linspace(qubit_cfg['CR_freq']-freq_range,qubit_cfg['CR_freq']+freq_range,freq_pts)
    # phase_list = np.linspace(-phase_range,phase_range,phase_pts)
    phase_list = np.linspace(0,360,13)

    # power_list = np.linspace(19608,30000,1)
    power_list = np.linspace(3000,30000,28)

    # amps = []
    # phases = []
    # for i in range(2):
    if not single_shot_readout:

        for p in range(len(frequency_list)):
            for e in range(len(power_list)):
                # QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                # QE=np.zeros(ntps)
                for i in range(2):
                    QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                    QE=np.zeros(ntps)
    
                    for w in range(len(phase_list)):
    
                        expt_cfg={
                               "power":32000,
                                "start":start, "step":max([1,(end-start)//ntps]),
                                "expts":ntps, "reps": 500, "rounds":1,
                                "reset_d":state[i],
                               }
                        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
                        expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
                    
                        # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
                        # config['qubit_gain'] = config['pi_gain']
                        
                        config['relax_delay'] = 500
                        config['f_ge'][1] = float(frequency_list[p])
                        config['sele_phase'] = phase_list[w]
                        config['power_t'] = int(power_list[e])
                        # config['qubit_ch'][1] = 2
                        
                        # config['f_ge'] =4510
                        print(config)
                        
                            
                        results_amp=[]
                        results_angle=[]
                        results_avgi = []
                        for length in tqdm(expt_pts):
                            config["pulse_length"]=length
                        
                            rabi=LengthRabiProgram(soccfg, config)
                            avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
                            angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                            amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
                        
                            results_amp.append(amp)
                            results_avgi.append(avgi[1][0])
                            if angle<-100:
                                results_angle.append(angle+360)
                            else:
                                results_angle.append(angle)
    
                                    
                        # results = results_angle
                        results = results_avgi
                        # amps.append(results_amp)
                        # phases.append(results_angle)
                        QD=np.column_stack([QD,results_angle])
                        QE=np.column_stack([QE,results_amp])
                        plt.figure()
                        plt.subplot(111, title="Length Rabi, drive freq %.2f MHz, SD power %d, phase %.1f"%(frequency_list[p],int(power_list[e]),phase_list[w]), xlabel="Pulse length Sigma (ns)",)# ylabel="Phase (deg)")
                        plt.plot(soccfg.cycles2us(np.array(expt_pts))*1000,results,'o-')
                        #plt.ylim([150,180])
                        def fit_rabi(x, *p):
                            ofs, period, amplitude = p
                            est = ofs + amplitude * np.cos(2*np.pi*x /period)
                            return est
                    
                        ys = np.array(results)
                        xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
                        params = [ ys.mean(),xs[-1], (ys.max()-ys.min())/2]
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
                        
                        # plt.figure(figsize=(13,7))
                        # plt.subplot(211) 
                        # plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
                        # plt.colorbar()
                        # plt.ylabel('Freqeuncy')
                        # # plt.xlabel('time (hour)')
                        # # plt.xlabel('dc offset')
                        
                        # plt.subplot(212)
                            
                        # plt.pcolormesh(X,Y,Z2)
                        # plt.colorbar()
                        # plt.ylabel('Freqeuncy (MHz)')
                        # # plt.xlabel('time (hour)')
                        # plt.xlabel('Yoko current (mA)')
                        
                        
                    if len(phase_list)>1:
                        Z=QD[:,1:len(phase_list)+1]
                        Z2=QE[:,1:len(phase_list)+1]
                        X1=phase_list
                      
                        X=X1
                        Y=np.array([expt_pts[i]*2.3 for i in range(len(expt_pts))])
                        X,Y = np.meshgrid(X,Y)
                      
                        # avrag1=np.mean(Z,axis=0)
                        # avrag2=np.mean(Z2,axis=0)
                    
                        # Xw,Yw = np.meshgrid(avrag1,expt_pts)
                        # Z=Z-Xw
                        # Xw,Yw = np.meshgrid(avrag2,expt_pts)
                        # Z2=Z2-Xw
    
                    
                        plt.figure(figsize=(13,10))
                        plt.clf()
                        plt.subplot(211)
                        plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
                        Z_sq = Z #was a **2
                        plt.pcolormesh(X,Y,Z_sq,vmin=np.min(Z_sq),vmax=np.max(Z_sq))
                        plt.colorbar()
                        plt.ylabel('Drive pulse length (ns)')
                        # plt.xlabel('time (hour)')
                        # plt.xlabel('dc offset')
                        
                        plt.subplot(212)
                        
                        Z2_sq = Z2
                            
                        plt.pcolormesh(X,Y,Z2_sq,vmin=np.min(Z2_sq),vmax=np.max(Z2_sq))
                        plt.colorbar()
                        plt.ylabel('Drive pulse length (ns)')
                        # plt.xlabel('time (hour)')
                        plt.xlabel('Drive phase')
                        # plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
    
                        plt.tight_layout()
                        plt.show()
                        date = time.localtime()
                        fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                        fdir = os.path.split(fn)[0]
                        if not os.path.isdir(fdir):
                            os.makedirs(fdir)
                        kwargs = dict()
                        plt.savefig(fn, **kwargs)
                        
    elif single_shot_readout:
        for p in range(len(frequency_list)):
            for e in range(len(power_list)):
                # QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                # QE=np.zeros(ntps)
                for i in range(2):
                    QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                    QE=np.zeros(ntps)
    
                    for w in range(len(phase_list)):
    
                        expt_cfg={
                               "power":2000,
                                "start":start, "step":max([1,(end-start)//ntps]),
                                "expts":ntps, "reps": 500, "rounds":1,
                                "reset_d":state[i],
                               }
                        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
                        expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
                    
                        # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
                        # config['qubit_gain'] = config['pi_gain']
                        
                        config['relax_delay'] = 500
                        config['f_ge'][1] = float(frequency_list[p])
                        config['sele_phase'] = phase_list[w]
                        config['power_t'] = int(power_list[e])
                        # config['qubit_ch'][1] = 2
                        
                        # config['f_ge'] =4510
                        print(config)
                        
                            
                        results_pop=[]

                        for length in tqdm(expt_pts):
                            config["pulse_length"]=length
                        
                            rabi=LengthRabiProgram(soccfg, config)
                            avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False, threshold=[config['threshold'],config['threshold_trans']],angle=[0,0])
                            # angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                            # amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
                        
                            # results_amp.append(amp)
                            results_pop.append(avgi[1][0])
                            # if angle<-100:
                            #     results_angle.append(angle+360)
                            # else:
                            #     results_angle.append(angle)
    
                                    
                        # results = results_angle
                        results = results_avgi
                        # amps.append(results_amp)
                        # phases.append(results_angle)
                        QD=np.column_stack([QD,results_pop])
                        plt.figure()
                        plt.subplot(111, title="Length Rabi, drive freq %.2f MHz, SD power %d, phase %.1f"%(frequency_list[p],int(power_list[e]),phase_list[w]), xlabel="Pulse length Sigma (ns)",)# ylabel="Phase (deg)")
                        plt.plot(soccfg.cycles2us(np.array(expt_pts))*1000,results,'o-')
                        #plt.ylim([150,180])
                        def fit_rabi(x, *p):
                            ofs, period, amplitude = p
                            est = ofs + amplitude * np.cos(2*np.pi*x /period)
                            return est
                    
                        ys = np.array(results)
                        xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
                        params = [ ys.mean(),xs[-1], (ys.max()-ys.min())/2]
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
                        
                        QA = np.concatenate([expt_pts,QD])
                        fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
                        fdir = os.path.split(fn1)[0]
                        if not os.path.isdir(fdir):
                            os.makedirs(fdir)
                        kwargs = dict()
                        np.savetxt(fn1, QA)
                        
                        # plt.figure(figsize=(13,7))
                        # plt.subplot(211) 
                        # plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
                        # plt.colorbar()
                        # plt.ylabel('Freqeuncy')
                        # # plt.xlabel('time (hour)')
                        # # plt.xlabel('dc offset')
                        
                        # plt.subplot(212)
                            
                        # plt.pcolormesh(X,Y,Z2)
                        # plt.colorbar()
                        # plt.ylabel('Freqeuncy (MHz)')
                        # # plt.xlabel('time (hour)')
                        # plt.xlabel('Yoko current (mA)')
                        
                        
                    if len(phase_list)>1:
                        Z=QD[:,1:len(phase_list)+1]
                        # Z2=QE[:,1:len(phase_list)+1]
                        X1=phase_list
                      
                        X=X1
                        Y=np.array([expt_pts[i]*2.3 for i in range(len(expt_pts))])
                        X,Y = np.meshgrid(X,Y)
                      
                        # avrag1=np.mean(Z,axis=0)
                        # avrag2=np.mean(Z2,axis=0)
                    
                        # Xw,Yw = np.meshgrid(avrag1,expt_pts)
                        # Z=Z-Xw
                        # Xw,Yw = np.meshgrid(avrag2,expt_pts)
                        # Z2=Z2-Xw
    
                    
                        plt.figure(figsize=(13,10))
                        plt.clf()
                        # plt.subplot(211)
                        plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
                        Z_sq = Z #was a **2
                        plt.pcolormesh(X,Y,Z_sq,vmin=np.min(Z_sq),vmax=np.max(Z_sq))
                        plt.colorbar()
                        plt.ylabel('Drive pulse length (ns)')
                        # plt.xlabel('time (hour)')
                        # plt.xlabel('dc offset')
                        
                        # plt.subplot(212)
                        
                        # Z2_sq = Z2
                            
                        # plt.pcolormesh(X,Y,Z2_sq,vmin=np.min(Z2_sq),vmax=np.max(Z2_sq))
                        plt.colorbar()
                        # plt.ylabel('Drive pulse length (ns)')
                        # # plt.xlabel('time (hour)')
                        plt.xlabel('Drive phase')
                        plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
    
                        plt.tight_layout()
                        plt.show()
                        date = time.localtime()
                        fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                        fdir = os.path.split(fn)[0]
                        if not os.path.isdir(fdir):
                            os.makedirs(fdir)
                        kwargs = dict()
                        plt.savefig(fn, **kwargs)
                        
                    
#%% Time Rabi for CR effect with selective darkening and ZZ cancelation
if 1: #time rabi
    class LengthRabiProgram(qk.AveragerProgram):
         def initialize(self):
             cfg=self.cfg
             self.r_thresh = 6
            
             self.regwi(0,self.r_thresh,cfg["reset_threshold"])
             
             self.qf_rp=self.ch_page(self.cfg["qubit_ch"][0])     # get register page for qubit_ch  
             # self.qt_rp=self.ch_page(self.cfg["qubit_ch"][1])     # get register page for qubit_ch  

             # self.rt_length=self.sreg(cfg["qubit_ch"][0], "length")   # get gain register for qubit_ch    
             # self.rt_length2 = 4   
             # self.safe_regwi(self.qf_rp, self.rt_length2, cfg['start']) 
             
             self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
             # self.declare_gen(ch=cfg["ro_ch"][1], nqz=cfg['ro_ch_nqz'][1]) #Readout
             self.declare_gen(ch=cfg["qubit_ch"][0], nqz=cfg['qubit_ch_nqz'][0])
             self.declare_gen(ch=cfg["qubit_ch"][1], nqz=cfg['qubit_ch_nqz'][1])
             self.declare_gen(ch=cfg["trans_stark_ch"], nqz=cfg["trans_stark_ch_nqz"]) #Qubit
             self.declare_gen(ch=cfg["fluxonium_stark_ch"], nqz=cfg["fluxonium_stark_ch_nqz"]) #Qubit
             self.declare_gen(ch=cfg["CR_drive_ch"], nqz=cfg["CR_drive_nqz"]) #Qubit

             
             
             for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
                 self.declare_readout(ch=ch, length=cfg["ro_length"][ch],
                                      freq=cfg["f_res"][ch], gen_ch=cfg["ro_ch"])
             
             f_res_f=self.freq2reg(cfg["f_res"][0], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
             f_res_t=self.freq2reg(cfg["f_res"][1], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
    
             f_ge_f=self.freq2reg(cfg["f_ge"][0], gen_ch=cfg["qubit_ch"][0])
             # f_ge_t=self.freq2reg(cfg["f_ge"][1], gen_ch=cfg["qubit_ch"][1])
             f_ge_t=self.freq2reg(cfg["CR_freq"], gen_ch=cfg["qubit_ch"][1])

             sele_phase = self.deg2reg(cfg['sele_phase'],gen_ch=cfg['qubit_ch'][1])
             self.f_drive=self.freq2reg(cfg["drive_freq"], gen_ch=cfg["trans_stark_ch"])
             self.t_drive_phase=self.deg2reg(cfg['drive_phase_trans'],gen_ch=cfg['trans_stark_ch'])
             self.f_drive_phase=self.deg2reg(cfg['drive_phase_fluxonium'],gen_ch=cfg['fluxonium_stark_ch'])
             # print(f_ge_t)
    
             self.reset_d = cfg['reset_d']
    
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.pi2_pulse = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
            #                          waveform="qubit")
            # self.set_pulse_registers(**self.pi2_pulse)
             # add qubit and readout pulses to respective channels
             if cfg['pulse_type'] == 'gaussian':
                  # self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit1", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4)
                  # self.trans_probe = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_t, phase=0, gain=cfg["power"], 
                  #                          waveform="qubit1")
                  # self.set_pulse_registers(**self.trans_probe)
                  
                  self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4)
                  self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                           waveform="qubit2")
                  self.set_pulse_registers(**self.flux_pi)
                  
                  # self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4)
                  # self.selective_d = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                  #                          waveform="qubit3")
                  # self.set_pulse_registers(**self.selective_d)
             # elif cfg['pulse_type'] == 'square':
             #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
             #                          length=cfg['sigma']*4)
                
             #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
             #                          length=cfg['sigma']*4)
             elif cfg['pulse_type'] == 'drag':
                  # self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit1", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4,
                  #               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                  # self.trans_probe = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_t, phase=0, gain=cfg["power"], 
                  #                          waveform="qubit1")
                  # self.set_pulse_registers(**self.trans_probe)
                  
                  self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4,
                                delta=cfg['delta'][0],alpha=cfg['alpha'][0])
                  self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                           waveform="qubit2")
                  self.set_pulse_registers(**self.flux_pi)
                  
                  # self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit3", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4,
                  #               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                  # self.selective_d = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                  #                          waveform="qubit3")
                  # self.set_pulse_registers(**self.selective_d)
                  # print(self.selective_d)
                
             # self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit", sigma=4, length=4*4)
             # self.trans_probe = dict(ch=cfg["qubit_ch"][0], freq=f_ge_t, style='flat_top', 
             #                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]),
             #                         gain=cfg["power"], 
             #                         length=cfg['pulse_length'],
             #                         waveform='qubit')
             # self.set_pulse_registers(**self.trans_probe)     
             self.add_gauss(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4)
             self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='flat_top', 
                                     phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
                                     gain=cfg["power"], 
                                     length=cfg['pulse_length'],
                                     waveform='qubit')
             self.set_pulse_registers(**self.trans_probe)  
             
             self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4)
             self.selective_d = dict(ch=cfg["qubit_ch"][1], style="flat_top", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                                     length=cfg['pulse_length'],
                                     waveform="qubit3")
             self.set_pulse_registers(**self.selective_d)
        
             self.flux_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_f, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
                                      length=cfg["ro_length"][0])
             self.set_pulse_registers(**self.flux_readout)
             
             self.trans_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_t, phase=cfg["ro_phase"][1], gain=cfg["ro_gain"][1], 
                                      length=cfg["ro_length"][1])
             self.set_pulse_registers(**self.trans_readout)
             
             self.stark_transmon = dict(ch=cfg["trans_stark_ch"], style="const", freq=self.f_drive, phase=self.t_drive_phase, gain=cfg["drive_amp_trans"], 
                                      length=cfg["drive_length"])
                                     # length=self.r_wait2) #???
             self.set_pulse_registers(**self.stark_transmon)
            
             self.stark_fluxonium = dict(ch=cfg["fluxonium_stark_ch"], style="const", freq=self.f_drive, phase=self.f_drive_phase, gain=cfg["drive_amp_fluxonium"], 
                                      length=cfg["drive_length"])
                                     # length=self.r_wait2) #???
             self.set_pulse_registers(**self.stark_fluxonium)
         
             
         #         self.set_pulse_registers(ch=cfg["cool_ch"], style="const", freq=0, phase=0, gain=cfg["cool_gain"], 
         #                                  length=cfg["cool_length"])
             
             self.sync_all(self.us2cycles(500))
             
             # print('yes')

            
         def body(self):
            self.sync_all() # align channels and wait 50ns
            self.set_pulse_registers(**self.flux_readout)
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  wait = True,
                  adc_trig_offset=self.cfg["adc_trig_offset"])
            
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            
            self.read(0,0,"lower",2)
            self.read(0,0,"upper",3)
            if self.reset_d == 'e':
                self.condj(0,2,'<',self.r_thresh,'after_reset')
            elif self.reset_d == 'g':
                self.condj(0,2,'>',self.r_thresh,'after_reset')
            self.set_pulse_registers(**self.flux_pi)
            self.pulse(ch=self.cfg["qubit_ch"][0])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            self.label('after_reset')
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            for _ in range(1):
                self.pulse(ch=self.cfg["trans_stark_ch"])
                self.pulse(ch=self.cfg["fluxonium_stark_ch"])
                self.set_pulse_registers(**self.trans_probe)
                # self.set_pulse_registers(**self.selective_d)
                # self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', 0)
                # self.pulse(ch=self.cfg["qubit_ch"][0],t=self.us2cycles(0.1))  #play probe pulse
                self.pulse(ch=self.cfg["CR_drive_ch"],t=self.us2cycles(0.1))  #play probe pulse
                self.set_pulse_registers(**self.selective_d)
                self.pulse(ch=self.cfg["qubit_ch"][1],t=self.us2cycles(0.1))  #play probe pulse
                # self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
         
             #trigger measurement, play measurement pulse, wait for qubit to relax
            self.set_pulse_registers(**self.trans_readout)
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[1],
                 #  pins = [0,1,2,3],
                  adc_trig_offset=self.cfg["adc_trig_offset"],
                  wait=True,
                  syncdelay=self.us2cycles(self.cfg["relax_delay"]))
         
         # def update(self):
         #     self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', self.cfg["step"]) # update gain of the Gaussian pi pulse

    
    start = soccfg.us2cycles(0.01, gen_ch=hw_cfg['qubit_ch'][0])
    # end = soccfg.us2cycles(0.3, gen_ch=hw_cfg['qubit_ch'][0])
    end = soccfg.us2cycles(4, gen_ch=hw_cfg['qubit_ch'][0])

    ntps = 200
    # ntps = 43

    state = ['g','e']
    # state = ['g']
    
    freq_range = 0
    freq_pts = 1
    phase_range = 180
    phase_pts = 37
    
    single_shot_readout = True

    
    # qubit_cfg['f_ge'][1] = 5240.82
    
    frequency_list = np.linspace(qubit_cfg['CR_freq']-freq_range,qubit_cfg['CR_freq']+freq_range,freq_pts)
    # phase_list = np.linspace(-phase_range,phase_range,phase_pts)
    phase_list = np.linspace(0,350,36)

    # power_list = np.linspace(19608,30000,1)
    # power_list = np.linspace(3820,3840,1)
    power_list = np.linspace(int(28500),int(29500),21)


    # amps = []
    # phases = []
    # for i in range(2):
    if not single_shot_readout:
        for p in range(len(frequency_list)):
            for e in range(len(power_list)):
                # QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                # QE=np.zeros(ntps)
                for i in range(2):
                    QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                    QE=np.zeros(ntps)
    
                    for w in range(len(phase_list)):
    
                        expt_cfg={
                               "power":32000,
                                "start":start, "step":max([1,(end-start)//ntps]),
                                "expts":ntps, "reps": 1000, "rounds":1,
                                "reset_d":state[i],
                               }
                        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
                        expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
                    
                        # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
                        # config['qubit_gain'] = config['pi_gain']
                        
                        config['relax_delay'] = 300
                        config['f_ge'][1] = float(frequency_list[p])
                        config['sele_phase'] = phase_list[w]
                        config['power_t'] = int(power_list[e])
                        # config['qubit_ch'][1] = 2
                        
                        # config['f_ge'] =4510
                        print(config)
                            
                        # results_amp=[]
                        # results_angle=[]
                        results_I=[]
                        results_Q=[]
                        results_avgi = []
                        for length in tqdm(expt_pts):
                            config["pulse_length"]=length
                            config["drive_length"]=length+soccfg.us2cycles(0.5, gen_ch=config['qubit_ch'][0])
                        
                            rabi=LengthRabiProgram(soccfg, config)
                            avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
                            angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                            amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
                        
                            results_amp.append(amp)
                            results_avgi.append(avgi[1][0])
                            # if angle<-100:
                            #     results_angle.append(angle+360)
                            # else:
                            results_I.append(avgi[1][0])
                            results_Q.append(avgq[1][0])
    
    
                            results_angle.append(angle)
    
                                    
                        # results = results_angle
                        results = results_avgi
                        # amps.append(results_amp)
                        # phases.append(results_angle)
                        QD=np.column_stack([QD,results_Q])
                        QE=np.column_stack([QE,results_I])
                        plt.figure()
                        plt.subplot(111, title="Length Rabi, drive freq %.2f MHz, SD power %d, phase %.1f, state %s"%(frequency_list[p],int(power_list[e]),phase_list[w],state[i]), xlabel="Pulse length Sigma (ns)",)# ylabel="Phase (deg)")
                        plt.plot(soccfg.cycles2us(np.array(expt_pts))*1000,results,'o-')
                        #plt.ylim([150,180])
                        def fit_rabi(x, *p):
                            ofs, period, amplitude = p
                            est = ofs + amplitude * np.cos(2*np.pi*x /period)
                            return est
                    
                        ys = np.array(results)
                        xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
                        params = [ ys.mean(),xs[-1], (ys.max()-ys.min())/2]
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
                        
                        # plt.figure(figsize=(13,7))
                        # plt.subplot(211) 
                        # plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
                        # plt.colorbar()
                        # plt.ylabel('Freqeuncy')
                        # # plt.xlabel('time (hour)')
                        # # plt.xlabel('dc offset')
                        
                        # plt.subplot(212)
                            
                        # plt.pcolormesh(X,Y,Z2)
                        # plt.colorbar()
                        # plt.ylabel('Freqeuncy (MHz)')
                        # # plt.xlabel('time (hour)')
                        # plt.xlabel('Yoko current (mA)')
                        
                        
                    if len(phase_list)>1:
                        Z=QD[:,1:len(phase_list)+1]
                        Z2=QE[:,1:len(phase_list)+1]
                        X1=phase_list
                      
                        X=X1
                        Y=np.array([expt_pts[i]*2.3 for i in range(len(expt_pts))])
                        X,Y = np.meshgrid(X,Y)
                      
                        # avrag1=np.mean(Z,axis=0)
                        # avrag2=np.mean(Z2,axis=0)
                    
                        # Xw,Yw = np.meshgrid(avrag1,expt_pts)
                        # Z=Z-Xw
                        # Xw,Yw = np.meshgrid(avrag2,expt_pts)
                        # Z2=Z2-Xw
    
                    
                        plt.figure(figsize=(13,10))
                        plt.clf()
                        plt.subplot(211)
                        plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
                        Z_sq = Z #was a **2
                        plt.pcolormesh(X,Y,Z_sq,vmin=np.min(Z_sq),vmax=np.max(Z_sq))
                        plt.colorbar()
                        plt.ylabel('Drive pulse sigma (ns)')
                        # plt.xlabel('time (hour)')
                        # plt.xlabel('dc offset')
                        
                        plt.subplot(212)
                        
                        Z2_sq = Z2
                            
                        plt.pcolormesh(X,Y,Z2_sq,vmin=np.min(Z2_sq),vmax=np.max(Z2_sq))
                        plt.colorbar()
                        plt.ylabel('Drive pulse sigma (ns)')
                        # plt.xlabel('time (hour)')
                        plt.xlabel('Drive phase')
                        # plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
    
                        plt.tight_layout()
                        plt.show()
                        date = time.localtime()
                        fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                        fdir = os.path.split(fn)[0]
                        if not os.path.isdir(fdir):
                            os.makedirs(fdir)
                        kwargs = dict()
                        plt.savefig(fn, **kwargs)
        
    elif single_shot_readout:
        for p in range(len(frequency_list)):
            for e in range(len(power_list)):
                # QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                # QE=np.zeros(ntps)
                for i in range(2):
                    QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                    QE=np.zeros(ntps)
    
                    for w in range(len(phase_list)):
    
                        expt_cfg={
                               "power":int(32000),
                                "start":start, "step":max([1,(end-start)//ntps]),
                                "expts":ntps, "reps": 1000, "rounds":1,
                                "reset_d":state[i],
                               }
                        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
                        expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
                    
                        # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
                        # config['qubit_gain'] = config['pi_gain']
                        
                        config['relax_delay'] = 300
                        config['f_ge'][1] = float(frequency_list[p])
                        config['sele_phase'] = phase_list[w]
                        config['power_t'] = int(power_list[e])
                        # config['qubit_ch'][1] = 2
                        
                        # config['f_ge'] =4510
                        print(config)
                            
                        # results_amp=[]
                        # results_angle=[]
                        results_pop = []
                        for length in tqdm(expt_pts):
                            config["pulse_length"]=length
                            config["drive_length"]=length+soccfg.us2cycles(0.5, gen_ch=config['qubit_ch'][0])
                        
                            rabi=LengthRabiProgram(soccfg, config)
                            avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False, threshold=[config['threshold'],config['threshold_trans']],angle=[0,0])
                            angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                            amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
                        
                            results_pop.append(avgi[1][0])
        
                                    
                        # results = results_angle
                        results = results_pop
                        # amps.append(results_amp)
                        # phases.append(results_angle)
                        # QD=results_pop
                        QD=np.column_stack([QD,results_pop])

                        plt.figure()
                        plt.subplot(111, title="Length Rabi, drive freq %.2f MHz, SD power %d, phase %.1f, state %s"%(frequency_list[p],int(power_list[e]),phase_list[w],state[i]), xlabel="Pulse length Sigma (ns)",)# ylabel="Phase (deg)")
                        plt.plot(soccfg.cycles2us(np.array(expt_pts))*1000,results,'o-')
                        #plt.ylim([150,180])
                        def fit_rabi(x, *p):
                            ofs, period, amplitude = p
                            est = ofs + amplitude * np.cos(2*np.pi*x /period)
                            return est
                    
                        ys = np.array(results)
                        xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
                        params = [ ys.mean(),xs[-1], (ys.max()-ys.min())/2]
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
                        
                        QA = np.concatenate([expt_pts,ys])
                        fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
                        fdir = os.path.split(fn1)[0]
                        if not os.path.isdir(fdir):
                            os.makedirs(fdir)
                        kwargs = dict()
                        np.savetxt(fn1, QA)
                        
                        # plt.figure(figsize=(13,7))
                        # plt.subplot(211) 
                        # plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
                        # plt.colorbar()
                        # plt.ylabel('Freqeuncy')
                        # # plt.xlabel('time (hour)')
                        # # plt.xlabel('dc offset')
                        
                        # plt.subplot(212)
                            
                        # plt.pcolormesh(X,Y,Z2)
                        # plt.colorbar()
                        # plt.ylabel('Freqeuncy (MHz)')
                        # # plt.xlabel('time (hour)')
                        # plt.xlabel('Yoko current (mA)')
                        
                        
                    if len(phase_list)>1:
                        Z=QD[:,1:len(phase_list)+1]
                        # Z2=QE[:,1:len(phase_list)+1]
                        X1=phase_list
                      
                        X=X1
                        Y=np.array([expt_pts[i]*2.3 for i in range(len(expt_pts))])
                        X,Y = np.meshgrid(X,Y)
                      
                        # avrag1=np.mean(Z,axis=0)
                        # avrag2=np.mean(Z2,axis=0)
                    
                        # Xw,Yw = np.meshgrid(avrag1,expt_pts)
                        # Z=Z-Xw
                        # Xw,Yw = np.meshgrid(avrag2,expt_pts)
                        # Z2=Z2-Xw
    
                    
                        plt.figure(figsize=(13,10))
                        plt.clf()
                        # plt.subplot(211)
                        plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
                        Z_sq = Z #was a **2
                        plt.pcolormesh(X,Y,Z_sq,vmin=np.min(Z_sq),vmax=np.max(Z_sq))
                        plt.colorbar()
                        plt.ylabel('Drive pulse sigma (ns)')
                        # plt.xlabel('time (hour)')
                        # plt.xlabel('dc offset')
                        
                        # plt.subplot(212)
                        
                        # Z2_sq = Z2
                            
                        # plt.pcolormesh(X,Y,Z2_sq,vmin=np.min(Z2_sq),vmax=np.max(Z2_sq))
                        # plt.colorbar()
                        # plt.ylabel('Drive pulse sigma (ns)')
                        # plt.xlabel('time (hour)')
                        plt.xlabel('Drive phase')
                        # plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
    
                        plt.tight_layout()
                        plt.show()
                        date = time.localtime()
                        fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                        fdir = os.path.split(fn)[0]
                        if not os.path.isdir(fdir):
                            os.makedirs(fdir)
                        kwargs = dict()
                        plt.savefig(fn, **kwargs)
        
#%% Time Rabi for CR effect all in one
if 1: #time rabi
    class LengthRabiProgram(qk.AveragerProgram):
         def initialize(self):
             cfg=self.cfg
             self.r_thresh = 6
            
             self.regwi(0,self.r_thresh,cfg["reset_threshold"])
             
             # self.qf_rp=self.ch_page(self.cfg["qubit_ch"][0])     # get register page for qubit_ch  
             # self.qt_rp=self.ch_page(self.cfg["qubit_ch"][1])     # get register page for qubit_ch  

             # self.rt_length=self.sreg(cfg["qubit_ch"][0], "length")   # get gain register for qubit_ch    
             # self.rt_length2 = 4   
             # self.safe_regwi(self.qf_rp, self.rt_length2, cfg['start']) 
             
             self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
             # self.declare_gen(ch=cfg["ro_ch"][1], nqz=cfg['ro_ch_nqz'][1]) #Readout
             self.declare_gen(ch=cfg["qubit_ch"][0], nqz=cfg['qubit_ch_nqz'][0])
             self.declare_gen(ch=cfg["qubit_ch"][1], nqz=cfg['qubit_ch_nqz'][1])
             if cfg["ZZ_cancelation"] == True:
                 self.declare_gen(ch=cfg["trans_stark_ch"], nqz=cfg["trans_stark_ch_nqz"]) #Qubit
                 self.declare_gen(ch=cfg["fluxonium_stark_ch"], nqz=cfg["fluxonium_stark_ch_nqz"]) #Qubit
             self.declare_gen(ch=cfg["CR_drive_ch"], nqz=cfg["CR_drive_nqz"]) #Qubit
             f_pump = self.freq2reg(cfg["f_pump"], gen_ch=cfg["ro_ch"], ro_ch=0)

             
             for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
                 self.declare_readout(ch=ch, length=cfg["ro_length"][ch],
                                      freq=cfg["f_res"][ch], gen_ch=cfg["ro_ch"])
             
             f_res_f=self.freq2reg(cfg["f_res"][0], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
             f_res_t=self.freq2reg(cfg["f_res"][1], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
    
             f_ge_f=self.freq2reg(cfg["f_ge"][0], gen_ch=cfg["qubit_ch"][0])
             f_ge_t_o=self.freq2reg(cfg["f_ge"][1], gen_ch=cfg["qubit_ch"][1])
             f_ge_t=self.freq2reg(cfg["CR_freq"], gen_ch=cfg["qubit_ch"][1])

             if cfg["selective_darkening"] == True:
                 sele_phase = self.deg2reg(cfg['sele_phase'],gen_ch=cfg['qubit_ch'][1])
             if cfg["ZZ_cancelation"] == True:
                 self.f_drive=self.freq2reg(cfg["drive_freq"], gen_ch=cfg["trans_stark_ch"])
                 self.t_drive_phase=self.deg2reg(cfg['drive_phase_trans'],gen_ch=cfg['trans_stark_ch'])
                 self.f_drive_phase=self.deg2reg(cfg['drive_phase_fluxonium'],gen_ch=cfg['fluxonium_stark_ch'])
             # print(f_ge_t)
    
             self.reset_d = cfg['reset_d']
             
             if cfg['active_reset'] == True or cfg['pumping'] == True:
                 if cfg['pulse_type'] == 'gaussian':
                      self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4)
                      self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                               waveform="qubit2")
                      self.set_pulse_registers(**self.flux_pi)
                  

                 elif cfg['pulse_type'] == 'drag':
                      self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4,
                                    delta=cfg['delta'][0],alpha=cfg['alpha'][0])
                      self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                               waveform="qubit2")
                      self.set_pulse_registers(**self.flux_pi)    
             if not cfg["DRAG_ramp"]:
                self.add_gauss(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4, even_length=True)
             else:
                self.add_DRAG(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4, even_length=True,
                           delta=cfg['delta'][1],alpha=cfg['alpha'][1])

             self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='flat_top', 
                                     phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
                                     gain=cfg["power"], 
                                     length=cfg['pulse_length'],
                                     waveform='qubit')
             self.set_pulse_registers(**self.trans_probe)  
             
             if cfg['selective_darkening'] == True:
                 if not cfg["DRAG_ramp"]:
                    self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4, even_length=True)
                 else:
                    self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4, even_length=True,
                               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                 
                 self.selective_d = dict(ch=cfg["qubit_ch"][1], style="flat_top", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                                         length=cfg['pulse_length'],
                                         waveform="qubit3")
                 self.set_pulse_registers(**self.selective_d)
        
             self.flux_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_f, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
                                      length=cfg["ro_length"][0])
             self.set_pulse_registers(**self.flux_readout)
             
             self.trans_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_t, phase=cfg["ro_phase"][1], gain=cfg["ro_gain"][1], 
                                      length=cfg["ro_length"][1])
             self.set_pulse_registers(**self.trans_readout)
             
             # Temperary for checking leakage
             self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit1", sigma=cfg['sigma'][1], length=cfg["sigma"][1]*4,
                          delta=cfg['delta'][1],alpha=cfg['alpha'][1])
             self.trans_pi = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t_o, phase=0, gain=cfg["pi_gain"][1], 
                                     waveform="qubit1")
             self.set_pulse_registers(**self.trans_pi)
            
             self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit1", sigma=cfg['sigma'][1], length=cfg["sigma"][1]*4,
                          delta=cfg['delta'][1],alpha=cfg['alpha'][1])
             self.trans_pi_2 = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t_o, phase=self.deg2reg(270, gen_ch=cfg["qubit_ch"][1]), gain=cfg["pi_gain"][1]//2, 
                                     waveform="qubit1")
             self.set_pulse_registers(**self.trans_pi_2)
             
             
             
             if cfg['ZZ_cancelation'] == True:
             
                 self.stark_transmon = dict(ch=cfg["trans_stark_ch"], style="const", freq=self.f_drive, phase=self.t_drive_phase, gain=cfg["drive_amp_trans"], 
                                          length=cfg["drive_length"])
                                         # length=self.r_wait2) #???
                 self.set_pulse_registers(**self.stark_transmon)
                
                 self.stark_fluxonium = dict(ch=cfg["fluxonium_stark_ch"], style="const", freq=self.f_drive, phase=self.f_drive_phase, gain=cfg["drive_amp_fluxonium"], 
                                          length=cfg["drive_length"])
                                         # length=self.r_wait2) #???
                 self.set_pulse_registers(**self.stark_fluxonium)
                 
             if cfg['pumping'] == True:
                 self.pump_tone = dict(ch=cfg["ro_ch"], style="const", freq=f_pump, phase=0, gain=cfg["pump_gain"], 
                                           length=cfg["pump_length"])
                 self.set_pulse_registers(**self.pump_tone) 
         
             
         #         self.set_pulse_registers(ch=cfg["cool_ch"], style="const", freq=0, phase=0, gain=cfg["cool_gain"], 
         #                                  length=cfg["cool_length"])
             
             self.sync_all(self.us2cycles(500))
             
             # print('yes')

            
         def body(self):
            self.sync_all() # align channels and wait 50ns
            
            if self.cfg['active_reset'] == True:
                self.set_pulse_registers(**self.flux_readout)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                      adcs=[0],
                      wait = True,
                      adc_trig_offset=self.cfg["adc_trig_offset"])
                
                self.wait_all(200) # pause until 200 clocks past the end of the readout window
                self.sync_all(self.us2cycles(self.cfg['ar_delay']))
                
                self.read(0,0,"lower",2)
                self.read(0,0,"upper",3)
                if self.cfg['left_e'] == True:
                    if self.reset_d == 'e':
                        self.condj(0,2,'<',self.r_thresh,'after_reset')
                    elif self.reset_d == 'g':
                        self.condj(0,2,'>',self.r_thresh,'after_reset')
                else:
                    if self.reset_d == 'e':
                        self.condj(0,2,'>',self.r_thresh,'after_reset')
                    elif self.reset_d == 'g':
                        self.condj(0,2,'<',self.r_thresh,'after_reset')
                self.set_pulse_registers(**self.flux_pi)
                self.pulse(ch=self.cfg["qubit_ch"][0])
                # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
                
                self.label('after_reset')
                # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
                
            if self.cfg['pumping'] == True:
                self.set_pulse_registers(**self.pump_tone)
                # self.mathi(self.ro_rp, self.pump_gain, self.pump_gain2,'+',0)
                self.pulse(ch=self.cfg["ro_ch"])  #play probe pulse
                self.sync_all(self.us2cycles(self.cfg['idle_time'])) # align channels and wait 1us
                
                if self.reset_d == 'e':
                    self.set_pulse_registers(**self.flux_pi)
                    self.pulse(ch=self.cfg["qubit_ch"][0])
            
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns

            for _ in range(1):
                if self.cfg['ZZ_cancelation'] == True:
                    self.pulse(ch=self.cfg["trans_stark_ch"])
                    self.pulse(ch=self.cfg["fluxonium_stark_ch"])
                self.set_pulse_registers(**self.trans_probe)
                # self.set_pulse_registers(**self.selective_d)
                # self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', 0)
                # self.pulse(ch=self.cfg["qubit_ch"][0],t=self.us2cycles(0.1))  #play probe pulse
                self.pulse(ch=self.cfg["CR_drive_ch"],t=self.us2cycles(0.1))  #play probe pulse
                if self.cfg['selective_darkening'] == True:
                    self.set_pulse_registers(**self.selective_d)
                    self.pulse(ch=self.cfg["qubit_ch"][1],t=self.us2cycles(0.1))  #play probe pulse
                # self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
         
             #trigger measurement, play measurement pulse, wait for qubit to relax
            # self.setup_and_pulse(**self.trans_pi) #Temperoray
            # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            # self.setup_and_pulse(**self.trans_pi_2) #Temperoray
            # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
             
            
            if not self.cfg['check_fluxonium']:
                self.set_pulse_registers(**self.trans_readout)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                      adcs=[1],
                     #  pins = [0,1,2,3],
                      adc_trig_offset=self.cfg["adc_trig_offset"],
                      wait=True,
                      syncdelay=self.us2cycles(self.cfg["relax_delay"]))
            else:
                self.set_pulse_registers(**self.flux_readout)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                      adcs=[0],
                     #  pins = [0,1,2,3],
                      adc_trig_offset=self.cfg["adc_trig_offset"],
                      wait=True,
                      syncdelay=self.us2cycles(self.cfg["relax_delay"]))
         
         # def update(self):
         #     self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', self.cfg["step"]) # update gain of the Gaussian pi pulse

    
    start = soccfg.us2cycles(0.01, gen_ch=hw_cfg['qubit_ch'][0])
    # start = soccfg.us2cycles(100, gen_ch=hw_cfg['qubit_ch'][0])

    # end = soccfg.us2cycles(0.3, gen_ch=hw_cfg['qubit_ch'][0])
    end = soccfg.us2cycles(1.5, gen_ch=hw_cfg['qubit_ch'][0])

    ntps = 150
    # ntps = 43

    state = ['g','e']
    plot_item = 'gain'  # phase or gain
    # state = ['g']
    
    # qubit_cfg['f_ge'][1] = 3802.17
    freq_range = 0
    freq_pts = 1
    phase_range = 180
    phase_pts = 37
    
    single_shot_readout = True # If true, output is in 0-1 scale at avgi, SSR for transmon with Stark shift tone needs to be run first
    ZZ_cancelation = False # Whether to apply stark shift tone or not
    selective_darkening = True # Whether to apply selective_darkening tone on transmon charge line or not
    DRAG_ramp = True # Whether you want DRAG pulse for ramp up and ramp down or gaussian.
    active_reset = True # whether you will reset fluxonium state with active reset or just a pi pulse
    pumping = False # cannot live with active reset
    left_e = False # In histogram plot, whether left blob is e state of not
    check_fluxonium = False # Whether final readout is on fluxonium or transmon. On fluxonium is to check whether gate affect fluxonium state.
    
    vary_freq_and_check_contrast= False
    if vary_freq_and_check_contrast:
        contrast_g = []
        contrast_e = []
    
    # qubit_cfg['f_ge'][1] = 5240.82
    
    frequency_list = np.linspace(qubit_cfg['CR_freq']-freq_range,qubit_cfg['CR_freq']+freq_range,freq_pts) # SD and CR drive frequency, normally not to change.
    # phase_list = np.linspace(-phase_range,phase_range,phase_pts)
    phase_list = np.linspace(180,250,6) # SD phase
    # phase_list = np.linspace(100,140,1) # SD phase

    # power_list = np.linspace(19608,30000,1)
    # power_list = np.linspace(3820,3840,1)
    # power_list = np.linspace(int(4700),int(5000),1) # SD power flux line
    power_list = np.linspace(int(7000),int(32000),51) # SD power flux line
    # power_list = np.linspace(int(26180),int(26500),1) # SD power flux line


    # power_list = np.linspace(int(8000*3/4),int(10000*3/4),21)# SD power charge line
    # power_list = np.linspace(int(8000),int(10000),21)# SD power charge line

    # power_list = np.linspace(int(4950),int(5000),1) # SD power charge line


    # CR_power = 16000 # CR power
    CR_power = 20000 # CR power
    # CR_power = 24000 # CR power
    relax_delay = 300


    
    avg_times = 1000


    # amps = []
    # phases = []
    # for i in range(2):
    if plot_item == 'phase':
        if not single_shot_readout:
            for p in range(len(frequency_list)):
                QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                QE=np.zeros(ntps)
                for e in range(len(power_list)):
                    # QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                    # QE=np.zeros(ntps)
                    for i in range(2):
                        # QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                        # QE=np.zeros(ntps)
                        for w in range(len(phase_list)):
                            expt_cfg={
                                   "power":CR_power,
                                    "start":start, "step":max([1,(end-start)//ntps]),
                                    "expts":ntps, "reps": avg_times, "rounds":1,
                                    "reset_d":state[i],
                                    "ZZ_cancelation": ZZ_cancelation,
                                    "selective_darkening": selective_darkening,
                                    "DRAG_ramp":DRAG_ramp,
                                    "active_reset": active_reset,
                                    "pumping": pumping,
                                    "left_e": left_e,
                                    "check_fluxonium": check_fluxonium
                                   }
                            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
                            expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
                        
                            # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
                            # config['qubit_gain'] = config['pi_gain']
                            
                            config['relax_delay'] = relax_delay
                            config['f_ge'][1] = float(frequency_list[p])
                            # config['f_ge'][1] = 3802.67
    
                            config['sele_phase'] = phase_list[w]
                            config['power_t'] = int(power_list[e])
                            # config['qubit_ch'][1] = 2
                            
                            # config['f_ge'] =4510
                            print(config)
                                
                            # results_amp=[]
                            # results_angle=[]
                            results_I=[]
                            results_Q=[]
                            results_avgi = []
                            for length in tqdm(expt_pts):
                                config["pulse_length"]=length
                                config["drive_length"]=length+soccfg.us2cycles(0.5, gen_ch=config['qubit_ch'][0])
                            
                                rabi=LengthRabiProgram(soccfg, config)
                                avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
                                
                                if not check_fluxonium:
                                    angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                                    amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
                                    results_I.append(avgi[1][0])
                                    results_Q.append(avgq[1][0])
                                else:
                                    angle = np.angle(np.exp(1j*np.pi/2)*(avgi[0][1]+1j*avgq[0][1]), deg=True)
                                    amp = np.abs(np.exp(1j*1)*(avgi[0][1]+1j*avgq[0][1]))
                                    results_I.append(avgi[0][1])
                                    results_Q.append(avgq[0][1])
                            
                                # results_amp.append(amp)
                                # results_avgi.append(avgi[1][0])
                                # if angle<-100:
                                #     results_angle.append(angle+360)
                                # else:
                                # results_I.append(avgi[1][0])
                                # results_Q.append(avgq[1][0])
        
        
                                # results_angle.append(angle)
        
                                        
                            # results = results_angle
                            results = results_I
                            # amps.append(results_amp)
                            # phases.append(results_angle)
                            QD=np.column_stack([QD,results_Q])
                            QE=np.column_stack([QE,results_I])
                            plt.figure()
                            plt.subplot(111, title="Length Rabi, drive freq %.2f MHz, SD power %d, phase %.1f, state %s"%(frequency_list[p],int(power_list[e]),phase_list[w],state[i]), xlabel="Pulse length Sigma (ns)",)# ylabel="Phase (deg)")
                            plt.plot(soccfg.cycles2us(np.array(expt_pts))*1000,results,'o-')
                            #plt.ylim([150,180])
                            def fit_rabi(x, *p):
                                ofs, period, amplitude, phi0 = p
                                est = ofs + amplitude * np.cos(2*np.pi*x /period + phi0)
                                return est
                        
                            ys = np.array(results)
                            
                            xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
                            params = [ ys.mean(),xs[-1], (ys.max()-ys.min())/2, 0]
                            pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
                            plt.plot(xs, fit_rabi(xs, *pres), label='$\pi$ pulse: {:.2f} ns '.format(pres[1]/2))
                            print(pres)
                            plt.legend()
                        
                            date = time.localtime()
                            fn = os.path.join(r'C:\_Data', 'images/%s_time_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                            fdir = os.path.split(fn)[0]
                            if not os.path.isdir(fdir):
                                os.makedirs(fdir)
                            kwargs = dict()
                            plt.savefig(fn, **kwargs)
                            
                            QA = np.concatenate([expt_pts,results_I, results_Q])
                            fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
                            fdir = os.path.split(fn1)[0]
                            if not os.path.isdir(fdir):
                                os.makedirs(fdir)
                            kwargs = dict()
                            np.savetxt(fn1, QA)
                            
                            
                            
                            
                            
                            
                            # plt.figure(figsize=(13,7))
                            # plt.subplot(211) 
                            # plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
                            # plt.colorbar()
                            # plt.ylabel('Freqeuncy')
                            # # plt.xlabel('time (hour)')
                            # # plt.xlabel('dc offset')
                            
                            # plt.subplot(212)
                                
                            # plt.pcolormesh(X,Y,Z2)
                            # plt.colorbar()
                            # plt.ylabel('Freqeuncy (MHz)')
                            # # plt.xlabel('time (hour)')
                            # plt.xlabel('Yoko current (mA)')
                            
                            
                        if len(phase_list)>1:
                            # Z=QD[:,1:len(phase_list)+1]
                            # Z2=QE[:,1:len(phase_list)+1]
                            # X1=phase_list
                          
                            # X=X1
                            # Y=np.array([expt_pts[i]*2.3 for i in range(len(expt_pts))])
                            # X,Y = np.meshgrid(X,Y)
                          
                            # # avrag1=np.mean(Z,axis=0)
                            # # avrag2=np.mean(Z2,axis=0)
                        
                            # # Xw,Yw = np.meshgrid(avrag1,expt_pts)
                            # # Z=Z-Xw
                            # # Xw,Yw = np.meshgrid(avrag2,expt_pts)
                            # # Z2=Z2-Xw
        
                        
                            # plt.figure(figsize=(13,10))
                            # plt.clf()
                            # plt.subplot(211)
                            # plt.title('Drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
                            # Z_sq = Z #was a **2
                            # plt.pcolormesh(X,Y,Z_sq,vmin=np.min(Z_sq),vmax=np.max(Z_sq))
                            # plt.colorbar()
                            # plt.ylabel('Drive pulse length (ns)')
                            # # plt.xlabel('time (hour)')
                            # # plt.xlabel('dc offset')
                            
                            # plt.subplot(212)
                            
                            # Z2_sq = Z2
                                
                            # plt.pcolormesh(X,Y,Z2_sq,vmin=np.min(Z2_sq),vmax=np.max(Z2_sq))
                            # plt.colorbar()
                            # plt.ylabel('Drive pulse sigma (ns)')
                            # # plt.xlabel('time (hour)')
                            # plt.xlabel('Drive phase')
                            # # plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
        
                            # plt.tight_layout()
                            # plt.show()
                            
                            Z = QD[:, 1:len(phase_list)+1]
                            Z2 = QE[:, 1:len(phase_list)+1]
                            X1 = phase_list
                            
                            X = X1
                            Y = np.array([expt_pts[i] * 2.3 for i in range(len(expt_pts))])
                            X, Y = np.meshgrid(X, Y)
                            # plt.rcParams.update({
                            #     'font.size': 16,           # Larger font
                            #     'axes.titlesize': 18,      # Title font size
                            #     'axes.labelsize': 16,      # Axis label font size
                            #     'xtick.labelsize': 14,     # Tick font size
                            #     'ytick.labelsize': 14,
                            #     'axes.linewidth': 2.0,     # Thicker border lines
                            #     'lines.linewidth': 2.0
                            # })
                            
                            
                            with plt.rc_context({
                                'font.size': 16,
                                'axes.titlesize': 18,
                                'axes.labelsize': 16,
                                'xtick.labelsize': 14,
                                'ytick.labelsize': 14,
                                'axes.linewidth': 2.0,
                                'lines.linewidth': 2.0
                            }):
                                plt.figure(figsize=(14, 12))  # Slightly larger for two subplots
                                plt.clf()
                                
                                # First subplot
                                plt.subplot(211)
                                plt.title('Drive freq %.2f MHz, SD power %d, Fluxonium in %s' %
                                          (frequency_list[p], int(power_list[e]), state[i]))
                                Z_sq = Z
                                pc1 = plt.pcolormesh(X, Y, Z_sq, vmin=np.min(Z_sq), vmax=np.max(Z_sq), shading='auto')
                                plt.colorbar(pc1)
                                plt.ylabel('Drive pulse length (ns)')
                                
                                ax1 = plt.gca()
                                for spine in ax1.spines.values():
                                    spine.set_linewidth(2)
                                ax1.tick_params(width=2, length=6, direction='in')  # Thicker ticks
    
                                
                                # Second subplot
                                plt.subplot(212)
                                Z2_sq = Z2
                                pc2 = plt.pcolormesh(X, Y, Z2_sq, vmin=np.min(Z2_sq), vmax=np.max(Z2_sq), shading='auto')
                                plt.colorbar(pc2)
                                plt.ylabel('Drive pulse length (ns)')
                                plt.xlabel('Drive phase')
                                
                                ax2 = plt.gca()
                                for spine in ax2.spines.values():
                                    spine.set_linewidth(2)
                                ax2.tick_params(width=2, length=6, direction='out')  # Thicker ticks
    
                                
                                plt.tight_layout()
                                plt.show()
                                
                                date = time.localtime()
                                fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_time_rabi_CR.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                                fdir = os.path.split(fn)[0]
                                if not os.path.isdir(fdir):
                                    os.makedirs(fdir)
                                kwargs = dict()
                                plt.savefig(fn, **kwargs)
                                
            if len(frequency_list)>1:
                Z = QD[:, 1:len(frequency_list)+1]
                Z2 = QE[:, 1:len(frequency_list)+1]
                X1 = frequency_list
                
                X = X1
                Y = np.array([expt_pts[i] * 2.3 for i in range(len(expt_pts))])
                X, Y = np.meshgrid(X, Y)
                # plt.rcParams.update({
                #     'font.size': 16,           # Larger font
                #     'axes.titlesize': 18,      # Title font size
                #     'axes.labelsize': 16,      # Axis label font size
                #     'xtick.labelsize': 14,     # Tick font size
                #     'ytick.labelsize': 14,
                #     'axes.linewidth': 2.0,     # Thicker border lines
                #     'lines.linewidth': 2.0
                # })
                
                
                with plt.rc_context({
                    'font.size': 16,
                    'axes.titlesize': 18,
                    'axes.labelsize': 16,
                    'xtick.labelsize': 14,
                    'ytick.labelsize': 14,
                    'axes.linewidth': 2.0,
                    'lines.linewidth': 2.0
                }):
                    plt.figure(figsize=(14, 12))  # Slightly larger for two subplots
                    plt.clf()
                    
                    # First subplot
                    plt.subplot(211)
                    plt.title('Drive freq %.2f MHz, SD power %d, Fluxonium in %s' %
                              (frequency_list[p], int(power_list[e]), state[i]))
                    Z_sq = Z
                    pc1 = plt.pcolormesh(X, Y, Z_sq, vmin=np.min(Z_sq), vmax=np.max(Z_sq), shading='auto')
                    plt.colorbar(pc1)
                    plt.ylabel('Drive pulse length (ns)')
                    
                    ax1 = plt.gca()
                    for spine in ax1.spines.values():
                        spine.set_linewidth(2)
                    ax1.tick_params(width=2, length=6, direction='in')  # Thicker ticks
    
                    
                    # Second subplot
                    plt.subplot(212)
                    Z2_sq = Z2
                    pc2 = plt.pcolormesh(X, Y, Z2_sq, vmin=np.min(Z2_sq), vmax=np.max(Z2_sq), shading='auto')
                    plt.colorbar(pc2)
                    plt.ylabel('Drive pulse length (ns)')
                    plt.xlabel('Drive phase')
                    
                    ax2 = plt.gca()
                    for spine in ax2.spines.values():
                        spine.set_linewidth(2)
                    ax2.tick_params(width=2, length=6, direction='out')  # Thicker ticks
    
                    
                    plt.tight_layout()
                    plt.show()
                    
                    date = time.localtime()
                    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_time_rabi_CR_freq.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                    fdir = os.path.split(fn)[0]
                    if not os.path.isdir(fdir):
                        os.makedirs(fdir)
                    kwargs = dict()
                    plt.savefig(fn, **kwargs)
            
        elif single_shot_readout:
            for p in range(len(frequency_list)):
                #QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                #QE=np.zeros(ntps)
        
                for e in range(len(power_list)):
                    # QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                    # QE=np.zeros(ntps)
                    for i in range(2):
                        QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                        QE=np.zeros(ntps)
        
                        for w in range(len(phase_list)):
        
                            expt_cfg={
                                   "power":CR_power,
                                    "start":start, "step":max([1,(end-start)//ntps]),
                                    "expts":ntps, "reps": avg_times, "rounds":1,
                                    "reset_d":state[i],
                                    "ZZ_cancelation": ZZ_cancelation,
                                    "selective_darkening": selective_darkening,
                                    "DRAG_ramp":DRAG_ramp,
                                    "active_reset": active_reset,
                                    "pumping": pumping,
                                    "left_e": left_e,
                                    "check_fluxonium": check_fluxonium
                                   }
                            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
                            expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
                        
                            # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
                            # config['qubit_gain'] = config['pi_gain']
                            
                            config['relax_delay'] = relax_delay
                            config['f_ge'][1] = float(frequency_list[p])
                            # config['f_ge'][1] = 3802.67
    
                            config['sele_phase'] = phase_list[w]
                            config['power_t'] = int(power_list[e])
                            # config['qubit_ch'][1] = 2
                            
                            # config['f_ge'] =4510
                            print(config)
                                
                            # results_amp=[]
                            # results_angle=[]
                            results_pop = []
                            for length in tqdm(expt_pts):
                                config["pulse_length"]=length
                                config["drive_length"]=length+soccfg.us2cycles(0.5, gen_ch=config['qubit_ch'][0])
                            
                                rabi=LengthRabiProgram(soccfg, config)
                                avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False, threshold=[config['threshold'],config['threshold_trans']],angle=[0,0])
                                
                                if not check_fluxonium:
                                    angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                                    amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
                                
                                    results_pop.append(avgi[1][0])
                                else:
                                    angle = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
                                    amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
                                    
                                    results_pop.append(avgi[0][1])
            
                                        
                            # results = results_angle
                            results = results_pop
                            # amps.append(results_amp)
                            # phases.append(results_angle)
                            # QD=results_pop
                            QD=np.column_stack([QD,results_pop])
    
                            plt.figure()
                            plt.subplot(111, title="Length Rabi, drive freq %.2f MHz, SD power %d, phase %.1f, state %s"%(frequency_list[p],int(power_list[e]),phase_list[w],state[i]), xlabel="Pulse length Sigma (ns)",)# ylabel="Phase (deg)")
                            plt.plot(soccfg.cycles2us(np.array(expt_pts))*1000,results,'o-')
                            #plt.ylim([150,180])
                            def fit_rabi(x, *p):
                                ofs, period, amplitude = p
                                est = ofs + amplitude * np.cos(2*np.pi*x /period)
                                return est
                        
                            ys = np.array(results)
                            xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
                            params = [ ys.mean(),xs[-1], (ys.max()-ys.min())/2]
                            pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
                            plt.plot(xs, fit_rabi(xs, *pres), label='$\pi$ pulse: {:.2f} ns '.format(pres[1]/2))
                            print(pres)
                            plt.legend()
                        
                            date = time.localtime()
                            fn = os.path.join(r'C:\_Data', 'images/%s_time_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                            fdir = os.path.split(fn)[0]
                            if not os.path.isdir(fdir):
                                os.makedirs(fdir)
                            kwargs = dict()
                            plt.savefig(fn, **kwargs)
                            
                            QA = np.concatenate([expt_pts,ys])
                            fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
                            fdir = os.path.split(fn1)[0]
                            if not os.path.isdir(fdir):
                                os.makedirs(fdir)
                            kwargs = dict()
                            np.savetxt(fn1, QA)
                            
                            
                            
                            #added by Tanvir
                            if vary_freq_and_check_contrast:
                                list_to_vary = frequency_list[p]
                            
                                ys = np.array(results)
                                ys_sorted = np.sort(ys)  # ascending order
                            
                                # Take average of 10 largest and 10 smallest
                                top10_mean = ys_sorted[-10:].mean()
                                bottom10_mean = ys_sorted[:10].mean()
                            
                                contrast_val = top10_mean - bottom10_mean
                            
                                if state[i] == 'g':
                                    contrast_g.append((list_to_vary, contrast_val))
                                    print("\ncontrast_val_g:", contrast_val, "\n")
                            
                                elif state[i] == 'e':
                                    contrast_e.append((list_to_vary, contrast_val))
                                    print("\ncontrast_val_e:", contrast_val, "\n")
                            
                            # plt.figure(figsize=(13,7))
                            # plt.subplot(211) 
                            # plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
                            # plt.colorbar()
                            # plt.ylabel('Freqeuncy')
                            # # plt.xlabel('time (hour)')
                            # # plt.xlabel('dc offset')
                            
                            # plt.subplot(212)
                                
                            # plt.pcolormesh(X,Y,Z2)
                            # plt.colorbar()
                            # plt.ylabel('Freqeuncy (MHz)')
                            # # plt.xlabel('time (hour)')
                            # plt.xlabel('Yoko current (mA)')
                        #add
    
                            
                        if len(phase_list)>1:
                            Z=QD[:,1:len(phase_list)+1]
                            # Z2=QE[:,1:len(phase_list)+1]
                            X1=phase_list
                          
                            X=X1
                            Y=np.array([expt_pts[i]*2.3 for i in range(len(expt_pts))])
                            X,Y = np.meshgrid(X,Y)
                          
                            # # avrag1=np.mean(Z,axis=0)
                            # # avrag2=np.mean(Z2,axis=0)
                        
                            # # Xw,Yw = np.meshgrid(avrag1,expt_pts)
                            # # Z=Z-Xw
                            # # Xw,Yw = np.meshgrid(avrag2,expt_pts)
                            # # Z2=Z2-Xw
        
                        
                            # plt.figure(figsize=(13,10))
                            # plt.clf()
                            # # plt.subplot(211)
                            # plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
                            # Z_sq = Z #was a **2
                            # plt.pcolormesh(X,Y,Z_sq,vmin=np.min(Z_sq),vmax=np.max(Z_sq))
                            # plt.colorbar()
                            # plt.ylabel('Drive pulse length (ns)')
                            # # plt.xlabel('time (hour)')
                            # # plt.xlabel('dc offset')
                            
                            # # plt.subplot(212)
                            
                            # # Z2_sq = Z2
                                
                            # # plt.pcolormesh(X,Y,Z2_sq,vmin=np.min(Z2_sq),vmax=np.max(Z2_sq))
                            # # plt.colorbar()
                            # # plt.ylabel('Drive pulse sigma (ns)')
                            # # plt.xlabel('time (hour)')
                            # plt.xlabel('Drive phase')
                            # # plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
        
                            # plt.tight_layout()
                            # plt.show()
                            with plt.rc_context({
                                'font.size': 16,
                                'axes.titlesize': 18,
                                'axes.labelsize': 16,
                                'xtick.labelsize': 14,
                                'ytick.labelsize': 14,
                                'axes.linewidth': 2.0,
                                'lines.linewidth': 2.0
                            }):
                                plt.figure(figsize=(14, 11))  # Slightly larger for clarity
                                plt.clf()
        
                                plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s' %
                                          (frequency_list[p], int(power_list[e]), state[i]))
                                Z_sq = Z
                                pc = plt.pcolormesh(X, Y, Z_sq, vmin=np.min(Z_sq), vmax=np.max(Z_sq), shading='auto')
                                plt.colorbar(pc)
                                
                                plt.xlabel('Drive phase')
                                plt.ylabel('Drive pulse length (ns)')
                                
                                # Thicker border lines
                                ax = plt.gca()
                                ax.spines['top'].set_linewidth(2)
                                ax.spines['bottom'].set_linewidth(2)
                                ax.spines['left'].set_linewidth(2)
                                ax.spines['right'].set_linewidth(2)
                                ax.tick_params(width=2, length=6, direction='out')  # Thicker ticks
    
                                
                                plt.tight_layout()
                                plt.show()
                                
                                
                                date = time.localtime()
                                fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_time_rabi_CR.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                                fdir = os.path.split(fn)[0]
                                if not os.path.isdir(fdir):
                                    os.makedirs(fdir)
                                kwargs = dict()
                                plt.savefig(fn, **kwargs)
            
            
    
    
                                            
                        
            
            if len(frequency_list)>1:
                Z = QD[:, 1:len(frequency_list)+1]
                Z2 = QE[:, 1:len(frequency_list)+1]
                X1 = frequency_list
                
                X = X1
                Y = np.array([expt_pts[i] * 2.3 for i in range(len(expt_pts))])
                X, Y = np.meshgrid(X, Y)
                # plt.rcParams.update({
                #     'font.size': 16,           # Larger font
                #     'axes.titlesize': 18,      # Title font size
                #     'axes.labelsize': 16,      # Axis label font size
                #     'xtick.labelsize': 14,     # Tick font size
                #     'ytick.labelsize': 14,
                #     'axes.linewidth': 2.0,     # Thicker border lines
                #     'lines.linewidth': 2.0
                # })
                
                
                with plt.rc_context({
                    'font.size': 16,
                    'axes.titlesize': 18,
                    'axes.labelsize': 16,
                    'xtick.labelsize': 14,
                    'ytick.labelsize': 14,
                    'axes.linewidth': 2.0,
                    'lines.linewidth': 2.0
                }):
                    plt.figure(figsize=(14, 12))  # Slightly larger for two subplots
                    plt.clf()
                    
                    # First subplot
                    plt.subplot(211)
                    plt.title('Drive freq %.2f MHz, SD power %d, Fluxonium in %s' %
                              (frequency_list[p], int(power_list[e]), state[i]))
                    Z_sq = Z
                    pc1 = plt.pcolormesh(X, Y, Z_sq, vmin=np.min(Z_sq), vmax=np.max(Z_sq), shading='auto')
                    plt.colorbar(pc1)
                    plt.ylabel('Drive pulse length (ns)')
                    
                    ax1 = plt.gca()
                    for spine in ax1.spines.values():
                        spine.set_linewidth(2)
                    ax1.tick_params(width=2, length=6, direction='in')  # Thicker ticks
    
                    
                    # Second subplot
                    plt.subplot(212)
                    Z2_sq = Z2
                    pc2 = plt.pcolormesh(X, Y, Z2_sq, vmin=np.min(Z2_sq), vmax=np.max(Z2_sq), shading='auto')
                    plt.colorbar(pc2)
                    plt.ylabel('Drive pulse length (ns)')
                    plt.xlabel('Drive phase')
                    
                    ax2 = plt.gca()
                    for spine in ax2.spines.values():
                        spine.set_linewidth(2)
                    ax2.tick_params(width=2, length=6, direction='out')  # Thicker ticks
    
                    
                    plt.tight_layout()
                    plt.show()
                    
                    date = time.localtime()
                    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_time_rabi_CR_freq.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                    fdir = os.path.split(fn)[0]
                    if not os.path.isdir(fdir):
                        os.makedirs(fdir)
                    kwargs = dict()
                    plt.savefig(fn, **kwargs)

    elif plot_item == 'gain':
        if not single_shot_readout:
            for p in range(len(frequency_list)):
                QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                QE=np.zeros(ntps)
                for e in range(len(phase_list)):
                    # QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                    # QE=np.zeros(ntps)
                    for i in range(2):
                        # QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                        # QE=np.zeros(ntps)
                        for w in range(len(power_list)):
                            expt_cfg={
                                   "power":CR_power,
                                    "start":start, "step":max([1,(end-start)//ntps]),
                                    "expts":ntps, "reps": avg_times, "rounds":1,
                                    "reset_d":state[i],
                                    "ZZ_cancelation": ZZ_cancelation,
                                    "selective_darkening": selective_darkening,
                                    "DRAG_ramp":DRAG_ramp,
                                    "active_reset": active_reset,
                                    "pumping": pumping,
                                    "left_e": left_e,
                                    "check_fluxonium": check_fluxonium
                                   }
                            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
                            expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
                        
                            # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
                            # config['qubit_gain'] = config['pi_gain']
                            
                            config['relax_delay'] = relax_delay
                            config['f_ge'][1] = float(frequency_list[p])
                            # config['f_ge'][1] = 3802.67
    
                            config['sele_phase'] = phase_list[e]
                            config['power_t'] = int(power_list[w])
                            # config['qubit_ch'][1] = 2
                            
                            # config['f_ge'] =4510
                            print(config)
                                
                            # results_amp=[]
                            # results_angle=[]
                            results_I=[]
                            results_Q=[]
                            results_avgi = []
                            for length in tqdm(expt_pts):
                                config["pulse_length"]=length
                                config["drive_length"]=length+soccfg.us2cycles(0.5, gen_ch=config['qubit_ch'][0])
                            
                                rabi=LengthRabiProgram(soccfg, config)
                                avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
                                
                                if not check_fluxonium:
                                    angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                                    amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
                                    results_I.append(avgi[1][0])
                                    results_Q.append(avgq[1][0])
                                else:
                                    angle = np.angle(np.exp(1j*np.pi/2)*(avgi[0][1]+1j*avgq[0][1]), deg=True)
                                    amp = np.abs(np.exp(1j*1)*(avgi[0][1]+1j*avgq[0][1]))
                                    results_I.append(avgi[0][1])
                                    results_Q.append(avgq[0][1])
                            
                                # results_amp.append(amp)
                                # results_avgi.append(avgi[1][0])
                                # if angle<-100:
                                #     results_angle.append(angle+360)
                                # else:
                                # results_I.append(avgi[1][0])
                                # results_Q.append(avgq[1][0])
        
        
                                # results_angle.append(angle)
        
                                        
                            # results = results_angle
                            results = results_I
                            # amps.append(results_amp)
                            # phases.append(results_angle)
                            QD=np.column_stack([QD,results_Q])
                            QE=np.column_stack([QE,results_I])
                            plt.figure()
                            plt.subplot(111, title="Length Rabi, drive freq %.2f MHz, SD power %d, phase %.1f, state %s"%(frequency_list[p],int(power_list[w]),phase_list[e],state[i]), xlabel="Pulse length Sigma (ns)",)# ylabel="Phase (deg)")
                            plt.plot(soccfg.cycles2us(np.array(expt_pts))*1000,results,'o-')
                            #plt.ylim([150,180])
                            def fit_rabi(x, *p):
                                ofs, period, amplitude = p
                                est = ofs + amplitude * np.cos(2*np.pi*x /period)
                                return est
                        
                            ys = np.array(results)
                            
                            xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
                            params = [ ys.mean(),xs[-1], (ys.max()-ys.min())/2]
                            pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
                            plt.plot(xs, fit_rabi(xs, *pres), label='$\pi$ pulse: {:.2f} ns '.format(pres[1]/2))
                            print(pres)
                            plt.legend()
                        
                            date = time.localtime()
                            fn = os.path.join(r'C:\_Data', 'images/%s_time_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                            fdir = os.path.split(fn)[0]
                            if not os.path.isdir(fdir):
                                os.makedirs(fdir)
                            kwargs = dict()
                            plt.savefig(fn, **kwargs)
                            
                            QA = np.concatenate([expt_pts,results_I, results_Q])
                            fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
                            fdir = os.path.split(fn1)[0]
                            if not os.path.isdir(fdir):
                                os.makedirs(fdir)
                            kwargs = dict()
                            np.savetxt(fn1, QA)
                            
                            
                            
                            
                            
                            
                            # plt.figure(figsize=(13,7))
                            # plt.subplot(211) 
                            # plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
                            # plt.colorbar()
                            # plt.ylabel('Freqeuncy')
                            # # plt.xlabel('time (hour)')
                            # # plt.xlabel('dc offset')
                            
                            # plt.subplot(212)
                                
                            # plt.pcolormesh(X,Y,Z2)
                            # plt.colorbar()
                            # plt.ylabel('Freqeuncy (MHz)')
                            # # plt.xlabel('time (hour)')
                            # plt.xlabel('Yoko current (mA)')
                            
                            
                        if len(power_list)>1:
                            # Z=QD[:,1:len(phase_list)+1]
                            # Z2=QE[:,1:len(phase_list)+1]
                            # X1=phase_list
                          
                            # X=X1
                            # Y=np.array([expt_pts[i]*2.3 for i in range(len(expt_pts))])
                            # X,Y = np.meshgrid(X,Y)
                          
                            # # avrag1=np.mean(Z,axis=0)
                            # # avrag2=np.mean(Z2,axis=0)
                        
                            # # Xw,Yw = np.meshgrid(avrag1,expt_pts)
                            # # Z=Z-Xw
                            # # Xw,Yw = np.meshgrid(avrag2,expt_pts)
                            # # Z2=Z2-Xw
        
                        
                            # plt.figure(figsize=(13,10))
                            # plt.clf()
                            # plt.subplot(211)
                            # plt.title('Drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
                            # Z_sq = Z #was a **2
                            # plt.pcolormesh(X,Y,Z_sq,vmin=np.min(Z_sq),vmax=np.max(Z_sq))
                            # plt.colorbar()
                            # plt.ylabel('Drive pulse length (ns)')
                            # # plt.xlabel('time (hour)')
                            # # plt.xlabel('dc offset')
                            
                            # plt.subplot(212)
                            
                            # Z2_sq = Z2
                                
                            # plt.pcolormesh(X,Y,Z2_sq,vmin=np.min(Z2_sq),vmax=np.max(Z2_sq))
                            # plt.colorbar()
                            # plt.ylabel('Drive pulse sigma (ns)')
                            # # plt.xlabel('time (hour)')
                            # plt.xlabel('Drive phase')
                            # # plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
        
                            # plt.tight_layout()
                            # plt.show()
                            
                            Z = QD[:, 1:len(power_list)+1]
                            Z2 = QE[:, 1:len(power_list)+1]
                            X1 = power_list
                            
                            X = X1
                            Y = np.array([expt_pts[i] * 2.3 for i in range(len(expt_pts))])
                            X, Y = np.meshgrid(X, Y)
                            # plt.rcParams.update({
                            #     'font.size': 16,           # Larger font
                            #     'axes.titlesize': 18,      # Title font size
                            #     'axes.labelsize': 16,      # Axis label font size
                            #     'xtick.labelsize': 14,     # Tick font size
                            #     'ytick.labelsize': 14,
                            #     'axes.linewidth': 2.0,     # Thicker border lines
                            #     'lines.linewidth': 2.0
                            # })
                            
                            
                            with plt.rc_context({
                                'font.size': 16,
                                'axes.titlesize': 18,
                                'axes.labelsize': 16,
                                'xtick.labelsize': 14,
                                'ytick.labelsize': 14,
                                'axes.linewidth': 2.0,
                                'lines.linewidth': 2.0
                            }):
                                plt.figure(figsize=(14, 12))  # Slightly larger for two subplots
                                plt.clf()
                                
                                # First subplot
                                plt.subplot(211)
                                plt.title('Drive freq %.2f MHz, SD phase %.1f, Fluxonium in %s' %
                                          (frequency_list[p], phase_list[e], state[i]))
                                Z_sq = Z
                                pc1 = plt.pcolormesh(X, Y, Z_sq, vmin=np.min(Z_sq), vmax=np.max(Z_sq), shading='auto')
                                plt.colorbar(pc1)
                                plt.ylabel('Drive pulse length (ns)')
                                
                                ax1 = plt.gca()
                                for spine in ax1.spines.values():
                                    spine.set_linewidth(2)
                                ax1.tick_params(width=2, length=6, direction='in')  # Thicker ticks
    
                                
                                # Second subplot
                                plt.subplot(212)
                                Z2_sq = Z2
                                pc2 = plt.pcolormesh(X, Y, Z2_sq, vmin=np.min(Z2_sq), vmax=np.max(Z2_sq), shading='auto')
                                plt.colorbar(pc2)
                                plt.ylabel('Drive pulse length (ns)')
                                plt.xlabel('SD Drive gain')
                                
                                ax2 = plt.gca()
                                for spine in ax2.spines.values():
                                    spine.set_linewidth(2)
                                ax2.tick_params(width=2, length=6, direction='out')  # Thicker ticks
    
                                
                                plt.tight_layout()
                                plt.show()
                                
                                date = time.localtime()
                                fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_time_rabi_CR.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                                fdir = os.path.split(fn)[0]
                                if not os.path.isdir(fdir):
                                    os.makedirs(fdir)
                                kwargs = dict()
                                plt.savefig(fn, **kwargs)
                                
            if len(frequency_list)>1:
                Z = QD[:, 1:len(frequency_list)+1]
                Z2 = QE[:, 1:len(frequency_list)+1]
                X1 = frequency_list
                
                X = X1
                Y = np.array([expt_pts[i] * 2.3 for i in range(len(expt_pts))])
                X, Y = np.meshgrid(X, Y)
                # plt.rcParams.update({
                #     'font.size': 16,           # Larger font
                #     'axes.titlesize': 18,      # Title font size
                #     'axes.labelsize': 16,      # Axis label font size
                #     'xtick.labelsize': 14,     # Tick font size
                #     'ytick.labelsize': 14,
                #     'axes.linewidth': 2.0,     # Thicker border lines
                #     'lines.linewidth': 2.0
                # })
                
                
                with plt.rc_context({
                    'font.size': 16,
                    'axes.titlesize': 18,
                    'axes.labelsize': 16,
                    'xtick.labelsize': 14,
                    'ytick.labelsize': 14,
                    'axes.linewidth': 2.0,
                    'lines.linewidth': 2.0
                }):
                    plt.figure(figsize=(14, 12))  # Slightly larger for two subplots
                    plt.clf()
                    
                    # First subplot
                    plt.subplot(211)
                    plt.title('Drive freq %.2f MHz, SD phase %.2f, Fluxonium in %s' %
                              (frequency_list[p], phase_list[e], state[i]))
                    Z_sq = Z
                    pc1 = plt.pcolormesh(X, Y, Z_sq, vmin=np.min(Z_sq), vmax=np.max(Z_sq), shading='auto')
                    plt.colorbar(pc1)
                    plt.ylabel('Drive pulse length (ns)')
                    
                    ax1 = plt.gca()
                    for spine in ax1.spines.values():
                        spine.set_linewidth(2)
                    ax1.tick_params(width=2, length=6, direction='in')  # Thicker ticks
    
                    
                    # Second subplot
                    plt.subplot(212)
                    Z2_sq = Z2
                    pc2 = plt.pcolormesh(X, Y, Z2_sq, vmin=np.min(Z2_sq), vmax=np.max(Z2_sq), shading='auto')
                    plt.colorbar(pc2)
                    plt.ylabel('Drive pulse length (ns)')
                    plt.xlabel('Drive phase')
                    
                    ax2 = plt.gca()
                    for spine in ax2.spines.values():
                        spine.set_linewidth(2)
                    ax2.tick_params(width=2, length=6, direction='out')  # Thicker ticks
    
                    
                    plt.tight_layout()
                    plt.show()
                    
                    date = time.localtime()
                    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_time_rabi_CR_freq.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                    fdir = os.path.split(fn)[0]
                    if not os.path.isdir(fdir):
                        os.makedirs(fdir)
                    kwargs = dict()
                    plt.savefig(fn, **kwargs)
            
        elif single_shot_readout:
            for p in range(len(frequency_list)):
                #QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                #QE=np.zeros(ntps)
        
                for e in range(len(phase_list)):
                    # QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                    # QE=np.zeros(ntps)
                    for i in range(2):
                        QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                        QE=np.zeros(ntps)
        
                        for w in range(len(power_list)):
        
                            expt_cfg={
                                   "power":CR_power,
                                    "start":start, "step":max([1,(end-start)//ntps]),
                                    "expts":ntps, "reps": avg_times, "rounds":1,
                                    "reset_d":state[i],
                                    "ZZ_cancelation": ZZ_cancelation,
                                    "selective_darkening": selective_darkening,
                                    "DRAG_ramp":DRAG_ramp,
                                    "active_reset": active_reset,
                                    "pumping": pumping,
                                    "left_e": left_e,
                                    "check_fluxonium": check_fluxonium
                                   }
                            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
                            expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
                        
                            # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
                            # config['qubit_gain'] = config['pi_gain']
                            
                            config['relax_delay'] = relax_delay
                            config['f_ge'][1] = float(frequency_list[p])
                            # config['f_ge'][1] = 3802.67
    
                            config['sele_phase'] = phase_list[e]
                            config['power_t'] = int(power_list[w])
                            # config['qubit_ch'][1] = 2
                            
                            # config['f_ge'] =4510
                            print(config)
                                
                            # results_amp=[]
                            # results_angle=[]
                            results_pop = []
                            for length in tqdm(expt_pts):
                                config["pulse_length"]=length
                                config["drive_length"]=length+soccfg.us2cycles(0.5, gen_ch=config['qubit_ch'][0])
                            
                                rabi=LengthRabiProgram(soccfg, config)
                                avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False, threshold=[config['threshold'],config['threshold_trans']],angle=[0,0])
                                
                                if not check_fluxonium:
                                    angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                                    amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
                                
                                    results_pop.append(avgi[1][0])
                                else:
                                    angle = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
                                    amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
                                    
                                    results_pop.append(avgi[0][1])
            
                                        
                            # results = results_angle
                            results = results_pop
                            # amps.append(results_amp)
                            # phases.append(results_angle)
                            # QD=results_pop
                            QD=np.column_stack([QD,results_pop])
    
                            plt.figure()
                            plt.subplot(111, title="Length Rabi, drive freq %.2f MHz, SD power %d, phase %.1f, state %s"%(frequency_list[p],int(power_list[w]),phase_list[e],state[i]), xlabel="Pulse length Sigma (ns)",)# ylabel="Phase (deg)")
                            plt.plot(soccfg.cycles2us(np.array(expt_pts))*1000,results,'o-')
                            #plt.ylim([150,180])
                            def fit_rabi(x, *p):
                                ofs, period, amplitude = p
                                est = ofs + amplitude * np.cos(2*np.pi*x /period)
                                return est
                        
                            ys = np.array(results)
                            xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
                            params = [ ys.mean(),xs[-1], (ys.max()-ys.min())/2]
                            pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
                            plt.plot(xs, fit_rabi(xs, *pres), label='$\pi$ pulse: {:.2f} ns '.format(pres[1]/2))
                            print(pres)
                            plt.legend()
                        
                            date = time.localtime()
                            fn = os.path.join(r'C:\_Data', 'images/%s_time_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                            fdir = os.path.split(fn)[0]
                            if not os.path.isdir(fdir):
                                os.makedirs(fdir)
                            kwargs = dict()
                            plt.savefig(fn, **kwargs)
                            
                            QA = np.concatenate([expt_pts,ys])
                            fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
                            fdir = os.path.split(fn1)[0]
                            if not os.path.isdir(fdir):
                                os.makedirs(fdir)
                            kwargs = dict()
                            np.savetxt(fn1, QA)
                            
                            
                            
                            #added by Tanvir
                            if vary_freq_and_check_contrast:
                                list_to_vary = frequency_list[p]
                            
                                ys = np.array(results)
                                ys_sorted = np.sort(ys)  # ascending order
                            
                                # Take average of 10 largest and 10 smallest
                                top10_mean = ys_sorted[-10:].mean()
                                bottom10_mean = ys_sorted[:10].mean()
                            
                                contrast_val = top10_mean - bottom10_mean
                            
                                if state[i] == 'g':
                                    contrast_g.append((list_to_vary, contrast_val))
                                    print("\ncontrast_val_g:", contrast_val, "\n")
                            
                                elif state[i] == 'e':
                                    contrast_e.append((list_to_vary, contrast_val))
                                    print("\ncontrast_val_e:", contrast_val, "\n")
                            
                            # plt.figure(figsize=(13,7))
                            # plt.subplot(211) 
                            # plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
                            # plt.colorbar()
                            # plt.ylabel('Freqeuncy')
                            # # plt.xlabel('time (hour)')
                            # # plt.xlabel('dc offset')
                            
                            # plt.subplot(212)
                                
                            # plt.pcolormesh(X,Y,Z2)
                            # plt.colorbar()
                            # plt.ylabel('Freqeuncy (MHz)')
                            # # plt.xlabel('time (hour)')
                            # plt.xlabel('Yoko current (mA)')
                        #add
    
                            
                        if len(power_list)>1:
                            Z=QD[:,1:len(power_list)+1]
                            # Z2=QE[:,1:len(phase_list)+1]
                            X1=power_list
                          
                            X=X1
                            Y=np.array([expt_pts[i]*2.3 for i in range(len(expt_pts))])
                            X,Y = np.meshgrid(X,Y)
                          
                            # # avrag1=np.mean(Z,axis=0)
                            # # avrag2=np.mean(Z2,axis=0)
                        
                            # # Xw,Yw = np.meshgrid(avrag1,expt_pts)
                            # # Z=Z-Xw
                            # # Xw,Yw = np.meshgrid(avrag2,expt_pts)
                            # # Z2=Z2-Xw
        
                        
                            # plt.figure(figsize=(13,10))
                            # plt.clf()
                            # # plt.subplot(211)
                            # plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
                            # Z_sq = Z #was a **2
                            # plt.pcolormesh(X,Y,Z_sq,vmin=np.min(Z_sq),vmax=np.max(Z_sq))
                            # plt.colorbar()
                            # plt.ylabel('Drive pulse length (ns)')
                            # # plt.xlabel('time (hour)')
                            # # plt.xlabel('dc offset')
                            
                            # # plt.subplot(212)
                            
                            # # Z2_sq = Z2
                                
                            # # plt.pcolormesh(X,Y,Z2_sq,vmin=np.min(Z2_sq),vmax=np.max(Z2_sq))
                            # # plt.colorbar()
                            # # plt.ylabel('Drive pulse sigma (ns)')
                            # # plt.xlabel('time (hour)')
                            # plt.xlabel('Drive phase')
                            # # plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
        
                            # plt.tight_layout()
                            # plt.show()
                            with plt.rc_context({
                                'font.size': 16,
                                'axes.titlesize': 18,
                                'axes.labelsize': 16,
                                'xtick.labelsize': 14,
                                'ytick.labelsize': 14,
                                'axes.linewidth': 2.0,
                                'lines.linewidth': 2.0
                            }):
                                plt.figure(figsize=(14, 11))  # Slightly larger for clarity
                                plt.clf()
        
                                plt.title('drive freq %.2f MHz, SD phase %.1f, Fluxonium in %s' %
                                          (frequency_list[p], phase_list[e], state[i]))
                                Z_sq = Z
                                pc = plt.pcolormesh(X, Y, Z_sq, vmin=np.min(Z_sq), vmax=np.max(Z_sq), shading='auto')
                                plt.colorbar(pc)
                                
                                plt.xlabel('SD Drive gain')
                                plt.ylabel('Drive pulse length (ns)')
                                
                                # Thicker border lines
                                ax = plt.gca()
                                ax.spines['top'].set_linewidth(2)
                                ax.spines['bottom'].set_linewidth(2)
                                ax.spines['left'].set_linewidth(2)
                                ax.spines['right'].set_linewidth(2)
                                ax.tick_params(width=2, length=6, direction='out')  # Thicker ticks
    
                                
                                plt.tight_layout()
                                plt.show()
                                
                                
                                date = time.localtime()
                                fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_time_rabi_CR.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                                fdir = os.path.split(fn)[0]
                                if not os.path.isdir(fdir):
                                    os.makedirs(fdir)
                                kwargs = dict()
                                plt.savefig(fn, **kwargs)
            
            
    
    
                                            
                        
            
            if len(frequency_list)>1:
                Z = QD[:, 1:len(frequency_list)+1]
                Z2 = QE[:, 1:len(frequency_list)+1]
                X1 = frequency_list
                
                X = X1
                Y = np.array([expt_pts[i] * 2.3 for i in range(len(expt_pts))])
                X, Y = np.meshgrid(X, Y)
                # plt.rcParams.update({
                #     'font.size': 16,           # Larger font
                #     'axes.titlesize': 18,      # Title font size
                #     'axes.labelsize': 16,      # Axis label font size
                #     'xtick.labelsize': 14,     # Tick font size
                #     'ytick.labelsize': 14,
                #     'axes.linewidth': 2.0,     # Thicker border lines
                #     'lines.linewidth': 2.0
                # })
                
                
                with plt.rc_context({
                    'font.size': 16,
                    'axes.titlesize': 18,
                    'axes.labelsize': 16,
                    'xtick.labelsize': 14,
                    'ytick.labelsize': 14,
                    'axes.linewidth': 2.0,
                    'lines.linewidth': 2.0
                }):
                    plt.figure(figsize=(14, 12))  # Slightly larger for two subplots
                    plt.clf()
                    
                    # First subplot
                    plt.subplot(211)
                    plt.title('Drive freq %.2f MHz, SD phase %.1f, Fluxonium in %s' %
                              (frequency_list[p], phase_list[e], state[i]))
                    Z_sq = Z
                    pc1 = plt.pcolormesh(X, Y, Z_sq, vmin=np.min(Z_sq), vmax=np.max(Z_sq), shading='auto')
                    plt.colorbar(pc1)
                    plt.ylabel('Drive pulse length (ns)')
                    
                    ax1 = plt.gca()
                    for spine in ax1.spines.values():
                        spine.set_linewidth(2)
                    ax1.tick_params(width=2, length=6, direction='in')  # Thicker ticks
    
                    
                    # Second subplot
                    plt.subplot(212)
                    Z2_sq = Z2
                    pc2 = plt.pcolormesh(X, Y, Z2_sq, vmin=np.min(Z2_sq), vmax=np.max(Z2_sq), shading='auto')
                    plt.colorbar(pc2)
                    plt.ylabel('Drive pulse length (ns)')
                    plt.xlabel('Drive phase')
                    
                    ax2 = plt.gca()
                    for spine in ax2.spines.values():
                        spine.set_linewidth(2)
                    ax2.tick_params(width=2, length=6, direction='out')  # Thicker ticks
    
                    
                    plt.tight_layout()
                    plt.show()
                    
                    date = time.localtime()
                    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_time_rabi_CR_freq.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                    fdir = os.path.split(fn)[0]
                    if not os.path.isdir(fdir):
                        os.makedirs(fdir)
                    kwargs = dict()
                    plt.savefig(fn, **kwargs)



    # if vary_freq_and_check_contrast:   
    #     contrast_g = np.array(contrast_g)  # shape (N,2): column 0 = freq, column 1 = contrast
    #     contrast_e = np.array(contrast_e)
    #     plt.figure()
    #     plt.plot(contrast_g[:,0], contrast_g[:,1], 'o-', label='g')
    #     plt.plot(contrast_e[:,0], contrast_e[:,1], 'o-', label='e')
    #     plt.xlabel("Drive Frequency (MHz)")
    #     plt.ylabel("Contrast (max-min)")
    #     plt.legend()
    #     plt.show()
# #%% Time Rabi for CR effect with selective darkening and ZZ cancelation separate CR and fluxonium
# if 1: #time rabi
#     class LengthRabiProgram(qk.AveragerProgram):
#          def initialize(self):
#              cfg=self.cfg
#              self.r_thresh = 6
            
#              self.regwi(0,self.r_thresh,cfg["reset_threshold"])
             
#              self.qf_rp=self.ch_page(self.cfg["qubit_ch"][0])     # get register page for qubit_ch  
#              # self.qt_rp=self.ch_page(self.cfg["qubit_ch"][1])     # get register page for qubit_ch  

#              # self.rt_length=self.sreg(cfg["qubit_ch"][0], "length")   # get gain register for qubit_ch    
#              # self.rt_length2 = 4   
#              # self.safe_regwi(self.qf_rp, self.rt_length2, cfg['start']) 
             
#              self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
#              # self.declare_gen(ch=cfg["ro_ch"][1], nqz=cfg['ro_ch_nqz'][1]) #Readout
#              self.declare_gen(ch=cfg["qubit_ch"][0], nqz=cfg['qubit_ch_nqz'][0])
#              self.declare_gen(ch=cfg["qubit_ch"][1], nqz=cfg['qubit_ch_nqz'][1])
#              self.declare_gen(ch=cfg["fluxonium_stark_ch"], nqz=cfg["fluxonium_stark_ch_nqz"]) #Qubit
#              self.declare_gen(ch=cfg["trans_stark_ch"], nqz=cfg["trans_stark_ch_nqz"]) #Qubit
#              self.declare_gen(ch=cfg["CR_drive_ch"], nqz=cfg["CR_drive_nqz"]) #Qubit
             
             
             
#              for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
#                  self.declare_readout(ch=ch, length=cfg["ro_length"][ch],
#                                       freq=cfg["f_res"][ch], gen_ch=cfg["ro_ch"])
             
#              f_res_f=self.freq2reg(cfg["f_res"][0], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
#              f_res_t=self.freq2reg(cfg["f_res"][1], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
    
#              f_ge_f=self.freq2reg(cfg["f_ge"][0], gen_ch=cfg["qubit_ch"][0])
#              f_ge_t=self.freq2reg(cfg["f_ge"][1], gen_ch=cfg["qubit_ch"][1])
#              sele_phase = self.deg2reg(cfg['sele_phase'],gen_ch=cfg['qubit_ch'][1])
#              self.f_drive=self.freq2reg(cfg["drive_freq"], gen_ch=cfg["trans_stark_ch"])
#              self.t_drive_phase=self.deg2reg(cfg['drive_phase_trans'],gen_ch=cfg['trans_stark_ch'])
#              self.f_drive_phase=self.deg2reg(cfg['drive_phase_fluxonium'],gen_ch=cfg['fluxonium_stark_ch'])
#              # print(f_ge_t)
    
#              self.reset_d = cfg['reset_d']
    
#             # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
#             # self.pi2_pulse = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
#             #                          waveform="qubit")
#             # self.set_pulse_registers(**self.pi2_pulse)
#              # add qubit and readout pulses to respective channels
#              if cfg['pulse_type'] == 'gaussian':
#                   # self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit1", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4)
#                   # self.trans_probe = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_t, phase=0, gain=cfg["power"], 
#                   #                          waveform="qubit1")
#                   # self.set_pulse_registers(**self.trans_probe)
                  
#                   self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4)
#                   self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
#                                            waveform="qubit2")
#                   self.set_pulse_registers(**self.flux_pi)
                  
#                   # self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4)
#                   # self.selective_d = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
#                   #                          waveform="qubit3")
#                   # self.set_pulse_registers(**self.selective_d)
#              # elif cfg['pulse_type'] == 'square':
#              #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
#              #                          length=cfg['sigma']*4)
                
#              #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
#              #                          length=cfg['sigma']*4)
#              elif cfg['pulse_type'] == 'drag':
#                   # self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit1", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4,
#                   #               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
#                   # self.trans_probe = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_t, phase=0, gain=cfg["power"], 
#                   #                          waveform="qubit1")
#                   # self.set_pulse_registers(**self.trans_probe)
                  
#                   self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4,
#                                 delta=cfg['delta'][0],alpha=cfg['alpha'][0])
#                   self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
#                                            waveform="qubit2")
#                   self.set_pulse_registers(**self.flux_pi)
                  
#                   # self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit3", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4,
#                   #               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
#                   # self.selective_d = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
#                   #                          waveform="qubit3")
#                   # self.set_pulse_registers(**self.selective_d)
#                   # print(self.selective_d)
                
#              self.add_gauss(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4)
#              self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='flat_top', 
#                                      phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
#                                      gain=cfg["power"], 
#                                      length=cfg['pulse_length'],
#                                      waveform='qubit')
#              self.set_pulse_registers(**self.trans_probe)     
             
#              self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4)
#              self.selective_d = dict(ch=cfg["qubit_ch"][1], style="flat_top", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
#                                      length=cfg['pulse_length'],
#                                      waveform="qubit3")
#              self.set_pulse_registers(**self.selective_d)
        
#              self.flux_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_f, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
#                                       length=cfg["ro_length"][0])
#              self.set_pulse_registers(**self.flux_readout)
             
#              self.trans_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_t, phase=cfg["ro_phase"][1], gain=cfg["ro_gain"][1], 
#                                       length=cfg["ro_length"][1])
#              self.set_pulse_registers(**self.trans_readout)
             
#              self.stark_transmon = dict(ch=cfg["trans_stark_ch"], style="const", freq=self.f_drive, phase=self.t_drive_phase, gain=cfg["drive_amp_trans"], 
#                                       length=cfg["drive_length"])
#                                      # length=self.r_wait2) #???
#              self.set_pulse_registers(**self.stark_transmon)
            
#              self.stark_fluxonium = dict(ch=cfg["fluxonium_stark_ch"], style="const", freq=self.f_drive, phase=self.f_drive_phase, gain=cfg["drive_amp_fluxonium"], 
#                                       length=cfg["drive_length"])
#                                      # length=self.r_wait2) #???
#              self.set_pulse_registers(**self.stark_fluxonium)
         
             
#          #         self.set_pulse_registers(ch=cfg["cool_ch"], style="const", freq=0, phase=0, gain=cfg["cool_gain"], 
#          #                                  length=cfg["cool_length"])
             
#              self.sync_all(self.us2cycles(500))
             
#              # print('yes')

            
#          def body(self):
#             self.sync_all() # align channels and wait 50ns
#             self.set_pulse_registers(**self.flux_readout)
#             self.measure(pulse_ch=self.cfg["ro_ch"], 
#                   adcs=[0],
#                   wait = True,
#                   adc_trig_offset=self.cfg["adc_trig_offset"])
            
#             self.wait_all(200) # pause until 200 clocks past the end of the readout window
#             self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            
#             self.read(0,0,"lower",2)
#             self.read(0,0,"upper",3)
#             if self.reset_d == 'e':
#                 self.condj(0,2,'<',self.r_thresh,'after_reset')
#             elif self.reset_d == 'g':
#                 self.condj(0,2,'>',self.r_thresh,'after_reset')
#             self.set_pulse_registers(**self.flux_pi)
#             self.pulse(ch=self.cfg["qubit_ch"][0])
#             self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
#             self.label('after_reset')
#             self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
#             for _ in range(1):
#                 self.pulse(ch=self.cfg["trans_stark_ch"])
#                 self.pulse(ch=self.cfg["fluxonium_stark_ch"])
#                 self.set_pulse_registers(**self.trans_probe)
#                 # self.set_pulse_registers(**self.selective_d)
#                 # self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', 0)
#                 self.pulse(ch=self.cfg["CR_drive_ch"],t=self.us2cycles(0.1))  #play probe pulse
#                 self.set_pulse_registers(**self.selective_d)
#                 self.pulse(ch=self.cfg["qubit_ch"][1],t=self.us2cycles(0.1))  #play probe pulse
#                 # self.pulse(ch=self.cfg["qubit_ch"])
#             self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
         
#              #trigger measurement, play measurement pulse, wait for qubit to relax
#             self.set_pulse_registers(**self.trans_readout)
#             self.measure(pulse_ch=self.cfg["ro_ch"], 
#                   adcs=[1],
#                  #  pins = [0,1,2,3],
#                   adc_trig_offset=self.cfg["adc_trig_offset"],
#                   wait=True,
#                   syncdelay=self.us2cycles(self.cfg["relax_delay"]))
         
#          # def update(self):
#          #     self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', self.cfg["step"]) # update gain of the Gaussian pi pulse

    
#     start = soccfg.us2cycles(0.01, gen_ch=hw_cfg['qubit_ch'][0])
#     # end = soccfg.us2cycles(0.3, gen_ch=hw_cfg['qubit_ch'][0])
#     end = soccfg.us2cycles(4, gen_ch=hw_cfg['qubit_ch'][0])

#     ntps = 200
#     # ntps = 43

#     state = ['g','e']
#     # state = ['g']
    
#     freq_range = 0
#     freq_pts = 1
#     phase_range = 180
#     phase_pts = 37
    
#     single_shot_readout = True

    
#     # qubit_cfg['f_ge'][1] = 5240.82
    
#     frequency_list = np.linspace(qubit_cfg['f_ge'][1]-freq_range,qubit_cfg['f_ge'][1]+freq_range,freq_pts)
#     # phase_list = np.linspace(-phase_range,phase_range,phase_pts)
#     phase_list = np.linspace(142,146,5)

#     # power_list = np.linspace(19608,30000,1)
#     # power_list = np.linspace(3820,3840,1)
#     # power_list = np.linspace(int(20000),int(29500),21)
#     power_list = np.linspace(6000,int(6800),9)
#     CR_power = 8000
    
#     rep_times = 300



#     # amps = []
#     # phases = []
#     # for i in range(2):
#     if not single_shot_readout:
#         for p in range(len(frequency_list)):
#             for e in range(len(power_list)):
#                 # QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
#                 # QE=np.zeros(ntps)
#                 for i in range(2):
#                     QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
#                     QE=np.zeros(ntps)
    
#                     for w in range(len(phase_list)):
    
#                         expt_cfg={
#                                "power":int(CR_power),
#                                 "start":start, "step":max([1,(end-start)//ntps]),
#                                 "expts":ntps, "reps": rep_times, "rounds":1,
#                                 "reset_d":state[i],
#                                }
#                         config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
#                         expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
                    
#                         # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
#                         # config['qubit_gain'] = config['pi_gain']
                        
#                         config['relax_delay'] = 300
#                         config['f_ge'][1] = float(frequency_list[p])
#                         config['sele_phase'] = phase_list[w]
#                         config['power_t'] = int(power_list[e])
#                         # config['qubit_ch'][1] = 2
                        
#                         # config['f_ge'] =4510
#                         print(config)
                            
#                         # results_amp=[]
#                         # results_angle=[]
#                         results_I=[]
#                         results_Q=[]
#                         results_avgi = []
#                         for length in tqdm(expt_pts):
#                             config["pulse_length"]=length
#                             config["drive_length"]=length+soccfg.us2cycles(0.5, gen_ch=config['qubit_ch'][0])
                        
#                             rabi=LengthRabiProgram(soccfg, config)
#                             avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
#                             angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
#                             amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
                        
#                             results_amp.append(amp)
#                             results_avgi.append(avgi[1][0])
#                             # if angle<-100:
#                             #     results_angle.append(angle+360)
#                             # else:
#                             results_I.append(avgi[1][0])
#                             results_Q.append(avgq[1][0])
    
    
#                             results_angle.append(angle)
    
                                    
#                         # results = results_angle
#                         results = results_avgi
#                         # amps.append(results_amp)
#                         # phases.append(results_angle)
#                         QD=np.column_stack([QD,results_Q])
#                         QE=np.column_stack([QE,results_I])
#                         plt.figure()
#                         plt.subplot(111, title="Length Rabi, drive freq %.2f MHz, SD power %d, phase %.1f, state %s"%(frequency_list[p],int(power_list[e]),phase_list[w],state[i]), xlabel="Pulse length Sigma (ns)",)# ylabel="Phase (deg)")
#                         plt.plot(soccfg.cycles2us(np.array(expt_pts))*1000,results,'o-')
#                         #plt.ylim([150,180])
#                         def fit_rabi(x, *p):
#                             ofs, period, amplitude = p
#                             est = ofs + amplitude * np.cos(2*np.pi*x /period)
#                             return est
                    
#                         ys = np.array(results)
#                         xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
#                         params = [ ys.mean(),xs[-1], (ys.max()-ys.min())/2]
#                         pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
#                         plt.plot(xs, fit_rabi(xs, *pres), label='sigma={:.10g} ns '.format(pres[1]/2))
#                         print(pres)
#                         plt.legend()
                    
#                         date = time.localtime()
#                         fn = os.path.join(r'C:\_Data', 'images/%s_time_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
#                         fdir = os.path.split(fn)[0]
#                         if not os.path.isdir(fdir):
#                             os.makedirs(fdir)
#                         kwargs = dict()
#                         plt.savefig(fn, **kwargs)
                        
#                         QA = np.concatenate([expt_pts,results_amp, results_angle])
#                         fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
#                         fdir = os.path.split(fn1)[0]
#                         if not os.path.isdir(fdir):
#                             os.makedirs(fdir)
#                         kwargs = dict()
#                         np.savetxt(fn1, QA)
                        
#                         # plt.figure(figsize=(13,7))
#                         # plt.subplot(211) 
#                         # plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
#                         # plt.colorbar()
#                         # plt.ylabel('Freqeuncy')
#                         # # plt.xlabel('time (hour)')
#                         # # plt.xlabel('dc offset')
                        
#                         # plt.subplot(212)
                            
#                         # plt.pcolormesh(X,Y,Z2)
#                         # plt.colorbar()
#                         # plt.ylabel('Freqeuncy (MHz)')
#                         # # plt.xlabel('time (hour)')
#                         # plt.xlabel('Yoko current (mA)')
                        
                        
#                     if len(phase_list)>1:
#                         Z=QD[:,1:len(phase_list)+1]
#                         Z2=QE[:,1:len(phase_list)+1]
#                         X1=phase_list
                      
#                         X=X1
#                         Y=np.array([expt_pts[i]*2.3 for i in range(len(expt_pts))])
#                         X,Y = np.meshgrid(X,Y)
                      
#                         # avrag1=np.mean(Z,axis=0)
#                         # avrag2=np.mean(Z2,axis=0)
                    
#                         # Xw,Yw = np.meshgrid(avrag1,expt_pts)
#                         # Z=Z-Xw
#                         # Xw,Yw = np.meshgrid(avrag2,expt_pts)
#                         # Z2=Z2-Xw
    
                    
#                         plt.figure(figsize=(13,10))
#                         plt.clf()
#                         plt.subplot(211)
#                         plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
#                         Z_sq = Z #was a **2
#                         plt.pcolormesh(X,Y,Z_sq,vmin=np.min(Z_sq),vmax=np.max(Z_sq))
#                         plt.colorbar()
#                         plt.ylabel('Drive pulse sigma (ns)')
#                         # plt.xlabel('time (hour)')
#                         # plt.xlabel('dc offset')
                        
#                         plt.subplot(212)
                        
#                         Z2_sq = Z2
                            
#                         plt.pcolormesh(X,Y,Z2_sq,vmin=np.min(Z2_sq),vmax=np.max(Z2_sq))
#                         plt.colorbar()
#                         plt.ylabel('Drive pulse sigma (ns)')
#                         # plt.xlabel('time (hour)')
#                         plt.xlabel('Drive phase')
#                         # plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
    
#                         plt.tight_layout()
#                         plt.show()
#                         date = time.localtime()
#                         fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
#                         fdir = os.path.split(fn)[0]
#                         if not os.path.isdir(fdir):
#                             os.makedirs(fdir)
#                         kwargs = dict()
#                         plt.savefig(fn, **kwargs)
        
#     elif single_shot_readout:
#         for p in range(len(frequency_list)):
#             for e in range(len(power_list)):
#                 # QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
#                 # QE=np.zeros(ntps)
#                 for i in range(2):
#                     QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
#                     QE=np.zeros(ntps)
    
#                     for w in range(len(phase_list)):
    
#                         expt_cfg={
#                                "power":int(CR_power),
#                                 "start":start, "step":max([1,(end-start)//ntps]),
#                                 "expts":ntps, "reps": rep_times, "rounds":1,
#                                 "reset_d":state[i],
#                                }
#                         config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
#                         expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
                    
#                         # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
#                         # config['qubit_gain'] = config['pi_gain']
                        
#                         config['relax_delay'] = 300
#                         config['f_ge'][1] = float(frequency_list[p])
#                         config['sele_phase'] = phase_list[w]
#                         config['power_t'] = int(power_list[e])
#                         # config['qubit_ch'][1] = 2
                        
#                         # config['f_ge'] =4510
#                         print(config)
                            
#                         # results_amp=[]
#                         # results_angle=[]
#                         results_pop = []
#                         for length in tqdm(expt_pts):
#                             config["pulse_length"]=length
#                             config["drive_length"]=length+soccfg.us2cycles(0.5, gen_ch=config['qubit_ch'][0])
                        
#                             rabi=LengthRabiProgram(soccfg, config)
#                             avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False, threshold=[config['threshold'],config['threshold_trans']],angle=[0,0])
#                             angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
#                             amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
                        
#                             results_pop.append(avgi[1][0])
        
                                    
#                         # results = results_angle
#                         results = results_pop
#                         # amps.append(results_amp)
#                         # phases.append(results_angle)
#                         # QD=results_pop
#                         QD=np.column_stack([QD,results_pop])

#                         plt.figure()
#                         plt.subplot(111, title="Length Rabi, drive freq %.2f MHz, SD power %d, phase %.1f, state %s"%(frequency_list[p],int(power_list[e]),phase_list[w],state[i]), xlabel="Pulse length Sigma (ns)",)# ylabel="Phase (deg)")
#                         plt.plot(soccfg.cycles2us(np.array(expt_pts))*1000,results,'o-')
#                         #plt.ylim([150,180])
#                         def fit_rabi(x, *p):
#                             ofs, period, amplitude = p
#                             est = ofs + amplitude * np.cos(2*np.pi*x /period)
#                             return est
                    
#                         ys = np.array(results)
#                         xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
#                         params = [ ys.mean(),xs[-1], (ys.max()-ys.min())/2]
#                         pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
#                         plt.plot(xs, fit_rabi(xs, *pres), label='sigma={:.10g} ns '.format(pres[1]/2))
#                         print(pres)
#                         plt.legend()
                    
#                         date = time.localtime()
#                         fn = os.path.join(r'C:\_Data', 'images/%s_time_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
#                         fdir = os.path.split(fn)[0]
#                         if not os.path.isdir(fdir):
#                             os.makedirs(fdir)
#                         kwargs = dict()
#                         plt.savefig(fn, **kwargs)
                        
#                         QA = np.concatenate([expt_pts,ys])
#                         fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
#                         fdir = os.path.split(fn1)[0]
#                         if not os.path.isdir(fdir):
#                             os.makedirs(fdir)
#                         kwargs = dict()
#                         np.savetxt(fn1, QA)
                        
#                         # plt.figure(figsize=(13,7))
#                         # plt.subplot(211) 
#                         # plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
#                         # plt.colorbar()
#                         # plt.ylabel('Freqeuncy')
#                         # # plt.xlabel('time (hour)')
#                         # # plt.xlabel('dc offset')
                        
#                         # plt.subplot(212)
                            
#                         # plt.pcolormesh(X,Y,Z2)
#                         # plt.colorbar()
#                         # plt.ylabel('Freqeuncy (MHz)')
#                         # # plt.xlabel('time (hour)')
#                         # plt.xlabel('Yoko current (mA)')
                        
                        
#                     if len(phase_list)>1:
#                         Z=QD[:,1:len(phase_list)+1]
#                         # Z2=QE[:,1:len(phase_list)+1]
#                         X1=phase_list
                      
#                         X=X1
#                         Y=np.array([expt_pts[i]*2.3 for i in range(len(expt_pts))])
#                         X,Y = np.meshgrid(X,Y)
                      
#                         # avrag1=np.mean(Z,axis=0)
#                         # avrag2=np.mean(Z2,axis=0)
                    
#                         # Xw,Yw = np.meshgrid(avrag1,expt_pts)
#                         # Z=Z-Xw
#                         # Xw,Yw = np.meshgrid(avrag2,expt_pts)
#                         # Z2=Z2-Xw
    
                    
#                         plt.figure(figsize=(13,10))
#                         plt.clf()
#                         # plt.subplot(211)
#                         plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
#                         Z_sq = Z #was a **2
#                         plt.pcolormesh(X,Y,Z_sq,vmin=np.min(Z_sq),vmax=np.max(Z_sq))
#                         plt.colorbar()
#                         plt.ylabel('Drive pulse sigma (ns)')
#                         # plt.xlabel('time (hour)')
#                         # plt.xlabel('dc offset')
                        
#                         # plt.subplot(212)
                        
#                         # Z2_sq = Z2
                            
#                         # plt.pcolormesh(X,Y,Z2_sq,vmin=np.min(Z2_sq),vmax=np.max(Z2_sq))
#                         # plt.colorbar()
#                         # plt.ylabel('Drive pulse sigma (ns)')
#                         # plt.xlabel('time (hour)')
#                         plt.xlabel('Drive phase')
#                         # plt.title('drive freq %.2f MHz, SD power %d, Fluxonium in %s'%(frequency_list[p],int(power_list[e]),state[i]))
    
#                         plt.tight_layout()
#                         plt.show()
#                         date = time.localtime()
#                         fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
#                         fdir = os.path.split(fn)[0]
#                         if not os.path.isdir(fdir):
#                             os.makedirs(fdir)
#                         kwargs = dict()
#                         plt.savefig(fn, **kwargs)


            
#%% Time Rabi for CR effect with selective darkening and ZZ cancelation plot together
if 1: #time rabi
    from single_qubit import SSR_with_pumping_two_qubit_version
    class LengthRabiProgram(qk.AveragerProgram):
         def initialize(self):
             cfg=self.cfg
             self.r_thresh = 6
            
             self.regwi(0,self.r_thresh,cfg["reset_threshold"])
             
             self.qf_rp=self.ch_page(self.cfg["qubit_ch"][0])     # get register page for qubit_ch  
             # self.qt_rp=self.ch_page(self.cfg["qubit_ch"][1])     # get register page for qubit_ch  

             # self.rt_length=self.sreg(cfg["qubit_ch"][0], "length")   # get gain register for qubit_ch    
             # self.rt_length2 = 4   
             # self.safe_regwi(self.qf_rp, self.rt_length2, cfg['start']) 
             
             self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
             # self.declare_gen(ch=cfg["ro_ch"][1], nqz=cfg['ro_ch_nqz'][1]) #Readout
             self.declare_gen(ch=cfg["qubit_ch"][0], nqz=cfg['qubit_ch_nqz'][0])
             self.declare_gen(ch=cfg["qubit_ch"][1], nqz=cfg['qubit_ch_nqz'][1])
             if self.cfg["stark_shift"] == True:
                 self.declare_gen(ch=cfg["trans_stark_ch"], nqz=cfg["trans_stark_ch_nqz"]) #Qubit
                 self.declare_gen(ch=cfg["fluxonium_stark_ch"], nqz=cfg["fluxonium_stark_ch_nqz"]) #Qubit
             self.declare_gen(ch=cfg["CR_drive_ch"], nqz=cfg["CR_drive_nqz"]) #Qubit

             
             
             for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
                 self.declare_readout(ch=ch, length=cfg["ro_length"][ch],
                                      freq=cfg["f_res"][ch], gen_ch=cfg["ro_ch"])
             
             f_res_f=self.freq2reg(cfg["f_res"][0], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
             f_res_t=self.freq2reg(cfg["f_res"][1], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
             f_pump = self.freq2reg(cfg["f_pump"], gen_ch=cfg["ro_ch"], ro_ch=0)

    
             f_ge_f=self.freq2reg(cfg["f_ge"][0], gen_ch=cfg["qubit_ch"][0])
             f_ge_t_o=self.freq2reg(cfg["f_ge"][1], gen_ch=cfg["qubit_ch"][1])
             f_ge_t=self.freq2reg(cfg["CR_freq"], gen_ch=cfg["qubit_ch"][1])

             sele_phase = self.deg2reg(cfg['sele_phase'],gen_ch=cfg['qubit_ch'][1])
             self.f_drive=self.freq2reg(cfg["drive_freq"], gen_ch=cfg["trans_stark_ch"])
             self.t_drive_phase=self.deg2reg(cfg['drive_phase_trans'],gen_ch=cfg['trans_stark_ch'])
             self.f_drive_phase=self.deg2reg(cfg['drive_phase_fluxonium'],gen_ch=cfg['fluxonium_stark_ch'])
             # print(f_ge_t)
    
             self.reset_d = cfg['reset_d']
    
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.pi2_pulse = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
            #                          waveform="qubit")
            # self.set_pulse_registers(**self.pi2_pulse)
             # add qubit and readout pulses to respective channels
             if cfg['pulse_type'] == 'gaussian':
                  self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit1", sigma=cfg['sigma'][1], length=cfg["sigma"][1]*4)
                  self.trans_pi = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t_o, phase=0, gain=cfg["pi_gain"][1], 
                                           waveform="qubit1")
                  self.set_pulse_registers(**self.trans_pi)
                  
                  self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit1", sigma=cfg['sigma'][1], length=cfg["sigma"][1]*4)
                  self.trans_pi_2 = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t_o, phase=self.deg2reg(270, gen_ch=cfg["qubit_ch"][1]), gain=cfg["pi_gain"][1]//2, 
                                           waveform="qubit1")
                  self.set_pulse_registers(**self.trans_pi_2)
                  
                  self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4)
                  self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                           waveform="qubit2")
                  self.set_pulse_registers(**self.flux_pi)
                  
                  # self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4)
                  # self.selective_d = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                  #                          waveform="qubit3")
                  # self.set_pulse_registers(**self.selective_d)
             # elif cfg['pulse_type'] == 'square':
             #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
             #                          length=cfg['sigma']*4)
                
             #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
             #                          length=cfg['sigma']*4)
             elif cfg['pulse_type'] == 'drag':
                  # self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit1", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4,
                  #               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                  self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit1", sigma=cfg['sigma'][1], length=cfg["sigma"][1]*4,
                                delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                  self.trans_pi = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t_o, phase=0, gain=cfg["pi_gain"][1], 
                                           waveform="qubit1")
                  self.set_pulse_registers(**self.trans_pi)
                  
                  self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit1", sigma=cfg['sigma'][1], length=cfg["sigma"][1]*4,
                                delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                  self.trans_pi_2 = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t_o, phase=self.deg2reg(270, gen_ch=cfg["qubit_ch"][1]), gain=cfg["pi_gain"][1]//2, 
                                           waveform="qubit1")
                  self.set_pulse_registers(**self.trans_pi_2)
                  
                  self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4,
                                delta=cfg['delta'][0],alpha=cfg['alpha'][0])
                  self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                           waveform="qubit2")
                  self.set_pulse_registers(**self.flux_pi)
                  
                  # self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit3", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4,
                  #               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                  # self.selective_d = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                  #                          waveform="qubit3")
                  # self.set_pulse_registers(**self.selective_d)
                  # print(self.selective_d)
                             
             # self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit", sigma=4, length=4*4)
             # self.trans_probe = dict(ch=cfg["qubit_ch"][0], freq=f_ge_t, style='flat_top', 
             #                        phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]),
             #                        gain=cfg["power"], 
             #                        length=cfg['pulse_length'],
             #                        waveform='qubit')
             # self.set_pulse_registers(**self.trans_probe)    
             
             # self.add_gauss(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4, even_length = True)
             # self.add_DRAG(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4,#, maxv=cfg["power"],
             #               delta = cfg["delta"][1], alpha = cfg['alpha'][1], even_length=True)
             # self.add_DRAG(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=8*4,
             #               delta = cfg["delta"][1], alpha = 0,even_length=True)
             if not cfg['square']:
                 if not cfg["DRAG_ramp"]:
                    self.add_gauss(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4, even_length=True)
                 else:
                    self.add_DRAG(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4, even_length=True,
                               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                 self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='flat_top', 
                                         phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
                                         gain=cfg["power"], 
                                         length=cfg['pulse_length'],
                                         waveform='qubit')
                 self.set_pulse_registers(**self.trans_probe)  
                 
             else:
                 self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='const', 
                                         phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
                                         gain=cfg["power"], 
                                         length=cfg['pulse_length'])
                 self.set_pulse_registers(**self.trans_probe) 
                
             # self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4, even_length = True)
             # self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4,#, maxv=cfg["power_t"],
             #               delta = cfg["delta"][1], alpha = cfg['alpha'][1], even_length=True)
             # self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=8*4,
             #               delta = cfg["delta"][1], alpha = 0, even_length=True)
             if not cfg['square']:
                 if not cfg["DRAG_ramp"]:
                    self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4, even_length=True)
                 else:
                    self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4, even_length=True,
                               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                 self.selective_d = dict(ch=cfg["qubit_ch"][1], style="flat_top", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                                        length=cfg['pulse_length'],
                                        waveform="qubit3")
                 self.set_pulse_registers(**self.selective_d)
                 
             else:
                 self.selective_d = dict(ch=cfg["qubit_ch"][1], style="const", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                                        length=cfg['pulse_length'])
                 self.set_pulse_registers(**self.selective_d)
                
             self.flux_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_f, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
                                      length=cfg["ro_length"][0])
             self.set_pulse_registers(**self.flux_readout)
             
             self.trans_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_t, phase=cfg["ro_phase"][1], gain=cfg["ro_gain"][1], 
                                      length=cfg["ro_length"][1])
             self.set_pulse_registers(**self.trans_readout)
             
             if self.cfg["stark_shift"] == True:
             
                 self.stark_transmon = dict(ch=cfg["trans_stark_ch"], style="const", freq=self.f_drive, phase=self.t_drive_phase, gain=cfg["drive_amp_trans"], 
                                          length=cfg["drive_length"])
                                         # length=self.r_wait2) #???
                 self.set_pulse_registers(**self.stark_transmon)
                
                 self.stark_fluxonium = dict(ch=cfg["fluxonium_stark_ch"], style="const", freq=self.f_drive, phase=self.f_drive_phase, gain=cfg["drive_amp_fluxonium"], 
                                          length=cfg["drive_length"])
                                         # length=self.r_wait2) #???
                 self.set_pulse_registers(**self.stark_fluxonium)
             
             if cfg['pumping'] == True:
                 self.pump_tone = dict(ch=cfg["ro_ch"], style="const", freq=f_pump, phase=0, gain=cfg["pump_gain"], 
                                           length=cfg["pump_length"])
                 self.set_pulse_registers(**self.pump_tone) 
         
             
         #         self.set_pulse_registers(ch=cfg["cool_ch"], style="const", freq=0, phase=0, gain=cfg["cool_gain"], 
         #                                  length=cfg["cool_length"])
             
             self.sync_all(self.us2cycles(500))
             
             # print('yes')

            
         def body(self):
            self.sync_all() # align channels and wait 50ns
            if self.cfg['active_reset'] == True:
                self.set_pulse_registers(**self.flux_readout)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                      adcs=[0],
                      wait = True,
                      adc_trig_offset=self.cfg["adc_trig_offset"])
                
                self.wait_all(200) # pause until 200 clocks past the end of the readout window
                self.sync_all(self.us2cycles(self.cfg['ar_delay']))
                
                self.read(0,0,"lower",2)
                self.read(0,0,"upper",3)
                if self.cfg['left_e'] == True:
                    if self.reset_d == 'e':
                        self.condj(0,2,'<',self.r_thresh,'after_reset')
                    elif self.reset_d == 'g':
                        self.condj(0,2,'>',self.r_thresh,'after_reset')
                else:
                    if self.reset_d == 'e':
                        self.condj(0,2,'>',self.r_thresh,'after_reset')
                    elif self.reset_d == 'g':
                        self.condj(0,2,'<',self.r_thresh,'after_reset')
                self.set_pulse_registers(**self.flux_pi)
                self.pulse(ch=self.cfg["qubit_ch"][0])
                self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
                
                self.label('after_reset')
                self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
                
            elif self.cfg['pumping'] == True:
                self.set_pulse_registers(**self.pump_tone)
                # self.mathi(self.ro_rp, self.pump_gain, self.pump_gain2,'+',0)
                self.pulse(ch=self.cfg["ro_ch"])  #play probe pulse
                self.sync_all(self.us2cycles(self.cfg['idle_time'])) # align channels and wait 1us
                
                if self.reset_d == 'e':
                    self.pulse(ch=self.cfg["qubit_ch"][0])
            
            for _ in range(1):
                if self.cfg["stark_shift"] == True:
                    self.pulse(ch=self.cfg["trans_stark_ch"])
                    self.pulse(ch=self.cfg["fluxonium_stark_ch"])
                self.set_pulse_registers(**self.trans_probe)
                # self.set_pulse_registers(**self.selective_d)
                # self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', 0)
                # self.pulse(ch=self.cfg["qubit_ch"][0],t=self.us2cycles(0.1))  #play probe pulse
                self.pulse(ch=self.cfg["CR_drive_ch"],t=self.us2cycles(0.1))  #play probe pulse
                self.set_pulse_registers(**self.selective_d)
                self.pulse(ch=self.cfg["qubit_ch"][1],t=self.us2cycles(0.1))  #play probe pulse
                # self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
         
             #trigger measurement, play measurement pulse, wait for qubit to relax
            # self.setup_and_pulse(**self.trans_pi) #Temperoray
            # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            # self.setup_and_pulse(**self.trans_pi_2) #Temperoray
            # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            

            self.set_pulse_registers(**self.trans_readout)
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[1],
                 #  pins = [0,1,2,3],
                  adc_trig_offset=self.cfg["adc_trig_offset"],
                  wait=True,
                  syncdelay=self.us2cycles(self.cfg["relax_delay"]))
         
         # def update(self):
         #     self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', self.cfg["step"]) # update gain of the Gaussian pi pulse
    
    start = soccfg.us2cycles(0.01, gen_ch=hw_cfg['qubit_ch'][0])
    # start = soccfg.us2cycles(100, gen_ch=hw_cfg['qubit_ch'][0])

    end = soccfg.us2cycles(2, gen_ch=hw_cfg['qubit_ch'][0])
    # end = soccfg.us2cycles(100, gen_ch=hw_cfg['qubit_ch'][0])

    ntps = 200
    state = ['g','e']
    # state = ['g']

    
    single_shot_readout = True
    stark_shift = False
    active_reset = True
    pumping = False
    left_e = False
    DRAG_ramp = True
    square = False
    
    # sele_power_list = np.linspace(6000,7000,6)
    # sele_power_list = np.linspace(int(3700),int(3900),1)
    # sele_power_list = np.linspace(int(8200),int(9000),1) #32000
    # sele_power_list = np.linspace(int(8640),int(9000),1)
    sele_power_list = np.linspace(int(4850),int(9100),1)
    # sele_power_list = np.linspace(int(4950),int(4950),1)
    # sele_power_list = np.linspace(int(4650),int(5100),1)



    # sele_power_list = np.linspace(int(10200),int(15000),1) #32000

    # sele_power_list = np.linspace(24000/4,32000/4,21)

    # sele_phase_list = np.linspace(12,30,1)
    # sele_phase_list = np.linspace(228,308,1)
    sele_phase_list = np.linspace(255,229,1)

    # sele_phase_list = np.linspace(200,300,11)


    relax_delay_time = 250
    CR_power = 32000
    # CR_power = 16000

    # CR_power = int(15000)

    rep_time = 4000

    # amps = []
    # phases = []
    
    for sele_power in sele_power_list:
        for sele_phase in sele_phase_list:
            if not single_shot_readout:
                QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                QE=np.zeros(ntps)
                for i in range(2):
                    expt_cfg={
                           "power":int(CR_power),
                            "start":start, "step":max([1,(end-start)//ntps]),
                            "expts":ntps, "reps": rep_time, "rounds":1,
                            "reset_d":state[i],
                            "active_reset":active_reset,
                            "DRAG_ramp":DRAG_ramp,
                            "pumping":pumping,
                            "stark_shift":stark_shift,
                            "left_e":left_e,
                            "square":square
                           }
                    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
                    expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
                
                    # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
                    # config['qubit_gain'] = config['pi_gain']
                    
                    config['relax_delay'] = relax_delay_time
                    # config['f_ge'][1] = 3802.67
                    config['sele_phase'] = sele_phase
                    # config['power_t'] = 17200
                    config['power_t'] = int(sele_power)
                    
                    
            
                    # config['qubit_ch'][1] = 2
                    
                    # config['f_ge'] =4510
                    print(config)
                        
                    results_amp=[]
                    results_angle=[]
                    for length in tqdm(expt_pts):
                        config["pulse_length"]=length
                        config["drive_length"]=length+soccfg.us2cycles(0.3, gen_ch=config['qubit_ch'][0])
        
                    
                        rabi=LengthRabiProgram(soccfg, config)
                        avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
                        angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                        amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
                    
                        results_amp.append(amp)
                        if angle<-100:
                            results_angle.append(angle+360)
                        else:
                            results_angle.append(angle)
            
                                
                    results = results_angle
                    # amps.append(results_amp)
                    # phases.append(results_angle)
                    QD=np.column_stack([QD,results_angle])
                    QE=np.column_stack([QE,results_amp])
                    plt.figure()
                    plt.subplot(111, title="Length Rabi, drive freq %.2f MHz, SD power %d, phase %.1f"%(config['CR_freq'],sele_power,config['sele_phase']), xlabel="Total pulse length (ns)",)# ylabel="Phase (deg)")
                    plt.plot(soccfg.cycles2us(np.array(expt_pts))*1000,results,'o-')
                    #plt.ylim([150,180])
                    def fit_rabi(x, *p):
                        ofs, period, amplitude = p
                        est = ofs + amplitude * np.cos(2*np.pi*x /period)
                        return est
                
                    ys = np.array(results)
                    xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
                    params = [ys.mean(),xs[-1], (ys.max()-ys.min())/2]
                    pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
                    plt.plot(xs, fit_rabi(xs, *pres), label='pi pulse={:.5g} ns'.format(pres[1]/2))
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
                    
                    # plt.figure(figsize=(13,7))
                    # plt.subplot(211) 
                    # plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
                    # plt.colorbar()
                    # plt.ylabel('Freqeuncy')
                    # # plt.xlabel('time (hour)')
                    # # plt.xlabel('dc offset')
                    
                    # plt.subplot(212)
                        
                    # plt.pcolormesh(X,Y,Z2)
                    # plt.colorbar()
                    # plt.ylabel('Freqeuncy (MHz)')
                    # # plt.xlabel('time (hour)')
                    # plt.xlabel('Yoko current (mA)')
                    
                    
                if i>0:
                    Z=QD[:,1:3]
                    Z2=QE[:,1:3]
                    X=np.array([expt_pts[i]*2.3 for i in range(len(expt_pts))])
                
                    plt.figure(figsize=(8,6))
                    plt.title('Length rabi, Phase, Drive freq %.2f MHz, SD power %d'%(config['CR_freq'],int(power_list[e])))
                    plt.plot(X,Z2[:,0],label='Fluxonium in |g>')
                    plt.plot(X,Z2[:,1],label='Fluxonium in |e>')
                    plt.xlabel('Total pulse length (ns)')
                    plt.ylabel('Amplitude')
                    plt.legend(fontsize=10)
                    plt.tight_layout()
                    plt.show()
                    date = time.localtime()
                    fn = os.path.join(r'C:\_Data', 'images/%s_Time_rabi_for_CR_with_selective_darkening.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                    fdir = os.path.split(fn)[0]
                    if not os.path.isdir(fdir):
                        os.makedirs(fdir)
                    kwargs = dict()
                    plt.savefig(fn, **kwargs)           
                    
            elif single_shot_readout:   

                if sele_phase == sele_phase_list[0]:                 

                    if pumping:
                        set_thres = True
        
        
                        expt_cfg={
                        "reps":10000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"][0],
                        # "reps":30000, "expts":2, "start": 0, "step": 0,
                               }
    
                        
                        # config['ro_gain'] = int(sweep_item2)
                        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
                        if set_thres:
                            config["ro_phase"][0] = 0
                        print(config)
                        ssp=SSR_with_pumping_two_qubit_version.SingleShotProgram(soccfg, config,prePulse_ge=True)
                        di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)
        
                        
                        fid, threshold, angle, g_rotate, e_rotate, P_gg, P_ee = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0)),
                                                            title = None, for_active_reset=False)
                                                            # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
                        
        
                        print('g amp :',np.abs(g_rotate))
                        print('fidelity :', fid)
                        print('angle :', angle)
                        print('threshold:',threshold)
                        
                        flux_fid = fid
                        
                        if set_thres:
                            readout_cfg["ro_phase"][0]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
                            readout_cfg["threshold"]=threshold
                            
                    # elif active_reset:
                        
    
                    
                    expt_cfg={
                    "reps":10000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"][1],
                    "readout_qubit":1, 'drive_length':qubit_cfg['sigma'][1]*4+soccfg.us2cycles(0.4)
                    
                           }
                    
                    
                    # readout_cfg['ro_gain'][1] = 8000#int(sweep_item2)
                    # readout_cfg['ro_gain'] = int(sweep_item2)
    
                    # readout_cfg['ro_length'][1] = 1000#int(sweep_item2)
                    # readout_cfg['ro_length'] =int(sweep_item)
                    # readout_cfg['adc_trig_offset'] = int(sweep_item)
                    # 
                   
                    # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
                    # twpa_pump.do_set_power(sweep_item)
                    # twpa_pump.do_set_frequency(sweep_item2)
                    # readout_cfg['f_res'] = 48.5#sweep_item
                    # readout_cfg['f_res'][1] = 302.9#sweep_item
    
                    # qubit_cfg['f_ge'][1] = 3802.17
                    
                    # config['ro_gain'] = int(sweep_item2)
                    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
                    config['relax_delay'] = 600
                    if set_thres:
                        config["ro_phase"][1] = 0
                    print(config)
                    ssp=SSR_with_stark_shift.SingleShotProgram(soccfg, config,prePulse_ge=False,stark_shift=stark_shift)
                    di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)
                    
                    fid, threshold, angle, g_rotate, e_rotate, P_gg, P_ee = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0)),
                                                        title = None, for_active_reset=False)
                                                        # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
                    
    
                    print('g amp :',np.abs(g_rotate))
                    print('fidelity :', fid)
                    print('angle :', angle)
                    print('threshold:',threshold)
                        
                    if set_thres:
                        readout_cfg["ro_phase"][1]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
                        readout_cfg["threshold_trans"]=threshold
                    if len(sweep_list) * len(sweep_list2) > 2:
                        plt.close()
                    print('P(g|g) :', P_gg)
                    print('P(e|e) :', P_ee)
                
                QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
                for i in range(2):
                    expt_cfg={
                           "power":int(CR_power),
                            "start":start, "step":max([1,(end-start)//ntps]),
                            "expts":ntps, "reps": rep_time, "rounds":1,
                            "reset_d":state[i],
                            "active_reset":active_reset,
                            "DRAG_ramp":DRAG_ramp,
                            "pumping":pumping,
                            "stark_shift":stark_shift,
                            "left_e": left_e,
                            "square":square

                           }
                    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
                    expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
                
                    # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
                    # config['qubit_gain'] = config['pi_gain']
                    
                    config['relax_delay'] = relax_delay_time
                    # config['f_ge'][1] = qubit_cfg['f_ge'][1]
                    # config['f_ge'][1] = 3802.67

                    config['sele_phase'] = sele_phase
                    # config['power_t'] = 17200
                    config['power_t'] = int(sele_power)
                    
                    # config['alpha'][1] = 0.35
        
                    # config['qubit_ch'][1] = 2
                    
                    # config['f_ge'] =4510
                    print(config)
                        
                    results_pop=[]
                    # results_angle=[]
                    for length in tqdm(expt_pts):
                        config["pulse_length"]=length
                        config["drive_length"]=length+soccfg.us2cycles(0.3, gen_ch=config['qubit_ch'][0])
        
                    
                        rabi=LengthRabiProgram(soccfg, config)
                        avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False, threshold=[config['threshold'],config['threshold_trans']],angle=[0,0])
                    
                        results_pop.append(avgi[1][0])
        
                                
                    results = (results_pop+P_gg-1)/(P_gg+P_ee-1)
                    # amps.append(results_amp)
                    # phases.append(results_angle)
                    # QD=np.column_stack([QD,results_pop])
                    QD=np.column_stack([QD,results])

                    plt.figure()
                    if pumping:
                        plt.subplot(111, title="Drive freq %.2f MHz, SD power %d, phase %.1f, fluxonium pump fid %.3f, Pgg %.3f, Pee %.3f"%(config['CR_freq'],int(config['power_t']),config['sele_phase'],flux_fid,P_gg,P_ee), xlabel="Total pulse length (ns)",)# ylabel="Phase (deg)")
                    else:
                        plt.subplot(111, title="Drive freq %.2f MHz, SD power %d, phase %.1f, Pgg %.3f, Pee %.3f"%(config['CR_freq'],int(config['power_t']),config['sele_phase'],P_gg,P_ee), xlabel="Total pulse length (ns)",)# ylabel="Phase (deg)")

                    plt.plot(soccfg.cycles2us(np.array(expt_pts))*1000,results,'o-')
                    plt.ylabel('Population (after renormalization)')
                    #plt.ylim([150,180])
                    def fit_rabi(x, *p):
                        ofs, period, amplitude = p
                        est = ofs + amplitude * np.cos(2*np.pi*x /period)
                        return est
                
                    ys = np.array(results)
                    xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
                    params = [ ys.mean(),xs[-1], (ys.max()-ys.min())/2]
                    pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
                    plt.plot(xs, fit_rabi(xs, *pres), label='pi pulse={:.5g} ns'.format(pres[1]/2))
                    print(pres)
                    plt.legend()
                
                    date = time.localtime()
                    fn = os.path.join(r'C:\_Data', 'images/%s_time_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                    fdir = os.path.split(fn)[0]
                    if not os.path.isdir(fdir):
                        os.makedirs(fdir)
                    kwargs = dict()
                    plt.savefig(fn, **kwargs)
                    
                    QA = np.concatenate([expt_pts,results_pop])
                    fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
                    fdir = os.path.split(fn1)[0]
                    if not os.path.isdir(fdir):
                        os.makedirs(fdir)
                    kwargs = dict()
                    np.savetxt(fn1, QA)
                    
                    # plt.figure(figsize=(13,7))
                    # plt.subplot(211) 
                    # plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
                    # plt.colorbar()
                    # plt.ylabel('Freqeuncy')
                    # # plt.xlabel('time (hour)')
                    # # plt.xlabel('dc offset')
                    
                    # plt.subplot(212)
                        
                    # plt.pcolormesh(X,Y,Z2)
                    # plt.colorbar()
                    # plt.ylabel('Freqeuncy (MHz)')
                    # # plt.xlabel('time (hour)')
                    # plt.xlabel('Yoko current (mA)')
                    
                    
                if i>0:
                    Z=QD[:,1:3]
                    # Z2=QE[:,1:3]
                    X=np.array([expt_pts[i]*2.3 for i in range(len(expt_pts))])
                
                    plt.figure(figsize=(8,6))
                    plt.title('Length rabi, Phase, Drive freq %.2f MHz, SD power %d'%(config['CR_freq'],int(config['power_t'])))
                    plt.plot(X,Z[:,0],label='Fluxonium in |g>')
                    plt.plot(X,Z[:,1],label='Fluxonium in |e>')
                    plt.xlabel('Total pulse length (ns)')
                    plt.ylabel('Population')
                    plt.legend(fontsize=10)
                    plt.tight_layout()
                    plt.show()
                    date = time.localtime()
                    fn = os.path.join(r'C:\_Data', 'images/%s_Time_rabi_for_CR_with_selective_darkening.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                    fdir = os.path.split(fn)[0]
                    if not os.path.isdir(fdir):
                        os.makedirs(fdir)
                    kwargs = dict()
                    plt.savefig(fn, **kwargs)    

#%% Time Rabi for CR effect with selective darkening proof of principle fluxonium state
if 1: #time rabi
    class LengthRabiProgram(qk.AveragerProgram):
         def initialize(self):
             cfg=self.cfg
             self.r_thresh = 6
            
             self.regwi(0,self.r_thresh,cfg["reset_threshold"])
             
             self.qf_rp=self.ch_page(self.cfg["qubit_ch"][0])     # get register page for qubit_ch  
             # self.qt_rp=self.ch_page(self.cfg["qubit_ch"][1])     # get register page for qubit_ch  

             # self.rt_length=self.sreg(cfg["qubit_ch"][0], "length")   # get gain register for qubit_ch    
             # self.rt_length2 = 4   
             # self.safe_regwi(self.qf_rp, self.rt_length2, cfg['start']) 
             
             self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
             # self.declare_gen(ch=cfg["ro_ch"][1], nqz=cfg['ro_ch_nqz'][1]) #Readout
             self.declare_gen(ch=cfg["qubit_ch"][0], nqz=cfg['qubit_ch_nqz'][0])
             self.declare_gen(ch=cfg["qubit_ch"][1], nqz=cfg['qubit_ch_nqz'][1])
             self.declare_gen(ch=cfg["CR_drive_ch"], nqz=cfg["CR_drive_nqz"]) #Qubit

             
             
             for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
                 self.declare_readout(ch=ch, length=cfg["ro_length"][ch],
                                      freq=cfg["f_res"][ch], gen_ch=cfg["ro_ch"])
             
             f_res_f=self.freq2reg(cfg["f_res"][0], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
             f_res_t=self.freq2reg(cfg["f_res"][1], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
    
             f_ge_f=self.freq2reg(cfg["f_ge"][0], gen_ch=cfg["qubit_ch"][0])
             # f_ge_t=self.freq2reg(cfg["f_ge"][1], gen_ch=cfg["qubit_ch"][1])
             f_ge_t=self.freq2reg(cfg["CR_freq"], gen_ch=cfg["qubit_ch"][1])

             sele_phase = self.deg2reg(cfg['sele_phase'],gen_ch=cfg['qubit_ch'][1])
             # print(f_ge_t)
    
             self.reset_d = cfg['reset_d']
    
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.pi2_pulse = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
            #                          waveform="qubit")
            # self.set_pulse_registers(**self.pi2_pulse)
             # add qubit and readout pulses to respective channels
             if cfg['pulse_type'] == 'gaussian':
                  # self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit1", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4)
                  # self.trans_probe = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_t, phase=0, gain=cfg["power"], 
                  #                          waveform="qubit1")
                  # self.set_pulse_registers(**self.trans_probe)
                  
                  self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4)
                  self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                           waveform="qubit2")
                  self.set_pulse_registers(**self.flux_pi)
                  
                  # self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4)
                  # self.selective_d = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                  #                          waveform="qubit3")
                  # self.set_pulse_registers(**self.selective_d)
             # elif cfg['pulse_type'] == 'square':
             #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
             #                          length=cfg['sigma']*4)
                
             #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
             #                          length=cfg['sigma']*4)
             elif cfg['pulse_type'] == 'drag':
                  # self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit1", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4,
                  #               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                  # self.trans_probe = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_t, phase=0, gain=cfg["power"], 
                  #                          waveform="qubit1")
                  # self.set_pulse_registers(**self.trans_probe)
                  
                  self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4,
                                delta=cfg['delta'][0],alpha=cfg['alpha'][0])
                  self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                           waveform="qubit2")
                  self.set_pulse_registers(**self.flux_pi)
                  
                  # self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit3", sigma=cfg['pulse_length'], length=cfg['pulse_length']*4,
                  #               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                  # self.selective_d = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                  #                          waveform="qubit3")
                  # self.set_pulse_registers(**self.selective_d)
                  # print(self.selective_d)
                
             self.add_gauss(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4)
             self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='flat_top', 
                                    phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
                                    gain=cfg["power"], 
                                    length=cfg['pulse_length'],
                                    waveform='qubit')
             self.set_pulse_registers(**self.trans_probe)  
           
             self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4)
             self.selective_d = dict(ch=cfg["qubit_ch"][1], style="flat_top", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                                   length=cfg['pulse_length'],
                                   waveform="qubit3")
             self.set_pulse_registers(**self.selective_d)
                
             self.flux_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_f, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
                                      length=cfg["ro_length"][0])
             self.set_pulse_registers(**self.flux_readout)
             
             self.trans_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_t, phase=cfg["ro_phase"][1], gain=cfg["ro_gain"][1], 
                                      length=cfg["ro_length"][1])
             self.set_pulse_registers(**self.trans_readout)
         
             
         #         self.set_pulse_registers(ch=cfg["cool_ch"], style="const", freq=0, phase=0, gain=cfg["cool_gain"], 
         #                                  length=cfg["cool_length"])
             
             self.sync_all(self.us2cycles(500))
             
             # print('yes')

            
         def body(self):
            self.sync_all() # align channels and wait 50ns
            self.set_pulse_registers(**self.flux_readout)
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  wait = True,
                  adc_trig_offset=self.cfg["adc_trig_offset"])
            
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            
            self.read(0,0,"lower",2)
            self.read(0,0,"upper",3)
            if self.reset_d == 'e' or self.reset_d == 'f':
                self.condj(0,2,'<',self.r_thresh,'after_reset')
            elif self.reset_d == 'g':
                self.condj(0,2,'>',self.r_thresh,'after_reset')
            self.set_pulse_registers(**self.flux_pi)
            self.pulse(ch=self.cfg["qubit_ch"][0])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            self.label('after_reset')
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            
            
            # self.sync_all(self.us2cycles(1)) # align channels and wait 50ns

            # for _ in range(1):
            #     self.set_pulse_registers(**self.trans_probe)
            #     # self.set_pulse_registers(**self.selective_d)
            #     # self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', 0)
            #     self.pulse(ch=self.cfg["qubit_ch"][0])  #play probe pulse
            #     self.pulse(ch=self.cfg["CR_drive_ch"],t=self.us2cycles(0.1))  #play probe pulse
            #     self.set_pulse_registers(**self.selective_d)
            #     self.pulse(ch=self.cfg["qubit_ch"][1])  #play probe pulse
            #     # self.pulse(ch=self.cfg["qubit_ch"])
            # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
         
             #trigger measurement, play measurement pulse, wait for qubit to relax
            self.set_pulse_registers(**self.flux_readout)
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                 #  pins = [0,1,2,3],
                  adc_trig_offset=self.cfg["adc_trig_offset"],
                  wait=True,
                  syncdelay=self.us2cycles(self.cfg["relax_delay"]))
         
         # def update(self):
         #     self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', self.cfg["step"]) # update gain of the Gaussian pi pulse

    
    start = soccfg.us2cycles(0.01, gen_ch=hw_cfg['qubit_ch'][0])
    end = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch'][0])
    ntps = 100
    state = ['g','e']

    single_shot_readout = True

    # amps = []
    # phases = []
    
    QD=np.zeros(ntps) #Need to change position, depending on what 2D plot you want
    QE=np.zeros(ntps)
    for i in range(2):
        expt_cfg={
               "power":32000,
                "start":start, "step":max([1,(end-start)//ntps]),
                "expts":ntps, "reps": 1000, "rounds":1,
                "reset_d":state[i],
               }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]
    
        # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
        # config['qubit_gain'] = config['pi_gain']
        
        config['relax_delay'] = 500
        # config['f_ge'][1] = 3842.4
        config['sele_phase'] = 0#45
        config['power_t'] = 0#17200
        # config['qubit_ch'][1] = 2
        
        # config['f_ge'] =4510
        print(config)
        
        if not single_shot_readout:
            
            results_amp=[]
            results_angle=[]
            for length in tqdm(expt_pts):
                config["pulse_length"]=length
            
                rabi=LengthRabiProgram(soccfg, config)
                avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
                # angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                # amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
                angle = np.angle(np.exp(1j*np.pi/2)*(avgi[0][1]+1j*avgq[0][1]), deg=True)
                amp = np.abs(np.exp(1j*1)*(avgi[0][1]+1j*avgq[0][1]))
            
                results_amp.append(amp)
                if angle<-100:
                    results_angle.append(angle+360)
                else:
                    results_angle.append(angle)
    
                        
            results = results_angle
            # amps.append(results_amp)
            # phases.append(results_angle)
            QD=np.column_stack([QD,results_angle])
            QE=np.column_stack([QE,results_amp])
            plt.figure()
            plt.subplot(111, title="Length Rabi, drive freq %.2f MHz, SD power %d, phase %.1f"%(frequency_list[p],int(power_list[e]),config['sele_phase']), xlabel="Pulse length (ns)",)# ylabel="Phase (deg)")
            plt.plot(soccfg.cycles2us(np.array(expt_pts))*1000,results,'o-')
            #plt.ylim([150,180])
            def fit_rabi(x, *p):
                ofs, period, amplitude = p
                est = ofs + amplitude * np.cos(2*np.pi*x /period)
                return est
        
            ys = np.array(results)
            xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
            params = [ ys.mean(),xs[-1], (ys.max()-ys.min())/2]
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
            
            # plt.figure(figsize=(13,7))
            # plt.subplot(211) 
            # plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
            # plt.colorbar()
            # plt.ylabel('Freqeuncy')
            # # plt.xlabel('time (hour)')
            # # plt.xlabel('dc offset')
            
            # plt.subplot(212)
                
            # plt.pcolormesh(X,Y,Z2)
            # plt.colorbar()
            # plt.ylabel('Freqeuncy (MHz)')
            # # plt.xlabel('time (hour)')
            # plt.xlabel('Yoko current (mA)')
            
            
            if i>0:
                Z=QD[:,1:3]
                Z2=QE[:,1:3]
                X=np.array([expt_pts[i]*2.3*4 for i in range(len(expt_pts))])
            
                plt.figure(figsize=(8,6))
                plt.title('Length rabi, Phase, Drive freq %.2f MHz, SD power %d'%(frequency_list[p],int(power_list[e])))
                plt.plot(X,Z2[:,0],label='Fluxonium in |g>')
                plt.plot(X,Z2[:,1],label='Fluxonium in |e>')
                plt.xlabel('Total pulse length (ns)')
                plt.ylabel('Amplitude')
                plt.legend(fontsize=10)
                plt.tight_layout()
                plt.show()
                date = time.localtime()
                fn = os.path.join(r'C:\_Data', 'images/%s_Time_rabi_for_CR_with_selective_darkening.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                fdir = os.path.split(fn)[0]
                if not os.path.isdir(fdir):
                    os.makedirs(fdir)
                kwargs = dict()
                plt.savefig(fn, **kwargs)            
            
        elif single_shot_readout:
            
            expt_cfg={
            "reps":20000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"][1],
            "readout_qubit":1, 'drive_length':qubit_cfg['sigma'][1]*4+soccfg.us2cycles(0.4)
            
                   }
            
            
            # readout_cfg['ro_gain'][1] = 8000#int(sweep_item2)
            # readout_cfg['ro_gain'] = int(sweep_item2)

            # readout_cfg['ro_length'][1] = 1000#int(sweep_item2)
            # readout_cfg['ro_length'] =int(sweep_item)
            # readout_cfg['adc_trig_offset'] = int(sweep_item)
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = 48.5#sweep_item
            # readout_cfg['f_res'][1] = 302.9#sweep_item

            # readout_cfg['f_res'] = sweep_item
            
            # config['ro_gain'] = int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
            config['relax_delay'] = 600
            if set_thres:
                config["ro_phase"][1] = 0
            print(config)
            ssp=SSR_with_stark_shift.SingleShotProgram(soccfg, config,prePulse_ge=False,stark_shift=stark_shift_tone)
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
                readout_cfg["ro_phase"][1]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
                readout_cfg["threshold_trans"]=threshold
            if len(sweep_list) * len(sweep_list2) > 2:
                plt.close()
            print('P(g|g) :', P_gg)
            print('P(e|e) :', P_ee)
            
            


            results_pop=[]
            for length in tqdm(expt_pts):
                config["pulse_length"]=length
            
                rabi=LengthRabiProgram(soccfg, config)
                avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False, threshold=[config['threshold'],config['threshold_trans']],angle=[0,0])
                # angle = np.angle(np.exp(1j*np.pi/2)*(avgi[1][0]+1j*avgq[1][0]), deg=True)
                # amp = np.abs(np.exp(1j*1)*(avgi[1][0]+1j*avgq[1][0]))
                # angle = np.angle(np.exp(1j*np.pi/2)*(avgi[0][1]+1j*avgq[0][1]), deg=True)
                # amp = np.abs(np.exp(1j*1)*(avgi[0][1]+1j*avgq[0][1]))
            
                results_pop.append(1-avgi[0][1]) #Need further adjustments if SSR is opposite
    
                        
            results = results_pop
            # amps.append(results_amp)
            # phases.append(results_angle)
            # QD=np.column_stack([QD,results_pop])
            QD=np.column_stack([QD,results])

            plt.figure()
            plt.subplot(111, title="Length Rabi, drive freq %.2f MHz, SD power %d, phase %.1f"%(frequency_list[p],int(power_list[e]),config['sele_phase']), xlabel="Pulse length (ns)",)# ylabel="Phase (deg)")
            plt.plot(soccfg.cycles2us(np.array(expt_pts))*1000,results,'o-')
            #plt.ylim([150,180])
            def fit_rabi(x, *p):
                ofs, period, amplitude = p
                est = ofs + amplitude * np.cos(2*np.pi*x /period)
                return est
        
            ys = np.array(results)
            xs =soccfg.cycles2us(np.array(expt_pts), gen_ch=1)*1000
            params = [ ys.mean(),xs[-1], (ys.max()-ys.min())/2]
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
            
            QA = np.concatenate([expt_pts,results_pop])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_time_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)
            
            # plt.figure(figsize=(13,7))
            # plt.subplot(211) 
            # plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
            # plt.colorbar()
            # plt.ylabel('Freqeuncy')
            # # plt.xlabel('time (hour)')
            # # plt.xlabel('dc offset')
            
            # plt.subplot(212)
                
            # plt.pcolormesh(X,Y,Z2)
            # plt.colorbar()
            # plt.ylabel('Freqeuncy (MHz)')
            # # plt.xlabel('time (hour)')
            # plt.xlabel('Yoko current (mA)')
            
            
            if i>0:
                Z=QD[:,1:3]
                # Z2=QE[:,1:3]
                X=np.array([expt_pts[i]*2.3*4 for i in range(len(expt_pts))])
            
                plt.figure(figsize=(8,6))
                plt.title('Length rabi, Phase, Drive freq %.2f MHz, SD power %d'%(frequency_list[p],int(power_list[e])))
                plt.plot(X,Z[:,0],label='Fluxonium in |g>')
                plt.plot(X,Z[:,1],label='Fluxonium in |e>')
                plt.xlabel('Total pulse length (ns)')
                plt.ylabel('Amplitude')
                plt.legend(fontsize=10)
                plt.tight_layout()
                plt.show()
                date = time.localtime()
                fn = os.path.join(r'C:\_Data', 'images/%s_Time_rabi_for_CR_with_selective_darkening.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                fdir = os.path.split(fn)[0]
                if not os.path.isdir(fdir):
                    os.makedirs(fdir)
                kwargs = dict()
                plt.savefig(fn, **kwargs)              


#%% Time Rabi for CR effect check coherent state
if 1: #time rabi
    class LengthRabiProgram(qk.RAveragerProgram):
         def initialize(self):
             cfg=self.cfg
             self.r_thresh = 6
             self.q_rp=self.ch_page(cfg["qubit_ch"][1])     # get register page for qubit_ch

             self.regwi(0,self.r_thresh,cfg["reset_threshold"])
             self.r_phase2 = 4
             self.r_phase=self.sreg(cfg["qubit_ch"][1], "phase")
             self.regwi(self.q_rp, self.r_phase2, 0)
             
             # self.qf_rp=self.ch_page(self.cfg["qubit_ch"][0])     # get register page for qubit_ch  
             # self.qt_rp=self.ch_page(self.cfg["qubit_ch"][1])     # get register page for qubit_ch  

             # self.rt_length=self.sreg(cfg["qubit_ch"][0], "length")   # get gain register for qubit_ch    
             # self.rt_length2 = 4   
             # self.safe_regwi(self.qf_rp, self.rt_length2, cfg['start']) 
             
             self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
             # self.declare_gen(ch=cfg["ro_ch"][1], nqz=cfg['ro_ch_nqz'][1]) #Readout
             self.declare_gen(ch=cfg["qubit_ch"][0], nqz=cfg['qubit_ch_nqz'][0])
             self.declare_gen(ch=cfg["qubit_ch"][1], nqz=cfg['qubit_ch_nqz'][1])
             if cfg["ZZ_cancelation"] == True:
                 self.declare_gen(ch=cfg["trans_stark_ch"], nqz=cfg["trans_stark_ch_nqz"]) #Qubit
                 self.declare_gen(ch=cfg["fluxonium_stark_ch"], nqz=cfg["fluxonium_stark_ch_nqz"]) #Qubit
             self.declare_gen(ch=cfg["CR_drive_ch"], nqz=cfg["CR_drive_nqz"]) #Qubit
             f_pump = self.freq2reg(cfg["f_pump"], gen_ch=cfg["ro_ch"], ro_ch=0)

             
             for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
                 self.declare_readout(ch=ch, length=cfg["ro_length"][ch],
                                      freq=cfg["f_res"][ch], gen_ch=cfg["ro_ch"])
             
             f_res_f=self.freq2reg(cfg["f_res"][0], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
             f_res_t=self.freq2reg(cfg["f_res"][1], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
    
             f_ge_f=self.freq2reg(cfg["f_ge"][0], gen_ch=cfg["qubit_ch"][0])
             # f_ge_t_o=self.freq2reg(cfg["f_ge"][1], gen_ch=cfg["qubit_ch"][1])
             f_ge_t=self.freq2reg(cfg["CR_freq"], gen_ch=cfg["qubit_ch"][1])

             if cfg["selective_darkening"] == True:
                 sele_phase = self.deg2reg(cfg['sele_phase'],gen_ch=cfg['qubit_ch'][1])
             if cfg["ZZ_cancelation"] == True:
                 self.f_drive=self.freq2reg(cfg["drive_freq"], gen_ch=cfg["trans_stark_ch"])
                 self.t_drive_phase=self.deg2reg(cfg['drive_phase_trans'],gen_ch=cfg['trans_stark_ch'])
                 self.f_drive_phase=self.deg2reg(cfg['drive_phase_fluxonium'],gen_ch=cfg['fluxonium_stark_ch'])
             # print(f_ge_t)
    
             self.reset_d = cfg['reset_d']
             
             if cfg['active_reset'] == True or cfg['pumping'] == True:
                 if cfg['pulse_type'] == 'gaussian':
                      self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4)
                      self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                               waveform="qubit2")
                      self.set_pulse_registers(**self.flux_pi)
                  

                 elif cfg['pulse_type'] == 'drag':
                      self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4,
                                    delta=cfg['delta'][0],alpha=cfg['alpha'][0])
                      self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                               waveform="qubit2")
                      self.set_pulse_registers(**self.flux_pi)    
             if not cfg["DRAG_ramp"]:
                self.add_gauss(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4, even_length=True)
             else:
                self.add_DRAG(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4, even_length=True,
                           delta=cfg['delta'][1],alpha=cfg['alpha'][1])

             self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='flat_top', 
                                     phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
                                     gain=cfg["power"], 
                                     length=cfg['pulse_length'],
                                     waveform='qubit')
             self.set_pulse_registers(**self.trans_probe)  
             
             if cfg['selective_darkening'] == True:
                 if not cfg["DRAG_ramp"]:
                    self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4, even_length=True)
                 else:
                    self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4, even_length=True,
                               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
                 
                 self.selective_d = dict(ch=cfg["qubit_ch"][1], style="flat_top", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
                                         length=cfg['pulse_length'],
                                         waveform="qubit3")
                 self.set_pulse_registers(**self.selective_d)
        
             self.flux_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_f, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
                                      length=cfg["ro_length"][0])
             self.set_pulse_registers(**self.flux_readout)
             
             self.trans_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_t, phase=cfg["ro_phase"][1], gain=cfg["ro_gain"][1], 
                                      length=cfg["ro_length"][1])
             self.set_pulse_registers(**self.trans_readout)
             

            
             self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit1", sigma=cfg['sigma'][1], length=cfg["sigma"][1]*4,
                          delta=cfg['delta'][1],alpha=cfg['alpha'][1])
             self.trans_pi_2 = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][1]), gain=cfg["pi_gain"][1]//2, 
                                     waveform="qubit1")
             self.set_pulse_registers(**self.trans_pi_2)
             
             
             
             if cfg['ZZ_cancelation'] == True:
             
                 self.stark_transmon = dict(ch=cfg["trans_stark_ch"], style="const", freq=self.f_drive, phase=self.t_drive_phase, gain=cfg["drive_amp_trans"], 
                                          length=cfg["drive_length"])
                                         # length=self.r_wait2) #???
                 self.set_pulse_registers(**self.stark_transmon)
                
                 self.stark_fluxonium = dict(ch=cfg["fluxonium_stark_ch"], style="const", freq=self.f_drive, phase=self.f_drive_phase, gain=cfg["drive_amp_fluxonium"], 
                                          length=cfg["drive_length"])
                                         # length=self.r_wait2) #???
                 self.set_pulse_registers(**self.stark_fluxonium)
                 
             if cfg['pumping'] == True:
                 self.pump_tone = dict(ch=cfg["ro_ch"], style="const", freq=f_pump, phase=0, gain=cfg["pump_gain"], 
                                           length=cfg["pump_length"])
                 self.set_pulse_registers(**self.pump_tone) 
         
             
         #         self.set_pulse_registers(ch=cfg["cool_ch"], style="const", freq=0, phase=0, gain=cfg["cool_gain"], 
         #                                  length=cfg["cool_length"])
             
             self.sync_all(self.us2cycles(500))
             
             # print('yes')

            
         def body(self):
            self.sync_all() # align channels and wait 50ns
            
            if self.cfg['active_reset'] == True:
                self.set_pulse_registers(**self.flux_readout)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                      adcs=[0],
                      wait = True,
                      adc_trig_offset=self.cfg["adc_trig_offset"])
                
                self.wait_all(200) # pause until 200 clocks past the end of the readout window
                self.sync_all(self.us2cycles(self.cfg['ar_delay']))
                
                self.read(0,0,"lower",2)
                self.read(0,0,"upper",3)
                if self.cfg['left_e'] == True:
                    if self.reset_d == 'e':
                        self.condj(0,2,'<',self.r_thresh,'after_reset')
                    elif self.reset_d == 'g':
                        self.condj(0,2,'>',self.r_thresh,'after_reset')
                else:
                    if self.reset_d == 'e':
                        self.condj(0,2,'>',self.r_thresh,'after_reset')
                    elif self.reset_d == 'g':
                        self.condj(0,2,'<',self.r_thresh,'after_reset')
                self.set_pulse_registers(**self.flux_pi)
                self.pulse(ch=self.cfg["qubit_ch"][0])
                # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
                
                self.label('after_reset')
                # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
                
            if self.cfg['pumping'] == True:
                self.set_pulse_registers(**self.pump_tone)
                # self.mathi(self.ro_rp, self.pump_gain, self.pump_gain2,'+',0)
                self.pulse(ch=self.cfg["ro_ch"])  #play probe pulse
                self.sync_all(self.us2cycles(self.cfg['idle_time'])) # align channels and wait 1us
                
                if self.reset_d == 'e':
                    self.set_pulse_registers(**self.flux_pi)
                    self.pulse(ch=self.cfg["qubit_ch"][0])
            
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns

            self.set_pulse_registers(**self.trans_pi_2)
            self.regwi(self.q_rp, self.r_phase, 0)
            self.pulse(ch=self.cfg["qubit_ch"][1])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns

            for _ in range(1):
                if self.cfg['ZZ_cancelation'] == True:
                    self.pulse(ch=self.cfg["trans_stark_ch"])
                    self.pulse(ch=self.cfg["fluxonium_stark_ch"])
                self.set_pulse_registers(**self.trans_probe)
                # self.set_pulse_registers(**self.selective_d)
                # self.mathi(self.qf_rp, self.rt_length, self.rt_length2, '+', 0)
                # self.pulse(ch=self.cfg["qubit_ch"][0],t=self.us2cycles(0.1))  #play probe pulse
                self.pulse(ch=self.cfg["CR_drive_ch"],t=self.us2cycles(0.1))  #play probe pulse
                if self.cfg['selective_darkening'] == True:
                    self.set_pulse_registers(**self.selective_d)
                    self.pulse(ch=self.cfg["qubit_ch"][1],t=self.us2cycles(0.1))  #play probe pulse
                # self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
         
             #trigger measurement, play measurement pulse, wait for qubit to relax
            # self.setup_and_pulse(**self.trans_pi) #Temperoray
            # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            self.set_pulse_registers(**self.trans_pi_2)
            self.mathi(self.q_rp, self.r_phase, self.r_phase2,"+",0)
            self.pulse(ch=self.cfg["qubit_ch"][1])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
             
            
            if not self.cfg['check_fluxonium']:
                self.set_pulse_registers(**self.trans_readout)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                      adcs=[1],
                     #  pins = [0,1,2,3],
                      adc_trig_offset=self.cfg["adc_trig_offset"],
                      wait=True,
                      syncdelay=self.us2cycles(self.cfg["relax_delay"]))
            else:
                self.set_pulse_registers(**self.flux_readout)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                      adcs=[0],
                     #  pins = [0,1,2,3],
                      adc_trig_offset=self.cfg["adc_trig_offset"],
                      wait=True,
                      syncdelay=self.us2cycles(self.cfg["relax_delay"]))

         def update(self):
             self.mathi(self.q_rp, self.r_phase2, self.r_phase2, '+', self.cfg["step"]) # advance the phase of the LO for the second π/2 pulse


    single_shot_readout = True # If true, output is in 0-1 scale at avgi, SSR for transmon with Stark shift tone needs to be run first
    ZZ_cancelation = False # Whether to apply stark shift tone or not
    selective_darkening = True # Whether to apply selective_darkening tone on transmon charge line or not
    DRAG_ramp = True # Whether you want DRAG pulse for ramp up and ramp down or gaussian.
    active_reset = True # whether you will reset fluxonium state with active reset or just a pi pulse
    pumping = False # cannot live with active reset
    left_e = False # In histogram plot, whether left blob is e state of not
    check_fluxonium = False # Whether final readout is on fluxonium or transmon. On fluxonium is to check whether gate affect fluxonium state.
    
    CR_power = 32000
    start = 0
    ntps = 100
    avg_times = 1000
    state = 'g'
    
    expt_cfg={
           "power":CR_power,
           "start":start, "step": soccfg.deg2reg(360/ntps,gen_ch=hw_cfg['qubit_ch'][1]),
           "expts":ntps, "reps": 1, "rounds":avg_times,
           "reset_d":state,
           "ZZ_cancelation": ZZ_cancelation,
           "selective_darkening": selective_darkening,
           "DRAG_ramp":DRAG_ramp,
           "active_reset": active_reset,
           "pumping": pumping,
           "left_e": left_e,
           "check_fluxonium": check_fluxonium
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
    expt_pts=[expt_cfg["start"] + ii*soccfg.reg2deg(expt_cfg["step"],gen_ch=hw_cfg['qubit_ch'][1]) for ii in range(expt_cfg["expts"])]

    # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
    # config['qubit_gain'] = config['pi_gain']
    
    config['relax_delay'] = 300
    # config['f_ge'][1] = float(frequency_list[p])
    # config['f_ge'][1] = 3802.67

    config['sele_phase'] = 228
    config['power_t'] = 9500
    config['pulse_length'] = soccfg.us2cycles(4, gen_ch=hw_cfg['qubit_ch'][1])
    
    print(config)
    
    rabi=LengthRabiProgram(soccfg, config)
    x_pts, avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=True, threshold=[config['threshold'],config['threshold_trans']],angle=[0,0])
    
    plt.figure()
    plt.plot(expt_pts, avgi[1][0])
    plt.xlabel('Second pulse phase')
    plt.ylabel('Readout population')
    plt.show()


# %% Power Rabi for CR effect

if 1:# power rabi

    from single_qubit import Power_rabi_for_CR_effect
    start=500
    end=30000
    npts=100
    
    state = ['g','e']
    for i in range(len(state)):
        expt_cfg={
                "start":start, "step":(end-start)//npts, "expts":npts, "reps": 1, 
                "rounds":1000
               }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        # config['qubit_ch'] = config['qubit2_ch']
        # config['sigma'] = soccfg.us2cycles(0.3, gen_ch=config['qubit_ch'])
        # config['ro_gain'] = config['ro_gain']
        config['relax_delay'] = 1000
        config['reset_d'] = state[i]
        config["reset_threshold"] = int(config["threshold"]*config["ro_length"][0])
        # config['f_res'] = 8030.6
        # config['f_ge'] =4810
        print(config)
        rabi=Power_rabi_for_CR_effect.AmplitudeRabiProgram(soccfg, config)
        x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True)
        
        phase = np.angle(np.exp(1j*1)*(avgi[1]+1j*avgq[1]), deg =True)
        amp = np.abs(np.exp(1j*1)*(avgi[1]+1j*avgq[1]))
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[1]+1j*avgq[1] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        fig, axes = plt.subplots(2,1,figsize=(7,7))
        axes[0].plot(x_pts, amp[0],'o-')
        axes[1].plot(x_pts, phase[0],'o-')
        
        xs=x_pts
        # ys= phase[0]
        # ys = proj
        ys = avgi[1][0]
        # ys = amp[0]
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
        plt.plot(xs, -rabi_fit(result.params, xs, 0), label='Fit, pi_amp=%.01f, contrast=%.04f, fluxonium in |%s>'%(result.params['period'].value/2, result.params['amp'].value*2, state[i]))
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
        
        QA = np.concatenate([expt_pts,amp[0], phase[0]])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_power_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
    
    save_parameters(config, "_Power_Rabi")    

# %% Power_rabi_for_CR_effect_with_ZZ_cancelation

if 1:# power rabi

    from single_qubit import Power_rabi_for_CR_effect_with_ZZ_cancelation
    start=500
    end=30000
    npts=100
    
    state = ['e','g']
    
    single_shot_readout = 1
    
    if not single_shot_readout:
        for i in range(2):
            expt_cfg={
                    "start":start, "step":(end-start)//npts, "expts":npts, "reps": 1, 
                    "rounds":1000, "drive_length":4*(qubit_cfg['sigma'][1])+soccfg.us2cycles(0.5, gen_ch=config['qubit_ch'][0])
                   }
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
            # config['qubit_ch'] = config['qubit2_ch']
            # config['sigma'][1] = soccfg.us2cycles(0.3, gen_ch=config['qubit_ch'][1])
            # config['ro_gain'] = config['ro_gain']
            config['relax_delay'] = 1000
            config['reset_d'] = state[i]
            config["reset_threshold"] = int(config["threshold"]*config["ro_length"][0])
            # config['f_res'] = 8030.6
            # config['f_ge'] =4810
            print(config)
            rabi=Power_rabi_for_CR_effect_with_ZZ_cancelation.AmplitudeRabiProgram(soccfg, config)
            x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True)
            
            phase = np.angle(np.exp(1j*1)*(avgi[1]+1j*avgq[1]), deg =True)
            amp = np.abs(np.exp(1j*1)*(avgi[1]+1j*avgq[1]))
            vproj = (e_average - g_average)/np.abs(e_average - g_average)
            proj_v = avgi[1]+1j*avgq[1] - g_average
            proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
            fig, axes = plt.subplots(2,1,figsize=(7,7))
            axes[0].plot(x_pts, amp[0],'o-')
            axes[1].plot(x_pts, phase[0],'o-')
            
            xs=x_pts
            # ys= phase[0]
            # ys = proj
            ys = avgi[1][0]
            # ys = amp[0]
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
            plt.plot(xs, -rabi_fit(result.params, xs, 0), label='Fit, pi_amp=%.01f, contrast=%.04f, fluxonium in |%s>'%(result.params['period'].value/2, result.params['amp'].value*2, state[i]))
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
            
            QA = np.concatenate([expt_pts,amp[0], phase[0]])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_power_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)
        
        save_parameters(config, "_Power_Rabi")    
        
    elif single_shot_readout:
        for i in range(2):
            expt_cfg={
                    "start":start, "step":(end-start)//npts, "expts":npts, "reps": 1, 
                    "rounds":1000, "drive_length":4*(qubit_cfg['sigma'][1])+soccfg.us2cycles(0.5, gen_ch=config['qubit_ch'][0])
                   }
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
            # config['qubit_ch'] = config['qubit2_ch']
            config['sigma'][1] = soccfg.us2cycles(0.3, gen_ch=config['qubit_ch'][1])
            # config['ro_gain'] = config['ro_gain']
            config['relax_delay'] = 1000
            config['reset_d'] = state[i]
            config["reset_threshold"] = int(config["threshold"]*config["ro_length"][0])
            # config['f_res'] = 8030.6
            # config['f_ge'] =4810
            print(config)
            rabi=Power_rabi_for_CR_effect_with_ZZ_cancelation.AmplitudeRabiProgram(soccfg, config)
            x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True, threshold=[config['threshold'],config['threshold_trans']],angle=[0,0])
            
            phase = np.angle(np.exp(1j*1)*(avgi[1]+1j*avgq[1]), deg =True)
            amp = np.abs(np.exp(1j*1)*(avgi[1]+1j*avgq[1]))
            vproj = (e_average - g_average)/np.abs(e_average - g_average)
            proj_v = avgi[1]+1j*avgq[1] - g_average
            proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
            fig, axes = plt.subplots(2,1,figsize=(7,7))
            axes[0].plot(x_pts, amp[0],'o-')
            axes[1].plot(x_pts, phase[0],'o-')
            
            xs=x_pts
            # ys= phase[0]
            # ys = proj
            ys = avgi[1][0]
            # ys = amp[0]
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
            plt.plot(xs, -rabi_fit(result.params, xs, 0), label='Fit, pi_amp=%.01f, contrast=%.04f, fluxonium in |%s>'%(result.params['period'].value/2, result.params['amp'].value*2, state[i]))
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
            
            QA = np.concatenate([expt_pts,amp[0], phase[0]])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_power_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)
        
        save_parameters(config, "_Power_Rabi")    

# # %% Power_rabi_for_CR_effect_with_ZZ_cancelation_test

# if 1:# power rabi

#     from single_qubit import Power_rabi_for_CR_effect_with_ZZ_cancelation
#     start=500
#     end=30000
#     npts=100
    
#     state = ['e','g']
#     for i in range(2):
#         expt_cfg={
#                 "start":start, "step":(end-start)//npts, "expts":npts, "reps": 1, 
#                 "rounds":500, "drive_length":4*(qubit_cfg['sigma'][1])+soccfg.us2cycles(0.3, gen_ch=config['qubit_ch'][0])
#                }
#         config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
#         # config['qubit_ch'] = config['qubit2_ch']
#         # config['sigma'] = soccfg.us2cycles(0.3, gen_ch=config['qubit_ch'])
#         # config['ro_gain'] = config['ro_gain']
#         config['relax_delay'] = 1000
#         config['reset_d'] = state[i]
#         config["reset_threshold"] = int(config["threshold"]*config["ro_length"][0])
#         # config['f_res'] = 8030.6
#         # config['f_ge'] =4810
#         print(config)
#         rabi=Power_rabi_for_CR_effect_with_ZZ_cancelation.AmplitudeRabiProgram(soccfg, config)
#         x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True, threshold=[config['threshold'],config['threshold_trans']],angle=[0,0])
        
#         phase = np.angle(np.exp(1j*1)*(avgi[1]+1j*avgq[1]), deg =True)
#         amp = np.abs(np.exp(1j*1)*(avgi[1]+1j*avgq[1]))
#         vproj = (e_average - g_average)/np.abs(e_average - g_average)
#         proj_v = avgi[1]+1j*avgq[1] - g_average
#         proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
#         fig, axes = plt.subplots(2,1,figsize=(7,7))
#         axes[0].plot(x_pts, amp[0],'o-')
#         axes[1].plot(x_pts, phase[0],'o-')
        
#         xs=x_pts
#         # ys= phase[0]
#         # ys = proj
#         ys = avgi[1][0]
#         # ys = amp[0]
#         plt.figure()
#             # plt.plot(xs, -fit_amprabi(result.params, xs, 0.0))#, label=txt)
#         plt.plot(xs, ys, "-o",markersize=4)
#         plt.xlabel('amplitude')
#         plt.title('Power Rabi')
#         plt.show()
#         # print(result.params['period'].value//2)
        
        
#         # def fit_rabi(x, *p):
#         #     ofs, period, amplitude = p
#         #     est = ofs + amplitude * np.cos(2*np.pi*x /period)
#         #     return est
    
            
#         # params = [ amp.mean(),xs[-1]/0.3, (amp.max()-amp.min())/2]
#         # pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
#         # plt.plot(xs, fit_rabi(xs, *pres), label='pi_amp={:.10g} , contrast ={:.10g} '.format(pres[1]/2, pres[2]*2), )
#         # print(pres)
#         # plt.legend()
        
#         def rabi_fit(params, x, data):
#             '''
        
#             parameters:
#                ofs
#                amp
#                period
#             '''
        
#             cosine = np.cos(2 * np.pi * x / params['period'].value)
           
#             est = params['ofs'].value + params['amp'].value * cosine
#             return data - est
#         #
    
#         if ys[np.argmin(np.abs(xs))] < np.average(ys):
#             amp0 = -(np.max(ys) - np.min(ys)) / 2
#         else:
#             amp0 = (np.max(ys) - np.min(ys)) / 2
#         fftys = np.abs(np.fft.fft(ys - np.average(ys)))
#         fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
#         period0 = 1 / np.abs(fftfs[np.argmax(fftys)])    
#         params = lmfit.Parameters()
#         params.add('ofs', value=np.average(ys))
#         params.add('amp', value=amp0)
    
#         params.add('period', value=period0, min=0)
    
    
#     #    if meas.echotype == ECHO_NONE:
#     #
#     #        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
#     #
#     #    elif meas.echotype == ECHO_HAHN:
#     #        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
#         result = lmfit.minimize(rabi_fit, params, args=(xs, ys))
#     #    lmfit.report_fit(params)
#     #    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
#         lmfit.report_fit(result.params)
#         # fit_amps.append(result.params['amp'].value)
#         plt.plot(xs, -rabi_fit(result.params, xs, 0), label='Fit, pi_amp=%.01f, contrast=%.04f, fluxonium in |%s>'%(result.params['period'].value/2, result.params['amp'].value*2, state[i]))
#         plt.legend()
#         # fig.axes[0].set_ylabel('Intensity [AU]')
#         # fig.axes[0].set_xlabel('Time [us]')
#         # fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        
#         # bla
#         date = time.localtime()
#         fn = os.path.join(r'C:\_Data', 'images/%s_power_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
#         fdir = os.path.split(fn)[0]
#         if not os.path.isdir(fdir):
#             os.makedirs(fdir)
#         kwargs = dict()
#         plt.savefig(fn, **kwargs)
        
#         QA = np.concatenate([expt_pts,amp[0], phase[0]])
#         fn1 = os.path.join(r'C:\_Data', 'datas/%s_power_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
#         fdir = os.path.split(fn1)[0]
#         if not os.path.isdir(fdir):
#             os.makedirs(fdir)
#         kwargs = dict()
#         np.savetxt(fn1, QA)
    
#     save_parameters(config, "_Power_Rabi")    

#%% ZZ enhancement sweep with T2 measurement for CPhase gate

from single_qubit import ZZ_enhancement_sweep_with_T2_measurement_for_CPhase_gate

ZZ_enhance_freq_list = []
ZZ_enhance_gain_list = []
ZZ_enhance_phase_list = np.linspace(0,350,36)

for ZZ_enhance_freq in ZZ_enhance_freq_list:
    for ZZ_enhance_gain in ZZ_enhance_gain_list:
        for ZZ_enhance_phase in ZZ_enhance_phase_list:
            expt_cfg={"start": 0, "step": 0.3,
                      "phase_step": soccfg.deg2reg(6*360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
                      'N_echo': 1,
                     "expts":100,
                      "reps": 1, 
                      "rounds":2000,
                      # "cavity_length": soccfg.us2cycles(cfg["start"]+4, gen_ch=hw_cfg["ro_ch"]),
                      # "cav_length": soccfg.us2cycles((0.006+1200000/(cav_sweep/2.5+200)**3)*100+2, gen_ch=hw_cfg["ro_ch"]),
                      "cav_length": 2000,
                      "duration_time": soccfg.us2cycles(0.2, gen_ch=hw_cfg["ro_ch"]),
                      "ZZ_enhance_freq": ZZ_enhance_freq,
                      "ZZ_enhance_gain": ZZ_enhance_gain,
                      "ZZ_enhance_phase": ZZ_enhance_phase
                   }
            cfg = {**hw_cfg, **readout_cfg, **qubit_cfg, **stark_cfg, **expt_cfg}
            
            


#%%  Drag coeff optimization both sequence


import numpy as np
import matplotlib.pyplot as plt
import os
import time
from single_qubit import drag_coeff_optimization_with_active_reset
from scipy.odr import ODR, Model, Data, RealData
from sympy import symbols, Eq, solve



# Define alpha range
alpha_values = np.linspace(-60, 60, 21)  # 21 points from -2 to 2

# X is X_pi; Y is Y_pi; I is identity; 
# P is X_pi/2; p is Y_pi/2; N is X_-pi/2; n is Y_-pi/2
# Define sequences
sequence_1 = ['PY']  # X_pi/2 + Y_pi
sequence_2 = ['pX']  # Y_pi/2 + X_pi

# Experiment configuration (fixed parameters)
expt_cfg_base = {
    "reps": 1,
    "relax_delay": 10,
    "rounds": 2000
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


#%% repeated CR gate
if 1: #Qubit spectro
    from single_qubit import repeated_CR
    
    all_xy_gates_testcr = [
        'C',
        'CC',
        'CCC',
        'CCCC',
        'CCCCC',
        'CCCCCC',
        'CCCCCCC',
        'CCCCCCCC',
        'CCCCCCCCC',
        'CCCCCCCCCC',
        'CCCCCCCCCCC',

    ]
    
    gate = all_xy_gates_testcr
    # gate = all_xy_gates_5_testY

    
    expt_cfg={ "gate_type":gate, "reps": 1,
        "relax_delay":1000,"rounds": 20000,
        "use_active_reset": True,
        "DRAG_ramp": True,
        "stark_shift_tone": False,
        "reset_d": 'e',
        "left_e": False
        }
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs
    
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    print(cfg)
    sqf = repeated_CR.TwoqubitgatefidelityProgram(soccfg, cfg)
    avgi, avgq = sqf.acquire(soc, load_pulses=True,progress=True, threshold=[config['threshold'],config['threshold_trans']],angle=[0,0])

    # plt.figure()
    # plt.plot(np.linspace(1,len(gate),len(gate)),avgi[1])
    
    # plt.show()
    # for i in range(len(gate)):
        
    all_xy_avgi = avgi[1]


    avgi[1] = all_xy_avgi
    plt.figure()
    # plt.plot(np.linspace(1,len(gate),len(gate)),avgi[0],label='Experiment')
    # g_avg = -1.23
    # e_avg = 2.65
    g_avg = 0
    e_avg = 1
    half_avg = (g_avg+e_avg)/2
    # theory = np.array([g_avg,g_avg,g_avg,g_avg,g_avg,half_avg,half_avg,half_avg,half_avg,half_avg,half_avg,half_avg
    #           ,half_avg,half_avg,half_avg,half_avg,half_avg,g_avg,g_avg,g_avg,g_avg,e_avg,e_avg,e_avg]) # For all_xy_gates_2_new 

    plt.plot(np.linspace(1,len(gate),len(gate)),avgi[1],label='Experiment')
    plt.xlabel('Sequence number')
    plt.ylabel('Qubit population')
    plt.legend()
    plt.show()
        
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_Two_qubit_all_CR.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.array(gate)
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_Two_qubit_all_CR.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA, fmt="%s")
    
    QA = np.concatenate([avgi[1]])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_Two_qubit_all_CR.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)


#%% ALL XY CR
# Pulse sequence from Ebru
from single_qubit import CR_syndrome_check
expt_cfg={"reps": 1, "relax_delay":1000, "rounds": 20000,
    "use_active_reset": True,
    "DRAG_ramp": True,
    "stark_shift_tone": False,
    "reset_d": 'e',
    "left_e": False
    }
cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs

# config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
print(cfg)
sqf = CR_syndrome_check.syndromecheckProgram(soccfg, cfg)
avgi, avgq = sqf.acquire(soc, load_pulses=True,progress=True, threshold=[config['threshold'],config['threshold_trans']],angle=[0,0])




#%% Two qubit state tomography

from single_qubit import two_qubit_state_tomography_test
from single_qubit import two_qubit_confusion_matrix
import numpy.linalg


transmon_readout_first = False

active_reset_rate = 1 - 8.47e-2
transmon_g = 1 - 5.04e-2
state_matrix = np.array([[active_reset_rate*transmon_g, active_reset_rate*(1-transmon_g), (1-active_reset_rate)*transmon_g, (1-active_reset_rate)*(1-transmon_g)],
                         [active_reset_rate*(1-transmon_g),active_reset_rate*transmon_g,(1-active_reset_rate)*(1-transmon_g),(1-active_reset_rate)*transmon_g],
                         [(1-active_reset_rate)*transmon_g,(1-active_reset_rate)*(1-transmon_g),active_reset_rate*transmon_g,active_reset_rate*(1-transmon_g)],
                         [(1-active_reset_rate)*(1-transmon_g),(1-active_reset_rate)*transmon_g,active_reset_rate*(1-transmon_g),active_reset_rate*transmon_g]])

expt_cfg={
"reps":10000, "rounds":1, "relax_delay": 1000,
'drive_length':max(qubit_cfg['sigma'][0],qubit_cfg['sigma'][1])*4+soccfg.us2cycles(0.4),
'left_e':False,
"stark_shift_tone":False,
"active_reset":True,
"pump_d":'g',
"pumping":False,
"transmon_readout_first": transmon_readout_first

       }


# readout_cfg['f_res'] = sweep_item

# config['ro_gain'] = int(sweep_item2)
config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs

# config['ro_gain'][0] = 6000

print(config)
ssp=two_qubit_confusion_matrix.SSRProgram(soccfg, config)
i_f, q_f, i_t, q_t = ssp.acquire(soc, load_pulses=True,progress=True)

M1_f = i_f[:,0]
M2_f = i_f[:,1]
M3_f = i_f[:,2]
M4_f = i_f[:,3]
M1_t = i_t[:,0]
M2_t = i_t[:,1]
M3_t = i_t[:,2]
M4_t = i_t[:,3]

# confusion_matrix = []
component1 = (np.sum((M1_f<config['threshold'])&(M1_t<config['threshold_trans']))/config['reps'])
component2 = (np.sum((M2_f<config['threshold'])&(M2_t<config['threshold_trans']))/config['reps'])
component3 = (np.sum((M3_f<config['threshold'])&(M3_t<config['threshold_trans']))/config['reps'])
component4 = (np.sum((M4_f<config['threshold'])&(M4_t<config['threshold_trans']))/config['reps'])

component5 = (np.sum((M1_f<config['threshold'])&(M1_t>config['threshold_trans']))/config['reps'])
component6 = (np.sum((M2_f<config['threshold'])&(M2_t>config['threshold_trans']))/config['reps'])
component7 = (np.sum((M3_f<config['threshold'])&(M3_t>config['threshold_trans']))/config['reps'])
component8 = (np.sum((M4_f<config['threshold'])&(M4_t>config['threshold_trans']))/config['reps'])

component9 = (np.sum((M1_f>config['threshold'])&(M1_t<config['threshold_trans']))/config['reps'])
component10 = (np.sum((M2_f>config['threshold'])&(M2_t<config['threshold_trans']))/config['reps'])
component11 = (np.sum((M3_f>config['threshold'])&(M3_t<config['threshold_trans']))/config['reps'])
component12 = (np.sum((M4_f>config['threshold'])&(M4_t<config['threshold_trans']))/config['reps'])

component13 = (np.sum((M1_f>config['threshold'])&(M1_t>config['threshold_trans']))/config['reps'])
component14 = (np.sum((M2_f>config['threshold'])&(M2_t>config['threshold_trans']))/config['reps'])
component15 = (np.sum((M3_f>config['threshold'])&(M3_t>config['threshold_trans']))/config['reps'])
component16 = (np.sum((M4_f>config['threshold'])&(M4_t>config['threshold_trans']))/config['reps'])

confusion_matrix = np.array([[component1,component2,component3,component4],
                            [component5,component6,component7,component8],
                            [component9,component10,component11,component12],
                            [component13,component14,component15,component16]])

confusion_matrix = confusion_matrix @ np.linalg.inv(state_matrix)

# test_sequence = ['PX','CR'] # Each element includes two operations. First one for fluxonium and second one for transmon.
# test_sequence = ['nI','CR'] # Each element includes two operations. First one for fluxonium and second one for transmon.
test_sequence = ['CR'] # Each element includes two operations. First one for fluxonium and second one for transmon.
# test_sequence = ['PX'] # Each element includes two operations. First one for fluxonium and second one for transmon.
# test_sequence = ['II'] # Each element includes two operations. First one for fluxonium and second one for transmon.


Sgg=np.array([1, 0, 0, 0])
Sge=np.array([0, 1, 0, 0])
Seg=np.array([0, 0, 1, 0])
See=np.array([0, 0, 0, 1])
# Psi_ideal=1/np.sqrt(2)*(Sge+Seg)wwww
# Psi_ideal=1/np.sqrt(2)*(Sgg+See)
Psi_ideal=Sgg
# Psi_ideal=1/np.sqrt(2)*(Sge+See)


active_reset = True
left_e = False
pumping = False
DRAG_ramp = True
pump_d = 'g'
reset_d = 'g'
stark_shift_tone = False
CR_pulse_length = qubit_cfg["CR_pulse_length"]
CR_power = qubit_cfg['CR_power']
SD_power = qubit_cfg['SD_power']
SD_phase = qubit_cfg['SD_phase']

expt_cfg={"test_sequence":test_sequence, # soccfg.deg2reg(3*360/101/2, gen_ch=3)
    "reps":40000, 
    "rounds":1,
    "stark_shift_tone":stark_shift_tone,
    "pumping":pumping,
    "pump_d":pump_d,
    "active_reset":active_reset,
    "left_e":left_e,
    "DRAG_ramp":DRAG_ramp,
    "drive_length":soccfg.us2cycles(10),
    "CR_pulse_length":CR_pulse_length,
    "power":CR_power,
    "power_t":SD_power,
    "sele_phase":SD_phase,
    'reset_d':reset_d,
    "transmon_readout_first": transmon_readout_first
    }

config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
config['drive_length'] = np.sum(test_sequence=='CR')*(CR_pulse_length+4*4)+(len(test_sequence)-np.sum(test_sequence=='CR'))*max(qubit_cfg['sigma'][0],qubit_cfg['sigma'][1])*4 + soccfg.us2cycles(1)
# config['f_ge'][1] = 3802.67

print(config)
two_qubit_state_tomography_test = two_qubit_state_tomography_test.statetomographyProgram(soccfg, config)
i_f, q_f, i_t, q_t = two_qubit_state_tomography_test.acquire(soc, load_pulses=True, progress=True)#, threshold=[config['threshold'],config['threshold_trans']], angle=0)
# *readout_cfg["ro_length"]
# print(avgi)
M1_f = i_f[:,0]
M2_f = i_f[:,1]
M3_f = i_f[:,2]
M4_f = i_f[:,3]
M5_f = i_f[:,4]
M6_f = i_f[:,5]
M7_f = i_f[:,6]
M8_f = i_f[:,7]
M9_f = i_f[:,8]

M1_t = i_t[:,0]
M2_t = i_t[:,1]
M3_t = i_t[:,2]
M4_t = i_t[:,3]
M5_t = i_t[:,4]
M6_t = i_t[:,5]
M7_t = i_t[:,6]
M8_t = i_t[:,7]
M9_t = i_t[:,8]

M_1 = np.array([[np.sum((M1_f<config['threshold'])&(M1_t<config['threshold_trans'])), np.sum((M1_f<config['threshold'])&(M1_t>config['threshold_trans']))]
               ,[np.sum((M1_f>config['threshold'])&(M1_t<config['threshold_trans'])), np.sum((M1_f>config['threshold'])&(M1_t>config['threshold_trans']))]])
M_2 = np.array([[np.sum((M2_f<config['threshold'])&(M2_t<config['threshold_trans'])), np.sum((M2_f<config['threshold'])&(M2_t>config['threshold_trans']))]
               ,[np.sum((M2_f>config['threshold'])&(M2_t<config['threshold_trans'])), np.sum((M2_f>config['threshold'])&(M2_t>config['threshold_trans']))]])
M_3 = np.array([[np.sum((M3_f<config['threshold'])&(M3_t<config['threshold_trans'])), np.sum((M3_f<config['threshold'])&(M3_t>config['threshold_trans']))]
               ,[np.sum((M3_f>config['threshold'])&(M3_t<config['threshold_trans'])), np.sum((M3_f>config['threshold'])&(M3_t>config['threshold_trans']))]])
M_4 = np.array([[np.sum((M4_f<config['threshold'])&(M4_t<config['threshold_trans'])), np.sum((M4_f<config['threshold'])&(M4_t>config['threshold_trans']))]
               ,[np.sum((M4_f>config['threshold'])&(M4_t<config['threshold_trans'])), np.sum((M4_f>config['threshold'])&(M4_t>config['threshold_trans']))]])
M_5 = np.array([[np.sum((M5_f<config['threshold'])&(M5_t<config['threshold_trans'])), np.sum((M5_f<config['threshold'])&(M5_t>config['threshold_trans']))]
               ,[np.sum((M5_f>config['threshold'])&(M5_t<config['threshold_trans'])), np.sum((M5_f>config['threshold'])&(M5_t>config['threshold_trans']))]])
M_6 = np.array([[np.sum((M6_f<config['threshold'])&(M6_t<config['threshold_trans'])), np.sum((M6_f<config['threshold'])&(M6_t>config['threshold_trans']))]
               ,[np.sum((M6_f>config['threshold'])&(M6_t<config['threshold_trans'])), np.sum((M6_f>config['threshold'])&(M6_t>config['threshold_trans']))]])
M_7 = np.array([[np.sum((M7_f<config['threshold'])&(M7_t<config['threshold_trans'])), np.sum((M7_f<config['threshold'])&(M7_t>config['threshold_trans']))]
               ,[np.sum((M7_f>config['threshold'])&(M7_t<config['threshold_trans'])), np.sum((M7_f>config['threshold'])&(M7_t>config['threshold_trans']))]])
M_8 = np.array([[np.sum((M8_f<config['threshold'])&(M8_t<config['threshold_trans'])), np.sum((M8_f<config['threshold'])&(M8_t>config['threshold_trans']))]
               ,[np.sum((M8_f>config['threshold'])&(M8_t<config['threshold_trans'])), np.sum((M8_f>config['threshold'])&(M8_t>config['threshold_trans']))]])
M_9 = np.array([[np.sum((M9_f<config['threshold'])&(M9_t<config['threshold_trans'])), np.sum((M9_f<config['threshold'])&(M9_t>config['threshold_trans']))]
               ,[np.sum((M9_f>config['threshold'])&(M9_t<config['threshold_trans'])), np.sum((M9_f>config['threshold'])&(M9_t>config['threshold_trans']))]])
confusion_matrix_inv = np.linalg.inv(confusion_matrix)
state_matrix_inv = np.linalg.inv(state_matrix)

# confusion_matrix_inv = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
M_1 = (confusion_matrix_inv@np.transpose(M_1.flatten())@state_matrix_inv).reshape(2,2)
M_2 = (confusion_matrix_inv@np.transpose(M_2.flatten())@state_matrix_inv).reshape(2,2)
M_3 = (confusion_matrix_inv@np.transpose(M_3.flatten())@state_matrix_inv).reshape(2,2)
M_4 = (confusion_matrix_inv@np.transpose(M_4.flatten())@state_matrix_inv).reshape(2,2)
M_5 = (confusion_matrix_inv@np.transpose(M_5.flatten())@state_matrix_inv).reshape(2,2)
M_6 = (confusion_matrix_inv@np.transpose(M_6.flatten())@state_matrix_inv).reshape(2,2)
M_7 = (confusion_matrix_inv@np.transpose(M_7.flatten())@state_matrix_inv).reshape(2,2)
M_8 = (confusion_matrix_inv@np.transpose(M_8.flatten())@state_matrix_inv).reshape(2,2)
M_9 = (confusion_matrix_inv@np.transpose(M_9.flatten())@state_matrix_inv).reshape(2,2)



M_vector = (np.array([M_1, M_2, M_3, M_4, M_5, M_6, M_7, M_8, M_9])/config['reps'])
M_vector = M_vector.transpose(1,2,0).reshape(4*9) 

print(test_sequence)

from scipy.optimize import minimize
from scipy.linalg import sqrtm
from matplotlib import cm
from matplotlib.colors import Normalize



M_matrix2 = np.array([[1,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                                          #II_00
                      [1/2,	0,	1j/2,	0,	0,	0,	0,	0,	-1j/2,	0,	1/2,	0,	0,	0,	0,	0],                                              #XI_00
                    [1/2,	0,	-1/2,	0,	0,	0,	0,	0,	-1/2,	0,	1/2,	0,	0,	0,	0,	0],                                              #YI_00
                    [1/2,	1j/2,	0,	0,	-1j/2,	1/2,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                              #IX_00
                    [1/4,	1j/4,	1j/4,	-1/4,	-1j/4,	1/4,	1/4,	1j/4,	-1j/4,	1/4,	1/4,	1j/4,	-1/4,	-1j/4,	-1j/4,	1/4],#XX_00
                    [1/4,	1j/4,	-1/4,	-1j/4,	-1j/4,	1/4,	1j/4,	-1/4,	-1/4,	-1j/4,	1/4,	1j/4,	1j/4,	-1/4,	-1j/4,	1/4],#YX_00
                    [1/2,	-1/2,	0,	0,	-1/2,	1/2,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                              #IY_00
                    [1/4,	-1/4,	1j/4,	-1j/4,	-1/4,	1/4,	-1j/4,	1j/4,	-1j/4,	1j/4,	1/4,	-1/4,	1j/4,	-1j/4,	-1/4,	1/4],#XY_00
                    [1/4,	-1/4,	-1/4,	1/4,	-1/4,	1/4,	1/4,	-1/4,	-1/4,	1/4,	1/4,	-1/4,	1/4,	-1/4,	-1/4,	1/4],#YY_00 
                    
                    [0,	0,	0,	0,	0,	1,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                                              #II_01
                    [0,	0,	0,	0,	0,	1/2,	0,	1j/2,	0,	0,	0,	0,	0,	-1j/2,	0,	1/2],                                                #XI_01
                    [0,	0,	0,	0,	0,	1/2,	0,	-1/2,	0,	0,	0,	0,	0,	-1/2,	0,	1/2],                                                #YI_01
                    [1/2,	-1j/2,	0,	0,	1j/2,	1/2,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                              #IX_01
                    [1/4,	-1j/4,	1j/4,	1/4,	1j/4,	1/4,	-1/4,	1j/4,	-1j/4,	-1/4,	1/4,	-1j/4,	1/4,	-1j/4,	1j/4,	1/4],#XX_01
                    [1/4,	-1j/4,	-1/4,	1j/4,	1j/4,	1/4,	-1j/4,	-1/4,	-1/4,	1j/4,	1/4,	-1j/4,	-1j/4,	-1/4,	1j/4,	1/4],#YX_01
                    [1/2,	1/2,	0,	0,	1/2,	1/2,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                              #IY_01
                    [1/4,	1/4,	1j/4,	1j/4,	1/4,	1/4,	1j/4,	1j/4,	-1j/4,	-1j/4,	1/4,	1/4,	-1j/4,	-1j/4,	1/4,	1/4],#XY_01
                    [1/4,	1/4,	-1/4,	-1/4,	1/4,	1/4,	-1/4,	-1/4,	-1/4,	-1/4,	1/4,	1/4,	-1/4,	-1/4,	1/4,	1/4],#YY_01
                    
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1,	0,	0,	0,	0,	0],                                                              #II_10
                    [1/2,	0,	-1j/2,	0,	0,	0,	0,	0,	1j/2,	0,	1/2,	0,	0,	0,	0,	0],                                              #XI_10
                    [1/2,	0,	1/2,	0,	0,	0,	0,	0,	1/2,	0,	1/2,	0,	0,	0,	0,	0],                                              #YI_10
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1/2,	1j/2,	0,	0,	-1j/2,	1/2],                                                #IX_10
                    [1/4,	1j/4,	-1j/4,	1/4,	-1j/4,	1/4,	-1/4,	-1j/4,	1j/4,	-1/4,	1/4,	1j/4,	1/4,	1j/4,	-1j/4,	1/4],#XX_10
                    [1/4,	1j/4,	1/4,	1j/4,	-1j/4,	1/4,	-1j/4,	1/4,	1/4,	1j/4,	1/4,	1j/4,	-1j/4,	1/4,	-1j/4,	1/4],#YX_10
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1/2,	-1/2,	0,	0,	-1/2,	1/2],                                                #IY_10
                    [1/4,	-1/4,	-1j/4,	1j/4,	-1/4,	1/4,	1j/4,	-1j/4,	1j/4,	-1j/4,	1/4,	-1/4,	-1j/4,	1j/4,	-1/4,	1/4],#XY_10
                    [1/4,   -1/4,	1/4,	-1/4,	-1/4,	1/4,	-1/4,	1/4,	1/4,	-1/4,	1/4,	-1/4,	-1/4,	1/4,	-1/4,	1/4],#YY_10
                    
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1],                                                              #II_11
                    [0,	0,	0,	0,	0,	1/2,	0,	-1j/2,	0,	0,	0,	0,	0,	1j/2,	0,	1/2],                                                #XI_11
                    [0,	0,	0,	0,	0,	1/2,	0,	1/2,	0,	0,	0,	0,	0,	1/2,	0,	1/2],                                                #YI_11
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1/2,	-1j/2,	0,	0,	1j/2,	1/2],                                                #IX_11
                    [1/4,	-1j/4,	-1j/4,	-1/4,	1j/4,	1/4,	1/4,	-1j/4,	1j/4,	1/4,	1/4,	-1j/4,	-1/4,	1j/4,	1j/4,	1/4],#XX_11
                    [1/4,	-1j/4,	1/4,	-1j/4,	1j/4,	1/4,	1j/4,	1/4,	1/4,	-1j/4,	1/4,	-1j/4,	1j/4,	1/4,	1j/4,	1/4],#YX_11
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1/2,	1/2,	0,	0,	1/2,	1/2],                                                #IY_11
                    [1/4,	1/4,	-1j/4,	-1j/4,	1/4,	1/4,	-1j/4,	-1j/4,	1j/4,	1j/4,	1/4,	1/4,	1j/4,	1j/4,	1/4,	1/4],#XY_11
                    [1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4]])#YY_11



r_min, r_max = -1, 1
maxiter=5000
def func(coeffs):
           
    coeffs = np.array(coeffs).reshape(-1,1)
    coedds = real_to_complex(coeffs)
    left = M_vector
    right = M_matrix2.dot(coeffs).reshape(-1)
    
    return np.sum(np.abs(left-right).reshape(-1)**2)


def real_to_complex(z):      # real vector of length 2n -> complex of length n
    return z[:len(z)//2] + 1j * z[len(z)//2:]

def complex_to_real(z):      # complex vector of length n -> real of length 2n
    return np.concatenate((np.real(z), np.imag(z)))

def fidelity(rho, sigma):
    # Compute sqrt of rho
    sqrt_rho = sqrtm(rho)
    
    # Intermediate product
    product = sqrt_rho @ sigma @ sqrt_rho

    # sqrt of the product
    sqrt_product = sqrtm(product)

    # Trace and square
    fid = np.trace(sqrt_product)
    return np.real(fid)**2  # fidelity is real; remove small imaginary error

res = minimize(lambda z: func(real_to_complex(z)), x0=complex_to_real(np.ones(16)*0.5 + 0.0j))
components = real_to_complex(res.x)


I = np.eye(2)
X = np.array([[0,1], [1,0]]) 
Y = np.array([[0,-1j], [1j,0]]) 
Z = np.array([[1,0], [0,-1]]) 

II = np.kron(I,I)
IX, IY, IZ = np.kron(I,X), np.kron(I,Y), np.kron(I,Z)
XI, YI, ZI = np.kron(X,I), np.kron(Y,I), np.kron(Z,I)
XX, YX, ZX = np.kron(X,X), np.kron(Y,X), np.kron(Z,X)
XY, YY, ZY = np.kron(X,Y), np.kron(Y,Y), np.kron(Z,Y)
XZ, YZ, ZZ = np.kron(X,Z), np.kron(Y,Z), np.kron(Z,Z) 
paulis =  ['00', '01', '10', '11'] 
    
rho_list = []
rho_o= np.array([[components[0],components[1],components[2],components[3]],
                [components[4],components[5],components[6],components[7]],
                [components[8],components[9],components[10],components[11]],
                [components[12],components[13],components[14],components[15]]])

rho=rho_o               
# Sgg=np.array([1, 0, 0, 0])
# Sge=np.array([0, 1, 0, 0])
# Seg=np.array([0, 0, 1, 0])
# See=np.array([0, 0, 0, 1])

# # Psi_ideal=(Seg+1j*Sgf)/np.sqrt(2)
# Psi_ideal=Seg
rhoS = np.outer(Psi_ideal, np.conj(Psi_ideal))
DATA_SAVE=np.column_stack([rho_o,rhoS])                     

Fidelity=fidelity(rhoS, rho_o)

Fx=round(Fidelity,3)
print("fidelity=",Fx)
paulis = ['gg', 'ge', 'eg', 'ee']  # Updated labels

labels = ['gg', 'ge', 'eg', 'ee']
# Bar coordinates
_x = np.arange(4)
_y = np.arange(4)
_xx, _yy = np.meshgrid(_x, _y)
x, y = _xx.ravel(), _yy.ravel()
bottom = np.zeros_like(x)
width = depth = 0.9

# Normalize color scale to cover both real and imaginary parts
z_real = np.real(rho).ravel()
z_imag = np.imag(rho).ravel()
z_combined = np.concatenate([z_real, z_imag])
vmax = max(abs(z_combined))
norm = Normalize(vmin=-vmax, vmax=vmax)
cmap = cm.seismic

# --- Plot ---
fig = plt.figure(figsize=(12, 8))
fig.suptitle(r'test sequence%s, QST Fidelity=%s'%(test_sequence,Fx), fontsize=14)#, weight='bold')
# fig.suptitle(r'Ideal state of Checking and Data1 qubit: $|gf\rangle$, QST Fidelity=%s'%(Fx), fontsize=14)#, weight='bold') #test

ax1 = fig.add_subplot(121, projection='3d')
colors_real = cmap(norm(z_real))
ax1.bar3d(x, y, bottom, width, depth, z_real, color=colors_real, edgecolor='black', linewidth=0.4, shade=False)
ax1.set_title(f'Real', fontsize=12)
ax1.set_xticks(np.arange(4) + 0.45)
ax1.set_yticks(np.arange(4) + 0.45)
ax1.set_xticklabels(labels, fontsize=10)
ax1.set_yticklabels(labels, fontsize=10)
ax1.set_zlim([-vmax - 0.05, vmax + 0.05])
# ax1.set_xlabel('Ket', labelpad=8)
# ax1.set_ylabel('Bra', labelpad=8)
ax1.set_zlabel('Re(ρ)', labelpad=10)
ax1.view_init(elev=25, azim=-60)

ax2 = fig.add_subplot(122, projection='3d')
colors_imag = cmap(norm(z_imag))
ax2.bar3d(x, y, bottom, width, depth, z_imag, color=colors_imag, edgecolor='black', linewidth=0.4, shade=False)
ax2.set_title('Imaginary', fontsize=12)
ax2.set_xticks(np.arange(4) + 0.45)
ax2.set_yticks(np.arange(4) + 0.45)
ax2.set_xticklabels(labels, fontsize=10)
ax2.set_yticklabels(labels, fontsize=10)
ax2.set_zlim([-vmax - 0.05, vmax + 0.05])
# ax2.set_xlabel('Ket', labelpad=8)
# ax2.set_ylabel('Bra', labelpad=8)
ax2.set_zlabel('Im(ρ)', labelpad=10)
ax2.view_init(elev=25, azim=-60)

sm = cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])  # dummy array for colorbar
cbar = fig.colorbar(sm, ax=[ax1, ax2], shrink=0.6, aspect=30, pad=0.05, orientation='horizontal', location='bottom')
cbar.set_label('Amplitude', fontsize=10)

plt.subplots_adjust(left=0.07, right=0.93, top=0.9, bottom=0.3, wspace=0.3)

plt.show()


date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_QST.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

       
fn2 = os.path.join(r'C:\_Data', 'datas/%s_datASS.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn2)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn2, DATA_SAVE)


print("rho=\n",np.round(rho,3))


#%% Two qubit state tomography confusion matrix by throwing half population (not able to see better confusion matrix)

from single_qubit import two_qubit_state_tomography_test_perfect_initialization
from single_qubit import two_qubit_confusion_matrix_perfect_initialization
import numpy.linalg


transmon_readout_first = True

expt_cfg={
"reps":5000, "rounds":1, "relax_delay": 1000,
'drive_length':max(qubit_cfg['sigma'][0],qubit_cfg['sigma'][1])*4+soccfg.us2cycles(0.4),
'left_e':False,
"transmon_readout_first": transmon_readout_first

       }


# readout_cfg['f_res'] = sweep_item

# config['ar_delay'] = 3
config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
config['ar_delay'] = 3

# config['ro_gain'][0] = 6000

print(config)
ssp=two_qubit_confusion_matrix_perfect_initialization.SSRProgram(soccfg, config)
i_f, q_f, i_t, q_t = ssp.acquire(soc, load_pulses=True,progress=True)

M1_f_ini = i_f[:,0]
M1_f = i_f[:,1]
M2_f_ini = i_f[:,2]
M2_f = i_f[:,3]
M3_f_ini = i_f[:,4]
M3_f = i_f[:,5]
M4_f_ini = i_f[:,6]
M4_f = i_f[:,7]

M1_t_ini = i_t[:,0]
M1_t = i_t[:,1]
M2_t_ini = i_t[:,2]
M2_t = i_t[:,3]
M3_t_ini = i_t[:,4]
M3_t = i_t[:,5]
M4_t_ini = i_t[:,6]
M4_t = i_t[:,7]

# component1 = (np.sum((M1_f<config['threshold'])&(M1_t<config['threshold_trans']))/config['reps'])
# component2 = (np.sum((M2_f<config['threshold'])&(M2_t<config['threshold_trans']))/config['reps'])
# component3 = (np.sum((M3_f<config['threshold'])&(M3_t<config['threshold_trans']))/config['reps'])
# component4 = (np.sum((M4_f<config['threshold'])&(M4_t<config['threshold_trans']))/config['reps'])

# component5 = (np.sum((M1_f<config['threshold'])&(M1_t>config['threshold_trans']))/config['reps'])
# component6 = (np.sum((M2_f<config['threshold'])&(M2_t>config['threshold_trans']))/config['reps'])
# component7 = (np.sum((M3_f<config['threshold'])&(M3_t>config['threshold_trans']))/config['reps'])
# component8 = (np.sum((M4_f<config['threshold'])&(M4_t>config['threshold_trans']))/config['reps'])

# component9 = (np.sum((M1_f>config['threshold'])&(M1_t<config['threshold_trans']))/config['reps'])
# component10 = (np.sum((M2_f>config['threshold'])&(M2_t<config['threshold_trans']))/config['reps'])
# component11 = (np.sum((M3_f>config['threshold'])&(M3_t<config['threshold_trans']))/config['reps'])
# component12 = (np.sum((M4_f>config['threshold'])&(M4_t<config['threshold_trans']))/config['reps'])

# component13 = (np.sum((M1_f>config['threshold'])&(M1_t>config['threshold_trans']))/config['reps'])
# component14 = (np.sum((M2_f>config['threshold'])&(M2_t>config['threshold_trans']))/config['reps'])
# component15 = (np.sum((M3_f>config['threshold'])&(M3_t>config['threshold_trans']))/config['reps'])
# component16 = (np.sum((M4_f>config['threshold'])&(M4_t>config['threshold_trans']))/config['reps'])

# confusion_matrix = []
component1 = (np.sum((M1_f_ini<config['threshold'])&(M1_f<config['threshold'])&(M1_t_ini<config['threshold_trans'])&(M1_t<config['threshold_trans']))/np.sum((M1_f_ini<config['threshold'])&(M1_t_ini<config['threshold_trans'])))
component2 = (np.sum((M2_f_ini<config['threshold'])&(M2_f<config['threshold'])&(M2_t_ini>config['threshold_trans'])&(M2_t<config['threshold_trans']))/np.sum((M2_f_ini<config['threshold'])&(M2_t_ini>config['threshold_trans'])))
component3 = (np.sum((M3_f_ini>config['threshold'])&(M3_f<config['threshold'])&(M3_t_ini<config['threshold_trans'])&(M3_t<config['threshold_trans']))/np.sum((M3_f_ini>config['threshold'])&(M3_t_ini<config['threshold_trans'])))
component4 = (np.sum((M4_f_ini>config['threshold'])&(M4_f<config['threshold'])&(M4_t_ini>config['threshold_trans'])&(M4_t<config['threshold_trans']))/np.sum((M4_f_ini>config['threshold'])&(M4_t_ini>config['threshold_trans'])))

component5 = (np.sum((M1_f_ini<config['threshold'])&(M1_f<config['threshold'])&(M1_t_ini<config['threshold_trans'])&(M1_t>config['threshold_trans']))/np.sum((M1_f_ini<config['threshold'])&(M1_t_ini<config['threshold_trans'])))
component6 = (np.sum((M2_f_ini<config['threshold'])&(M2_f<config['threshold'])&(M2_t_ini>config['threshold_trans'])&(M2_t>config['threshold_trans']))/np.sum((M2_f_ini<config['threshold'])&(M2_t_ini>config['threshold_trans'])))
component7 = (np.sum((M3_f_ini>config['threshold'])&(M3_f<config['threshold'])&(M3_t_ini<config['threshold_trans'])&(M3_t>config['threshold_trans']))/np.sum((M3_f_ini>config['threshold'])&(M3_t_ini<config['threshold_trans'])))
component8 = (np.sum((M4_f_ini>config['threshold'])&(M4_f<config['threshold'])&(M4_t_ini>config['threshold_trans'])&(M4_t>config['threshold_trans']))/np.sum((M4_f_ini>config['threshold'])&(M4_t_ini>config['threshold_trans'])))

component9 = (np.sum((M1_f_ini<config['threshold'])&(M1_f>config['threshold'])&(M1_t_ini<config['threshold_trans'])&(M1_t<config['threshold_trans']))/np.sum((M1_f_ini<config['threshold'])&(M1_t_ini<config['threshold_trans'])))
component10 = (np.sum((M2_f_ini<config['threshold'])&(M2_f>config['threshold'])&(M2_t_ini>config['threshold_trans'])&(M2_t<config['threshold_trans']))/np.sum((M2_f_ini<config['threshold'])&(M2_t_ini>config['threshold_trans'])))
component11 = (np.sum((M3_f_ini>config['threshold'])&(M3_f>config['threshold'])&(M3_t_ini<config['threshold_trans'])&(M3_t<config['threshold_trans']))/np.sum((M3_f_ini>config['threshold'])&(M3_t_ini<config['threshold_trans'])))
component12 = (np.sum((M4_f_ini>config['threshold'])&(M4_f>config['threshold'])&(M4_t_ini>config['threshold_trans'])&(M4_t<config['threshold_trans']))/np.sum((M4_f_ini>config['threshold'])&(M4_t_ini>config['threshold_trans'])))

component13 = (np.sum((M1_f_ini<config['threshold'])&(M1_f>config['threshold'])&(M1_t_ini<config['threshold_trans'])&(M1_t>config['threshold_trans']))/np.sum((M1_f_ini<config['threshold'])&(M1_t_ini<config['threshold_trans'])))
component14 = (np.sum((M2_f_ini<config['threshold'])&(M2_f>config['threshold'])&(M2_t_ini>config['threshold_trans'])&(M2_t>config['threshold_trans']))/np.sum((M2_f_ini<config['threshold'])&(M2_t_ini>config['threshold_trans'])))
component15 = (np.sum((M3_f_ini>config['threshold'])&(M3_f>config['threshold'])&(M3_t_ini<config['threshold_trans'])&(M3_t>config['threshold_trans']))/np.sum((M3_f_ini>config['threshold'])&(M3_t_ini<config['threshold_trans'])))
component16 = (np.sum((M4_f_ini>config['threshold'])&(M4_f>config['threshold'])&(M4_t_ini>config['threshold_trans'])&(M4_t>config['threshold_trans']))/np.sum((M4_f_ini>config['threshold'])&(M4_t_ini>config['threshold_trans'])))

confusion_matrix = np.array([[component1,component2,component3,component4],
                            [component5,component6,component7,component8],
                            [component9,component10,component11,component12],
                            [component13,component14,component15,component16]])

# test_sequence = ['PX','CR'] # Each element includes two operations. First one for fluxonium and second one for transmon.
# test_sequence = ['nI','CR'] # Each element includes two operations. First one for fluxonium and second one for transmon.
test_sequence = ['CR'] # Each element includes two operations. First one for fluxonium and second one for transmon.
# test_sequence = ['PX'] # Each element includes two operations. First one for fluxonium and second one for transmon.
# test_sequence = ['II'] # Each element includes two operations. First one for fluxonium and second one for transmon.


Sgg=np.array([1, 0, 0, 0])
Sge=np.array([0, 1, 0, 0])
Seg=np.array([0, 0, 1, 0])
See=np.array([0, 0, 0, 1])
# Psi_ideal=1/np.sqrt(2)*(Sge+Seg)
# Psi_ideal=1/np.sqrt(2)*(Sgg+See)
Psi_ideal=See
# Psi_ideal=1/np.sqrt(2)*(Sge+See)



active_reset = True
left_e = False
pumping = False
DRAG_ramp = True
pump_d = 'g'
reset_d = 'e'
stark_shift_tone = False
CR_pulse_length = qubit_cfg["CR_pulse_length"]
CR_power = qubit_cfg['CR_power']
SD_power = qubit_cfg['SD_power']
SD_phase = qubit_cfg['SD_phase']

expt_cfg={"test_sequence":test_sequence, # soccfg.deg2reg(3*360/101/2, gen_ch=3)
    "reps": 5000, 
    "rounds":1,
    "stark_shift_tone":stark_shift_tone,
    "pumping":pumping,
    "pump_d":pump_d,
    "active_reset":active_reset,
    "left_e":left_e,
    "DRAG_ramp":DRAG_ramp,
    "drive_length":soccfg.us2cycles(10),
    "CR_pulse_length":CR_pulse_length,
    "power":CR_power,
    "power_t":SD_power,
    "sele_phase":SD_phase,
    'reset_d':reset_d,
    "transmon_readout_first": transmon_readout_first
    }

config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
config['drive_length'] = np.sum(test_sequence=='CR')*(CR_pulse_length+4*4)+(len(test_sequence)-np.sum(test_sequence=='CR'))*max(qubit_cfg['sigma'][0],qubit_cfg['sigma'][1])*4 + soccfg.us2cycles(1)
# config['f_ge'][1] = 3802.67

print(config)
two_qubit_state_tomography_test = two_qubit_state_tomography_test.statetomographyProgram(soccfg, config)
i_f, q_f, i_t, q_t = two_qubit_state_tomography_test.acquire(soc, load_pulses=True, progress=True)#, threshold=[config['threshold'],config['threshold_trans']], angle=0)
# *readout_cfg["ro_length"]
# print(avgi)
M1_f = i_f[:,0]
M2_f = i_f[:,1]
M3_f = i_f[:,2]
M4_f = i_f[:,3]
M5_f = i_f[:,4]
M6_f = i_f[:,5]
M7_f = i_f[:,6]
M8_f = i_f[:,7]
M9_f = i_f[:,8]

M1_t = i_t[:,0]
M2_t = i_t[:,1]
M3_t = i_t[:,2]
M4_t = i_t[:,3]
M5_t = i_t[:,4]
M6_t = i_t[:,5]
M7_t = i_t[:,6]
M8_t = i_t[:,7]
M9_t = i_t[:,8]

M_1 = np.array([[np.sum((M1_f<config['threshold'])&(M1_t<config['threshold_trans'])), np.sum((M1_f<config['threshold'])&(M1_t>config['threshold_trans']))]
               ,[np.sum((M1_f>config['threshold'])&(M1_t<config['threshold_trans'])), np.sum((M1_f>config['threshold'])&(M1_t>config['threshold_trans']))]])
M_2 = np.array([[np.sum((M2_f<config['threshold'])&(M2_t<config['threshold_trans'])), np.sum((M2_f<config['threshold'])&(M2_t>config['threshold_trans']))]
               ,[np.sum((M2_f>config['threshold'])&(M2_t<config['threshold_trans'])), np.sum((M2_f>config['threshold'])&(M2_t>config['threshold_trans']))]])
M_3 = np.array([[np.sum((M3_f<config['threshold'])&(M3_t<config['threshold_trans'])), np.sum((M3_f<config['threshold'])&(M3_t>config['threshold_trans']))]
               ,[np.sum((M3_f>config['threshold'])&(M3_t<config['threshold_trans'])), np.sum((M3_f>config['threshold'])&(M3_t>config['threshold_trans']))]])
M_4 = np.array([[np.sum((M4_f<config['threshold'])&(M4_t<config['threshold_trans'])), np.sum((M4_f<config['threshold'])&(M4_t>config['threshold_trans']))]
               ,[np.sum((M4_f>config['threshold'])&(M4_t<config['threshold_trans'])), np.sum((M4_f>config['threshold'])&(M4_t>config['threshold_trans']))]])
M_5 = np.array([[np.sum((M5_f<config['threshold'])&(M5_t<config['threshold_trans'])), np.sum((M5_f<config['threshold'])&(M5_t>config['threshold_trans']))]
               ,[np.sum((M5_f>config['threshold'])&(M5_t<config['threshold_trans'])), np.sum((M5_f>config['threshold'])&(M5_t>config['threshold_trans']))]])
M_6 = np.array([[np.sum((M6_f<config['threshold'])&(M6_t<config['threshold_trans'])), np.sum((M6_f<config['threshold'])&(M6_t>config['threshold_trans']))]
               ,[np.sum((M6_f>config['threshold'])&(M6_t<config['threshold_trans'])), np.sum((M6_f>config['threshold'])&(M6_t>config['threshold_trans']))]])
M_7 = np.array([[np.sum((M7_f<config['threshold'])&(M7_t<config['threshold_trans'])), np.sum((M7_f<config['threshold'])&(M7_t>config['threshold_trans']))]
               ,[np.sum((M7_f>config['threshold'])&(M7_t<config['threshold_trans'])), np.sum((M7_f>config['threshold'])&(M7_t>config['threshold_trans']))]])
M_8 = np.array([[np.sum((M8_f<config['threshold'])&(M8_t<config['threshold_trans'])), np.sum((M8_f<config['threshold'])&(M8_t>config['threshold_trans']))]
               ,[np.sum((M8_f>config['threshold'])&(M8_t<config['threshold_trans'])), np.sum((M8_f>config['threshold'])&(M8_t>config['threshold_trans']))]])
M_9 = np.array([[np.sum((M9_f<config['threshold'])&(M9_t<config['threshold_trans'])), np.sum((M9_f<config['threshold'])&(M9_t>config['threshold_trans']))]
               ,[np.sum((M9_f>config['threshold'])&(M9_t<config['threshold_trans'])), np.sum((M9_f>config['threshold'])&(M9_t>config['threshold_trans']))]])
confusion_matrix_inv = np.linalg.inv(confusion_matrix)

# confusion_matrix_inv = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
M_1 = (confusion_matrix_inv@np.transpose(M_1.flatten())).reshape(2,2)
M_2 = (confusion_matrix_inv@np.transpose(M_2.flatten())).reshape(2,2)
M_3 = (confusion_matrix_inv@np.transpose(M_3.flatten())).reshape(2,2)
M_4 = (confusion_matrix_inv@np.transpose(M_4.flatten())).reshape(2,2)
M_5 = (confusion_matrix_inv@np.transpose(M_5.flatten())).reshape(2,2)
M_6 = (confusion_matrix_inv@np.transpose(M_6.flatten())).reshape(2,2)
M_7 = (confusion_matrix_inv@np.transpose(M_7.flatten())).reshape(2,2)
M_8 = (confusion_matrix_inv@np.transpose(M_8.flatten())).reshape(2,2)
M_9 = (confusion_matrix_inv@np.transpose(M_9.flatten())).reshape(2,2)



M_vector = (np.array([M_1, M_2, M_3, M_4, M_5, M_6, M_7, M_8, M_9])/config['reps'])
M_vector = M_vector.transpose(1,2,0).reshape(4*9) 

print(test_sequence)

from scipy.optimize import minimize
from scipy.linalg import sqrtm
from matplotlib import cm
from matplotlib.colors import Normalize



M_matrix2 = np.array([[1,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                                          #II_00
                      [1/2,	0,	1j/2,	0,	0,	0,	0,	0,	-1j/2,	0,	1/2,	0,	0,	0,	0,	0],                                              #XI_00
                    [1/2,	0,	-1/2,	0,	0,	0,	0,	0,	-1/2,	0,	1/2,	0,	0,	0,	0,	0],                                              #YI_00
                    [1/2,	1j/2,	0,	0,	-1j/2,	1/2,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                              #IX_00
                    [1/4,	1j/4,	1j/4,	-1/4,	-1j/4,	1/4,	1/4,	1j/4,	-1j/4,	1/4,	1/4,	1j/4,	-1/4,	-1j/4,	-1j/4,	1/4],#XX_00
                    [1/4,	1j/4,	-1/4,	-1j/4,	-1j/4,	1/4,	1j/4,	-1/4,	-1/4,	-1j/4,	1/4,	1j/4,	1j/4,	-1/4,	-1j/4,	1/4],#YX_00
                    [1/2,	-1/2,	0,	0,	-1/2,	1/2,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                              #IY_00
                    [1/4,	-1/4,	1j/4,	-1j/4,	-1/4,	1/4,	-1j/4,	1j/4,	-1j/4,	1j/4,	1/4,	-1/4,	1j/4,	-1j/4,	-1/4,	1/4],#XY_00
                    [1/4,	-1/4,	-1/4,	1/4,	-1/4,	1/4,	1/4,	-1/4,	-1/4,	1/4,	1/4,	-1/4,	1/4,	-1/4,	-1/4,	1/4],#YY_00 
                    
                    [0,	0,	0,	0,	0,	1,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                                              #II_01
                    [0,	0,	0,	0,	0,	1/2,	0,	1j/2,	0,	0,	0,	0,	0,	-1j/2,	0,	1/2],                                                #XI_01
                    [0,	0,	0,	0,	0,	1/2,	0,	-1/2,	0,	0,	0,	0,	0,	-1/2,	0,	1/2],                                                #YI_01
                    [1/2,	-1j/2,	0,	0,	1j/2,	1/2,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                              #IX_01
                    [1/4,	-1j/4,	1j/4,	1/4,	1j/4,	1/4,	-1/4,	1j/4,	-1j/4,	-1/4,	1/4,	-1j/4,	1/4,	-1j/4,	1j/4,	1/4],#XX_01
                    [1/4,	-1j/4,	-1/4,	1j/4,	1j/4,	1/4,	-1j/4,	-1/4,	-1/4,	1j/4,	1/4,	-1j/4,	-1j/4,	-1/4,	1j/4,	1/4],#YX_01
                    [1/2,	1/2,	0,	0,	1/2,	1/2,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                              #IY_01
                    [1/4,	1/4,	1j/4,	1j/4,	1/4,	1/4,	1j/4,	1j/4,	-1j/4,	-1j/4,	1/4,	1/4,	-1j/4,	-1j/4,	1/4,	1/4],#XY_01
                    [1/4,	1/4,	-1/4,	-1/4,	1/4,	1/4,	-1/4,	-1/4,	-1/4,	-1/4,	1/4,	1/4,	-1/4,	-1/4,	1/4,	1/4],#YY_01
                    
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1,	0,	0,	0,	0,	0],                                                              #II_10
                    [1/2,	0,	-1j/2,	0,	0,	0,	0,	0,	1j/2,	0,	1/2,	0,	0,	0,	0,	0],                                              #XI_10
                    [1/2,	0,	1/2,	0,	0,	0,	0,	0,	1/2,	0,	1/2,	0,	0,	0,	0,	0],                                              #YI_10
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1/2,	1j/2,	0,	0,	-1j/2,	1/2],                                                #IX_10
                    [1/4,	1j/4,	-1j/4,	1/4,	-1j/4,	1/4,	-1/4,	-1j/4,	1j/4,	-1/4,	1/4,	1j/4,	1/4,	1j/4,	-1j/4,	1/4],#XX_10
                    [1/4,	1j/4,	1/4,	1j/4,	-1j/4,	1/4,	-1j/4,	1/4,	1/4,	1j/4,	1/4,	1j/4,	-1j/4,	1/4,	-1j/4,	1/4],#YX_10
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1/2,	-1/2,	0,	0,	-1/2,	1/2],                                                #IY_10
                    [1/4,	-1/4,	-1j/4,	1j/4,	-1/4,	1/4,	1j/4,	-1j/4,	1j/4,	-1j/4,	1/4,	-1/4,	-1j/4,	1j/4,	-1/4,	1/4],#XY_10
                    [1/4,   -1/4,	1/4,	-1/4,	-1/4,	1/4,	-1/4,	1/4,	1/4,	-1/4,	1/4,	-1/4,	-1/4,	1/4,	-1/4,	1/4],#YY_10
                    
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1],                                                              #II_11
                    [0,	0,	0,	0,	0,	1/2,	0,	-1j/2,	0,	0,	0,	0,	0,	1j/2,	0,	1/2],                                                #XI_11
                    [0,	0,	0,	0,	0,	1/2,	0,	1/2,	0,	0,	0,	0,	0,	1/2,	0,	1/2],                                                #YI_11
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1/2,	-1j/2,	0,	0,	1j/2,	1/2],                                                #IX_11
                    [1/4,	-1j/4,	-1j/4,	-1/4,	1j/4,	1/4,	1/4,	-1j/4,	1j/4,	1/4,	1/4,	-1j/4,	-1/4,	1j/4,	1j/4,	1/4],#XX_11
                    [1/4,	-1j/4,	1/4,	-1j/4,	1j/4,	1/4,	1j/4,	1/4,	1/4,	-1j/4,	1/4,	-1j/4,	1j/4,	1/4,	1j/4,	1/4],#YX_11
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1/2,	1/2,	0,	0,	1/2,	1/2],                                                #IY_11
                    [1/4,	1/4,	-1j/4,	-1j/4,	1/4,	1/4,	-1j/4,	-1j/4,	1j/4,	1j/4,	1/4,	1/4,	1j/4,	1j/4,	1/4,	1/4],#XY_11
                    [1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4]])#YY_11



r_min, r_max = -1, 1
maxiter=5000
def func(coeffs):
           
    coeffs = np.array(coeffs).reshape(-1,1)
    coedds = real_to_complex(coeffs)
    left = M_vector
    right = M_matrix2.dot(coeffs).reshape(-1)
    
    return np.sum(np.abs(left-right).reshape(-1)**2)


def real_to_complex(z):      # real vector of length 2n -> complex of length n
    return z[:len(z)//2] + 1j * z[len(z)//2:]

def complex_to_real(z):      # complex vector of length n -> real of length 2n
    return np.concatenate((np.real(z), np.imag(z)))

def fidelity(rho, sigma):
    # Compute sqrt of rho
    sqrt_rho = sqrtm(rho)
    
    # Intermediate product
    product = sqrt_rho @ sigma @ sqrt_rho

    # sqrt of the product
    sqrt_product = sqrtm(product)

    # Trace and square
    fid = np.trace(sqrt_product)
    return np.real(fid)**2  # fidelity is real; remove small imaginary error

res = minimize(lambda z: func(real_to_complex(z)), x0=complex_to_real(np.ones(16)*0.5 + 0.0j))
components = real_to_complex(res.x)


I = np.eye(2)
X = np.array([[0,1], [1,0]]) 
Y = np.array([[0,-1j], [1j,0]]) 
Z = np.array([[1,0], [0,-1]]) 

II = np.kron(I,I)
IX, IY, IZ = np.kron(I,X), np.kron(I,Y), np.kron(I,Z)
XI, YI, ZI = np.kron(X,I), np.kron(Y,I), np.kron(Z,I)
XX, YX, ZX = np.kron(X,X), np.kron(Y,X), np.kron(Z,X)
XY, YY, ZY = np.kron(X,Y), np.kron(Y,Y), np.kron(Z,Y)
XZ, YZ, ZZ = np.kron(X,Z), np.kron(Y,Z), np.kron(Z,Z) 
paulis =  ['00', '01', '10', '11'] 
    
rho_list = []
rho_o= np.array([[components[0],components[1],components[2],components[3]],
                [components[4],components[5],components[6],components[7]],
                [components[8],components[9],components[10],components[11]],
                [components[12],components[13],components[14],components[15]]])

rho=rho_o               
# Sgg=np.array([1, 0, 0, 0])
# Sge=np.array([0, 1, 0, 0])
# Seg=np.array([0, 0, 1, 0])
# See=np.array([0, 0, 0, 1])

# # Psi_ideal=(Seg+1j*Sgf)/np.sqrt(2)
# Psi_ideal=Seg
rhoS = np.outer(Psi_ideal, np.conj(Psi_ideal))
DATA_SAVE=np.column_stack([rho_o,rhoS])                     

Fidelity=fidelity(rhoS, rho_o)

Fx=round(Fidelity,3)
print("fidelity=",Fx)
paulis = ['gg', 'ge', 'eg', 'ee']  # Updated labels

labels = ['gg', 'ge', 'eg', 'ee']
# Bar coordinates
_x = np.arange(4)
_y = np.arange(4)
_xx, _yy = np.meshgrid(_x, _y)
x, y = _xx.ravel(), _yy.ravel()
bottom = np.zeros_like(x)
width = depth = 0.9

# Normalize color scale to cover both real and imaginary parts
z_real = np.real(rho).ravel()
z_imag = np.imag(rho).ravel()
z_combined = np.concatenate([z_real, z_imag])
vmax = max(abs(z_combined))
norm = Normalize(vmin=-vmax, vmax=vmax)
cmap = cm.seismic

# --- Plot ---
fig = plt.figure(figsize=(12, 8))
fig.suptitle(r'test sequence%s, QST Fidelity=%s'%(test_sequence,Fx), fontsize=14)#, weight='bold')
# fig.suptitle(r'Ideal state of Checking and Data1 qubit: $|gf\rangle$, QST Fidelity=%s'%(Fx), fontsize=14)#, weight='bold') #test

ax1 = fig.add_subplot(121, projection='3d')
colors_real = cmap(norm(z_real))
ax1.bar3d(x, y, bottom, width, depth, z_real, color=colors_real, edgecolor='black', linewidth=0.4, shade=False)
ax1.set_title(f'Real', fontsize=12)
ax1.set_xticks(np.arange(4) + 0.45)
ax1.set_yticks(np.arange(4) + 0.45)
ax1.set_xticklabels(labels, fontsize=10)
ax1.set_yticklabels(labels, fontsize=10)
ax1.set_zlim([-vmax - 0.05, vmax + 0.05])
# ax1.set_xlabel('Ket', labelpad=8)
# ax1.set_ylabel('Bra', labelpad=8)
ax1.set_zlabel('Re(ρ)', labelpad=10)
ax1.view_init(elev=25, azim=-60)

ax2 = fig.add_subplot(122, projection='3d')
colors_imag = cmap(norm(z_imag))
ax2.bar3d(x, y, bottom, width, depth, z_imag, color=colors_imag, edgecolor='black', linewidth=0.4, shade=False)
ax2.set_title('Imaginary', fontsize=12)
ax2.set_xticks(np.arange(4) + 0.45)
ax2.set_yticks(np.arange(4) + 0.45)
ax2.set_xticklabels(labels, fontsize=10)
ax2.set_yticklabels(labels, fontsize=10)
ax2.set_zlim([-vmax - 0.05, vmax + 0.05])
# ax2.set_xlabel('Ket', labelpad=8)
# ax2.set_ylabel('Bra', labelpad=8)
ax2.set_zlabel('Im(ρ)', labelpad=10)
ax2.view_init(elev=25, azim=-60)

sm = cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])  # dummy array for colorbar
cbar = fig.colorbar(sm, ax=[ax1, ax2], shrink=0.6, aspect=30, pad=0.05, orientation='horizontal', location='bottom')
cbar.set_label('Amplitude', fontsize=10)

plt.subplots_adjust(left=0.07, right=0.93, top=0.9, bottom=0.3, wspace=0.3)

plt.show()


date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_QST.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

       
fn2 = os.path.join(r'C:\_Data', 'datas/%s_datASS.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn2)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn2, DATA_SAVE)


print("rho=\n",np.round(rho,3))

#%% Two qubit state tomography sweep phase for Bell state

from single_qubit import two_qubit_state_tomography_test_for_Bell
from single_qubit import two_qubit_confusion_matrix
import numpy.linalg

active_reset_rate = 1 - 8.47e-2
transmon_g = 1 - 5.04e-2
state_matrix = np.array([[active_reset_rate*transmon_g, active_reset_rate*(1-transmon_g), (1-active_reset_rate)*transmon_g, (1-active_reset_rate)*(1-transmon_g)],
                         [active_reset_rate*(1-transmon_g),active_reset_rate*transmon_g,(1-active_reset_rate)*(1-transmon_g),(1-active_reset_rate)*transmon_g],
                         [(1-active_reset_rate)*transmon_g,(1-active_reset_rate)*(1-transmon_g),active_reset_rate*transmon_g,active_reset_rate*(1-transmon_g)],
                         [(1-active_reset_rate)*(1-transmon_g),(1-active_reset_rate)*transmon_g,active_reset_rate*(1-transmon_g),active_reset_rate*transmon_g]])



N = 40


transmon_readout_first = False
expt_cfg={
"reps":20000, "rounds":1, "relax_delay": 1000,
'drive_length':max(qubit_cfg['sigma'][0],qubit_cfg['sigma'][1])*4+soccfg.us2cycles(0.4),
'left_e':False,
"stark_shift_tone":False,
"active_reset":True,
"pump_d":'g',
"pumping":False,
"transmon_readout_first": transmon_readout_first
       }




# readout_cfg['f_res'] = sweep_item

# config['ro_gain'] = int(sweep_item2)
config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs

# config['f_ge'][1] = 3802.17

print(config)
ssp=two_qubit_confusion_matrix.SSRProgram(soccfg, config)
i_f, q_f, i_t, q_t = ssp.acquire(soc, load_pulses=True,progress=True)

M1_f = i_f[:,0]
M2_f = i_f[:,1]
M3_f = i_f[:,2]
M4_f = i_f[:,3]
M1_t = i_t[:,0]
M2_t = i_t[:,1]
M3_t = i_t[:,2]
M4_t = i_t[:,3]

# confusion_matrix = []
component1 = (np.sum((M1_f<config['threshold'])&(M1_t<config['threshold_trans']))/config['reps'])
component2 = (np.sum((M2_f<config['threshold'])&(M2_t<config['threshold_trans']))/config['reps'])
component3 = (np.sum((M3_f<config['threshold'])&(M3_t<config['threshold_trans']))/config['reps'])
component4 = (np.sum((M4_f<config['threshold'])&(M4_t<config['threshold_trans']))/config['reps'])

component5 = (np.sum((M1_f<config['threshold'])&(M1_t>config['threshold_trans']))/config['reps'])
component6 = (np.sum((M2_f<config['threshold'])&(M2_t>config['threshold_trans']))/config['reps'])
component7 = (np.sum((M3_f<config['threshold'])&(M3_t>config['threshold_trans']))/config['reps'])
component8 = (np.sum((M4_f<config['threshold'])&(M4_t>config['threshold_trans']))/config['reps'])

component9 = (np.sum((M1_f>config['threshold'])&(M1_t<config['threshold_trans']))/config['reps'])
component10 = (np.sum((M2_f>config['threshold'])&(M2_t<config['threshold_trans']))/config['reps'])
component11 = (np.sum((M3_f>config['threshold'])&(M3_t<config['threshold_trans']))/config['reps'])
component12 = (np.sum((M4_f>config['threshold'])&(M4_t<config['threshold_trans']))/config['reps'])

component13 = (np.sum((M1_f>config['threshold'])&(M1_t>config['threshold_trans']))/config['reps'])
component14 = (np.sum((M2_f>config['threshold'])&(M2_t>config['threshold_trans']))/config['reps'])
component15 = (np.sum((M3_f>config['threshold'])&(M3_t>config['threshold_trans']))/config['reps'])
component16 = (np.sum((M4_f>config['threshold'])&(M4_t>config['threshold_trans']))/config['reps'])

confusion_matrix = np.array([[component1,component2,component3,component4],
                            [component5,component6,component7,component8],
                            [component9,component10,component11,component12],
                            [component13,component14,component15,component16]])

confusion_matrix = confusion_matrix @ np.linalg.inv(state_matrix)
confusion_matrix_inv = np.linalg.inv(confusion_matrix)
state_matrix_inv = np.linalg.inv(state_matrix)


print('Confusion matrix:',confusion_matrix)
print()

# For single qubit gate, always use N for fluxonium!
# test_sequence = ['NX','CR'] # Each element includes two operations. First one for fluxonium and second one for transmon.
test_sequence = ['NI','CR'] # Each element includes two operations. First one for fluxonium and second one for transmon.
# test_sequence = ['CR'] # Each element includes two operations. First one for fluxonium and second one for transmon.
# test_sequence = ['PX'] # Each element includes two operations. First one for fluxonium and second one for transmon.

Sgg=np.array([1, 0, 0, 0])
Sge=np.array([0, 1, 0, 0])
Seg=np.array([0, 0, 1, 0])
See=np.array([0, 0, 0, 1])
# Psi_ideal=1/np.sqrt(2)*(Sge+Seg)
Psi_ideal=1/np.sqrt(2)*(Sgg+See)
# Psi_ideal=See
# Psi_ideal=1/np.sqrt(2)*(Sge+See)

active_reset = True
left_e = False
pumping = False
DRAG_ramp = True
pump_d = 'g'
reset_d = 'g'
stark_shift_tone = False
CR_pulse_length = qubit_cfg["CR_pulse_length"]
CR_power = qubit_cfg['CR_power']
SD_power = qubit_cfg['SD_power']
SD_phase = qubit_cfg['SD_phase']

fidelity_list = []
rho_list = []

for i in range(N):
    # expt_cfg={
    # "reps":10000, "rounds":1, "relax_delay": 1000,
    # 'drive_length':max(qubit_cfg['sigma'][0],qubit_cfg['sigma'][1])*4+soccfg.us2cycles(0.4),
    # 'left_e':False,
    # "stark_shift_tone":False,
    # "active_reset":True,
    # "pump_d":'g',
    # "pumping":False,
    # "transmon_readout_first": transmon_readout_first


    #        }


    # # readout_cfg['f_res'] = sweep_item

    # # config['ro_gain'] = int(sweep_item2)
    # config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs

    # # config['f_ge'][1] = 3802.17

    # print(config)
    # ssp=two_qubit_confusion_matrix.SSRProgram(soccfg, config)
    # i_f, q_f, i_t, q_t = ssp.acquire(soc, load_pulses=True,progress=True)

    # M1_f = i_f[:,0]
    # M2_f = i_f[:,1]
    # M3_f = i_f[:,2]
    # M4_f = i_f[:,3]
    # M1_t = i_t[:,0]
    # M2_t = i_t[:,1]
    # M3_t = i_t[:,2]
    # M4_t = i_t[:,3]

    # # confusion_matrix = []
    # component1 = (np.sum((M1_f<config['threshold'])&(M1_t<config['threshold_trans']))/config['reps'])
    # component2 = (np.sum((M2_f<config['threshold'])&(M2_t<config['threshold_trans']))/config['reps'])
    # component3 = (np.sum((M3_f<config['threshold'])&(M3_t<config['threshold_trans']))/config['reps'])
    # component4 = (np.sum((M4_f<config['threshold'])&(M4_t<config['threshold_trans']))/config['reps'])

    # component5 = (np.sum((M1_f<config['threshold'])&(M1_t>config['threshold_trans']))/config['reps'])
    # component6 = (np.sum((M2_f<config['threshold'])&(M2_t>config['threshold_trans']))/config['reps'])
    # component7 = (np.sum((M3_f<config['threshold'])&(M3_t>config['threshold_trans']))/config['reps'])
    # component8 = (np.sum((M4_f<config['threshold'])&(M4_t>config['threshold_trans']))/config['reps'])

    # component9 = (np.sum((M1_f>config['threshold'])&(M1_t<config['threshold_trans']))/config['reps'])
    # component10 = (np.sum((M2_f>config['threshold'])&(M2_t<config['threshold_trans']))/config['reps'])
    # component11 = (np.sum((M3_f>config['threshold'])&(M3_t<config['threshold_trans']))/config['reps'])
    # component12 = (np.sum((M4_f>config['threshold'])&(M4_t<config['threshold_trans']))/config['reps'])

    # component13 = (np.sum((M1_f>config['threshold'])&(M1_t>config['threshold_trans']))/config['reps'])
    # component14 = (np.sum((M2_f>config['threshold'])&(M2_t>config['threshold_trans']))/config['reps'])
    # component15 = (np.sum((M3_f>config['threshold'])&(M3_t>config['threshold_trans']))/config['reps'])
    # component16 = (np.sum((M4_f>config['threshold'])&(M4_t>config['threshold_trans']))/config['reps'])

    # confusion_matrix = np.array([[component1,component2,component3,component4],
    #                             [component5,component6,component7,component8],
    #                             [component9,component10,component11,component12],
    #                             [component13,component14,component15,component16]])
    
    
    expt_cfg={"test_sequence":test_sequence, # soccfg.deg2reg(3*360/101/2, gen_ch=3)
        "reps": 10000, 
        "rounds":1,
        "stark_shift_tone":stark_shift_tone,
        "pumping":pumping,
        "pump_d":pump_d,
        "active_reset":active_reset,
        "left_e":left_e,
        "DRAG_ramp":DRAG_ramp,
        "drive_length":soccfg.us2cycles(10),
        "CR_pulse_length":CR_pulse_length,
        "power":CR_power,
        "power_t":SD_power,
        "sele_phase":SD_phase,
        'reset_d':reset_d,
        "first_pulse_phase":i/N*360,
        "transmon_readout_first": transmon_readout_first

        }
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
    config['drive_length'] = np.sum(test_sequence=='CR')*(CR_pulse_length+4*4)+(len(test_sequence)-np.sum(test_sequence=='CR'))*max(qubit_cfg['sigma'][0],qubit_cfg['sigma'][1])*4 + soccfg.us2cycles(1)
    # config['f_ge'][1] = 3802.67
    
    print(config)
    two_qubit_state_tomography_test = two_qubit_state_tomography_test_for_Bell.statetomographyProgram(soccfg, config)
    i_f, q_f, i_t, q_t = two_qubit_state_tomography_test.acquire(soc, load_pulses=True, progress=True)#, threshold=[config['threshold'],config['threshold_trans']], angle=0)
    # *readout_cfg["ro_length"]
    # print(avgi)
    M1_f = i_f[:,0]
    M2_f = i_f[:,1]
    M3_f = i_f[:,2]
    M4_f = i_f[:,3]
    M5_f = i_f[:,4]
    M6_f = i_f[:,5]
    M7_f = i_f[:,6]
    M8_f = i_f[:,7]
    M9_f = i_f[:,8]
    
    M1_t = i_t[:,0]
    M2_t = i_t[:,1]
    M3_t = i_t[:,2]
    M4_t = i_t[:,3]
    M5_t = i_t[:,4]
    M6_t = i_t[:,5]
    M7_t = i_t[:,6]
    M8_t = i_t[:,7]
    M9_t = i_t[:,8]
    
    M_1 = np.array([[np.sum((M1_f<config['threshold'])&(M1_t<config['threshold_trans'])), np.sum((M1_f<config['threshold'])&(M1_t>config['threshold_trans']))]
                   ,[np.sum((M1_f>config['threshold'])&(M1_t<config['threshold_trans'])), np.sum((M1_f>config['threshold'])&(M1_t>config['threshold_trans']))]])
    M_2 = np.array([[np.sum((M2_f<config['threshold'])&(M2_t<config['threshold_trans'])), np.sum((M2_f<config['threshold'])&(M2_t>config['threshold_trans']))]
                   ,[np.sum((M2_f>config['threshold'])&(M2_t<config['threshold_trans'])), np.sum((M2_f>config['threshold'])&(M2_t>config['threshold_trans']))]])
    M_3 = np.array([[np.sum((M3_f<config['threshold'])&(M3_t<config['threshold_trans'])), np.sum((M3_f<config['threshold'])&(M3_t>config['threshold_trans']))]
                   ,[np.sum((M3_f>config['threshold'])&(M3_t<config['threshold_trans'])), np.sum((M3_f>config['threshold'])&(M3_t>config['threshold_trans']))]])
    M_4 = np.array([[np.sum((M4_f<config['threshold'])&(M4_t<config['threshold_trans'])), np.sum((M4_f<config['threshold'])&(M4_t>config['threshold_trans']))]
                   ,[np.sum((M4_f>config['threshold'])&(M4_t<config['threshold_trans'])), np.sum((M4_f>config['threshold'])&(M4_t>config['threshold_trans']))]])
    M_5 = np.array([[np.sum((M5_f<config['threshold'])&(M5_t<config['threshold_trans'])), np.sum((M5_f<config['threshold'])&(M5_t>config['threshold_trans']))]
                   ,[np.sum((M5_f>config['threshold'])&(M5_t<config['threshold_trans'])), np.sum((M5_f>config['threshold'])&(M5_t>config['threshold_trans']))]])
    M_6 = np.array([[np.sum((M6_f<config['threshold'])&(M6_t<config['threshold_trans'])), np.sum((M6_f<config['threshold'])&(M6_t>config['threshold_trans']))]
                   ,[np.sum((M6_f>config['threshold'])&(M6_t<config['threshold_trans'])), np.sum((M6_f>config['threshold'])&(M6_t>config['threshold_trans']))]])
    M_7 = np.array([[np.sum((M7_f<config['threshold'])&(M7_t<config['threshold_trans'])), np.sum((M7_f<config['threshold'])&(M7_t>config['threshold_trans']))]
                   ,[np.sum((M7_f>config['threshold'])&(M7_t<config['threshold_trans'])), np.sum((M7_f>config['threshold'])&(M7_t>config['threshold_trans']))]])
    M_8 = np.array([[np.sum((M8_f<config['threshold'])&(M8_t<config['threshold_trans'])), np.sum((M8_f<config['threshold'])&(M8_t>config['threshold_trans']))]
                   ,[np.sum((M8_f>config['threshold'])&(M8_t<config['threshold_trans'])), np.sum((M8_f>config['threshold'])&(M8_t>config['threshold_trans']))]])
    M_9 = np.array([[np.sum((M9_f<config['threshold'])&(M9_t<config['threshold_trans'])), np.sum((M9_f<config['threshold'])&(M9_t>config['threshold_trans']))]
                   ,[np.sum((M9_f>config['threshold'])&(M9_t<config['threshold_trans'])), np.sum((M9_f>config['threshold'])&(M9_t>config['threshold_trans']))]])
    
    # # confusion_matrix_inv = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
    # M_1 = (confusion_matrix_inv@np.transpose(M_1.flatten())).reshape(2,2)
    # M_2 = (confusion_matrix_inv@np.transpose(M_2.flatten())).reshape(2,2)
    # M_3 = (confusion_matrix_inv@np.transpose(M_3.flatten())).reshape(2,2)
    # M_4 = (confusion_matrix_inv@np.transpose(M_4.flatten())).reshape(2,2)
    # M_5 = (confusion_matrix_inv@np.transpose(M_5.flatten())).reshape(2,2)
    # M_6 = (confusion_matrix_inv@np.transpose(M_6.flatten())).reshape(2,2)
    # M_7 = (confusion_matrix_inv@np.transpose(M_7.flatten())).reshape(2,2)
    # M_8 = (confusion_matrix_inv@np.transpose(M_8.flatten())).reshape(2,2)
    # M_9 = (confusion_matrix_inv@np.transpose(M_9.flatten())).reshape(2,2)
    

    # confusion_matrix_inv = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
    M_1 = (confusion_matrix_inv@np.transpose(M_1.flatten())@state_matrix_inv).reshape(2,2)
    M_2 = (confusion_matrix_inv@np.transpose(M_2.flatten())@state_matrix_inv).reshape(2,2)
    M_3 = (confusion_matrix_inv@np.transpose(M_3.flatten())@state_matrix_inv).reshape(2,2)
    M_4 = (confusion_matrix_inv@np.transpose(M_4.flatten())@state_matrix_inv).reshape(2,2)
    M_5 = (confusion_matrix_inv@np.transpose(M_5.flatten())@state_matrix_inv).reshape(2,2)
    M_6 = (confusion_matrix_inv@np.transpose(M_6.flatten())@state_matrix_inv).reshape(2,2)
    M_7 = (confusion_matrix_inv@np.transpose(M_7.flatten())@state_matrix_inv).reshape(2,2)
    M_8 = (confusion_matrix_inv@np.transpose(M_8.flatten())@state_matrix_inv).reshape(2,2)
    M_9 = (confusion_matrix_inv@np.transpose(M_9.flatten())@state_matrix_inv).reshape(2,2)
    
    
    
    M_vector = (np.array([M_1, M_2, M_3, M_4, M_5, M_6, M_7, M_8, M_9])/config['reps'])
    M_vector = M_vector.transpose(1,2,0).reshape(4*9) 
    
    print(test_sequence)
    
    from scipy.optimize import minimize
    from scipy.linalg import sqrtm
    from matplotlib import cm
    from matplotlib.colors import Normalize
    
    
    
    M_matrix2 = np.array([[1,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                                          #II_00
                          [1/2,	0,	1j/2,	0,	0,	0,	0,	0,	-1j/2,	0,	1/2,	0,	0,	0,	0,	0],                                              #XI_00
                        [1/2,	0,	-1/2,	0,	0,	0,	0,	0,	-1/2,	0,	1/2,	0,	0,	0,	0,	0],                                              #YI_00
                        [1/2,	1j/2,	0,	0,	-1j/2,	1/2,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                              #IX_00
                        [1/4,	1j/4,	1j/4,	-1/4,	-1j/4,	1/4,	1/4,	1j/4,	-1j/4,	1/4,	1/4,	1j/4,	-1/4,	-1j/4,	-1j/4,	1/4],#XX_00
                        [1/4,	1j/4,	-1/4,	-1j/4,	-1j/4,	1/4,	1j/4,	-1/4,	-1/4,	-1j/4,	1/4,	1j/4,	1j/4,	-1/4,	-1j/4,	1/4],#YX_00
                        [1/2,	-1/2,	0,	0,	-1/2,	1/2,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                              #IY_00
                        [1/4,	-1/4,	1j/4,	-1j/4,	-1/4,	1/4,	-1j/4,	1j/4,	-1j/4,	1j/4,	1/4,	-1/4,	1j/4,	-1j/4,	-1/4,	1/4],#XY_00
                        [1/4,	-1/4,	-1/4,	1/4,	-1/4,	1/4,	1/4,	-1/4,	-1/4,	1/4,	1/4,	-1/4,	1/4,	-1/4,	-1/4,	1/4],#YY_00 
                        
                        [0,	0,	0,	0,	0,	1,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                                              #II_01
                        [0,	0,	0,	0,	0,	1/2,	0,	1j/2,	0,	0,	0,	0,	0,	-1j/2,	0,	1/2],                                                #XI_01
                        [0,	0,	0,	0,	0,	1/2,	0,	-1/2,	0,	0,	0,	0,	0,	-1/2,	0,	1/2],                                                #YI_01
                        [1/2,	-1j/2,	0,	0,	1j/2,	1/2,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                              #IX_01
                        [1/4,	-1j/4,	1j/4,	1/4,	1j/4,	1/4,	-1/4,	1j/4,	-1j/4,	-1/4,	1/4,	-1j/4,	1/4,	-1j/4,	1j/4,	1/4],#XX_01
                        [1/4,	-1j/4,	-1/4,	1j/4,	1j/4,	1/4,	-1j/4,	-1/4,	-1/4,	1j/4,	1/4,	-1j/4,	-1j/4,	-1/4,	1j/4,	1/4],#YX_01
                        [1/2,	1/2,	0,	0,	1/2,	1/2,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                              #IY_01
                        [1/4,	1/4,	1j/4,	1j/4,	1/4,	1/4,	1j/4,	1j/4,	-1j/4,	-1j/4,	1/4,	1/4,	-1j/4,	-1j/4,	1/4,	1/4],#XY_01
                        [1/4,	1/4,	-1/4,	-1/4,	1/4,	1/4,	-1/4,	-1/4,	-1/4,	-1/4,	1/4,	1/4,	-1/4,	-1/4,	1/4,	1/4],#YY_01
                        
                        [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1,	0,	0,	0,	0,	0],                                                              #II_10
                        [1/2,	0,	-1j/2,	0,	0,	0,	0,	0,	1j/2,	0,	1/2,	0,	0,	0,	0,	0],                                              #XI_10
                        [1/2,	0,	1/2,	0,	0,	0,	0,	0,	1/2,	0,	1/2,	0,	0,	0,	0,	0],                                              #YI_10
                        [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1/2,	1j/2,	0,	0,	-1j/2,	1/2],                                                #IX_10
                        [1/4,	1j/4,	-1j/4,	1/4,	-1j/4,	1/4,	-1/4,	-1j/4,	1j/4,	-1/4,	1/4,	1j/4,	1/4,	1j/4,	-1j/4,	1/4],#XX_10
                        [1/4,	1j/4,	1/4,	1j/4,	-1j/4,	1/4,	-1j/4,	1/4,	1/4,	1j/4,	1/4,	1j/4,	-1j/4,	1/4,	-1j/4,	1/4],#YX_10
                        [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1/2,	-1/2,	0,	0,	-1/2,	1/2],                                                #IY_10
                        [1/4,	-1/4,	-1j/4,	1j/4,	-1/4,	1/4,	1j/4,	-1j/4,	1j/4,	-1j/4,	1/4,	-1/4,	-1j/4,	1j/4,	-1/4,	1/4],#XY_10
                        [1/4,   -1/4,	1/4,	-1/4,	-1/4,	1/4,	-1/4,	1/4,	1/4,	-1/4,	1/4,	-1/4,	-1/4,	1/4,	-1/4,	1/4],#YY_10
                        
                        [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1],                                                              #II_11
                        [0,	0,	0,	0,	0,	1/2,	0,	-1j/2,	0,	0,	0,	0,	0,	1j/2,	0,	1/2],                                                #XI_11
                        [0,	0,	0,	0,	0,	1/2,	0,	1/2,	0,	0,	0,	0,	0,	1/2,	0,	1/2],                                                #YI_11
                        [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1/2,	-1j/2,	0,	0,	1j/2,	1/2],                                                #IX_11
                        [1/4,	-1j/4,	-1j/4,	-1/4,	1j/4,	1/4,	1/4,	-1j/4,	1j/4,	1/4,	1/4,	-1j/4,	-1/4,	1j/4,	1j/4,	1/4],#XX_11
                        [1/4,	-1j/4,	1/4,	-1j/4,	1j/4,	1/4,	1j/4,	1/4,	1/4,	-1j/4,	1/4,	-1j/4,	1j/4,	1/4,	1j/4,	1/4],#YX_11
                        [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1/2,	1/2,	0,	0,	1/2,	1/2],                                                #IY_11
                        [1/4,	1/4,	-1j/4,	-1j/4,	1/4,	1/4,	-1j/4,	-1j/4,	1j/4,	1j/4,	1/4,	1/4,	1j/4,	1j/4,	1/4,	1/4],#XY_11
                        [1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4]])#YY_11
    
    
    
    r_min, r_max = -1, 1
    maxiter=5000
    def func(coeffs):
               
        coeffs = np.array(coeffs).reshape(-1,1)
        coedds = real_to_complex(coeffs)
        left = M_vector
        right = M_matrix2.dot(coeffs).reshape(-1)
        
        return np.sum(np.abs(left-right).reshape(-1)**2)
    
    
    # def real_to_complex(z):      # real vector of length 2n -> complex of length n
    #     return z[:len(z)//2] + 1j * z[len(z)//2:]
    
    # def complex_to_real(z):      # complex vector of length n -> real of length 2n
    #     return np.concatenate((np.real(z), np.imag(z)))
    
    # def fidelity(rho, sigma):
    #     # Compute sqrt of rho
    #     sqrt_rho = sqrtm(rho)
        
    #     # Intermediate product
    #     product = sqrt_rho @ sigma @ sqrt_rho
    
    #     # sqrt of the product
    #     sqrt_product = sqrtm(product)
    
    #     # Trace and square
    #     fid = np.trace(sqrt_product)
    #     return np.real(fid)**2  # fidelity is real; remove small imaginary error
    
    # res = minimize(lambda z: func(real_to_complex(z)), x0=complex_to_real(np.ones(16)*0.5 + 0.0j))
    # components = real_to_complex(res.x)
    
    def real_to_complex(z):
        return z[:len(z)//2] + 1j * z[len(z)//2:]

    def complex_to_real(z):
        return np.concatenate((np.real(z), np.imag(z)))
    
    def fidelity(rho, sigma):
        sqrt_rho = sqrtm(rho)
        product = sqrt_rho @ sigma @ sqrt_rho
        sqrt_product = sqrtm(product)
        fid = np.trace(sqrt_product)
        return np.real(fid)**2
    
    # Example objective function
    # def func(z_complex):
    #     # ... build rho, sigma from z_complex ...
    #     return np.random.rand()  # placeholder
    
    n = 16  # 4x4 matrix
    x0 = complex_to_real(np.ones(n)*0.5 + 0.0j)
    
    # Linear constraint: diag(real(matrix)) >= 0
    def diag_constraint(z_real):
        mat = real_to_complex(z_real).reshape((4,4))
        return np.real(np.diag(mat))
    
    constraints = ({
        'type': 'ineq',
        'fun': diag_constraint
    })
    
    res = minimize(lambda z: func(real_to_complex(z)), 
                   x0=x0, 
                   # method="SLSQP",
                   constraints=constraints)
    
    components = real_to_complex(res.x)
    
    
    I = np.eye(2)
    X = np.array([[0,1], [1,0]]) 
    Y = np.array([[0,-1j], [1j,0]]) 
    Z = np.array([[1,0], [0,-1]]) 
    
    II = np.kron(I,I)
    IX, IY, IZ = np.kron(I,X), np.kron(I,Y), np.kron(I,Z)
    XI, YI, ZI = np.kron(X,I), np.kron(Y,I), np.kron(Z,I)
    XX, YX, ZX = np.kron(X,X), np.kron(Y,X), np.kron(Z,X)
    XY, YY, ZY = np.kron(X,Y), np.kron(Y,Y), np.kron(Z,Y)
    XZ, YZ, ZZ = np.kron(X,Z), np.kron(Y,Z), np.kron(Z,Z) 
    paulis =  ['00', '01', '10', '11'] 
        
    # rho_list = []
    rho_o= np.array([[components[0],components[1],components[2],components[3]],
                    [components[4],components[5],components[6],components[7]],
                    [components[8],components[9],components[10],components[11]],
                    [components[12],components[13],components[14],components[15]]])
    
    rho=rho_o               
    # Sgg=np.array([1, 0, 0, 0])
    # Sge=np.array([0, 1, 0, 0])
    # Seg=np.array([0, 0, 1, 0])
    # See=np.array([0, 0, 0, 1])
    
    # # Psi_ideal=(Seg+1j*Sgf)/np.sqrt(2)
    # Psi_ideal=Seg
    rhoS = np.outer(Psi_ideal, np.conj(Psi_ideal))
    DATA_SAVE=np.column_stack([rho_o,rhoS])                     
    
    Fidelity=fidelity(rhoS, rho_o)
    
    Fx=round(Fidelity,3)
    print("fidelity=",Fx)
    paulis = ['gg', 'ge', 'eg', 'ee']  # Updated labels
    
    labels = ['gg', 'ge', 'eg', 'ee']
    # Bar coordinates
    _x = np.arange(4)
    _y = np.arange(4)
    _xx, _yy = np.meshgrid(_x, _y)
    x, y = _xx.ravel(), _yy.ravel()
    bottom = np.zeros_like(x)
    width = depth = 0.9
    
    # Normalize color scale to cover both real and imaginary parts
    z_real = np.real(rho).ravel()
    z_imag = np.imag(rho).ravel()
    z_combined = np.concatenate([z_real, z_imag])
    vmax = max(abs(z_combined))
    norm = Normalize(vmin=-vmax, vmax=vmax)
    cmap = cm.seismic
    
    # --- Plot ---
    fig = plt.figure(figsize=(12, 8))
    fig.suptitle(r'test sequence%s, QST Fidelity=%s, first pulse phase %.1f'%(test_sequence,Fx,i/N*360), fontsize=14)#, weight='bold')
    # fig.suptitle(r'Ideal state of Checking and Data1 qubit: $|gf\rangle$, QST Fidelity=%s'%(Fx), fontsize=14)#, weight='bold') #test
    
    ax1 = fig.add_subplot(121, projection='3d')
    colors_real = cmap(norm(z_real))
    ax1.bar3d(x, y, bottom, width, depth, z_real, color=colors_real, edgecolor='black', linewidth=0.4, shade=False)
    ax1.set_title(f'Real', fontsize=12)
    ax1.set_xticks(np.arange(4) + 0.45)
    ax1.set_yticks(np.arange(4) + 0.45)
    ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_yticklabels(labels, fontsize=10)
    ax1.set_zlim([-vmax - 0.05, vmax + 0.05])
    # ax1.set_xlabel('Ket', labelpad=8)
    # ax1.set_ylabel('Bra', labelpad=8)
    ax1.set_zlabel('Re(ρ)', labelpad=10)
    ax1.view_init(elev=25, azim=-60)
    
    ax2 = fig.add_subplot(122, projection='3d')
    colors_imag = cmap(norm(z_imag))
    ax2.bar3d(x, y, bottom, width, depth, z_imag, color=colors_imag, edgecolor='black', linewidth=0.4, shade=False)
    ax2.set_title('Imaginary', fontsize=12)
    ax2.set_xticks(np.arange(4) + 0.45)
    ax2.set_yticks(np.arange(4) + 0.45)
    ax2.set_xticklabels(labels, fontsize=10)
    ax2.set_yticklabels(labels, fontsize=10)
    ax2.set_zlim([-vmax - 0.05, vmax + 0.05])
    # ax2.set_xlabel('Ket', labelpad=8)
    # ax2.set_ylabel('Bra', labelpad=8)
    ax2.set_zlabel('Im(ρ)', labelpad=10)
    ax2.view_init(elev=25, azim=-60)
    
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])  # dummy array for colorbar
    cbar = fig.colorbar(sm, ax=[ax1, ax2], shrink=0.6, aspect=30, pad=0.05, orientation='horizontal', location='bottom')
    cbar.set_label('Amplitude', fontsize=10)
    
    plt.subplots_adjust(left=0.07, right=0.93, top=0.9, bottom=0.3, wspace=0.3)
    
    plt.show()
    
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_QST.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
           
    fn2 = os.path.join(r'C:\_Data', 'datas/%s_datASS.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn2)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn2, DATA_SAVE)
    
    
    print("rho=\n",np.round(rho,3))
    
    fidelity_list.append(Fx)
    rho_list.append(np.round(rho,3))
    
    
if N>2:
    plt.figure()
    plt.plot(np.linspace(0,N-1,N)/N*360,fidelity_list)
    plt.xlabel('Phase')
    plt.ylabel('State fidelity')
    plt.show()
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_QST.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)

#%% Two qubit process tomography via state tomography (not finished)

from single_qubit import two_qubit_state_tomography_test
from single_qubit import two_qubit_confusion_matrix
import numpy.linalg


expt_cfg={
"reps":10000, "rounds":1, "relax_delay": 600,
'drive_length':max(qubit_cfg['sigma'][0],qubit_cfg['sigma'][1])*4+soccfg.us2cycles(0.4),
'left_e':False,
"stark_shift_tone":False,
"active_reset":True,
"pump_d":'g',
"pumping":False

       }

# readout_cfg['f_res'] = sweep_item

# config['ro_gain'] = int(sweep_item2)
config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs

print(config)
ssp=two_qubit_confusion_matrix.SSRProgram(soccfg, config)
i_f, q_f, i_t, q_t = ssp.acquire(soc, load_pulses=True,progress=True)

M1_f = i_f[:,0]
M2_f = i_f[:,1]
M3_f = i_f[:,2]
M4_f = i_f[:,3]
M1_t = i_t[:,0]
M2_t = i_t[:,1]
M3_t = i_t[:,2]
M4_t = i_t[:,3]

# confusion_matrix = []
component1 = (np.sum((M1_f<config['threshold'])&(M1_t<config['threshold_trans']))/config['reps'])
component2 = (np.sum((M2_f<config['threshold'])&(M2_t<config['threshold_trans']))/config['reps'])
component3 = (np.sum((M3_f<config['threshold'])&(M3_t<config['threshold_trans']))/config['reps'])
component4 = (np.sum((M4_f<config['threshold'])&(M4_t<config['threshold_trans']))/config['reps'])

component5 = (np.sum((M1_f<config['threshold'])&(M1_t>config['threshold_trans']))/config['reps'])
component6 = (np.sum((M2_f<config['threshold'])&(M2_t>config['threshold_trans']))/config['reps'])
component7 = (np.sum((M3_f<config['threshold'])&(M3_t>config['threshold_trans']))/config['reps'])
component8 = (np.sum((M4_f<config['threshold'])&(M4_t>config['threshold_trans']))/config['reps'])

component9 = (np.sum((M1_f>config['threshold'])&(M1_t<config['threshold_trans']))/config['reps'])
component10 = (np.sum((M2_f>config['threshold'])&(M2_t<config['threshold_trans']))/config['reps'])
component11 = (np.sum((M3_f>config['threshold'])&(M3_t<config['threshold_trans']))/config['reps'])
component12 = (np.sum((M4_f>config['threshold'])&(M4_t<config['threshold_trans']))/config['reps'])

component13 = (np.sum((M1_f>config['threshold'])&(M1_t>config['threshold_trans']))/config['reps'])
component14 = (np.sum((M2_f>config['threshold'])&(M2_t>config['threshold_trans']))/config['reps'])
component15 = (np.sum((M3_f>config['threshold'])&(M3_t>config['threshold_trans']))/config['reps'])
component16 = (np.sum((M4_f>config['threshold'])&(M4_t>config['threshold_trans']))/config['reps'])

confusion_matrix = np.array([[component1,component2,component3,component4],
                            [component5,component6,component7,component8],
                            [component9,component10,component11,component12],
                            [component13,component14,component15,component16]])

test_sequence = ['CR'] # Each element includes two operations. First one for fluxonium and second one for transmon.
Sgg=np.array([1, 0, 0, 0])
Sge=np.array([0, 1, 0, 0])
Seg=np.array([0, 0, 1, 0])
See=np.array([0, 0, 0, 1])
Psi_ideal=See

active_reset = True
left_e = False
pumping = False
pump_d = 'g'
reset_d = 'e'
stark_shift_tone = False
CR_pulse_length = qubit_cfg["CR_pulse_length"]
CR_power = qubit_cfg['CR_power']
SD_power = qubit_cfg['SD_power']
SD_phase = qubit_cfg['SD_phase']

expt_cfg={"test_sequence":test_sequence, # soccfg.deg2reg(3*360/101/2, gen_ch=3)
    "reps": 10000, 
    "rounds":1,
    "stark_shift_tone":stark_shift_tone,
    "pumping":pumping,
    "pump_d":pump_d,
    "active_reset":active_reset,
    "left_e":left_e,
    "drive_length":soccfg.us2cycles(10),
    "CR_pulse_length":CR_pulse_length,
    "power":CR_power,
    "power_t":SD_power,
    "sele_phase":SD_phase,
    'reset_d':reset_d
    }

config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
config['drive_length'] = np.sum(test_sequence=='CR')*(CR_pulse_length+4*4)+(len(test_sequence)-np.sum(test_sequence=='CR'))*max(qubit_cfg['sigma'][0],qubit_cfg['sigma'][1])*4 + soccfg.us2cycles(1)
print(config)
two_qubit_state_tomography_test = two_qubit_state_tomography_test.statetomographyProgram(soccfg, config)
i_f, q_f, i_t, q_t = two_qubit_state_tomography_test.acquire(soc, load_pulses=True, progress=True)#, threshold=[config['threshold'],config['threshold_trans']], angle=0)
# *readout_cfg["ro_length"]
# print(avgi)
M1_f = i_f[:,0]
M2_f = i_f[:,1]
M3_f = i_f[:,2]
M4_f = i_f[:,3]
M5_f = i_f[:,4]
M6_f = i_f[:,5]
M7_f = i_f[:,6]
M8_f = i_f[:,7]
M9_f = i_f[:,8]

M1_t = i_t[:,0]
M2_t = i_t[:,1]
M3_t = i_t[:,2]
M4_t = i_t[:,3]
M5_t = i_t[:,4]
M6_t = i_t[:,5]
M7_t = i_t[:,6]
M8_t = i_t[:,7]
M9_t = i_t[:,8]

M_1 = np.array([[np.sum((M1_f<config['threshold'])&(M1_t<config['threshold_trans'])), np.sum((M1_f<config['threshold'])&(M1_t>config['threshold_trans']))]
               ,[np.sum((M1_f>config['threshold'])&(M1_t<config['threshold_trans'])), np.sum((M1_f>config['threshold'])&(M1_t>config['threshold_trans']))]])
M_2 = np.array([[np.sum((M2_f<config['threshold'])&(M2_t<config['threshold_trans'])), np.sum((M2_f<config['threshold'])&(M2_t>config['threshold_trans']))]
               ,[np.sum((M2_f>config['threshold'])&(M2_t<config['threshold_trans'])), np.sum((M2_f>config['threshold'])&(M2_t>config['threshold_trans']))]])
M_3 = np.array([[np.sum((M3_f<config['threshold'])&(M3_t<config['threshold_trans'])), np.sum((M3_f<config['threshold'])&(M3_t>config['threshold_trans']))]
               ,[np.sum((M3_f>config['threshold'])&(M3_t<config['threshold_trans'])), np.sum((M3_f>config['threshold'])&(M3_t>config['threshold_trans']))]])
M_4 = np.array([[np.sum((M4_f<config['threshold'])&(M4_t<config['threshold_trans'])), np.sum((M4_f<config['threshold'])&(M4_t>config['threshold_trans']))]
               ,[np.sum((M4_f>config['threshold'])&(M4_t<config['threshold_trans'])), np.sum((M4_f>config['threshold'])&(M4_t>config['threshold_trans']))]])
M_5 = np.array([[np.sum((M5_f<config['threshold'])&(M5_t<config['threshold_trans'])), np.sum((M5_f<config['threshold'])&(M5_t>config['threshold_trans']))]
               ,[np.sum((M5_f>config['threshold'])&(M5_t<config['threshold_trans'])), np.sum((M5_f>config['threshold'])&(M5_t>config['threshold_trans']))]])
M_6 = np.array([[np.sum((M6_f<config['threshold'])&(M6_t<config['threshold_trans'])), np.sum((M6_f<config['threshold'])&(M6_t>config['threshold_trans']))]
               ,[np.sum((M6_f>config['threshold'])&(M6_t<config['threshold_trans'])), np.sum((M6_f>config['threshold'])&(M6_t>config['threshold_trans']))]])
M_7 = np.array([[np.sum((M7_f<config['threshold'])&(M7_t<config['threshold_trans'])), np.sum((M7_f<config['threshold'])&(M7_t>config['threshold_trans']))]
               ,[np.sum((M7_f>config['threshold'])&(M7_t<config['threshold_trans'])), np.sum((M7_f>config['threshold'])&(M7_t>config['threshold_trans']))]])
M_8 = np.array([[np.sum((M8_f<config['threshold'])&(M8_t<config['threshold_trans'])), np.sum((M8_f<config['threshold'])&(M8_t>config['threshold_trans']))]
               ,[np.sum((M8_f>config['threshold'])&(M8_t<config['threshold_trans'])), np.sum((M8_f>config['threshold'])&(M8_t>config['threshold_trans']))]])
M_9 = np.array([[np.sum((M9_f<config['threshold'])&(M9_t<config['threshold_trans'])), np.sum((M9_f<config['threshold'])&(M9_t>config['threshold_trans']))]
               ,[np.sum((M9_f>config['threshold'])&(M9_t<config['threshold_trans'])), np.sum((M9_f>config['threshold'])&(M9_t>config['threshold_trans']))]])
confusion_matrix_inv = np.linalg.inv(confusion_matrix)
M_1 = (confusion_matrix_inv@np.transpose(M_1.flatten())).reshape(2,2)
M_2 = (confusion_matrix_inv@np.transpose(M_2.flatten())).reshape(2,2)
M_3 = (confusion_matrix_inv@np.transpose(M_3.flatten())).reshape(2,2)
M_4 = (confusion_matrix_inv@np.transpose(M_4.flatten())).reshape(2,2)
M_5 = (confusion_matrix_inv@np.transpose(M_5.flatten())).reshape(2,2)
M_6 = (confusion_matrix_inv@np.transpose(M_6.flatten())).reshape(2,2)
M_7 = (confusion_matrix_inv@np.transpose(M_7.flatten())).reshape(2,2)
M_8 = (confusion_matrix_inv@np.transpose(M_8.flatten())).reshape(2,2)
M_9 = (confusion_matrix_inv@np.transpose(M_9.flatten())).reshape(2,2)



M_vector = (np.array([M_1, M_2, M_3, M_4, M_5, M_6, M_7, M_8, M_9])/config['reps'])
M_vector = M_vector.transpose(1,2,0).reshape(4*9) 

print(test_sequence)

from scipy.optimize import minimize
from scipy.linalg import sqrtm
from matplotlib import cm
from matplotlib.colors import Normalize



M_matrix2 = np.array([[1,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                                          #II_00
                      [1/2,	0,	1j/2,	0,	0,	0,	0,	0,	-1j/2,	0,	1/2,	0,	0,	0,	0,	0],                                              #XI_00
                    [1/2,	0,	-1/2,	0,	0,	0,	0,	0,	-1/2,	0,	1/2,	0,	0,	0,	0,	0],                                              #YI_00
                    [1/2,	1j/2,	0,	0,	-1j/2,	1/2,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                              #IX_00
                    [1/4,	1j/4,	1j/4,	-1/4,	-1j/4,	1/4,	1/4,	1j/4,	-1j/4,	1/4,	1/4,	1j/4,	-1/4,	-1j/4,	-1j/4,	1/4],#XX_00
                    [1/4,	1j/4,	-1/4,	-1j/4,	-1j/4,	1/4,	1j/4,	-1/4,	-1/4,	-1j/4,	1/4,	1j/4,	1j/4,	-1/4,	-1j/4,	1/4],#YX_00
                    [1/2,	-1/2,	0,	0,	-1/2,	1/2,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                              #IY_00
                    [1/4,	-1/4,	1j/4,	-1j/4,	-1/4,	1/4,	-1j/4,	1j/4,	-1j/4,	1j/4,	1/4,	-1/4,	1j/4,	-1j/4,	-1/4,	1/4],#XY_00
                    [1/4,	-1/4,	-1/4,	1/4,	-1/4,	1/4,	1/4,	-1/4,	-1/4,	1/4,	1/4,	-1/4,	1/4,	-1/4,	-1/4,	1/4],#YY_00 
                    
                    [0,	0,	0,	0,	0,	1,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                                              #II_01
                    [0,	0,	0,	0,	0,	1/2,	0,	1j/2,	0,	0,	0,	0,	0,	-1j/2,	0,	1/2],                                                #XI_01
                    [0,	0,	0,	0,	0,	1/2,	0,	-1/2,	0,	0,	0,	0,	0,	-1/2,	0,	1/2],                                                #YI_01
                    [1/2,	-1j/2,	0,	0,	1j/2,	1/2,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                              #IX_01
                    [1/4,	-1j/4,	1j/4,	1/4,	1j/4,	1/4,	-1/4,	1j/4,	-1j/4,	-1/4,	1/4,	-1j/4,	1/4,	-1j/4,	1j/4,	1/4],#XX_01
                    [1/4,	-1j/4,	-1/4,	1j/4,	1j/4,	1/4,	-1j/4,	-1/4,	-1/4,	1j/4,	1/4,	-1j/4,	-1j/4,	-1/4,	1j/4,	1/4],#YX_01
                    [1/2,	1/2,	0,	0,	1/2,	1/2,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0],                                              #IY_01
                    [1/4,	1/4,	1j/4,	1j/4,	1/4,	1/4,	1j/4,	1j/4,	-1j/4,	-1j/4,	1/4,	1/4,	-1j/4,	-1j/4,	1/4,	1/4],#XY_01
                    [1/4,	1/4,	-1/4,	-1/4,	1/4,	1/4,	-1/4,	-1/4,	-1/4,	-1/4,	1/4,	1/4,	-1/4,	-1/4,	1/4,	1/4],#YY_01
                    
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1,	0,	0,	0,	0,	0],                                                              #II_10
                    [1/2,	0,	-1j/2,	0,	0,	0,	0,	0,	1j/2,	0,	1/2,	0,	0,	0,	0,	0],                                              #XI_10
                    [1/2,	0,	1/2,	0,	0,	0,	0,	0,	1/2,	0,	1/2,	0,	0,	0,	0,	0],                                              #YI_10
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1/2,	1j/2,	0,	0,	-1j/2,	1/2],                                                #IX_10
                    [1/4,	1j/4,	-1j/4,	1/4,	-1j/4,	1/4,	-1/4,	-1j/4,	1j/4,	-1/4,	1/4,	1j/4,	1/4,	1j/4,	-1j/4,	1/4],#XX_10
                    [1/4,	1j/4,	1/4,	1j/4,	-1j/4,	1/4,	-1j/4,	1/4,	1/4,	1j/4,	1/4,	1j/4,	-1j/4,	1/4,	-1j/4,	1/4],#YX_10
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1/2,	-1/2,	0,	0,	-1/2,	1/2],                                                #IY_10
                    [1/4,	-1/4,	-1j/4,	1j/4,	-1/4,	1/4,	1j/4,	-1j/4,	1j/4,	-1j/4,	1/4,	-1/4,	-1j/4,	1j/4,	-1/4,	1/4],#XY_10
                    [1/4,   -1/4,	1/4,	-1/4,	-1/4,	1/4,	-1/4,	1/4,	1/4,	-1/4,	1/4,	-1/4,	-1/4,	1/4,	-1/4,	1/4],#YY_10
                    
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1],                                                              #II_11
                    [0,	0,	0,	0,	0,	1/2,	0,	-1j/2,	0,	0,	0,	0,	0,	1j/2,	0,	1/2],                                                #XI_11
                    [0,	0,	0,	0,	0,	1/2,	0,	1/2,	0,	0,	0,	0,	0,	1/2,	0,	1/2],                                                #YI_11
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1/2,	-1j/2,	0,	0,	1j/2,	1/2],                                                #IX_11
                    [1/4,	-1j/4,	-1j/4,	-1/4,	1j/4,	1/4,	1/4,	-1j/4,	1j/4,	1/4,	1/4,	-1j/4,	-1/4,	1j/4,	1j/4,	1/4],#XX_11
                    [1/4,	-1j/4,	1/4,	-1j/4,	1j/4,	1/4,	1j/4,	1/4,	1/4,	-1j/4,	1/4,	-1j/4,	1j/4,	1/4,	1j/4,	1/4],#YX_11
                    [0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1/2,	1/2,	0,	0,	1/2,	1/2],                                                #IY_11
                    [1/4,	1/4,	-1j/4,	-1j/4,	1/4,	1/4,	-1j/4,	-1j/4,	1j/4,	1j/4,	1/4,	1/4,	1j/4,	1j/4,	1/4,	1/4],#XY_11
                    [1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4,	1/4]])#YY_11



r_min, r_max = -1, 1
maxiter=5000
def func(coeffs):
           
    coeffs = np.array(coeffs).reshape(-1,1)
    coedds = real_to_complex(coeffs)
    left = M_vector
    right = M_matrix2.dot(coeffs).reshape(-1)
    
    return np.sum(np.abs(left-right).reshape(-1)**2)


def real_to_complex(z):      # real vector of length 2n -> complex of length n
    return z[:len(z)//2] + 1j * z[len(z)//2:]

def complex_to_real(z):      # complex vector of length n -> real of length 2n
    return np.concatenate((np.real(z), np.imag(z)))

def fidelity(rho, sigma):
    # Compute sqrt of rho
    sqrt_rho = sqrtm(rho)
    
    # Intermediate product
    product = sqrt_rho @ sigma @ sqrt_rho

    # sqrt of the product
    sqrt_product = sqrtm(product)

    # Trace and square
    fid = np.trace(sqrt_product)
    return np.real(fid)**2  # fidelity is real; remove small imaginary error

res = minimize(lambda z: func(real_to_complex(z)), x0=complex_to_real(np.ones(16)*0.5 + 0.0j))
components = real_to_complex(res.x)


I = np.eye(2)
X = np.array([[0,1], [1,0]]) 
Y = np.array([[0,-1j], [1j,0]]) 
Z = np.array([[1,0], [0,-1]]) 

II = np.kron(I,I)
IX, IY, IZ = np.kron(I,X), np.kron(I,Y), np.kron(I,Z)
XI, YI, ZI = np.kron(X,I), np.kron(Y,I), np.kron(Z,I)
XX, YX, ZX = np.kron(X,X), np.kron(Y,X), np.kron(Z,X)
XY, YY, ZY = np.kron(X,Y), np.kron(Y,Y), np.kron(Z,Y)
XZ, YZ, ZZ = np.kron(X,Z), np.kron(Y,Z), np.kron(Z,Z) 
paulis =  ['00', '01', '10', '11'] 
    
rho_list = []
rho_o= np.array([[components[0],components[1],components[2],components[3]],
                [components[4],components[5],components[6],components[7]],
                [components[8],components[9],components[10],components[11]],
                [components[12],components[13],components[14],components[15]]])

rho=rho_o               
# Sgg=np.array([1, 0, 0, 0])
# Sge=np.array([0, 1, 0, 0])
# Seg=np.array([0, 0, 1, 0])
# See=np.array([0, 0, 0, 1])

# # Psi_ideal=(Seg+1j*Sgf)/np.sqrt(2)
# Psi_ideal=Seg
rhoS = np.outer(Psi_ideal, np.conj(Psi_ideal))
DATA_SAVE=np.column_stack([rho_o,rhoS])                     

Fidelity=fidelity(rhoS, rho_o)

Fx=round(Fidelity,3)
print("fidelity=",Fx)
paulis = ['gg', 'ge', 'eg', 'ee']  # Updated labels

labels = ['gg', 'ge', 'eg', 'ee']
# Bar coordinates
_x = np.arange(4)
_y = np.arange(4)
_xx, _yy = np.meshgrid(_x, _y)
x, y = _xx.ravel(), _yy.ravel()
bottom = np.zeros_like(x)
width = depth = 0.9

# Normalize color scale to cover both real and imaginary parts
z_real = np.real(rho).ravel()
z_imag = np.imag(rho).ravel()
z_combined = np.concatenate([z_real, z_imag])
vmax = max(abs(z_combined))
norm = Normalize(vmin=-vmax, vmax=vmax)
cmap = cm.seismic

# --- Plot ---
fig = plt.figure(figsize=(12, 8))
fig.suptitle(r'test sequence%s, QST Fidelity=%s'%(test_sequence,Fx), fontsize=14)#, weight='bold')
# fig.suptitle(r'Ideal state of Checking and Data1 qubit: $|gf\rangle$, QST Fidelity=%s'%(Fx), fontsize=14)#, weight='bold') #test

ax1 = fig.add_subplot(121, projection='3d')
colors_real = cmap(norm(z_real))
ax1.bar3d(x, y, bottom, width, depth, z_real, color=colors_real, edgecolor='black', linewidth=0.4, shade=False)
ax1.set_title(f'Real', fontsize=12)
ax1.set_xticks(np.arange(4) + 0.45)
ax1.set_yticks(np.arange(4) + 0.45)
ax1.set_xticklabels(labels, fontsize=10)
ax1.set_yticklabels(labels, fontsize=10)
ax1.set_zlim([-vmax - 0.05, vmax + 0.05])
# ax1.set_xlabel('Ket', labelpad=8)
# ax1.set_ylabel('Bra', labelpad=8)
ax1.set_zlabel('Re(ρ)', labelpad=10)
ax1.view_init(elev=25, azim=-60)

ax2 = fig.add_subplot(122, projection='3d')
colors_imag = cmap(norm(z_imag))
ax2.bar3d(x, y, bottom, width, depth, z_imag, color=colors_imag, edgecolor='black', linewidth=0.4, shade=False)
ax2.set_title('Imaginary', fontsize=12)
ax2.set_xticks(np.arange(4) + 0.45)
ax2.set_yticks(np.arange(4) + 0.45)
ax2.set_xticklabels(labels, fontsize=10)
ax2.set_yticklabels(labels, fontsize=10)
ax2.set_zlim([-vmax - 0.05, vmax + 0.05])
# ax2.set_xlabel('Ket', labelpad=8)
# ax2.set_ylabel('Bra', labelpad=8)
ax2.set_zlabel('Im(ρ)', labelpad=10)
ax2.view_init(elev=25, azim=-60)

sm = cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])  # dummy array for colorbar
cbar = fig.colorbar(sm, ax=[ax1, ax2], shrink=0.6, aspect=30, pad=0.05, orientation='horizontal', location='bottom')
cbar.set_label('Amplitude', fontsize=10)

plt.subplots_adjust(left=0.07, right=0.93, top=0.9, bottom=0.3, wspace=0.3)

plt.show()


date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_QST.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

       
fn2 = os.path.join(r'C:\_Data', 'datas/%s_datASS.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn2)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn2, DATA_SAVE)


print("rho=\n",np.round(rho,3))

#%% Two qubit process tomography

from single_qubit import two_qubit_process_tomography_test
from numpy import kron


test_process = ['CR']
active_reset = True
left_e = True
pumping = False
pump_d = 'g'
stark_shift_tone = False
CR_pulse_length = qubit_cfg["CR_pulse_length"]
CR_power = qubit_cfg['CR_power']
SD_power = qubit_cfg['SD_power']
SD_phase = qubit_cfg['SD_phase']

expt_cfg={"test_process":test_process, # soccfg.deg2reg(3*360/101/2, gen_ch=3)
    "reps": 1, 
    "rounds":1,
    "stark_shift_tone":stark_shift_tone,
    "pumping":pumping,
    "pump_d":pump_d,
    "active_reset":active_reset,
    "left_e":left_e,
    "drive_length":soccfg.us2cycles(10),
    "CR_pulse_length":CR_pulse_length,
    "power":CR_power,
    "power_t":SD_power,
    "sele_phase":SD_phase
    }

config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
config['drive_length'] = np.sum(test_process=='CR')*(CR_pulse_length+4*4)+(len(test_process)-np.sum(test_process=='CR'))*max(qubit_cfg['sigma'][0],qubit_cfg['sigma'][1])*4 + soccfg.us2cycles(1)

print(config)
process_tomography=two_qubit_process_tomography_test.processtomographyProgram(soccfg, config)
avgi, avgq = process_tomography.acquire(soc, load_pulses=True, progress=True, threshold=[config['threshold'],config['threshold_trans']], angle=[0,0])

I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.array([[1, 0], [0, -1]])

pauli_basis = [
    np.kron(Z, Z),
    np.kron(Z, X),
    np.kron(Z, Y),
    np.kron(X, Z),
    np.kron(X, X),
    np.kron(X, Y),
    np.kron(Y, Z),
    np.kron(Y, X),
    np.kron(Y, Y),
]

def reconstruct_density_matrix(expectations):
    """Reconstruct 4x4 density matrix from 9 expectation values."""
    rho = 0.25 * I4
    for i, E in enumerate(expectations):
        rho += 0.25 * expectations[i] * pauli_basis[i]
    return rho

I4 = np.eye(4, dtype=complex)

if active_reset:
    measurement_result = []
else:
    measurement_result = []

reconstructed_density_matrices = [reconstruct_density_matrix(m) for m in measurement_result]

rho = np.round(reconstructed_density_matrices[0], 3)
print(np.round(rho, 3))





#%% Simutaneous single qubit Randomized benchmarking without joint readout
if 1: 
    from single_qubit import simutaneous_single_qubit_RB
    from single_qubit import Power_Rabi
    from single_qubit import Power_rabi_with_sep_drive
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
    
    gate_seq = ['I','X','Y','YX','Pp','Pn','Np','Nn','pP','pN','nP','nN','P','N','p','n','NpP','NnP','Xp',
                'Xn','YP','YN','PpP','NpN']

    n_seq_per_readout = 8
    readout_num = 6
    rep_num = 10
    stark_shift_tone = False
    use_active_reset = True # Only for fluxonium
    
    single_shot_readout = True
    
    
    if not single_shot_readout:
        g_avg_list_trans = []
        e_avg_list_trans = []
        g_avg_list_flux = []
        e_avg_list_flux = []
        ys_list_trans = []
        ys_list_flux = []
        
        def gate_fidelity(params,seq_num,data):
            result = params['fidelity']**(seq_num)
            return data-result
        def updated_gate_fidelity(params,seq_num,data):
            result = params['A']*params['fidelity']**(seq_num)+0.5
            return data-result
        
        for repeat_num in range(rep_num):
            print('Random sequence number %d'%(repeat_num))
    
            if stark_shift_tone == False:
                expt_cfg={
                        "start":0, "step":qubit_cfg['pi_gain'][1], "expts":2, "reps": 1, 
                        "rounds":4000 
                       }
                config={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs
                config["qubit_ch"] = config["qubit_ch"][1]
                config["output_ch"] = [config["output_ch"][1]]
                config["ro_length"] = config["ro_length"][1]
                config["f_res"] = config["f_res"][1]
                config["ro_phase"] = config["ro_phase"][1]
                config["ro_gain"] = config["ro_gain"][1]
                config["sigma"] = config["sigma"][1]
                config["pi_gain"] = config["pi_gain"][1]
                config["f_ge"] = config["f_ge"][1]
                config["delta"] = config["delta"][1]
                config["alpha"] = config["alpha"][1]
                config["qubit_ch_nqz"] = config["qubit_ch_nqz"][1]

                # print(config)
                rabi=Power_Rabi.AmplitudeRabiProgram(soccfg, config)
            else:
                expt_cfg={
                        "start":0, "step":qubit_cfg['pi_gain'][1], "expts":2, "reps": 1, 
                        "rounds":3000,
                        "drive_length": qubit_cfg['sigma']*4+soccfg.us2cycles(1, gen_ch=hw_cfg["trans_stark_ch"]),
                       }
                config={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs
                config["qubit_ch"] = config["qubit_ch"][1]
                config["output_ch"] = config["output_ch"][1]
                config["ro_length"] = config["ro_length"][1]
                config["f_res"] = config["f_res"][1]
                config["ro_phase"] = config["ro_phase"][1]
                config["ro_gain"] = config["ro_gain"][1]
                config["sigma"] = config["sigma"][1]
                config["pi_gain"] = config["pi_gain"][1]
                config["f_ge"] = config["f_ge"][1]
                config["delta"] = config["delta"][1]
                config["alpha"] = config["alpha"][1]
                config["qubit_ch_nqz"] = config["qubit_ch_nqz"][1]
                
                # print(config)
                rabi=Power_rabi_with_sep_drive.AmplitudeRabiProgram(soccfg, config)
            x_pts, avgi, avgq  = rabi.acquire(soc, load_pulses=True,progress=True)
            g_avg = avgi[0][0][0]
            e_avg = avgi[0][0][1]
            g_avg_list_trans.append(g_avg)
            e_avg_list_trans.append(e_avg)
            
            expt_cfg={
                    "start":0, "step":qubit_cfg['pi_gain'][0], "expts":2, "reps": 1, 
                    "rounds":3000
                   }
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            # config['qubit_ch'] = config['qubit2_ch']
            # config['sigma'] = soccfg.us2cycles(0.02, gen_ch=config['qubit_ch'])
            # config['ro_gain'] = config['ro_gain']
            config["reset_threshold"] = int(config["threshold"]*config["ro_length"][0])
            config['ar_delay'] = 3
            # config['f_res'] = 8030.6
            config['relax_delay'] = 50
            config["qubit_ch"] = config["qubit_ch"][0]
            config["output_ch"] = [config["output_ch"][0]]
            config["ro_length"] = config["ro_length"][0]
            config["f_res"] = config["f_res"][0]
            config["ro_phase"] = config["ro_phase"][0]
            config["ro_gain"] = config["ro_gain"][0]
            config["sigma"] = config["sigma"][0]
            config["pi_gain"] = config["pi_gain"][0]
            config["f_ge"] = config["f_ge"][0]
            config["delta"] = config["delta"][0]
            config["alpha"] = config["alpha"][0]
            config["qubit_ch_nqz"] = config["qubit_ch_nqz"][0]
            
            # print(config)
            rabi=Active_Reset_Power_Rabi.AmplitudeRabiProgram(soccfg, config)
            x_pts, avgi, avgq  = rabi.acquire(soc, load_pulses=True,progress=True)
            g_avg = avgi[0][1][0]
            e_avg = avgi[0][1][1]
            g_avg_list_flux.append(g_avg)
            e_avg_list_flux.append(e_avg)
            
            seq_trans = []
            inv_seq_trans = []
            seq_flux = []
            inv_seq_flux = []
            for i in range(int(readout_num*n_seq_per_readout)):
                seq_trans.append(np.random.randint(24))
                seq_flux.append(np.random.randint(24))
            gate_temp = 0
            gate_temp_flux = 0
            for j in range(len(seq_trans)):
                gate_temp = c1_table[gate_temp][seq_trans[j]]
                inv_gates = int(np.where(c1_table[gate_temp,:] == 0)[0][0])
                # inv_seq.append(int(inv_gate_map[gate_temp]))
                inv_seq_trans.append(int(inv_gates))
                gate_temp_flux = c1_table[gate_temp_flux][seq_flux[j]]
                inv_gates_flux = int(np.where(c1_table[gate_temp_flux,:] == 0)[0][0])
                # inv_seq.append(int(inv_gate_map[gate_temp]))
                inv_seq_flux.append(int(inv_gates_flux))
                
            for i in range(len(seq_trans)):
                seq_trans[i] = gate_seq[seq_trans[i]]
                seq_flux[i] = gate_seq[seq_flux[i]]
     
            for i in range(len(inv_seq_trans)):
                inv_seq_trans[i] = gate_seq[inv_seq_trans[i]]
                inv_seq_flux[i] = gate_seq[inv_seq_flux[i]]
                        
            gate_trans = np.array(seq_trans)
            inv_seq_trans = np.array(inv_seq_trans)
            gate_flux = np.array(seq_flux)
            inv_seq_flux = np.array(inv_seq_flux)
            
            expt_cfg={ "gate_type_trans":gate_trans, "gate_type_flux":gate_flux, "reps": 1, "n_seq_per_readout": n_seq_per_readout,
                      "readout_num":readout_num, "stark_shift_tone":stark_shift_tone, "use_active_reset":use_active_reset,
                      "inv_gate_trans":inv_seq_trans, "inv_gate_flux":inv_seq_flux, "relax_delay":800, "rounds": 2000
                      }
            cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs
            
            # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
            print(cfg)
            sqf = simutaneous_single_qubit_RB.SinglequbitgatefidelityProgram(soccfg, cfg)
            avgi, avgq = sqf.acquire(soc, load_pulses=True,progress=True)
        
            phase = np.angle(np.exp(1j*1)*(avgi[0]+1j*avgq[0]), deg =True)
            amp = np.abs(np.exp(1j*1)*(avgi[0]+1j*avgq[0]))
            vproj = (e_average - g_average)/np.abs(e_average - g_average)
            proj_v = avgi[0]+1j*avgq[0] - g_average
            proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
            # plt.figure()
            xs = np.linspace(n_seq_per_readout-1,len(gate_trans)-1,readout_num)
            ys = 1-(avgi[0]-g_avg_list_flux[-1])/(e_avg_list_flux[-1]-g_avg_list_flux[-1])
            # plt.plot(xs,avgi[0])
            
            # plt.show()
            # for i in range(len(gate)):
    
            params = lmfit.Parameters()
            params.add('fidelity', value=0.95)
            params.add('A', value=0.45)
    
            result = lmfit.minimize(updated_gate_fidelity, params, args=(xs, ys))
    
            lmfit.report_fit(result.params)
                
            plt.figure()
            plt.title('Fluxonium')
            plt.plot(xs,ys,label="Experiment")
            plt.plot(xs,-updated_gate_fidelity(result.params,xs,0),label='Fit, gate fidelity=%.3f'%((1+result.params['fidelity'].value)/2))
            plt.xlabel('Cliford gate number')
            plt.ylabel('Probability in |0>')
            plt.legend()
            plt.show()
            
            ys_list_flux.append(ys)
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_Single_qubit_sim_RB_fluxonium.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            QA = np.array(gate_flux)
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_sim_RB_fluxonium_gate.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA, fmt="%s")
            
            QA = np.concatenate([xs,ys])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_sim_RB_fluxonium.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA, fmt="%s")
            
            phase = np.angle(np.exp(1j*1)*(avgi[1]+1j*avgq[1]), deg =True)
            amp = np.abs(np.exp(1j*1)*(avgi[1]+1j*avgq[1]))
            vproj = (e_average - g_average)/np.abs(e_average - g_average)
            proj_v = avgi[1]+1j*avgq[1] - g_average
            proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
            # plt.figure()
            xs = np.linspace(n_seq_per_readout-1,len(gate_trans)-1,readout_num)
            ys = 1-(avgi[1]-g_avg_list_trans[-1])/(e_avg_list_trans[-1]-g_avg_list_trans[-1])
            # plt.plot(xs,avgi[0])
            
            # plt.show()
            # for i in range(len(gate)):
    
            params = lmfit.Parameters()
            params.add('fidelity', value=0.95)
            params.add('A', value=0.45)
    
            result = lmfit.minimize(updated_gate_fidelity, params, args=(xs, ys))
    
            lmfit.report_fit(result.params)
                
            plt.figure()
            plt.title('Transmon')
            plt.plot(xs,ys,label="Experiment")
            plt.plot(xs,-updated_gate_fidelity(result.params,xs,0),label='Fit, gate fidelity=%.3f'%((1+result.params['fidelity'].value)/2))
            plt.xlabel('Cliford gate number')
            plt.ylabel('Probability in |0>')
            plt.legend()
            plt.show()
            
            ys_list_trans.append(ys)
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_Single_qubit_sim_RB_transmon.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            QA = np.array(gate_trans)
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_sim_RB_transmon_gate.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA, fmt="%s")
            
            QA = np.concatenate([xs,ys])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_sim_RB_transmon.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA, fmt="%s")
    
        print()
        print('Final result')
        # xs = np.linspace(7,79,9)
        ys_avg_t = []
        for i in range(len(ys_list_trans[0])):
            ys_temp = 0
            for j in range(len(ys_list_trans)):
                ys_temp = ys_temp + ys_list_trans[j][i]/len(ys_list_trans)
            ys_avg_t.append(ys_temp)
        ys_avg_t = np.array(ys_avg_t)
        params = lmfit.Parameters()
        params.add('fidelity', value=0.95)
        params.add('A', value=0.45)
        result = lmfit.minimize(updated_gate_fidelity, params, args=(xs, ys_avg_t))
    
        lmfit.report_fit(result.params)
        plt.figure('Transmon RB sequence result')
        plt.plot(xs,ys_avg_t,label="Experiment")
        plt.plot(xs,-updated_gate_fidelity(result.params,xs,0),label='Fit, gate fidelity=%.3f'%((1+result.params['fidelity'].value)/2))
        plt.xlabel('Cliford gate number')
        plt.ylabel('Probability in |0>')
        plt.legend()
        plt.show()
        
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_Sim_single_qubit_RB_final_transmon.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([xs,ys_avg_t])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_Sim_single_qubit_RB_final_transmon.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA, fmt="%s")
        
        ys_avg_f = []
        for i in range(len(ys_list_flux[0])):
            ys_temp = 0
            for j in range(len(ys_list_flux)):
                ys_temp = ys_temp + ys_list_flux[j][i]/len(ys_list_flux)
            ys_avg_f.append(ys_temp)
        ys_avg_f = np.array(ys_avg_f)
        params = lmfit.Parameters()
        params.add('fidelity', value=0.95)
        params.add('A', value=0.45)
        result = lmfit.minimize(updated_gate_fidelity, params, args=(xs, ys_avg_f))
    
        lmfit.report_fit(result.params)
        plt.figure('Fluxonium RB sequence result')
        plt.plot(xs,ys_avg_f,label="Experiment")
        plt.plot(xs,-updated_gate_fidelity(result.params,xs,0),label='Fit, gate fidelity=%.3f'%((1+result.params['fidelity'].value)/2))
        plt.xlabel('Cliford gate number')
        plt.ylabel('Probability in |0>')
        plt.legend()
        plt.show()
        
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_Sim_single_qubit_RB_final_fluxonium.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([xs,ys_avg_t])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_Sim_single_qubit_RB_final_fluxonium.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA, fmt="%s")
    

    elif single_shot_readout:
        ys_list_trans = []
        ys_list_flux = []
        
        def gate_fidelity(params,seq_num,data):
            result = params['fidelity']**(seq_num)
            return data-result
        def updated_gate_fidelity(params,seq_num,data):
            result = params['A']*params['fidelity']**(seq_num)+0.5
            return data-result
        
        for repeat_num in range(rep_num):
            print('Random sequence number %d'%(repeat_num))
            
            seq_trans = []
            inv_seq_trans = []
            seq_flux = []
            inv_seq_flux = []
            for i in range(int(readout_num*n_seq_per_readout)):
                seq_trans.append(np.random.randint(24))
                seq_flux.append(np.random.randint(24))
            gate_temp = 0
            gate_temp_flux = 0
            for j in range(len(seq_trans)):
                gate_temp = c1_table[gate_temp][seq_trans[j]]
                inv_gates = int(np.where(c1_table[gate_temp,:] == 0)[0][0])
                # inv_seq.append(int(inv_gate_map[gate_temp]))
                inv_seq_trans.append(int(inv_gates))
                gate_temp_flux = c1_table[gate_temp_flux][seq_flux[j]]
                inv_gates_flux = int(np.where(c1_table[gate_temp_flux,:] == 0)[0][0])
                # inv_seq.append(int(inv_gate_map[gate_temp]))
                inv_seq_flux.append(int(inv_gates_flux))
                
            for i in range(len(seq_trans)):
                seq_trans[i] = gate_seq[seq_trans[i]]
                seq_flux[i] = gate_seq[seq_flux[i]]
     
            for i in range(len(inv_seq_trans)):
                inv_seq_trans[i] = gate_seq[inv_seq_trans[i]]
                inv_seq_flux[i] = gate_seq[inv_seq_flux[i]]
                        
            gate_trans = np.array(seq_trans)
            inv_seq_trans = np.array(inv_seq_trans)
            gate_flux = np.array(seq_flux)
            inv_seq_flux = np.array(inv_seq_flux)
            
            expt_cfg={ "gate_type_trans":gate_trans, "gate_type_flux":gate_flux, "reps": 1, "n_seq_per_readout": n_seq_per_readout,
                      "readout_num":readout_num, "stark_shift_tone":stark_shift_tone, "use_active_reset":use_active_reset,
                      "inv_gate_trans":inv_seq_trans, "inv_gate_flux":inv_seq_flux, "relax_delay":800, "rounds": 2000
                      }
            cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs
            
            # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
            print(cfg)
            sqf = simutaneous_single_qubit_RB.SinglequbitgatefidelityProgram(soccfg, cfg)
            avgi, avgq = sqf.acquire(soc, load_pulses=True,progress=True,  threshold=[config['threshold'],config['threshold_trans']],angle=[0,0])
        
            # phase = np.angle(np.exp(1j*1)*(avgi[0]+1j*avgq[0]), deg =True)
            # amp = np.abs(np.exp(1j*1)*(avgi[0]+1j*avgq[0]))
            # vproj = (e_average - g_average)/np.abs(e_average - g_average)
            # proj_v = avgi[0]+1j*avgq[0] - g_average
            # proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
            # plt.figure()
            if not use_active_reset:
                xs = np.linspace(n_seq_per_readout-1,len(gate_trans)-1,readout_num)
                ys = 1-avgi[0]
            else:
                xs = np.linspace(n_seq_per_readout-1,len(gate_trans)-1,readout_num)
                ys = 1-avgi[0][1::2]
            # plt.plot(xs,avgi[0])
            
            # plt.show()
            # for i in range(len(gate)):
    
            params = lmfit.Parameters()
            params.add('fidelity', value=0.95)
            params.add('A', value=0.45)
    
            result = lmfit.minimize(updated_gate_fidelity, params, args=(xs, ys))
    
            lmfit.report_fit(result.params)
                
            plt.figure()
            plt.title('Fluxonium')
            plt.plot(xs,ys,label="Experiment")
            plt.plot(xs,-updated_gate_fidelity(result.params,xs,0),label='Fit, gate fidelity=%.3f'%((1+result.params['fidelity'].value)/2))
            plt.xlabel('Cliford gate number')
            plt.ylabel('Probability in |0>')
            plt.legend()
            plt.show()
            
            ys_list_flux.append(ys)
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_Single_qubit_sim_RB_fluxonium.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            QA = np.array(gate_flux)
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_sim_RB_fluxonium_gate.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA, fmt="%s")
            
            QA = np.concatenate([xs,ys])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_sim_RB_fluxonium.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA, fmt="%s")
            
            # phase = np.angle(np.exp(1j*1)*(avgi[1]+1j*avgq[1]), deg =True)
            # amp = np.abs(np.exp(1j*1)*(avgi[1]+1j*avgq[1]))
            # vproj = (e_average - g_average)/np.abs(e_average - g_average)
            # proj_v = avgi[1]+1j*avgq[1] - g_average
            # proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
            # plt.figure()
            xs = np.linspace(n_seq_per_readout-1,len(gate_trans)-1,readout_num)
            ys = 1-avgi[1]
            # plt.plot(xs,avgi[0])
            
            # plt.show()
            # for i in range(len(gate)):
    
            params = lmfit.Parameters()
            params.add('fidelity', value=0.95)
            params.add('A', value=0.45)
    
            result = lmfit.minimize(updated_gate_fidelity, params, args=(xs, ys))
    
            lmfit.report_fit(result.params)
                
            plt.figure()
            plt.title('Transmon')
            plt.plot(xs,ys,label="Experiment")
            plt.plot(xs,-updated_gate_fidelity(result.params,xs,0),label='Fit, gate fidelity=%.3f'%((1+result.params['fidelity'].value)/2))
            plt.xlabel('Cliford gate number')
            plt.ylabel('Probability in |0>')
            plt.legend()
            plt.show()
            
            ys_list_trans.append(ys)
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_Single_qubit_sim_RB_transmon.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            QA = np.array(gate_trans)
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_sim_RB_transmon_gate.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA, fmt="%s")
            
            QA = np.concatenate([xs,ys])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_sim_RB_transmon.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA, fmt="%s")
    
        print()
        print('Final result')
        # xs = np.linspace(7,79,9)
        ys_avg_t = []
        for i in range(len(ys_list_trans[0])):
            ys_temp = 0
            for j in range(len(ys_list_trans)):
                ys_temp = ys_temp + ys_list_trans[j][i]/len(ys_list_trans)
            ys_avg_t.append(ys_temp)
        ys_avg_t = np.array(ys_avg_t)
        params = lmfit.Parameters()
        params.add('fidelity', value=0.95)
        params.add('A', value=0.45)
        result = lmfit.minimize(updated_gate_fidelity, params, args=(xs, ys_avg_t))
    
        lmfit.report_fit(result.params)
        plt.figure('Transmon RB sequence result')
        plt.plot(xs,ys_avg_t,label="Experiment")
        plt.plot(xs,-updated_gate_fidelity(result.params,xs,0),label='Fit, gate fidelity=%.3f'%((1+result.params['fidelity'].value)/2))
        plt.xlabel('Cliford gate number')
        plt.ylabel('Probability in |0>')
        plt.legend()
        plt.show()
        
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_Sim_single_qubit_RB_final_transmon.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([xs,ys_avg_t])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_Sim_single_qubit_RB_final_transmon.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA, fmt="%s")
        
        ys_avg_f = []
        for i in range(len(ys_list_flux[0])):
            ys_temp = 0
            for j in range(len(ys_list_flux)):
                ys_temp = ys_temp + ys_list_flux[j][i]/len(ys_list_flux)
            ys_avg_f.append(ys_temp)
        ys_avg_f = np.array(ys_avg_f)
        params = lmfit.Parameters()
        params.add('fidelity', value=0.95)
        params.add('A', value=0.45)
        result = lmfit.minimize(updated_gate_fidelity, params, args=(xs, ys_avg_f))
    
        lmfit.report_fit(result.params)
        plt.figure('Fluxonium RB sequence result')
        plt.plot(xs,ys_avg_f,label="Experiment")
        plt.plot(xs,-updated_gate_fidelity(result.params,xs,0),label='Fit, gate fidelity=%.3f'%((1+result.params['fidelity'].value)/2))
        plt.xlabel('Cliford gate number')
        plt.ylabel('Probability in |0>')
        plt.legend()
        plt.show()
        
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_Sim_single_qubit_RB_final_fluxonium.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([xs,ys_avg_t])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_Sim_single_qubit_RB_final_fluxonium.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA, fmt="%s")
    
