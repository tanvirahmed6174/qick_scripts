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

hw_cfg={"ro_ch":0,   # originally 1
        "ro_ch_nqz":1,
        "qubit_ch": 4, # Drive line is 0, #4 fluxonium charge line
        "qubit_ch_nqz": 2,
        # "output_ch":[0],
        "output_ch":[0],

        # 'qubit2_ch' : 2, # 6 for drive line
        # 'qubit2_ch_nqz' : 2,
        'trans_stark_ch': 4, # 6 for drive line
        'trans_stark_ch_nqz' : 2,
        'fluxonium_stark_ch': 1, # 6 for drive line
        'fluxonium_stark_ch_nqz' : 2,
         # 'DC_ch': 6,
         "qubit_ch_CR": 1,
         "qubit_ch_CR_nqz": 1,
         "ro_cancel_ch":6,
         "ro_cancel_ch_nqz":1
       }

readout_cfg={
    "ro_length":100, # [Clock ticks]# 1 clock tick = 2.3 ns
    'ro_adc_length':100//1.4,
    # "f_res": 50.0, # [MHz]
    "f_res": 194, # [MHz]
    # "f_res": 302.9, # [MHz]
    
    "ro_phase": 2331642826,
    "adc_trig_offset": 250, # [Clock ticks]
    "ro_gain":4000, # 1 - 32000
    # "cavity_length": soccfg.us2cycles(0, gen_ch=hw_cfg["ro_ch"])
    }

# pi_gain= 25742
# pi_gain= int(13284)#integer
# pi_gain= 24133#integer, without stark shift
# pi_gain= int(23431)#integer, 11.20
# pi_gain= int(28561)#integer, 11.20
# pi_gain= int(17628) # without stark shift
# pi_gain= int(27918) # without stark shift
pi_gain= int(27594) # without stark shift



# pi_gain= int(20192) #with stark shift



# pi_gain= 7146#integer, charge line

qubit_cfg={
    'pulse_type':'drag', #gaussian or square or drag
    # "sigma":soccfg.us2cycles(0.02, gen_ch=hw_cfg['qubit_ch']), #transmission line
    "sigma":3, #drive line
    # "sigma":6, #drive line
    # "sigma":soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']), #charge line
    "sigma_selective": soccfg.us2cycles(0.100, gen_ch=hw_cfg['qubit_ch']),
    "pi_gain":pi_gain,
    "pi2_gain":pi_gain//2, 
    "f_ge" :5224.63,#Without stark shift,
    # "f_ge" :3891.307, #actual freq Without stark shift
    # "f_ge" :5239.92, #with stark shift
    # "f_ge" :3894.46, #with stark shift
    # "sigma_ef":soccfg.us2cycles(0.04, gen_ch=hw_cfg['qubit_ch']), #transmission line
    "sigma_ef":4, #charge line
    # "f_ef":3695.5,
    # "f_ef":3695.4,
    "f_ef":5043.6,
    "relax_delay": 400,
    "pi_ef":13658,   #int
    "delta" : 202, # anhamrmonicity of the qubit
    # "delta" : 237.34, # anhamrmonicity of the qubit
    "alpha": 0.06#0.358#-0.27  # drag coefficient, with stark shift
    # "alpha": 0.186#0.358#-0.27  # drag coefficient, without stark shift
}


pi_gain_CR= int(25687)#integer

qubit_cfg_for_CR = {
    'pulse_type':'gaussian', #gaussian or square
    # "sigma":soccfg.us2cycles(0.01, gen_ch=hw_cfg['qubit_ch']), #drive line
    "sigma_CR":soccfg.us2cycles(0.5, gen_ch=hw_cfg['qubit_ch_CR']), #charge line
    "sigma_selective_CR": soccfg.us2cycles(0.500, gen_ch=hw_cfg['qubit_ch_CR']),
    "pi_gain_CR":pi_gain_CR,
    "pi2_gain_CR":pi_gain_CR//2, 
    # "f_ge" :3829.02,
    # "f_ge" :3938.38, #actual freq
    # "f_ge" :3932.35, #with stark shift
    "f_ge_CR" :3937.068,
    "sigma_ef_CR":soccfg.us2cycles(0.5, gen_ch=hw_cfg['qubit_ch_CR']), #transmission line
    # "sigma_ef":soccfg.us2cycles(0.02, gen_ch=hw_cfg['qubit_ch']), #charge line
    # "f_ef":3695.5,
    # "f_ef":3695.4,
    "f_ef_CR":3720.26,
    "relax_delay_CR": 400,
    "pi_ef_CR":8387,   #int}
}

# stark_cfg={
#     'drive_amp_trans':int(20000),#8000,
#     'drive_amp_fluxonium':25000,#16000,
#     'drive_freq':4950, #3700,
#     'drive_phase_trans':0,
#     'drive_phase_fluxonium':60,#330
#     }

stark_cfg={
    'drive_amp_trans':int(2600),#8000,
    'drive_amp_fluxonium':2600,#16000,
    'drive_freq':3850, #3700,
    'drive_phase_trans':0,
    'drive_phase_fluxonium':261,#330
    }

g_average = (0.13098948655543707+1.176578064097821j)
e_average = (0.7918545260733839+1.1566461125271736j)

#%% Functions
def Gaussfit(params, x, y):
    est = params['Amp'] * np.exp(-(x-params['freq'])**2/(2 * params['kappa']**2)) + params['off']
    
    return y - est

def gaussian_sum(params, x, data):
    g1 = params['amp1'] * np.exp(-.5 * ((x - params['mean1']) / params['std1']) ** 2)
    g2 = params['amp2'] * np.exp(-.5 * ((x - params['mean2']) / params['std2']) ** 2)
    return data - (g1 + g2)


def hist(data=None, plot=True, ran=1.0, title = None,set_thres = False, for_active_reset = False):#, unrotated_output = False):
    
    ig = data[0]
    qg = data[1]
    ie = data[2]
    qe = data[3]

    numbins = 200
    
    xg, yg = np.median(ig), np.median(qg)
    xe, ye = np.median(ie), np.median(qe)
    
    # if unrotated_output:
    #     xg_final = xg
    #     yg_final = yg
    #     xe_final = xe
    #     ye_final = ye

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
    
    SNR = np.abs(means[index_e] - means[index_g]) / (stds[index_e] + stds[index_g])
    print('SNR = ', SNR)
    
    if title is not None:
        plt.suptitle(title, fontsize=16)
        # plt.title(title)
    plt.tight_layout()

    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_hist.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,np.array([g_hist, e_hist])])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_hist.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    
    if for_active_reset:
        return fidelity, threshold, theta, xg + 1j * yg, xe + 1j * ye, P_gg_1, P_ee_1
    else:
        return fid, threshold_1, theta, xg + 1j * yg, xe + 1j * ye, P_gg, P_ee

def hist_QND(data=None, plot=True, ran=1.0, title = None,set_thres = False, for_active_reset = False):
    
    ig = data[0]
    qg = data[1]
    ig_QND = data[2]
    qg_QND = data[3]
    ie = data[4]
    qe = data[5]
    ie_QND = data[6]
    qe_QND = data[7]

    numbins = 100
    
    xg, yg = np.median(ig), np.median(qg)
    xg_QND, yg_QND = np.median(ig_QND), np.median(qg_QND)
    xe, ye = np.median(ie), np.median(qe)
    xe_QND, ye_QND = np.median(ie_QND), np.median(qe_QND)

    

    if plot==True:
        fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(16, 5))
        fig.tight_layout()

        axs[0].scatter(ig, qg, label='g', color='b', marker='*',alpha = 0.1)
        axs[0].scatter(ie, qe, label='e', color='r', marker='*',alpha = 0.1)
        axs[0].scatter(ig_QND, qg_QND, label='g_QND', color='y', marker='*',alpha = 0.1)
        axs[0].scatter(ie_QND, qe_QND, label='e_QND', color='g', marker='*',alpha = 0.1)
        axs[0].scatter(xg, yg, color='k', marker='o')
        axs[0].scatter(xe, ye, color='k', marker='o')
        axs[0].scatter(xg_QND, yg_QND, color='white', marker='o')
        axs[0].scatter(xe_QND, ye_QND, color='white', marker='o')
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
    ig_QND_new = ig_QND*np.cos(theta) - qg_QND*np.sin(theta)
    qg_QND_new = ig_QND*np.sin(theta) + qg_QND*np.cos(theta)

    ie_new = ie*np.cos(theta) - qe*np.sin(theta)
    qe_new = ie*np.sin(theta) + qe*np.cos(theta)
    ie_QND_new = ie_QND*np.cos(theta) - qe_QND*np.sin(theta)
    qe_QND_new = ie_QND*np.sin(theta) + qe_QND*np.cos(theta)
    
    
    """New means of each blob"""
    xg, yg = np.median(ig_new), np.median(qg_new)
    xe, ye = np.median(ie_new), np.median(qe_new)
    xg_QND, yg_QND = np.median(ig_QND_new), np.median(qg_QND_new)
    xe_QND, ye_QND = np.median(ie_QND_new), np.median(qe_QND_new)
    
    
    if set_thres:
        print(f'g_average = {xg + 1j * yg}')
        print(f'e_average = {xe + 1j * ye}')       
    
    #print(xg, xe)
    
    xlims = [xg-ran, xe+ran]
    ylims = [yg-ran, yg+ran]

    if plot==True:
        axs[1].scatter(ig_new, qg_new, label='g', color='b', marker='*')
        axs[1].scatter(ie_new, qe_new, label='e', color='r', marker='*')
        axs[1].scatter(ig_QND_new, qg_QND_new, label='g', color='y', marker='*')
        axs[1].scatter(ie_QND_new, qe_QND_new, label='e', color='g', marker='*')
        axs[1].scatter(xg, yg, color='k', marker='o')
        axs[1].scatter(xe, ye, color='k', marker='o') 
        axs[0].scatter(xg_QND, yg_QND, color='white', marker='o')
        axs[0].scatter(xe_QND, ye_QND, color='white', marker='o')
        
        axs[1].set_xlabel('I (a.u.)')
        axs[1].legend(loc='lower right')
        axs[1].set_title('Rotated')
        axs[1].axis('equal')

        """X and Y ranges for histogram"""
        
        ng, binsg, pg = axs[2].hist(ig_new, bins=numbins, range = xlims, color='b', label='g', alpha=0.5)
        ne, binse, pe = axs[2].hist(ie_new, bins=numbins, range = xlims, color='r', label='e', alpha=0.5)
        ng_QND, binsg_QND, pg_QND = axs[2].hist(ig_QND_new, bins=numbins, range = xlims, color='y', label='g_QND', alpha=0.5)
        ne_QND, binse_QND, pe_QND = axs[2].hist(ie_QND_new, bins=numbins, range = xlims, color='g', label='e_QND', alpha=0.5)
        
        axs[2].set_xlabel('I(a.u.)')       
        
    else:        
        ng, binsg = np.histogram(ig_new, bins=numbins, range = xlims)
        ne, binse = np.histogram(ie_new, bins=numbins, range = xlims)
        ng_QND, binsg_QND = np.histogram(ig_QND_new, bins=numbins, range = xlims)
        ne_QND, binse_QND = np.histogram(ie_QND_new, bins=numbins, range = xlims)

    """Compute the fidelity using overlap of the histograms"""
    contrast = np.abs((( np.cumsum(ng) + np.sum(ne) - np.cumsum(ne)) / (ng.sum() + ne.sum())))
    # print(ng, ne, np.cumsum(ng),contrast)
    tind=contrast.argmax()
    threshold_1=binsg[tind]
    fid = contrast[tind]
    axs[2].set_title(f"Fidelity = {fid*100:.2f}%")



    # g_project = ig_new
    # e_project = ie_new
    
      
    #P(g|g), P(e|e) calculation
    
    P_gg = np.cumsum(ng)[tind] / np.sum(ng)
    P_ee = (np.sum(ne)-np.cumsum(ne)[tind]) / np.sum(ne)
    
    
    # QNDness calculation using confusion matrix. Ref: pracrtical guide tutorial
    
    print(P_gg)
    print(P_ee)
    Lambda_M = np.array([[P_gg,1-P_ee],[1-P_gg,P_ee]])
    Lambda_M_inv = np.linalg.inv(Lambda_M)
    
    fidelity_test = 1- 0.5*((1-P_gg)+(1-P_ee))
    print("\n fidelity_test = ", fidelity_test)
    
    P_m2_m1_given_0i = {(0,0):np.sum((ig_new < threshold_1) & (ig_QND_new < threshold_1))/len(ig),
                        (1,0):np.sum((ig_new < threshold_1) & (ig_QND_new > threshold_1))/len(ig),
                        (0,1):np.sum((ig_new > threshold_1) & (ig_QND_new < threshold_1))/len(ig),
                        (1,1):np.sum((ig_new > threshold_1) & (ig_QND_new > threshold_1))/len(ig) }
    
    P_m2_m1_given_1i = {(0,0):np.sum((ie_new < threshold_1) & (ie_QND_new < threshold_1))/len(ie),
                        (1,0):np.sum((ie_new < threshold_1) & (ie_QND_new > threshold_1))/len(ie),
                        (0,1):np.sum((ie_new > threshold_1) & (ie_QND_new < threshold_1))/len(ie),
                        (1,1):np.sum((ie_new > threshold_1) & (ie_QND_new > threshold_1))/len(ie) }
    
    print("Lambda_M =\n", Lambda_M)
    print("\nLambda_M_inv =\n", Lambda_M_inv)
    
    print("\nP_m2_m1_given_0i =")
    for key, value in P_m2_m1_given_0i.items():
        print(f"  {key}: {value:.6f}")
    
    print("\nP_m2_m1_given_1i =")
    for key, value in P_m2_m1_given_1i.items():
        print(f"  {key}: {value:.6f}")

    
        # Step 3: Function to compute marginalized probability over post-M1 state
    def compute_post_m1_state(joint_probs, target_state):
        result = 0.0
        for m1 in [0, 1]:
            vec = np.array([
                joint_probs[(0, m1)],
                joint_probs[(1, m1)]
            ])
            post_probs = Lambda_M_inv @ vec
            result += post_probs[target_state]
        return result
    # Step 4: Compute both conditional probabilities
    P_0_given_1 = compute_post_m1_state(P_m2_m1_given_1i, target_state=0)
    P_1_given_0 = compute_post_m1_state(P_m2_m1_given_0i, target_state=1)
    
    QND_g_test = 1 - P_1_given_0
    QND_e_test = 1 - P_0_given_1
    
    # Step 5: Compute QND-ness
    QND = 1 - 0.5 * (P_0_given_1 + P_1_given_0)
    print(f"QND-ness: {QND:.4f}")
    print(f"1 -P(|0>_o | |1>_i): {QND_g_test:.4f}")
    print(f"1- P(|1>_o | |0>_i): {QND_e_test:.4f}")
    
          
    # g_hist, g_bins, patches = ax[IQ].hist(g_project, bins=100, alpha=.4, color='b',orientation = orientation[IQ])
    # e_hist, e_bins, patches = ax[IQ].hist(e_project, bins=100, alpha=.4, color='r',orientation = orientation[IQ])
    g_bins = binsg
    e_bins = binse
    g_hist = ng
    e_hist = ne
    g_QND_bins = binsg_QND
    e_QND_bins = binse_QND
    g_QND_hist = ng_QND
    e_QND_hist = ne_QND

    lim = np.max([abs(g_bins),abs(e_bins)])
    xs = [g_bins[:-1], e_bins[:-1], g_QND_bins[:-1], e_QND_bins[:-1]]
    g_center = g_bins[np.argmax(g_hist)]
    e_center = e_bins[np.argmax(e_hist)]
    
    colors = ['b', 'r', 'y' , 'g']
    alpha = [1,1,0.3,0.3]
    means = []
    stds = []
    amps = []
    lines = []
    save_ge = []
    for i, ys in enumerate([g_hist, e_hist, g_QND_hist, e_QND_hist]):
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

        axs[2].plot(xs[i], -gaussian_sum(result.params, xs[i], 0), color=colors[i], linestyle='dashed',alpha=alpha[i])
            
        lines += [-gaussian_sum(result.params, xs[i], 0)]
        
    index_g = np.argmax(amps[0:2])
    # index_e = np.argmax(amps[2:]) + 2
    index_e = np.argmax(amps[4:6]) + 2

    
    # index_g = np.argmin(np.abs(means[0:2] - g_center))
    # index_e = np.argmin(np.abs(means[2:] - e_center)) + 2
    threshold = (means[index_g]+means[index_e])/2
    save_ge.append([means[index_g].value,stds[index_g].value,means[index_e].value,stds[index_e].value])
    # print(np.sum((ig_new < threshold_1) & (ig_QND_new < threshold_1)))
    # print(np.sum(ig_new < threshold_1))
    # print(threshold)
    QND_g = np.sum((ig_new < threshold_1) & (ig_QND_new < threshold_1))/np.sum(ig_new < threshold_1)
    QND_e = np.sum((ie_new > threshold_1) & (ie_QND_new > threshold_1))/np.sum(ie_new > threshold_1)
    print()
    print('Raw g readout QND fidelity:', QND_g)
    print('Raw e readout QND fidelity:', QND_e)
    print()
    
    # axs[2].text(0.98, 0.90, f'QND_g = {QND_g:.3f}', transform=axs[2].transAxes,
    #         fontsize=12, ha='right', color='green')

    # axs[2].text(0.98, 0.84, f'QND_e = {QND_e:.3f}', transform=axs[2].transAxes,
    #             fontsize=12, ha='right', color='orange')
    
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
    
    QND_g = (QND_g - (1 - P_ee))/(P_gg + P_ee - 1)
    QND_e = (QND_e - (1 - P_gg))/(P_ee + P_gg - 1)
    
    axs[2].text(0.98, 0.90, f'QND_g = {QND_g:.3f}', transform=axs[2].transAxes,
            fontsize=12, ha='right', color='green')

    axs[2].text(0.98, 0.84, f'QND_e = {QND_e:.3f}', transform=axs[2].transAxes,
                fontsize=12, ha='right', color='orange')

    print('g readout QND fidelity:', QND_g)
    print('e readout QND fidelity:', QND_e)
    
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
        return fidelity, threshold, theta, xg + 1j * yg, xe + 1j * ye, P_gg_1, P_ee_1, QND_g, QND_e
    else:
        return fid, threshold_1, theta, xg + 1j * yg, xe + 1j * ye, P_gg, P_ee, QND_g, QND_e

def hist_QND_given_confusion(data=None, plot=True, ran=1.0, title = None,set_thres = False, for_active_reset = False, threshold = False, proxy_cancel_phase = False, proxy_cancel_gain = False, P_gg = False, P_ee = False):
    
    ig_ini = data[0]
    qg_ini = data[1]
    # ig = data[2]
    # qg = data[3]
    ig_QND = data[2]
    qg_QND = data[3]
    ie_ini = data[4]
    qe_ini = data[5]
    # ie = data[8]
    # qe = data[9]
    ie_QND = data[6]
    qe_QND = data[7]

    numbins = 100
    
    index = (ig_ini < threshold)
    ig_QND = ig_QND[index]
    qg_QND = qg_QND[index]
    index = (ie_ini < threshold)
    ie_QND = ie_QND[index]
    qe_QND = qe_QND[index]
    
    xg_QND, yg_QND = np.median(ig_QND), np.median(qg_QND)
    xe_QND, ye_QND = np.median(ie_QND), np.median(qe_QND)


    if plot==True:
        fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(16, 5))
        fig.tight_layout()

        axs[0].scatter(ig_QND, qg_QND, label='g_QND', color='y', marker='*',alpha = 0.1)
        axs[0].scatter(ie_QND, qe_QND, label='e_QND', color='g', marker='*',alpha = 0.1)
        axs[0].scatter(xg_QND, yg_QND, color='k', marker='o')
        axs[0].scatter(xe_QND, ye_QND, color='k', marker='o')
        axs[0].set_xlabel('I (a.u.)')
        axs[0].set_ylabel('Q (a.u.)')
        axs[0].legend(loc='upper right')
        axs[0].set_title('Unrotated')
        axs[0].axis('equal')
    """Compute the rotation angle"""
    # theta = -np.arctan2((ye-yg),(xe-xg))
    """Rotate the IQ data"""
    ig_QND_new = ig_QND
    qg_QND_new = qg_QND

    ie_QND_new = ie_QND
    qe_QND_new = qe_QND
    
    
    """New means of each blob"""
    xg_QND, yg_QND = np.median(ig_QND_new), np.median(qg_QND_new)
    xe_QND, ye_QND = np.median(ie_QND_new), np.median(qe_QND_new)
    
    
    
    #print(xg, xe)
    
    xlims = [xg_QND-ran, xe_QND+ran]
    # ylims = [yg-ran, yg+ran]

    if plot==True:
        axs[1].scatter(ig_QND_new, qg_QND_new, label='g', color='y', marker='*')
        axs[1].scatter(ie_QND_new, qe_QND_new, label='e', color='g', marker='*')

        axs[0].scatter(xg_QND, yg_QND, color='white', marker='o')
        axs[0].scatter(xe_QND, ye_QND, color='white', marker='o')
        
        axs[1].set_xlabel('I (a.u.)')
        axs[1].legend(loc='lower right')
        axs[1].set_title('Rotated')
        axs[1].axis('equal')

        """X and Y ranges for histogram"""
        
        ng_QND, binsg_QND, pg_QND = axs[2].hist(ig_QND_new, bins=numbins, range = xlims, color='y', label='g_QND', alpha=0.5)
        ne_QND, binse_QND, pe_QND = axs[2].hist(ie_QND_new, bins=numbins, range = xlims, color='g', label='e_QND', alpha=0.5)
        
        axs[2].set_xlabel('I(a.u.)')       
        
    else:        
        ng_QND, binsg_QND = np.histogram(ig_QND_new, bins=numbins, range = xlims)
        ne_QND, binse_QND = np.histogram(ie_QND_new, bins=numbins, range = xlims)

    """Compute the fidelity using overlap of the histograms"""
    # threshold_1=binsg[tind]
    threshold_1=threshold
    axs[2].set_title(f"proxy_cancel_phase = {proxy_cancel_phase:.1f}, proxy_cancel_gain = {proxy_cancel_gain:.1f}")


    # g_project = ig_new
    # e_project = ie_new
    
      
    #P(g|g), P(e|e) calculation
    
    QND_g = (np.sum(ig_QND_new < threshold_1)/np.sum(ng_QND) - (1 - P_ee))/(P_gg + P_ee - 1)
    QND_e = (np.sum(ie_QND_new > threshold_1)/np.sum(ne_QND) - (1 - P_gg))/(P_gg + P_ee - 1)
    
    print('formula QND g', QND_g)
    print('formula QND e', QND_e)


    
    # # QNDness calculation using confusion matrix. Ref: pracrtical guide tutorial

    # Lambda_M = np.array([[P_gg,1-P_ee],[1-P_gg,P_ee]])
    # Lambda_M_inv = np.linalg.inv(Lambda_M)
    
    # fidelity_test = 1- 0.5*((1-P_gg)+(1-P_ee))
    # print("\n fidelity_test = ", fidelity_test)
    
    # P_m2_m1_given_0i = {(0,0):np.sum((ig_new < threshold_1) & (ig_QND_new < threshold_1))/len(ig),
    #                     (1,0):np.sum((ig_new < threshold_1) & (ig_QND_new > threshold_1))/len(ig),
    #                     (0,1):np.sum((ig_new > threshold_1) & (ig_QND_new < threshold_1))/len(ig),
    #                     (1,1):np.sum((ig_new > threshold_1) & (ig_QND_new > threshold_1))/len(ig) }
    
    # P_m2_m1_given_1i = {(0,0):np.sum((ie_new < threshold_1) & (ie_QND_new < threshold_1))/len(ie),
    #                     (1,0):np.sum((ie_new < threshold_1) & (ie_QND_new > threshold_1))/len(ie),
    #                     (0,1):np.sum((ie_new > threshold_1) & (ie_QND_new < threshold_1))/len(ie),
    #                     (1,1):np.sum((ie_new > threshold_1) & (ie_QND_new > threshold_1))/len(ie) }
    
    # print("Lambda_M =\n", Lambda_M)
    # print("\nLambda_M_inv =\n", Lambda_M_inv)
    
    # print("\nP_m2_m1_given_0i =")
    # for key, value in P_m2_m1_given_0i.items():
    #     print(f"  {key}: {value:.6f}")
    
    # print("\nP_m2_m1_given_1i =")
    # for key, value in P_m2_m1_given_1i.items():
    #     print(f"  {key}: {value:.6f}")

    
    #     # Step 3: Function to compute marginalized probability over post-M1 state
    # def compute_post_m1_state(joint_probs, target_state):
    #     result = 0.0
    #     for m1 in [0, 1]:
    #         vec = np.array([
    #             joint_probs[(0, m1)],
    #             joint_probs[(1, m1)]
    #         ])
    #         post_probs = Lambda_M_inv @ vec
    #         result += post_probs[target_state]
    #     return result
    # # Step 4: Compute both conditional probabilities
    # P_0_given_1 = compute_post_m1_state(P_m2_m1_given_1i, target_state=0)
    # P_1_given_0 = compute_post_m1_state(P_m2_m1_given_0i, target_state=1)
    
    # QND_g_test = 1 - P_1_given_0
    # QND_e_test = 1 - P_0_given_1
    
    # # Step 5: Compute QND-ness
    # QND = 1 - 0.5 * (P_0_given_1 + P_1_given_0)
    # print(f"QND-ness: {QND:.4f}")
    # print(f"1 -P(|0>_o | |1>_i): {QND_g_test:.4f}")
    # print(f"1- P(|1>_o | |0>_i): {QND_e_test:.4f}")
    
          
    # g_hist, g_bins, patches = ax[IQ].hist(g_project, bins=100, alpha=.4, color='b',orientation = orientation[IQ])
    # e_hist, e_bins, patches = ax[IQ].hist(e_project, bins=100, alpha=.4, color='r',orientation = orientation[IQ])

    g_QND_bins = binsg_QND
    e_QND_bins = binse_QND
    g_QND_hist = ng_QND
    e_QND_hist = ne_QND

    lim = np.max([abs(g_QND_bins),abs(e_QND_bins)])
    xs = [g_QND_bins[:-1], e_QND_bins[:-1]]
    g_center = g_QND_bins[np.argmax(g_QND_hist)]
    e_center = e_QND_bins[np.argmax(e_QND_hist)]
    
    colors = ['y' , 'g']
    alpha = [1,1]
    means = []
    stds = []
    amps = []
    lines = []
    # save_ge = []
    for i, ys in enumerate([g_QND_hist, e_QND_hist]):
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

        axs[2].plot(xs[i], -gaussian_sum(result.params, xs[i], 0), color=colors[i], linestyle='dashed',alpha=alpha[i])
            
        lines += [-gaussian_sum(result.params, xs[i], 0)]
        
    index_g = np.argmax(amps[0:2])
    # index_e = np.argmax(amps[2:]) + 2
    index_e = np.argmax(amps[2:4]) + 2

    
    # index_g = np.argmin(np.abs(means[0:2] - g_center))
    # index_e = np.argmin(np.abs(means[2:] - e_center)) + 2
    # threshold = (means[index_g]+means[index_e])/2
    # save_ge.append([means[index_g].value,stds[index_g].value,means[index_e].value,stds[index_e].value])
    # print(np.sum((ig_new < threshold_1) & (ig_QND_new < threshold_1)))
    # print(np.sum(ig_new < threshold_1))
    # print(threshold)
    
    # QND_g = np.sum((ig_new < threshold_1) & (ig_QND_new < threshold_1))/np.sum(ig_new < threshold_1)
    # QND_e = np.sum((ie_new > threshold_1) & (ie_QND_new > threshold_1))/np.sum(ie_new > threshold_1)
    # print()
    # print('Raw g readout QND fidelity:', QND_g)
    # print('Raw e readout QND fidelity:', QND_e)
    # print()
    
    # axs[2].text(0.98, 0.90, f'QND_g = {QND_g:.3f}', transform=axs[2].transAxes,
    #         fontsize=12, ha='right', color='green')

    # axs[2].text(0.98, 0.84, f'QND_e = {QND_e:.3f}', transform=axs[2].transAxes,
    #             fontsize=12, ha='right', color='orange')
    
    # print(threshold)
    if for_active_reset:
        plt.axvline(threshold)
    else:
        plt.axvline(threshold_1)
    # threshold_indices = [np.where(g_bins == g_bins[np.abs(g_bins-threshold).argmin()])[0][0], np.where(e_bins == e_bins[np.abs(e_bins-threshold).argmin()])[0][0]]
    # threshold_indices = [np.abs(g_QND_bins-threshold).argmin(), np.abs(e_QND_bins-threshold).argmin()]

    
    
    # if means[index_g] < means[index_e]:
    #     ge_error_prob = np.sum(g_QND_hist[threshold_indices[0]:])/np.sum(g_QND_hist)
    # #    ge_errors += [ge_error_prob]
    #     eg_error_prob = np.sum(e_QND_hist[:threshold_indices[1]])/np.sum(e_QND_hist)
        
    # else:
    #     ge_error_prob = np.sum(g_QND_hist[:threshold_indices[0]])/np.sum(g_QND_hist)
    # #    ge_errors += [ge_error_prob]
    #     eg_error_prob = np.sum(e_QND_hist[threshold_indices[1]:])/np.sum(e_QND_hist)        
    # #    eg_errors += [eg_error_prob]
    
    # fidelity = 1 - (ge_error_prob + eg_error_prob)/2
    # # F_list.append(fidelity)
    # if fidelity < 0.5:
    #     fidelity = 1 - fidelity
    # #    fidelities += [fidelity]
    # # print('Fidelity = ', fidelity)
    # # print('|g>-|e> error = ', ge_error_prob)
    # # print('|e>-|g> error = ', eg_error_prob)
    # P_gg_1 = 1 - ge_error_prob
    # P_ee_1 = 1 - eg_error_prob
    
    # QND_g = (QND_g - (1 - P_ee))/(P_gg + P_ee - 1)
    # QND_e = (QND_e - (1 - P_gg))/(P_ee + P_gg - 1)
    
    axs[2].text(0.98, 0.90, f'QND_g = {QND_g:.3f}', transform=axs[2].transAxes,
            fontsize=12, ha='right', color='green')

    axs[2].text(0.98, 0.84, f'QND_e = {QND_e:.3f}', transform=axs[2].transAxes,
                fontsize=12, ha='right', color='orange')

    # print('g readout QND fidelity:', QND_g)
    # print('e readout QND fidelity:', QND_e)
    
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
    
    QA = np.concatenate([xs,np.array([g_QND_hist, e_QND_hist])])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_hist.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    
    return QND_g, QND_e

def hist_QND_given_confusion_contrast_readout(data=None, plot=True, ran=1.0, title = None,set_thres = False, for_active_reset = False, threshold = False, proxy_cancel_phase = False, proxy_cancel_gain = False, P_gg = False, P_ee = False, MIST = False):
    # zzt note: MIST need to be only at g or e side, cannot be at both
    
    ig_ini = data[0]
    qg_ini = data[1]
    ig_QND = data[2]
    qg_QND = data[3]
    
    ig_ini_contrast = data[4]
    qg_ini_contrast = data[5]
    ig_QND_contrast = data[6]
    qg_QND_contrast = data[7]
    
    ie_ini = data[8]
    qe_ini = data[9]
    ie_QND = data[10]
    qe_QND = data[11]
    
    ie_ini_contrast = data[12]
    qe_ini_contrast = data[13]
    ie_QND_contrast = data[14]
    qe_QND_contrast = data[15]

    numbins = 100
    
    index = (ig_ini < threshold)
    ig_QND = ig_QND[index]
    qg_QND = qg_QND[index]
    index = (ie_ini < threshold)
    ie_QND = ie_QND[index]
    qe_QND = qe_QND[index]
    index = (ig_ini_contrast < threshold)
    ig_QND_contrast = ig_QND_contrast[index]
    qg_QND_contrast = qg_QND_contrast[index]
    index = (ie_ini < threshold)
    ie_QND_contrast = ie_QND_contrast[index]
    qe_QND_contrast = qe_QND_contrast[index]
    
    
    xg_QND, yg_QND = np.median(ig_QND), np.median(qg_QND)
    xe_QND, ye_QND = np.median(ie_QND), np.median(qe_QND)
    xg_QND_contrast, yg_QND_contrast = np.median(ig_QND_contrast), np.median(qg_QND_contrast)
    xe_QND_contrast, ye_QND_contrast = np.median(ie_QND_contrast), np.median(qe_QND_contrast)


    if plot==True:
        fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(16, 5))
        fig.tight_layout()

        axs[0].scatter(ig_QND, qg_QND, label='g_QND', color='r', marker='*',alpha = 0.1)
        axs[0].scatter(ie_QND, qe_QND, label='e_QND', color='b', marker='*',alpha = 0.1)
        axs[0].scatter(ig_QND_contrast, qg_QND_contrast, label='g_QND_contrast', color='y', marker='*',alpha = 0.1)
        axs[0].scatter(ie_QND_contrast, qe_QND_contrast, label='e_QND_contrast', color='g', marker='*',alpha = 0.1)
        axs[0].scatter(xg_QND, yg_QND, color='k', marker='o')
        axs[0].scatter(xe_QND, ye_QND, color='k', marker='o')
        axs[0].scatter(xg_QND_contrast, yg_QND_contrast, color='k', marker='o')
        axs[0].scatter(xe_QND_contrast, ye_QND_contrast, color='k', marker='o')
        axs[0].set_xlabel('I (a.u.)')
        axs[0].set_ylabel('Q (a.u.)')
        axs[0].legend(loc='upper right')
        axs[0].set_title('Unrotated')
        axs[0].axis('equal')
    """Compute the rotation angle"""
    # theta = -np.arctan2((ye-yg),(xe-xg))
    """Rotate the IQ data"""
    ig_QND_new = ig_QND
    qg_QND_new = qg_QND

    ie_QND_new = ie_QND
    qe_QND_new = qe_QND
    
    
    """New means of each blob"""
    xg_QND, yg_QND = np.median(ig_QND_new), np.median(qg_QND_new)
    xe_QND, ye_QND = np.median(ie_QND_new), np.median(qe_QND_new)
    
    
    
    #print(xg, xe)
    
    xlims = [xg_QND-ran, xe_QND+ran]
    # ylims = [yg-ran, yg+ran]

    if plot==True:
        # axs[1].scatter(ig_QND_new, qg_QND_new, label='g', color='y', marker='*')
        # axs[1].scatter(ie_QND_new, qe_QND_new, label='e', color='g', marker='*')

        # axs[0].scatter(xg_QND, yg_QND, color='white', marker='o')
        # axs[0].scatter(xe_QND, ye_QND, color='white', marker='o')
        
        # axs[1].set_xlabel('I (a.u.)')
        # axs[1].legend(loc='lower right')
        # axs[1].set_title('Rotated')
        # axs[1].axis('equal')

        """X and Y ranges for histogram"""
        
        ng_QND, binsg_QND, pg_QND = axs[1].hist(ig_QND_new, bins=numbins, range = xlims, color='r', label='g_QND', alpha=0.5)
        ne_QND, binse_QND, pe_QND = axs[2].hist(ie_QND_new, bins=numbins, range = xlims, color='b', label='e_QND', alpha=0.5)
        ng_QND_contrast, binsg_QND_contrast, pg_QND_contrast = axs[1].hist(ig_QND_contrast, bins=numbins, range = xlims, color='y', label='g_QND_contrast', alpha=0.5)
        ne_QND_contrast, binse_QND_contrast, pe_QND_contrast = axs[2].hist(ie_QND_contrast, bins=numbins, range = xlims, color='g', label='e_QND_contrast', alpha=0.5)
        
        axs[2].set_xlabel('I(a.u.)')       
        
    else:        
        ng_QND, binsg_QND = np.histogram(ig_QND_new, bins=numbins, range = xlims)
        ne_QND, binse_QND = np.histogram(ie_QND_new, bins=numbins, range = xlims)

    """Compute the fidelity using overlap of the histograms"""
    # threshold_1=binsg[tind]
    threshold_1=threshold
    proxy_cancel_I = proxy_cancel_gain*np.cos(proxy_cancel_phase/180*np.pi)
    proxy_cancel_Q = proxy_cancel_gain*np.sin(proxy_cancel_phase/180*np.pi)
    axs[1].set_title(f"proxy_cancel_I = {proxy_cancel_I:.1f}, proxy_cancel_Q = {proxy_cancel_Q:.1f}")
    axs[2].set_title(f"proxy_cancel_phase = {proxy_cancel_phase:.1f}, proxy_cancel_gain = {proxy_cancel_gain:.1f}")


    # g_project = ig_new
    # e_project = ie_new
    
      
    #P(g|g), P(e|e) calculation
    if MIST == 'e':
        QND_g = (np.sum(ig_QND_new < threshold_1)/np.sum(ng_QND) - (1 - P_ee))/(P_gg + P_ee - 1)
        QND_e = (np.sum(ie_QND_contrast < threshold_1)/np.sum(ne_QND_contrast) - (1 - P_ee))/(P_gg + P_ee - 1)
    if MIST == 'g':
        QND_e = (np.sum(ie_QND_new > threshold_1)/np.sum(ne_QND) - (1 - P_gg))/(P_gg + P_ee - 1)
        QND_g = (np.sum(ig_QND_contrast > threshold_1)/np.sum(ng_QND_contrast) - (1 - P_gg))/(P_gg + P_ee - 1)

    print('formula QND g', QND_g)
    print('formula QND e', QND_e)


    
    # # QNDness calculation using confusion matrix. Ref: pracrtical guide tutorial

    # Lambda_M = np.array([[P_gg,1-P_ee],[1-P_gg,P_ee]])
    # Lambda_M_inv = np.linalg.inv(Lambda_M)
    
    # fidelity_test = 1- 0.5*((1-P_gg)+(1-P_ee))
    # print("\n fidelity_test = ", fidelity_test)
    
    # P_m2_m1_given_0i = {(0,0):np.sum((ig_new < threshold_1) & (ig_QND_new < threshold_1))/len(ig),
    #                     (1,0):np.sum((ig_new < threshold_1) & (ig_QND_new > threshold_1))/len(ig),
    #                     (0,1):np.sum((ig_new > threshold_1) & (ig_QND_new < threshold_1))/len(ig),
    #                     (1,1):np.sum((ig_new > threshold_1) & (ig_QND_new > threshold_1))/len(ig) }
    
    # P_m2_m1_given_1i = {(0,0):np.sum((ie_new < threshold_1) & (ie_QND_new < threshold_1))/len(ie),
    #                     (1,0):np.sum((ie_new < threshold_1) & (ie_QND_new > threshold_1))/len(ie),
    #                     (0,1):np.sum((ie_new > threshold_1) & (ie_QND_new < threshold_1))/len(ie),
    #                     (1,1):np.sum((ie_new > threshold_1) & (ie_QND_new > threshold_1))/len(ie) }
    
    # print("Lambda_M =\n", Lambda_M)
    # print("\nLambda_M_inv =\n", Lambda_M_inv)
    
    # print("\nP_m2_m1_given_0i =")
    # for key, value in P_m2_m1_given_0i.items():
    #     print(f"  {key}: {value:.6f}")
    
    # print("\nP_m2_m1_given_1i =")
    # for key, value in P_m2_m1_given_1i.items():
    #     print(f"  {key}: {value:.6f}")

    
    #     # Step 3: Function to compute marginalized probability over post-M1 state
    # def compute_post_m1_state(joint_probs, target_state):
    #     result = 0.0
    #     for m1 in [0, 1]:
    #         vec = np.array([
    #             joint_probs[(0, m1)],
    #             joint_probs[(1, m1)]
    #         ])
    #         post_probs = Lambda_M_inv @ vec
    #         result += post_probs[target_state]
    #     return result
    # # Step 4: Compute both conditional probabilities
    # P_0_given_1 = compute_post_m1_state(P_m2_m1_given_1i, target_state=0)
    # P_1_given_0 = compute_post_m1_state(P_m2_m1_given_0i, target_state=1)
    
    # QND_g_test = 1 - P_1_given_0
    # QND_e_test = 1 - P_0_given_1
    
    # # Step 5: Compute QND-ness
    # QND = 1 - 0.5 * (P_0_given_1 + P_1_given_0)
    # print(f"QND-ness: {QND:.4f}")
    # print(f"1 -P(|0>_o | |1>_i): {QND_g_test:.4f}")
    # print(f"1- P(|1>_o | |0>_i): {QND_e_test:.4f}")
    
          
    # g_hist, g_bins, patches = ax[IQ].hist(g_project, bins=100, alpha=.4, color='b',orientation = orientation[IQ])
    # e_hist, e_bins, patches = ax[IQ].hist(e_project, bins=100, alpha=.4, color='r',orientation = orientation[IQ])

    g_QND_bins = binsg_QND
    e_QND_bins = binse_QND
    g_QND_hist = ng_QND
    e_QND_hist = ne_QND
    g_QND_contrast_bins = binsg_QND_contrast
    e_QND_contrast_bins = binse_QND_contrast
    g_QND_contrast_hist = ng_QND_contrast
    e_QND_contrast_hist = ne_QND_contrast

    lim = np.max([abs(g_QND_bins),abs(e_QND_bins)])
    xs = [g_QND_bins[:-1], e_QND_bins[:-1], g_QND_contrast_bins[:-1], e_QND_contrast_bins[:-1]]
    g_center = g_QND_bins[np.argmax(g_QND_hist)]
    e_center = e_QND_bins[np.argmax(e_QND_hist)]
    
    if for_active_reset:
        axs[1].axvline(threshold)
        axs[2].axvline(threshold)

    else:
        axs[1].axvline(threshold_1)
        axs[2].axvline(threshold_1)


    
    axs[1].text(0.98, 0.84, f'QND_g = {QND_g:.3f}', transform=axs[1].transAxes,
            fontsize=12, ha='right', color='green')

    axs[2].text(0.98, 0.84, f'QND_e = {QND_e:.3f}', transform=axs[2].transAxes,
                fontsize=12, ha='right', color='orange')
    
    axs[1].legend()
    axs[2].legend()
    
    
    if title is not None:
        plt.suptitle(title)
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_hist.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,np.array([g_QND_hist, e_QND_hist, g_QND_contrast_hist, e_QND_contrast_hist])])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_hist.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    
    return QND_g, QND_e

def hist_QND_given_confusion_no_state_preparation(data=None, plot=True, ran=1.0, title = None,set_thres = False, for_active_reset = False, threshold = False, proxy_cancel_phase = False, proxy_cancel_gain = False, P_gg = False, P_ee = False):
    

    ig_QND = data[0]
    qg_QND = data[1]
    ie_QND = data[2]
    qe_QND = data[3]

    numbins = 100

    
    xg_QND, yg_QND = np.median(ig_QND), np.median(qg_QND)
    xe_QND, ye_QND = np.median(ie_QND), np.median(qe_QND)


    if plot==True:
        fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(16, 5))
        fig.tight_layout()

        axs[0].scatter(ig_QND, qg_QND, label='g_QND', color='y', marker='*',alpha = 0.1)
        axs[0].scatter(ie_QND, qe_QND, label='e_QND', color='g', marker='*',alpha = 0.1)
        axs[0].scatter(xg_QND, yg_QND, color='k', marker='o')
        axs[0].scatter(xe_QND, ye_QND, color='k', marker='o')
        axs[0].set_xlabel('I (a.u.)')
        axs[0].set_ylabel('Q (a.u.)')
        axs[0].legend(loc='upper right')
        axs[0].set_title('Unrotated')
        axs[0].axis('equal')
    """Compute the rotation angle"""
    # theta = -np.arctan2((ye-yg),(xe-xg))
    """Rotate the IQ data"""
    ig_QND_new = ig_QND
    qg_QND_new = qg_QND

    ie_QND_new = ie_QND
    qe_QND_new = qe_QND
    
    
    """New means of each blob"""
    xg_QND, yg_QND = np.median(ig_QND_new), np.median(qg_QND_new)
    xe_QND, ye_QND = np.median(ie_QND_new), np.median(qe_QND_new)
    
    
    
    #print(xg, xe)
    
    xlims = [xg_QND-ran, xe_QND+ran]
    # ylims = [yg-ran, yg+ran]

    if plot==True:
        axs[1].scatter(ig_QND_new, qg_QND_new, label='g', color='y', marker='*')
        axs[1].scatter(ie_QND_new, qe_QND_new, label='e', color='g', marker='*')

        axs[0].scatter(xg_QND, yg_QND, color='white', marker='o')
        axs[0].scatter(xe_QND, ye_QND, color='white', marker='o')
        
        axs[1].set_xlabel('I (a.u.)')
        axs[1].legend(loc='lower right')
        axs[1].set_title('Rotated')
        axs[1].axis('equal')

        """X and Y ranges for histogram"""
        
        ng_QND, binsg_QND, pg_QND = axs[2].hist(ig_QND_new, bins=numbins, range = xlims, color='y', label='g_QND', alpha=0.5)
        ne_QND, binse_QND, pe_QND = axs[2].hist(ie_QND_new, bins=numbins, range = xlims, color='g', label='e_QND', alpha=0.5)
        
        axs[2].set_xlabel('I(a.u.)')       
        
    else:        
        ng_QND, binsg_QND = np.histogram(ig_QND_new, bins=numbins, range = xlims)
        ne_QND, binse_QND = np.histogram(ie_QND_new, bins=numbins, range = xlims)

    """Compute the fidelity using overlap of the histograms"""
    # threshold_1=binsg[tind]
    threshold_1=threshold
    axs[2].set_title(f"proxy_cancel_phase = {proxy_cancel_phase:.1f}, proxy_cancel_gain = {proxy_cancel_gain:.1f}")


    # g_project = ig_new
    # e_project = ie_new
    
      
    #P(g|g), P(e|e) calculation
    
    QND_g = (np.sum(ig_QND_new < threshold_1)/np.sum(ng_QND) - (1 - P_ee))/(P_gg + P_ee - 1)
    QND_e = (np.sum(ie_QND_new > threshold_1)/np.sum(ne_QND) - (1 - P_gg))/(P_gg + P_ee - 1)
    
    print('formula QND g', QND_g)
    print('formula QND e', QND_e)


    
    # # QNDness calculation using confusion matrix. Ref: pracrtical guide tutorial

    # Lambda_M = np.array([[P_gg,1-P_ee],[1-P_gg,P_ee]])
    # Lambda_M_inv = np.linalg.inv(Lambda_M)
    
    # fidelity_test = 1- 0.5*((1-P_gg)+(1-P_ee))
    # print("\n fidelity_test = ", fidelity_test)
    
    # P_m2_m1_given_0i = {(0,0):np.sum((ig_new < threshold_1) & (ig_QND_new < threshold_1))/len(ig),
    #                     (1,0):np.sum((ig_new < threshold_1) & (ig_QND_new > threshold_1))/len(ig),
    #                     (0,1):np.sum((ig_new > threshold_1) & (ig_QND_new < threshold_1))/len(ig),
    #                     (1,1):np.sum((ig_new > threshold_1) & (ig_QND_new > threshold_1))/len(ig) }
    
    # P_m2_m1_given_1i = {(0,0):np.sum((ie_new < threshold_1) & (ie_QND_new < threshold_1))/len(ie),
    #                     (1,0):np.sum((ie_new < threshold_1) & (ie_QND_new > threshold_1))/len(ie),
    #                     (0,1):np.sum((ie_new > threshold_1) & (ie_QND_new < threshold_1))/len(ie),
    #                     (1,1):np.sum((ie_new > threshold_1) & (ie_QND_new > threshold_1))/len(ie) }
    
    # print("Lambda_M =\n", Lambda_M)
    # print("\nLambda_M_inv =\n", Lambda_M_inv)
    
    # print("\nP_m2_m1_given_0i =")
    # for key, value in P_m2_m1_given_0i.items():
    #     print(f"  {key}: {value:.6f}")
    
    # print("\nP_m2_m1_given_1i =")
    # for key, value in P_m2_m1_given_1i.items():
    #     print(f"  {key}: {value:.6f}")

    
    #     # Step 3: Function to compute marginalized probability over post-M1 state
    # def compute_post_m1_state(joint_probs, target_state):
    #     result = 0.0
    #     for m1 in [0, 1]:
    #         vec = np.array([
    #             joint_probs[(0, m1)],
    #             joint_probs[(1, m1)]
    #         ])
    #         post_probs = Lambda_M_inv @ vec
    #         result += post_probs[target_state]
    #     return result
    # # Step 4: Compute both conditional probabilities
    # P_0_given_1 = compute_post_m1_state(P_m2_m1_given_1i, target_state=0)
    # P_1_given_0 = compute_post_m1_state(P_m2_m1_given_0i, target_state=1)
    
    # QND_g_test = 1 - P_1_given_0
    # QND_e_test = 1 - P_0_given_1
    
    # # Step 5: Compute QND-ness
    # QND = 1 - 0.5 * (P_0_given_1 + P_1_given_0)
    # print(f"QND-ness: {QND:.4f}")
    # print(f"1 -P(|0>_o | |1>_i): {QND_g_test:.4f}")
    # print(f"1- P(|1>_o | |0>_i): {QND_e_test:.4f}")
    
          
    # g_hist, g_bins, patches = ax[IQ].hist(g_project, bins=100, alpha=.4, color='b',orientation = orientation[IQ])
    # e_hist, e_bins, patches = ax[IQ].hist(e_project, bins=100, alpha=.4, color='r',orientation = orientation[IQ])

    g_QND_bins = binsg_QND
    e_QND_bins = binse_QND
    g_QND_hist = ng_QND
    e_QND_hist = ne_QND

    lim = np.max([abs(g_QND_bins),abs(e_QND_bins)])
    xs = [g_QND_bins[:-1], e_QND_bins[:-1]]
    g_center = g_QND_bins[np.argmax(g_QND_hist)]
    e_center = e_QND_bins[np.argmax(e_QND_hist)]
    
    colors = ['y' , 'g']
    alpha = [1,1]
    means = []
    stds = []
    amps = []
    lines = []
    # save_ge = []
    for i, ys in enumerate([g_QND_hist, e_QND_hist]):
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

        axs[2].plot(xs[i], -gaussian_sum(result.params, xs[i], 0), color=colors[i], linestyle='dashed',alpha=alpha[i])
            
        lines += [-gaussian_sum(result.params, xs[i], 0)]
        
    index_g = np.argmax(amps[0:2])
    # index_e = np.argmax(amps[2:]) + 2
    index_e = np.argmax(amps[2:4]) + 2

    
    # index_g = np.argmin(np.abs(means[0:2] - g_center))
    # index_e = np.argmin(np.abs(means[2:] - e_center)) + 2
    # threshold = (means[index_g]+means[index_e])/2
    # save_ge.append([means[index_g].value,stds[index_g].value,means[index_e].value,stds[index_e].value])
    # print(np.sum((ig_new < threshold_1) & (ig_QND_new < threshold_1)))
    # print(np.sum(ig_new < threshold_1))
    # print(threshold)
    
    # QND_g = np.sum((ig_new < threshold_1) & (ig_QND_new < threshold_1))/np.sum(ig_new < threshold_1)
    # QND_e = np.sum((ie_new > threshold_1) & (ie_QND_new > threshold_1))/np.sum(ie_new > threshold_1)
    # print()
    # print('Raw g readout QND fidelity:', QND_g)
    # print('Raw e readout QND fidelity:', QND_e)
    # print()
    
    # axs[2].text(0.98, 0.90, f'QND_g = {QND_g:.3f}', transform=axs[2].transAxes,
    #         fontsize=12, ha='right', color='green')

    # axs[2].text(0.98, 0.84, f'QND_e = {QND_e:.3f}', transform=axs[2].transAxes,
    #             fontsize=12, ha='right', color='orange')
    
    # print(threshold)
    if for_active_reset:
        plt.axvline(threshold)
    else:
        plt.axvline(threshold_1)
    # threshold_indices = [np.where(g_bins == g_bins[np.abs(g_bins-threshold).argmin()])[0][0], np.where(e_bins == e_bins[np.abs(e_bins-threshold).argmin()])[0][0]]
    # threshold_indices = [np.abs(g_QND_bins-threshold).argmin(), np.abs(e_QND_bins-threshold).argmin()]

    
    
    # if means[index_g] < means[index_e]:
    #     ge_error_prob = np.sum(g_QND_hist[threshold_indices[0]:])/np.sum(g_QND_hist)
    # #    ge_errors += [ge_error_prob]
    #     eg_error_prob = np.sum(e_QND_hist[:threshold_indices[1]])/np.sum(e_QND_hist)
        
    # else:
    #     ge_error_prob = np.sum(g_QND_hist[:threshold_indices[0]])/np.sum(g_QND_hist)
    # #    ge_errors += [ge_error_prob]
    #     eg_error_prob = np.sum(e_QND_hist[threshold_indices[1]:])/np.sum(e_QND_hist)        
    # #    eg_errors += [eg_error_prob]
    
    # fidelity = 1 - (ge_error_prob + eg_error_prob)/2
    # # F_list.append(fidelity)
    # if fidelity < 0.5:
    #     fidelity = 1 - fidelity
    # #    fidelities += [fidelity]
    # # print('Fidelity = ', fidelity)
    # # print('|g>-|e> error = ', ge_error_prob)
    # # print('|e>-|g> error = ', eg_error_prob)
    # P_gg_1 = 1 - ge_error_prob
    # P_ee_1 = 1 - eg_error_prob
    
    # QND_g = (QND_g - (1 - P_ee))/(P_gg + P_ee - 1)
    # QND_e = (QND_e - (1 - P_gg))/(P_ee + P_gg - 1)
    
    axs[2].text(0.98, 0.90, f'QND_g = {QND_g:.3f}', transform=axs[2].transAxes,
            fontsize=12, ha='right', color='green')

    axs[2].text(0.98, 0.84, f'QND_e = {QND_e:.3f}', transform=axs[2].transAxes,
                fontsize=12, ha='right', color='orange')

    # print('g readout QND fidelity:', QND_g)
    # print('e readout QND fidelity:', QND_e)
    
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
    
    QA = np.concatenate([xs,np.array([g_QND_hist, e_QND_hist])])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_hist.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    
    return QND_g, QND_e


def hist_QND_given_confusion_contrast_readout_no_state_preparation(data=None, plot=True, ran=1.0, title = None,set_thres = False, for_active_reset = False, threshold = False, proxy_cancel_phase = False, proxy_cancel_gain = False, P_gg = False, P_ee = False, MIST = False):
    # zzt note: MIST need to be only at g or e side, cannot be at both
    
    # ig_ini = data[0]
    # qg_ini = data[1]
    ig_QND = data[0]
    qg_QND = data[1]
    
    # ig_ini_contrast = data[4]
    # qg_ini_contrast = data[5]
    ig_QND_contrast = data[2]
    qg_QND_contrast = data[3]
    
    # ie_ini = data[8]
    # qe_ini = data[9]
    ie_QND = data[4]
    qe_QND = data[5]
    
    # ie_ini_contrast = data[12]
    # qe_ini_contrast = data[13]
    ie_QND_contrast = data[6]
    qe_QND_contrast = data[7]

    numbins = 100
    
    # index = (ig_ini < threshold)
    # ig_QND = ig_QND[index]
    # qg_QND = qg_QND[index]
    # index = (ie_ini < threshold)
    # ie_QND = ie_QND[index]
    # qe_QND = qe_QND[index]
    # index = (ig_ini_contrast < threshold)
    # ig_QND_contrast = ig_QND_contrast[index]
    # qg_QND_contrast = qg_QND_contrast[index]
    # index = (ie_ini < threshold)
    # ie_QND_contrast = ie_QND_contrast[index]
    # qe_QND_contrast = qe_QND_contrast[index]
    
    
    xg_QND, yg_QND = np.median(ig_QND), np.median(qg_QND)
    xe_QND, ye_QND = np.median(ie_QND), np.median(qe_QND)
    xg_QND_contrast, yg_QND_contrast = np.median(ig_QND_contrast), np.median(qg_QND_contrast)
    xe_QND_contrast, ye_QND_contrast = np.median(ie_QND_contrast), np.median(qe_QND_contrast)


    if plot==True:
        fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(16, 5))
        fig.tight_layout()

        axs[0].scatter(ig_QND, qg_QND, label='g_QND', color='r', marker='*',alpha = 0.1)
        axs[0].scatter(ie_QND, qe_QND, label='e_QND', color='b', marker='*',alpha = 0.1)
        axs[0].scatter(ig_QND_contrast, qg_QND_contrast, label='g_QND_contrast', color='y', marker='*',alpha = 0.1)
        axs[0].scatter(ie_QND_contrast, qe_QND_contrast, label='e_QND_contrast', color='g', marker='*',alpha = 0.1)
        axs[0].scatter(xg_QND, yg_QND, color='k', marker='o')
        axs[0].scatter(xe_QND, ye_QND, color='k', marker='o')
        axs[0].scatter(xg_QND_contrast, yg_QND_contrast, color='k', marker='o')
        axs[0].scatter(xe_QND_contrast, ye_QND_contrast, color='k', marker='o')
        axs[0].set_xlabel('I (a.u.)')
        axs[0].set_ylabel('Q (a.u.)')
        axs[0].legend(loc='upper right')
        axs[0].set_title('Unrotated')
        axs[0].axis('equal')
    """Compute the rotation angle"""
    # theta = -np.arctan2((ye-yg),(xe-xg))
    """Rotate the IQ data"""
    ig_QND_new = ig_QND
    qg_QND_new = qg_QND

    ie_QND_new = ie_QND
    qe_QND_new = qe_QND
    
    
    """New means of each blob"""
    xg_QND, yg_QND = np.median(ig_QND_new), np.median(qg_QND_new)
    xe_QND, ye_QND = np.median(ie_QND_new), np.median(qe_QND_new)
    
    
    
    #print(xg, xe)
    
    xlims = [xg_QND-ran, xe_QND+ran]
    # ylims = [yg-ran, yg+ran]

    if plot==True:
        # axs[1].scatter(ig_QND_new, qg_QND_new, label='g', color='y', marker='*')
        # axs[1].scatter(ie_QND_new, qe_QND_new, label='e', color='g', marker='*')

        # axs[0].scatter(xg_QND, yg_QND, color='white', marker='o')
        # axs[0].scatter(xe_QND, ye_QND, color='white', marker='o')
        
        # axs[1].set_xlabel('I (a.u.)')
        # axs[1].legend(loc='lower right')
        # axs[1].set_title('Rotated')
        # axs[1].axis('equal')

        """X and Y ranges for histogram"""
        
        ng_QND, binsg_QND, pg_QND = axs[1].hist(ig_QND_new, bins=numbins, range = xlims, color='r', label='g_QND', alpha=0.5)
        ne_QND, binse_QND, pe_QND = axs[2].hist(ie_QND_new, bins=numbins, range = xlims, color='b', label='e_QND', alpha=0.5)
        ng_QND_contrast, binsg_QND_contrast, pg_QND_contrast = axs[1].hist(ig_QND_contrast, bins=numbins, range = xlims, color='y', label='g_QND_contrast', alpha=0.5)
        ne_QND_contrast, binse_QND_contrast, pe_QND_contrast = axs[2].hist(ie_QND_contrast, bins=numbins, range = xlims, color='g', label='e_QND_contrast', alpha=0.5)
        
        axs[2].set_xlabel('I(a.u.)')       
        
    else:        
        ng_QND, binsg_QND = np.histogram(ig_QND_new, bins=numbins, range = xlims)
        ne_QND, binse_QND = np.histogram(ie_QND_new, bins=numbins, range = xlims)

    """Compute the fidelity using overlap of the histograms"""
    # threshold_1=binsg[tind]
    threshold_1=threshold
    proxy_cancel_I = proxy_cancel_gain*np.cos(proxy_cancel_phase/180*np.pi)
    proxy_cancel_Q = proxy_cancel_gain*np.sin(proxy_cancel_phase/180*np.pi)
    axs[1].set_title(f"proxy_cancel_I = {proxy_cancel_I:.1f}, proxy_cancel_Q = {proxy_cancel_Q:.1f}")
    axs[2].set_title(f"proxy_cancel_phase = {proxy_cancel_phase:.1f}, proxy_cancel_gain = {proxy_cancel_gain:.1f}")


    # g_project = ig_new
    # e_project = ie_new
    
      
    #P(g|g), P(e|e) calculation
    if MIST == 'e':
        QND_g = (np.sum(ig_QND_new < threshold_1)/np.sum(ng_QND) - (1 - P_ee))/(P_gg + P_ee - 1)
        QND_e = (np.sum(ie_QND_contrast < threshold_1)/np.sum(ne_QND_contrast) - (1 - P_ee))/(P_gg + P_ee - 1)
    if MIST == 'g':
        QND_e = (np.sum(ie_QND_new > threshold_1)/np.sum(ne_QND) - (1 - P_gg))/(P_gg + P_ee - 1)
        QND_g = (np.sum(ig_QND_contrast > threshold_1)/np.sum(ng_QND_contrast) - (1 - P_gg))/(P_gg + P_ee - 1)

    print('formula QND g', QND_g)
    print('formula QND e', QND_e)


    
    # # QNDness calculation using confusion matrix. Ref: pracrtical guide tutorial

    # Lambda_M = np.array([[P_gg,1-P_ee],[1-P_gg,P_ee]])
    # Lambda_M_inv = np.linalg.inv(Lambda_M)
    
    # fidelity_test = 1- 0.5*((1-P_gg)+(1-P_ee))
    # print("\n fidelity_test = ", fidelity_test)
    
    # P_m2_m1_given_0i = {(0,0):np.sum((ig_new < threshold_1) & (ig_QND_new < threshold_1))/len(ig),
    #                     (1,0):np.sum((ig_new < threshold_1) & (ig_QND_new > threshold_1))/len(ig),
    #                     (0,1):np.sum((ig_new > threshold_1) & (ig_QND_new < threshold_1))/len(ig),
    #                     (1,1):np.sum((ig_new > threshold_1) & (ig_QND_new > threshold_1))/len(ig) }
    
    # P_m2_m1_given_1i = {(0,0):np.sum((ie_new < threshold_1) & (ie_QND_new < threshold_1))/len(ie),
    #                     (1,0):np.sum((ie_new < threshold_1) & (ie_QND_new > threshold_1))/len(ie),
    #                     (0,1):np.sum((ie_new > threshold_1) & (ie_QND_new < threshold_1))/len(ie),
    #                     (1,1):np.sum((ie_new > threshold_1) & (ie_QND_new > threshold_1))/len(ie) }
    
    # print("Lambda_M =\n", Lambda_M)
    # print("\nLambda_M_inv =\n", Lambda_M_inv)
    
    # print("\nP_m2_m1_given_0i =")
    # for key, value in P_m2_m1_given_0i.items():
    #     print(f"  {key}: {value:.6f}")
    
    # print("\nP_m2_m1_given_1i =")
    # for key, value in P_m2_m1_given_1i.items():
    #     print(f"  {key}: {value:.6f}")

    
    #     # Step 3: Function to compute marginalized probability over post-M1 state
    # def compute_post_m1_state(joint_probs, target_state):
    #     result = 0.0
    #     for m1 in [0, 1]:
    #         vec = np.array([
    #             joint_probs[(0, m1)],
    #             joint_probs[(1, m1)]
    #         ])
    #         post_probs = Lambda_M_inv @ vec
    #         result += post_probs[target_state]
    #     return result
    # # Step 4: Compute both conditional probabilities
    # P_0_given_1 = compute_post_m1_state(P_m2_m1_given_1i, target_state=0)
    # P_1_given_0 = compute_post_m1_state(P_m2_m1_given_0i, target_state=1)
    
    # QND_g_test = 1 - P_1_given_0
    # QND_e_test = 1 - P_0_given_1
    
    # # Step 5: Compute QND-ness
    # QND = 1 - 0.5 * (P_0_given_1 + P_1_given_0)
    # print(f"QND-ness: {QND:.4f}")
    # print(f"1 -P(|0>_o | |1>_i): {QND_g_test:.4f}")
    # print(f"1- P(|1>_o | |0>_i): {QND_e_test:.4f}")
    
          
    # g_hist, g_bins, patches = ax[IQ].hist(g_project, bins=100, alpha=.4, color='b',orientation = orientation[IQ])
    # e_hist, e_bins, patches = ax[IQ].hist(e_project, bins=100, alpha=.4, color='r',orientation = orientation[IQ])

    g_QND_bins = binsg_QND
    e_QND_bins = binse_QND
    g_QND_hist = ng_QND
    e_QND_hist = ne_QND
    g_QND_contrast_bins = binsg_QND_contrast
    e_QND_contrast_bins = binse_QND_contrast
    g_QND_contrast_hist = ng_QND_contrast
    e_QND_contrast_hist = ne_QND_contrast

    lim = np.max([abs(g_QND_bins),abs(e_QND_bins)])
    xs = [g_QND_bins[:-1], e_QND_bins[:-1], g_QND_contrast_bins[:-1], e_QND_contrast_bins[:-1]]
    g_center = g_QND_bins[np.argmax(g_QND_hist)]
    e_center = e_QND_bins[np.argmax(e_QND_hist)]
    
    if for_active_reset:
        axs[1].axvline(threshold)
        axs[2].axvline(threshold)

    else:
        axs[1].axvline(threshold_1)
        axs[2].axvline(threshold_1)


    
    axs[1].text(0.98, 0.84, f'QND_g = {QND_g:.3f}', transform=axs[1].transAxes,
            fontsize=12, ha='right', color='green')

    axs[2].text(0.98, 0.84, f'QND_e = {QND_e:.3f}', transform=axs[2].transAxes,
                fontsize=12, ha='right', color='orange')
    
    axs[1].legend()
    axs[2].legend()
    
    
    if title is not None:
        plt.suptitle(title)
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_hist.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,np.array([g_QND_hist, e_QND_hist, g_QND_contrast_hist, e_QND_contrast_hist])])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_hist.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    
    return QND_g, QND_e


def hist_QND_three_readouts(data=None, plot=True, ran=1.0, title = None,set_thres = False, for_active_reset = False, threshold = False, theta = False, proxy_power = False, proxy_cancel_gain = False):
    
    ig_ini = data[0]
    qg_ini = data[1]
    ig = data[2]
    qg = data[3]
    ig_QND = data[4]
    qg_QND = data[5]
    ie_ini = data[6]
    qe_ini = data[7]
    ie = data[8]
    qe = data[9]
    ie_QND = data[10]
    qe_QND = data[11]

    numbins = 100
    
    index = (ig_ini < threshold)
    ig = ig[index]
    qg = qg[index]
    ig_QND = ig_QND[index]
    qg_QND = qg_QND[index]
    print(len(ig))
    print('g State preparation error:',1-len(ig)/len(ig_ini))
    index = (ie_ini < threshold)
    ie = ie[index]
    qe = qe[index]
    ie_QND = ie_QND[index]
    qe_QND = qe_QND[index]
    print('e State preparation error:',1-len(ie)/len(ie_ini))
    
    xg, yg = np.median(ig), np.median(qg)
    xg_QND, yg_QND = np.median(ig_QND), np.median(qg_QND)
    xe, ye = np.median(ie), np.median(qe)
    xe_QND, ye_QND = np.median(ie_QND), np.median(qe_QND)

    

    if plot==True:
        fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(16, 5))
        fig.tight_layout()

        axs[0].scatter(ig, qg, label='g', color='b', marker='*',alpha = 0.1)
        axs[0].scatter(ie, qe, label='e', color='r', marker='*',alpha = 0.1)
        axs[0].scatter(ig_QND, qg_QND, label='g_QND', color='y', marker='*',alpha = 0.1)
        axs[0].scatter(ie_QND, qe_QND, label='e_QND', color='g', marker='*',alpha = 0.1)
        axs[0].scatter(xg, yg, color='k', marker='o')
        axs[0].scatter(xe, ye, color='k', marker='o')
        axs[0].scatter(xg_QND, yg_QND, color='white', marker='o')
        axs[0].scatter(xe_QND, ye_QND, color='white', marker='o')
        axs[0].set_xlabel('I (a.u.)')
        axs[0].set_ylabel('Q (a.u.)')
        axs[0].legend(loc='upper right')
        axs[0].set_title('Unrotated')
        axs[0].axis('equal')
    """Compute the rotation angle"""
    # theta = -np.arctan2((ye-yg),(xe-xg))
    """Rotate the IQ data"""
    ig_new = ig
    qg_new = qg
    ig_QND_new = ig_QND
    qg_QND_new = qg_QND

    ie_new = ie
    qe_new = qe
    ie_QND_new = ie_QND
    qe_QND_new = qe_QND
    
    
    """New means of each blob"""
    xg, yg = np.median(ig_new), np.median(qg_new)
    xe, ye = np.median(ie_new), np.median(qe_new)
    xg_QND, yg_QND = np.median(ig_QND_new), np.median(qg_QND_new)
    xe_QND, ye_QND = np.median(ie_QND_new), np.median(qe_QND_new)
    
    
    if set_thres:
        print(f'g_average = {xg + 1j * yg}')
        print(f'e_average = {xe + 1j * ye}')       
    
    #print(xg, xe)
    
    xlims = [xg-ran, xe+ran]
    # ylims = [yg-ran, yg+ran]

    if plot==True:
        axs[1].scatter(ig_new, qg_new, label='g', color='b', marker='*')
        axs[1].scatter(ie_new, qe_new, label='e', color='r', marker='*')
        axs[1].scatter(ig_QND_new, qg_QND_new, label='g', color='y', marker='*')
        axs[1].scatter(ie_QND_new, qe_QND_new, label='e', color='g', marker='*')
        axs[1].scatter(xg, yg, color='k', marker='o')
        axs[1].scatter(xe, ye, color='k', marker='o') 
        axs[0].scatter(xg_QND, yg_QND, color='white', marker='o')
        axs[0].scatter(xe_QND, ye_QND, color='white', marker='o')
        
        axs[1].set_xlabel('I (a.u.)')
        axs[1].legend(loc='lower right')
        axs[1].set_title('Rotated')
        axs[1].axis('equal')

        """X and Y ranges for histogram"""
        
        ng, binsg, pg = axs[2].hist(ig_new, bins=numbins, range = xlims, color='b', label='g', alpha=0.5)
        ne, binse, pe = axs[2].hist(ie_new, bins=numbins, range = xlims, color='r', label='e', alpha=0.5)
        ng_QND, binsg_QND, pg_QND = axs[2].hist(ig_QND_new, bins=numbins, range = xlims, color='y', label='g_QND', alpha=0.5)
        ne_QND, binse_QND, pe_QND = axs[2].hist(ie_QND_new, bins=numbins, range = xlims, color='g', label='e_QND', alpha=0.5)
        
        axs[2].set_xlabel('I(a.u.)')       
        
    else:        
        ng, binsg = np.histogram(ig_new, bins=numbins, range = xlims)
        ne, binse = np.histogram(ie_new, bins=numbins, range = xlims)
        ng_QND, binsg_QND = np.histogram(ig_QND_new, bins=numbins, range = xlims)
        ne_QND, binse_QND = np.histogram(ie_QND_new, bins=numbins, range = xlims)

    """Compute the fidelity using overlap of the histograms"""
    contrast = np.abs((( np.cumsum(ng) + np.sum(ne) - np.cumsum(ne)) / (ng.sum() + ne.sum())))
    # print(ng, ne, np.cumsum(ng),contrast)
    # print('binsg:',binsg)
    tind = abs(binsg-threshold).argmin()
    # threshold_1=binsg[tind]
    threshold_1=threshold
    fid = contrast[tind]
    axs[2].set_title(f"Fidelity = {fid*100:.2f}%, proxy_power = {proxy_power:.1f}, proxy_cancel_gain = {proxy_cancel_gain:.1f}")



    # g_project = ig_new
    # e_project = ie_new
    
      
    #P(g|g), P(e|e) calculation
    
    P_gg = np.cumsum(ng)[tind] / np.sum(ng)
    P_ee = (np.sum(ne)-np.cumsum(ne)[tind]) / np.sum(ne)
    
    QND_g = (np.sum(ig_QND_new < threshold_1)/np.sum(ng) - (1 - P_ee))/(P_gg + P_ee - 1)
    QND_e = (np.sum(ie_QND_new > threshold_1)/np.sum(ne) - (1 - P_gg))/(P_gg + P_ee - 1)
    
    print('formula QND g', QND_g)
    print('formula QND e', QND_e)


    
    # # QNDness calculation using confusion matrix. Ref: pracrtical guide tutorial

    # Lambda_M = np.array([[P_gg,1-P_ee],[1-P_gg,P_ee]])
    # Lambda_M_inv = np.linalg.inv(Lambda_M)
    
    # fidelity_test = 1- 0.5*((1-P_gg)+(1-P_ee))
    # print("\n fidelity_test = ", fidelity_test)
    
    # P_m2_m1_given_0i = {(0,0):np.sum((ig_new < threshold_1) & (ig_QND_new < threshold_1))/len(ig),
    #                     (1,0):np.sum((ig_new < threshold_1) & (ig_QND_new > threshold_1))/len(ig),
    #                     (0,1):np.sum((ig_new > threshold_1) & (ig_QND_new < threshold_1))/len(ig),
    #                     (1,1):np.sum((ig_new > threshold_1) & (ig_QND_new > threshold_1))/len(ig) }
    
    # P_m2_m1_given_1i = {(0,0):np.sum((ie_new < threshold_1) & (ie_QND_new < threshold_1))/len(ie),
    #                     (1,0):np.sum((ie_new < threshold_1) & (ie_QND_new > threshold_1))/len(ie),
    #                     (0,1):np.sum((ie_new > threshold_1) & (ie_QND_new < threshold_1))/len(ie),
    #                     (1,1):np.sum((ie_new > threshold_1) & (ie_QND_new > threshold_1))/len(ie) }
    
    # print("Lambda_M =\n", Lambda_M)
    # print("\nLambda_M_inv =\n", Lambda_M_inv)
    
    # print("\nP_m2_m1_given_0i =")
    # for key, value in P_m2_m1_given_0i.items():
    #     print(f"  {key}: {value:.6f}")
    
    # print("\nP_m2_m1_given_1i =")
    # for key, value in P_m2_m1_given_1i.items():
    #     print(f"  {key}: {value:.6f}")

    
    #     # Step 3: Function to compute marginalized probability over post-M1 state
    # def compute_post_m1_state(joint_probs, target_state):
    #     result = 0.0
    #     for m1 in [0, 1]:
    #         vec = np.array([
    #             joint_probs[(0, m1)],
    #             joint_probs[(1, m1)]
    #         ])
    #         post_probs = Lambda_M_inv @ vec
    #         result += post_probs[target_state]
    #     return result
    # # Step 4: Compute both conditional probabilities
    # P_0_given_1 = compute_post_m1_state(P_m2_m1_given_1i, target_state=0)
    # P_1_given_0 = compute_post_m1_state(P_m2_m1_given_0i, target_state=1)
    
    # QND_g_test = 1 - P_1_given_0
    # QND_e_test = 1 - P_0_given_1
    
    # # Step 5: Compute QND-ness
    # QND = 1 - 0.5 * (P_0_given_1 + P_1_given_0)
    # print(f"QND-ness: {QND:.4f}")
    # print(f"1 -P(|0>_o | |1>_i): {QND_g_test:.4f}")
    # print(f"1- P(|1>_o | |0>_i): {QND_e_test:.4f}")
    
          
    # g_hist, g_bins, patches = ax[IQ].hist(g_project, bins=100, alpha=.4, color='b',orientation = orientation[IQ])
    # e_hist, e_bins, patches = ax[IQ].hist(e_project, bins=100, alpha=.4, color='r',orientation = orientation[IQ])
    g_bins = binsg
    e_bins = binse
    g_hist = ng
    e_hist = ne
    g_QND_bins = binsg_QND
    e_QND_bins = binse_QND
    g_QND_hist = ng_QND
    e_QND_hist = ne_QND

    lim = np.max([abs(g_bins),abs(e_bins)])
    xs = [g_bins[:-1], e_bins[:-1], g_QND_bins[:-1], e_QND_bins[:-1]]
    g_center = g_bins[np.argmax(g_hist)]
    e_center = e_bins[np.argmax(e_hist)]
    
    colors = ['b', 'r', 'y' , 'g']
    alpha = [1,1,0.3,0.3]
    means = []
    stds = []
    amps = []
    lines = []
    save_ge = []
    for i, ys in enumerate([g_hist, e_hist, g_QND_hist, e_QND_hist]):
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

        axs[2].plot(xs[i], -gaussian_sum(result.params, xs[i], 0), color=colors[i], linestyle='dashed',alpha=alpha[i])
            
        lines += [-gaussian_sum(result.params, xs[i], 0)]
        
    index_g = np.argmax(amps[0:2])
    # index_e = np.argmax(amps[2:]) + 2
    index_e = np.argmax(amps[4:6]) + 2

    
    # index_g = np.argmin(np.abs(means[0:2] - g_center))
    # index_e = np.argmin(np.abs(means[2:] - e_center)) + 2
    # threshold = (means[index_g]+means[index_e])/2
    save_ge.append([means[index_g].value,stds[index_g].value,means[index_e].value,stds[index_e].value])
    # print(np.sum((ig_new < threshold_1) & (ig_QND_new < threshold_1)))
    # print(np.sum(ig_new < threshold_1))
    # print(threshold)
    
    # QND_g = np.sum((ig_new < threshold_1) & (ig_QND_new < threshold_1))/np.sum(ig_new < threshold_1)
    # QND_e = np.sum((ie_new > threshold_1) & (ie_QND_new > threshold_1))/np.sum(ie_new > threshold_1)
    # print()
    # print('Raw g readout QND fidelity:', QND_g)
    # print('Raw e readout QND fidelity:', QND_e)
    # print()
    
    # axs[2].text(0.98, 0.90, f'QND_g = {QND_g:.3f}', transform=axs[2].transAxes,
    #         fontsize=12, ha='right', color='green')

    # axs[2].text(0.98, 0.84, f'QND_e = {QND_e:.3f}', transform=axs[2].transAxes,
    #             fontsize=12, ha='right', color='orange')
    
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
    
    # QND_g = (QND_g - (1 - P_ee))/(P_gg + P_ee - 1)
    # QND_e = (QND_e - (1 - P_gg))/(P_ee + P_gg - 1)
    
    axs[2].text(0.98, 0.90, f'QND_g = {QND_g:.3f}', transform=axs[2].transAxes,
            fontsize=12, ha='right', color='green')

    axs[2].text(0.98, 0.84, f'QND_e = {QND_e:.3f}', transform=axs[2].transAxes,
                fontsize=12, ha='right', color='orange')

    # print('g readout QND fidelity:', QND_g)
    # print('e readout QND fidelity:', QND_e)
    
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
    
    QA = np.concatenate([xs,np.array([g_hist, e_hist, g_QND_hist, e_QND_hist])])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_hist.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    
    if for_active_reset:
        return fidelity, threshold, theta, xg + 1j * yg, xe + 1j * ye, P_gg_1, P_ee_1, QND_g, QND_e
    else:
        return fid, threshold_1, theta, xg + 1j * yg, xe + 1j * ye, P_gg, P_ee, QND_g, QND_e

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

def hist_with_mean(data=None, plot=True, ran=1.0, title = None,set_thres = False):
    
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
        "frequency": 194, # [MHz]
        "adc_trig_offset": 0, # [Clock ticks]
        "soft_avgs": 2000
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
    from single_qubit import cavity_spec
    expt_cfg={"reps":5000,
            #   "center":302, # Mhz 
            #   "span":20 #Mhz
            # #   "center":5000, "span":10000
            # , "expts":100
              "center":345.0, # Mhz 
              "span":30, #Mhz
            #   "center":5000, "span":10000
              "expts":100
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    S21_transmisson = 0
    S21_hanger = 1
    
    config['relax_delay'] = 5  #us
    config['ro_length'] = 100
    
    start = datetime.now()
    fig, axes = plt.subplots(2,1)
    qubit_pulse_list = [False]
    # for ro_gain in [9000,13000,14000,15000]:
    for ro_gain in [2000]:#,31000]:#,20000,30000]:
    # for ro_gain in [8000,10000,12000,15000]:

        config['ro_gain'] = int(ro_gain)
        
        S21_complex = np.zeros([2,expt_cfg["expts"]],dtype = 'complex')
        
        for iqubit, qubit_pulse in enumerate(qubit_pulse_list):
            if qubit_pulse:
                config['relax_delay'] = 60
                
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
            
            # if ys.mean() < 0.5*(ys.max() + ys.min()):
            #     omega_0 = xs[np.argmax(ys)]
            # else:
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


#%% Plot Cavity spec pulses (incomplete)


# -*- coding: utf-8 -*-
"""
Cavity Spectroscopy Program
Author: Tanvir Ahmed
Date: 2025-05-05
"""

import os
import time
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import lmfit
from single_qubit import cavity_spec


def save_plot(fig, subfolder, filename):
    """Save the plot to a specified directory."""
    date = time.localtime()
    filepath = os.path.join(r'C:\_Data', subfolder, 
                            f"{time.strftime('%Y%m%d/%H%M%S', date)}_{filename}")
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath)
    print(f"Plot saved to {filepath}")


def save_data(data, subfolder, filename):
    """Save data to a specified directory."""
    date = time.localtime()
    filepath = os.path.join(r'C:\_Data', subfolder, 
                            f"{time.strftime('%Y%m%d/%H%M%S', date)}_{filename}")
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    np.savetxt(filepath, data)
    print(f"Data saved to {filepath}")


def fit_s21(xs, ys):
    """Fit the S21 curve using LMFit."""
    def s21_model(params, x, y):
        est = np.sqrt(params['kappa_prod']) / (-1j * (x - params['omega_c']) - params['kappa_a'] / 2.0)
        est += params['roff'] + 1j * params['ioff']
        return np.abs(est) - y

    params = lmfit.Parameters()
    omega_0 = xs[np.argmax(ys)] if ys.mean() < 0.5 * (ys.max() + ys.min()) else xs[np.argmin(ys)]
    params.add('kappa_prod', value=(np.max(np.abs(ys)) * 0.2) ** 2.001, min=0)
    params.add('omega_c', value=omega_0 * 1.02, min=omega_0 * 0.998, max=omega_0 * 1.02)
    params.add('kappa_a', value=0.2, min=0)
    params.add('roff', value=ys[0])
    params.add('ioff', value=ys[0])

    result = lmfit.minimize(s21_model, params, args=(xs, ys))
    lmfit.report_fit(result.params)
    return result


def plot_fit(xs, ys, result, freqs, ro_gain):
    """Plot the fitted S21 curve and experimental data."""
    fitdata = np.sqrt(result.params['kappa_prod'].value) / \
              (-1j * (freqs - result.params['omega_c'].value) - result.params['kappa_a'].value / 2.0)
    fitdata += result.params['roff'].value + 1j * result.params['ioff'].value

    plt.figure()
    plt.plot(xs, np.abs(fitdata), '--', label=f'Fit: Freq = {result.params["omega_c"].value:.2f} MHz, '
                                              f'Kappa = {result.params["kappa_a"].value:.2f} MHz')
    plt.plot(xs, ys, "-o", markersize=4, label=f'Experiment: RO Gain = {ro_gain}')
    plt.xlabel('Frequency (MHz)')
    plt.ylabel('Amplitude')
    plt.title('Resonator Spectroscopy')
    plt.legend()
    plt.grid()
    plt.show()


def cavity_spectroscopy(soccfg, soc, hw_cfg, readout_cfg, qubit_cfg):
    """Perform cavity spectroscopy."""
    expt_cfg = {
        "reps": 2000,
        "center": 50,  # MHz
        "span": 20,    # MHz
        "expts": 100   # Number of frequency points
    }

    config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}
    config['relax_delay'] = 5  # us
    config['ro_length'] = 1000

    start_time = datetime.now()
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    qubit_pulse_list = [False, True]  # Measure for both g and e states

    for ro_gain in [1000]:  # Iterate over different RO gain values
        config['ro_gain'] = int(ro_gain)
        S21_complex = np.zeros([2, expt_cfg["expts"]], dtype='complex')

        for iqubit, qubit_pulse in enumerate(qubit_pulse_list):
            config['relax_delay'] = 200 if qubit_pulse else 5
            freqs = expt_cfg["center"] + expt_cfg["span"] * np.linspace(-0.5, 0.5, expt_cfg["expts"])

            amps, phases = [], []
            for f in tqdm(freqs, desc="Sweeping frequencies"):
                config["frequency"] = f
                rspec = cavity_spec.SingleToneSpectroscopyProgram(soccfg, config, prePulse_ge=qubit_pulse)
                avgi, avgq = rspec.acquire(soc, load_pulses=True)

                amp = np.abs(avgi[0][0] + 1j * avgq[0][0])
                phase = np.angle(avgi[0][0] + 1j * avgq[0][0])
                amps.append(amp)
                phases.append(phase)

            amps = np.array(amps)
            phases = np.unwrap(phases)
            axes[0].plot(freqs, amps, 'o-', label=f'RO Gain = {ro_gain}, Qubit Pulse = {qubit_pulse}')
            axes[0].legend()

            fit_result = fit_s21(freqs, amps)
            plot_fit(freqs, amps, fit_result, freqs, ro_gain)

            axes[1].plot(freqs, phases - np.polyval(np.polyfit(freqs, phases, 1), freqs),
                         'o-', label=f'RO Gain = {ro_gain}, Qubit Pulse = {qubit_pulse}')
            axes[1].set_xlabel("Frequency (MHz)")
            axes[1].legend()

            max_freq = freqs[np.argmax(amps)]
            print(f"Max Frequency: {max_freq:.2f} MHz")
            print(f"Total Q: {fit_result.params['omega_c'].value / fit_result.params['kappa_a'].value:.2f}")

            S21_complex[iqubit] = amps * np.exp(1j * phases)

            # Save plots and data
            save_plot(plt.gcf(), 'images', 'cavity_spec.png')
            save_data(np.column_stack([freqs, amps, phases]), 'datas', 'cavity_spec.txt')

        if len(qubit_pulse_list) == 2:
            diff = abs(S21_complex[1] - S21_complex[0])
            axes[0].plot(freqs, diff, "-o", markersize=4, label='g-e Difference')
            axes[0].legend()

    end_time = datetime.now()
    print(f"Runtime: {end_time - start_time}")
    plt.tight_layout()
    plt.show()


# Example usage
cavity_spectroscopy(soccfg, soc, hw_cfg, readout_cfg, qubit_cfg)






#%% 2D cavity Spectroscopy
if 1: # cavity Spec.
    from single_qubit import cavity_spec       
    
    
    expt_cfg={"reps":5000,
              # "center":7185, # Mhz 
              "center":50, # Mhz 

              "span":8 #Mhz
            #   "center":5000, "span":10000
            , "expts":100
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    config['relax_delay'] = 5
    config['ro_length'] = 3000
    
    
    fig, axes = plt.subplots(2,1)
    # for ro_gain in np.linspace(3000,8000,1):
    # for ro_gain in [3000]:
    # voltage_list = np.linspace(-1,2.2, 41)
    voltage_list = np.linspace(3, 7, 5)
    QD=np.zeros(config['expts'])
    N_VEC = np.arange(len(voltage_list))
    f_r=[]
    import mclient
    yoko = mclient.instruments['yoko']
    for N in N_VEC:
        plt.close()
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
            plt.close('all')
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
    
    span = 40
    # center =6258.544
    
    center = 5224#3940
    npts = 200
   
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":1,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//50)
    cfg['qubit_gain'] = int(qubit_cfg['pi_gain']/10)
    # cfg['qubit_gain'] = 32000

    # cfg['qubit_gain'] = 9000
    # cfg['sigma_selective'] = cfg['sigma']*5
    cfg['sigma_selective'] = cfg['sigma']*10
    cfg['relax_delay'] = 5 #us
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
    # amp = avgi[0][0]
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
    
  
  
#%% Qubit spectro with drag
if 1: #Qubit spectro
    from single_qubit import Qubit_spec_drag
    
    span = 2
    # center =6258.544
    center = 4900#3940
    npts = 1000
   
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,"rounds":2,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//50)
    cfg['qubit_gain'] = int(qubit_cfg['pi_gain'])
    # cfg['qubit_gain'] = 9000
    # cfg['sigma_selective'] = cfg['sigma']*5
    cfg['sigma_selective'] = cfg['sigma']
    cfg['relax_delay'] = 10 #us
    # cfg['ro_gain'] = 2000
    print(cfg)
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),

    qspec_ge=Qubit_spec_drag.PulseProbeSpectroscopyProgram(soccfg, cfg)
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
      
#%% Qubit spectro CR
if 1: #Qubit spectro
    from single_qubit import Qubit_spec_CR
    
    span = 10
    # center =6258.544
    
    center = 3938#3940
    npts = 100
   
    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":2,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//50)
    cfg['qubit_gain_CR'] = int(qubit_cfg['pi_gain_CR']/80)
    # cfg['qubit_gain'] = 9000
    # cfg['sigma_selective'] = cfg['sigma']*5
    cfg['sigma_selective_CR'] = cfg['sigma_CR']*80
    cfg['relax_delay_CR'] = 10 #us
    # cfg['ro_gain'] = 2000
    print(cfg)
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),

    qspec_ge=Qubit_spec_CR.PulseProbeSpectroscopyProgram(soccfg, cfg)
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
  
#%% Qubit spectro with sep drive sweep phase, drive frequency and drive amp
if 1: #Qubit spectro
    from single_qubit import Qubit_spec_with_sep_drive
    
    npts = 1000
    
    # freq_sweep_list = np.linspace(3680,3850,1)
    # driving_amp_list = np.linspace(24000,18000,1)
    # phase_sweep_list = np.linspace(285,300,1)
    
    freq_sweep_list =[3820,3850,3880]# np.linspace(3650,3700,1)
    # freq_sweep_list =[3580]# np.linspace(3650,3700,1)
    driving_amp_list = np.linspace(2600,3000,1)
    phase_sweep_list = np.linspace(0,355,72)
    QD=np.zeros(npts)
    QE=np.zeros(npts)
    # fre_list=[]
    N_VEC = np.arange(len(freq_sweep_list))
    for freq_sweep in freq_sweep_list:
        # QD=np.zeros(npts)
        # QE=np.zeros(npts)
        for drive_amplitude in driving_amp_list:
            QD=np.zeros(npts)
            QE=np.zeros(npts)
            for phase in phase_sweep_list:
        
                span = 20
                center = 3894.5
                # center = 5239.6
                # center = 3940
                # npts = 300
               
                # qubit_cfg['sigma_selective'] =50
                expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,"rounds":2,
                          "drive_length": soccfg.us2cycles(10, gen_ch=hw_cfg["trans_stark_ch"]),
                          # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
                         }
                
                cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs
                
                # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//50)
                # cfg['pulse_type'] = 'gaussian'
                cfg['qubit_gain'] = int(qubit_cfg['pi_gain']/220)
                cfg['sigma_selective'] = cfg['sigma']*220
                cfg['relax_delay'] = 5 #us
                # cfg['drive_length'] = cfg['sigma_selective']*4 + soccfg.us2cycles(2, gen_ch=hw_cfg["qubit2_ch"]) + cfg['ro_length']
                cfg['drive_length'] = cfg['sigma_selective']*4 + soccfg.us2cycles(1, gen_ch=hw_cfg["trans_stark_ch"])
                cfg['drive_freq'] = freq_sweep
                # cfg['drive_amp_trans'] = int(32000)
                cfg['drive_amp_trans'] = int(drive_amplitude)
                cfg['drive_amp_fluxonium'] = int(drive_amplitude)
                
                # cfg['drive_amp_fluxonium'] = int(drive_amplitude)
                cfg['drive_phase_fluxonium'] = int(phase)
                # cfg['drive_phase_fluxonium'] = int(40)

        
                # cfg['ro_gain'] = 2000
                print(cfg)
                # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
            
                qspec_ge=Qubit_spec_with_sep_drive.PulseProbeSpectroscopyProgram(soccfg, cfg)
                expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
                
            
                # print(config)
                fig, axes = plt.subplots(2,1,figsize=(12,6))
                plt.suptitle(r'qubit spec, drive freq %.1f MHz, transmon driving power %.1f, fluxonium driving power %.1f, phase difference %.1f'%(freq_sweep,cfg['drive_amp_trans'],cfg['drive_amp_fluxonium'],cfg['drive_phase_fluxonium']-cfg['drive_phase_trans']))
                #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
                #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
                
                amp = np.abs(avgi[0][0]+1j*avgq[0][0])
                phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
                
                axes[0].plot(expt_pts, amp,'o-', label='amp')
                axes[1].plot(expt_pts, phase,'o-', label='phase')
                plt.tight_layout()
                # plt.axvline(qubit_cfg["f_ge"]);
                
                fmax = expt_pts[np.argmax( np.abs(avgi[0][0]+1j*avgq[0][0]))]
                QA= np.column_stack([expt_pts,amp,phase])
                
                QD=np.column_stack([QD,phase])
                QE=np.column_stack([QE,amp])
                # plt.axvline(fmax);
                # print(fmax)
                
                
                def func(x, *p):
                    x0, sigma, bg, amp = p
                    return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
                
                
                # if amp.mean() < 0.5*(amp.max() + amp.min()):
                #     x0 = [expt_pts[amp.argmax()], 0.1*10, amp.mean(), amp.max()-amp.min()]
                # else:
                #     x0 = [expt_pts[amp.argmin()], 0.1*10, amp.mean(), -amp.max()+amp.min()]   
                # pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
                # axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
                # print(pres)
                # axes[0].legend()
                
                # if phase.mean() < 0.5*(phase.max() + phase.min()):
                #     x0 = [expt_pts[phase.argmax()], 0.1*10, phase.mean(), phase.max()-phase.min()]     
                # else:
                #     x0 = [expt_pts[phase.argmin()], 0.1*10, phase.mean(), -phase.max()+phase.min()]      
                
                # pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
                # axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
                # #axes[1].set_xlim(3080,3105)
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

            if len(phase_sweep_list)>1:
                Z=QD[:,1:len(phase_sweep_list)+1]  
                Z2=QE[:,1:len(phase_sweep_list)+1]  
                X1=phase_sweep_list
              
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
                plt.title('Drive frequency %.1f, drive amplitude %.1f'%(freq_sweep,drive_amplitude))
                plt.subplot(211)
                Z_sq  =Z**2
                plt.pcolormesh(X,Y,Z_sq,vmin=np.min(Z_sq),vmax=np.max(Z_sq))
                plt.colorbar()
                plt.ylabel('Qubit Freqeuncy (MHz)')
                # plt.xlabel('time (hour)')
                # plt.xlabel('dc offset')
                
                plt.subplot(212)
                
                Z2_sq = Z2
                    
                plt.pcolormesh(X,Y,Z2_sq,vmin=np.min(Z2_sq),vmax=np.max(Z2_sq))
                plt.colorbar()
                plt.ylabel('Qubit Freqeuncy (MHz)')
                # plt.xlabel('time (hour)')
                plt.xlabel('Phase difference')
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

# if len(freq_sweep_list)>1:
#     Z=QD[:,1:len(freq_sweep_list)+1]  
#     Z2=QE[:,1:len(freq_sweep_list)+1]  
#     X1=freq_sweep_list
  
#     X=X1
#     Y=expt_pts
#     X,Y = np.meshgrid(X,Y)
  
#     avrag1=np.mean(Z,axis=0)
#     avrag2=np.mean(Z2,axis=0)

#     Xw,Yw = np.meshgrid(avrag1,expt_pts)
#     Z=Z-Xw
#     Xw,Yw = np.meshgrid(avrag2,expt_pts)
#     Z2=Z2-Xw

#     plt.figure(figsize=(13,7))
#     plt.subplot(211) 
#     plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
#     plt.colorbar()
#     plt.ylabel('Freqeuncy')
#     # plt.xlabel('time (hour)')
#     # plt.xlabel('dc offset')
    
#     plt.subplot(212)
        
#     plt.pcolormesh(X,Y,Z2)
#     plt.colorbar()
#     plt.ylabel('Freqeuncy (MHz)')
#     # plt.xlabel('time (hour)')
#     plt.xlabel('Drive frequency (MHz)')
#     date = time.localtime()
#     fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
#     fdir = os.path.split(fn)[0]
#     if not os.path.isdir(fdir):
#         os.makedirs(fdir)
#     kwargs = dict()
#     plt.savefig(fn, **kwargs)    
    
#     DataALL=np.column_stack([X,Y,Z,Z2])
#     fn1 = os.path.join(r'C:\_Data', 'datas/%s2Dssbc.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
#     fdir = os.path.split(fn1)[0]
#     if not os.path.isdir(fdir):
#         os.makedirs(fdir)
#     kwargs = dict()
#     np.savetxt(fn1, DataALL)
    
# if len(driving_amp_list)>1:
#     Z=QD[:,1:len(driving_amp_list)+1]  
#     Z2=QE[:,1:len(driving_amp_list)+1]  
#     X1=driving_amp_list
  
#     X=X1
#     Y=expt_pts
#     X,Y = np.meshgrid(X,Y)
  
#     avrag1=np.mean(Z,axis=0)
#     avrag2=np.mean(Z2,axis=0)

#     Xw,Yw = np.meshgrid(avrag1,expt_pts)
#     Z=Z-Xw
#     Xw,Yw = np.meshgrid(avrag2,expt_pts)
#     Z2=Z2-Xw

#     plt.figure(figsize=(13,7))
#     plt.subplot(211) 
#     plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
#     plt.colorbar()
#     plt.ylabel('Driving amp')
#     # plt.xlabel('time (hour)')
#     # plt.xlabel('dc offset')
    
#     plt.subplot(212)
        
#     plt.pcolormesh(X,Y,Z2)
#     plt.colorbar()
#     plt.ylabel('Freqeuncy (MHz)')
#     # plt.xlabel('time (hour)')
#     plt.xlabel('Driving amp')
#     date = time.localtime()
#     fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
#     fdir = os.path.split(fn)[0]
#     if not os.path.isdir(fdir):
#         os.makedirs(fdir)
#     kwargs = dict()
#     plt.savefig(fn, **kwargs)    
    
#     DataALL=np.column_stack([X,Y,Z,Z2])
#     fn1 = os.path.join(r'C:\_Data', 'datas/%s2Dssbc.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
#     fdir = os.path.split(fn1)[0]
#     if not os.path.isdir(fdir):
#         os.makedirs(fdir)
#     kwargs = dict()
#     np.savetxt(fn1, DataALL)
    
#%% Qubit spectro with sep drive sweep phase and different drive amp
if 1: #Qubit spectro
    from single_qubit import Qubit_spec_with_sep_drive
    npts = 300
    freq_sweep_list = np.linspace(3630,5230,21)
    driving_amp_list = np.linspace(18000,1000,1)
    phase_sweep_list = np.linspace(0,330,10)
    QD=np.zeros(npts)
    QE=np.zeros(npts)
    # fre_list=[]
    N_VEC = np.arange(len(freq_sweep_list))
    for freq_sweep in freq_sweep_list:
        for drive_amplitude in driving_amp_list:
            QD=np.zeros(npts)
            QE=np.zeros(npts)
            for phase in phase_sweep_list:
        
                span = 3
                # center =6258.544
                center = 5241.5
                # center = 3940
                npts = 300
               
                # qubit_cfg['sigma_selective'] =50
                expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 3000,"rounds":2,
                          "drive_length": soccfg.us2cycles(10, gen_ch=hw_cfg["trans_stark_ch"]),
                          # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
                         }
                
                cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs
                
                # cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//50)
                cfg['qubit_gain'] = int(qubit_cfg['pi_gain']/100)
                cfg['sigma_selective'] = cfg['sigma']*100
                cfg['relax_delay'] = 10 #us
                # cfg['drive_length'] = cfg['sigma_selective']*4 + soccfg.us2cycles(2, gen_ch=hw_cfg["qubit2_ch"]) + cfg['ro_length']
                cfg['drive_length'] = cfg['sigma_selective']*4 + soccfg.us2cycles(1, gen_ch=hw_cfg["trans_stark_ch"])
                cfg['drive_freq'] = freq_sweep
                cfg['drive_amp_trans'] = int(drive_amplitude)
                cfg['drive_amp_fluxonium'] = 30000
                cfg['drive_phase_fluxonium'] = int(phase)
                
    
        
                # cfg['ro_gain'] = 2000
                print(cfg)
                # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
            
                qspec_ge=Qubit_spec_with_sep_drive.PulseProbeSpectroscopyProgram(soccfg, cfg)
                expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
                
            
                # print(config)
                fig, axes = plt.subplots(2,1,figsize=(12,6))
                plt.suptitle(r'qubit spec, drive freq %.1f MHz, transmon driving power %.1f, fluxonium driving power %.1f, phase difference %.1f'%(freq_sweep,cfg['drive_amp_trans'],cfg['drive_amp_fluxonium'],cfg['drive_phase_fluxonium']-cfg['drive_phase_trans']))
                #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
                #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
                
                amp = np.abs(avgi[0][0]+1j*avgq[0][0])
                phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
                
                axes[0].plot(expt_pts, amp,'o-', label='amp')
                axes[1].plot(expt_pts, phase,'o-', label='phase')
                plt.tight_layout()
                # plt.axvline(qubit_cfg["f_ge"]);
                
                fmax = expt_pts[np.argmax( np.abs(avgi[0][0]+1j*avgq[0][0]))]
                QA= np.column_stack([expt_pts,amp,phase])
                
                QD=np.column_stack([QD,phase])
                QE=np.column_stack([QE,amp])
                # plt.axvline(fmax);
                # print(fmax)
                
                
                def func(x, *p):
                    x0, sigma, bg, amp = p
                    return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
                
                
                # if amp.mean() < 0.5*(amp.max() + amp.min()):
                #     x0 = [expt_pts[amp.argmax()], 0.1*10, amp.mean(), amp.max()-amp.min()]
                # else:
                #     x0 = [expt_pts[amp.argmin()], 0.1*10, amp.mean(), -amp.max()+amp.min()]   
                # pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
                # axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
                # print(pres)
                # axes[0].legend()
                
                # if phase.mean() < 0.5*(phase.max() + phase.min()):
                #     x0 = [expt_pts[phase.argmax()], 0.1*10, phase.mean(), phase.max()-phase.min()]     
                # else:
                #     x0 = [expt_pts[phase.argmin()], 0.1*10, phase.mean(), -phase.max()+phase.min()]      
                
                # pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
                # axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
                # #axes[1].set_xlim(3080,3105)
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

            if len(phase_sweep_list)>1:
                Z=QD[:,1:len(phase_sweep_list)+1]  
                Z2=QE[:,1:len(phase_sweep_list)+1]  
                X1=phase_sweep_list
              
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
                plt.title('Drive frequency %.1f'%(freq_sweep))
                plt.subplot(211) 
                plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
                plt.colorbar()
                plt.ylabel('Qubit Freqeuncy (MHz)')
                # plt.xlabel('time (hour)')
                # plt.xlabel('dc offset')
                
                plt.subplot(212)
                    
                plt.pcolormesh(X,Y,Z2)
                plt.colorbar()
                plt.ylabel('Qubit Freqeuncy (MHz)')
                # plt.xlabel('time (hour)')
                plt.xlabel('Phase difference')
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

# if len(freq_sweep_list)>1:
#     Z=QD[:,1:len(freq_sweep_list)+1]  
#     Z2=QE[:,1:len(freq_sweep_list)+1]  
#     X1=freq_sweep_list
  
#     X=X1
#     Y=expt_pts
#     X,Y = np.meshgrid(X,Y)
  
#     avrag1=np.mean(Z,axis=0)
#     avrag2=np.mean(Z2,axis=0)

#     Xw,Yw = np.meshgrid(avrag1,expt_pts)
#     Z=Z-Xw
#     Xw,Yw = np.meshgrid(avrag2,expt_pts)
#     Z2=Z2-Xw

#     plt.figure(figsize=(13,7))
#     plt.subplot(211) 
#     plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
#     plt.colorbar()
#     plt.ylabel('Freqeuncy')
#     # plt.xlabel('time (hour)')
#     # plt.xlabel('dc offset')
    
#     plt.subplot(212)
        
#     plt.pcolormesh(X,Y,Z2)
#     plt.colorbar()
#     plt.ylabel('Freqeuncy (MHz)')
#     # plt.xlabel('time (hour)')
#     plt.xlabel('Drive frequency (MHz)')
#     date = time.localtime()
#     fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
#     fdir = os.path.split(fn)[0]
#     if not os.path.isdir(fdir):
#         os.makedirs(fdir)
#     kwargs = dict()
#     plt.savefig(fn, **kwargs)    
    
#     DataALL=np.column_stack([X,Y,Z,Z2])
#     fn1 = os.path.join(r'C:\_Data', 'datas/%s2Dssbc.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
#     fdir = os.path.split(fn1)[0]
#     if not os.path.isdir(fdir):
#         os.makedirs(fdir)
#     kwargs = dict()
#     np.savetxt(fn1, DataALL)
    
# if len(driving_amp_list)>1:
#     Z=QD[:,1:len(driving_amp_list)+1]  
#     Z2=QE[:,1:len(driving_amp_list)+1]  
#     X1=driving_amp_list
  
#     X=X1
#     Y=expt_pts
#     X,Y = np.meshgrid(X,Y)
  
#     avrag1=np.mean(Z,axis=0)
#     avrag2=np.mean(Z2,axis=0)

#     Xw,Yw = np.meshgrid(avrag1,expt_pts)
#     Z=Z-Xw
#     Xw,Yw = np.meshgrid(avrag2,expt_pts)
#     Z2=Z2-Xw

#     plt.figure(figsize=(13,7))
#     plt.subplot(211) 
#     plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
#     plt.colorbar()
#     plt.ylabel('Driving amp')
#     # plt.xlabel('time (hour)')
#     # plt.xlabel('dc offset')
    
#     plt.subplot(212)
        
#     plt.pcolormesh(X,Y,Z2)
#     plt.colorbar()
#     plt.ylabel('Freqeuncy (MHz)')
#     # plt.xlabel('time (hour)')
#     plt.xlabel('Driving amp')
#     date = time.localtime()
#     fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
#     fdir = os.path.split(fn)[0]
#     if not os.path.isdir(fdir):
#         os.makedirs(fdir)
#     kwargs = dict()
#     plt.savefig(fn, **kwargs)    
    
#     DataALL=np.column_stack([X,Y,Z,Z2])
#     fn1 = os.path.join(r'C:\_Data', 'datas/%s2Dssbc.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
#     fdir = os.path.split(fn1)[0]
#     if not os.path.isdir(fdir):
#         os.makedirs(fdir)
#     kwargs = dict()
#     np.savetxt(fn1, DataALL)
    
#%% RO photon estimation_Qubitspec
from single_qubit import Qubit_spec_with_ro_drive
# from single_qubit import SSR
def func(x, *p):
    x0, sigma, bg, amp = p
    return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))


# qubit_freqs = []
# cav_sweep_list = np.linspace(0,2000,5)
cav_sweep_list = np.linspace(0,2000,5)
# cav_sweep_list = np.linspace(0,3000,1)


# readout_cfg['ro_gain'] = 8000
cancel_ro_photon_list = [False]
ro_cancel_phase_list = np.linspace(0,360,1)
ro_cancel_gain_list = np.linspace(500,3000,1)

npts = 200

# ro_sweep_list = np.linspace(47.246,48.081,10)
# slopes = []
# for ro_sweep in ro_sweep_list:
    # readout_cfg['f_res'] = ro_sweep
    # qubit_freqs = []
for cancel_ro_photon in cancel_ro_photon_list:
    if cancel_ro_photon == True:
        QD=np.zeros(npts)

        for ro_cancel_phase in ro_cancel_phase_list:
            ro_cancel_gain = ro_cancel_gain_list[0]
            qubit_freqs = []

            for cav_sweep in cav_sweep_list:
                   
                span = 200
                # center =6258.544
                center = 5150
                npts = npts
                   
                # qubit_cfg['sigma_selective'] =50
                expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":2,
                          "cavity_length": soccfg.us2cycles(3, gen_ch=hw_cfg["ro_ch"]),
                          "sweep_ro":int(cav_sweep),
                          "cancel_ro_photon":cancel_ro_photon,
                          "ro_cancel_phase":soccfg.deg2reg(ro_cancel_phase,gen_ch=hw_cfg['qubit_ch']),
                          "ro_cancel_gain":int(ro_cancel_gain),
                          "kappa":12.2 #MHz
                          # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
                         }
                
                cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
                
                cfg['qubit_gain'] = int(qubit_cfg['pi_gain']/7)
                # cfg['qubit_gain'] = 9000
                cfg['sigma_selective'] = cfg['sigma']*7
                cfg['relax_delay'] = 5 #us
                cfg['cavity_length'] = soccfg.us2cycles(0.2, gen_ch=hw_cfg["ro_ch"]) + 4 * cfg['sigma_selective'] + 4
                cfg['ro_phase'] = 0
                # cfg['ro_gain'] = 2000
                print(cfg)
                # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
                
                qspec_ge_photon=Qubit_spec_with_ro_drive.ROphoton(soccfg, cfg)
                expt_pts, avgi, avgq = qspec_ge_photon.acquire(soc,load_pulses=True,progress=True)
                
                
                # print(config)
                fig, axes = plt.subplots(2,1,)#figsize=(13,13))
                plt.suptitle('qubit spectroscopy, cancelation gain %.1f, phase %.1f'%(ro_cancel_gain,ro_cancel_phase))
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
                QD = np.column_stack([QD,amp])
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
                # qubit_freqs.append(pres[0])
                
                if phase.mean() < 0.5*(phase.max() + phase.min()):
                    x0 = [expt_pts[phase.argmax()], 0.1*10, phase.mean(), phase.max()-phase.min()]     
                else:
                    x0 = [expt_pts[phase.argmin()], 0.1*10, phase.mean(), -phase.max()+phase.min()]      
                
                pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
                axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.3f} MHz'.format(pres[0]))
                #axes[1].set_xlim(3080,3105)
                # print(pres)
                axes[1].legend()
                qubit_freqs.append(pres[0])
                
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
            
            if len(cav_sweep_list)>1:
                plt.figure()
                plt.title('With cancelation drive, cancelation gain %.1f, phase %.1f'%(ro_cancel_gain,ro_cancel_phase))
                plt.xlabel('Power of Cavity pulse')
                # plt.ylabel('Qubit frequency shift (MHz)')
                
                plt.ylabel('nbar')
                # chi = 0.71
                chi = 2.5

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
            
        if len(cav_sweep_list) == 1 and len(ro_cancel_phase_list) > 1:
            QD=QD[:,1:len(ro_cancel_phase_list)+1]
            Z = QD
            X=ro_cancel_phase_list
            Y=expt_pts
            X,Y = np.meshgrid(X,Y)
          

            
            avrag1=np.mean(Z,axis=0)
            # avrag2=np.mean(Z2,axis=0)

            Xw,Yw = np.meshgrid(avrag1,expt_pts)
            Z=Z-Xw
            # Xw,Yw = np.meshgrid(avrag2,expt_pts)
            # Z2=Z2-Xw

            plt.figure(figsize=(13,7))
            # plt.subplot(211) 
            plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
            plt.colorbar()
            plt.ylabel('Freqeuncy')
            # plt.xlabel('time (hour)')
            # plt.xlabel('dc offset')
            
            # plt.subplot(212)
                
            # plt.pcolormesh(X,Y,Z2)
            plt.colorbar()
            plt.ylabel('Freqeuncy (MHz)')
            # # plt.xlabel('time (hour)')
            plt.xlabel('canceling phase')
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)    
            
            DataALL=np.column_stack([X,Y,Z])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s2Dssbc.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, DataALL)
            
            
    else:
        qubit_freqs = []
        for cav_sweep in cav_sweep_list:
               
            span = 200
            # center =6258.544
            center = 5150
            npts = 300
               
            # qubit_cfg['sigma_selective'] =50
            expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,"rounds":2,
                      "cavity_length": soccfg.us2cycles(8, gen_ch=hw_cfg["ro_ch"]),
                      "sweep_ro":int(cav_sweep),
                      "cancel_ro_photon":False,
                      "kappa": 12.2 #MHz
                      # "ro_cancel_phase":ro_cancel_phase,
                      # "ro_cancel_gain":ro_cancel_gain
                      # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
                     }
            
            cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            
            cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//7)
            # cfg['qubit_gain'] = 9000
            cfg['sigma_selective'] = cfg['sigma']*7
            cfg['relax_delay'] = 5 #us
            cfg['cavity_length'] = soccfg.us2cycles(0.2, gen_ch=hw_cfg["ro_ch"]) + 4 * cfg['sigma_selective'] + 4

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
        plt.title('No cancelation drive')
        plt.xlabel('Power of Cavity pulse')
        # plt.ylabel('Qubit frequency shift (MHz)')
        
        plt.ylabel('nbar')
        # chi = 0.71
        chi = 2.5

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


#%% RO photon estimation_Qubitspec_starting from g or e
from single_qubit import Qubit_spec_with_ro_drive
# from single_qubit import SSR
def func(x, *p):
    x0, sigma, bg, amp = p
    return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))


# qubit_freqs = []
# cav_sweep_list = np.linspace(0,2000,5)
# cav_sweep_list = np.linspace(4000,7000,1)
# cav_sweep_list = np.linspace(0,10000,11)
cav_sweep_list = np.linspace(8000,10000,1)



# readout_cfg['ro_gain'] = 8000
prepulse_list = [True]
ro_cancel_phase_list = np.linspace(5,350,1)
# ro_cancel_gain_list = np.linspace(5000,4500,1)
# ro_cancel_gain_list = np.linspace(0,11/32*10000,11)
ro_cancel_gain_list = np.linspace(11/32*10000,11/32*10000,1)


npts = 200

# ro_sweep_list = np.linspace(47.246,48.081,10)
# slopes = []
# for ro_sweep in ro_sweep_list:
    # readout_cfg['f_res'] = ro_sweep
    # qubit_freqs = []
for prepulse in prepulse_list:
    QD=np.zeros(npts)

    for ro_cancel_phase in ro_cancel_phase_list:
        ro_cancel_gain = ro_cancel_gain_list[0]
        qubit_freqs = []

        for cav_sweep in cav_sweep_list:
               
            span = 200
            # center =6258.544
            center = 5145
            npts = npts
               
            # qubit_cfg['sigma_selective'] =50
            expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":2,
                      "cavity_length": soccfg.us2cycles(4, gen_ch=hw_cfg["ro_ch"]),
                      "sweep_ro":int(cav_sweep),
                      "cancel_ro_photon":True,
                      "ro_cancel_phase":soccfg.deg2reg(ro_cancel_phase,gen_ch=hw_cfg['qubit_ch']),
                      "ro_cancel_gain":int(ro_cancel_gain),
                      "prePulse_ge": prepulse,
                      "kappa":12 #MHz
                      # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
                     }
            
            cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            
            cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//5)
            # cfg['qubit_gain'] = 9000
            cfg['sigma_selective'] = cfg['sigma']*5
            
            cfg['cavity_length'] = soccfg.us2cycles(0.2, gen_ch=hw_cfg["ro_ch"]) + cfg['sigma_selective'] * 4 + 4
            if prepulse == False:
                cfg['relax_delay'] = 5 #us
            else:
                cfg['relax_delay'] = 50 #us

            cfg['ro_phase'] = 0
            # cfg['ro_gain'] = 2000
            print(cfg)
            # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
            
            qspec_ge_photon=Qubit_spec_with_ro_drive.ROphoton(soccfg, cfg, prePulse_ge=prepulse)
            expt_pts, avgi, avgq = qspec_ge_photon.acquire(soc,load_pulses=True,progress=True)
            
            
            # print(config)
            fig, axes = plt.subplots(2,1,)#figsize=(13,13))
            plt.suptitle('qubit spectroscopy, cancelation gain %.1f, phase %.1f'%(ro_cancel_gain,ro_cancel_phase))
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
            QD = np.column_stack([QD,amp])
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
            # qubit_freqs.append(pres[0])
            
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
        
        if len(cav_sweep_list)>1:
            plt.figure()
            plt.title('With cancelation drive, cancelation gain %.1f, phase %.1f'%(ro_cancel_gain,ro_cancel_phase))
            plt.xlabel('Power of Cavity pulse')
            # plt.ylabel('Qubit frequency shift (MHz)')
            
            plt.ylabel('nbar')
            chi = 2.01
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
        
    if len(cav_sweep_list) == 1 and len(ro_cancel_phase_list) > 1:
        QD=QD[:,1:len(ro_cancel_phase_list)+1]
        Z = QD
        X=ro_cancel_phase_list
        Y=expt_pts
        X,Y = np.meshgrid(X,Y)
      

        
        avrag1=np.mean(Z,axis=0)
        # avrag2=np.mean(Z2,axis=0)

        Xw,Yw = np.meshgrid(avrag1,expt_pts)
        Z=Z-Xw
        # Xw,Yw = np.meshgrid(avrag2,expt_pts)
        # Z2=Z2-Xw

        plt.figure(figsize=(13,7))
        if prepulse == True:
            plt.title('Qubit in |e>')
        else:
            plt.title('Qubit in |g>')

        # plt.subplot(211) 
        plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
        plt.colorbar()
        plt.ylabel('Freqeuncy')
        # plt.xlabel('time (hour)')
        # plt.xlabel('dc offset')
        
        # plt.subplot(212)
            
        # plt.pcolormesh(X,Y,Z2)
        plt.colorbar()
        plt.ylabel('Freqeuncy (MHz)')
        # # plt.xlabel('time (hour)')
        plt.xlabel('canceling phase')
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)    
        
        DataALL=np.column_stack([X,Y,Z])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s2Dssbc.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, DataALL)
            
            
#%% RO photon estimation_Qubitspec_starting from g or e 2D sweep
from single_qubit import Qubit_spec_with_ro_drive
# from single_qubit import SSR
def func(x, *p):
    x0, sigma, bg, amp = p
    return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))


# qubit_freqs = []
# cav_sweep_list = np.linspace(0,2000,5)
# cav_sweep_list = np.linspace(4000,7000,1)
# cav_sweep_list = np.linspace(0,10000,11)
cav_sweep = 32000
# cav_sweep = 0

qubit_ini_freq = 5224.8
chi = 2.5


# readout_cfg['ro_gain'] = 8000
prepulse_list = [False,True]
ro_cancel_I_list = np.linspace(-8000,-1000,71)
# ro_cancel_I_list = np.linspace(0,5000,1)

# ro_cancel_gain_list = np.linspace(5000,4500,1)
# ro_cancel_gain_list = np.linspace(0,11/32*10000,11)
ro_cancel_Q_list = np.linspace(-21000,-14000,71)
# ro_cancel_Q_list = np.linspace(0,-10000,1)

# qubit_freqs_list = np.zeros((len(ro_cancel_I_list), len(ro_cancel_Q_list)))
# n_avg_list = np.zeros((len(ro_cancel_I_list), len(ro_cancel_Q_list)))

npts = 180

# ro_sweep_list = np.linspace(47.246,48.081,10)
# slopes = []
# for ro_sweep in ro_sweep_list:
    # readout_cfg['f_res'] = ro_sweep
    # qubit_freqs = []
for prepulse in prepulse_list:
    qubit_freqs_list = np.zeros((len(ro_cancel_I_list), len(ro_cancel_Q_list)))
    n_avg_list = np.zeros((len(ro_cancel_I_list), len(ro_cancel_Q_list)))
    
    for j in range(len(ro_cancel_Q_list)):
        for i in range(len(ro_cancel_I_list)):
            ro_cancel_gain = np.sqrt(ro_cancel_I_list[i]**2 + ro_cancel_Q_list[j]**2)
            ro_cancel_phase = np.angle(ro_cancel_I_list[i]+1j*ro_cancel_Q_list[j]) * 180 / np.pi
            
            if ro_cancel_gain > 32000:
                continue
                   
            span = 300
            # center =6258.544
            center = 5100
            npts = npts
               
            # qubit_cfg['sigma_selective'] =50
            expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":2,
                      "cavity_length": soccfg.us2cycles(4, gen_ch=hw_cfg["ro_ch"]),
                      "sweep_ro":int(cav_sweep),
                      "cancel_ro_photon":True,
                      "ro_cancel_phase":soccfg.deg2reg(ro_cancel_phase,gen_ch=hw_cfg['qubit_ch']),
                      "ro_cancel_gain":int(ro_cancel_gain),
                      "prePulse_ge": prepulse,
                      "kappa":12.2 #MHz
                      # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
                     }
            
            cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            
            cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//2)
            # cfg['qubit_gain'] = 9000
            cfg['sigma_selective'] = cfg['sigma']*2
            
            cfg['cavity_length'] = soccfg.us2cycles(0.2, gen_ch=hw_cfg["ro_ch"]) + cfg['sigma_selective'] * 4 + 10
            if prepulse == False:
                cfg['relax_delay'] = 5 #us
            else:
                cfg['relax_delay'] = 50 #us
    
            cfg['ro_phase'] = 0
            # cfg['ro_gain'] = 2000
            print(cfg)
            # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
            
            qspec_ge_photon=Qubit_spec_with_ro_drive.ROphoton(soccfg, cfg, prePulse_ge=prepulse)
            expt_pts, avgi, avgq = qspec_ge_photon.acquire(soc,load_pulses=True,progress=True)
            
            
            # print(config)
            fig, axes = plt.subplots(2,1,)#figsize=(13,13))
            plt.suptitle('qubit spectroscopy, cancelation I %.1f, Q %.1f'%(ro_cancel_I_list[i],ro_cancel_Q_list[j]))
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
            # QD = np.column_stack([QD,amp])
            # plt.axvline(qubit_cfg["f_ge"]);
            
            fmax = expt_pts[np.argmax(np.abs(avgi[0][0]+1j*avgq[0][0]))]
            # plt.axvline(fmax);
            # print(fmax)
        
            
            if amp.mean() < 0.5*(amp.max() + amp.min()):
                x0 = [expt_pts[amp.argmax()], 0.1*10, amp.mean(), amp.max()-amp.min()]
            else:
                x0 = [expt_pts[amp.argmin()], 0.1*10, amp.mean(), -amp.max()+amp.min()]   
            try:
                pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
                axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.3f} MHz,cav_amp = {:.1f}'.format(pres[0],cav_sweep))
                # print(pres)
                axes[0].legend()
                qubit_freqs_list[i][j] = pres[0]
                n_avg_list[i][j] = (-pres[0] + qubit_ini_freq)/chi
                
            except RuntimeError:
                print("Fit failed, returning initial guess.")
                qubit_freqs_list[i][j] = x0[0]
                n_avg_list[i][j] = (-x0[0] + qubit_ini_freq)/chi

            
            if phase.mean() < 0.5*(phase.max() + phase.min()):
                x0 = [expt_pts[phase.argmax()], 0.1*10, phase.mean(), phase.max()-phase.min()]     
            else:
                x0 = [expt_pts[phase.argmin()], 0.1*10, phase.mean(), -phase.max()+phase.min()]      
            
            try:
                pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
                axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.3f} MHz'.format(pres[0]))
                #axes[1].set_xlim(3080,3105)
                # print(pres)
                axes[1].legend()
                
            except RuntimeError:
                print("Fit failed")
            # qubit_freqs.append(pres[0])
            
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
        # time.sleep(1)
        
        
    if len(ro_cancel_Q_list) > 1 and len(ro_cancel_I_list) > 1:
        X,Y = np.meshgrid(ro_cancel_I_list,ro_cancel_Q_list)
        qubit_freqs_list = qubit_freqs_list.transpose()
        n_avg_list = n_avg_list.transpose()
        
        plt.figure(figsize=(13,7))
        if prepulse == True:
            plt.title('Qubit in |e>')
        else:
            plt.title('Qubit in |g>')
        
        plt.title('Photon number, ro gain %.1f, proxy gain %.1f'%(readout_cfg['ro_gain'],cav_sweep))
        plt.pcolormesh(X,Y,n_avg_list,vmax=20,vmin=0)
        plt.colorbar()
        
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.xlabel('Drive tone I')
        plt.ylabel('Drive tone Q')
        plt.legend()
        plt.show()
        # plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_Photon_number_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([X,Y,qubit_freqs_list,n_avg_list])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_Photon_number_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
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

cav_sweep_list = np.linspace(0,3000,2)
# ro_sweep_list = np.linspace(47.246,48.081,10)
# ro_sweep_list = np.linspace(46.244,47.144,20)
ro_sweep_list = np.linspace(45.5,50.1,51)
slopes = []
for ro_sweep in ro_sweep_list:
    readout_cfg['f_res'] = ro_sweep
    qubit_freqs = []
    set_thres = True

    expt_cfg={
    "reps":10000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
    
           }
    

    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['relax_delay'] = 400
    if set_thres:
        config["ro_phase"] = 0
    print(config)
    ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True)
    di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)

    

    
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
           
        span = 40
        # center =6258.544
        center = 5225
        npts = 400
           
        # qubit_cfg['sigma_selective'] =50
        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,"rounds":2,
                  "cavity_length": soccfg.us2cycles(6, gen_ch=hw_cfg["ro_ch"]),
                  "sweep_ro":int(cav_sweep)
                  # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//40)
        # cfg['qubit_gain'] = 9000
        cfg['sigma_selective'] = cfg['sigma']*40
        cfg['relax_delay'] = 5 #us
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
    chi = 4.7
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

cav_sweep_list = np.linspace(3000,5000,1)
# times = np.linspace(0,600,121)
part1 = np.arange(0,5,0.5)
part2 = np.arange(5,20,1)
part3 = np.arange(20,120,4)
times = np.concatenate((part1,part2,part3))

expt_cfg={"reps": 4000,
    "relax_delay":600,
    "cav_length": soccfg.us2cycles(3, gen_ch=hw_cfg["ro_ch"]),
    "sweep_ro":0,
    "cancel_ro_photon":True,
    "ro_cancel_phase":soccfg.deg2reg(180,gen_ch=hw_cfg['qubit_ch']),
    # "ro_cancel_gain":int(16000)
    "ro_cancel_gain":int(3000*1.25)
    
    }
cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        

for cav_sweep in cav_sweep_list:
    # set_thres = True

    # expt_cfg={
    # "reps":3000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
    
    #        }
    

    # config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['relax_delay'] = 800
    # if set_thres:
    #     config["ro_phase"] = 0
    # print(config)
    # ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True)
    # di0, dq0, di1, dq1 = ssp.acquire(soc, load_pulses=True,progress=True)

    

    
    # fid, threshold, angle, g_rotate, e_rotate = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0)),
    #                                     title = None)
    #                                     # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
    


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
        
        avgi, avgq = t1p.acquire(soc, load_pulses=True)
        
        # phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
        # amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
        T1amps.append(proj) 
        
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

#%% RO photon estimation_T2_frequency_shift_during_RO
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
cav_sweep_list = np.linspace(0,3000,11)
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

    expt_cfg={"start": 0.01, "step": 0.15,#+3600000/(cfg['sweep_ro']+200)**3,
              "phase_step": soccfg.deg2reg(8*360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":100,
              "reps": 1, 
              "rounds":4000,
              # "cavity_length": soccfg.us2cycles(cfg["start"]+4, gen_ch=hw_cfg["ro_ch"]),
               "cav_length": soccfg.us2cycles((0.15)*100+3, gen_ch=hw_cfg["ro_ch"]),
              "sweep_ro":int(cav_sweep),
              "cancel_ro_photon":True,
              "ro_cancel_phase":soccfg.deg2reg(200,gen_ch=hw_cfg['qubit_ch']),
              # "ro_cancel_gain":int(16000)
              "ro_cancel_gain":int(cav_sweep*1.25)
              
           }
    # detuning = (8)/((0.01+3600000/(cfg['sweep_ro']+200)**3)*100)
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['f_ge'] = qubit_freqs[-1]
    # qubit_cfg['f_ge'] = config['f_ge']
    
    print(config)
    
    t2p=T2Ramsey_with_RO_drive.RamseyProgram_with_RO_drive(soccfg, config)
    # pulse_obj = PulseSequences.PulseSequences(t2p)
    # pulse_obj.plotPulsesGain("T2 Ramsey with cavity drive pulse sequences")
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
    
    # double_freq = np.average(abs(t2_fit(result.params, xs, ys))) > 0.1 
    double_freq = False

    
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
chi = 0.71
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
    di0, dq0, di1, dq1 = ssp.acquire(soc, load_pulses=True,progress=True)

    

    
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
            expt_pts, avgi, avgq = qspec_ge_photon.acquire(soc,load_pulses=True,progress=True)
            
            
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
from single_qubit import T2E_with_RO_drive_V2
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

cav_sweep_list = np.linspace(100,1000,4)

# ro_sweep_list = np.linspace(45.14,49.87,21)
# ro_sweep_list = np.linspace(41,53,101)

    
# ro_sweep_list = np.linspace(46.332,47.144,20)

slopes = []
ssr = False
qubit_spec = False
for ro_sweep in ro_sweep_list:
    qubit_T2E = []
    readout_cfg['f_res'] = ro_sweep
    qubit_freqs = []
    
    if ssr:
        set_thres = True
    
        expt_cfg={
        "reps":5000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
        
               }
        
    
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        config['relax_delay'] = 300
        if set_thres:
            config["ro_phase"] = 0
        print(config)
        ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True)
        di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)
    
        
    
        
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
            center = 5235
            npts = 200
               
            # qubit_cfg['sigma_selective'] =50
            expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,"rounds":2,
                      "cavity_length": soccfg.us2cycles(6, gen_ch=hw_cfg["ro_ch"]),
                      "sweep_ro":int(cav_sweep)
                      # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
                     }
            
            cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            
            cfg['qubit_gain'] = int(qubit_cfg['pi_gain']//40)
            # cfg['qubit_gain'] = 9000
            cfg['sigma_selective'] = cfg['sigma']*40
            cfg['relax_delay'] = 5 #us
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
        # expt_cfg={"start": 0, "step": 0.003+600000/(cav_sweep/2.5+200)**3,
        expt_cfg={"start": 0, "step": 0.3,
                  "phase_step": soccfg.deg2reg(6*360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
                  'N_echo': 1,
                 "expts":100,
                  "reps": 1, 
                  "rounds":2000,
                  # "cavity_length": soccfg.us2cycles(cfg["start"]+4, gen_ch=hw_cfg["ro_ch"]),
                  # "cav_length": soccfg.us2cycles((0.006+1200000/(cav_sweep/2.5+200)**3)*100+2, gen_ch=hw_cfg["ro_ch"]),
                  "cav_length": soccfg.us2cycles(0.3*100+2, gen_ch=hw_cfg["ro_ch"]),

                  "sweep_ro":int(cav_sweep)
               }
        # detuning = (8)/((0.01+3600000/(cfg['sweep_ro']+200)**3)*100)
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        # config['f_ge'] = qubit_freqs[-1]
        # qubit_cfg['f_ge'] = config['f_ge']
        config['relax_delay'] = 300
        
        print(config)
        
        t2p=T2E_with_RO_drive_V2.T2E_with_RO_drive(soccfg, config)
        if plot_seq:           
            pulse_obj = PulseSequences.PulseSequences(t2p)
            pulse_obj.plotPulsesGain("T2 Echo with cavity drive pulse sequences")
        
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
        # xs = np.concatenate([np.array([0]), cav_sweep_list])
        # qubit_T2E_p = np.concatenate([np.array([5.78]), np.array(qubit_T2E)])
        xs = np.array(cav_sweep_list)
        qubit_T2E_p = np.array(qubit_T2E)
        Gamma = 1/qubit_T2E_p# - 1/(2 * 60)
        kappa = 3.29    
        cav_freq_g = 49.87
        cav_freq_e = 45.14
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

#%% RO photon estimation with T2 Ramsey after RO
from single_qubit import T2Ramsey_after_RO_drive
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
    # exp = np.exp(-(x / params['tau'].value))
    est = params['ofs'].value + params['amp'].value * sine
    return data - est
#
# readout_cfg['f_res'] = 48.77

cav_sweep_list = np.linspace(0,1200,5)
phis = []
chi = 2.5*2*np.pi
prepulse_ge = False
cancel_ro_photon = False

# ro_sweep_list = np.linspace(45.14,49.87,21)
# ro_sweep_list = np.linspace(41,53,101)

    
# ro_sweep_list = np.linspace(46.332,47.144,20)

slopes = []
qubit_T2E = []
# readout_cfg['f_res'] = ro_sweep
qubit_freqs = []
  
for cav_sweep in cav_sweep_list:
    '''T2E'''
    # expt_cfg={"start": 0, "step": 0.003+600000/(cav_sweep/2.5+200)**3,
    expt_cfg={"start": 0, "step": 0.3,
              "phase_step": soccfg.deg2reg(360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
              'N_echo': 1,
             "expts":100,
              "reps": 1,
              "rounds":2000,
              "prepulse_ge": prepulse_ge,
              # "cavity_length": soccfg.us2cycles(cfg["start"]+4, gen_ch=hw_cfg["ro_ch"]),
              # "cav_length": soccfg.us2cycles((0.006+1200000/(cav_sweep/2.5+200)**3)*100+2, gen_ch=hw_cfg["ro_ch"]),
              "cav_length": 2000//20, # cleck ticks
              "duration_time": soccfg.us2cycles(0.05, gen_ch=hw_cfg["ro_ch"]),
              "sweep_ro":int(cav_sweep),
              "cancel_ro_photon": cancel_ro_photon,
              # "ro_cancel_phase": soccfg.deg2reg(52.3,gen_ch=config['qubit_ch']),
              "ro_cancel_phase": soccfg.deg2reg(54.42,gen_ch=config['qubit_ch']),
              "ro_cancel_gain": int(cav_sweep/32000*7717),
              "kappa":12.2 #MHz
              # "ro_cancel_gain": int(cav_sweep*7191/32000)
           }
    # detuning = (8)/((0.01+3600000/(cfg['sweep_ro']+200)**3)*100)
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['f_ge'] = qubit_freqs[-1]
    # qubit_cfg['f_ge'] = config['f_ge']
    config['relax_delay'] = 30
    
    print(config)
    
    t2p=T2Ramsey_after_RO_drive.RamseyProgram_with_RO_drive(soccfg, config)
    
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
    phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
    amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))  
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    
    ys=proj
    expt_pts=[0 + ii*soccfg.reg2deg(expt_cfg["phase_step"]) for ii in range(expt_cfg["expts"])]
    # xs = [soccfg.cycles2us(ii) for ii in expt_pts]
    # xs=np.array(xs) * (2 * config['N_echo'])
    xs = np.array(expt_pts)
    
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
    # params.add('tau', value=xs[-1], min=0.01, max=2e5)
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
        fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='df=%.03f kHz, cavity drive=%.03f'%( result.params['freq'].value*1e3, cav_sweep))
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()
        
    phis.append(result.params['phi0'].value)
    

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
    
phis = np.array(phis)
from scipy import stats
slope, intercept, r_value, p_value, std_err = stats.linregress(cav_sweep_list**2/1e6, phis-phis[0])

# Print the results
print(f"Slope: {slope}")
print(f"Intercept: {intercept}")
print(f"R-squared: {r_value**2}")

# Plot the data and the linear fit
plt.scatter(cav_sweep_list**2/1e6, phis-phis[0], color='blue', label='Data')
plt.plot(cav_sweep_list**2/1e6, slope*cav_sweep_list**2/1e6 + intercept, color='red', label=f'Fit: y = {slope:.4f}x + {intercept:.4f}')
plt.xlabel('Cavity power (*10^6)')
plt.ylabel('Phase difference')
plt.legend()
plt.show()

date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_avg_photon_linear_fit_%s.png'%(time.strftime('%Y%m%d/%H%M%S', date),cav_sweep))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

print('n_avg slope (*10^-6):', slope/soccfg.cycles2us(config["duration_time"], gen_ch=hw_cfg["ro_ch"])/chi)


#%% RO photon estimation with T2 Ramsey after RO 2D sweep
from single_qubit import T2Ramsey_after_RO_drive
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
    # exp = np.exp(-(x / params['tau'].value))
    est = params['ofs'].value + params['amp'].value * sine
    return data - est
#
# readout_cfg['f_res'] = 48.77

I_canceling_list = np.linspace(-8000,-4000,51)
Q_canceling_list = np.linspace(-20500,-16500,51)

# I_canceling_list = np.linspace(-6200,-4700,31)
# Q_canceling_list = np.linspace(-17500,-19000,31)

# I_canceling_list = np.linspace(-5148,-3500,1)
# Q_canceling_list = np.linspace(-18130,-17000,1)

phis = []
# chi = 0.71*2*np.pi
chi = 2.5*2*np.pi

prepulse_ge_list = [False]
cancel_ro_photon = True
fix_ro = 32000
photon_inject_length = 100 # clock ticks

# ro_sweep_list = np.linspace(45.14,49.87,21)
# ro_sweep_list = np.linspace(41,53,101)

    
# ro_sweep_list = np.linspace(46.332,47.144,20)

# slopes = []
# qubit_T2E = []
# # readout_cfg['f_res'] = ro_sweep
# qubit_freqs = []
# phi0s = []
# phi = np.zeros((len(I_canceling_list), len(Q_canceling_list)))
# n_avg_list = np.zeros((len(I_canceling_list), len(Q_canceling_list)))

for prepulse_ge in prepulse_ge_list:
    slopes = []
    qubit_T2E = []
    # readout_cfg['f_res'] = ro_sweep
    qubit_freqs = []
    phi0s = []
    phi = np.zeros((len(I_canceling_list), len(Q_canceling_list)))
    n_avg_list = np.zeros((len(I_canceling_list), len(Q_canceling_list)))
    for j in range(len(Q_canceling_list)):
        expt_cfg={"start": 0, "step": 0.3,
                  "phase_step": soccfg.deg2reg(360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
                  'N_echo': 1,
                 "expts":100,
                  "reps": 1000,
                  "rounds":1,
                  "prepulse_ge": prepulse_ge,
                  # "cavity_length": soccfg.us2cycles(cfg["start"]+4, gen_ch=hw_cfg["ro_ch"]),
                  # "cav_length": soccfg.us2cycles((0.006+1200000/(cav_sweep/2.5+200)**3)*100+2, gen_ch=hw_cfg["ro_ch"]),
                  "cav_length": photon_inject_length, # clock ticks
                  "duration_time": soccfg.us2cycles(0.02, gen_ch=hw_cfg["ro_ch"]),
                  "sweep_ro":int(0),
                  "cancel_ro_photon": False,
                  # "ro_cancel_phase": soccfg.deg2reg(52.3,gen_ch=config['qubit_ch']),
                  "ro_cancel_phase": soccfg.deg2reg(0,gen_ch=config['qubit_ch']),
                  "ro_cancel_gain": int(0),
                  "kappa":12.2 #MHz
                  # "ro_cancel_gain": int(cav_sweep*7191/32000)
               }
        # detuning = (8)/((0.01+3600000/(cfg['sweep_ro']+200)**3)*100)
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        # config['f_ge'] = qubit_freqs[-1]
        # qubit_cfg['f_ge'] = config['f_ge']
        config['relax_delay'] = 30
        
        print(config)
        
        t2p=T2Ramsey_after_RO_drive.RamseyProgram_with_RO_drive(soccfg, config)
        
        x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
        phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
        amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))  
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
        ys=proj
        expt_pts=[0 + ii*soccfg.reg2deg(expt_cfg["phase_step"]) for ii in range(expt_cfg["expts"])]
        xs = np.array(expt_pts)
        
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
        # params.add('tau', value=xs[-1], min=0.01, max=2e5)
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
            fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Calibration, df=%.03f kHz, phase %.1f'%(result.params['freq'].value*1e3, result.params['phi0'].value-2*np.pi))
            fig.axes[0].legend()
            fig.axes[0].set_ylabel('Intensity [AU]')
            fig.axes[0].set_xlabel('Time [us]')
            fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
            fig.canvas.draw()
            
        phi0s.append(result.params['phi0'].value-2*np.pi)
        
    
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_calibration_T2.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([xs,amp, phase,proj])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_calibration_T2.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
    
        for i in range(len(I_canceling_list)):
            can_gain = int(np.sqrt(I_canceling_list[i]**2+Q_canceling_list[j]**2))
            can_phase = np.angle(I_canceling_list[i]+Q_canceling_list[j]*1j)/np.pi*180
            expt_cfg={"start": 0, "step": 0.3,
                      "phase_step": soccfg.deg2reg(360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
                      'N_echo': 1,
                     "expts":100,
                      "reps": 1000,
                      "rounds":1,
                      "prepulse_ge": prepulse_ge,
                      # "cavity_length": soccfg.us2cycles(cfg["start"]+4, gen_ch=hw_cfg["ro_ch"]),
                      # "cav_length": soccfg.us2cycles((0.006+1200000/(cav_sweep/2.5+200)**3)*100+2, gen_ch=hw_cfg["ro_ch"]),
                      "cav_length": photon_inject_length, # cleck ticks
                      "duration_time": soccfg.us2cycles(0.02, gen_ch=hw_cfg["ro_ch"]),
                      "sweep_ro":int(fix_ro),
                      "cancel_ro_photon": cancel_ro_photon,
                      # "ro_cancel_phase": soccfg.deg2reg(52.3,gen_ch=config['qubit_ch']),
                      "ro_cancel_phase": soccfg.deg2reg(can_phase,gen_ch=config['qubit_ch']),
                      "ro_cancel_gain": int(can_gain),
                      "kappa":12.2 #MHz
                      # "ro_cancel_gain": int(cav_sweep*7191/32000)
                   }
            # detuning = (8)/((0.01+3600000/(cfg['sweep_ro']+200)**3)*100)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            # config['f_ge'] = qubit_freqs[-1]
            # qubit_cfg['f_ge'] = config['f_ge']
            config['relax_delay'] = 30
            
            print(config)
            
            t2p=T2Ramsey_after_RO_drive.RamseyProgram_with_RO_drive(soccfg, config)
            
            x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
            phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
            amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))  
            vproj = (e_average - g_average)/np.abs(e_average - g_average)
            proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
            proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
            
            ys=proj
            expt_pts=[0 + ii*soccfg.reg2deg(expt_cfg["phase_step"]) for ii in range(expt_cfg["expts"])]
            # xs = [soccfg.cycles2us(ii) for ii in expt_pts]
            # xs=np.array(xs) * (2 * config['N_echo'])
            xs = np.array(expt_pts)
            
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
            # params.add('tau', value=xs[-1], min=0.01, max=2e5)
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
                fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='cancel phase=%.1f, cancel gain=%.1f'%(can_phase, can_gain))
                fig.axes[0].legend()
                fig.axes[0].set_ylabel('Intensity [AU]')
                fig.axes[0].set_xlabel('Time [us]')
                fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
                fig.canvas.draw()
                
            if result.params['phi0'].value > phi0s[-1] + np.pi*2:
                phi[i][j] = result.params['phi0'].value - phi0s[-1] - np.pi*2
                n_avg_list[i][j] = (result.params['phi0'].value - phi0s[-1] - np.pi*2)/soccfg.cycles2us(config["duration_time"], gen_ch=hw_cfg["ro_ch"])/chi
            
            else:
                phi[i][j] = result.params['phi0'].value - phi0s[-1]
                n_avg_list[i][j] = (result.params['phi0'].value - phi0s[-1])/soccfg.cycles2us(config["duration_time"], gen_ch=hw_cfg["ro_ch"])/chi
        
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_T2_phase.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            QA = np.concatenate([xs,amp, phase,proj])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2_phase.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)
            plt.close('all')
        
    plt.figure()
    X,Y = np.meshgrid(I_canceling_list,Q_canceling_list)
    phi = phi.transpose()
    n_avg_list = n_avg_list.transpose()
    
    
    plt.title('Photon number, ro gain %.1f, proxy gain %.1f, prepulse_ge %s'%(readout_cfg['ro_gain'],fix_ro,prepulse_ge))
    plt.pcolormesh(X,Y,n_avg_list)#,vmax=20,vmin=0)
    plt.colorbar()
    
    # plt.plot(sweep_list,F_list, label = 'fidelity')
    # plt.xlabel('pump_freq')
    # plt.ylabel('pump_power')
    plt.xlabel('Drive tone I')
    plt.ylabel('Drive tone Q')
    plt.legend()
    plt.show()
    # plt.legend()
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_Photon_number.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([X,Y,phi,n_avg_list])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_Photon_number.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)


from scipy.optimize import minimize

Z = n_avg_list
x = X[0]
y = Y[:,0]

fixed_radius = 350  
dx = x[1] - x[0]
dy = y[1] - y[0]

xy_points = np.stack([X.ravel(), Y.ravel()], axis=1)

def neg_sum_in_circle(center):
    x0, y0 = center
    dist_sq = (xy_points[:, 0] - x0)**2 + (xy_points[:, 1] - y0)**2
    inside_mask = dist_sq <= fixed_radius**2
    z_inside = Z.ravel()[inside_mask]
    return np.sum(z_inside)

# x0_init = (x[0] + x[-1]) / 2
# y0_init = (y[0] + y[-1]) / 2
x0_init = 250
y0_init = -20500

result = minimize(
    neg_sum_in_circle,
    x0=[x0_init, y0_init],
    # method='Nelder-Mead',
    # method='least_square',

    options={'xatol': 1e-3, 'fatol': 1e-3}
)

opt_center = result.x
x_opt, y_opt = opt_center
print(f"Optimized center: ({x_opt:.3f}, {y_opt:.3f}), fixed radius: {fixed_radius}")

plt.figure(figsize=(6, 5))
pc = plt.pcolormesh(X, Y, Z, shading='auto', cmap='viridis',vmax=10,vmin=0)
plt.colorbar(pc, label='Z')

circle = plt.Circle((x_opt, y_opt), fixed_radius, color='red', fill=False, linewidth=2)
plt.gca().add_patch(circle)

plt.title("Fixed-Radius Circle Positioned to Minimize Z Sum")
plt.xlabel("I")
plt.ylabel("Q")
# plt.axis('equal')
plt.tight_layout()
plt.show()




#%% 2d Qubit spectro
if 1:#2d SSB
    from datetime import datetime
    from single_qubit import Qubit_spec   
    start_time = datetime.now()
    # span =10
    # center = 6258.544
    center = 5200
    npts = 100
    
    QD=np.zeros(npts)
    fre_list=[]
    N_VEC=np.arange(500)
    for N in N_VEC:
        print('N:',N)
        span =5
        # center = 6258.544
        # center = 3500 + N * 100
        # npts = 200
        
        # qubit_cfg['sigma_selective'] = 200 # int(qubit_cfg['sigma'])
        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,
                  # "probe_length":soccfg.us2cycles(2, gen_ch=2), 
                  "rounds": 1
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        qubit_cfg['sigma_selective'] = int(qubit_cfg['sigma']*20)
        cfg['qubit_gain'] = 15000//20

        cfg['relax_delay'] = 20
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    
        qspec_ge2d=Qubit_spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_ge2d.acquire(soc,load_pulses=True,progress=True)
        

        
        amp=np.abs(avgi[0][0]+1j*avgq[0][0])
        phases = np.angle(avgi[0][0]+1j*avgq[0][0])
        QA= np.column_stack([expt_pts,amp,phases])
        
        QD=np.column_stack([QD,amp])
        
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
    X1=N_VEC[0:N+2]/len(N_VEC)*total_time
    
    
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
             

    plt.figure(figsize=(13,5))
    X=X1
    Y=expt_pts
    X,Y = np.meshgrid(X,Y)
  
    Z=QD
    plt.pcolormesh(X,Y,Z)
    plt.colorbar()
    plt.ylabel('Freqeuncy')
    # plt.xlabel('time (hour)')
    # plt.xlabel('current')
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
        expt_pts, avgi, avgq = qspec_geff2d.acquire(soc,load_pulses=True,progress=True)
        

        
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

    current_list = np.linspace(-0.136,-0.836,71)
    cav_spec = False
    # voltage_list = [-30000]
    # QD=np.zeros(config['expts'])
    N_VEC = np.arange(len(current_list))


    import mclient
    yoko = mclient.instruments['yoko']

    for N in N_VEC:
        
        expt_cfg={"reps":3000,
                  "center":50, # Mhz 
                  
                  "span":8#Mhz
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
        # yoko.do_ramp_current(current_list[N])
        yoko.do_ramp_voltage(current_list[N])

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
                

        
        
        center = 3920
        span = 100


        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 20000,
                  # "probe_length":soccfg.us2cycles(2, gen_ch=2), 
                  "rounds": 1
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg, **expt_cfg} #combine configs
        
        # cfg['f_res'] =fpts[np.argmin(amps)]
        cfg['sigma_selective'] = cfg['sigma']
        cfg['qubit_gain'] = int(cfg["pi_gain"])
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
    from single_qubit import ef_spec

    span = 400
    center = 5072#4130.9-200
    npts = 300
    

    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,"rounds":4,
              # "probe_length":soccfg.us2cycles(1, gen_ch=0), 
              "qubit_gain":int(qubit_cfg['pi_ef']/5)
               # "qubit_gain":30000
             }
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['relax_delay'] = 10
    config['sigma_selective'] = qubit_cfg['sigma_ef']*6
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
    
    
    fmax = expt_pts[np.argmax(np.abs(avgi[0][0]+1j*avgq[0][0]))]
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
    
#%% ef Spec with drive
 
if 1: # ef ssb
    from single_qubit import ef_spec_with_drive

    span = 50
    center = 3730#4130.9-200
    npts = 200
    

    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,"rounds":30,
              # "probe_length":soccfg.us2cycles(1, gen_ch=0), 
              "qubit_gain":int(qubit_cfg['pi_ef']*2),
              "drive_length": soccfg.us2cycles(10, gen_ch=hw_cfg["qubit2_ch"]),
              "drive_amp":2000,
              "drive_freq":3490
               # "qubit_gain":30000
             }
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['relax_delay'] = 10
    config['sigma_selective'] = qubit_cfg['sigma_ef']*15
    config['drive_length'] = config['sigma_selective']*4 + config['sigma']*8 + soccfg.us2cycles(1, gen_ch=hw_cfg["qubit2_ch"])
    # config['probe_length'] = soccfg.us2cycles(1.0, gen_ch=0)
    # config['ro_gain'] = 3000
    print(config)
    qspec_ef=ef_spec_with_drive.PulseProbeSpectroscopyProgram(soccfg, config, prePulse_e=True)
    
    # pulse_obj = PulseSequences.PulseSequences(qspec_ef)
    # pulse_obj.plotPulsesGain("EF Spectroscopy pulse sequences")
    
    expt_pts, avgi, avgq = qspec_ef.acquire(soc,load_pulses=True,progress=True)
    
    # print(config)
    fig, axes = plt.subplots(2,1)
    plt.suptitle('ef spectroscopy, drive frequency %.1f MHz, drive amp %.1f'%(config['drive_freq'],config['drive_amp']))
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
    
#%% ef Spec with ZZ drive
 
if 1: # ef ssb
    from single_qubit import ef_spec_with_ZZ_drive

    span = 60
    center = 3710#4130.9-200
    npts = 100
    
    trans_driving_amp_list = np.linspace(8000,18000,1)
    flux_driving_amp_list = np.linspace(16000,18000,1)
    
    
    
    for trans_drive_amp in trans_driving_amp_list:
        for flux_drive_amp in flux_driving_amp_list:
            expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,"rounds":3,
                      # "probe_length":soccfg.us2cycles(1, gen_ch=0), 
                      "qubit_gain":int(qubit_cfg['pi_ef']*2),
                      "drive_length": soccfg.us2cycles(10, gen_ch=hw_cfg["qubit_ch"]),
        
                       # "qubit_gain":30000
                     }
            
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs
            
            config['pulse_type'] = 'gaussian'
            config['relax_delay'] = 10
            config['drive_amp_trans'] = trans_drive_amp
            config['drive_amp_fluxonium'] = flux_drive_amp
            config['sigma_selective'] = qubit_cfg['sigma_ef']*5
            config['drive_length'] = config['sigma_selective']*4 + config['sigma']*8 + soccfg.us2cycles(1, gen_ch=hw_cfg["qubit_ch"])
            # config['probe_length'] = soccfg.us2cycles(1.0, gen_ch=0)
            # config['ro_gain'] = 3000
            print(config)
            qspec_ef=ef_spec_with_ZZ_drive.PulseProbeSpectroscopyProgram(soccfg, config, prePulse_e=True)
            
            # pulse_obj = PulseSequences.PulseSequences(qspec_ef)
            # pulse_obj.plotPulsesGain("EF Spectroscopy pulse sequences")
            
            expt_pts, avgi, avgq = qspec_ef.acquire(soc,load_pulses=True,progress=True)
            
            # print(config)
            fig, axes = plt.subplots(2,1)
            plt.suptitle('ef spectroscopy, drive frequency %.1f MHz, fluxonium drive amp %.1f, transmon drive amp %.1f'%(config['drive_freq'],config['drive_amp_fluxonium'],config['drive_amp_fluxonium']))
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

#%% fh Spec
 
if 1: # ef ssb
    from single_qubit import fh_spec

    span = 40
    center = 3672#4130.9-200
    npts = 100
    

    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,"rounds":4,
              # "probe_length":soccfg.us2cycles(1, gen_ch=0), 
              # "qubit_gain":int(qubit_cfg['pi_ef']/5)
               "qubit_gain":20000
             }
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['relax_delay'] = 10 # us
    qubit_cfg['sigma_fh'] = 10 # clock ticks
    config['sigma_selective'] = qubit_cfg['sigma_fh']*6
    # config['probe_length'] = soccfg.us2cycles(1.0, gen_ch=0)
    # config['ro_gain'] = 3000
    print(config)
    qspec_ef=fh_spec.PulseProbeSpectroscopyProgram(soccfg, config, prePulse_e=True)
    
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
    
    
    fmax = expt_pts[np.argmax(np.abs(avgi[0][0]+1j*avgq[0][0]))]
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
    from single_qubit import Time_rabi
    
    # start = soccfg.us2cycles(0.01, gen_ch=hw_cfg['qubit_ch'])
    # end = soccfg.us2cycles(2, gen_ch=hw_cfg['qubit_ch'])

    start = 3
    end = 103

    ntps = 101
    
    
    expt_cfg={
           "qubit_gain":qubit_cfg['pi_gain'],
            "start":start, "step":max([1,(end-start)//ntps]),
            "expts":ntps, "reps": 5000, "rounds":1
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]

    # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
    config['qubit_gain'] = config['pi_gain']//10
    
    config['relax_delay'] = 300
    
    # config['f_ge'] =4510
    print(config)
        
    results_amp=[]
    results_angle=[]
    for length in tqdm(expt_pts):
        config["pulse_length"]=length
    
        rabi=Time_rabi.LengthRabiProgram(soccfg, config)
        avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
        angle = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
        amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
    
        results_amp.append(amp)
        results_angle.append(angle)
        
    results = results_amp
    plt.figure()
    plt.subplot(111, title="Length Rabi Oscillations", xlabel="Pulse sigma (ns)",)# ylabel="Phase (deg)")
    plt.plot(soccfg.cycles2us(np.array(expt_pts), gen_ch=2)*1000,results,'o-')
    #plt.ylim([150,180])
    def fit_rabi(x, *p):
        ofs, period, amplitude = p
        est = ofs + amplitude * np.cos(2*np.pi*x /period)
        return est

    ys = np.array(results)
    xs = soccfg.cycles2us(np.array(expt_pts), gen_ch=2)*1000
    fftys = np.abs(np.fft.fft(ys - np.average(ys)))
    fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
    period0 = 1 / np.abs(fftfs[np.argmax(fftys)])  
    params = [ ys.mean(),period0, (ys.max()-ys.min())/2]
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


#%% Time Rabi with sep drive
if 1: #time rabi
    from single_qubit import Time_rabi
    
    # start = soccfg.us2cycles(0.01, gen_ch=hw_cfg['qubit_ch'])
    # end = soccfg.us2cycles(2, gen_ch=hw_cfg['qubit_ch'])

    start = 3
    end = 103

    ntps = 101
    
    
    expt_cfg={
           "qubit_gain":qubit_cfg['pi_gain'],
            "start":start, "step":max([1,(end-start)//ntps]),
            "expts":ntps, "reps": 5000, "rounds":1
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    expt_pts=[expt_cfg["start"] + ii*expt_cfg["step"] for ii in range(expt_cfg["expts"])]

    # config['sigma'] = soccfg.us2cycles(1, gen_ch=config['qubit_ch'])   
    config['qubit_gain'] = config['pi_gain']//10
    
    config['relax_delay'] = 300
    
    # config['f_ge'] =4510
    print(config)
        
    results_amp=[]
    results_angle=[]
    for length in tqdm(expt_pts):
        config["pulse_length"]=length
    
        rabi=Time_rabi.LengthRabiProgram(soccfg, config)
        avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False)
        angle = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
        amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
    
        results_amp.append(amp)
        results_angle.append(angle)
        
    results = results_amp
    plt.figure()
    plt.subplot(111, title="Length Rabi Oscillations", xlabel="Pulse sigma (ns)",)# ylabel="Phase (deg)")
    plt.plot(soccfg.cycles2us(np.array(expt_pts), gen_ch=2)*1000,results,'o-')
    #plt.ylim([150,180])
    def fit_rabi(x, *p):
        ofs, period, amplitude = p
        est = ofs + amplitude * np.cos(2*np.pi*x /period)
        return est

    ys = np.array(results)
    xs = soccfg.cycles2us(np.array(expt_pts), gen_ch=2)*1000
    fftys = np.abs(np.fft.fft(ys - np.average(ys)))
    fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
    period0 = 1 / np.abs(fftfs[np.argmax(fftys)])  
    params = [ ys.mean(),period0, (ys.max()-ys.min())/2]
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
    
    start = 100
    end = 32000
    npts = 100
    

    expt_cfg={
            "start":start, "step":(end-start)//npts, "expts":npts, "reps": 1, 
            "rounds":1000 
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['qubit_ch'] = config['qubit2_ch']
    # config['sigma'] = soccfg.us2cycles(0.3, gen_ch=config['qubit_ch'])
    # config['ro_gain'] = config['ro_gain']
    # config['relax_delay'] = 800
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
    
    xs = x_pts
    # ys = amp
    ys = proj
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
    
    QA = np.concatenate([x_pts,amp, phase])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_power_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)

# %% Power Rabi with sep drive


import time
start_time = time.time()

# stark_cfg={
#     'drive_amp_trans':8000,#8000,
#     'drive_amp_fluxonium':16000,#16000,
#     'drive_freq':3700, #3700,
#     'drive_phase_trans':0,
#     'drive_phase_fluxonium':320,#330
#     }


if 1:# power rabi

    from single_qubit import Power_rabi_with_sep_drive
     
    start=100
    end=32000
    npts=100
    
    expt_cfg={
            "start":start, "step":(end-start)//npts, "expts":npts, "reps": 1, 
            "rounds":1000,
            "drive_length": qubit_cfg['sigma']*4+soccfg.us2cycles(1, gen_ch=hw_cfg["trans_stark_ch"]),
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs
    # config['qubit_ch'] = config['qubit2_ch']
    # config['sigma'] = soccfg.us2cycles(0.3, gen_ch=config['qubit_ch'])
    # config['ro_gain'] = config['ro_gain']
    # config['relax_delay'] = 800
    # config['f_res'] = 8030.6
    # config['f_ge'] =5231.8
    print(config)
    rabi=Power_rabi_with_sep_drive.AmplitudeRabiProgram(soccfg, config)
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
    # ys=avgi[0][0]
    # ys = proj
    ys = avgi[0][0]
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
    
    QA = np.concatenate([x_pts,amp, phase])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_power_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    
end_time = time.time()  # End timer
execution_time = end_time - start_time  # Compute duration

print(f"Execution Time: {execution_time:.6f} seconds")


# %% g_e_trace_plot_on_IQ_ro_canceling_tone_sweep 

if 1:# power rabi

    from single_qubit import g_e_trace_plot_on_IQ_ro_canceling_tone_sweep
    
    start = 100
    end = 10000
    npts = 100
    

    expt_cfg={
            "start":start, "step":(end-start)//npts, "expts":npts, "reps": 1, 
            "rounds":1000,
            "ro_cancel_phase":soccfg.deg2reg(0,gen_ch=hw_cfg['qubit_ch']),

           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['ro_phase'] = 0
    # config['qubit_ch'] = config['qubit2_ch']
    # config['sigma'] = soccfg.us2cycles(0.3, gen_ch=config['qubit_ch'])
    # config['ro_gain'] = config['ro_gain']
    # config['relax_delay'] = 800
    # config['f_res'] = 8030.6
    # config['f_ge'] =4810
    print(config)
    rabi=g_e_trace_plot_on_IQ_ro_canceling_tone_sweep.AmplitudeRabiProgram(soccfg, config)
    x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True)
    
    phase = np.angle(np.exp(1j*1)*(avgi[0]+1j*avgq[0]), deg =True)
    amp = np.abs(np.exp(1j*1)*(avgi[0]+1j*avgq[0]))
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0]+1j*avgq[0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    
    # ys = amp
    # plt.figure()
    # plt.title('Readout gain %.1f'%config['ro_gain'])
    #     # plt.plot(xs, -fit_amprabi(result.params, xs, 0.0))#, label=txt)
    # plt.plot(avgi[0][0], avgq[0][0], "-o",markersize=4,label='g state',color='red')
    # u = avgi[0][0][1:] - avgi[0][0][:-1]
    # v = avgq[0][0][1:] - avgq[0][0][:-1]
    # plt.quiver(avgi[0][0][:-1], avgq[0][0][:-1], u, v, angles='xy', scale_units='xy', scale=1, color='red', width=0.005)
    # plt.plot(avgi[0][1], avgq[0][1], "-o",markersize=4,label='e state',color='blue')
    # u = avgi[0][1][1:] - avgi[0][1][:-1]
    # v = avgq[0][1][1:] - avgq[0][1][:-1]
    # plt.quiver(avgi[0][1][:-1], avgq[0][1][:-1], u, v, angles='xy', scale_units='xy', scale=1, color='blue', width=0.005)
    # # plt.plot(x, y, '-o', label='Path')  # plot the line
    # # plt.quiver(x[:-1], y[:-1], u, v, angles='xy', scale_units='xy', scale=1, color='red', width=0.005)
    # plt.legend()
    # plt.xlabel('I')
    # plt.ylabel('Q')
    # plt.show()
    
    plt.figure()
    plt.title('Readout gain %.1f, relative phase %.1f' % (config['ro_gain'],config['ro_cancel_phase']))
    
    plt.plot(avgi[0][0], avgq[0][0], "-o", markersize=4, label='g state', color='red')
    
    u = avgi[0][0][1:] - avgi[0][0][:-1]
    v = avgq[0][0][1:] - avgq[0][0][:-1]
    # plt.quiver(avgi[0][0][:-1], avgq[0][0][:-1], u, v, angles='xy', scale_units='xy', scale=1, color='red', width=0.005)
    
    for i, (x, y) in enumerate(zip(avgi[0][0], avgq[0][0])):
        plt.text(x + 0.03, y + 0.03, str(start + i * (end-start)/npts), fontsize=8, color='red')
    
    plt.plot(avgi[0][1], avgq[0][1], "-o", markersize=4, label='e state', color='blue')
    
    u = avgi[0][1][1:] - avgi[0][1][:-1]
    v = avgq[0][1][1:] - avgq[0][1][:-1]
    # plt.quiver(avgi[0][1][:-1], avgq[0][1][:-1], u, v, angles='xy', scale_units='xy', scale=1, color='blue', width=0.005)
    
    for i, (x, y) in enumerate(zip(avgi[0][1], avgq[0][1])):
        plt.text(x + 0.03, y + 0.03, str(start + i * (end-start)/npts), fontsize=8, color='blue')
    
    plt.legend()
    plt.xlabel('I')
    plt.ylabel('Q')
    # plt.grid(True)
    plt.axis('equal')
    plt.show()


    
    # bla
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_power_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([expt_pts,avgi[0], avgq[0]])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_power_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)

# %% Pi pulse calibration with sep drive
if 1: #Qubit spectro
    # from single_qubit import SSR
    from single_qubit import single_qubit_gate_fidelity_with_ZZ_transmon
    
    num1 = 1
    num2 = 11
    num3 = 11
    # X is X_pi; Y is Y_pi; I is identity; P is X_pi/2; p is Y_pi/2; N is X_-pi/2; n is Y_-pi/2
    # alpha_list = qubit_cfg["alpha"]
    # f_ge_list = qubit_cfg['f_ge'] + 0.1 * (np.linspace(0,num1,num1) - num1/2)/(num1/2)
    f_ge_list = qubit_cfg['f_ge'] * np.linspace(1,num1,num1)
    drive_amp_list = 0.85*qubit_cfg['pi_gain'] + 0.15*np.linspace(0,num2,num2)/num2*qubit_cfg['pi_gain']
    # drive_amp_list = qubit_cfg['pi_gain'] * np.linspace(1,num2,num2)

    alpha_list = np.linspace(-0.35,-0.25,num3)
    count = 0

    for i in range(num1):
        for j in range(num2):
            for k in range(num3):
                print('Run number',count)
                Calibration_sequence = ['X' * i for i in range(1, 15, 1)] 
                
                
                # gate = all_xy_gates_3
                gate = Calibration_sequence
            
                
                expt_cfg={ "gate_type":gate, "reps": 1,
                    "relax_delay":350,"rounds": 5000,
                    'use_active_reset':False
                    }
                cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs
                cfg['drive_length'] = 4*cfg['sigma']*2 + soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch'])
                cfg['f_ge'] = f_ge_list[i]
                cfg['pi_gain'] = int(drive_amp_list[j])
                cfg['alpha']=alpha_list[k]

        
                # cfg['drive_amp_trans'] = 1
                # cfg["drive_amp_fluxonium"] = 1
                
                # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
                print(cfg)
                sqf = single_qubit_gate_fidelity_with_ZZ_transmon.SinglequbitgatefidelityProgram(soccfg, cfg)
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
                    
                # all_xy_avgi = avgi[0]
                # all_xy_avgq = avgq[0]
            
            
                # avgi[0] = all_xy_avgi
                # avgq[0] = all_xy_avgq
            
                plt.figure()
                plt.plot(np.linspace(1,len(gate),len(gate)),avgi[0],label='Pi gain %d, qubit freq %.2f MHz, alpha %.2f'%(cfg['pi_gain'],cfg['f_ge'],cfg['alpha']))
                plt.xlabel('Sequence number')
                plt.ylabel('Qubit population')
                plt.legend()
                plt.show()
                
                date = time.localtime()
                fn = os.path.join(r'C:\_Data', 'images/%s_pi_pulse_calibration.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
                fdir = os.path.split(fn)[0]
                if not os.path.isdir(fdir):
                    os.makedirs(fdir)
                kwargs = dict()
                plt.savefig(fn, **kwargs)
                
                QA = np.concatenate([np.linspace(1,len(gate),len(gate)),amp, phase])
                fn1 = os.path.join(r'C:\_Data', 'datas/%s_pi_pulse_calibration.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
                fdir = os.path.split(fn1)[0]
                if not os.path.isdir(fdir):
                    os.makedirs(fdir)
                kwargs = dict()
                np.savetxt(fn1, QA)
                count = count + 1
            

#%% Drag coefficient optimization for pulse distortion
if 1: #Qubit spectro
    # from single_qubit import SSR
    from single_qubit import single_qubit_gate_fidelity
    
    
    
    # X is X_pi; Y is Y_pi; I is identity; 
    #P is X_pi/2; p is Y_pi/2; N is X_-pi/2; n is Y_-pi/2
    sequence_1 = [
        'PY',  # 1
    ]
    

    gate = sequence_1
    
    expt_cfg={ "gate_type":gate, "reps": 1,
        "relax_delay":400,"rounds": 5000
        }
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs
    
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
    g_avg = -1.02
    e_avg = 2.45
    half_avg = (g_avg+e_avg)/2
    # theory = np.array([g_avg,g_avg,g_avg,g_avg,g_avg,half_avg,half_avg,half_avg,half_avg,half_avg,half_avg,half_avg
    #           ,half_avg,half_avg,half_avg,half_avg,half_avg,g_avg,g_avg,g_avg,g_avg,e_avg,e_avg,e_avg]) # For all_xy_gates_2_new 
    # theory = []
    # for i in range(10):
    #     theory.append(g_avg)
    # for i in range(24):
    #     theory.append(half_avg)
    # for i in range(8):
    #     theory.append(e_avg)
    # theory = np.array(theory)

    plt.plot(np.linspace(1,len(gate),len(gate)),(avgi[0]-g_avg)/(e_avg-g_avg),label='Experiment')
    # plt.plot(np.linspace(1,len(gate),len(gate)),(theory-g_avg)/(e_avg-g_avg),label='Theoratical')
    plt.xlabel('Sequence number')
    plt.ylabel('Qubit population')
    plt.legend()
    plt.show()
        
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_Single_qubit_gate_fid.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.array(gate)
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_gate_fid_gate.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA, fmt="%s")
    
    QA = np.concatenate([amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_gate_fid.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    
    
    
    
#%%  Drag coeff optimization both sequence


import numpy as np
import matplotlib.pyplot as plt
import os
import time
from single_qubit import drag_coeff_optimization
from scipy.odr import ODR, Model, Data, RealData
from sympy import symbols, Eq, solve



# Define alpha range
# alpha_values = np.linspace(-2, 2, 21)  # 21 points from -2 to 2
alpha_values = np.linspace(-1, 1, 21)  # 21 points from -2 to 2


# X is X_pi; Y is Y_pi; I is identity; 
# P is X_pi/2; p is Y_pi/2; N is X_-pi/2; n is Y_-pi/2
# Define sequences
sequence_1 = ['PY']  # X_pi/2 + Y_pi
sequence_2 = ['pX']  # Y_pi/2 + X_pi

# Experiment configuration (fixed parameters)
expt_cfg_base = {
    "reps": 1,
    "relax_delay": 100,
    "rounds": 1000
}

cfg_base = {**hw_cfg, **readout_cfg, **qubit_cfg, **stark_cfg, **expt_cfg_base}  # Combine configs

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
    
#%%  Drag coeff optimization with stark shift both sequence


import numpy as np
import matplotlib.pyplot as plt
import os
import time
from single_qubit import drag_coeff_optimization
from scipy.odr import ODR, Model, Data, RealData
from sympy import symbols, Eq, solve



# Define alpha range
alpha_values = np.linspace(-2, 2, 41)  # 21 points from -2 to 2

# X is X_pi; Y is Y_pi; I is identity; 
# P is X_pi/2; p is Y_pi/2; N is X_-pi/2; n is Y_-pi/2
# Define sequences
sequence_1 = ['PY']  # X_pi/2 + Y_pi
sequence_2 = ['pX']  # Y_pi/2 + X_pi

# Experiment configuration (fixed parameters)
expt_cfg_base = {
    "reps": 1,
    "relax_delay": 400,
    "rounds": 1000
}

cfg_base = {**hw_cfg, **readout_cfg, **qubit_cfg, **stark_cfg, **expt_cfg_base}  # Combine configs

all_amps_seq1 = []  # Store amplitude results for sequence 1
all_amps_seq2 = []  # Store amplitude results for sequence 2
all_phases_seq1 = []
all_phases_seq2 = []

phase_difference =[]

for alpha in alpha_values:
    cfg = cfg_base.copy()
    cfg["alpha"] = alpha  # Set alpha value
    cfg["apply_stark_shift"] = True
    cfg["drive_length"] = 4*cfg['sigma']*2 + soccfg.us2cycles(0.5, gen_ch=hw_cfg['qubit_ch'])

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

#%% Power ef Rabi
if 1:# power ef Rabi
    from single_qubit import ef_Rabi
    start=-32000
    end=32000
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
    config['relax_delay'] = 30
   #config['f_res']=8030.6
    config['sigma_ef'] =  int(qubit_cfg['sigma'])
    # config['f_ef'] = 5037.5
    # config['f_probe'] = config['f_ef']
    
    print(config)
    fit_amps = []
    # prePulse_ge = 1
    # for prePulse_ge in [True]:
    for prePulse_ge in [True,False]:
        config['rounds'] = 1000
        if not prePulse_ge:
            config['rounds'] = 20 * config['rounds']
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
        # ys=amp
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


#%% SSR_ef

if 1: #single_shot_read
    from single_qubit import SSR_ef
    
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
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # twpa_pump = instruments['twpa_pump']
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            # time.sleep(3)
            expt_cfg={
            "reps":20000, "expts":2, "start": 0, "step": qubit_cfg["pi_ef"],
                   }
            
            readout_cfg['ro_gain'] = 4000#int(sweep_item2)
            # readout_cfg['ro_gain'] = int(sweep_item2)

            readout_cfg['ro_length'] = 2000#int(sweep_item2)
            # readout_cfg['ro_length'] =int(sweep_item)
            # readout_cfg['adc_trig_offset'] = int(sweep_item)
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = 48.5#sweep_item
            # readout_cfg['f_res'] = 302.5#sweep_item
            # readout_cfg['f_res'] = 309.9#sweep_item

            # readout_cfg['f_res'] = sweep_item
            
            # config['ro_gain'] = int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            config['relax_delay'] = 600
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR_ef.SingleShotProgram(soccfg, config,prePulse_ge=False)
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




#%% SSR
if 1: #single_shot_read
    from single_qubit import SSR
    
    # sweep_list2 = np.linspace(6.85e9, 6.87e9,1)   
    sweep_list = np.linspace(260, 280, 1) #adc_offset
    sweep_list2 = np.linspace(800,2000,1)   #ro_length

    SNR_list = []    
    Signal_list = []
    Noise_list = []
    F_list = []
     
    gamp_list = []
    p_gg_list = []
    p_ee_list = []
    
    # set_thres = False
    set_thres = True
    gaussian_ramp_ro = False

    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # twpa_pump = instruments['twpa_pump']
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            # time.sleep(3)
            expt_cfg={
            "reps":30000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
                   }
            
            readout_cfg['ro_gain'] = 4000
            # readout_cfg['ro_gain'] = 10000
            # readout_cfg['ro_gain'] = int(sweep_item2)
            readout_cfg['ro_length'] = 100
            # readout_cfg['ro_adc_length'] = readout_cfg['ro_length']//1.4

            
            # readout_cfg['ro_length'] = 500

            # readout_cfg['ro_length'] =int(sweep_item)
            readout_cfg['adc_trig_offset'] = int(sweep_item)
            
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = 48.5#sweep_item
            # readout_cfg['f_res'] = 46.8#sweep_item
            readout_cfg['f_res'] = 194#sweep_item
            
            # readout_cfg['f_res'] = sweep_item
            
            # config['ro_gain'] = int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            config['relax_delay'] = 50
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=False,gaussian_ramp_ro=gaussian_ramp_ro)
            di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)
            
            fid, threshold, angle, g_rotate, e_rotate, P_gg, P_ee = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0)  ),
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

    if len(sweep_list)==1 and len(sweep_list2)>2:
        plt.figure()
        # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # plt.plot(sweep_list,Noise_list, label = 'Noise')
        # plt.plot(sweep_list,SNR_list, label = 'SNR')
        plt.scatter(sweep_list2,F_list, label = 'Fidelity')
        plt.xlabel('Ro_gain')
        plt.legend()
        
        plt.figure()
        plt.scatter(sweep_list2,p_gg_list, label = 'P<g|g>')
        plt.xlabel('Ro_gain')
        plt.legend()

        # plt.figure()
        # # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # # plt.plot(sweep_list,Noise_list, label = 'Noise')
        # # plt.plot(sweep_list,SNR_list, label = 'SNR')
        # plt.plot(sweep_list2,gamp_list, label = 'g blob amp')
        # plt.xlabel('twpa_pump power')
        # plt.legend()
        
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
        plt.pcolormesh(X,Y,F_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('ro_trigger_offset')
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
        
        if len(sweep_list2)>2:
            plt.figure()
            
            
            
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
#%% SSR_gef


if 1: #single_shot_read
    from single_qubit import SSR_gef
    
    expt_cfg={"reps":10000, "expts":1,}
              
    readout_cfg['ro_length'] = 2000#int(sweep_item2)
    
    results = {
    'g': {'di0': [], 'dq0': []},
    'e': {'di0': [], 'dq0': []},
    'f': {'di0': [], 'dq0': []}
    }
        
    # Define the loop to run three times
    for i in range(3):
        # Reset readout_cfg based on the current loop index
        if i == 0:  # First iteration, set g_iq to 1
            readout_cfg['g_iq'] = 1
            readout_cfg['e_iq'] = 0
            readout_cfg['f_iq'] = 0
            state = 'g'  # For this iteration, the state is 'g'
        elif i == 1:  # Second iteration, set e_iq to 1
            readout_cfg['g_iq'] = 0
            readout_cfg['e_iq'] = 1
            readout_cfg['f_iq'] = 0
            state = 'e'  # For this iteration, the state is 'e'
        elif i == 2:  # Third iteration, set f_iq to 1
            readout_cfg['g_iq'] = 0
            readout_cfg['e_iq'] = 0
            readout_cfg['f_iq'] = 1
            state = 'f'  # For this iteration, the state is 'f'
        
        # Combine all configuration dictionaries
        config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}
        
        # Set the relax_delay value
        config['relax_delay'] = 300
        
        # Set the readout phase to 0 if set_thres is True
        
        # Print the configuration for debugging purposes
        print(config)
        
        # Initialize the SingleShotProgram with the updated config
        ssp = SSR_gef.SingleShotProgram(soccfg, config, prePulse_ge=False)
        
        # Acquire the data and store it in di0 and dq0
        di0, dq0 = ssp.acquire(soc, load_pulses=True, progress=True)
        
        # Store the results in the dictionary under the corresponding state
        results[state]['di0'].append(di0)  # Add di0 data for the current state
        results[state]['dq0'].append(dq0)  # Add dq0 data for the current state

#%%
    import os
    import time
    import numpy as np
    import matplotlib.pyplot as plt
    
    def save_results(results, save_data=True):
        # Set the flag for whether to save the data or not
        
        # Create the plot
        plt.figure(figsize=(10, 8))
        plt.scatter(results['g']['di0'], results['g']['dq0'], color='blue', s=5)  # Ground state ('g')
        plt.scatter(results['e']['di0'], results['e']['dq0'], color='red', s=5)   # Excited state ('e')
        plt.scatter(results['f']['di0'], results['f']['dq0'], color='yellow', s=5)  # Other state ('f')
    
        plt.xlabel('I (in-phase)', fontsize=14)
        plt.ylabel('Q (quadrature)', fontsize=14)
        plt.title('Single Shot Histogram for Quantum States', fontsize=16)
        plt.gca().set_aspect('equal', 'datalim')
    
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_IQ_gef.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
    
        # Save the data if the flag is True
        if save_data:
            # Collect the six i and q values (di0, dq0) for each state ('g', 'e', 'f')
            expt_pts = np.array([results['g']['di0'], results['g']['dq0'],
                                 results['e']['di0'], results['e']['dq0'],
                                 results['f']['di0'], results['f']['dq0']])
    
            # Flatten the data for saving (6 values for each state)
            QA = np.concatenate(expt_pts, axis=None)
    
            # Save the data to a text file
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_IQ_gef.txt' % (time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            
            # Save the data as a text file
            np.savetxt(fn1, QA)
    
    
save_results(results, save_data=True)

#%% SSR_gef_zzt_version


if 1: #single_shot_read
    from single_qubit import SSR_gef_zzt
    
    # sweep_list2 = np.linspace(6.85e9, 6.87e9,1)   
    sweep_list = np.linspace(0, 360, 1) #adc_offset
    # sweep_list2 = np.linspace(9500*3-4000,9500*3+4000,11)   #ro_length
    sweep_list2 = np.linspace(5000,32000,1)   #ro_length


    SNR_list = []    
    Signal_list = []
    Noise_list = []
    F_list = []
    
    gamp_list = []
    p_gg_list = []
    p_ee_list = []
    
    # set_thres = False
    set_thres = False
    record_avgs = False
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # twpa_pump = instruments['twpa_pump']
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            # time.sleep(3)
            expt_cfg={
            "reps":20000, "expts":1, "start": 0, "step": qubit_cfg["pi_gain"],
            'cancel_ro_photon':False,
            "ro_cancel_phase":soccfg.deg2reg(sweep_item,gen_ch=hw_cfg['qubit_ch']),
            # "ro_cancel_gain":int(16000)
            "ro_cancel_gain":int(sweep_item2)
                   }
            config = {**hw_cfg, **readout_cfg, **qubit_cfg, **expt_cfg}
            config['relax_delay'] = 50
            
            if set_thres:
                config["ro_phase"] = 0
            
            print(config)
            
            ssp = SSR_gef_zzt.SingleShotProgram(soccfg, config)
            
            di0, dq0 = ssp.acquire(soc, load_pulses=True, progress=True)
            
            plt.figure()
            plt.title('g, e, f Histogram plot')
            plt.scatter(di0[0],dq0[0],color = 'r',s = 0.5, label='g state')
            plt.scatter(di0[1],dq0[1],color = 'b',s = 0.5, label='e state')
            plt.scatter(di0[2],dq0[2],color = 'y',s = 0.5, label='f state')
            plt.scatter(np.average(di0[0]), np.average(dq0[0]), color='k',s=10,label = 'g avg')
            plt.scatter(np.average(di0[1]), np.average(dq0[1]), color='k',s=10,label = 'e avg')
            plt.scatter(np.average(di0[2]), np.average(dq0[2]), color='k',s=10,label = 'f avg')
            plt.legend()
            plt.show()
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_IQ_gef.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            if record_avgs:
                g_avg = np.average(di0[0]) + 1j * np.average(dq0[0])
                e_avg = np.average(di0[1]) + 1j * np.average(dq0[1])
                f_avg = np.average(di0[2]) + 1j * np.average(dq0[2])

            
#%% fidelity with and without cancelling tone
if 1: #single_shot_read
    from single_qubit import SSR_with_canceling_tone
  
    # sweep_list2 = np.linspace(6.85e9, 6.87e9,1)   
    sweep_list = np.linspace(0, 360, 36) #adc_offset
    # sweep_list2 = np.linspace(9500*3-4000,9500*3+4000,11)   #ro_length
    sweep_list2 = np.linspace(1000,10000,21)   #ro_length
    


    SNR_list = []    
    Signal_list = []
    Noise_list = []
    F_list = []
    
    gamp_list = []
    p_gg_list = []
    p_ee_list = []
    
    fid_with_cancel_list = []
    fid_without_cancel_list = []
    
    # set_thres = False
    set_thres = False
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # twpa_pump = instruments['twpa_pump']
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            # time.sleep(3)
            expt_cfg={
            "reps":20000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
            'cancel_ro_photon':True,
            "ro_cancel_phase": soccfg.deg2reg(sweep_item,gen_ch=hw_cfg['qubit_ch']),
            "ro_cancel_gain":int(sweep_item2)}

            readout_cfg['ro_gain'] = int(21000)#int(sweep_item2)
            readout_cfg['ro_length'] = 500#int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            config['relax_delay'] = 600
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR_with_canceling_tone.SingleShotProgram(soccfg, config,prePulse_ge=False)
            di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)
            
            fid, threshold, angle, g_rotate, e_rotate, P_gg, P_ee = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0)),
                                                title = None, for_active_reset=False)
                                                # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
                                                
            fid_with_cancel_list.append(fid)
            
            config['cancel_ro_photon'] = False
            
            ssp=SSR_with_canceling_tone.SingleShotProgram(soccfg, config,prePulse_ge=False)
            di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)
            
            fid, threshold, angle, g_rotate, e_rotate, P_gg, P_ee = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0)),
                                                title = None, for_active_reset=False)
            
            fid_without_cancel_list.append(fid)
    
            

        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_sweep_fidelity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        

        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_p_gg.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        

        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_p_ee.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        


#%% SSR with canceling tone
if 1: #single_shot_read
    from single_qubit import SSR_with_canceling_tone
  
    # sweep_list2 = np.linspace(6.85e9, 6.87e9,1)   
    # sweep_list = np.linspace(0, 360, 1) #adc_offset
    # # sweep_list2 = np.linspace(9500*3-4000,9500*3+4000,11)   #ro_length
    # sweep_list2 = np.linspace(0,10000,1)   #ro_length
    
    # sweep_list = np.linspace(-20000,20000,51)   # I
    # sweep_list2 = np.linspace(-20000,20000,51)   # Q
    
    # sweep_list2 = np.linspace(-18240,25000,1)   # Q
    # sweep_list = np.linspace(-5750,15000,1)   # I
    
    # sweep_list2 = np.linspace(-17500,-19000,51)   # Q
    # sweep_list = np.linspace(-6000,-4500,51)   # I
    
    sweep_list2 = np.linspace(-17000,-19000,41)   # Q
    sweep_list = np.linspace(-6000,-4000,41)   # I
    
    SNR_list = []    
    Signal_list = []
    Noise_list = []
    F_list = []
    
    gamp_list = []
    p_gg_list = []
    p_ee_list = []
    
    I_g_list = []
    I_e_list = []
    Q_g_list = []
    Q_e_list = []
    
    
    # set_thres = False
    set_thres = False
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # twpa_pump = instruments['twpa_pump']
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            # time.sleep(3)
            phase_ro = np.angle(sweep_item + sweep_item2 * 1j) * 180 / np.pi
            amp_ro = np.sqrt(sweep_item**2+sweep_item2**2)
            expt_cfg={
            "reps":5000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
            'cancel_ro_photon':True,
            "ro_cancel_phase": soccfg.deg2reg(phase_ro,gen_ch=hw_cfg['ro_cancel_ch']),
            # "ro_cancel_gain":int(16000)
            "ro_cancel_gain":int(amp_ro)
                   }
            
            # readout_cfg['ro_gain'] = 5000#int(sweep_item2)
            # readout_cfg['ro_gain'] = 12800#int(sweep_item2)
            # readout_cfg['ro_gain'] = int(8000*3)#int(sweep_item2)
            # readout_cfg['ro_gain'] = int(21000)#int(sweep_item2)
            readout_cfg['ro_gain'] = int(32000)#int(sweep_item2)

            # readout_cfg['ro_gain'] = int(sweep_item2)

            # readout_cfg['ro_length'] = 1000#int(sweep_item2)
            readout_cfg['ro_length'] = 100#int(sweep_item2)

            # readout_cfg['ro_length'] =int(sweep_item)
            readout_cfg['adc_trig_offset'] = int(260)
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            readout_cfg['f_res'] = 194#sweep_item
            # readout_cfg['f_res'] = 302.5#sweep_item
            # readout_cfg['f_res'] = 375.4#sweep_item

            # readout_cfg['f_res'] = sweep_item
            
            # config['ro_gain'] = int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            config['relax_delay'] = 30
            config["ro_phase"] = 0
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR_with_canceling_tone.SingleShotProgram(soccfg, config,prePulse_ge=False)
            di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)
            
            fid, threshold, angle, g_rotate, e_rotate, P_gg, P_ee = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0))-np.min(abs(di0)),
                                                title = 'I=%.1f, Q=%.1f'%(sweep_item,sweep_item2), for_active_reset=False)
                                                # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
            
            I_g_list.append(np.average(di0[0]))
            Q_g_list.append(np.average(dq0[0]))
            I_e_list.append(np.average(di0[1]))
            Q_e_list.append(np.average(dq0[1]))

            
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
    I_g_list = np.asarray(I_g_list)
    I_e_list = np.asarray(I_e_list)
    Q_g_list = np.asarray(Q_g_list)
    Q_e_list = np.asarray(Q_e_list)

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
        # X,Y = np.meshgrid(sweep_list2,sweep_list)
        X,Y = np.meshgrid(sweep_list,sweep_list2)

        # plt.title('SNR')
        # plt.pcolormesh(X,Y,SNR_list.reshape(len(sweep_list),len(sweep_list2)))
        # plt.colorbar()
        # plt.subplot(212)
        plt.title('fidelity, ro gain %.1f'%readout_cfg['ro_gain'])
        plt.pcolormesh(X,Y,F_list.reshape(len(sweep_list),len(sweep_list2)).transpose())
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('Q')
        plt.xlabel('I')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_sweep_fidelity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.figure()
        # X,Y = np.meshgrid(sweep_list2,sweep_list)
        X,Y = np.meshgrid(sweep_list,sweep_list2)


        plt.title('p_gg')
        plt.pcolormesh(X,Y,p_gg_list.reshape(len(sweep_list),len(sweep_list2)).transpose())
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('Q')
        plt.xlabel('I')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_p_gg.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.figure()
        # X,Y = np.meshgrid(sweep_list2,sweep_list)
        X,Y = np.meshgrid(sweep_list,sweep_list2)


        plt.title('p_ee')
        plt.pcolormesh(X,Y,p_ee_list.reshape(len(sweep_list),len(sweep_list2)).transpose())
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('Q')
        plt.xlabel('I')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_p_ee.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.figure()
        # X,Y = np.meshgrid(sweep_list2,sweep_list)
        X,Y = np.meshgrid(sweep_list,sweep_list2)


        plt.title('I_g')
        plt.pcolormesh(X,Y,I_g_list.reshape(len(sweep_list),len(sweep_list2)).transpose(),vmax=max(max(I_g_list),max(I_e_list)),vmin=min(min(I_g_list),min(I_e_list)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('Q')
        plt.xlabel('I')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_I_g.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.figure()
        # X,Y = np.meshgrid(sweep_list2,sweep_list)
        X,Y = np.meshgrid(sweep_list,sweep_list2)


        plt.title('Q_g')
        plt.pcolormesh(X,Y,Q_g_list.reshape(len(sweep_list),len(sweep_list2)).transpose(),vmax=max(max(Q_g_list),max(Q_e_list)),vmin=min(min(Q_g_list),min(Q_e_list)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('Q')
        plt.xlabel('I')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_Q_g.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.figure()
        # X,Y = np.meshgrid(sweep_list2,sweep_list)
        X,Y = np.meshgrid(sweep_list,sweep_list2)


        plt.title('I_e')
        plt.pcolormesh(X,Y,I_e_list.reshape(len(sweep_list),len(sweep_list2)).transpose(),vmax=max(max(I_g_list),max(I_e_list)),vmin=min(min(I_g_list),min(I_e_list)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('Q')
        plt.xlabel('I')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_I_e.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.figure()
        # X,Y = np.meshgrid(sweep_list2,sweep_list)
        X,Y = np.meshgrid(sweep_list,sweep_list2)


        plt.title('Q_e')
        plt.pcolormesh(X,Y,Q_e_list.reshape(len(sweep_list),len(sweep_list2)).transpose(),vmax=max(max(Q_g_list),max(Q_e_list)),vmin=min(min(Q_g_list),min(Q_e_list)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('Q')
        plt.xlabel('I')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_Q_e.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([X,Y,p_gg_list.reshape(len(sweep_list),len(sweep_list2)).transpose(),p_ee_list.reshape(len(sweep_list),len(sweep_list2)).transpose()
                             ,I_g_list.reshape(len(sweep_list),len(sweep_list2)).transpose(),
                             I_e_list.reshape(len(sweep_list),len(sweep_list2)).transpose(),
                             Q_g_list.reshape(len(sweep_list),len(sweep_list2)).transpose(),
                             Q_e_list.reshape(len(sweep_list),len(sweep_list2)).transpose()])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_SSR_with_cancelation.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        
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


#%% SSR with canceling tone sweep with fixed ro length
if 1: #single_shot_read
    from single_qubit import SSR_with_canceling_tone
    
    # sweep_list2 = np.linspace(6.85e9, 6.87e9,1)   
    sweep_list = np.linspace(5000, 32000,1) #adc_offset
    # sweep_list2 = np.linspace(9500*3-4000,9500*3+4000,11)   #ro_length
    # sweep_list2 = np.linspace(15000,32000,1)   #ro_length
    sweep_list2 = np.linspace(32000,32000,1)   #ro_length



    SNR_list = []    
    Signal_list = []
    Noise_list = []
    F_list = []
    
    gamp_list = []
    p_gg_list = []
    p_ee_list = []
    
    # set_thres = False
    set_thres = True
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # twpa_pump = instruments['twpa_pump']
    for sweep_item in sweep_list: 
        for sweep_item2 in sweep_list2: 
            # time.sleep(3)
            expt_cfg={
            "reps":5000000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
            'cancel_ro_photon':True,
            # "ro_cancel_phase":soccfg.deg2reg(15,gen_ch=hw_cfg['qubit_ch']),
            "ro_cancel_phase":soccfg.deg2reg(5,gen_ch=hw_cfg['ro_ch']),
            # "ro_cancel_gain":int(16000)
            "ro_cancel_gain":int(sweep_item2)

                   }
            
            # readout_cfg['ro_gain'] = 5000#int(sweep_item2)
            # readout_cfg['ro_gain'] = 12800#int(sweep_item2)
            # readout_cfg['ro_gain'] = int(8000*3)#int(sweep_item2)
            # readout_cfg['ro_gain'] = int(4000)#int(sweep_item2)
            readout_cfg['ro_gain'] = int(sweep_item)#int(sweep_item2)




            # readout_cfg['ro_gain'] = int(sweep_item2)

            # readout_cfg['ro_length'] = 1000#int(sweep_item2)
            readout_cfg['ro_length'] = 50000#int(sweep_item2)

            # readout_cfg['ro_length'] =int(sweep_item)
            # readout_cfg['adc_trig_offset'] = int(sweep_item)
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            readout_cfg['f_res'] = 46.8#sweep_item
            # readout_cfg['f_res'] = 302.5#sweep_item
            # readout_cfg['f_res'] = 375.4#sweep_item


            # readout_cfg['f_res'] = sweep_item
            
            # config['ro_gain'] = int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            config['relax_delay'] = 1
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR_with_canceling_tone.SingleShotProgram(soccfg, config,prePulse_ge=False)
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
        plt.title('fidelity, ro length %.1f us'%(readout_cfg['ro_length']*2.3/1000))
        plt.pcolormesh(X,Y,F_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('RO gain')
        plt.xlabel('RO canceling Power')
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
        plt.pcolormesh(X,Y,p_gg_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('RO gain')
        plt.xlabel('RO canceling Power')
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
        plt.pcolormesh(X,Y,p_ee_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('RO gain')
        plt.xlabel('RO canceling Power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_p_ee.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([X,Y,F_list.reshape(len(sweep_list),len(sweep_list2)),p_gg_list.reshape(len(sweep_list),len(sweep_list2)),p_ee_list.reshape(len(sweep_list),len(sweep_list2))])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_hist_sweep.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        
        


#%% SSR_with_canceling_tone_QND_check_without_initialization_readout
if 1: #single_shot_read
    from single_qubit import SSR_with_canceling_tone_QND_check
    
    # sweep_list2 = np.linspace(6.85e9, 6.87e9,1)   
    sweep_list = np.linspace(0, 100, 1) 
    # sweep_list2 = np.linspace(9500*3-4000,9500*3+4000,11)   #ro_length
    sweep_list2 = np.linspace(0,20000,1)   #ro_length
    sweep_list3 = np.linspace(0,16000,1)

    slope = 3e-7 # The one in RO photon estimation with qubit spec
    chi = 0.71 #MHz
    SNR_list = []    
    Signal_list = []
    Noise_list = []
    F_list = []
    
    gamp_list = []
    p_gg_list = []
    p_ee_list = []
    QND_g_list = []
    QND_e_list = []
    photon_list = []
    
    # set_thres = False
    set_thres = True
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # twpa_pump = instruments['twpa_pump']
    i = 0
    for sweep_item in sweep_list: 
        for sweep_item3 in sweep_list3: 
            # time.sleep(3)
            
            expt_cfg={
            "reps":10000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
            'cancel_ro_photon':False,
            "proxy_readout":False,
            "proxy_cancelation":False,
            # "proxy_cancel_gain":int(sweep_list2[i]),
            "proxy_cancel_gain":int(0),

            "proxy_cancel_phase":soccfg.deg2reg(100,gen_ch=hw_cfg['qubit_ch']),
            "proxy_power":int(sweep_item3),
            "ro_cancel_phase":soccfg.deg2reg(sweep_item,gen_ch=hw_cfg['qubit_ch']),
            # "ro_cancel_phase":soccfg.deg2reg(30,gen_ch=hw_cfg['qubit_ch']),

            # "ro_cancel_gain":int(16000)
            "ro_cancel_gain":int(5000),
            "kappa":0.7 #MHz
                   }
            i = i + 1
            
            # readout_cfg['ro_gain'] = 5000#int(sweep_item2)
            # readout_cfg['ro_gain'] = 12800#int(sweep_item2)
            # readout_cfg['ro_gain'] = int(8000*3)#int(sweep_item2)
            readout_cfg['ro_gain'] = int(5000)#int(sweep_item2)



            # readout_cfg['ro_gain'] = int(sweep_item2)

            # readout_cfg['ro_length'] = 1000#int(sweep_item2)
            readout_cfg['ro_length'] = 2000#int(sweep_item2)

            # readout_cfg['ro_length'] =int(sweep_item)
            # readout_cfg['adc_trig_offset'] = int(sweep_item)
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = 48.5#sweep_item
            # readout_cfg['f_res'] = 302.5#sweep_item
            # readout_cfg['f_res'] = 375.4#sweep_item


            # readout_cfg['f_res'] = sweep_item
            
            # config['ro_gain'] = int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            config['relax_delay'] = 600
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR_with_canceling_tone_QND_check.SingleShotProgram(soccfg, config,prePulse_ge=False)
            di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)
            
            fid, threshold, angle, g_rotate, e_rotate, P_gg, P_ee, QND_g, QND_e = hist_QND(data=[di0[0][::2], dq0[0][::2], di0[0][1::2], dq0[0][1::2], di0[1][::2], dq0[1][::2], di0[1][1::2], dq0[1][1::2]],  plot=True, ran=np.max(abs(di0)),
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
            if len(sweep_list) * len(sweep_list2) > 2:
                plt.close()
            print('Readout fidelity P(g|g) :', P_gg)
            print('Readout fidelity P(e|e) :', P_ee)
            
            if config["proxy_readout"]:
                print('Photon in proxy readout:',(config['proxy_power']**2)*slope/chi)
                photon_list.append((config['proxy_power']**2)*slope/chi)
            p_gg_list.append(P_gg)
            p_ee_list.append(P_ee)
            QND_g_list.append(QND_g)
            QND_e_list.append(QND_e)
        
        if photon_list != []:
            plt.figure()
            plt.plot(photon_list,QND_g_list,'r--',label='QND_g')
            plt.plot(photon_list,QND_e_list,'b--',label='QND_e')
            plt.xlabel('Photon number n')
            plt.ylabel('QND fidelity')
            plt.legend()
            plt.show()
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_QND_fidelity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            QA = np.concatenate([photon_list,QND_g_list, QND_e_list])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_QND_fidelity.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)



    F_list = np.asarray(F_list)
    gamp_list = np.asarray(gamp_list)
    p_gg_list = np.asarray(p_gg_list)
    p_ee_list = np.asarray(p_ee_list)
    QND_g_list = np.asarray(QND_g_list)
    QND_e_list = np.asarray(QND_e_list)
    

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
        plt.title('fidelity, ro gain %.1f'%readout_cfg['ro_gain'])
        plt.pcolormesh(X,Y,F_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('Phase')
        plt.xlabel('Canceling Power')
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
        plt.pcolormesh(X,Y,p_gg_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('Phase')
        plt.xlabel('Canceling Power')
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
        plt.pcolormesh(X,Y,p_ee_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('Phase')
        plt.xlabel('Canceling Power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_p_ee.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.title('QND_g')
        plt.pcolormesh(X,Y,QND_g_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('Phase')
        plt.xlabel('Canceling Power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_QND_g.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.title('QND_e')
        plt.pcolormesh(X,Y,QND_e_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('Phase')
        plt.xlabel('Canceling Power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_QND_e.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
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

#%% SSR_with_canceling_tone_QND_check_three_readouts_perfect_initialization
if 1: #single_shot_read
    from single_qubit import SSR_with_canceling_tone_three_readouts
    
    # sweep_list2 = np.linspace(6.85e9, 6.87e9,1)   
    sweep_list = np.linspace(0, 100, 1) 
    # sweep_list2 = np.linspace(9500*3-4000,9500*3+4000,11)   #ro_length
    # sweep_list2 = np.linspace(0,20000,41)   #ro_length
    # sweep_list3 = np.linspace(0,16000,41)
    sweep_list2 = np.linspace(30000,0,16)   #ro_length
    sweep_list3 = np.linspace(30000,0,16)

    slope = 3e-7 # The one in RO photon estimation with qubit spec
    chi = 0.71 #MHz
    SNR_list = []    
    Signal_list = []
    Noise_list = []
    F_list = []
    
    gamp_list = []
    p_gg_list = []
    p_ee_list = []
    QND_g_list = []
    QND_e_list = []
    QND_list = []
    photon_list = []
    
    # set_thres = False
    set_thres = False
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # twpa_pump = instruments['twpa_pump']
    i = 0
    for sweep_item2 in sweep_list2: 
        for sweep_item3 in sweep_list3: 
            # time.sleep(3)
            
            expt_cfg={
            "reps":20000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
            'cancel_ro_photon':False,
            "proxy_readout":True,
            "proxy_cancelation":True,
            # "proxy_cancel_gain":int(sweep_list2[i]),
            "proxy_cancel_gain":int(sweep_item2),
            "proxy_cancel_phase":soccfg.deg2reg(0,gen_ch=hw_cfg['qubit_ch']),
            # "proxy_cancel_phase":soccfg.deg2reg(100,gen_ch=hw_cfg['qubit_ch']),
            "proxy_power":int(sweep_item3),
            # "ro_cancel_phase":soccfg.deg2reg(sweep_item,gen_ch=hw_cfg['qubit_ch']),
            "ro_cancel_phase":soccfg.deg2reg(30,gen_ch=hw_cfg['qubit_ch'])+config["ro_phase"],

            # "ro_cancel_gain":int(16000)
            "ro_cancel_gain":int(5000),
            "kappa":0.7 #MHz
                   }
            i = i + 1
            
            # readout_cfg['ro_gain'] = 5000#int(sweep_item2)
            # readout_cfg['ro_gain'] = 12800#int(sweep_item2)
            # readout_cfg['ro_gain'] = int(8000*3)#int(sweep_item2)
            readout_cfg['ro_gain'] = int(4000)#int(sweep_item2)



            # readout_cfg['ro_gain'] = int(sweep_item2)

            # readout_cfg['ro_length'] = 1000#int(sweep_item2)
            readout_cfg['ro_length'] = 2000#int(sweep_item2)

            # readout_cfg['ro_length'] =int(sweep_item)
            # readout_cfg['adc_trig_offset'] = int(sweep_item)
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = 48.5#sweep_item
            # readout_cfg['f_res'] = 302.5#sweep_item
            # readout_cfg['f_res'] = 375.4#sweep_item


            # readout_cfg['f_res'] = sweep_item
            
            # config['ro_gain'] = int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            config['relax_delay'] = 600
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR_with_canceling_tone_three_readouts.SingleShotProgram(soccfg, config,prePulse_ge=False)
            di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)
            
            fid, threshold, angle, g_rotate, e_rotate, P_gg, P_ee, QND_g, QND_e = hist_QND_three_readouts(data=[di0[0][::3], dq0[0][::3], di0[0][1::3], dq0[0][1::3], di0[0][2::3], dq0[0][2::3], di0[1][::3], dq0[1][::3], di0[1][1::3], dq0[1][1::3], di0[1][2::3], dq0[1][2::3]],  plot=True, ran=np.max(abs(di0)),
                                                title = None, for_active_reset=False, threshold = config['threshold'], theta = soccfg.reg2deg(-readout_cfg["ro_phase"]*180/np.pi, gen_ch=0),
                                                proxy_power = config['proxy_power'], proxy_cancel_gain = config['proxy_cancel_gain'])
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
            if len(sweep_list) * len(sweep_list2) > 2:
                plt.close()
            print('Readout fidelity P(g|g) :', P_gg)
            print('Readout fidelity P(e|e) :', P_ee)
            
            if config["proxy_readout"]:
                print('Photon in proxy readout:',(config['proxy_power']**2)*slope/chi)
                photon_list.append((config['proxy_power']**2)*slope/chi)
            p_gg_list.append(P_gg)
            p_ee_list.append(P_ee)
            QND_g_list.append(QND_g)
            QND_e_list.append(QND_e)
            QND_list.append(0.5*(QND_g+QND_e))
        
        # if photon_list != []:
        #     plt.figure()
        #     plt.plot(photon_list,QND_g_list,'r--',label='QND_g')
        #     plt.plot(photon_list,QND_e_list,'b--',label='QND_e')
        #     plt.xlabel('Photon number n')
        #     plt.ylabel('QND fidelity')
        #     plt.legend()
        #     plt.show()
            
        #     date = time.localtime()
        #     fn = os.path.join(r'C:\_Data', 'images/%s_QND_fidelity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        #     fdir = os.path.split(fn)[0]
        #     if not os.path.isdir(fdir):
        #         os.makedirs(fdir)
        #     kwargs = dict()
        #     plt.savefig(fn, **kwargs)
            
        #     QA = np.concatenate([photon_list,QND_g_list, QND_e_list])
        #     fn1 = os.path.join(r'C:\_Data', 'datas/%s_QND_fidelity.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        #     fdir = os.path.split(fn1)[0]
        #     if not os.path.isdir(fdir):
        #         os.makedirs(fdir)
        #     kwargs = dict()
        #     np.savetxt(fn1, QA)
        
    # F_list[0] = None
    # gamp_list[0] = None
    # p_gg_list[0] = None
    # p_ee_list[0] = None
    # QND_g_list[0] = None
    # QND_e_list[0] = None
    # QND_list[0] = None



    F_list = np.asarray(F_list)
    gamp_list = np.asarray(gamp_list)
    p_gg_list = np.asarray(p_gg_list)
    p_ee_list = np.asarray(p_ee_list)
    QND_g_list = np.asarray(QND_g_list)
    QND_e_list = np.asarray(QND_e_list)
    QND_list = np.asarray(QND_list)

    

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
        
    if len(sweep_list2)>2 and len(sweep_list3)>2:
        plt.figure()
        # plt.subplot(211)
        # # plt.plot(sweep_list,Signal_list, label = 'Signal')
        # # plt.plot(sweep_list,Noise_list, label = 'Noise')
        # X,Y = np.meshgrid(sweep_list2,sweep_list3)
        X,Y = np.meshgrid(sweep_list3,sweep_list2)

        # X,Y = np.meshgrid(sweep_list,sweep_list2)

        # plt.title('SNR')
        # plt.pcolormesh(X,Y,SNR_list.reshape(len(sweep_list),len(sweep_list2)))
        # plt.colorbar()
        # plt.subplot(212)
        plt.title('fidelity, ro gain %.1f'%readout_cfg['ro_gain'])
        plt.pcolormesh(X,Y,F_list.reshape(len(sweep_list2),len(sweep_list3)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.xlabel('Proxy cancelation power')
        plt.ylabel('Proxy Power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_sweep_fidelity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.figure()
        # X,Y = np.meshgrid(sweep_list2,sweep_list)

        plt.title('p_gg')
        plt.pcolormesh(X,Y,p_gg_list.reshape(len(sweep_list2),len(sweep_list3)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.xlabel('Proxy cancelation power')
        plt.ylabel('Proxy Power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_p_gg.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.figure()
        # X,Y = np.meshgrid(sweep_list2,sweep_list)

        plt.title('p_ee')
        plt.pcolormesh(X,Y,p_ee_list.reshape(len(sweep_list2),len(sweep_list3)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.xlabel('Proxy cancelation power')
        plt.ylabel('Proxy Power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_p_ee.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.figure()

        plt.title('QND_g')
        plt.pcolormesh(X,Y,QND_g_list.reshape(len(sweep_list2),len(sweep_list3)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.xlabel('Proxy cancelation power')
        plt.ylabel('Proxy Power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_QND_g.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.figure()
        plt.title('QND_e')
        plt.pcolormesh(X,Y,QND_e_list.reshape(len(sweep_list2),len(sweep_list3)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.xlabel('Proxy cancelation power')
        plt.ylabel('Proxy Power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_QND_e.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.figure()
        plt.title('QNDness')
        plt.pcolormesh(X,Y,QND_list.reshape(len(sweep_list2),len(sweep_list3)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.xlabel('Proxy cancelation power')
        plt.ylabel('Proxy Power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_QNDness.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        
        # F_list = np.asarray(F_list)
        # gamp_list = np.asarray(gamp_list)
        # p_gg_list = np.asarray(p_gg_list)
        # p_ee_list = np.asarray(p_ee_list)
        # QND_g_list = np.asarray(QND_g_list)
        # QND_e_list = np.asarray(QND_e_list)
        # QND_list = np.asarray(QND_list)
        
        QA = np.concatenate([X,Y,F_list.reshape(len(sweep_list2),len(sweep_list3)),p_gg_list.reshape(len(sweep_list2),len(sweep_list3)),p_ee_list.reshape(len(sweep_list2),len(sweep_list3)),QND_g_list.reshape(len(sweep_list2),len(sweep_list3)),QND_e_list.reshape(len(sweep_list2),len(sweep_list3)),QND_list.reshape(len(sweep_list2),len(sweep_list3))])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_hist_sweep.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        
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
        
#%% SSR_with_canceling_tone_QND_check_perfect_initialization_need_confusion_matrix
if 1: #single_shot_read
    from single_qubit import SSR_with_canceling_tone_two_readouts_need_confusion_matrix
    from single_qubit import SSR_with_canceling_tone

    

    for i in range(1):
        # sweep_list2 = np.linspace(6.85e9, 6.87e9,1)   
        sweep_list = np.linspace(0, 100, 1) 
        # sweep_list2 = np.linspace(9500*3-4000,9500*3+4000,11)   #ro_length
        # sweep_list2 = np.linspace(0,20000,41)   #ro_length
        # sweep_list3 = np.linspace(0,16000,41)
        # sweep_list2 = np.linspace(32000,0,33)   #ro_length
        # sweep_list3 = np.linspace(0,350,36)
        # sweep_list2 = np.linspace(-5000,-32000,81)   # Q
        # sweep_list3 = np.linspace(-20000,10000,81)   # I
        # sweep_list2 = np.linspace(-10000,-26000,51)   # Q
        # sweep_list3 = np.linspace(-13000,3000,51)   # I
        sweep_list2 = np.linspace(-15000,-21000,101)   # Q
        sweep_list3 = np.linspace(-8000,-3000,101)   # I
        # sweep_list2 = np.linspace(-15000,-30000,1)   # Q
        # sweep_list3 = np.linspace(0,6000,1)   # I
        # sweep_list2 = np.linspace(-19350,-30000,1)   # Q
        # sweep_list3 = np.linspace(-4814,6000,1)   # I
        
        # sweep_list2 = np.linspace(-15000,-21000,51)   # Q
        # sweep_list3 = np.linspace(-8000,-3000,51)   # I
    
        slope = 2.8e-7 # The one in RO photon estimation with qubit spec
        # chi = 0.71 #MHz
        chi = 2.5 #MHz
    
        SNR_list = []    
        Signal_list = []
        Noise_list = []
        F_list = []
        
        # gamp_list = []
        # p_gg_list = []
        # p_ee_list = []
        QND_g_list = []
        QND_e_list = []
        QND_list = []
        photon_list = []

        # contrast_readout = False
        contrast_readout = True
        state_preparation_readout = False
        gaussian_ramp_proxy = False
        gaussian_ramp_ro = False
    
        
        # set_thres = False
        # set_thres = False
        # from mclient import instruments
        # WindFreak =instruments['WindFreak']
        # twpa_pump = instruments['twpa_pump']
        # i = 0
        for sweep_item2 in sweep_list2: 
            set_thres = True
            expt_cfg={
            "reps":9000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
            'cancel_ro_photon':False,
            "ro_cancel_phase":soccfg.deg2reg(sweep_item,gen_ch=hw_cfg['qubit_ch']),
            # "ro_cancel_gain":int(16000)
            "ro_cancel_gain":int(sweep_item2)
                   }
            
            # config['ro_gain'] = int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            config['relax_delay'] = 30
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR_with_canceling_tone.SingleShotProgram(soccfg, config,prePulse_ge=False, gaussian_ramp_ro = gaussian_ramp_ro)
            di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)
            
            fid, threshold, angle, g_rotate, e_rotate, P_gg, P_ee = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0))-np.min(abs(di0)),
                                                title = None, for_active_reset=False)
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
    
            print('P(g|g) :', P_gg)
            print('P(e|e) :', P_ee)
    
            
            for sweep_item3 in sweep_list3: 
                set_thres = False
                # time.sleep(3)
                proxy_cancel_gain = int(np.sqrt(sweep_item2**2+sweep_item3**2))
                proxy_cancel_phase = np.angle(sweep_item3+sweep_item2*1j)*180/np.pi    
    
                if proxy_cancel_gain > 32000:
                    QND_g_list.append(None)
                    QND_e_list.append(None)
                    QND_list.append(None)
                    continue
                
                expt_cfg={
                "reps":9000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
                'cancel_ro_photon':False,
                "proxy_readout":True,
                "proxy_cancelation":True,
                # "proxy_cancel_gain":int(sweep_list2[i]),
                # "proxy_cancel_gain":int(sweep_item2),
                "proxy_cancel_gain":int(proxy_cancel_gain),
                # "proxy_cancel_phase":soccfg.deg2reg(sweep_item3,gen_ch=hw_cfg['qubit_ch']),
                "proxy_cancel_phase":soccfg.deg2reg(proxy_cancel_phase,gen_ch=hw_cfg['qubit_ch']),
    
                # "proxy_cancel_phase":soccfg.deg2reg(100,gen_ch=hw_cfg['qubit_ch']),
                "proxy_power":int(32000),
                # "ro_cancel_phase":soccfg.deg2reg(sweep_item,gen_ch=hw_cfg['qubit_ch']),
                "ro_cancel_phase":soccfg.deg2reg(30,gen_ch=hw_cfg['qubit_ch'])+config["ro_phase"],
    
                # "ro_cancel_gain":int(16000)
                "ro_cancel_gain":int(5000),
                "contrast_readout": contrast_readout,
                "kappa":12.2, #MHz,
                "proxy_time":0, # clock ticks
                "proxy_cancel_time":0, # clock ticks
                "state_preparation_readout":state_preparation_readout
                       }
                # i = i + 1
                
                # readout_cfg['ro_gain'] = 5000#int(sweep_item2)
                # readout_cfg['ro_gain'] = 12800#int(sweep_item2)
                # readout_cfg['ro_gain'] = int(8000*3)#int(sweep_item2)
                # readout_cfg['ro_gain'] = int(5000)#int(sweep_item2)
    
    
    
                # readout_cfg['ro_gain'] = int(sweep_item2)
    
                # readout_cfg['ro_length'] = 1000#int(sweep_item2)
                # readout_cfg['ro_length'] = 2000#int(sweep_item2)
    
                # readout_cfg['ro_length'] =int(sweep_item)
                # readout_cfg['adc_trig_offset'] = int(sweep_item)
                # 
               
                # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
                # twpa_pump.do_set_power(sweep_item)
                # twpa_pump.do_set_frequency(sweep_item2)
                # readout_cfg['f_res'] = 48.5#sweep_item
                # readout_cfg['f_res'] = 302.5#sweep_item
                # readout_cfg['f_res'] = 375.4#sweep_item
    
    
                # readout_cfg['f_res'] = sweep_item
                
                # config['ro_gain'] = int(sweep_item2)
                config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
                config['relax_delay'] = 30
                if set_thres:
                    config["ro_phase"] = 0
                print(config)
                ssp=SSR_with_canceling_tone_two_readouts_need_confusion_matrix.SingleShotProgram(soccfg, config, prePulse_ge=False, gaussian_ramp_ro=gaussian_ramp_ro, gaussian_ramp_proxy=gaussian_ramp_proxy)
                di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)
                
                if state_preparation_readout:
                    if not contrast_readout:
                        QND_g, QND_e = hist_QND_given_confusion(data=[di0[0][::2], dq0[0][::2], di0[0][1::2], dq0[0][1::2], di0[1][::2], dq0[1][::2], di0[1][1::2], dq0[1][1::2]],  plot=True, ran=np.max(abs(di0))-np.min(abs(di0)),
                                                            title = None, for_active_reset=False, threshold = config['threshold'],# theta = soccfg.reg2deg(-readout_cfg["ro_phase"]*180/np.pi, gen_ch=0),
                                                            proxy_cancel_phase = soccfg.reg2deg(config['proxy_cancel_phase'], gen_ch=0), proxy_cancel_gain = config['proxy_cancel_gain'], P_gg = P_gg, P_ee = P_ee)
                                                        # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
                    elif contrast_readout:
                        QND_g, QND_e = hist_QND_given_confusion_contrast_readout(data=[di0[0][::4], dq0[0][::4], di0[0][1::4], dq0[0][1::4], di0[0][2::4], dq0[0][2::4], di0[0][3::4], dq0[0][3::4], di0[1][::4], dq0[1][::4], di0[1][1::4], dq0[1][1::4], di0[1][2::4], dq0[1][2::4], di0[1][3::4], dq0[1][3::4]],  plot=True, ran=np.max(abs(di0))-np.min(abs(di0)),
                                                            title = None, for_active_reset=False, threshold = config['threshold'],# theta = soccfg.reg2deg(-readout_cfg["ro_phase"]*180/np.pi, gen_ch=0),
                                                            proxy_cancel_phase = soccfg.reg2deg(config['proxy_cancel_phase'], gen_ch=0), proxy_cancel_gain = config['proxy_cancel_gain'], P_gg = P_gg, P_ee = P_ee,
                                                            MIST = 'e')
                        
                else:
                    if not contrast_readout:
                        QND_g, QND_e = hist_QND_given_confusion_no_state_preparation(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0))-np.min(abs(di0)),
                                                            title = None, for_active_reset=False, threshold = config['threshold'],# theta = soccfg.reg2deg(-readout_cfg["ro_phase"]*180/np.pi, gen_ch=0),
                                                            proxy_cancel_phase = soccfg.reg2deg(config['proxy_cancel_phase'], gen_ch=0), proxy_cancel_gain = config['proxy_cancel_gain'], P_gg = P_gg, P_ee = P_ee)
                                                        # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
                    elif contrast_readout:
                        QND_g, QND_e = hist_QND_given_confusion_contrast_readout_no_state_preparation(data=[di0[0][::2], dq0[0][::2], di0[0][1::2], dq0[0][1::2], di0[1][::2], dq0[1][::2], di0[1][1::2], dq0[1][1::2]],  plot=True, ran=np.max(abs(di0))-np.min(abs(di0)),
                                                            title = None, for_active_reset=False, threshold = config['threshold'],# theta = soccfg.reg2deg(-readout_cfg["ro_phase"]*180/np.pi, gen_ch=0),
                                                            proxy_cancel_phase = soccfg.reg2deg(config['proxy_cancel_phase'], gen_ch=0), proxy_cancel_gain = config['proxy_cancel_gain'], P_gg = P_gg, P_ee = P_ee,
                                                            MIST = 'e')
                
                
                if len(sweep_list)*len(sweep_list2)>2:                
                    plt.close('all')
    
                if set_thres is False:
                    g_average = np.average(di0[0]) + 1j * np.average(dq0[0])
                    e_average = np.average(di0[1]) + 1j * np.average(dq0[1])
                    # print(f'g_average = {np.average(di0[0]) + 1j * np.average(dq0[0])}')
                    # print(f'e_average = {np.average(di0[1]) + 1j * np.average(dq0[1])}')
                    
                    
                else:
                    g_average = g_rotate
                    e_average = e_rotate    
                    # print(f'g_average = {g_rotate}')
                    # print(f'e_average = {e_rotate}')
                    # print(f'"ro_phase" : {soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)}')
                # print('g amp :',np.abs(g_rotate))
                # print('fidelity :', fid)
                # print('angle :', angle)
                # print('threshold:',threshold)
                # F_list.append(fid)
                # gamp_list.append(np.abs(g_rotate))
                    
                if set_thres:
                    readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
                    readout_cfg["threshold"]=threshold
                if len(sweep_list) * len(sweep_list2) > 2:
                    plt.close()
                # print('Readout fidelity P(g|g) :', P_gg)
                # print('Readout fidelity P(e|e) :', P_ee)
                
                if config["proxy_readout"]:
                    print('Photon in proxy readout:',(config['proxy_power']**2)*slope/chi)
                    photon_list.append((config['proxy_power']**2)*slope/chi)
                # p_gg_list.append(P_gg)
                # p_ee_list.append(P_ee)
                QND_g_list.append(QND_g)
                QND_e_list.append(QND_e)
                QND_list.append(0.5*(QND_g+QND_e))
                
                if len(sweep_list3)>1:
                    plt.close('all')
            
            # if photon_list != []:
            #     plt.figure()
            #     plt.plot(photon_list,QND_g_list,'r--',label='QND_g')
            #     plt.plot(photon_list,QND_e_list,'b--',label='QND_e')
            #     plt.xlabel('Photon number n')
            #     plt.ylabel('QND fidelity')
            #     plt.legend()
            #     plt.show()
                
            #     date = time.localtime()
            #     fn = os.path.join(r'C:\_Data', 'images/%s_QND_fidelity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            #     fdir = os.path.split(fn)[0]
            #     if not os.path.isdir(fdir):
            #         os.makedirs(fdir)
            #     kwargs = dict()
            #     plt.savefig(fn, **kwargs)
                
            #     QA = np.concatenate([photon_list,QND_g_list, QND_e_list])
            #     fn1 = os.path.join(r'C:\_Data', 'datas/%s_QND_fidelity.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            #     fdir = os.path.split(fn1)[0]
            #     if not os.path.isdir(fdir):
            #         os.makedirs(fdir)
            #     kwargs = dict()
            #     np.savetxt(fn1, QA)
            
        # F_list[0] = None
        # gamp_list[0] = None
        # p_gg_list[0] = None
        # p_ee_list[0] = None
        # QND_g_list[0] = None
        # QND_e_list[0] = None
        # QND_list[0] = None
    
    
    
        # F_list = np.asarray(F_list)
        # gamp_list = np.asarray(gamp_list)
        # p_gg_list = np.asarray(p_gg_list)
        # p_ee_list = np.asarray(p_ee_list)
        QND_g_list = np.asarray(QND_g_list, dtype = float)
        QND_e_list = np.asarray(QND_e_list, dtype = float)
        QND_list = np.asarray(QND_list, dtype = float)
    
        
    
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
            
        if len(sweep_list2)>2 and len(sweep_list3)>2:
            plt.figure()
            # real = sweep_list2*np.cos(sweep_list3)
            # imag = sweep_list2*np.sin(sweep_list3)
    
            # plt.subplot(211)
            # # plt.plot(sweep_list,Signal_list, label = 'Signal')
            # # plt.plot(sweep_list,Noise_list, label = 'Noise')
            # X,Y = np.meshgrid(sweep_list2,sweep_list3)
            X,Y = np.meshgrid(sweep_list3,sweep_list2)
    
            # X,Y = np.meshgrid(sweep_list,sweep_list2)
    
            # plt.title('SNR')
            # plt.pcolormesh(X,Y,SNR_list.reshape(len(sweep_list),len(sweep_list2)))
            # plt.colorbar()
            # plt.subplot(212)
            # plt.title('fidelity, ro gain %.1f, proxy gain %.1f'%(readout_cfg['ro_gain'],config["proxy_power"]))
            # plt.pcolormesh(X,Y,F_list.reshape(len(sweep_list2),len(sweep_list3)))
            # plt.colorbar()
            # # plt.plot(sweep_list,F_list, label = 'fidelity')
            # # plt.xlabel('pump_freq')
            # # plt.ylabel('pump_power')
            # plt.xlabel('Drive tone I')
            # plt.ylabel('Drive tone Q')
            # plt.legend()
            
            # date = time.localtime()
            # fn = os.path.join(r'C:\_Data', 'images/%s_sweep_fidelity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            # fdir = os.path.split(fn)[0]
            # if not os.path.isdir(fdir):
            #     os.makedirs(fdir)
            # kwargs = dict()
            # plt.savefig(fn, **kwargs)
            
            # plt.figure()
            # # X,Y = np.meshgrid(sweep_list2,sweep_list)
    
            # plt.title('p_gg, ro gain %.1f, proxy gain %.1f'%(readout_cfg['ro_gain'],config["proxy_power"]))
            # plt.pcolormesh(X,Y,p_gg_list.reshape(len(sweep_list2),len(sweep_list3)))
            # plt.colorbar()
            # # plt.plot(sweep_list,F_list, label = 'fidelity')
            # # plt.xlabel('pump_freq')
            # # plt.ylabel('pump_power')
            # plt.xlabel('Drive tone I')
            # plt.ylabel('Drive tone Q')
            # plt.legend()
            
            # date = time.localtime()
            # fn = os.path.join(r'C:\_Data', 'images/%s_p_gg.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            # fdir = os.path.split(fn)[0]
            # if not os.path.isdir(fdir):
            #     os.makedirs(fdir)
            # kwargs = dict()
            # plt.savefig(fn, **kwargs)
            
            # plt.figure()
            # # X,Y = np.meshgrid(sweep_list2,sweep_list)
    
            # plt.title('p_ee, ro gain %.1f, proxy gain %.1f'%(readout_cfg['ro_gain'],config["proxy_power"]))
            # plt.pcolormesh(X,Y,p_ee_list.reshape(len(sweep_list2),len(sweep_list3)))
            # plt.colorbar()
            # # plt.plot(sweep_list,F_list, label = 'fidelity')
            # # plt.xlabel('pump_freq')
            # # plt.ylabel('pump_power')
            # plt.xlabel('Drive tone I')
            # plt.ylabel('Drive tone Q')
            # plt.legend()
            
            # date = time.localtime()
            # fn = os.path.join(r'C:\_Data', 'images/%s_p_ee.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            # fdir = os.path.split(fn)[0]
            # if not os.path.isdir(fdir):
            #     os.makedirs(fdir)
            # kwargs = dict()
            # plt.savefig(fn, **kwargs)
            
            plt.figure()
    
            plt.title('QND_g, ro gain %.1f, proxy gain %.1f'%(readout_cfg['ro_gain'],config["proxy_power"]))
            plt.pcolormesh(X,Y,QND_g_list.reshape(len(sweep_list2),len(sweep_list3)))
            plt.colorbar()
            # plt.plot(sweep_list,F_list, label = 'fidelity')
            # plt.xlabel('pump_freq')
            # plt.ylabel('pump_power')
            plt.xlabel('Drive tone I')
            plt.ylabel('Drive tone Q')
            # plt.legend()
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_QND_g.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            plt.figure()
            plt.title('QND_e, ro gain %.1f, proxy gain %.1f'%(readout_cfg['ro_gain'],config["proxy_power"]))
            plt.pcolormesh(X,Y,QND_e_list.reshape(len(sweep_list2),len(sweep_list3)))
            plt.colorbar()
            # plt.plot(sweep_list,F_list, label = 'fidelity')
            # plt.xlabel('pump_freq')
            # plt.ylabel('pump_power')
            plt.xlabel('Drive tone I')
            plt.ylabel('Drive tone Q')
            # plt.legend()
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_QND_e.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            plt.figure()
            plt.title('QNDness, ro gain %.1f, proxy gain %.1f'%(readout_cfg['ro_gain'],config["proxy_power"]))
            plt.pcolormesh(X,Y,QND_list.reshape(len(sweep_list2),len(sweep_list3)))
            plt.colorbar()
            # plt.plot(sweep_list,F_list, label = 'fidelity')
            # plt.xlabel('pump_freq')
            # plt.ylabel('pump_power')
            plt.xlabel('Drive tone I')
            plt.ylabel('Drive tone Q')
            # plt.legend()
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_QNDness.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            # F_list = np.asarray(F_list)
            # gamp_list = np.asarray(gamp_list)
            # p_gg_list = np.asarray(p_gg_list)
            # p_ee_list = np.asarray(p_ee_list)
            # QND_g_list = np.asarray(QND_g_list)
            # QND_e_list = np.asarray(QND_e_list)
            # QND_list = np.asarray(QND_list)
            
            QA = np.concatenate([X,Y,QND_g_list.reshape(len(sweep_list2),len(sweep_list3)),QND_e_list.reshape(len(sweep_list2),len(sweep_list3)),QND_list.reshape(len(sweep_list2),len(sweep_list3))])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_hist_sweep.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)
            
            
            # from scipy.optimize import curve_fit
            
            # Z = QND_e_list.reshape(len(sweep_list2),len(sweep_list3))
            # # === Step 1: Average Z values along Y (for each X) and along X (for each Y) ===
            # avg_z_x = np.mean(Z, axis=1)   # shape: (len(x),)
            # avg_z_y = np.mean(Z, axis=0)   # shape: (len(y),)
            # x = X[0]
            # y = Y[:,0]
            
            # # === Step 2: Define a Gaussian model ===
            # def gaussian(x, A, x0, sigma, offset):
            #     return A * np.exp(-(x - x0)**2 / (2 * sigma**2)) + offset
            
            # # === Step 3: Fit the X profile (avg_z_x vs x) ===
            # A_guess_x = np.max(avg_z_x) - np.min(avg_z_x)
            # x0_guess_x = x[np.argmax(avg_z_x)]
            # sigma_guess_x = np.std(x)
            # offset_guess_x = np.min(avg_z_x)
            
            # popt_x, _ = curve_fit(
            #     gaussian,
            #     x,
            #     avg_z_x,
            #     p0=[A_guess_x, x0_guess_x, sigma_guess_x, offset_guess_x]
            # )
            
            # # === Step 4: Fit the Y profile (avg_z_y vs y) ===
            # A_guess_y = np.max(avg_z_y) - np.min(avg_z_y)
            # x0_guess_y = y[np.argmax(avg_z_y)]
            # sigma_guess_y = np.std(y)
            # offset_guess_y = np.min(avg_z_y)
            
            # popt_y, _ = curve_fit(
            #     gaussian,
            #     y,
            #     avg_z_y,
            #     p0=[A_guess_y, x0_guess_y, sigma_guess_y, offset_guess_y]
            # )
            
            # # === Step 5: Enforce shared sigma ===
            # sigma_shared = (popt_x[2] + popt_y[2]) / 2
            
            # # Redefine Gaussian with fixed sigma
            # def gaussian_fixed_sigma(x, A, x0, offset):
            #     return A * np.exp(-(x - x0)**2 / (2 * sigma_shared**2)) + offset
            
            # # Refit X with shared sigma
            # popt_x_fixed, _ = curve_fit(
            #     gaussian_fixed_sigma,
            #     x,
            #     avg_z_x,
            #     p0=[popt_x[0], popt_x[1], popt_x[3]]
            # )
            
            # # Refit Y with shared sigma
            # popt_y_fixed, _ = curve_fit(
            #     gaussian_fixed_sigma,
            #     y,
            #     avg_z_y,
            #     p0=[popt_y[0], popt_y[1], popt_y[3]]
            # )
            
            # # === Step 6: Extract final results ===
            # x0 = popt_x_fixed[1]
            # y0 = popt_y_fixed[1]
            # radius = sigma_shared
            
            # print(f"Fitted circle center: ({x0:.3f}, {y0:.3f}), radius: {radius:.3f}")
            
            # # === Step 7: Plot 2D Z map and fitted circle ===
            # plt.figure(figsize=(6, 5))
            # pc = plt.pcolormesh(X, Y, Z, shading='auto', cmap='viridis')
            # plt.colorbar(pc, label='Z')
            
            # plt.gca().add_patch(
            #     plt.Circle((x0, y0), radius, color='red', fill=False, linewidth=2, label='Fitted Circle')
            # )
            
            # plt.title("Z Map with Fitted Circle")
            # plt.xlabel("X")
            # plt.ylabel("Y")
            # plt.legend()
            # plt.axis('equal')
            # plt.tight_layout()
            # plt.show()
            
            # # === Step 8: Plot X profile and fit ===
            # plt.figure(figsize=(6, 3))
            # plt.plot(x, avg_z_x, 'bo', label='Avg Z vs X')
            # plt.plot(x, gaussian_fixed_sigma(x, *popt_x_fixed), 'r-', label='Gaussian Fit')
            # plt.xlabel("X")
            # plt.ylabel("Avg Z")
            # plt.title("X Profile Gaussian Fit")
            # plt.legend()
            # plt.tight_layout()
            # plt.show()
            
            # # === Step 9: Plot Y profile and fit ===
            # plt.figure(figsize=(6, 3))
            # plt.plot(y, avg_z_y, 'go', label='Avg Z vs Y')
            # plt.plot(y, gaussian_fixed_sigma(y, *popt_y_fixed), 'r-', label='Gaussian Fit')
            # plt.xlabel("Y")
            # plt.ylabel("Avg Z")
            # plt.title("Y Profile Gaussian Fit")
            # plt.legend()
            # plt.tight_layout()
            # plt.show()
            from scipy.optimize import minimize
    
            Z = QND_g_list.reshape(len(sweep_list2),len(sweep_list3))
            x = X[0]
            y = Y[:,0]
            
            # fixed_radius = 1760  # You choose this
            fixed_radius = 7000  # You choose this
    
            dx = x[1] - x[0]
            dy = y[1] - y[0]
            
            # === Precompute mesh coordinates for distance mask calculation ===
            xy_points = np.stack([X.ravel(), Y.ravel()], axis=1)
            
            # === Define objective: negative of sum of Z inside the circle ===
            def neg_sum_in_circle(center):
                x0, y0 = center
                dist_sq = (xy_points[:, 0] - x0)**2 + (xy_points[:, 1] - y0)**2
                inside_mask = dist_sq <= fixed_radius**2
                z_inside = Z.ravel()[inside_mask]
                return -np.sum(z_inside)
            
            # === Initial guess: center of domain ===
            # x0_init = (x[0] + x[-1]) / 2
            # y0_init = (y[0] + y[-1]) / 2
            x0_init = -5100
            y0_init = -18300
            
            # === Run optimization ===
            result = minimize(
                neg_sum_in_circle,
                x0=[x0_init, y0_init],
                method='Nelder-Mead',
                options={'xatol': 1e-3, 'fatol': 1e-3}
            )
            
            opt_center = result.x
            x_opt, y_opt = opt_center
            print(f"Optimized center: ({x_opt:.3f}, {y_opt:.3f}), fixed radius: {fixed_radius}")
            
            # === Plot result ===
            plt.figure(figsize=(6, 5))
            pc = plt.pcolormesh(X, Y, Z, shading='auto', cmap='viridis')
            plt.colorbar(pc, label='Z')
            
            circle = plt.Circle((x_opt, y_opt), fixed_radius, color='red', fill=False, linewidth=2)
            plt.gca().add_patch(circle)
            
            plt.title("Fixed-Radius Circle Positioned to Maximize Z Sum")
            plt.xlabel("X")
            plt.ylabel("Y")
            plt.axis('equal')
            plt.tight_layout()
            plt.show()

 #%% SSR_with_canceling_tone_e_population_check_with_pi_pulse
if 1: #single_shot_read
    from single_qubit import SSR_with_canceling_tone_QND_check
    
    # sweep_list2 = np.linspace(6.85e9, 6.87e9,1)   
    sweep_list = np.linspace(0, 100, 1) 
    # sweep_list2 = np.linspace(9500*3-4000,9500*3+4000,11)   #ro_length
    sweep_list2 = np.linspace(0,20000,1)   #ro_length
    sweep_list3 = np.linspace(0,16000,1)

    slope = 3e-7 # The one in RO photon estimation with qubit spec
    chi = 0.71 #MHz
    SNR_list = []    
    Signal_list = []
    Noise_list = []
    F_list = []
    
    gamp_list = []
    p_gg_list = []
    p_ee_list = []
    QND_g_list = []
    QND_e_list = []
    photon_list = []
    
    # set_thres = False
    set_thres = False
    # from mclient import instruments
    # WindFreak =instruments['WindFreak']
    # twpa_pump = instruments['twpa_pump']
    i = 0
    for sweep_item in sweep_list: 
        for sweep_item3 in sweep_list3: 
            # time.sleep(3)
            
            expt_cfg={
            "reps":10000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
            'cancel_ro_photon':False,
            "proxy_readout":False,
            "proxy_cancelation":False,
            # "proxy_cancel_gain":int(sweep_list2[i]),
            "proxy_cancel_gain":int(0),

            "proxy_cancel_phase":soccfg.deg2reg(100,gen_ch=hw_cfg['qubit_ch']),
            "proxy_power":int(sweep_item3),
            "ro_cancel_phase":soccfg.deg2reg(sweep_item,gen_ch=hw_cfg['qubit_ch']),
            # "ro_cancel_phase":soccfg.deg2reg(30,gen_ch=hw_cfg['qubit_ch']),

            # "ro_cancel_gain":int(16000)
            "ro_cancel_gain":int(5000),
            "kappa":0.7 #MHz
                   }
            i = i + 1
            
            # readout_cfg['ro_gain'] = 5000#int(sweep_item2)
            # readout_cfg['ro_gain'] = 12800#int(sweep_item2)
            # readout_cfg['ro_gain'] = int(8000*3)#int(sweep_item2)
            readout_cfg['ro_gain'] = int(5000)#int(sweep_item2)



            # readout_cfg['ro_gain'] = int(sweep_item2)

            # readout_cfg['ro_length'] = 1000#int(sweep_item2)
            readout_cfg['ro_length'] = 2000#int(sweep_item2)

            # readout_cfg['ro_length'] =int(sweep_item)
            # readout_cfg['adc_trig_offset'] = int(sweep_item)
            # 
           
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # readout_cfg['f_res'] = 48.5#sweep_item
            # readout_cfg['f_res'] = 302.5#sweep_item
            # readout_cfg['f_res'] = 375.4#sweep_item


            # readout_cfg['f_res'] = sweep_item
            
            # config['ro_gain'] = int(sweep_item2)
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            config['relax_delay'] = 600
            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SSR_with_canceling_tone_QND_check.SingleShotProgram(soccfg, config,prePulse_ge=False)
            di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True)
            
            fid, threshold, angle, g_rotate, e_rotate, P_gg, P_ee, QND_g, QND_e = hist_QND(data=[di0[0][::2], dq0[0][::2], di0[0][1::2], dq0[0][1::2], di0[1][::2], dq0[1][::2], di0[1][1::2], dq0[1][1::2]],  plot=True, ran=np.max(abs(di0)),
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
            if len(sweep_list) * len(sweep_list2) > 2:
                plt.close()
            print('Readout fidelity P(g|g) :', P_gg)
            print('Readout fidelity P(e|e) :', P_ee)
            
            if config["proxy_readout"]:
                print('Photon in proxy readout:',(config['proxy_power']**2)*slope/chi)
                photon_list.append((config['proxy_power']**2)*slope/chi)
            p_gg_list.append(P_gg)
            p_ee_list.append(P_ee)
            QND_g_list.append(QND_g)
            QND_e_list.append(QND_e)
        
        if photon_list != []:
            plt.figure()
            plt.plot(photon_list,QND_g_list,'r--',label='QND_g')
            plt.plot(photon_list,QND_e_list,'b--',label='QND_e')
            plt.xlabel('Photon number n')
            plt.ylabel('QND fidelity')
            plt.legend()
            plt.show()
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_QND_fidelity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            QA = np.concatenate([photon_list,QND_g_list, QND_e_list])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_QND_fidelity.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)



    F_list = np.asarray(F_list)
    gamp_list = np.asarray(gamp_list)
    p_gg_list = np.asarray(p_gg_list)
    p_ee_list = np.asarray(p_ee_list)
    QND_g_list = np.asarray(QND_g_list)
    QND_e_list = np.asarray(QND_e_list)
    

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
        plt.title('fidelity, ro gain %.1f'%readout_cfg['ro_gain'])
        plt.pcolormesh(X,Y,F_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('Phase')
        plt.xlabel('Canceling Power')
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
        plt.pcolormesh(X,Y,p_gg_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('Phase')
        plt.xlabel('Canceling Power')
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
        plt.pcolormesh(X,Y,p_ee_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('Phase')
        plt.xlabel('Canceling Power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_p_ee.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.title('QND_g')
        plt.pcolormesh(X,Y,QND_g_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('Phase')
        plt.xlabel('Canceling Power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_QND_g.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        plt.title('QND_e')
        plt.pcolormesh(X,Y,QND_e_list.reshape(len(sweep_list),len(sweep_list2)))
        plt.colorbar()
        # plt.plot(sweep_list,F_list, label = 'fidelity')
        # plt.xlabel('pump_freq')
        # plt.ylabel('pump_power')
        plt.ylabel('Phase')
        plt.xlabel('Canceling Power')
        plt.legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_QND_e.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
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
            self.declare_gen(ch=cfg["qubit_ch"], nqz=2) #Qubit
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
            shots_i1=self.di_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
            shots_q1=self.dq_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
            # shots_i0=self.di_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
            # shots_q0=self.dq_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
            print(np.shape(self.di_buf))
            # print(self.di_buf)
            # shots_i1=[0]
            # shots_q1=[0]
            return shots_i0,shots_q0,shots_i1,shots_q1
            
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

#%% State tomography
from single_qubit import state_tomography_test

test_sequence = ['X']

expt_cfg={"test_sequence":test_sequence, # soccfg.deg2reg(3*360/101/2, gen_ch=3)
    "reps": 10000, 
    "rounds":1,
    }

config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
print(config)
state_tomography_test=state_tomography_test.statetomographyProgram(soccfg, config)
avgi, avgq = state_tomography_test.acquire(soc, load_pulses=True, progress=True, threshold=readout_cfg["threshold"], angle=0)
# *readout_cfg["ro_length"]
# print(avgi)

print(test_sequence)
I = np.array([[1,0],[0,1]], dtype=complex)
X = np.array([[0,1],[1,0]], dtype=complex)
Y = np.array([[0,-1j],[1j,0]], dtype=complex)
Z = np.array([[1,0],[0,-1]], dtype=complex)
density_matrix = 0.5*(I+(1-avgi[0][1]*2)*X+(1-avgi[0][2]*2)*Y+(1-avgi[0][0]*2)*Z)
print(density_matrix)

#%% Process tomography
from single_qubit import process_tomography_test

test_process = ['X']

expt_cfg={"test_process":test_process, # soccfg.deg2reg(3*360/101/2, gen_ch=3)
    "reps": 10000, 
    "rounds":1,
    }

config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
print(config)
process_tomography=process_tomography_test.processtomographyProgram(soccfg, config)
avgi, avgq = process_tomography.acquire(soc, load_pulses=True, progress=True, threshold=readout_cfg["threshold"], angle=0)

I = np.array([[1,0],[0,1]], dtype=complex)
X = np.array([[0,1],[1,0]], dtype=complex)
Y = np.array([[0,-1j],[1j,0]], dtype=complex)
Z = np.array([[1,0],[0,-1]], dtype=complex)
output_1 = 0.5*(I+(1-avgi[0][1]*2)*X+(1-avgi[0][2]*2)*Y+(1-avgi[0][0]*2)*Z)
output_2 = 0.5*(I+(1-avgi[0][4]*2)*X+(1-avgi[0][5]*2)*Y+(1-avgi[0][3]*2)*Z)
output_3 = 0.5*(I+(1-avgi[0][7]*2)*X+(1-avgi[0][8]*2)*Y+(1-avgi[0][6]*2)*Z)
output_4 = 0.5*(I+(1-avgi[0][10]*2)*X+(1-avgi[0][11]*2)*Y+(1-avgi[0][9]*2)*Z)


rho_out1 = 1/2*(np.trace(output_1)*I+np.trace(X@output_1)*X+np.trace(Y@output_1)*Y+np.trace(Z@output_1)*Z)
rho_out2 = 1/2*(np.trace(output_2)*I+np.trace(X@output_2)*X+np.trace(Y@output_2)*Y+np.trace(Z@output_2)*Z)
rho_out3 = 1/2*(np.trace(output_3)*I+np.trace(X@output_3)*X+np.trace(Y@output_3)*Y+np.trace(Z@output_3)*Z)
rho_out4 = 1/2*(np.trace(output_4)*I+np.trace(X@output_4)*X+np.trace(Y@output_4)*Y+np.trace(Z@output_4)*Z)

# rho_out1 = np.array([[1,0],[0,0]])
# rho_out2 = np.array([[0,0],[0,1]])
# rho_out3 = np.array([[0.5,0.5],[0.5,0.5]])
# rho_out4 = np.array([[0.5,-0.5*1j],[0.5*1j,0.5]])

r_1 = rho_out1
r_4 = rho_out2
r_3 = rho_out3 - 1j*rho_out4 - (1-1j)*(r_1+r_4)/2
r_2 = rho_out3 + 1j*rho_out4 - (1+1j)*(r_1+r_4)/2
Result = np.block([[r_1,r_2],[r_3,r_4]])

lamda = 0.5*np.block([[I,X],[X,-I]])

chi_matrix = lamda @ Result @ lamda

print("Chi matrix:")
print(chi_matrix)

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

_x = np.arange(4)
_y = np.arange(4)
_xx, _yy = np.meshgrid(_x, _y)
x, y = _xx.ravel(), _yy.ravel()
z = np.zeros_like(x)
dz = np.abs(chi_matrix).ravel()

phases = np.angle(chi_matrix).ravel()
colors = plt.cm.hsv((phases + np.pi) / (2 * np.pi))

ax.bar3d(x, y, z, dx=0.5, dy=0.5, dz=dz, color=colors, shade=True)

ax.set_xticks(np.arange(4) + 0.25)
ax.set_xticklabels(['I', 'X', 'Y', 'Z'])
ax.set_yticks(np.arange(4) + 0.25)
ax.set_yticklabels(['I', 'X', 'Y', 'Z'])
ax.set_zlabel('Magnitude')
ax.set_title('Chi Matrix of %s Gate'%(test_process))

plt.show()

        
#%% T1

from single_qubit import T1

N = 1
T1_list = []
for irun in range(N):
    # time.sleep(5)
    expt_cfg={ "start":0, "step":0.1, "expts":100, "reps": 1,
        "relax_delay":30,"rounds": 1000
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
    ys=proj
    # ys =amp
    
        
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
    # time.sleep(30)
    if irun > 1:
        plt.close()
if N > 2:
    plt.figure()
    plt.plot(T1_list,marker = 'o', label = 'T1')
    plt.legend()
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T1.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)

#%% T1 with stark shift tone
# from single_qubit import Qubit_spec_with_ro_drive
# from single_qubit import T2Ramsey_with_RO_drive
from single_qubit import T1_with_stark_shift_tone



def fit_T1(x, *p):
    ofs, tau, amplitude = p
    est = ofs + amplitude *np.exp(-x/tau)
    return est
 
qubit_T1= []

# times = np.linspace(0,600,121)
# part1 = np.arange(0,1,0.1)
# part2 = np.arange(1,20,0.5)
# part3 = np.arange(20,150,5)
# times = np.concatenate((part1,part2,part3))

times = np.linspace(0.01,100,100)

drive_amps = np.linspace(30000,31000,1)
drive_frequencies = np.linspace(3800,3700,1)

expt_cfg={"rounds": 1,
          "reps":1000,
          "relax_delay":300,
          "drive_length": soccfg.us2cycles(10, gen_ch=hw_cfg["trans_stark_ch"])
    
    }
cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
        

for drive_amp in drive_amps:
    for drive_frequency in drive_frequencies:
        T1amps = []
        # print(cfg)

        for delay_time in times:
            # expt_cfg={ "start":time, "reps": 1, 'expts':121,
            #     "relax_delay":600,"rounds": 500,
            #     "cav_length": soccfg.us2cycles(time+3, gen_ch=hw_cfg["ro_ch"]),
            #     "sweep_ro":cav_sweep
            #     }
            # cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            print(cfg)

            cfg['start'] = delay_time
            cfg["drive_length"] = soccfg.us2cycles(delay_time+0.9, gen_ch=hw_cfg["trans_stark_ch"])
            # cfg['drive_amp_trans'] = int(drive_amp)
            # cfg['drive_amp_fluxonium'] = int(drive_amp*0)
            # cfg['drive_amp_trans'] = int(16000)
            # cfg['drive_amp_fluxonium'] = int(32000)
            # cfg['drive_freq'] = drive_frequency

            
            # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
            t1p=T1_with_stark_shift_tone.T1Program(soccfg, cfg)
            
            avgi, avgq = t1p.acquire(soc, load_pulses=True)
            
            phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
            amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
            vproj = (e_average - g_average)/np.abs(e_average - g_average)
            proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
            proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
            
            # T1amps.append(avgi[0][0])
            T1amps.append(phase)
            # T1amps.append(proj)
            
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
            
            
        # print(cfg)

        xs=np.array(times)
        ys=np.array(T1amps)
        
            
        params = [ys.mean(),xs[-1]/4, (ys.max()-ys.min())]
        pres, pcov = sciopt.curve_fit(fit_T1, xs, ys, params)
        # plt.plot(xs, fit_T1(xs, *pres), label='pi_amp={:.10g} MHz'.format(pres[1]/2))
        print(pres)
        plt.legend()   
        
        fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
        # plt.title('Drive frequency %.1f, drive amp %.1f'%(drive_amp,drive_frequency))
        # plt.subplot(211)
        # plt.plot(xs, -exp_decay(result.params, xs, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result.params['tau'].value, result.params['tau'].stderr))
        ax0.legend(loc=0)
        ax0.plot(xs, ys, "-o",markersize=6)
        ax0.plot(xs, fit_T1(xs, *pres), label='T1={:.5g} us'.format(pres[1]))
        ax0.set_xlabel('delay (us) ')
        ax0.set_ylabel('Amps')
        ax0.set_title('T1, drive frequency %.1f MHz, drive amp %.1f'%(drive_frequency,drive_amp))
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
        
        if pres[1] < 50:
            qubit_T1.append(pres[1])
        else:
            qubit_T1.append(0)

        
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

Y=drive_amps
X=drive_frequencies
Z=np.array(qubit_T1)
# Z=Z.reshape(len(X),len(Y))
Z=Z.reshape(len(Y),len(X))

plt.figure()
plt.pcolormesh(X,Y,Z)
plt.colorbar()
plt.xlabel('Drive frequency')
plt.ylabel('Drive amplitude')
# plt.xlabel('current')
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
 

#%% Spin locking T1
from single_qubit import T1_with_spin_lock

T1_fit = 1

def fit_T1(x, *p):
    ofs, tau, amplitude = p
    est = ofs + amplitude *np.exp(-x/tau)
    return est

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

# drive_amps = np.linspace(19500,32000,1)
drive_amps = np.linspace(1000,30000,30)

qubit_T1= []

for drive_amp in drive_amps:
    # print(cfg)

    # times = np.linspace(0,600,121)
    # part1 = np.arange(0,1,0.1)
    # part2 = np.arange(1,20,0.5)
    # part3 = np.arange(20,150,5)
    # times = np.concatenate((part1,part2,part3))
    
    times = np.linspace(0.1,150,100)

    # times = np.linspace(160,500,100)

    expt_cfg={"rounds": 1,
              "reps":3000,
              "relax_delay":300,
              "drive_length": soccfg.us2cycles(10, gen_ch=hw_cfg["qubit_ch"]),
              "drive_amp": int(drive_amp)
        
        }
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs

    T1amps = []
    # print(cfg)
    print(cfg)


    for i,delay_time in enumerate(times):
        # print(cfg)
        if (i/100*8*360)%360>180:
            phase_num = (i/100*8*360)%360
        else:
            phase_num = (i/100*8*360)%360

        cfg['start'] = delay_time
        cfg["drive_length"] = soccfg.us2cycles(delay_time, gen_ch=hw_cfg["qubit_ch"])
        # cfg['phase'] = soccfg.deg2reg(phase_num,gen_ch=hw_cfg['qubit_ch']) # soccfg.deg2reg(3*360/101/2, gen_ch=3)
        cfg['phase'] = soccfg.deg2reg(90,gen_ch=config['qubit_ch'])

        # print(cfg)

        # cfg['drive_amp'] = int(drive_amp)
        
        # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
        t1p=T1_with_spin_lock.T1Program(soccfg, cfg)
        
        avgi, avgq = t1p.acquire(soc, load_pulses=True)
        
        phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
        amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
        # T1amps.append(amp)
        # T1amps.append(phase)
        T1amps.append(proj)
        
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
        
        
    # print(cfg)

    xs=np.array(times)
    ys=np.array(T1amps)
    
    if T1_fit:
        params = [ys.mean(),xs[-1]/4, (ys.max()-ys.min())]
        pres, pcov = sciopt.curve_fit(fit_T1, xs, ys, params)
        # plt.plot(xs, fit_T1(xs, *pres), label='pi_amp={:.10g} MHz'.format(pres[1]/2))
        print(pres)
        plt.legend()   
        
        fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
        # plt.title('Drive frequency %.1f, drive amp %.1f'%(drive_amp,drive_frequency))
        # plt.subplot(211)
        # plt.plot(xs, -exp_decay(result.params, xs, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result.params['tau'].value, result.params['tau'].stderr))
        ax0.legend(loc=0)
        ax0.plot(xs, ys, "-o",markersize=6)
        ax0.plot(xs, fit_T1(xs, *pres), label='T1={:.5g} us'.format(pres[1]))
        ax0.set_xlabel('delay (us) ')
        ax0.set_ylabel('Amps')
        ax0.set_title('T1, drive amp %.1f'%(drive_amp))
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
        
        if pres[1] < 120:
            qubit_T1.append(pres[1])
        else:
            qubit_T1.append(0)
            
    else:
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

        fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value, result.params['freq'].value*1e3))
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        fig.canvas.draw()
        
        if result.params['tau'].value < 120:
            qubit_T1.append(result.params['tau'].value)
        else:
            qubit_T1.append(0)

    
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

Y=drive_amps[:len(qubit_T1)]
Z=np.array(qubit_T1)

plt.figure()
plt.plot(Y,Z)
# plt.colorbar()
plt.xlabel('Drive amplitude')
plt.ylabel('T1 (us)')
# plt.xlabel('current')
date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_T1_versus_spin_lock_amp.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

DataALL=np.column_stack([Y,Z])
fn1 = os.path.join(r'C:\_Data', 'datas/%s_T1_versus_spin_lock_amp.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn1, DataALL)




#%% FT1

from single_qubit import FT1

N = 1
T1_list = []
for irun in range(N):
    
    expt_cfg={ "start":0, "step":0.1, "expts":100, "reps": 1,
        "relax_delay":100,"rounds": 1000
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

# %% T2
if 1:#T2
    from single_qubit import T2Ramsey
    
    expt_cfg={"start": 0, "step": 0.15,
              "phase_step": soccfg.deg2reg(8*360/100,gen_ch=hw_cfg['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":100,
              "reps": 1, 
              "rounds":1000
           }
    detuning = (8)/(expt_cfg['step']*100)
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['f_ge'] = qubit_cfg['f_ge']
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
    # ys=avgi[0][0]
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

#%% T2 with charge line pulse
# from single_qubit import Qubit_spec_with_ro_drive
# from single_qubit import T2Ramsey_with_RO_drive
from single_qubit import T2R_with_drive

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
 
freq1= []
freq2 = []


freq_sweep_list = np.linspace(3500,4000,21)
T2_times = np.linspace(1,3,101)

for freq_sweep in freq_sweep_list:
    T2_amps = []
    for i in range(len(T2_times)):
        if (i/100*8*360)%360>180:
            phase_num = (i/100*8*360)%360 - 360
        else:
            phase_num = (i/100*8*360)%360
        expt_cfg={"start": soccfg.us2cycles(T2_times[i], gen_ch=hw_cfg["qubit_ch"]),
        "exp_phase":soccfg.deg2reg(phase_num,gen_ch=hw_cfg['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
        "reps": 1, 
        "rounds":2000,
        # "drive_length": soccfg.us2cycles(T2_times[i]+1, gen_ch=hw_cfg["qubit2_ch"])+qubit_cfg['sigma']*8,
        "drive_length": soccfg.us2cycles(T2_times[i], gen_ch=hw_cfg["qubit2_ch"]),
        "drive_amp":1000,
        "drive_freq":freq_sweep,
        # 'delay':100,
            }
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        t2p=T2R_with_drive.RamseyProgram_with_drive(soccfg, cfg)
        avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
        phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
        amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))    
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        # xs=x_pts
        ys=proj
        
        T2_amps.append(ys)
        # print(ys)

    
    print(cfg)
    
    xs=np.array(T2_times)
    detuning = (8)/(xs[-1])
    
    # double_freq = True
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    ax0.set_title('T2 ,drive frequency %.01f MHz' %(freq_sweep))
    fig.axes[0].plot(xs, T2_amps, 'ks', ms=3, linestyle='-', markerfacecolor='red')
    
    amp0 = (np.max(T2_amps) - np.min(T2_amps)) / 2
    fftys = np.abs(np.fft.fft(T2_amps - np.average(T2_amps)))
    fftfs = np.fft.fftfreq(len(T2_amps), xs[1]-xs[0])
    f0 = np.abs(fftfs[np.argmax(fftys)])
    print('Delta f estimate: %.03f kHz' % (f0 * 1e6))
    
    params = lmfit.Parameters()
    params.add('ofs', value=np.average(T2_amps))
    params.add('amp', value=amp0, min=0.001)
    params.add('tau', value=xs[-1], min=0.01, max=2e5)
    params.add('freq', value=f0, min=0)
    #    if meas.echotype == ECHO_NONE:
    #
    #        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
    #
    #    elif meas.echotype == ECHO_HAHN:
    #        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
    if T2_amps[0] < np.average(T2_amps):
        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)
    else:
        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Yingying changed phi0 to checking value of first point
    result = lmfit.minimize(t2_fit, params, args=(xs, T2_amps))
    #    lmfit.report_fit(params)
    #    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
    lmfit.report_fit(result.params)
    
    double_freq = True
    
    if double_freq == False:
        fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value, result.params['freq'].value*1e3))
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, t2_fit(result.params, xs, T2_amps), marker='s')
        fig.canvas.draw()
        qubit_freqs[-1] = qubit_freqs[-1] - result.params['freq'].value + detuning
    
    if double_freq == True:
    
        residues = t2_fit(result.params, xs, T2_amps)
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
        result2 = lmfit.minimize(t2_fit, params2, args=(xs, residues))
        lmfit.report_fit(result2.params)
    #        fig.axes[1].plot(xs/1e3, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value/1000, result.params['freq'].value*1e6))
        fig.axes[1].legend()
    
        params3 = lmfit.Parameters()
        params3.add('ofs', value=result.params['ofs'].value)
        params3.add('amp', value=result.params['amp'].value, min=0, max=result.params['amp'].value*2)
        params3.add('tau', value=result.params['tau'].value, min=0.001, max=200000)
        params3.add('freq', value=result.params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi0', value=result.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
        params3.add('amp2', value=result2.params['amp'].value, min=0, max=params['amp'].value*2)
        # params3.add('tau2', value=result.params['tau'].value, min=0.001, max=200000)
        params3.add('tau2', expr = 'tau')
        params3.add('freq2', value=result2.params['freq'].value, min=0)#, max=2e-3)
        params3.add('phi2', value=result2.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
    
        result = lmfit.minimize(double_sin_fit, params3, args=(xs,T2_amps))
        lmfit.report_fit(result.params)
        text = 'Fit, tau1=%.03f us, df1=%.03f kHz, amp1=%.03f \nFit, tau2=%.03f us, df2=%.03f kHz, amp2=%.03f \nartificial detuning = %.03f MHz'%(
            result.params['tau'].value, result.params['freq'].value*1e3, result.params['amp'].value, 
            result.params['tau2'].value, result.params['freq2'].value*1e3, result.params['amp2'].value,
            detuning)
        fig.axes[0].plot(xs, -double_sin_fit(result.params, xs, 0), label=text)
        fig.axes[0].legend()
        fig.axes[0].set_ylabel('Intensity [AU]')
        fig.axes[0].set_xlabel('Time [us]')
        fig.axes[1].plot(xs, double_sin_fit(result.params, xs, T2_amps), marker='s')
        fig.canvas.draw()

        delta_f = abs(result.params['freq'].value*1e3 - result.params['freq2'].value*1e3)
        print(2/delta_f/4*1e3)
        freq1.append(result.params['freq'].value*1e3)
        freq2.append(result.params['freq2'].value*1e3)

    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T2.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,T2_amps])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    # plt.close('all')
    
date = time.localtime()    
plt.figure()
plt.xlabel('Drive frequency')
# plt.ylabel('Qubit frequency shift (MHz)')
plt.ylabel('Frequency fit')
    
plt.plot(freq_sweep_list,freq1,label='freq1')
plt.plot(freq_sweep_list,freq2,label='freq2')

plt.legend()
# plt.plot(cav_sweep_list[:]**2,qubit_freqs[:]-qubit_freqs[0])
# plt.show()
fn1 = os.path.join(r'C:\_Data', 'images/%s_T2_frequency.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn1, **kwargs)

#%% T2 with stark shift tone
# from single_qubit import Qubit_spec_with_ro_drive
# from single_qubit import T2Ramsey_with_RO_drive
from single_qubit import T2R_with_stark_shift_tone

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
 
freq1= []
freq2 = []
T2_list = []


freq_sweep_list = np.linspace(3850,3700,1)
# freq_sweep_list = np.linspace(3775,3700,1)

drive_amps = np.linspace(32000,22000,1)
fluxonium_phases = np.linspace(80,350,1)

T2_times = np.linspace(0.01,20,101)
for drive_amp in drive_amps:
    for freq_sweep in freq_sweep_list:
        for fluxonium_phase in fluxonium_phases:
            T2_amps = []
            for i in range(len(T2_times)):
                if (i/100*8*360)%360>180:
                    phase_num = (i/100*8*360)%360 - 360
                else:
                    phase_num = (i/100*8*360)%360
                expt_cfg={"start": soccfg.us2cycles(T2_times[i], gen_ch=hw_cfg["qubit_ch"]),
                "exp_phase":soccfg.deg2reg(phase_num,gen_ch=hw_cfg['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
                "reps": 1000, 
                "rounds":1,
                # "drive_length": soccfg.us2cycles(T2_times[i]+1, gen_ch=hw_cfg["qubit2_ch"])+qubit_cfg['sigma']*8,
                "drive_length": soccfg.us2cycles(T2_times[i]+1.5, gen_ch=hw_cfg["trans_stark_ch"]),
                # "drive_freq":freq_sweep,
                # 'delay':100,
                    }

                cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
                # cfg['drive_amp_trans'] = int(drive_amp/2)
                # cfg['drive_amp_trans'] = int(15000)
                # cfg['drive_amp_fluxonium'] = int(drive_amp)
                # cfg['drive_amp_fluxonium'] = int(8000)
                # cfg['drive_freq'] = freq_sweep
                # cfg['drive_phase_fluxonium'] = fluxonium_phase
                # cfg['f_ge'] = 5231.86
                # cfg['f_ge'] = 5239.6

                t2p=T2R_with_stark_shift_tone.RamseyProgram_with_drive(soccfg, cfg)
                avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
                phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
                amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))    
                vproj = (e_average - g_average)/np.abs(e_average - g_average)
                proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
                proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
                # xs=x_pts
                ys=avgi[0][0]
                # ys = amp

                
                T2_amps.append(ys)
                # print(ys)
            print(cfg)
            
            xs=np.array(T2_times)
            detuning = (8)/(xs[-1])
            
            # double_freq = True
            fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
            ax0.set_title('T2, drive frequency %.01f MHz, drive amp %.1f, phase %.1f' %(freq_sweep,drive_amp, fluxonium_phase))
            fig.axes[0].plot(xs, T2_amps, 'ks', ms=3, linestyle='-', markerfacecolor='red')
            
            amp0 = (np.max(T2_amps) - np.min(T2_amps)) / 2
            fftys = np.abs(np.fft.fft(T2_amps - np.average(T2_amps)))
            fftfs = np.fft.fftfreq(len(T2_amps), xs[1]-xs[0])
            f0 = np.abs(fftfs[np.argmax(fftys)])
            print('Delta f estimate: %.03f kHz' % (f0 * 1e6))
            
            params = lmfit.Parameters()
            params.add('ofs', value=np.average(T2_amps))
            params.add('amp', value=amp0, min=0.001)
            params.add('tau', value=xs[-1], min=0.01, max=2e5)
            params.add('freq', value=f0, min=0)
            #    if meas.echotype == ECHO_NONE:
            #
            #        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
            #
            #    elif meas.echotype == ECHO_HAHN:
            #        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
            if T2_amps[0] < np.average(T2_amps):
                params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)
            else:
                params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Yingying changed phi0 to checking value of first point
            result = lmfit.minimize(t2_fit, params, args=(xs, T2_amps))
            #    lmfit.report_fit(params)
            #    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
            lmfit.report_fit(result.params)
            
            double_freq = True
            
            if double_freq == False:
                fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value, result.params['freq'].value*1e3))
                fig.axes[0].legend()
                fig.axes[0].set_ylabel('Intensity [AU]')
                fig.axes[0].set_xlabel('Time [us]')
                fig.axes[1].plot(xs, t2_fit(result.params, xs, T2_amps), marker='s')
                fig.canvas.draw()
                # qubit_freqs[-1] = qubit_freqs[-1] - result.params['freq'].value + detuning
            
            if double_freq == True:
            
                residues = t2_fit(result.params, xs, T2_amps)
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
                result2 = lmfit.minimize(t2_fit, params2, args=(xs, residues))
                lmfit.report_fit(result2.params)
            #        fig.axes[1].plot(xs/1e3, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value/1000, result.params['freq'].value*1e6))
                fig.axes[1].legend()
            
                params3 = lmfit.Parameters()
                params3.add('ofs', value=result.params['ofs'].value)
                params3.add('amp', value=result.params['amp'].value, min=0, max=result.params['amp'].value*2)
                params3.add('tau', value=result.params['tau'].value, min=0.001, max=200000)
                params3.add('freq', value=result.params['freq'].value, min=0)#, max=2e-3)
                params3.add('phi0', value=result.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
                params3.add('amp2', value=result2.params['amp'].value, min=0, max=params['amp'].value*2)
                # params3.add('tau2', value=result.params['tau'].value, min=0.001, max=200000)
                params3.add('tau2', expr = 'tau')
                params3.add('freq2', value=result2.params['freq'].value, min=0)#, max=2e-3)
                params3.add('phi2', value=result2.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
            
                result = lmfit.minimize(double_sin_fit, params3, args=(xs,T2_amps))
                lmfit.report_fit(result.params)
                text = 'Fit, tau1=%.03f us, df1=%.03f kHz, amp1=%.03f \nFit, tau2=%.03f us, df2=%.03f kHz, amp2=%.03f \nartificial detuning = %.03f MHz'%(
                    result.params['tau'].value, result.params['freq'].value*1e3, result.params['amp'].value, 
                    result.params['tau2'].value, result.params['freq2'].value*1e3, result.params['amp2'].value,
                    detuning)
                fig.axes[0].plot(xs, -double_sin_fit(result.params, xs, 0), label=text)
                fig.axes[0].legend()
                fig.axes[0].set_ylabel('Intensity [AU]')
                fig.axes[0].set_xlabel('Time [us]')
                fig.axes[1].plot(xs, double_sin_fit(result.params, xs, T2_amps), marker='s')
                fig.canvas.draw()
        
                delta_f = abs(result.params['freq'].value*1e3 - result.params['freq2'].value*1e3)
                print(2/delta_f/4*1e3)
                freq1.append(result.params['freq'].value*1e3)
                freq2.append(result.params['freq2'].value*1e3)
        
            if result.params['tau'].value < 30:
                T2_list.append(result.params['tau'].value)
            else:
                T2_list.append(0)
        
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_T2e_with_stark_shift.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            QA = np.concatenate([xs,T2_amps])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2e_with_stark_shift.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)
            # plt.close('all')
    
        
        
if len(drive_amps)>1 and len(freq_sweep_list)>1:
    Y=drive_amps
    X=freq_sweep_list
    Z=np.array(T2_list)
    # Z=Z.reshape(len(X),len(Y))
    Z=Z.reshape(len(Y),len(X))
    
    plt.figure()
    plt.pcolormesh(X,Y,Z)
    plt.colorbar()
    plt.xlabel('Drive frequency')
    plt.ylabel('Drive amplitude')
    # plt.xlabel('current')
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_T2e_with_stark_shift.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    if double_freq:
        X=drive_amps
        Y=freq_sweep_list
        # Z=np.array(freq1)-np.array(freq2)
        Z=np.array(freq1)+np.array(freq2)
    
        for i in range(len(Z)):
            if abs(Z[i])>2000:
                Z[i] = 2000
        # Z=Z.reshape(len(X),len(Y))
        Z=Z.reshape(len(Y),len(X))
        
        plt.figure()
        plt.pcolormesh(X,Y,Z)
        plt.colorbar()
        plt.ylabel('Drive frequency')
        plt.xlabel('Drive amplitude')
        # plt.xlabel('current')
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_T2e_with_stark_shift.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
    
    DataALL=np.column_stack([X,Y,Z])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2e_with_stark_shift.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, DataALL)
 

# %% repeat T1 T2 T2echo
from single_qubit import T1
from single_qubit import T2Ramsey
from single_qubit import T2Echo
    
expt_cfg_T1={ "start":0, "step":1, "expts":100, "reps": 1,
    "relax_delay":300,"rounds": 4000
    }


expt_cfg_T2={"start": 0, "step": 0.3,
          "phase_step": soccfg.deg2reg(8*360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
         "expts":100,
          "reps": 1, 
          "rounds":4000
       }

detun = 10/expt_cfg_T2['step']/expt_cfg_T2['expts'] * 1e3

save_proj = np.zeros(expt_cfg_T2['expts'])

start_time = datetime.now()
N = 20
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
    time.sleep(120)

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
    
    
    
    expt_cfg={"start": 0, "step": 0.5/(n_echo+1) ,"N_echo":n_echo,
              "phase_step": soccfg.deg2reg(6*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":100,
              "reps": 1, "rounds":4000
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

# N = len(T2e_list)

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

plt.plot(np.arange(0,len(T2e_list),1),T1_list[0:len(T2e_list)],marker = 'o', label = 'T1')
pl.errorbar(np.arange(0,len(T2e_list),1), save_T2[0:len(T2e_list)], yerr = save_T2_err[0:len(T2e_list)],fmt = 'o', label = 'T2')
plt.plot(np.arange(0,len(T2e_list),1),T2e_list,marker = 'o', label = 'T2e')


pl.legend()
pl.title('T1, T2, T2e')
# plt.xlabel('time (h)')
plt.xlabel('times')
plt.ylabel('us')
plt.ylim(0,60)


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
    expt_cfg={"start": 0, "step": 0.1/(n_echo+1) ,"N_echo":n_echo,
              "phase_step": soccfg.deg2reg(6*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":100,
              "reps": 1, "rounds":1000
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


#%% T2E with stark shift tone
# from single_qubit import Qubit_spec_with_ro_drive
# from single_qubit import T2Ramsey_with_RO_drive
from single_qubit import T2E_with_stark_shift_tone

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

freq1= []
freq2 = []
T2E_list = []

# freq_sweep_list = np.linspace(3500,3700,11)
freq_sweep_list = np.linspace(3800,3700,1)

drive_amps = np.linspace(32000,1000,1)
T2E_times = np.linspace(0.01,20,101)
for drive_amp in drive_amps:
    for freq_sweep in freq_sweep_list:
        T2E_amps = []
        for i in range(len(T2E_times)):
            if (i/100*8*360)%360>180:
                phase_num = (i/100*8*360)%360 - 360
            else:
                phase_num = (i/100*8*360)%360
            expt_cfg={"start": soccfg.us2cycles(T2E_times[i], gen_ch=hw_cfg["qubit_ch"]),
            "exp_phase":soccfg.deg2reg(phase_num,gen_ch=hw_cfg['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
            "reps": 1000,
            "rounds":1,
            # "drive_length": soccfg.us2cycles(T2_times[i]+1, gen_ch=hw_cfg["qubit2_ch"])+qubit_cfg['sigma']*8,
            "drive_length": soccfg.us2cycles(T2E_times[i]+1, gen_ch=hw_cfg["trans_stark_ch"]),
            "N_echo":1
            # "drive_freq":freq_sweep,
            # 'delay':100,
                }

            cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg,**stark_cfg} #combine configs
            # cfg['drive_amp_trans'] = int(drive_amp/2)
            # cfg['drive_amp_fluxonium'] = int(drive_amp)
            # cfg['drive_freq'] = freq_sweep

            t2p=T2R_with_stark_shift_tone.RamseyProgram_with_drive(soccfg, cfg)
            avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
            phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
            amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))    
            vproj = (e_average - g_average)/np.abs(e_average - g_average)
            proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
            proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
            # xs=x_pts
            ys=avgi[0][0]
            
            T2E_amps.append(ys)
            # print(ys)
        
        print(cfg)
        
        xs=np.array(T2_times)
        detuning = (8)/(xs[-1])
    xs = T2E_times
    xs = np.array(xs) * (2 * cfg['N_echo'])
    ys = np.array(T2E_amps)
    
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
    ax0.set_title('T2E, N_echo = %s'%(cfg['N_echo']))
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
    fn = os.path.join(r'C:\_Data', 'images/%s_T2E.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.concatenate([xs,ys])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2E.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)    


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
            
    def acquire(self,soc, load_pulses=True, progress=False,readouts_per_experiment = 1):
        super().acquire(soc, load_pulses=load_pulses, progress=progress,  readouts_per_experiment = readouts_per_experiment)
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
    
N = 1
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
    # time.sleep(1200)
    # time.sleep(1)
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
    t2_xs = xs
    save_proj = np.column_stack([save_proj,proj])
    time.sleep(1)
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
    
    
    # if delta_f > 30 and delta_f < 170:
    if delta_f > 30:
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
        plot_point = 100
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
        n_lags = 100
        n_step = 1
        x_lags = xs[0:n_lags:n_step]
        y_lags = np.arange(0,n_lags,n_step)
        labels = ['g, odd','g, even','average']
        thre_oe = [np.abs(g_average - e_average)/2, np.abs(g_average - e_average)/2,0]
        for iraw, raw_proj in enumerate([np.abs(np.diff(proj))]):
            # raw_proj_d = raw_proj > thre_oe[iraw]
            
            ys = autocorr(raw_proj,y_lags)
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
    plt.ylim(1,60)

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
    
N = 3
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
        qubit_cfg['f_ge'] = config['f_ge']
    detun = 8/expt_cfg['step']/expt_cfg['expts'] * 1e3 #in kHz
    
    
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
    
    
    if delta_f > 30 and delta_f < 170:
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
        n_lags = 1000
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
        params.add('ofs',value=1e-5,min=-1e-11)
        params.add('amplitude', value=1e5)
        params.add('kappa', value=60)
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

rawdatatotal1 = np.loadtxt(r'C:\_Data\datas\20240311\101437_parity_no_reset_8.txt')
# print(len(rawdatatotal1))

#%% Above pt 2
time = rawdatatotal1[0:int(len(rawdatatotal1)/2)-1]
rawdata = rawdatatotal1[int(len(rawdatatotal1)/2):int(len(rawdatatotal1))-1]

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

xs = time
datas = correlations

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







# %% active reset test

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


expt_cfg={
        "start":qubit_cfg['pi_gain'],
        # "start":0,
        "step":0, "expts":3000, "reps": 1, 'n_reset' : 0, 
        }


# expt_cfg={
#         "start":12451, "step":0, "expts":1000, "reps": 1, 'n_reset' : 0, 
#         }
ro_phase_list = np.linspace(0, 2*np.pi, 1)

for ro_phase in ro_phase_list:
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config["threshold"] = -100

    config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
    # config['ro_gain'] = 2500
    config['ar_delay'] =5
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
    
    
    
#%% PLAY A PULSE
if 1: 
    class PulseProgram(qk.RAveragerProgram):
        def initialize(self):
            cfg=self.cfg
        
    
            self.declare_gen(ch=cfg["DC_ch"], nqz=1) #DC

            
            f_DC=self.freq2reg(cfg["f_DC"], gen_ch=cfg["DC_ch"], ) 

        
            self.set_pulse_registers(ch=cfg["DC_ch"], style="const", freq=f_DC, phase=0, gain=cfg["DC_gain"], 
                                        length=cfg["DC_length"])
    
    
            self.sync_all(self.us2cycles(20))
    
        
        def body(self):
            self.pulse(ch=self.cfg["DC_ch"])  #play probe pulse
            self.sync_all(10000)
            # self.sync(se  lf.q_rp,self.r_wait)
    

    
    
    
    expt_cfg={"expts":1, "start":0, "step":0, "reps": 2000000,"rounds": 1
        }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['DC_gain'] =30000
    config['DC_length'] = 1000
    config['f_DC'] = 0
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    print(config)
    pulse=PulseProgram(soccfg, config)
    
    pulse.acquire(soc, load_pulses=True, progress=True)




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
    expt_pts, avgi, avgq = qspec_ef.acquire(soc,load_pulses=True,progress=True)
    
    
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
        

#%% Single qubit gate fidelity : ALLXY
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
        'YYYYYYYYYYYYYYYYYYYYYY',
        'YYYYYYYYYYYYYYYYYYYYYYY',

    ]
    
    gate = all_xy_gates_3
    # gate = all_xy_gates_5_testY

    
    expt_cfg={ "gate_type":gate, "reps": 1,
        "relax_delay":300,"rounds": 5000
        }
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs
    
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
    g_avg = 25
    e_avg = 17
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
    fn = os.path.join(r'C:\_Data', 'images/%s_Single_qubit_gate_fid.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.array(gate)
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_gate_fid_gate.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA, fmt="%s")
    
    QA = np.concatenate([amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_gate_fid.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)
    
#%% Single qubit gate fidelity with ZZ cancelation pulse
if 1: #Qubit spectro
    # from single_qubit import SSR
    from single_qubit import single_qubit_gate_fidelity_with_ZZ_transmon
    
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
    all_xy_gates_6_testY = [
        'YY',
        'YYYY',
        'YYYYYY',
        'YYYYYYYY',
        'YYYYYYYYYY',
        'YYYYYYYYYYYY',
        'YYYYYYYYYYYYYY',
        'YYYYYYYYYYYYYYYY',

    ]
    all_xy_gates_6_testY = ['X' * i for i in range(1, 15, 1)] 
    
    
    gate = all_xy_gates_3
    # gate = all_xy_gates_5_testY

    
    expt_cfg={ "gate_type":gate, "reps": 1,
        "relax_delay":350,"rounds": 5000,
        'use_active_reset':False
        }
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs
    cfg['drive_length'] = 4*cfg['sigma']*2 + soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch'])
    #cfg['alpha']=-0.926
    # cfg['drive_amp_trans'] = 1
    # cfg["drive_amp_fluxonium"] = 1
    
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    print(cfg)
    sqf = single_qubit_gate_fidelity_with_ZZ_transmon.SinglequbitgatefidelityProgram(soccfg, cfg)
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
    g_avg = -1.7
    e_avg = -4.7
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

    # plt.plot(np.linspace(1,len(gate),len(gate)),(avgi[0]-g_avg)/(e_avg-g_avg),label='Experiment')
    plt.plot(np.linspace(1,len(gate),len(gate)),(avgi[0]-g_avg)/(e_avg-g_avg),label='Experiment')

    plt.plot(np.linspace(1,len(gate),len(gate)),(theory-g_avg)/(e_avg-g_avg),label='Theoratical')
    plt.xlabel('Sequence number')
    plt.ylabel('Qubit population')
    plt.legend()
    plt.show()
        
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_Single_qubit_gate_fid_with_ZZ_transmon.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)
    
    QA = np.array(gate)
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_gate_fid_gate_with_ZZ_transmon.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA, fmt="%s")
    
    QA = np.concatenate([amp, phase,proj])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_Single_qubit_gate_fid_with_ZZ_transmon.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, QA)

#%% Single qubit Randomized benchmarking without joint readout
if 1: 
    from single_qubit import single_qubit_RB_wo_joint_readout
    from single_qubit import Power_Rabi
    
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
    stark_shift_tone = True
    use_active_reset = False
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

        if stark_shift_tone == False:
            expt_cfg={
                    "start":0, "step":qubit_cfg['pi_gain'], "expts":2, "reps": 1, 
                    "rounds":4000 
                   }
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs
            print(config)
            rabi=Power_Rabi.AmplitudeRabiProgram(soccfg, config)
        else:
            expt_cfg={
                    "start":0, "step":qubit_cfg['pi_gain'], "expts":2, "reps": 1, 
                    "rounds":4000,
                    "drive_length": qubit_cfg['sigma']*4+soccfg.us2cycles(1, gen_ch=hw_cfg["trans_stark_ch"]),
                   }
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs
            print(config)
            rabi=Power_rabi_with_sep_drive.AmplitudeRabiProgram(soccfg, config)
        x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True)
        g_avg = avgi[0][0][0]
        e_avg = avgi[0][0][1]
        g_avg_list.append(g_avg)
        e_avg_list.append(e_avg)
        
        seq = []
        inv_seq = []
        for i in range(int(readout_num*n_seq_per_readout)):
            seq.append(np.random.randint(24))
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
                  "inv_gate":inv_seq, "relax_delay":300, "rounds": 3000
                  }
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs
        
        # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
        print(cfg)
        sqf = single_qubit_RB_wo_joint_readout.SinglequbitgatefidelityProgram(soccfg, cfg)
        avgi, avgq = sqf.acquire(soc, load_pulses=True,progress=True)
    
        phase = np.angle(np.exp(1j*1)*(avgi[0]+1j*avgq[0]), deg =True)
        amp = np.abs(np.exp(1j*1)*(avgi[0]+1j*avgq[0]))
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0]+1j*avgq[0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    
        # plt.figure()
        xs = np.linspace(n_seq_per_readout-1,len(gate)-1,readout_num)
        ys = 1-(avgi[0]-g_avg)/(e_avg-g_avg)
        # plt.plot(xs,avgi[0])
        
        # plt.show()
        # for i in range(len(gate)):

        params = lmfit.Parameters()
        params.add('fidelity', value=0.95)
        params.add('A', value=0.45)

        result = lmfit.minimize(updated_gate_fidelity, params, args=(xs, ys))

        lmfit.report_fit(result.params)
            
        plt.figure()
        plt.plot(xs,ys,label="Experiment")
        plt.plot(xs,-updated_gate_fidelity(result.params,xs,0),label='Fit, gate fidelity=%.3f'%((1+result.params['fidelity'].value)/2))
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
    plt.plot(xs,-updated_gate_fidelity(result.params,xs,0),label='Fit, gate fidelity=%.3f'%((1+result.params['fidelity'].value)/2))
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
    rep_num = 20
    stark_shift_tone = False
    use_active_reset = False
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
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**stark_cfg,**expt_cfg} #combine configs
        print(config)
        rabi=Power_Rabi.AmplitudeRabiProgram(soccfg, config)
        x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True)
        g_avg = avgi[0][0][0]
        e_avg = avgi[0][0][1]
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
                  "inv_gate":inv_seq, "relax_delay":300, "rounds": 1000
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