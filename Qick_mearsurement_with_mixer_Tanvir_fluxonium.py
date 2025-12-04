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
# from attrdict import AttrDict


Pyro4.config.SERIALIZER = "pickle"
Pyro4.config.PICKLE_PROTOCOL_VERSION=4

ns_host = "192.168.0.103"  # change board use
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

hw_cfg={"ro_ch":6,  #
        "ro_ch_nqz":1,
        "qubit_ch": 0, #fluxonium charge line channel is 4
        "qubit_ch_nqz": 1,
        "output_ch":[0],
        'qubit2_ch' : 2,
        'qubit2_ch_nqz' : 2,
         # 'DC_ch': 6,
       }


readout_cfg={
    "ro_length":2000, # [Clock ticks]
    "f_res":50.12, # [MHz]
    "ro_phase":0,
    "adc_trig_offset": 175, # [Clock ticks]
    "ro_gain":2000 # 1 - 32000
    }

# pi_gain=27090#integer

# qubit_cfg={
#     "sigma":soccfg.us2cycles(0.2, gen_ch=hw_cfg['qubit_ch']),
#     "sigma_selective": soccfg.us2cycles(0.100, gen_ch=hw_cfg['qubit_ch']),
#     "pi_gain":pi_gain,
#     "pi2_gain":pi_gain//2, 
#     # "f_ge" :3455.407,
#     "f_ge" :5438.8,
#     "sigma_ef":soccfg.us2cycles(0.06, gen_ch=hw_cfg['qubit_ch']),
#     "f_ef":4465.1,
#     "relax_delay": 60,
#     "pi_ef":8150,   #int
# }

pi_gain = 10000#integer
# pi_gain=30000#integer

qubit_cfg={
    # "sigma":soccfg.us2cycles(0.05*2*6, gen_ch=hw_cfg['qubit_ch']),
    "sigma":soccfg.us2cycles(0.05*3, gen_ch=hw_cfg['qubit_ch']),
    "sigma_selective": soccfg.us2cycles(0.100*6, gen_ch=hw_cfg['qubit_ch']),
    "pi_gain":pi_gain,
    "pi2_gain":pi_gain//2, 
    # "f_ge" :3455.407,
    # "f_ge" :2302.8,
    "f_ge" :3058.4,
    "sigma_ef":soccfg.us2cycles(0.05*2, gen_ch=hw_cfg['qubit_ch']),
    "f_ef":2515.7,
    "relax_delay": 400,
    "pi_ef":8150,   #int
}

g_average = (-2.145931785742326-0.4113739552826984j)
e_average = (-1.2990768462843372-0.4512001038804708j)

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
    F_list.append(fidelity)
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
        "frequency": 8030.6, # [MHz]
        "adc_trig_offset": 0, # [Clock ticks]
        "soft_avgs": 5000
        }


config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_config}
prog =LoopbackProgram(soccfg, config)
adc1, adc2 = prog.acquire_decimated(soc, load_pulses=True, progress=True, debug=False)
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
    class SingleToneSpectroscopyProgram(qk.AveragerProgram):
        def __init__(self, soccfg, cfg, prePulse_ge=False):
        
            self.cfg = cfg
        
            self.prePulse_ge = prePulse_ge
            super().__init__(soccfg, self.cfg)
        def initialize(self):
            cfg=self.cfg   
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
            
            for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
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
            self.sync_all(200)  # give processor some time to configure pulses
        
        def body(self):
            if self.prePulse_ge:
                self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
                self.sync_all(self.us2cycles(0.005)) # align channels and wait 50ns
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=self.cfg['output_ch'],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))                 
    
    
    expt_cfg={"reps":2000,
              "center":50.0, # Mhz 
              "span": 5#Mhz
            #   "center":5000, "span":10000
            , "expts":100
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    config['relax_delay'] = 10  #us
    # config['ro_length'] = 3000
    
    start = datetime.now()
    fig, axes = plt.subplots(2,1)
    for ro_gain in [2000]:
    # for ro_gain in [500,1000,2000,3000]:

        config['ro_gain'] = int(ro_gain)
        
        S21_complex = np.zeros([2,expt_cfg["expts"]],dtype = 'complex')
        
        for iqubit, qubit_pulse in enumerate([False]):
            fpts=expt_cfg["center"] + expt_cfg["span"]*np.linspace(-0.5, 0.5, expt_cfg["expts"])
            
            amps=[]
            phases = []
            avgi_list = []
            avgq_list = []
            for f in tqdm(fpts):
                config["frequency"]=f
            
                rspec=SingleToneSpectroscopyProgram(soccfg, config,prePulse_ge=qubit_pulse)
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
            
            
            params = lmfit.Parameters()
            
            if ys.mean() < 0.5*(ys.max() + ys.min()):
                omega_0 = xs[np.argmax(ys)]
            else:
                omega_0 = xs[np.argmin(ys)]
            
            params.add('kappa_prod', value= (np.max(np.abs(amps))*0.2)**2.001, min = 0)#,vary = False)
            params.add('omega_c', value=omega_0*1.000002,min = omega_0*0.9998, max = omega_0 * 1.0002)#,vary = False)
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
            plt.plot(xs, ys,  "-o",markersize=4,label = 'ro gain = %s'%( config['ro_gain']))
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
            
        axes[0].plot(xs, abs(S21_complex[1] - S21_complex[0]),  "-o",markersize=4, label = 'g,e,dofference')
        plt.legend()
    # bla

#%% 2D cavity Spectroscopy
if 1: # cavity Spec.
    class SingleToneSpectroscopyProgram(qk.AveragerProgram):
        def __init__(self, soccfg, cfg, prePulse_ge=False):
        
            self.cfg = cfg
        
            self.prePulse_ge = prePulse_ge
            super().__init__(soccfg, self.cfg)
        def initialize(self):
            cfg=self.cfg   
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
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
            self.sync_all(200)  # give processor some time to configure pulses
        
        def body(self):
            if self.prePulse_ge:
                self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
                self.sync_all(self.us2cycles(0.005)) # align channels and wait 5ns
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))                 
    
    expt_cfg={"reps":2000,
              "center":50, # Mhz 
              "span":20 #Mhz
            #   "center":5000, "span":10000
            , "expts":100
             }
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    config['relax_delay'] = 10
    # config['ro_length'] = 3000
    
    
    fig, axes = plt.subplots(2,1)
    # for ro_gain in np.linspace(3000,8000,1):
    # for ro_gain in [3000]:
    # voltage_list = np.linspace(-1,2.2, 41)
    #voltage_list = np.linspace(-5,5, 151)
    current_list = np.linspace(1.6,2.3, 51)

    QD=np.zeros(config['expts'])
    N_VEC = np.arange(len(current_list))
    f_r=[]
    import mclient
    yoko = mclient.instruments['yoko']
    for N in N_VEC:
        plt.close()
        print('N:',N)
        # config['ro_gain'] = int(ro_gain)
        # yoko.set_voltage(voltage_list[N])
        yoko.do_ramp_current(current_list[N])
        for qubit_pulse in [False]:
            fpts=expt_cfg["center"] + expt_cfg["span"]*np.linspace(-0.5, 0.5, expt_cfg["expts"])
            
            amps=[]
            phases = []
            avgi_list = []
            avgq_list = []
            for f in tqdm(fpts):
                config["frequency"]=f
            
                rspec=SingleToneSpectroscopyProgram(soccfg, config,prePulse_ge=qubit_pulse)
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
            params.add('omega_c', value=fpts[np.argmin(np.abs(amps))]*1.000002,min = fpts[np.argmin(np.abs(amps))]*0.9998, max = fpts[np.argmin(np.abs(amps))] * 1.0002)#,vary = False)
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
    yoko.set_voltage(0)
    # fre_list=np.array(fre_list)
    QD=QD[:,1:N+2]  
    X1=current_list[:N+1]
    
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
    plt.ylabel('Freqeuncy(MHz)')
    # plt.xlabel('time (hour)')
    plt.xlabel('current(mA)')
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
    class SingleToneSpectroscopyProgram_with_offset(qk.AveragerProgram):
        def __init__(self, soccfg, cfg, prePulse_ge=False):
        
            self.cfg = cfg
        
            self.prePulse_ge = prePulse_ge
            super().__init__(soccfg, self.cfg)
        def initialize(self):
            cfg=self.cfg   
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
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
    class PulseProbeSpectroscopyProgram(qk.RAveragerProgram):
        def initialize(self):
            cfg=self.cfg
            
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        
            for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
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
            
            self.sync_all(self.us2cycles(1))
        
        def body(self):
            self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
            self.sync_all(self.us2cycles(0.5)) # align channels and wait 50ns
    
            #trigger measurement, play measurement pulse, wait for qubit to relax
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=self.cfg['output_ch'],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))
    
        def update(self):
            self.mathi(self.q_rp, self.r_freq, self.r_freq, '+', self.f_step) # update frequency list index
    
    
    span= 200
    # center =6258.544
    center =4810
    npts = 200

    # qubit_cfg['sigma_selective'] =50
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,"rounds":1,
              # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
             }
    
    cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    cfg['qubit_gain'] = int(qubit_cfg['pi_gain'])
    # cfg['qubit_gain'] = 30000
    cfg['sigma_selective'] = cfg['sigma']
    cfg['relax_delay'] = 10
    # cfg['ro_gain'] = 2000
    print(cfg)
    # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),

    qspec_ge=PulseProbeSpectroscopyProgram(soccfg, cfg)
    expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True, debug=False)
    

    # print(config)
    fig, axes = plt.subplots(2,1)#figsize=(13,13))
    # plt.suptitle('qubit spectroscopy')
    plt.suptitle('q_spec,current=%s mA, qubit_gain=%s ,qubit_sigma=%s c_cycs'%(yoko.get_current(),cfg['qubit_gain'],cfg['sigma']) )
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
    
#%% 2d Qubit spectro
if 1:#2d SSB
    from datetime import datetime
    class PulseProbeSpectroscopyProgram(qk.RAveragerProgram):
        def initialize(self):
            cfg=self.cfg
            
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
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
            
            self.sync_all(self.us2cycles(1))
        
        def body(self):
            self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
            self.sync_all(self.us2cycles(0.5)) # align channels and wait 50ns
    
            #trigger measurement, play measurement pulse, wait for qubit to relax
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))
    
        def update(self):
            self.mathi(self.q_rp, self.r_freq, self.r_freq, '+', self.f_step) # update frequency list index
    
   
    start_time = datetime.now()
    # span =10
    # center = 6258.544
    center = 1800
    npts = 800
    
    QD=np.zeros(npts)
    fre_list=[]
    N_VEC=np.arange(10)
    for N in N_VEC:
        print('N:',N)
        span =1000
        # center = 6258.544
        # center = 3500 + N * 100
        # npts = 200
        
        # qubit_cfg['sigma_selective'] = 200 # int(qubit_cfg['sigma'])
        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1,
                  # "probe_length":soccfg.us2cycles(2, gen_ch=2), 
                  "rounds": 1000
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        # cfg['qubit_gain'] = 2500

        # cfg['relax_delay'] = 400
        # print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    
        qspec_ge2d=PulseProbeSpectroscopyProgram(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_ge2d.acquire(soc,load_pulses=True,progress=True, debug=False)
        

        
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
    plt.xlabel('current(mA)')    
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
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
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
    class SingleToneSpectroscopyProgram_with_offset(qk.AveragerProgram):
        def __init__(self, soccfg, cfg, prePulse_ge=False):
        
            self.cfg = cfg
        
            self.prePulse_ge = prePulse_ge
            super().__init__(soccfg, self.cfg)
        def initialize(self):
            cfg=self.cfg   
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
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
             

            self.sync_all(200)  # give processor some time to configure pulses
        
        def body(self):
            if self.prePulse_ge:
                self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
                self.sync_all(self.us2cycles(0.005)) # align channels and wait 50ns
            self.measure(pulse_ch=self.cfg["ro_ch"],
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
     
            
            self.sync_all(self.us2cycles(1))
        
        def body(self):
       
            
            self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
    
            #trigger measurement, play measurement pulse, wait for qubit to relax
            self.measure(pulse_ch=self.cfg["ro_ch"],
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))
    
        def update(self):
            self.mathi(self.q_rp, self.r_freq, self.r_freq, '+', self.f_step) # update frequency list index
    
   
    start_time = datetime.now()

    center = 3650
    span = 2000 
    npts = 1500
    
    QD=np.zeros(npts)
    QE=np.zeros(npts)
    fre_list=[]
    N_VEC=np.arange(10)
        
    fig, axes = plt.subplots(2,1)

    voltage_list = np.linspace(-1.85,-1.7,16)
    # voltage_list = np.linspace(-2.55,-2.25,2)
    # voltage_list = [-30000]
    # QD=np.zeros(config['expts'])
    N_VEC = np.arange(len(voltage_list))


    import mclient
    yoko = mclient.instruments['yoko']

    for N in N_VEC:
        
        expt_cfg={"reps":2000,
                  "center":50, # Mhz 
                  
                  "span":10#Mhz
                #   "center":5000, "span":10000
                , "expts":100
                 }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        
        config['relax_delay'] = 10
   


        fig, axes = plt.subplots(2,1)
        # for ro_gain in np.linspace(3000,8000,1):
        # for ro_gain in [3000]:
        # voltage_list = np.linspace(-30000, 0, 11)
        # voltage_list = [-30000]
        # QD=np.zeros(config['expts'])

        print('N:',N)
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

        
        



        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 2000,
                  # "probe_length":soccfg.us2cycles(2, gen_ch=2), 
                  "rounds": 1
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg, **expt_cfg} #combine configs
        print('res frequency:',fpts[np.argmax(amps)])
        cfg['sigma_selective'] = cfg['sigma']
        # cfg['f_res'] =47.2
        cfg['f_res'] =fpts[np.argmax(amps)]
        cfg['qubit_gain'] = 10000
        # if voltage_list[N]<-2.27:
        #     cfg['qubit_gain'] = 6000
        #     cfg['f_res'] =48.2

        # else:
        #     cfg['qubit_gain'] = int(cfg["pi_gain"])
        #     cfg['f_res'] =fpts[np.argmax(amps)]
        # if voltage_list[N]>-2.26 and voltage_list[N]<-2.24:
        #     cfg['qubit_gain'] = 8000
        #     # cfg['f_res'] =48.2
        # else:
        #     cfg['qubit_gain'] = 8000
            # cfg['f_res'] =48.2

        cfg['relax_delay'] = 10
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
    
        qspec_gey2d=PulseProbeSpectroscopyProgram_with_offset(soccfg, cfg)
        expt_pts, avgi, avgq = qspec_gey2d.acquire(soc,load_pulses=True,progress=True, debug=False)
        

        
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
        
        plt.close('all')
        
        time.sleep(5)
    end_time = datetime.now()
    end_time1 = datetime.now()
    total_time = ((end_time1 - start_time).seconds + (end_time1 - start_time).microseconds*1e-6)/3600
    print('Duration: {}'.format(end_time1 - start_time))   
    fre_list=np.array(fre_list)
    Z=QD[:,1:N+2]  
    Z2=QE[:,1:N+2]  
    X1=voltage_list[0:len(fre_list)]
    

    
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
    X,Y = np.meshgrid(X,Y)
  

    
    avrag1=np.mean(Z,axis=0)
    avrag2=np.mean(Z2,axis=0)

    Xw,Yw = np.meshgrid(avrag1,expt_pts)
    Z=Z-Xw
    Xw,Yw = np.meshgrid(avrag2,expt_pts)
    Z2=Z2-Xw

    plt.figure(figsize=(13,7))
    plt.subplot(211) 
    plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.2)
    plt.colorbar()
    plt.ylabel('Freqeuncy')
    # plt.xlabel('time (hour)')
    # plt.xlabel('dc offset')
    
    plt.subplot(212)
        
    plt.pcolormesh(X,Y,Z2)
    plt.colorbar()
    plt.ylabel('Freqeuncy')
    # plt.xlabel('time (hour)')
    plt.xlabel('Yoko current')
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

#%% ef Spec
 
if 1: # ef ssb
    class PulseProbeSpectroscopyProgram(qk.RAveragerProgram):
        def __init__(self, soccfg, cfg, prePulse_e=True):
        
            self.cfg = cfg
            
            self.prePulse_e = prePulse_e # If true prepulse qubit to e state using f_ge, pi_gain
    
            super().__init__(soccfg, self.cfg)
    
        def initialize(self):
            cfg=self.cfg
            
            
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
            
            self.declare_readout(ch=0, length=cfg["ro_length"],
                                     freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
    
            self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
            self.r_freq=self.sreg(cfg["qubit_ch"], "freq")   # get frequency register for qubit_ch    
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
            
            self.probePulse_kw = dict(ch=cfg["qubit_ch"], style="arb", freq=self.f_start, 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["qubit_gain"])
            if True:
                self.add_gauss(ch=cfg["qubit_ch"], name="probe_gauss4w", 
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
    
    
    span = 40
    center = 2515#4130.9-200
    npts = 100
    


    
    expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,"rounds":1,
              # "probe_length":soccfg.us2cycles(1, gen_ch=0), 
               "qubit_gain":int(qubit_cfg['pi_gain'])
               # "qubit_gain":30000
             }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['sigma_selective'] = int(qubit_cfg['sigma_ef'])
    # config['probe_length'] = soccfg.us2cycles(1.0, gen_ch=0)
    # config['ro_gain'] = 3000
    config['relax_delay'] = 10
    print(config)
    qspec_ef=PulseProbeSpectroscopyProgram(soccfg, config, prePulse_e=True)
    expt_pts, avgi, avgq = qspec_ef.acquire(soc,load_pulses=True,progress=True, debug=False)
    
    
    # print(config)
    fig, axes = plt.subplots(2,1)
    plt.suptitle('ef spectroscopy,current=%s mA, qubit_gain=%s ,qubit_sigma=%s c_cycs'%(yoko.get_current(),cfg['qubit_gain'],cfg['sigma']))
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
    
    
#%% 2d ef spec
class PulseProbeSpectroscopyProgram(qk.RAveragerProgram):
    def __init__(self, soccfg, cfg, prePulse_e=True):
    
        self.cfg = cfg
        
        self.prePulse_e = prePulse_e # If true prepulse qubit to e state using f_ge, pi_gain

        super().__init__(soccfg, self.cfg)

    def initialize(self):
        cfg=self.cfg
        
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        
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

   

span = 5
center = 2889.37#4130.9-200
npts = 100
qubit_cfg['sigma_selective'] = int(qubit_cfg['sigma_ef'] * 35 )
expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1,"rounds":1000,
          # "probe_length":soccfg.us2cycles(1, gen_ch=0), 
          "qubit_gain":int(qubit_cfg['pi_ef']/35)
         }
config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} 
N = 300
ef_2d = np.zeros([N,npts])
for i in range(N):    
    qspec_ef2d=PulseProbeSpectroscopyProgram(soccfg, config, prePulse_e=True)
    expt_pts, avgi, avgq = qspec_ef2d.acquire(soc,load_pulses=True,progress=True, debug=False)
    

    
    # print(config)
    fig, axes = plt.subplots(2,1,)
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
    
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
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
    
    start = soccfg.us2cycles(0.002, gen_ch=hw_cfg['qubit_ch'])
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
    
    config['relax_delay'] = 200
    
    # config['f_ge'] =4510
    print(config)
        
    results_amp=[]
    results_angle=[]
    for length in tqdm(expt_pts):
        config["pulse_length"]=length
    
        rabi=LengthRabiProgram(soccfg, config)
        avgi,avgq = rabi.acquire(soc, load_pulses=True, progress=False,debug=False)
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

    class AmplitudeRabiProgram(qk.RAveragerProgram):
     def initialize(self):
         cfg=self.cfg
         
         self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
         self.r_gain=self.sreg(cfg["qubit_ch"], "gain")   # get gain register for qubit_ch    
         
         self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #readout
         self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
         for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
             self.declare_readout(ch=ch, length=cfg["ro_length"],
                                  freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
         
         f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
         f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
     
         # add qubit and readout pulses to respective channels
         if True:
              self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
              self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
                                       waveform="qubit")
         else:
                  
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
                                  length=cfg['sigma'])
         self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                  length=cfg["ro_length"])
     
         
     #         self.set_pulse_registers(ch=cfg["cool_ch"], style="const", freq=0, phase=0, gain=cfg["cool_gain"], 
     #                                  length=cfg["cool_length"])
         
         self.sync_all(self.us2cycles(500))
     
     def body(self):
         # self.trigger(pins=[0], width=6451)
         # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
         for _ in range(1):
            self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
         self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
     
         #trigger measurement, play measurement pulse, wait for qubit to relax
         self.measure(pulse_ch=self.cfg["ro_ch"], 
              adcs=self.cfg['output_ch'],
             #  pins = [0,1,2,3],
              adc_trig_offset=self.cfg["adc_trig_offset"],
              wait=True,
              syncdelay=self.us2cycles(self.cfg["relax_delay"]))
     
     def update(self):
         self.mathi(self.q_rp, self.r_gain, self.r_gain, '+', self.cfg["step"]) # update gain of the Gaussian pi pulse
    
    start=100
    end=32000
    npts=51
    
    expt_cfg={
            "start":start, "step":(end-start)//npts, "expts":npts, "reps": 1, 
            "rounds":2000
           }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['qubit_ch'] = config['qubit2_ch']
    # config['sigma'] = soccfg.us2cycles(0.05, gen_ch=config['qubit_ch'])
    # config['ro_gain'] = config['ro_gain']
    # config['relax_delay'] = 800
    # config['f_res'] = 8030.6
    # config['f_ge'] =1042
    print(config)
    rabi=AmplitudeRabiProgram(soccfg, config)
    x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True, debug=False)
    
    

    
    phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
    amp = np.abs(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]))
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    fig, axes = plt.subplots(2,1,figsize=(7,7))
    axes[0].plot(x_pts, amp,'o-')
    axes[1].plot(x_pts, phase,'o-')
    
    xs=x_pts
    ys=amp
    # ys = avgi[0][0]
    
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

#%% Power ef Rabi
if 1:# power ef Rabi
    class AmplitudeRabiProgram(qk.RAveragerProgram):
        def __init__(self, soccfg, cfg, probe='ge', prePulse_ge=False):
        
            self.cfg = cfg
            
            self.probe = probe #  If true pi pulse f_ge and do power rabi at f_ef
            self.prePulse_ge = prePulse_ge
            super().__init__(soccfg, self.cfg)
            
        def initialize(self):
            cfg=self.cfg
            
            self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
            self.r_gain=self.sreg(cfg["qubit_ch"], "gain")   # get gain register for qubit_ch    
            self.r_gain2 = 4   
            self.safe_regwi(self.q_rp, self.r_gain2, cfg['start']) 
    
            
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
            for ch in [0]: #configure the readout lengths and downconversion frequencies
                self.declare_readout(ch=ch, length=cfg["ro_length"],
                                     freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
            
            f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
            self.f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
            
            if self.probe == 'ef':
                self.f_ef = self.freq2reg(cfg["f_ef"], gen_ch=cfg["qubit_ch"])
                
            if self.probe=='ef' or self.prePulse_ge:
                # define eg pi pulse
                self.add_gauss(ch=cfg["qubit_ch"], name="eg_gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
                self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                             phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                             gain=cfg["pi_gain"], 
                                             waveform="eg_gauss4w")
                self.set_pulse_registers(**self.piPulse_eg_kw)
    
                  
            self.f_probe = self.f_ef if self.probe=='ef' else self.f_ge
            self.add_gauss(ch=cfg["qubit_ch"], name="probe_gauss4w", sigma=cfg["sigma_ef"], length=cfg["sigma_ef"]*4)
            self.probePulse_kw = dict(ch=cfg["qubit_ch"], style="arb", freq=self.f_probe, 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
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
            self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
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
    end=32000
    npts=101
    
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
    # config['sigma_ef'] =  int(qubit_cfg['sigma'])
    # config['f_ef'] = 2571.01
    # config['f_probe'] = config['f_ef']
    
    print(config)
    fit_amps = []
    # prePulse_ge = 1
    # for prePulse_ge in [True]:
    for prePulse_ge in [True, False]:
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
    yoko.do_ramp_current(0)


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
    
            
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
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
    class SingleShotProgram(qk.RAveragerProgram):
        def __init__(self, soccfg, cfg,  prePulse_ge=False):
        
            self.cfg = cfg
            self.prePulse_ge = prePulse_ge
            super().__init__(soccfg, self.cfg)
        def initialize(self):
            cfg=self.cfg
            self.r_thresh = 6
            # self.regwi(0,self.r_thresh,cfg["reset_threshold"])            

            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
            for ch in [0,1]: #configure the readout lengths and downconversion frequencies
                self.declare_readout(ch=ch, length=cfg["ro_length"],
                                     freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
            print(self.prePulse_ge)
            # if self.prePulse_ge:                
            #     cfg["start"]=cfg["pi_gain"]#0
            # else:
            # cfg["start"]=0   
            # cfg["step"]=cfg["pi_gain"]
            # cfg["reps"]=cfg["shots"]
            # cfg["expts"]=2
            
            self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
            self.r_gain=self.sreg(cfg["qubit_ch"], "gain")   # get frequency register for qubit_ch    
            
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
            self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
    
            #trigger measurement, play measurement pulse, wait for qubit to relax
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))
            
            # self.wait_all(200) # pause until 200 clocks past the end of the readout window
            # self.sync_all(self.us2cycles(4))
            # # self.wait_all(200)
            # self.read(0,0,"lower",2)
            # self.read(0,0,"upper",3)

            
            # self.condj(0,2,'<',self.r_thresh,'after_reset')  # when the conditional statement is False, play the pulse below, otherwise skip it
            # # self.sync_all(2000)

            # self.regwi(self.q_rp, self.r_gain, self.cfg["pi_gain"])  #pi pulse qubit
            # # self.mathi(0,self.n_reset, self.n_reset, "+", 1)
            # self.pulse(ch=self.cfg["qubit_ch"])
            # # self.sync_all(self.us2cycles(0.05))
            # # self.pulse(ch=self.cfg["qubit_ch"])
            # self.label('after_reset')
          

            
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
            self.mathi(self.q_rp, self.r_gain, self.r_gain, '+', self.cfg["step"]) # update frequency list index
            
        def acquire(self,soc, load_pulses=True, progress=False, debug=False):
            super().acquire(soc, load_pulses=load_pulses, progress=progress, debug=debug)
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
            
            # readout_cfg['ro_gain'] = 2500
            # readout_cfg['ro_length'] = 2500
            
            config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
            # config['relax_delay'] = 600
            # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            readout_cfg['f_res'] = 47.9
            
            # config['ro_gain'] = int(sweep_item2)

            if set_thres:
                config["ro_phase"] = 0
            print(config)
            ssp=SingleShotProgram(soccfg, config,prePulse_ge=True)
            di0, dq0, di1, dq1 = ssp.acquire(soc, load_pulses=True,progress=True, debug=False)

            

            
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
 
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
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
            super().acquire(soc, load_pulses=load_pulses, progress=progress, debug=debug)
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
            config['ar_delay'] = 0.5 # us
            config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            # twpa_pump.do_set_power(sweep_item)
            # twpa_pump.do_set_frequency(sweep_item2)
            # config['f_res'] = 49.91
            
            # # config['ro_gain'] = int(sweep_item2)
            config['ro_gain'] = 2500
            # config['ro_length'] = 3000
            # if set_thres:
                # config["ro_phase"] = 0
            print(config)
            ssp=SingleShotProgram(soccfg, config,prePulse_ge=True)
            di0, dq0, di1, dq1 = ssp.acquire(soc, load_pulses=True,progress=True, debug=False)

            

            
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
if 1: #T1
    class T1Program(qk.RAveragerProgram):
        def initialize(self):
            cfg=self.cfg
            
            self.q_rp=self.ch_page(cfg["qubit_ch"])     # get register page for qubit_ch
            self.r_wait = 3
            self.regwi(self.q_rp, self.r_wait, self.us2cycles(cfg["start"]))
    
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
            for ch in [0]: #configure the readout lengths and downconversion frequencies
                self.declare_readout(ch=ch, length=cfg["ro_length"],
                                     freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
            
            f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
            f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
    
            # add qubit and readout pulses to respective channels
            if True:
                self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
                self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
                                         waveform="qubit")
            else:
               self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
                                        length=cfg["sigma"])
    
            # self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
                                    #  length=4*cfg["sigma"])
            self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                     length=cfg["ro_length"])
    
            self.sync_all(self.us2cycles(500))
    
        
        def body(self):
            self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
            self.sync_all()
            self.sync(self.q_rp,self.r_wait)
    
            #trigger measurement, play measurement pulse, wait for qubit to relax
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))
        
        def update(self):
            self.mathi(self.q_rp, self.r_wait, self.r_wait, '+', self.us2cycles(self.cfg["step"])) # update frequency list index
    
    
    
    expt_cfg={ "start":0, "step":2, "expts":100, "reps": 1,
        "relax_delay":400,"rounds": 1500
        }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    
    
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    print(config)
    t1p=T1Program(soccfg, config)
    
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
    
        
    params = [ ys.mean(),xs[-1]/4, (ys.max()-ys.min())]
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

# %% T2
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
            
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
            for ch in [0]: #configure the readout lengths and downconversion frequencies
                self.declare_readout(ch=ch, length=cfg["ro_length"],
                                     freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
            
            f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
            f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
    
            # add qubit and readout pulses to respective channels
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
                                     waveform="qubit")
            self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                     length=cfg["ro_length"])        
            
            self.sync_all(self.us2cycles(0.2))
        
        def body(self):
            self.regwi(self.q_rp, self.r_phase, 0)
            
            self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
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
    
    expt_cfg={"start": 0, "step": 0.5,
              "phase_step": soccfg.deg2reg(6*360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":100,
              "reps": 1, 
              "rounds":1500
           }
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['f_ge'] = 4813.394
    qubit_cfg['f_ge'] = config['f_ge']
    
    print(config)
    
    t2p=RamseyProgram(soccfg, config)
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True, debug=False)
    phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
    amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))    
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    # xs=x_pts
    ys=amp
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




# %% repeat T2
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
            
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
            for ch in [0]: #configure the readout lengths and downconversion frequencies
                self.declare_readout(ch=ch, length=cfg["ro_length"],
                                     freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
            
            f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
            f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
    
            # add qubit and readout pulses to respective channels
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
                                     waveform="qubit")
            self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                     length=cfg["ro_length"])        
            
            self.sync_all(self.us2cycles(0.2))
        
        def body(self):
            self.regwi(self.q_rp, self.r_phase, 0)
            
            self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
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


expt_cfg={"start": 0, "step": 0.2,
          "phase_step": soccfg.deg2reg(10*360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
         "expts":100,
          "reps": 1, 
          "rounds":300
       }

save_proj = np.zeros(expt_cfg['expts'])

start_time = datetime.now()

for irun in np.arange(200):
    

    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['f_ge'] = 4814.39
    qubit_cfg['f_ge'] = config['f_ge']
    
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

# %% T2 echo
if 1:#T2
    class RamseyProgramEcho(qk.RAveragerProgram):
        def initialize(self):
            cfg=self.cfg
            
            self.q_rp=self.ch_page(cfg["qubit_ch"])     # get register page for qubit_ch
            self.r_wait = 3
            self.r_phase2 = 4
            self.r_phase=self.sreg(cfg["qubit_ch"], "phase")
            self.regwi(self.q_rp, self.r_wait, self.us2cycles(cfg["start"]))
            self.regwi(self.q_rp, self.r_phase2, 0)
            
            self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
            for ch in [0]: #configure the readout lengths and downconversion frequencies
                self.declare_readout(ch=ch, length=cfg["ro_length"],
                                     freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
            
            f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
            f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
    
            # add qubit and readout pulses to respective channels
            
            # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
            #                          waveform="qubit")
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.pi_half_Pulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi2_gain"], 
                                     waveform="qubit_pi2")
            
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi_gain"], 
                                     waveform="qubit")
            
            
            # self.set_pulse_registers(**self.pi_half_Pulse_eg_kw)            
            self.set_pulse_registers(**self.piPulse_eg_kw)

            
            self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                     length=cfg["ro_length"])        
            
            self.sync_all(self.us2cycles(0.2))
        
        def body(self):
            self.regwi(self.q_rp, self.r_phase, 0)
            
            # self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
            # self.mathi(self.q_rp, self.r_phase, self.r_phase2,"+",0)
            # self.sync_all()
            # self.sync(self.q_rp,self.r_wait)
    
            # self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
            # self.sync_all(self.us2cycles(0.05))
            
            
            self.setup_and_pulse(**self.pi_half_Pulse_eg_kw)
            # self.pulse(ch=self.cfg["qubit_ch"])
            self.sync(self.q_rp,self.r_wait)
            
            for i in range(self.cfg['N_echo']):
                self.setup_and_pulse(**self.piPulse_eg_kw)
                # self.pulse(ch=self.cfg["qubit_ch"])
                self.sync(self.q_rp,self.r_wait)
            
            self.set_pulse_registers(**self.pi_half_Pulse_eg_kw)
            self.mathi(self.q_rp, self.r_phase, self.r_phase2,"+",0)
            # self.setup_and_pulse(**self.pi_half_Pulse_eg_kw)
            self.pulse(ch=self.cfg["qubit_ch"])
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
    
    expt_cfg={"start": 0, "step": 0.5,"N_echo":1,
              "phase_step": soccfg.deg2reg(6*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":100,
              "reps": 1, "rounds":2500
           }
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['f_ge'] = config['f_ge']
    
    print(config)
    
    t2p=RamseyProgramEcho(soccfg, config)
    x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True, debug=False)
    phase = np.angle(np.exp(1j*1)*(avgi[0][0]+1j*avgq[0][0]), deg =True)
    amp = np.abs(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]))  
    vproj = (e_average - g_average)/np.abs(e_average - g_average)
    proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
    proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
    
    ys=proj
    expt_pts=[soccfg.us2cycles(expt_cfg["start"]) + ii*soccfg.us2cycles(expt_cfg["step"]) for ii in range(expt_cfg["expts"])]
    xs = [soccfg.cycles2us(ii) for ii in expt_pts]
    xs=np.array(xs) * (1 + config['N_echo'])
    
    def t2_fit(x, *p):
        ofs, tau, amplitude, freq, phi0 = p
        sine = np.sin(2 * np.pi * x * freq + phi0)
        est = ofs + amplitude *np.exp(-x/tau)*sine
        return est
         
    
    
    amp0 = (np.max(ys) - np.min(ys)) / 2
    fftys = np.abs(np.fft.fft(ys - np.average(ys)))
    fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
    f0 = np.abs(fftfs[np.argmax(fftys)])
        
    params = [ ys.mean(),xs[-1], amp0, f0, 0]
    pres, pcov = sciopt.curve_fit(t2_fit, xs, ys, params)
    # plt.plot(xs, fit_T1(xs, *pres), label='pi_amp={:.10g} MHz'.format(pres[1]/2))
    print(pres)
    plt.legend()   
    
    fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
    ax0.set_title('T2E')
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







# %% active reset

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
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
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
        self.read(0,0,"lower",2)
        self.read(0,0,"upper",3)
        # self.mathi(self.q_rp,self.r_gain,self.r_gain2,"+",0)
        
        # self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
        # self.sync_all(self.us2cycles(0.05))
        
        self.condj(0,2,'<',self.r_thresh,'after_reset')  # when the conditional statement is False, play the pulse below, otherwise skip it
        
        self.sync_all(self.us2cycles(0.05))
        self.regwi(self.q_rp, self.r_gain, self.cfg["pi_gain"])  #pi pulse qubit
        # self.mathi(0,self.n_reset, self.n_reset, "+", 1)
        self.pulse(ch=self.cfg["qubit_ch"])

        self.label('after_reset')
        
        
        
        
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        # self.memwi(0,self.n_reset,123)
        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.measure(pulse_ch=self.cfg["ro_ch"], 
              adcs=[0],
              adc_trig_offset=self.cfg["adc_trig_offset"],
              wait=True, 
              # syncdelay=self.us2cycles(self.cfg["relax_delay"])
              # syncdelay=self.us2cycles(10)
              )
        self.wait_all(200) # pause until 200 clocks past the end of the readout window
        self.sync_all(self.us2cycles(self.cfg['ar_delay']))
        # self.wait_all(3000)
        

    def update(self):
        self.mathi(self.q_rp, self.r_gain2, self.r_gain2, '+', self.cfg["step"]) # update gain


expt_cfg={
        "start":2323, "step":0, "expts":1000, "reps": 1, 'n_reset' : 0, 
       }

ro_phase_list = np.linspace(0, 2*np.pi, 1)

for ro_phase in ro_phase_list:
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config["threshold"] = -100

    config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
    config['ar_delay'] = 1
    # config["ro_phase"]=soccfg.deg2reg(ro_phase*180/np.pi, gen_ch=0)
    print(config)
    areset=ActiveResetProgram(soccfg, config)
    expt_pts,avgi,avgq = areset.acquire(soc, readouts_per_experiment=2, 
                                        save_experiments=None, load_pulses=True, progress=True,debug=False)
    
    plt.figure()
    plt.subplot(111,title="Active Reset ro_phase = %s"%(config['ro_phase']), xlabel="Pulse Amplitude", ylabel="Qubit Population")
    plt.plot(expt_pts,avgi[0][0],'o-', label="pre-reset I")
    plt.plot(expt_pts,avgq[0][0],'o-', label="pre-reset Q")
    plt.plot(expt_pts,avgi[0][1], 'o-', label="post-reset I")
    plt.plot(expt_pts,avgq[0][1], 'o-', label="post-reset Q")
    plt.legend()
    
    
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_active_reset.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)

plt.figure()
plt.subplot(111,title="Active Reset", xlabel="Pulse Amplitude", ylabel="Qubit Population")
plt.scatter(avgi[0][0],avgq[0][0], label="pre-reset")
plt.scatter(avgi[0][1],avgq[0][1], label="post-reset")

plt.legend()

QA = np.concatenate([avgi[0][0],avgq[0][0], avgi[0][1],avgq[0][1]])
fn1 = os.path.join(r'C:\_Data', 'datas/%s_active_reset.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn1, QA)

if config['reps'] == 1:
    
    plt.figure()
    xp = avgi[0][0]
    
    plt.subplot(111,title="Active Reset", xlabel="Pulse Amplitude", ylabel="Qubit Population")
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
    



#%%Parity 


class ParityMonitorProgram(qk.RAveragerProgram):        
    def initialize(self):
        cfg=self.cfg
        
        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_gain=self.sreg(cfg["qubit_ch"], "gain")   # get frequency register for qubit_ch  
        
        self.r_gain2=4
        self.regwi(self.q_rp, self.r_gain2, cfg["start"])        

        self.r_thresh = 6
        # self.regwi(0,self.r_thresh,config["threshold"]*cfg["ro_length"])
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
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
                                     phase=self.deg2reg(-90, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi2_gain"], 
                                     waveform="gauss4w")
        self.set_pulse_registers(**self.Ypi2Pulse_kw)        
        
        # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
        #                          waveform="qubit")
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])        
        
        self.sync_all(self.us2cycles(500))
    
    def body(self):

        self.setup_and_pulse(**self.piPulse_kw)
        # self.setup_and_pulse(**self.Xpi2Pulse_kw)
        # self.sync_all(self.cfg['parity_delay'])
        # self.setup_and_pulse(**self.Ypi2Pulse_kw)
        
        
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[0],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(1)
              )
        
        # self.sync_all(self.us2cycles(3)) # align channels and wait 50ns
        
    def update(self):
        self.mathi(self.q_rp, self.r_gain2, self.r_gain2, '+', self.cfg["step"]) # update frequency list index
            
    def acquire(self,soc, load_pulses=True, progress=False, debug=False):
        super().acquire(soc, load_pulses=load_pulses, progress=progress, debug=debug)
        return self.collect_shots()
        
    def collect_shots(self):
        shots_i0=self.di_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        shots_q0=self.dq_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_i1=self.di_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q1=self.dq_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_i0=self.di_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q0=self.dq_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        print(np.shape(self.di_buf))
        # print(self.di_buf)
        # shots_i1=[0]
        # shots_q1=[0]
        return shots_i0,shots_q0

expt_cfg={
        "start":0, "step":0, "expts":1, "reps": 1000,'parity_delay': soccfg.us2cycles(3.0775353210034626)
       }
config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
# config["threshold"] = 1
print(config)        
areset=ParityMonitorProgram(soccfg, config)
avgi,avgq = areset.acquire(soc, load_pulses=True, progress=True)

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

xs = np.arange(len(proj)) * 14e-3
ys = proj
plt.figure()
plt.subplot(111,title="parity", xlabel="time (ms)", ylabel="")
plt.plot(xs,ys,'o',markersize = 0.8)
plt.plot(xs,np.array(ys > np.abs(g_average - e_average)/2,dtype = int) *np.abs(g_average - e_average) ,'o-',markersize = 2)

plt.axhline(y=0,color = 'b', label ='g')
plt.axhline(y=np.abs(g_average - e_average),color = 'r',label = 'e')
plt.legend()

date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_parity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

QA = np.concatenate([xs,amp, phase,proj])
fn1 = os.path.join(r'C:\_Data', 'datas/%s_parity.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn1, QA)



#%%Parity repeat

class RamseyProgram(qk.RAveragerProgram):
    def initialize(self):
        cfg=self.cfg
        
        self.q_rp=self.ch_page(cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_wait = 3
        self.r_phase2 = 4
        self.r_phase=self.sreg(cfg["qubit_ch"], "phase")
        self.regwi(self.q_rp, self.r_wait, self.us2cycles(cfg["start"]))
        self.regwi(self.q_rp, self.r_phase2, 0)
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        for ch in [0]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # add qubit and readout pulses to respective channels
        self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
                                 waveform="qubit")
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])        
        
        self.sync_all(self.us2cycles(0.2))
    
    def body(self):
        self.regwi(self.q_rp, self.r_phase, 0)
        
        self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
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
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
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
        
        # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
        #                          waveform="qubit")
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])        
        
        self.sync_all(self.us2cycles(500))
    
    def body(self):

        # self.setup_and_pulse(**self.piPulse_kw)
        self.setup_and_pulse(**self.Xpi2Pulse_kw)
        self.sync_all(self.cfg['parity_delay'])
        self.setup_and_pulse(**self.Ypi2Pulse_kw)
        
        

        
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        # if self.cfg['active_reset']:
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[0],
             adc_trig_offset=self.cfg["adc_trig_offset"],
              )
        
        self.wait_all(200) # pause until 200 clocks past the end of the readout window
        self.sync_all(self.us2cycles(3))
        # self.wait_all(200)
        self.read(0,0,"lower",2)
        self.read(0,0,"upper",3)

        
        self.condj(0,2,'<',self.r_thresh,'after_reset')  # when the conditional statement is False, play the pulse below, otherwise skip it

        self.setup_and_pulse(**self.piPulse_kw)
        # self.sync_all(self.us2cycles(0.05))
        # self.pulse(ch=self.cfg["qubit_ch"])
        self.label('after_reset')  
        # else:
        #     self.measure(pulse_ch=self.cfg["ro_ch"], 
        #          adcs=[0],
        #          adc_trig_offset=self.cfg["adc_trig_offset"],
        #          wait=True,
        #          syncdelay=self.us2cycles(3)
        #           )
    def update(self):
        self.mathi(self.q_rp, self.r_gain2, self.r_gain2, '+', self.cfg["step"]) # update frequency list index
            
    def acquire(self,soc, load_pulses=True, progress=False, debug=False):
        super().acquire(soc, load_pulses=load_pulses, progress=progress, debug=debug)
        return self.collect_shots()
        
    def collect_shots(self):
        shots_i0=self.di_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        shots_q0=self.dq_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_i1=self.di_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q1=self.dq_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_i0=self.di_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q0=self.dq_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        print(np.shape(self.di_buf))
        # print(self.di_buf)
        # shots_i1=[0]
        # shots_q1=[0]
        return shots_i0,shots_q0
    
N = 10
T2_nsample = 100
save_proj = np.zeros(T2_nsample)

start_time = datetime.now()

for irun in np.arange(N):
    plt.close('all')
    expt_cfg={"start": 0, "step": 0.2,
              "phase_step": soccfg.deg2reg(10*360/101,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":T2_nsample,
              "reps": 1, 
              "rounds":300
           }
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    # config['f_ge'] = 4814.39
    detun = 10/expt_cfg['step']/expt_cfg['expts'] * 1e3 #in kHz
    
    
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
    # qubit_cfg['f_ge'] = config['f_ge'] - (fit_avg_f - detun)
    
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

    
    
    
    if delta_f > 80 and delta_f < 170:
        expt_cfg={
                "start":0, "step":0, "expts":1, "reps": 10000,'parity_delay': soccfg.us2cycles(parity_delay),
                'active_reset': True,
               }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        if config['active_reset']:
            config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
        # config["threshold"] = 1
        print(config)        
        areset=ParityMonitorProgram(soccfg, config)
        avgi,avgq = areset.acquire(soc, load_pulses=True, progress=True)
        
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
        
        xs = np.arange(len(proj)) * (5.7 + parity_delay)*1e-3
        ys = proj
        plot_average = 7
        plot_point = 2000
        
        plt.figure()
        plt.subplot(411,title="parity", xlabel="time (ms)", ylabel="")
        plt.plot(xs[:plot_point],ys[:plot_point],'o',markersize = 0.8)
        # plt.plot(xs,np.array(ys > np.abs(g_average - e_average)/2,dtype = int) *np.abs(g_average - e_average) ,'o-',markersize = 3)
        # plt.plot(range(expt_pts),avgi[0][1], 'o-', label="post-reset")
        plt.plot(moving_average(xs[:plot_point],plot_average),moving_average(ys[:plot_point],plot_average))
        plt.axhline(y=0,color = 'b', label ='g')
        plt.axhline(y=np.abs(g_average - e_average),color = 'r',label = 'e')
        plt.legend()
        plt.subplot(412)
        numbins = 50
        xlims = [np.min(ys),np.max(ys)]
        # plt.axvline(config["threshold"])
        plt.hist(ys, bins=numbins, range = xlims,  alpha=0.5)
    
        plt.xlabel('proj(a.u.)')    
    
    
        plt.legend()
    
        n_lags = 50
        x_lags = xs[0:n_lags]
        plt.subplot(212)
            
        ys = autocorr(proj,np.arange(n_lags))
        pl.plot(x_lags,ys ,'o', )
        
        params = lmfit.Parameters()
        params.add('ofs', value=0,vary = False)
        params.add('amplitude', value=np.max(ys))
        params.add('tau', value=x_lags[-1]/2.0, min=0.0)
        result = lmfit.minimize(exp_decay, params, args=(x_lags[2:], ys[2:]))
    #        lmfit.report_fit(params)
    #        result2 = lmfit.minimize(exp_decay, result.params, args=(xs,ys))
        lmfit.report_fit(result.params)
       
        plt.plot(x_lags, -exp_decay(result.params, x_lags, 0), label='Fit, tau = %.03f ms +/- %.03f ms '%(result.params['tau'].value, result.params['tau'].stderr))
        plt.legend(loc=0)
        plt.ylabel('auto corr')
        plt.xlabel('Time [ms]')
            # fig.axes[1].plot(x_lags, exp_decay(result.params, x_lags, ys), marker='s')
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_parity_%s.png'%(time.strftime('%Y%m%d/%H%M%S', date),irun))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([xs,amp, phase,proj])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_parity_%s.txt'%(time.strftime('%Y%m%d/%H%M%S', date),irun))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        
        
        
        
 
        


    
end_time = datetime.now()
run_time = ((end_time-start_time).seconds + (end_time-start_time).microseconds*1e-6)/3600
# run_time = 42/60
if N > 1:
    runs = np.arange(irun)/(irun) * run_time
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



#%%Parity repeat with more ro

class RamseyProgram(qk.RAveragerProgram):
    def initialize(self):
        cfg=self.cfg
        
        self.q_rp=self.ch_page(cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_wait = 3
        self.r_phase2 = 4
        self.r_phase=self.sreg(cfg["qubit_ch"], "phase")
        self.regwi(self.q_rp, self.r_wait, self.us2cycles(cfg["start"]))
        self.regwi(self.q_rp, self.r_phase2, 0)
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        for ch in [0]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # add qubit and readout pulses to respective channels
        self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
                                 waveform="qubit")
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])        
        
        self.sync_all(self.us2cycles(0.2))
    
    def body(self):
        self.regwi(self.q_rp, self.r_phase, 0)
        
        self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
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
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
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
                 syncdelay=self.us2cycles(3)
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
T2_nsample = 100
save_proj = np.zeros(T2_nsample)
save_freq1 =  np.zeros(N)
save_freq1_err =  np.zeros(N) + 100
save_freq2 =  np.zeros(N)
save_freq2_err =  np.zeros(N) + 100

save_tau =  np.zeros(N)
save_tau_err =  np.zeros(N) 

start_time = datetime.now()

for irun in np.arange(N):
    plt.close('all')
    expt_cfg={"start": 0, "step": 0.2,
              "phase_step": soccfg.deg2reg(10*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
             "expts":T2_nsample,
              "reps": 1, 
              "rounds":200
           }
    
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
    config['f_ge'] = 4775.942
    qubit_cfg['f_ge'] = config['f_ge']
    detun = 10/expt_cfg['step']/expt_cfg['expts'] * 1e3 #in kHz
    
    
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
    save_freq1[irun] = result.params['freq'].value*1e3
    save_freq1_err[irun] = result.params['freq'].stderr*1e3
    save_freq2[irun] = result.params['freq2'].value*1e3
    save_freq2_err[irun] = result.params['freq2'].stderr*1e3
    # qubit_cfg['f_ge'] = config['f_ge'] - (fit_avg_f - detun)
    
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
    
    
    if delta_f > 80 and delta_f < 170:
        expt_cfg={
                "start":0, "step":0, "expts":1, "reps": 100000,'parity_delay': soccfg.us2cycles(parity_delay),
                'active_reset': True,'readouts_per_experiment':2
               }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        if config['active_reset']:
            config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
            config['ar_delay'] = 1  # us
        # config["threshold"] = 1
        print(config)        
        areset=ParityMonitorProgram(soccfg, config)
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
        
        
        
        plot_average = 7
        plot_point = 1000
        pulse_time = ((config['sigma']*4*3 + 200 + config['ro_length'] )*2.3 *1e-3 + parity_delay+ config['ar_delay']) *2e-3
        pulse_time = (parity_run_time + parity_delay*2)*1e-3
        xs = np.arange(len(proj)) * pulse_time
        ys = proj
        plt.figure(figsize = (13,7))
        plt.subplot(311,title="parity", xlabel="time (ms)", ylabel="")
        plt.plot(xs[:plot_point],ys[:plot_point],'o',markersize = 0.8)
        plt.plot(moving_average(xs[:plot_point],plot_average),moving_average(ys[:plot_point],plot_average))
        # plt.plot(xs,np.array(ys > np.abs(g_average - e_average)/2,dtype = int) *np.abs(g_average - e_average) ,'o-',markersize = 3)
        # plt.plot(range(expt_pts),avgi[0][1], 'o-', label="post-reset")
        plt.axhline(y=0,color = 'b', label ='g, odd')
        plt.axhline(y=np.abs(g_average - e_average),color = 'r',label = 'e, even')
        plt.legend()
        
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
        n_lags = 300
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
            result = lmfit.minimize(exp_decay, params, args=(x_lags[1:], ys[1:]))
    #        lmfit.report_fit(params)
    #        result2 = lmfit.minimize(exp_decay, result.params, args=(xs,ys))
            lmfit.report_fit(result.params)
            text = 'Fit, tau = %.03f ms +/- %.03f ms '%(result.params['tau'].value, result.params['tau'].stderr)
            if iraw ==2:
                text = 'Fit, tau = %.03f ms +/- %.03f ms\n parity lifetime = %.03f ms'%(result.params['tau'].value, result.params['tau'].stderr,2*result.params['tau'].value,)
                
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
    plt.ylabel('freq (kHz)')
    

    fn = os.path.join(r'C:\_Data', 'images/%s_T2_repeat_fit_freq.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)    
        
    

    pl.figure()
    pl.errorbar(runs, save_tau, yerr = save_tau_err,fmt = 'o', label = 'parity tau')

    pl.legend()
    pl.title('fit parity tau')
    plt.xlabel('time (h)')
    plt.ylabel('ms')
    

    fn = os.path.join(r'C:\_Data', 'images/%s_parity_tau.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)    


#%%Parity with active reset


class ParityMonitorProgram(qk.RAveragerProgram):        
    def initialize(self):
        cfg=self.cfg
        
        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_gain=self.sreg(cfg["qubit_ch"], "gain")   # get frequency register for qubit_ch  
        
        self.r_gain2=4
        self.regwi(self.q_rp, self.r_gain2, cfg["start"])        

        self.r_thresh = 6
        self.regwi(0,self.r_thresh,cfg["reset_threshold"])     
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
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
                                     phase=self.deg2reg(-90, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi2_gain"], 
                                     waveform="gauss4w")
        self.set_pulse_registers(**self.Ypi2Pulse_kw)        
        
        # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
        #                          waveform="qubit")
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])        
        
        self.sync_all(self.us2cycles(500))
    
    def body(self):
        # self.mathi(self.q_rp,self.r_gain,self.r_gain2,"+",0)
        
        # self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
        # self.sync_all(self.us2cycles(0.05))
        

        
        # self.measure(pulse_ch=self.cfg["ro_ch"], 
        #      adcs=[0],
        #      adc_trig_offset=self.cfg["adc_trig_offset"])
        
        # self.wait_all(200) # pause until 200 clocks past the end of the readout window
        # self.read(0,0,"lower",2) ###???
        # self.read(0,0,"upper",3)
        # self.condj(0,2,'<',self.r_thresh,'after_reset')  # when the conditional statement is False, play the pulse below, otherwise skip it
        # self.sync_all(self.us2cycles(2)) # align channels and wait 2us

        # self.regwi(self.q_rp, self.r_gain, self.cfg["pi_gain"])  #pi pulse qubit
        # self.pulse(ch=self.cfg["qubit_ch"], t=0)
        # self.setup_and_pulse(**self.piPulse_kw)
        # self.label('after_reset')
        # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns

        #trigger measurement, play parity measurement pulse, 
        
        self.setup_and_pulse(**self.Xpi2Pulse_kw)
        self.sync_all(self.cfg['parity_delay'])
        self.setup_and_pulse(**self.Ypi2Pulse_kw)
        
        
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[0],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(3)
              )
        
        # self.sync_all(self.us2cycles(3)) # align channels and wait 50ns
        self.wait_all(200) # pause until 200 clocks past the end of the readout window
        self.sync_all(self.us2cycles(4))
        # self.wait_all(200)
        self.read(0,0,"lower",2)
        self.read(0,0,"upper",3)

        
        self.condj(0,2,'<',self.r_thresh,'after_reset')  # when the conditional statement is False, play the pulse below, otherwise skip it
        # self.sync_all(2000)

        # self.regwi(self.q_rp, self.r_gain, self.cfg["pi_gain"])  #pi pulse qubit
        # self.mathi(0,self.n_reset, self.n_reset, "+", 1)
        # self.pulse(ch=self.cfg["qubit_ch"])
        self.setup_and_pulse(**self.piPulse_kw)
        # self.sync_all(self.us2cycles(0.05))
        # self.pulse(ch=self.cfg["qubit_ch"])
        self.label('after_reset')        
    def update(self):
        self.mathi(self.q_rp, self.r_gain2, self.r_gain2, '+', self.cfg["step"]) # update frequency list index
            
    def acquire(self,soc, load_pulses=True, progress=False, debug=False):
        super().acquire(soc, load_pulses=load_pulses, progress=progress, debug=debug)
        return self.collect_shots()
        
    def collect_shots(self):
        shots_i0=self.di_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        shots_q0=self.dq_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_i1=self.di_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q1=self.dq_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_i0=self.di_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q0=self.dq_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        print(np.shape(self.di_buf))
        # print(self.di_buf)
        # shots_i1=[0]
        # shots_q1=[0]
        return shots_i0,shots_q0

expt_cfg={
        "start":0, "step":0, "expts":1, "reps": 1000,'parity_delay': soccfg.us2cycles(3.2414290214012684)
       }
config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
# config["threshold"] = 1
print(config)        
areset=ParityMonitorProgram(soccfg, config)
avgi,avgq = areset.acquire(soc, load_pulses=True, progress=True)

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

xs = np.arange(len(proj)) * 14e-3
ys = proj
plt.figure(figsize=(13,7))
plt.subplot(111,title="parity", xlabel="time (ms)", ylabel="")
plt.plot(xs,ys,'o',markersize = 0.8)
plt.plot(xs,np.array(ys > np.abs(g_average - e_average)/2,dtype = int) *np.abs(g_average - e_average) ,'o-',markersize = 3)
# plt.plot(range(expt_pts),avgi[0][1], 'o-', label="post-reset")
plt.axhline(y=0,color = 'b', label ='g')
plt.axhline(y=np.abs(g_average - e_average),color = 'r',label = 'e')
plt.legend()



date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_parity.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)

QA = np.concatenate([xs,amp, phase,proj])
fn1 = os.path.join(r'C:\_Data', 'datas/%s_parity.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn1, QA)



#%% storage
class PulseProbeSpectroscopyProgram(qk.RAveragerProgram):
    def initialize(self):
        cfg=self.cfg
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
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
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        self.declare_gen(ch=cfg["storage_ch"], nqz=cfg['storage_ch_nqz']) # storage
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
        "start":12535, "step":0, "expts":3000, "reps": 1, 'n_reset' : 0, 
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
    config['ar_delay'] =2
    config['readouts_per_experiment'] = 3
    # config["ro_phase"]=soccfg.deg2reg(ro_phase*180/np.pi, gen_ch=0)
    # config['pi_gain'] = 3000
    print(config)
    areset=ActiveResetProgram(soccfg, config)
    
    expt_pts,avgi,avgq = areset.acquire(soc, readouts_per_experiment=config['readouts_per_experiment'], 
                                        save_experiments=None, load_pulses=True, progress=True,debug=False)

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
plt.subplot(211,title="Active Reset", xlabel="Pulse Amplitude", ylabel="Qubit Population")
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
    
    plt.subplot(111,title="Active Reset", xlabel="Pulse Amplitude", ylabel="Qubit Population")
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
    
    
            self.sync_all(self.us2cycles(500))
    
        
        def body(self):
            self.pulse(ch=self.cfg["DC_ch"])  #play probe pulse
            self.sync_all(10)
            # self.sync(self.q_rp,self.r_wait)
    

    
    
    
    expt_cfg={"expts":1, "start":0, "step":0, "reps": 200000,"rounds": 1
        }
    config={**hw_cfg,**readout_cfg,**qubit_cfg,**DC_cfg,**expt_cfg} #combine configs
    config['DC_gain'] = -31000
    config['DC_length'] = 100
    # config['sigma'] = soccfg.us2cycles(0.2, gen_ch=1)
    print(config)
    pulse=PulseProgram(soccfg, config)
    
    pulse.acquire(soc, load_pulses=True, progress=True, debug=False)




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



# %% sweep flux for cavity
if 1:  # c
    class SingleToneSpectroscopyProgram(qk.AveragerProgram):
        def __init__(self, soccfg, cfg, prePulse_ge=False):

            self.cfg = cfg

            self.prePulse_ge = prePulse_ge
            super().__init__(soccfg, self.cfg)

        def initialize(self):
            cfg = self.cfg
            self.declare_gen(ch=cfg["ro_ch"], nqz=1)  # Readout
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

    expt_cfg = {"reps": 4000,
                "rounds": 1,
                # "center":7185, # Mhz
                "center": 50.000,  # Mhz

                "span": 0  # Mhz
                #   "center":5000, "span":10000
                , "expts": 1,
                }
    config = {**hw_cfg, **readout_cfg, **
              qubit_cfg, **expt_cfg}  # combine configs

    config['relax_delay'] = 60
    # config['ro_length'] = 3000

    fig, axes = plt.subplots(2, 1)
    # for ro_gain in np.linspace(3000,8000,1):
    # for ro_gain in [3000]:
    # voltage_list = np.linspace(-1,2.2, 41)
    current_list = np.linspace(-3,3, 201)

    # current_list = expt_cfg["center_flux"] + expt_cfg["span_flux"] * \
    #     np.linspace(-2, 2, expt_cfg["expts_flux"])

    QD = np.zeros(config['expts'])
    N_VEC = np.arange(len(current_list))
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

    yoko.do_ramp_current(0)
    plt.figure(figsize=(13, 10))
    plt.subplot(211)
    plt.plot(current_list, PHX, '-o')
    # plt.xlabel('time (hour)')
    plt.xlabel('current')
    plt.ylabel("phase")
    plt.subplot(212)
    plt.plot(current_list, PHX_amp, '-o')
    # plt.xlabel('time (hour)')
    plt.xlabel('current')
    plt.ylabel("amp")
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_cavity_ssb.png' %
                      (time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)