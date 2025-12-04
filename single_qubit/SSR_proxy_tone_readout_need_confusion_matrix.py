# -*- coding: utf-8 -*-
"""
Created on Fri Jan 26 14:46:57 2024

@author: wanglab2
"""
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

class SingleShotProgram(qk.RAveragerProgram):
    def __init__(self, soccfg, cfg, prePulse_ge=False, gaussian_ramp_ro=False, gaussian_ramp_proxy=False):
    
        self.cfg = cfg
        self.prePulse_ge = prePulse_ge
        self.gaussian_ramp_ro = gaussian_ramp_ro
        self.gaussian_ramp_proxy = gaussian_ramp_proxy

        # self.stark_shift = stark_shift
        super().__init__(soccfg, self.cfg)
    def initialize(self):
        cfg=self.cfg
        self.r_thresh = 6
        # self.regwi(0,self.r_thresh,cfg["reset_threshold"])            

        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        for ch in [0]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        # print(self.prePulse_ge)
        
        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_gain=self.sreg(cfg["qubit_ch"], "gain")   # get gain register for qubit_ch    
        self.r_gain2 = 4   
        self.safe_regwi(self.q_rp, self.r_gain2, cfg['start']) 
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
        
        if cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.ge_sweep = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
                                     waveform="qubit")
            self.set_pulse_registers(**self.ge_sweep)
        elif cfg['pulse_type'] == 'square':
            self.ge_sweep = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=0, gain=cfg["start"], 
                                     length=cfg["sigma"]*4)
            self.set_pulse_registers(**self.ge_sweep)
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                          alpha=cfg['alpha'],delta=cfg['delta'])
            self.ge_sweep = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
                                     waveform="qubit")
            self.set_pulse_registers(**self.ge_sweep)
        # self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
        #                          length=cfg["ro_length"])
        
        # self.ro_pulse = dict(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
        #                          length=cfg["ro_length"])
        # self.set_pulse_registers(**self.ro_pulse)
        
        # if cfg['proxy_readout']:
        #     self.proxy_pulse = dict(ch=cfg["ro_ch"], style="const", freq=f_res, phase=0, gain=cfg["proxy_power"], 
        #                              length=cfg["ro_length"]//4)
        #     self.set_pulse_registers(**self.proxy_pulse)
        
        # if cfg['cancel_ro_photon']: #Zetong added ro_phase here 07/30/2025
        #     self.ro_cancel_pulse = dict(ch=cfg["ro_cancel_ch"], style="const", freq=f_res, phase=cfg["ro_phase"] + cfg["ro_cancel_phase"], gain=cfg["ro_cancel_gain"], 
        #                              length=cfg["ro_length"])
        #     self.set_pulse_registers(**self.ro_cancel_pulse)
            
        if not self.gaussian_ramp_ro:
            self.ro_pulse = dict(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                     length=cfg["ro_length"])
            self.set_pulse_registers(**self.ro_pulse)
        else:
            self.add_gauss(ch=cfg["ro_ch"], name="ro", sigma=4, length=4*4, even_length=True)
            self.ro_pulse = dict(ch=cfg["ro_ch"], style="flat_top", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                    length=cfg['ro_length'],
                                    waveform="ro")
            self.set_pulse_registers(**self.ro_pulse)
        
        if cfg['cancel_ro_photon']:
            if not self.gaussian_ramp_ro:
                self.ro_cancel_pulse = dict(ch=cfg["ro_cancel_ch"], style="const", freq=f_res, phase=cfg["ro_phase"] + cfg["ro_cancel_phase"], gain=cfg["ro_cancel_gain"], 
                                         length=cfg["ro_length"])
                self.set_pulse_registers(**self.ro_cancel_pulse)
            else:
                self.add_gauss(ch=cfg["ro_cancel_ch"], name="ro_cancel", sigma=4, length=4*4, even_length=True)
                self.ro_cancel_pulse = dict(ch=cfg["ro_cancel_ch"], style="flat_top", freq=f_res, phase=cfg["ro_phase"] + cfg["ro_cancel_phase"], gain=cfg["ro_cancel_gain"], 
                                        length=cfg['ro_length'],
                                        waveform="ro_cancel")
                self.set_pulse_registers(**self.ro_cancel_pulse)
                
        if cfg['proxy_readout']:
            if not self.gaussian_ramp_proxy:
                self.proxy_pulse = dict(ch=cfg["ro_ch"], style="const", freq=f_res, phase=0, gain=cfg["proxy_power"], 
                                         length=cfg["ro_length"])
                self.set_pulse_registers(**self.proxy_pulse)
            else:
                self.add_gauss(ch=cfg["ro_ch"], name="proxy", sigma=4, length=4*4, even_length=True)
                self.proxy_pulse = dict(ch=cfg["ro_ch"], style="flat_top", freq=f_res, phase=0, gain=cfg["proxy_power"], 
                                        length=cfg['ro_length'],
                                        waveform="proxy")
                self.set_pulse_registers(**self.proxy_pulse)
        
        if cfg['proxy_cancelation']:
            if not self.gaussian_ramp_proxy:
                self.proxy_cancel_pulse = dict(ch=cfg["ro_cancel_ch"], style="const", freq=f_res, phase=cfg["proxy_cancel_phase"], gain=cfg["proxy_cancel_gain"], 
                                         length=cfg["ro_length"])
                self.set_pulse_registers(**self.proxy_cancel_pulse)
            else:
                self.add_gauss(ch=cfg["ro_cancel_ch"], name="proxy_cancel", sigma=4, length=4*4, even_length=True)
                self.proxy_cancel_pulse = dict(ch=cfg["ro_cancel_ch"], style="flat_top", freq=f_res, phase=cfg["proxy_cancel_phase"], gain=cfg["proxy_cancel_gain"], 
                                         length=cfg["ro_length"],
                                         waveform='proxy_cancel')
                self.set_pulse_registers(**self.proxy_cancel_pulse)
            
            
        # if cfg['proxy_cancelation']:
        #     self.proxy_cancel_pulse = dict(ch=cfg["ro_cancel_ch"], style="const", freq=f_res, phase=cfg["proxy_cancel_phase"], gain=cfg["proxy_cancel_gain"], 
        #                              length=cfg["ro_length"]//4)
        #     self.set_pulse_registers(**self.proxy_cancel_pulse)
        
        
            
        if cfg['contrast_readout']:
            if  cfg['pulse_type'] == 'gaussian':
                self.add_gauss(ch=cfg["qubit_ch"], name="eg_gauss", sigma=cfg["sigma"], length=cfg["sigma"]*4)
                self.piPulse_eg = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
                                             phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                             gain=cfg["pi_gain"], 
                                             waveform="eg_gauss")
                self.set_pulse_registers(**self.piPulse_eg)
                
            elif cfg['pulse_type'] == 'drag':
                self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_drag", sigma=cfg["sigma"], 
                       length=(cfg["sigma"] * 4), delta=cfg["delta"], alpha=cfg["alpha"])
                self.piPulse_eg = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
                                              phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                              gain=cfg["pi_gain"], 
                                              waveform="qubit_drag")
                
            elif cfg['pulse_type'] == 'square':
                self.piPulse_eg = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                             phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                             gain=cfg["pi_gain"])
                self.piPulse_eg.update(dict(style="const", length=cfg["sigma"]*4))
                self.set_pulse_registers(**self.piPulse_eg)
            

        self.sync_all(self.us2cycles(500))
    
    def body(self):
        self.sync_all()
        if self.cfg['state_preparation_readout']:
            self.set_pulse_registers(**self.ro_pulse)
            if self.cfg['cancel_ro_photon']:
                self.setup_and_pulse(**self.ro_cancel_pulse)
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True)
            
            self.sync_all(self.us2cycles(10/self.cfg['kappa']/(2*np.pi)))
        
        self.set_pulse_registers(**self.ge_sweep)  #play probe pulse
        self.mathi(self.q_rp, self.r_gain, self.r_gain2, '+', 0)
        self.pulse(self.cfg['qubit_ch'])
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
        if self.cfg['proxy_readout']:
            self.setup_and_pulse(**self.proxy_pulse,t=self.cfg['proxy_time'])
            if self.cfg['proxy_cancelation']:
                self.setup_and_pulse(**self.proxy_cancel_pulse,t=self.cfg['proxy_cancel_time'])
            
        self.sync_all(self.us2cycles(10/self.cfg['kappa']/(2*np.pi)))
        
        self.set_pulse_registers(**self.ro_pulse)
        if self.cfg['cancel_ro_photon']:
            # self.setup_and_pulse(ch=self.cfg["ro_cancel_ch"])
            self.setup_and_pulse(**self.ro_cancel_pulse)
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[0],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay = self.us2cycles(self.cfg['relax_delay']))
        
        if self.cfg['contrast_readout']:
            if self.cfg['state_preparation_readout']:
                self.set_pulse_registers(**self.ro_pulse)
                if self.cfg['cancel_ro_photon']:
                    self.setup_and_pulse(**self.ro_cancel_pulse)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                     adcs=[0],
                     adc_trig_offset=self.cfg["adc_trig_offset"],
                     wait=True)
                
                self.sync_all(self.us2cycles(10/self.cfg['kappa']/(2*np.pi)))
            
            self.set_pulse_registers(**self.ge_sweep)  #play probe pulse
            self.mathi(self.q_rp, self.r_gain, self.r_gain2, '+', 0)
            self.pulse(self.cfg['qubit_ch'])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
                
            if self.cfg['proxy_readout']:
                self.setup_and_pulse(**self.proxy_pulse,t=self.cfg['proxy_time'])
                if self.cfg['proxy_cancelation']:
                    self.setup_and_pulse(**self.proxy_cancel_pulse,t=self.cfg['proxy_cancel_time'])
                
            self.sync_all(self.us2cycles(10/self.cfg['kappa']/(2*np.pi)))
            
            self.setup_and_pulse(**self.piPulse_eg)
            
            self.set_pulse_registers(**self.ro_pulse)
            if self.cfg['cancel_ro_photon']:
                # self.setup_and_pulse(ch=self.cfg["ro_cancel_ch"])
                self.setup_and_pulse(**self.ro_cancel_pulse)
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay = self.us2cycles(self.cfg['relax_delay']))
        

    
    def update(self):
        self.mathi(self.q_rp, self.r_gain2, self.r_gain2, '+', self.cfg["step"]) # update frequency list index
        
    def acquire(self,soc, load_pulses=True, progress=False, debug=False):
        # super().acquire(soc, load_pulses=load_pulses, progress=progress, debug=debug)
        super().acquire(soc, load_pulses=load_pulses, progress=progress)

        return self.collect_shots()
        
    def collect_shots(self):
        # print(self.di_buf)
        # print(self.dq_buf)
        if self.cfg['state_preparation_readout']:
            if not self.cfg['contrast_readout']:
                shots_i0=self.di_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]*2))/self.cfg['ro_length']
                shots_q0=self.dq_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]*2))/self.cfg['ro_length']
            else:
                shots_i0=self.di_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]*4))/self.cfg['ro_length']
                shots_q0=self.dq_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]*4))/self.cfg['ro_length']
                
        else:
            if not self.cfg['contrast_readout']:
                shots_i0=self.di_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
                shots_q0=self.dq_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
            else:
                shots_i0=self.di_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]*2))/self.cfg['ro_length']
                shots_q0=self.dq_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]*2))/self.cfg['ro_length']
        
        # shots_i1=self.di_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q1=self.dq_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_i0=self.di_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q0=self.dq_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # print(np.shape(self.di_buf))
        # print(self.di_buf)
        # shots_i1=[0]
        # shots_q1=[0]
        return shots_i0,shots_q0#,shots_i1,shots_q1
        
    def analyze(self, shots_i, shots_q):
        plt.subplot(111, xlabel='I', ylabel='Q', title='Single Shot Histogram')
        plt.plot(shots_i[0],shots_q[0],'.',label='g')
        plt.plot(shots_i[1],shots_q[1],'.',label='e')
        plt.legend()
        plt.gca().set_aspect('equal', 'datalim')
            
