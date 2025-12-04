# -*- coding: utf-8 -*-
"""
Created on Wed Jul 30 18:37:05 2025

@author: Tanvir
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

class SingleShotProgram(qk.AveragerProgram):
    def __init__(self, soccfg, cfg, prePulse_ge=False):
    
        self.cfg = cfg
        self.prePulse_ge = prePulse_ge
        # self.stark_shift = stark_shift
        super().__init__(soccfg, self.cfg)
    def initialize(self):
        cfg=self.cfg
        self.r_thresh = 6
        # self.regwi(0,self.r_thresh,cfg["reset_threshold"])            
   
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        self.declare_readout(ch=0, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])

        
        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
        f_ef = self.freq2reg(cfg["f_ef"], gen_ch=cfg["qubit_ch"])
        
        
        
        
        # add qubit and readout pulses to respective channels
        if  cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="eg_gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.piPulse_eg = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi_gain"], 
                                         waveform="eg_gauss4w")
            self.set_pulse_registers(**self.piPulse_eg)
            
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_drag4w", sigma=cfg["sigma"], 
                   length=(cfg["sigma"] * 4), delta=cfg["delta"], alpha=cfg["alpha"])
            self.piPulse_eg = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
                                          phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                          gain=cfg["pi_gain"], 
                                          waveform="qubit_drag4w")
            
        elif cfg['pulse_type'] == 'square':
            self.piPulse_eg = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi_gain"])
            self.piPulse_eg.update(dict(style="const", length=cfg["sigma"]*4))
            self.set_pulse_registers(**self.piPulse_eg)
            
            
            
            
        
        #ef pulse details

        self.probePulse = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ef, 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi_ef"])
        if cfg['pulse_type'] in ['gaussian', 'drag']:

    
            self.add_gauss(ch=cfg["qubit_ch"], name="probe_gauss4w", 
                           sigma=cfg["sigma_ef"], 
                           length=cfg["sigma_ef"]*4)
            self.probePulse.update(dict(waveform="probe_gauss4w", style="arb"))
            self.set_pulse_registers(**self.probePulse)
            
        elif cfg['pulse_type'] == 'square':
            self.probePulse.update(dict(style="const", length=cfg["sigma_ef"]*4))
            self.set_pulse_registers(**self.probePulse)
            
            
            
            
            
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])

        self.sync_all(self.us2cycles(500))
    
    def body(self):
        
        if self.cfg['g_iq']:
            #trigger measurement, play measurement pulse, wait for qubit to relax
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))
            
        elif self.cfg['e_iq']:
            self.setup_and_pulse(**self.piPulse_eg) # ef pi pulse
            
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))
            
        elif self.cfg['f_iq']:
            self.setup_and_pulse(**self.piPulse_eg) # ef pi pulse
            
            self.set_pulse_registers(**self.probePulse)
            self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))
            
            
        
    
    # def update(self):
    #     self.mathi(self.q_rp, self.r_gain2, self.r_gain2, '+', self.cfg["step"]) # update frequency list index
        
    def acquire(self,soc, load_pulses=True, progress=False, debug=False):
        # super().acquire(soc, load_pulses=load_pulses, progress=progress, debug=debug)
        super().acquire(soc, load_pulses=load_pulses, progress=progress)

        return self.collect_shots()
        
    def collect_shots(self):
        # print(self.di_buf)
        # print(self.dq_buf)
        # shots_i0=self.di_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q0=self.dq_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        shots_i0=self.di_buf[0]/self.cfg['ro_length']
        shots_q0=self.dq_buf[0]/self.cfg['ro_length']
        # shots_i1=self.di_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q1=self.dq_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_i0=self.di_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q0=self.dq_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # print(np.shape(self.di_buf))
        # print(self.di_buf)
        # shots_i1=[0]
        # shots_q1=[0]
        return shots_i0,shots_q0#,shots_i1,shots_q1
        
    # def analyze(self, shots_i, shots_q):
    #     plt.subplot(111, xlabel='I', ylabel='Q', title='Single Shot Histogram')
    #     plt.plot(shots_i[0],shots_q[0],'.',label='g')
    #     plt.plot(shots_i[1],shots_q[1],'.',label='e')
    #     plt.legend()
    #     plt.gca().set_aspect('equal', 'datalim')
            
