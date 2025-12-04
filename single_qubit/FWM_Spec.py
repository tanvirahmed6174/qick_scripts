# -*- coding: utf-8 -*-
"""
Created on Fri Sep 20 16:14:11 2024

@author: wanglab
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

class PulseProbeSpectroscopyProgram(qk.RAveragerProgram):
    def initialize(self):
        cfg=self.cfg
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        self.declare_gen(ch=cfg["FWM_ch"], nqz=cfg['FWM_nqz'])
        
        self.r_freq2 = 4

    
        for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])

        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_freq=self.sreg(cfg["qubit_ch"], "freq")   # get frequency register for qubit_ch    
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        self.f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"]) # conver f_ge to dac register value
        self.f_ef = self.freq2reg(cfg["f_ef"], gen_ch=cfg["qubit_ch"])

        self.f_start =self.freq2reg(cfg["start"], gen_ch=cfg["FWM_ch"])  # get start/step frequencies
        self.f_step =self.freq2reg(cfg["step"], gen_ch=cfg["FWM_ch"])
        self.safe_regwi(self.q_rp, self.r_freq2, self.f_start) 
        
        # self.r_thresh = 6

        # add qubit and readout pulses to respective channels
        # if True: #square pulse
        
        if cfg['pulse_type'] == 'square':
            # print('square pulse')
            # print(cfg["probe_length"])
            
            self.piPulse_kw = dict(ch=cfg["qubit_ch"], style="const", freq=self.f_ge, phase=0, gain=cfg["pi_gain"], 
                                     # length=cfg["probe_length"])
                                     length=cfg["sigma"]*4)
            self.set_pulse_registers(**self.piPulse_kw) 
            
            self.pi_ef_Pulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ef, style="const", 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi_ef"], length=cfg["sigma_ef"]*4)
                                        
            self.set_pulse_registers(**self.pi_ef_Pulse_kw) 


        # else: # gaussian pulse
        elif cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi", sigma=cfg["sigma"], length=(cfg["sigma"]*4))
            
            self.piPulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi_gain"], 
                                         waveform="qubit_pi")
            self.set_pulse_registers(**self.piPulse_kw) 
            
            
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi_ef", sigma=cfg["sigma_ef"], length=(cfg["sigma_ef"]*4))
            
            self.pi_ef_Pulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ef, style='arb', 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi_ef"], 
                                         waveform="qubit_pi_ef")
            self.set_pulse_registers(**self.pi_ef_Pulse_kw) 
            
            
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
            #                          waveform="qubit")
         
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        
        self.FWM_pulse = dict(ch=cfg["FWM_ch"], style="const", freq=self.f_start, 
                                     phase=self.deg2reg(0, gen_ch=cfg["FWM_ch"]),
                                     gain=cfg["FWM_gain"],
                                     length=cfg["FWM_sigma"]*4)
        self.set_pulse_registers(**self.FWM_pulse)
        
        self.sync_all(self.us2cycles(100))
    
    def body(self):
        self.setup_and_pulse(**self.pi_ef_Pulse_kw)
        # self.pulse(ch=self.cfg["cavity_ch"])
        self.sync_all()
        self.set_pulse_registers(**self.FWM_pulse)  
        self.mathi(self.q_rp, self.r_freq, self.r_freq2, "+", 0)
        self.pulse(ch=self.cfg["FWM_ch"])  
        
        
        self.sync_all(self.us2cycles(1)) # align channels and wait 1us
        
        # self.set_pulse_registers(**self.piPulse_kw)
        # self.mathi(self.q_rp, self.r_freq, self.r_freq, "+", self.chi)
        # self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse

        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=self.cfg['output_ch'],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))

        

    def update(self):
        self.mathi(self.q_rp, self.r_freq2, self.r_freq2, '+', self.f_step) # update frequency list index
