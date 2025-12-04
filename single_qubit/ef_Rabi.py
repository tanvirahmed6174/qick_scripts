# -*- coding: utf-8 -*-
"""
Created on Mon Jan 29 11:34:43 2024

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
import os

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
            
            if  cfg['pulse_type'] == 'gaussian':
                self.add_gauss(ch=cfg["qubit_ch"], name="eg_gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
                self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                             phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                             gain=cfg["pi_gain"], 
                                             waveform="eg_gauss4w")
                self.set_pulse_registers(**self.piPulse_eg_kw)
                
            elif cfg['pulse_type'] == 'drag':
                self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_drag4w", sigma=cfg["sigma"], 
                       length=(cfg["sigma"] * 4), delta=cfg["delta"], alpha=cfg["alpha"])
                self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                              phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                              gain=cfg["pi_gain"], 
                                              waveform="qubit_drag4w")
                
            elif cfg['pulse_type'] == 'square':
                self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], style="arb", freq=self.f_ge, 
                                             phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                             gain=cfg["pi_gain"])
                self.piPulse_eg_kw.update(dict(style="const", length=cfg["sigma"]*4))
                self.set_pulse_registers(**self.piPulse_eg_kw)


              
        self.f_probe = self.f_ef if self.probe=='ef' else self.f_ge
        self.probePulse_kw = dict(ch=cfg["qubit_ch"], style="arb", freq=self.f_probe, 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["start"])
        if cfg['pulse_type'] in ['gaussian', 'drag']:
            # self.add_gauss(ch=cfg["qubit_ch"], name="probe_gauss4w", sigma=cfg["sigma_ef"], length=cfg["sigma_ef"]*4)
            # self.probePulse_kw = dict(ch=cfg["qubit_ch"], style="arb", freq=self.f_probe, 
            #                              phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
            #                              gain=cfg["start"],
            #                              waveform='probe_gauss4w')
    
            self.add_gauss(ch=cfg["qubit_ch"], name="probe_gauss4w", 
                           sigma=cfg["sigma_ef"], 
                           length=cfg["sigma_ef"]*4)
            self.probePulse_kw.update(dict(waveform="probe_gauss4w", style="arb"))
            self.set_pulse_registers(**self.probePulse_kw)
            
        elif cfg['pulse_type'] == 'square':
            self.probePulse_kw.update(dict(style="const", length=cfg["sigma_ef"]*4))
            self.set_pulse_registers(**self.probePulse_kw)


        

        # add qubit and readout pulses to respective channels
#         self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
#         self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
#                                  waveform="qubit")

#         self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
#                                  length=cfg['sigma'])
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])

\
        
        
        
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
