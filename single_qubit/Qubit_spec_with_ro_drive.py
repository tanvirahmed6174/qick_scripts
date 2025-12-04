# -*- coding: utf-8 -*-
"""
Created on Mon Jan 29 14:24:45 2024

@author: wanglab2
"""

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

class ROphoton(qk.RAveragerProgram):
    def __init__(self, soccfg, cfg, prePulse_ge=False):
    
        self.cfg = cfg
        self.prePulse_ge = prePulse_ge
        super().__init__(soccfg, self.cfg)
        
    def initialize(self):
        cfg=self.cfg
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz']) #Qubit
        if cfg['cancel_ro_photon']:
            self.declare_gen(ch=cfg["ro_cancel_ch"], nqz=cfg['ro_cancel_ch_nqz']) #Qubit
            
        self.r_wait = 0
    
        for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])

        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        # self.c_rp=self.ch_page(self.cfg["ro_ch"])        # get register page for ro_ch
        self.r_freq=self.sreg(cfg["qubit_ch"], "freq")   # get frequency register for qubit_ch    
        self.r_freq2 = 4 # Register holding the swept frequency
        self.regwi(self.q_rp, self.r_wait, self.us2cycles(0.2)) # before
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        self.f_start =self.freq2reg(cfg["start"], gen_ch=cfg["qubit_ch"])  # get start/step frequencies
        self.f_step =self.freq2reg(cfg["step"], gen_ch=cfg["qubit_ch"])
        self.safe_regwi(self.q_rp, self.r_freq2, self.f_start) # send start frequency to r_freq2


        # add qubit and readout pulses to respective channels
        # if False: #square pulse
        #     self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=self.f_start, phase=0, gain=cfg["qubit_gain"], 
        #                              length=cfg["probe_length"])
        # else: # gaussian pulse
        # self.cons_cav = dict(ch=cfg["ro_ch"], style="const", freq=self.f_res, phase=cfg["ro_phase"], gain=cfg["sweep_ro"], 
        #                           length=cfg["cav_length"])
        #                          # length=self.r_wait2) #???
        # self.set_pulse_registers(**self.cons_cav)
        
        self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma_selective"], length=(cfg["sigma_selective"]*4))
        self.probe_pulse = dict(ch=cfg["qubit_ch"], style="arb", freq=self.f_start, 
                                 phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                 gain=cfg["qubit_gain"], 
                                 waveform="qubit")
        self.set_pulse_registers(**self.probe_pulse)
        
        if self.prePulse_ge:
            if cfg['pulse_type'] == 'gaussian':
                self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi", sigma=cfg["sigma"], length=cfg["sigma"]*4)
                self.pi_pulse = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
                                         waveform="qubit_pi")
                self.set_pulse_registers(**self.pi_pulse)
            elif cfg['pulse_type'] == 'square':
               self.pi_pulse = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
                                        length=cfg["sigma"]*4)
               self.set_pulse_registers(**self.pi_pulse)
            elif cfg['pulse_type'] == 'drag':
                self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_pi", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                              delta=cfg["delta"], alpha=cfg["alpha"])
                self.pi_pulse = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
                                         waveform="qubit_pi")
                self.set_pulse_registers(**self.pi_pulse)

            
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
            #                          waveform="qubit")
        self.cons_cav = dict(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["sweep_ro"], 
                                 length=cfg["cavity_length"])
        self.set_pulse_registers(**self.cons_cav)
        
        self.ro_pulse = dict(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        self.set_pulse_registers(**self.ro_pulse)
        
        if cfg['cancel_ro_photon']:
            self.ro_cancel_pulse = dict(ch=cfg["ro_cancel_ch"], style="const", freq=f_res, phase=cfg["ro_cancel_phase"], gain=cfg["ro_cancel_gain"], 
                                     length=cfg["cavity_length"])
            self.set_pulse_registers(**self.ro_cancel_pulse)
        
        
        self.sync_all(self.us2cycles(1))
        
        
               

 
    
    def body(self):
        self.set_pulse_registers(**self.cons_cav)
        if self.prePulse_ge:
            self.setup_and_pulse(**self.pi_pulse)
        self.sync_all(self.us2cycles(0.05))
        # if self.cfg['cancel_ro_photon']:
        #     self.pulse(ch=self.cfg["ro_cancel_ch"])
        if self.cfg['cancel_ro_photon']:
            self.pulse(ch=self.cfg["ro_cancel_ch"])
        self.pulse(ch=self.cfg["ro_ch"])
        # if self.cfg['cancel_ro_photon']:
        #     self.pulse(ch=self.cfg["ro_cancel_ch"])
        # self.sync(self.q_rp,self.us2cycles(1.2))
        # self.sync(self.q_rp,self.r_wait)
        self.set_pulse_registers(**self.probe_pulse)
        self.mathi(self.q_rp, self.r_freq, self.r_freq2, "+", 0)
        self.pulse(ch=self.cfg["qubit_ch"],t=self.r_wait)  #play probe pulse 
        self.sync_all(self.us2cycles(10/self.cfg['kappa']/(2*np.pi))) # align channels and wait 500ns

        #trigger measurement, play measurement pulse, wait for qubit to relax
        
        self.set_pulse_registers(**self.ro_pulse)
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=self.cfg['output_ch'],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))

    def update(self):
        # self.mathi(self.q_rp, self.r_freq, self.r_freq, '+', self.f_step) # update frequency list index
        self.mathi(self.q_rp, self.r_freq2, self.r_freq2, '+', self.f_step) # update frequency list index
