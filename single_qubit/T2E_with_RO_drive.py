# -*- coding: utf-8 -*-
"""
Created on Mon Jan 29 14:22:58 2024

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

class T2E_with_RO_drive(qk.RAveragerProgram):
    def initialize(self):
        cfg=self.cfg
        
        self.q_rp=self.ch_page(cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_wait = 3
        self.r_wait1 = 5
        self.r_phase2 = 4
        self.r_phase=self.sreg(cfg["qubit_ch"], "phase")
        # self.r_gain=self.sreg(cfg["qubit_ch"], "gain")
        # self.r_freq=self.sreg(cfg["qubit_ch"], "freq")
        # print('self.r_phase',self.r_phase)
        # print('self.r_gain',self.r_gain)
        # print('self.r_freq',self.r_freq)
        self.regwi(self.q_rp, self.r_wait, self.us2cycles(cfg["start"]))
        self.regwi(self.q_rp, self.r_phase2, 0)
        self.regwi(self.q_rp, self.r_wait1, self.us2cycles(1.2))
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        for ch in [0]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        self.f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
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

        
        self.ro_pulse = dict(ch=cfg["ro_ch"], style="const", freq=self.f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        self.set_pulse_registers(**self.ro_pulse)    
        self.cons_cav = dict(ch=cfg["ro_ch"], style="const", freq=self.f_res, phase=cfg["ro_phase"], gain=cfg["sweep_ro"], 
                                  length=cfg["cav_length"])
                                 # length=self.r_wait2) #???
        self.set_pulse_registers(**self.cons_cav)    
        
        self.sync_all(self.us2cycles(0.2))
    
    def body(self):
        self.regwi(self.q_rp, self.r_phase, 0)
        
        self.set_pulse_registers(**self.cons_cav)
        # self.set_pulse_registers(ch=self.cfg["ro_ch"], style="const", freq=self.f_res, phase=self.cfg["ro_phase"], gain=self.cfg["sweep_ro"], 
        #                           length=self.r_wait2)
        
        self.pulse(ch=self.cfg["ro_ch"])
        self.sync(self.q_rp,self.r_wait1)        
        
        self.setup_and_pulse(**self.pi_half_Pulse_eg_kw)
        # self.pulse(ch=self.cfg["qubit_ch"])
        self.sync(self.q_rp,self.r_wait)
        
        for i in range(self.cfg['N_echo'] - 1):
            self.setup_and_pulse(**self.piPulse_eg_kw)
            # self.pulse(ch=self.cfg["qubit_ch"])
            self.sync(self.q_rp,self.r_wait)
            self.sync(self.q_rp,self.r_wait)
        self.setup_and_pulse(**self.piPulse_eg_kw)
        # self.pulse(ch=self.cfg["qubit_ch"])
        self.sync(self.q_rp,self.r_wait)
        
        self.set_pulse_registers(**self.pi_half_Pulse_eg_kw)
        self.mathi(self.q_rp, self.r_phase, self.r_phase2,"+",0)
        # self.mathi(self.q_rp, self.r_phase, self.r_phase2,"+",0)
        # self.setup_and_pulse(**self.pi_half_Pulse_eg_kw)
        self.pulse(ch=self.cfg["qubit_ch"])
        # self.sync_all(self.us2cycles(0.05))
        self.sync_all(self.us2cycles(1))

        self.set_pulse_registers(**self.ro_pulse)
        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[0],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))
        
    def update(self):
        self.mathi(self.q_rp, self.r_wait, self.r_wait, '+', self.us2cycles(self.cfg["step"])) # update the time between two π/2 pulses
        self.mathi(self.q_rp, self.r_phase2, self.r_phase2, '+', self.cfg["phase_step"]) # advance the phase of the LO for the second π/2 pulse
        # self.mathi(self.q_rp, self.r_wait2, self.r_wait, '+', self.r_wait) # update the time between two π/2 pulses

            