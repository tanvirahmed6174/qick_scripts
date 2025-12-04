# -*- coding: utf-8 -*-
"""
Created on Fri Jan 26 15:10:21 2024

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

class RamseyProgram(qk.RAveragerProgram):
    def initialize(self):
        cfg=self.cfg
        
        self.cav_rp=self.ch_page(cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_wait = 3
        self.regwi(self.cav_rp, self.r_wait, self.us2cycles(cfg["start"]))

        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        self.declare_gen(ch=cfg["cavity_ch"], nqz=cfg['cavity_ch_nqz'])
        
        for ch in [0]: #configure the readout lengths and down conversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
        f_01=self.freq2reg(cfg["f_01"], gen_ch=cfg["cavity_ch"])


        # add qubit and readout pulses to respective channels
        if cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
                                     waveform="qubit")
            self.add_gauss(ch=cfg["cavity_ch"], name="cavity", sigma=cfg["sigma_cav"], length=cfg["sigma_cav"]*4)
            self.set_pulse_registers(ch=cfg["cavity_ch"], style="arb", freq=f_01, phase=0, gain=cfg["pi_gain_cav"], 
                                     waveform="cavity")
            
        elif cfg['pulse_type'] == 'square':
           self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
                                    length=cfg["sigma"]*4)
           self.set_pulse_registers(ch=cfg["cavity_ch"], style="const", freq=f_01, phase=0, gain=cfg["pi_gain_cav"], 
                                    length=cfg["sigma_cav"]*4)

        # self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
                                #  length=4*cfg["sigma"])
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        
        #Give t Proctime to generate pulses (500 ticks)
        self.sync_all(t=500)
    
    def body(self):
        #Fire storage displacement pulse
        self.pulse(ch=self.cfg["cavity_ch"])
        
        #Relaxation time
        self.sync_all()
        self.sync(self.cav_rp,self.r_wait)
        
        #qubitge pipulse
        self.pulse(ch=self.cfg["qubit_ch"])
        #Alignallthechannelsandwait50ns
        self.sync_all(t=0.05)
    
    #Trigger measurement, play measurement pulse, and wait enough time for qubit to relax
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[0],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))
    
    def update(self):
        self.mathi(self.cav_rp, self.r_wait, self.r_wait, '+', self.us2cycles(self.cfg["step"])) # update frequency list index

