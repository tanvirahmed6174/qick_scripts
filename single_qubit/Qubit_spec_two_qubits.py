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

class PulseProbeSpectroscopyProgram(qk.RAveragerProgram):
    def initialize(self):
        cfg=self.cfg
        

        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"][cfg['readout_qubit']], nqz=cfg['qubit_ch_nqz'][cfg['readout_qubit']])
        
    
        self.declare_readout(ch=cfg["readout_qubit"], length=cfg["ro_length"],
                             freq=cfg["f_res"][cfg["readout_qubit"]], gen_ch=cfg["ro_ch"])

        self.q_rp=self.ch_page(self.cfg["qubit_ch"][cfg['readout_qubit']])     # get register page for qubit_ch
        self.r_freq=self.sreg(cfg["qubit_ch"][cfg['readout_qubit']], "freq")   # get frequency register for qubit_ch    
        
        f_res=self.freq2reg(cfg["f_res"][cfg["readout_qubit"]], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value

        self.f_start =self.freq2reg(cfg["start"], gen_ch=cfg["qubit_ch"][cfg['readout_qubit']])  # get start/step frequencies
        self.f_step =self.freq2reg(cfg["step"], gen_ch=cfg["qubit_ch"][cfg['readout_qubit']])

        # add qubit and readout pulses to respective channels
        # if True: #square pulse
        if cfg['pulse_type'] == 'square':
            # print('square pulse')
            # print(cfg["probe_length"])
            self.set_pulse_registers(ch=cfg["qubit_ch"][cfg['readout_qubit']], style="const", freq=self.f_start, phase=0, gain=cfg["qubit_gain"], 
                                     # length=cfg["probe_length"])
                                     length=cfg["sigma_selective"]*4)

        # else: # gaussian pulse
        elif cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma_selective"], length=(cfg["sigma_selective"]*4))
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=self.f_start, 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["qubit_gain"], 
                                     waveform="qubit")
        
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"][cfg['readout_qubit']], name="qubit", sigma=cfg["sigma_selective"], length=(cfg["sigma_selective"]*4),
                           alpha = cfg['alpha'][cfg['readout_qubit']], delta=cfg['delta'][cfg['readout_qubit']])
            self.set_pulse_registers(ch=cfg["qubit_ch"][cfg['readout_qubit']], style="arb", freq=self.f_start, 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][cfg['readout_qubit']]),
                                     gain=cfg["qubit_gain"], 
                                     waveform="qubit")
            
            
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
            #                          waveform="qubit")
            
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"][cfg["readout_qubit"]], 
                                 length=cfg["ro_length"])
        
        self.sync_all(self.us2cycles(1))
    
    def body(self):
        self.pulse(ch=self.cfg["qubit_ch"][self.cfg['readout_qubit']])  #play probe pulse
        
        self.sync_all(self.us2cycles(0.5)) # align channels and wait 50ns

        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[self.cfg['output_ch'][self.cfg['readout_qubit']]],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))

    def update(self):
        self.mathi(self.q_rp, self.r_freq, self.r_freq, '+', self.f_step) # update frequency list index
