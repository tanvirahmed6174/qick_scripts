# -*- coding: utf-8 -*-
"""
Created on Wed Aug 28 17:05:47 2024

@author: wanglab2
"""

# -*- coding: utf-8 -*-
"""
Created on Fri Jan 26 11:45:53 2024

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

class SingleToneSpectroscopyProgram(qk.AveragerProgram):
    def __init__(self, soccfg, cfg, prePulse_ge=False):
    
        self.cfg = cfg
    
        self.prePulse_ge = prePulse_ge
        super().__init__(soccfg, self.cfg)
    def initialize(self):
        cfg=self.cfg   
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        if self.prePulse_ge:
            self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        
        for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["frequency"], gen_ch=cfg["ro_ch"])
        self.declare_gen(ch=cfg["cavity_ch"], nqz=cfg['cavity_ch_nqz'])

        freq=self.freq2reg(cfg["frequency"], gen_ch=cfg["ro_ch"], ro_ch=0)  # convert frequency to dac frequency (ensuring it is an available adc frequency)
        f_01=self.freq2reg(cfg["f_01"], gen_ch=cfg["cavity_ch"])
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=freq, phase=0, gain=cfg["ro_gain"],
                                length=cfg["ro_length"])
        self.f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
        
        if self.prePulse_ge:
            # define eg pi pulse
            if cfg['pulse_type'] == 'gaussian':

                self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
                self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=self.f_ge, phase=0, gain=cfg["pi_gain"], 
                                                 waveform="qubit")
            elif cfg['pulse_type'] == 'square':
                self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=self.f_ge, phase=0, gain=cfg["pi_gain"], 
                                            length=cfg["sigma"]*4)
                # self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=self.f_ge, phase=0, gain=cfg["pi_gain"], 
                #                          # length=cfg["probe_length"])
                #                          length=cfg["sigma"]*4)
        
        self.set_pulse_registers(ch=cfg["cavity_ch"], style="const", freq=f_01, phase=0, gain=cfg["pi_gain_cav"], 
                                    length=cfg["sigma_cav"]*4)
        # else: # gaussian pulse
        #     if cfg['pulse_type'] == 'gaussian':
        #         self.add_gauss(ch=cfg["qubit_ch"], name="eg_gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        #         self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
        #                                      phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
        #                                      gain=cfg["pi_gain"], 
        #                                      waveform="eg_gauss4w")
        #     elif cfg['pulse_type'] == 'square':
                
        #     # self.add_gauss(ch=cfg["qubit_ch"], name="eg_gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        #     # self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
        #     #                              phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
        #     #                              gain=cfg["pi_gain"], 
        #     #                              waveform="eg_gauss4w")
        #         self.set_pulse_registers(**self.piPulse_eg_kw)
        self.sync_all(200)  # give processor some time to configure pulses
    
    def body(self):
        self.pulse(ch=self.cfg["cavity_ch"])
        self.sync_all()
        if self.prePulse_ge:
            self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
            self.sync_all(self.us2cycles(0.005)) # align channels and wait 50ns
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=self.cfg['output_ch'],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))                 
    