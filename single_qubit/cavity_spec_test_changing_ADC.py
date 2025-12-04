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

class SingleToneSpectroscopyProgram(qk.RAveragerProgram):
    def __init__(self, soccfg, cfg, prePulse_ge=False):
    
        self.cfg = cfg
    
        self.prePulse_ge = prePulse_ge
        super().__init__(soccfg, self.cfg)
    def initialize(self):
        cfg=self.cfg   
        self.ro_rp=self.ch_page(self.cfg["ro_ch"])     
        # self.op_rp=self.ch_page(self.cfg["output_ch"])     


        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        
        self.r_freq3 = 3
        self.r_freq4 = 4
        self.r_thresh = 5
        self.f_step =self.freq2reg(cfg["step"])
        
        for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
            self.op_rp=self.ch_page(ch) 
            self.declare_readout(ch=ch, length=cfg["ro_adc_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        self.r_freq1=self.sreg(cfg["ro_ch"], "freq")
        # print('no')
        self.r_freq2=self.sreg(ch, "freq")
        # print('yes')
        freq=self.freq2reg(cfg["frequency"], gen_ch=cfg["ro_ch"], ro_ch=0)  # convert frequency to dac frequency (ensuring it is an available adc frequency)
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=freq, phase=0, gain=cfg["ro_gain"],
                                length=cfg["ro_length"])
        self.f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
        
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
        # print('no1')

        self.mathi(self.ro_rp, self.r_freq1, self.r_freq3, "+", 0)
        # self.mathi(self.op_rp, self.r_freq2, self.r_freq4, "+", 0) 
        # print('math okay')
        # print('no')

        self.measure(pulse_ch=self.cfg["ro_ch"], 
              adcs=[0],
              wait = True,
              adc_trig_offset=self.cfg["adc_trig_offset"])
        # print(self.adcfreq(gen_ch=0,ro_ch=0))

        self.wait_all(200) # pause until 200 clocks past the end of the readout window
        self.sync_all(self.us2cycles(self.cfg['ar_delay']))
        
        self.read(0,0,"lower",2)
        self.read(0,0,"upper",3)
        
        
        self.condj(0,2,'<',self.r_thresh,'after_reset')
        
        self.pulse(ch=self.cfg["qubit_ch"])
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        
        self.label('after_reset')
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        
        if self.prePulse_ge:
            self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
            self.sync_all(self.us2cycles(0.005)) # align channels and wait 50ns
        # print('no')

        self.sync(self.ro_rp,self.cfg["frequency"])
        # self.sync(self.op_rp,self.cfg["frequency"])
        # print('yes')

        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=self.cfg['output_ch'],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))       
        # print('no')  
        
    def update(self):
        self.mathi(self.ro_rp, self.r_freq3, self.r_freq3, '+', self.f_step) # update frequency list index
        self.mathi(self.op_rp, self.r_freq4, self.r_freq4, '+', self.f_step) # update frequency list index
        # print('what')