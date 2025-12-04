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

class CoolingsweepProgram(qk.RAveragerProgram):
    def initialize(self):
        cfg=self.cfg
        

        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        
    
        for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])

        self.ro_rp=self.ch_page(self.cfg["ro_ch"])     # get register page for qubit_ch
        self.r_freq=self.sreg(cfg["qubit_ch"], "freq")   # get frequency register for qubit_ch    
        self.pump_gain=self.sreg(cfg["ro_ch"], "gain")
        self.pump_gain2 = 4
        
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_pump = self.freq2reg(cfg["f_pump"], gen_ch=cfg["ro_ch"], ro_ch=0)
        f_qubit=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
        self.safe_regwi(self.ro_rp, self.pump_gain2, cfg["start"])

        # self.amp_start =self.freq2reg(cfg["start"], gen_ch=cfg["qubit_ch"])  # get start/step frequencies
        # self.amp_step =self.freq2reg(cfg["step"], gen_ch=cfg["qubit_ch"])

        # add qubit and readout pulses to respective channels
        # if True: #square pulse
        if cfg['pulse_type'] == 'square':
            # print('square pulse')
            # print(cfg["probe_length"])
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_qubit, phase=0, gain=cfg["pi_gain"], 
                                     # length=cfg["probe_length"])
                                     length=cfg["sigma"]*4)

        # else: # gaussian pulse
        elif cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=(cfg["sigma"]*4))
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_qubit, 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi_gain"], 
                                     waveform="qubit")
            
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=(cfg["sigma"]*4),
                          alpha=cfg['alpha'],delta=cfg['delta'])
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_qubit, 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi_gain"], 
                                     waveform="qubit")
            
            
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
            #                          waveform="qubit")
            
        self.ro_pulse = dict(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        self.set_pulse_registers(**self.ro_pulse)
        self.pump_tone = dict(ch=cfg["ro_ch"], style="const", freq=f_pump, phase=0, gain=cfg["start"], 
                                  length=cfg["pump_length"])
        self.set_pulse_registers(**self.pump_tone)   
        
        self.sync_all(self.us2cycles(1))
    
    def body(self):
        self.sync_all()
        self.set_pulse_registers(**self.pump_tone)
        self.mathi(self.ro_rp, self.pump_gain, self.pump_gain2,'+',0)
        self.pulse(ch=self.cfg["ro_ch"])  #play probe pulse
        self.sync_all(self.us2cycles(self.cfg['idle_time'])) # align channels and wait 1us

        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.set_pulse_registers(**self.ro_pulse)
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=self.cfg['output_ch'],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))

        self.sync_all()
        self.set_pulse_registers(**self.pump_tone)
        self.mathi(self.ro_rp, self.pump_gain, self.pump_gain2,'+',0)
        self.pulse(ch=self.cfg["ro_ch"])  #play probe pulse
        self.sync_all(self.us2cycles(self.cfg['idle_time'])) # align channels and wait 1us
        self.pulse(ch=self.cfg['qubit_ch'])
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns

        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.set_pulse_registers(**self.ro_pulse)
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=self.cfg['output_ch'],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))


    def update(self):
        self.mathi(self.ro_rp, self.pump_gain2, self.pump_gain2, '+', self.cfg['step']) # update pumping amp list index
