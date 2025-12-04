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
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        self.declare_gen(ch=cfg["trans_stark_ch"], nqz=cfg["trans_stark_ch_nqz"]) #Qubit
        self.declare_gen(ch=cfg["fluxonium_stark_ch"], nqz=cfg["fluxonium_stark_ch_nqz"]) #Qubit


        
    
        for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])

        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_freq=self.sreg(cfg["qubit_ch"], "freq")   # get frequency register for qubit_ch 
        self.f_drive=self.freq2reg(cfg["drive_freq"], gen_ch=cfg["trans_stark_ch"])
        self.t_drive_phase=self.deg2reg(cfg['drive_phase_trans'],gen_ch=cfg['trans_stark_ch'])
        self.f_drive_phase=self.deg2reg(cfg['drive_phase_fluxonium'],gen_ch=cfg['fluxonium_stark_ch'])


        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value

        self.f_start =self.freq2reg(cfg["start"], gen_ch=cfg["qubit_ch"])  # get start/step frequencies
        self.f_step =self.freq2reg(cfg["step"], gen_ch=cfg["qubit_ch"])

        # add qubit and readout pulses to respective channels
        # if True: #square pulse
        if cfg['pulse_type'] == 'square':
            # print('square pulse')
            # print(cfg["probe_length"])
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=self.f_start, phase=0, gain=cfg["qubit_gain"], 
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
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma_selective"], length=(cfg["sigma_selective"]*4),
                          alpha=cfg['alpha'],delta=cfg['delta'])
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=self.f_start, 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["qubit_gain"], 
                                     waveform="qubit")
            
            
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
            #                          waveform="qubit")
            
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        
        self.stark_transmon = dict(ch=cfg["trans_stark_ch"], style="const", freq=self.f_drive, phase=self.t_drive_phase, gain=cfg["drive_amp_trans"], 
                                  length=cfg["drive_length"])
                                 # length=self.r_wait2) #???
        self.set_pulse_registers(**self.stark_transmon)
        
        self.stark_fluxonium = dict(ch=cfg["fluxonium_stark_ch"], style="const", freq=self.f_drive, phase=self.f_drive_phase, gain=cfg["drive_amp_fluxonium"], 
                                  length=cfg["drive_length"])
                                 # length=self.r_wait2) #???
        self.set_pulse_registers(**self.stark_fluxonium)
        self.sync_all(self.us2cycles(100))
    
    def body(self):
        self.sync_all()
        self.pulse(ch=self.cfg["trans_stark_ch"])
        self.pulse(ch=self.cfg["fluxonium_stark_ch"])
        # self.wait_all(200) # pause until 200 clocks past the end of the readout window
        self.pulse(ch=self.cfg["qubit_ch"],t=self.us2cycles(0.5))  #play probe pulse
        # self.sync_all(self.us2cycles(2)) # align channels and wait 50ns
        self.sync_all(self.us2cycles(0.1)) # align channels and wait 50ns


        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=self.cfg['output_ch'],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             # t=self.us2cycles(1)+4*self.cfg["sigma_selective"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))

    def update(self):
        self.mathi(self.q_rp, self.r_freq, self.r_freq, '+', self.f_step) # update frequency list index
