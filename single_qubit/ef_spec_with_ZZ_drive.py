# -*- coding: utf-8 -*-
"""
Created on Mon Jan 29 11:29:04 2024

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

class PulseProbeSpectroscopyProgram(qk.RAveragerProgram):
    def __init__(self, soccfg, cfg, prePulse_e=True):
    
        self.cfg = cfg
        
        # self.prePulse_e = prePulse_e # If true prepulse qubit to e state using f_ge, pi_gain

        super().__init__(soccfg, self.cfg)

    def initialize(self):
        cfg=self.cfg
        
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        self.declare_gen(ch=cfg["trans_stark_ch"], nqz=cfg["trans_stark_ch_nqz"]) #Qubit
        self.declare_gen(ch=cfg["fluxonium_stark_ch"], nqz=cfg["fluxonium_stark_ch_nqz"]) #Qubit
                 
        self.declare_readout(ch=0, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])

        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_freq=self.sreg(cfg["qubit_ch"], "freq")   # get frequency register for qubit_ch    
        self.r_freq2 = 4 # Register holding the swept frequency
        
        
        self.f_drive=self.freq2reg(cfg["drive_freq"], gen_ch=cfg["qubit_ch"]) # register stark shif freq
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        self.f_drive=self.freq2reg(cfg["drive_freq"], gen_ch=cfg["trans_stark_ch"])
        self.t_drive_phase=self.deg2reg(cfg['drive_phase_trans'],gen_ch=cfg['trans_stark_ch'])
        self.f_drive_phase=self.deg2reg(cfg['drive_phase_fluxonium'],gen_ch=cfg['fluxonium_stark_ch'])

        
        
        self.f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"]) # conver f_ge to dac register value

        self.f_start =self.freq2reg(cfg["start"], gen_ch=cfg["qubit_ch"])  # get start/step frequencies
        self.f_step =self.freq2reg(cfg["step"], gen_ch=cfg["qubit_ch"])

        self.safe_regwi(self.q_rp, self.r_freq2, self.f_start) # send start frequency to r_freq2

        self.stark_transmon = dict(ch=cfg["trans_stark_ch"], style="const", freq=self.f_drive, phase=self.t_drive_phase, gain=cfg["drive_amp_trans"], 
                                  length=cfg["drive_length"])
                                 # length=self.r_wait2) #???
        self.set_pulse_registers(**self.stark_transmon)
        
        self.stark_fluxonium = dict(ch=cfg["fluxonium_stark_ch"], style="const", freq=self.f_drive, phase=self.f_drive_phase, gain=cfg["drive_amp_fluxonium"], 
                                  length=cfg["drive_length"])
                                 # length=self.r_wait2) #???
        self.set_pulse_registers(**self.stark_fluxonium)

        # self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=0, gain=cfg["ro_gain"],
        #                         length=cfg["ro_length"])
        
        # if True: #square pulse
        if cfg['pulse_type'] == 'square':
            # print('square pulse')
            # print(cfg["probe_length"])
            # self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=self.f_ge, phase=0, gain=cfg["pi_gain"], 
            #                          # length=cfg["probe_length"])
            #                          length=cfg["sigma_selective"]*4)
            self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], style="arb", freq=self.f_ge, 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi_gain"])
            self.piPulse_eg_kw.update(dict(style="const", length=cfg["sigma"]*4))
            
        # else: # gaussian pulse
        elif cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi_gain"], 
                                         waveform="qubit_gauss4w")
        # self.probePulse_kw = dict(ch=cfg["qubit_ch"], style="arb", freq=self.f_start, 
        #                              phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
        #                              gain=cfg["qubit_gain"])
        if cfg['pulse_type'] == 'gaussian':
            self.probePulse_kw = dict(ch=cfg["qubit_ch"], style="arb", freq=self.f_start, 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["qubit_gain"])
            self.add_gauss(ch=cfg["qubit_ch"], name="probe_gauss4w", 
                           sigma=cfg["sigma_selective"], 
                           length=cfg["sigma_selective"]*4)
            self.probePulse_kw.update(dict(waveform="probe_gauss4w", style="arb"))
            self.set_pulse_registers(**self.probePulse_kw)

        elif cfg['pulse_type'] == 'square':
            # self.probePulse_kw.update(dict(style="const", length=cfg["sigma_selective"]*4))
            self.probePulse_kw = dict(ch=cfg["qubit_ch"], style="const", freq=self.f_start, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["qubit_gain"], 
                                  length=cfg['sigma_selective']*4)
            self.set_pulse_registers(**self.probePulse_kw)

        
        self.set_pulse_registers(**self.piPulse_eg_kw)
        # self.set_pulse_registers(**self.probePulse_kw)
        
        
        
        
        # add qubit and readout pulses to respective channels
#         if True: #square pulse
#             self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=self.f_start, phase=0, gain=cfg["qubit_gain"], 
#                                      length=cfg["probe_length"])
#         else: # gaussian pulse
#             self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
#             self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=self.f_start, 
#                                      phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
#                                      gain=cfg["qubit_gain"], 
#                                      waveform="qubit")
            
            
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        
        self.sync_all(self.us2cycles(1))
    
    def body(self):
        self.sync_all()
        self.pulse(ch=self.cfg["trans_stark_ch"])
        self.pulse(ch=self.cfg["fluxonium_stark_ch"])
        
        # if self.prePulse_e:
        self.setup_and_pulse(**self.piPulse_eg_kw,t=self.soccfg.us2cycles(0.5, gen_ch=self.cfg["qubit_ch"]))
            # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        
        self.set_pulse_registers(**self.probePulse_kw)
        self.mathi(self.q_rp, self.r_freq, self.r_freq2, "+", 0)
        self.pulse(ch=self.cfg["qubit_ch"],t=self.soccfg.us2cycles(0.5, gen_ch=self.cfg["qubit_ch"])+4*self.cfg["sigma"]+200)  #play probe pulse
        # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        
        self.setup_and_pulse(**self.piPulse_eg_kw,t=self.soccfg.us2cycles(0.5, gen_ch=self.cfg["qubit_ch"])+4*self.cfg["sigma"]+4*self.cfg["sigma_selective"]+400)
        self.sync_all(self.us2cycles(0.5)) # align channels and wait 50ns
            
        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[0],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))

    def update(self):
        self.mathi(self.q_rp, self.r_freq2, self.r_freq2, '+', self.f_step) # update frequency list index

