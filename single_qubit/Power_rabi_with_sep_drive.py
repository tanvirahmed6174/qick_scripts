# -*- coding: utf-8 -*-
"""
Created on Thu Nov 21 13:36:13 2024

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

class AmplitudeRabiProgram(qk.RAveragerProgram):
     def initialize(self):
         cfg=self.cfg
         
         self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
         self.r_gain=self.sreg(cfg["qubit_ch"], "gain")   # get gain register for qubit_ch    
         
         
         self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
         self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
         self.declare_gen(ch=cfg["trans_stark_ch"], nqz=cfg["trans_stark_ch_nqz"]) #Qubit
         self.declare_gen(ch=cfg["fluxonium_stark_ch"], nqz=cfg["fluxonium_stark_ch_nqz"]) #Qubit
         
         
         for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
             self.declare_readout(ch=ch, length=cfg["ro_length"],
                                  freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
         
         f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
         # f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
         f_ge=self.freq2reg(cfg["f_ge_ZZ"], gen_ch=cfg["qubit_ch"])

         self.f_drive=self.freq2reg(cfg["drive_freq"], gen_ch=cfg["trans_stark_ch"])
         self.t_drive_phase=self.deg2reg(cfg['drive_phase_trans'],gen_ch=cfg['trans_stark_ch'])
         self.f_drive_phase=self.deg2reg(cfg['drive_phase_fluxonium'],gen_ch=cfg['fluxonium_stark_ch'])
         
         # add qubit and readout pulses to respective channels
         if cfg['pulse_type'] == 'gaussian':
              self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma_ZZ"], length=cfg["sigma_ZZ"]*4)
              self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
                                       waveform="qubit")
              
         elif cfg['pulse_type'] == 'square':
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
                                  length=cfg['sigma_ZZ']*4)
        # self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
        #                           length=cfg["ro_length"])
         
         elif cfg['pulse_type'] == 'drag':
              self.add_DRAG(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma_ZZ"], length=cfg["sigma_ZZ"]*4, 
                            delta=cfg["delta"], alpha=cfg["alpha_ZZ"])
              self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                       phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), 
                                       gain=cfg["start"], waveform="qubit")
     
         self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                   length=cfg["ro_length"])
     #         self.set_pulse_registers(ch=cfg["cool_ch"], style="const", freq=0, phase=0, gain=cfg["cool_gain"], 
     #                                  length=cfg["cool_length"])
         self.stark_transmon = dict(ch=cfg["trans_stark_ch"], style="const", freq=self.f_drive, phase=self.t_drive_phase, gain=cfg["drive_amp_trans"], 
                                  length=cfg["drive_length"])
                                 # length=self.r_wait2) #???
         self.set_pulse_registers(**self.stark_transmon)
        
         self.stark_fluxonium = dict(ch=cfg["fluxonium_stark_ch"], style="const", freq=self.f_drive, phase=self.f_drive_phase, gain=cfg["drive_amp_fluxonium"], 
                                  length=cfg["drive_length"])
                                 # length=self.r_wait2) #???
         self.set_pulse_registers(**self.stark_fluxonium)
        
         self.sync_all(self.us2cycles(1))
     
     def body(self):
         self.sync_all()
         self.pulse(ch=self.cfg["trans_stark_ch"])
         self.pulse(ch=self.cfg["fluxonium_stark_ch"])

         # self.trigger(pins=[0], width=6451)
         # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
         for _ in range(1):
             
            self.pulse(ch=self.cfg["qubit_ch"],t=self.us2cycles(0.5))  #play probe pulse
            # self.pulse(ch=self.cfg["qubit_ch"])
         self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
     
         #trigger measurement, play measurement pulse, wait for qubit to relax
         self.measure(pulse_ch=self.cfg["ro_ch"], 
              adcs=self.cfg['output_ch'],
             #  pins = [0,1,2,3],
              adc_trig_offset=self.cfg["adc_trig_offset"],
              wait=True,
              syncdelay=self.us2cycles(self.cfg["relax_delay"]))
     
     def update(self):
         self.mathi(self.q_rp, self.r_gain, self.r_gain, '+', self.cfg["step"]) # update gain of the Gaussian pi pulse
