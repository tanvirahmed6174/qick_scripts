# -*- coding: utf-8 -*-
"""
Created on Fri Jan 26 13:59:22 2024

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

class T1Program(qk.AveragerProgram):
    def initialize(self):
        cfg=self.cfg
        
        self.q_rp=self.ch_page(cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_wait = 3
        # self.r_phase2 = 4
        # self.r_phase=self.sreg(cfg["qubit_ch"], "phase")
        self.regwi(self.q_rp, self.r_wait, self.us2cycles(cfg["start"]))
        # self.regwi(self.q_rp, self.r_phase2, self.cfg['phase'])


        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        for ch in [0]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])


        # if cfg['drive_length']<51610:
        # self.spin_lock = dict(ch=cfg["qubit_ch"], freq=f_ge, style='const', 
        #                           phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
        #                           gain=cfg["drive_amp"],
        #                           length=cfg["drive_length"])
        # self.set_pulse_registers(**self.spin_lock)
        self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=4, length=4*4)
        self.spin_lock = dict(ch=cfg["qubit_ch"], freq=f_ge, style='flat_top', 
                                  phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                  gain=cfg["drive_amp"], 
                                  length=cfg["drive_length"],
                                  waveform='qubit')
        self.set_pulse_registers(**self.spin_lock) 


        # add qubit and readout pulses to respective channels
        if cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.pi_half_Pulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
                                      phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"]),
                                      gain=cfg["pi2_gain"], 
                                      waveform="qubit")
            self.set_pulse_registers(**self.pi_half_Pulse_eg_kw) 
            
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.pi_half_2 = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=cfg['phase'], gain=cfg["pi2_gain"], 
                                     waveform="qubit")
            self.set_pulse_registers(**self.pi_half_2)
            
            
        elif cfg['pulse_type'] == 'drag':
             self.add_DRAG(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4, 
                           delta=cfg["delta"], alpha=cfg["alpha"])
             self.pi_half_Pulse_eg_kw = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                      phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"]), 
                                      gain=cfg["pi2_gain"], waveform="qubit")
             self.set_pulse_registers(**self.pi_half_Pulse_eg_kw)
             
             self.add_DRAG(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                            delta=cfg["delta"], alpha=cfg["alpha"])
             self.pi_half_2 = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=cfg['phase'], gain=cfg["pi2_gain"], 
                                      waveform="qubit")
             self.set_pulse_registers(**self.pi_half_2)
        
        
        elif cfg['pulse_type'] == 'square':
             self.pi_half_Pulse_eg_kw = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, 
                                      phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"]), 
                                      gain=cfg["pi2_gain"], waveform="qubit")
             self.set_pulse_registers(**self.pi_half_Pulse_eg_kw)

        # self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
                                #  length=4*cfg["sigma"])
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])

        self.sync_all(self.us2cycles(0.2))

    
    def body(self):
        self.sync_all()
        self.setup_and_pulse(**self.pi_half_Pulse_eg_kw)  #play probe pulse
        self.sync_all(self.us2cycles(0.2))
        self.setup_and_pulse(**self.spin_lock)
        # self.setup_and_pulse(**self.spin_lock)
        # self.setup_and_pulse(**self.spin_lock)
        # self.setup_and_pulse(**self.spin_lock)
        # self.setup_and_pulse(**self.spin_lock)
        # self.setup_and_pulse(**self.spin_lock)
        # self.setup_and_pulse(**self.spin_lock)
        # self.setup_and_pulse(**self.spin_lock)
        # self.setup_and_pulse(**self.spin_lock)
        # self.setup_and_pulse(**self.spin_lock)


        self.sync_all(self.us2cycles(0.2))
        self.setup_and_pulse(**self.pi_half_2)  #play probe pulse

        # self.set_pulse_registers(**self.pi_half_Pulse_eg_kw)
        # self.mathi(self.q_rp, self.r_phase, self.r_phase2,"+",0)
        # print()
        # self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
        

        
        # self.sync_all()
        self.sync_all(self.us2cycles(0.05))

        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[0],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))
    
