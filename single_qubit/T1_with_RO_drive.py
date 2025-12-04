# -*- coding: utf-8 -*-
"""
Created on Tue Jan 30 00:28:52 2024

@author: wanglab2
"""
import scipy.optimize as sciopt
# import lmfit
from qick import QickConfig
import qick as qk
from pprint import pprint
from scipy import signal
import numpy as np
import os
import time
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.pyplot as pl
from tqdm import tqdm
import lmfit

class T1Program(qk.AveragerProgram):
    # def __init__(self, soccfg, cfg, prePulse_ge=False):
    
    #     self.cfg = cfg
    
    #     super().__init__(soccfg, self.cfg)
    def initialize(self):
        cfg=self.cfg
        
        self.q_rp=self.ch_page(cfg["qubit_ch"])     # get register page for qubit_ch
        # print(self.q_rp)
        self.r_wait = 3
        self.r_wait1 = 2
        self.regwi(self.q_rp, self.r_wait, self.us2cycles(cfg["start"]))
        self.regwi(self.q_rp, self.r_wait1, self.us2cycles(1))

        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        for ch in cfg["output_ch"]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        self.f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # add qubit and readout pulses to respective channels
        if cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
                                     waveform="qubit")
        elif cfg['pulse_type'] == 'square':
           self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
                                    length=cfg["sigma"]*4)
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                          alpha=cfg['alpha'],delta=cfg['delta'])
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
                                     waveform="qubit")
        # self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
                                #  length=4*cfg["sigma"])
        # self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
        #                          length=cfg["ro_length"])
        self.ro_pulse = dict(ch=cfg["ro_ch"], style="const", freq=self.f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        self.set_pulse_registers(**self.ro_pulse)    
        self.cons_cav = dict(ch=cfg["ro_ch"], style="const", freq=self.f_res, phase=cfg["ro_phase"], gain=cfg["sweep_ro"], 
                                  length=cfg["cav_length"])
                                 # length=self.r_wait2) #???
        self.set_pulse_registers(**self.cons_cav)
        
        if cfg['cancel_ro_photon']:
            self.ro_cancel_pulse = dict(ch=cfg["ro_cancel_ch"], style="const", freq=self.f_res, phase=cfg["ro_cancel_phase"], gain=cfg["ro_cancel_gain"], 
                                     length=cfg["cav_length"])
            self.set_pulse_registers(**self.ro_cancel_pulse)
        

        self.sync_all(self.us2cycles(500))

    
    def body(self):
        # self.set_pulse_registers(**self.cons_cav)
        # self.pulse(ch=self.cfg["ro_ch"])
        # self.pulse(ch=self.cfg["ro_ch"])
        # self.pulse(ch=self.cfg["ro_ch"])
        # self.pulse(ch=self.cfg["ro_ch"])
        # self.pulse(ch=self.cfg["ro_ch"])
        # self.sync(self.q_rp,self.r_wait1)
        # self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
        # # self.sync(self.q_rp,self.r_wait)
        # self.sync_all(self.us2cycles(0.5))

        # #trigger measurement, play measurement pulse, wait for qubit to relax
        # self.set_pulse_registers(**self.ro_pulse)
        # self.measure(pulse_ch=self.cfg["ro_ch"], 
        #      adcs=[0],
        #      adc_trig_offset=self.cfg["adc_trig_offset"],
        #      wait=True,
        #      syncdelay=self.us2cycles(self.cfg["relax_delay"]))
        self.pulse(ch=self.cfg["qubit_ch"])
        self.set_pulse_registers(**self.cons_cav)
        if self.cfg['cancel_ro_photon']:
            self.pulse(ch=self.cfg["ro_cancel_ch"])
        self.pulse(ch=self.cfg["ro_ch"])
        # self.pulse(ch=self.cfg["ro_ch"])
        # self.pulse(ch=self.cfg["ro_ch"])
        # self.pulse(ch=self.cfg["ro_ch"])
        # self.pulse(ch=self.cfg["ro_ch"])
        # self.sync(self.q_rp,self.r_wait1)
          #play probe pulse
        # self.sync(self.q_rp,self.r_wait)
        self.sync_all(self.us2cycles(1.5))

        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.set_pulse_registers(**self.ro_pulse)
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[0],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))